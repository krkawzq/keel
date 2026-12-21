//! A watch reads a bounded journal page at a time. Only a completed socket
//! write advances its cursor, so slow readers cannot accumulate queued pages.
use super::{
    AdminContext, AdminHttpResponse, AsyncFd, IO_TIMEOUT, ManagementReq, ParsedRequest,
    call_management, write_admin_response, write_all_async,
};
use serde::Deserialize;
use serde_json::Value;
use std::io::{self, Write};
use std::net::TcpStream;
use std::time::Duration;

pub(super) const PATH: &str = "/admin/v1/events";
const POLL_INTERVAL: Duration = Duration::from_millis(500);
const KEEPALIVE: Duration = Duration::from_secs(10);
const HEADERS: &[u8] = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n\
    Connection: close\r\nCache-Control: no-store\r\nX-Accel-Buffering: no\r\n\
    X-Content-Type-Options: nosniff\r\n\r\n";

pub(super) fn accepted(value: &str) -> bool {
    value.split(',').any(|media| {
        let mut fields = media.split(';').map(str::trim);
        fields
            .next()
            .is_some_and(|t| t.eq_ignore_ascii_case("text/event-stream"))
            && fields.all(|field| {
                let Some((key, value)) = field.split_once('=') else {
                    return true;
                };
                !key.eq_ignore_ascii_case("q") || value.parse::<f32>().is_ok_and(|q| q > 0.0)
            })
    })
}

#[derive(Deserialize)]
struct Page {
    epoch: String,
    sequence: u64,
    reset: bool,
    events: Vec<Value>,
}

fn cursor_path(epoch: &str, sequence: u64) -> String {
    format!("{PATH}?after={sequence}&epoch={epoch}")
}

fn resume_path(id: &str) -> Option<String> {
    let (epoch, sequence) = id.split_once(':')?;
    epoch.parse::<u64>().ok()?;
    Some(cursor_path(epoch, sequence.parse().ok()?))
}

impl Page {
    fn encode(&self, bytes: &mut Vec<u8>) -> io::Result<u64> {
        if self.epoch.parse::<u64>().is_err() {
            return Err(io::Error::other("invalid event epoch"));
        }
        if self.reset {
            // Clearing the event ID lets the client replace the stale cursor
            // with the one from a fresh cluster snapshot.
            let marker =
                serde_json::json!({"epoch": self.epoch, "sequence": self.sequence, "reset": true});
            writeln!(bytes, "id:\nevent: reset\ndata: {marker}\n")?;
            return Ok(self.sequence);
        }

        let mut last = self.sequence;
        for event in &self.events {
            last = event["sequence"]
                .as_u64()
                .ok_or_else(|| io::Error::other("missing event sequence"))?;
            write!(bytes, "id: {}:{last}\ndata: ", self.epoch)?;
            serde_json::to_writer(&mut *bytes, event)?;
            bytes.extend_from_slice(b"\n\n");
        }
        Ok(last)
    }
}

pub(super) async fn serve(
    ctx: &AdminContext,
    req: ParsedRequest,
    stream: &mut TcpStream,
    fd: &AsyncFd,
) -> io::Result<()> {
    let mut path = match req.last_event_id {
        Some(id) => match resume_path(&id) {
            Some(path) => path,
            None => {
                let error = AdminHttpResponse::error(400, "expected Last-Event-ID: epoch:sequence");
                return write_admin_response(stream, fd, &error, false).await;
            }
        },
        None => req.target,
    };
    let mut open = false;
    let mut keepalive = keel_runtime::now() + KEEPALIVE;
    let mut bytes = Vec::new();
    loop {
        let request = ManagementReq {
            method: "GET".into(),
            path,
            body: String::new(),
        };
        let response = call_management(ctx, request).await;
        if response.status != 200 {
            if open {
                // A reconnect resumes from the last complete event.
                return Ok(());
            }
            return write_admin_response(stream, fd, &response, false).await;
        }
        let page: Page = serde_json::from_slice(&response.body)?;
        bytes.clear();
        let last = page.encode(&mut bytes)?;
        let now = keel_runtime::now();
        if !open {
            write_all_async(stream, fd, HEADERS, now + IO_TIMEOUT).await?;
            open = true;
        }
        if bytes.is_empty() && now >= keepalive {
            bytes.extend_from_slice(b": keep-alive\n\n");
        }
        if !bytes.is_empty() {
            write_all_async(stream, fd, &bytes, now + IO_TIMEOUT).await?;
            keepalive = keel_runtime::now() + KEEPALIVE;
        }
        if page.reset {
            return Ok(());
        }
        path = cursor_path(&page.epoch, last);
        if page.events.is_empty() {
            keel_runtime::sleep(POLL_INTERVAL).await;
        } else {
            keel_runtime::yield_now().await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn negotiate_sse_and_resume_with_a_single_epoch() {
        assert!(accepted(
            "application/json, Text/Event-Stream; charset=UTF-8"
        ));
        assert!(!accepted("text/event-stream;q=0.00, */*"));
        assert!(!accepted("application/json"));
        assert_eq!(resume_path("111:10"), Some(cursor_path("111", 10)));
        assert_eq!(resume_path("a&after=5:10"), None);
        assert_eq!(resume_path("111:10:1"), None);
    }

    #[test]
    fn event_frames_resume_after_the_last_delivered_item() {
        let mut page = Page {
            epoch: "111".into(),
            sequence: 1000,
            reset: false,
            events: vec![
                json!({"sequence": 10, "detail": "one\ntwo"}),
                json!({"sequence": 11}),
            ],
        };
        let mut frames = Vec::new();
        assert_eq!(page.encode(&mut frames).unwrap(), 11);
        let text = String::from_utf8(frames).unwrap();
        let frames: Vec<_> = text.split_terminator("\n\n").collect();
        assert_eq!(frames.len(), 2);
        assert!(frames[0].contains(r#"one\ntwo"#));
        assert!(frames[1].starts_with("id: 111:11\ndata: "));
        page.reset = true;
        let mut reset = Vec::new();
        page.encode(&mut reset).unwrap();
        assert!(reset.starts_with(b"id:\nevent: reset\ndata: "));
        assert!(!String::from_utf8(reset).unwrap().contains("detail"));
    }
}
