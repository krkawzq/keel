//! Loopback HTTP and process lifetimes for serving integration tests.
use std::{
    io::{self, Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    process::{Child, Command, ExitStatus, Stdio},
    thread,
    time::{Duration, Instant},
};

pub struct HttpResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpResponse {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    pub fn body_text(&self) -> String {
        String::from_utf8(self.body.clone()).expect("UTF-8 HTTP body")
    }
}

fn decode_chunked(mut raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    while let Some(pos) = raw.windows(2).position(|w| w == b"\r\n") {
        let size_str = std::str::from_utf8(&raw[..pos])
            .expect("chunk size utf8")
            .split(';')
            .next()
            .unwrap()
            .trim();
        let len = usize::from_str_radix(size_str, 16).expect("hex chunk size");
        raw = &raw[pos + 2..];
        if len == 0 {
            break;
        }
        assert!(
            raw.len() >= len + 2,
            "truncated chunked body: needed {}, have {}",
            len + 2,
            raw.len()
        );
        out.extend_from_slice(&raw[..len]);
        raw = &raw[len + 2..];
    }
    out
}

pub fn http_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    extra_headers: &[(&str, &str)],
    body: Option<&[u8]>,
) -> HttpResponse {
    try_http_request(addr, method, path, extra_headers, body).expect("HTTP request")
}

pub fn reserve_free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().expect("ephemeral local_addr").port()
}

fn try_http_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    extra_headers: &[(&str, &str)],
    body: Option<&[u8]>,
) -> io::Result<HttpResponse> {
    let mut sock = TcpStream::connect_timeout(&addr, Duration::from_secs(2))?;
    sock.set_read_timeout(Some(Duration::from_secs(20)))?;
    sock.set_write_timeout(Some(Duration::from_secs(10)))?;

    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    for &(k, v) in extra_headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    if let Some(payload) = body {
        req.push_str("Content-Type: application/json\r\n");
        req.push_str(&format!("Content-Length: {}\r\n", payload.len()));
    }
    req.push_str("\r\n");
    sock.write_all(req.as_bytes())?;
    if let Some(payload) = body {
        sock.write_all(payload)?;
    }

    let mut raw = Vec::new();
    sock.read_to_end(&mut raw)?;

    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "missing HTTP header terminator")
        })?;
    let head = std::str::from_utf8(&raw[..split])
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let mut lines = head.split("\r\n");
    let status_line = lines
        .next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing status line"))?;
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing status code"))?
        .parse()
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let mut headers = Vec::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_owned(), v.trim().to_owned()));
        }
    }
    let body_raw = &raw[split + 4..];
    let is_chunked = headers.iter().any(|(k, v)| {
        k.eq_ignore_ascii_case("transfer-encoding") && v.to_ascii_lowercase().contains("chunked")
    });
    let body = if is_chunked {
        decode_chunked(body_raw)
    } else {
        body_raw.to_vec()
    };
    Ok(HttpResponse {
        status,
        headers,
        body,
    })
}

pub struct ChildGuard {
    name: &'static str,
    pub child: Option<Child>,
}

impl ChildGuard {
    pub fn start(name: &'static str, command: &mut Command) -> Self {
        let child = command
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .spawn()
            .unwrap_or_else(|e| panic!("failed to spawn {name}: {e}"));
        Self {
            name,
            child: Some(child),
        }
    }

    pub fn assert_alive(&mut self) {
        if let Some(ref mut child) = self.child
            && let Some(status) = child.try_wait().expect("try_wait child")
        {
            panic!(
                "child '{}' exited prematurely with status {status}",
                self.name
            );
        }
    }

    pub fn terminate_and_wait(&mut self, timeout: Duration) -> ExitStatus {
        let mut child = self.child.take().expect("child already terminated");
        let pid = child.id() as libc::pid_t;
        // SAFETY: sending SIGTERM to our own still-unreaped child process.
        unsafe {
            libc::kill(pid, libc::SIGTERM);
        }
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(status) = child.try_wait().expect("try_wait after SIGTERM") {
                return status;
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let status = child.wait().expect("wait after SIGKILL");
                panic!(
                    "child '{}' did not exit cleanly within {:?} after SIGTERM (killed: {status})",
                    self.name, timeout
                );
            }
            thread::sleep(Duration::from_millis(25));
        }
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

pub fn wait_http_status(
    addr: SocketAddr,
    path: &str,
    expected_status: u16,
    timeout: Duration,
    children: &mut [&mut ChildGuard],
) -> HttpResponse {
    let deadline = Instant::now() + timeout;
    loop {
        for c in children.iter_mut() {
            c.assert_alive();
        }
        if let Ok(resp) = try_http_request(addr, "GET", path, &[], None)
            && resp.status == expected_status
        {
            return resp;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for GET {path} -> HTTP {expected_status} on {addr}"
        );
        thread::sleep(Duration::from_millis(50));
    }
}
