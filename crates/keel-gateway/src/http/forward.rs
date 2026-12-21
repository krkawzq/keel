//! A client socket moves to the successor only at an HTTP request boundary.
//! Once the first byte has been relayed the connection is never retried.
use super::*;
use crate::ingress::handoff::HttpRoute;
use std::os::fd::FromRawFd;

// Queued requests normally retain only parsed headers and read-ahead.
// A request already uploading at the cut retains its existing admission budget.
pub(super) async fn select(
    gate: &crate::GatewayHandoff,
    pin: bool,
    client: &mut TcpStream,
    fd: &AsyncFd,
    config: &HttpConfig,
    state: &ServerState,
    surface: Surface,
) -> io::Result<Option<HttpRoute>> {
    let mut stop = state.shutdown.waiter();
    let mut route = std::pin::pin!(gate.http_route(pin, config.max_concurrent_requests));
    let select = std::future::poll_fn(|cx| {
        if stop.poll_triggered(cx).is_ready() {
            return Poll::Ready(None);
        }
        route.as_mut().poll(cx).map(Some)
    });
    let err =
        match await_with_disconnect(keel_runtime::timeout(Duration::from_secs(30), select), fd)
            .await?
        {
            None | Some(Ok(None)) => return Ok(None),
            Some(Ok(Some(Ok(route)))) => return Ok(Some(route)),
            Some(Ok(Some(Err(e)))) => e,
            Some(Err(_)) => {
                ApiError::timeout("handoff_wait_timeout", "gateway handoff wait timed out")
            }
        };
    let (status, body) = encode_error_json(surface, &err);
    write_immediate(
        client,
        fd,
        status,
        CONTENT_TYPE_JSON,
        &body,
        false,
        ResponseHeaders::default(),
        config.write_timeout,
    )
    .await?;
    Ok(None)
}

async fn connect(addr: SocketAddr) -> io::Result<(TcpStream, AsyncFd)> {
    let family = if addr.is_ipv4() {
        libc::AF_INET
    } else {
        libc::AF_INET6
    };
    // SAFETY: all address structures are initialized for their native family.
    // The stream takes sole ownership as soon as socket succeeds.
    let (socket, result) = unsafe {
        let raw = libc::socket(
            family,
            libc::SOCK_STREAM | libc::SOCK_CLOEXEC | libc::SOCK_NONBLOCK,
            0,
        );
        if raw < 0 {
            return Err(io::Error::last_os_error());
        }
        let socket = TcpStream::from_raw_fd(raw);
        let result = super::listener::with_address(addr, |ptr, len| libc::connect(raw, ptr, len));
        (socket, result)
    };
    if result != 0 {
        let e = io::Error::last_os_error();
        if e.raw_os_error() != Some(libc::EINPROGRESS) {
            return Err(e);
        }
    }
    let fd = AsyncFd::new(socket.as_raw_fd(), Interest::READABLE | Interest::WRITABLE)?;
    if result != 0 {
        fd.writable().await?.clear_ready();
        if let Some(e) = socket.take_error()? {
            return Err(e);
        }
        socket.peer_addr()?;
    }
    socket.set_nodelay(true)?;
    Ok((socket, fd))
}

type BufferedUpload = (Vec<u8>, Permit, InflightGuard);
type Initial = (Vec<u8>, Option<BufferedUpload>, Vec<u8>);

async fn pump(
    mut from: &TcpStream,
    input: &AsyncFd,
    mut to: &TcpStream,
    output: &AsyncFd,
    initial: Option<Initial>,
    timeout: Duration,
) -> io::Result<()> {
    let mut buffer = vec![0; 32 << 10];
    let mut burst = 0usize;
    let uploading = initial.is_some();
    let mut initial = initial.into_iter().flat_map(|(wire, buffered, tail)| {
        [
            Some((wire, None)),
            buffered.map(|(body, permit, slot)| (body, Some((permit, slot)))),
            Some((tail, None)),
        ]
        .into_iter()
        .flatten()
    });
    loop {
        // Keep the old admission charge until the buffered body leaves memory.
        let data = initial.next();
        let mut bytes = if let Some((data, _)) = &data {
            data.as_slice()
        } else {
            match from.read(&mut buffer) {
                Ok(0) => return Ok(()),
                Ok(n) => &buffer[..n],
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    input.readable().await?.clear_ready();
                    continue;
                }
                Err(e) => return Err(e),
            }
        };
        let deadline = (!timeout.is_zero()).then(|| keel_runtime::now() + timeout);
        while !bytes.is_empty() {
            if deadline.is_some_and(|at| keel_runtime::now() >= at) {
                return Err(io::ErrorKind::TimedOut.into());
            }
            const QUANTUM: usize = 256 << 10;
            match to.write(&bytes[..bytes.len().min(QUANTUM - burst)]) {
                Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
                Ok(n) => {
                    bytes = &bytes[n..];
                    burst += n;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    let writable = async {
                        if let Some(at) = deadline {
                            keel_runtime::timeout_at(at, output.writable())
                                .await
                                .map_err(|_| io::ErrorKind::TimedOut)?
                        } else {
                            output.writable().await
                        }
                    };
                    if uploading {
                        // This pump owns the client read registration, including
                        // while the successor cannot consume the upload.
                        let Some(ready) = await_with_disconnect(writable, input).await? else {
                            return Ok(());
                        };
                        ready?.clear_ready();
                    } else {
                        writable.await?.clear_ready();
                    }
                }
                Err(e) => return Err(e),
            }
            if burst >= QUANTUM {
                keel_runtime::yield_now().await;
                burst = 0;
            }
        }
    }
}

pub(super) async fn relay(
    target: SocketAddr,
    client: &mut TcpStream,
    fd: &AsyncFd,
    head: &ParsedHttpHead,
    uploaded: Option<BufferedUpload>,
    tail: Vec<u8>,
    config: &HttpConfig,
) -> io::Result<()> {
    let result = await_with_disconnect(
        keel_runtime::timeout(Duration::from_secs(3), connect(target)),
        fd,
    )
    .await?;
    let (remote, remote_fd) = match result {
        None => return Ok(()),
        Some(Ok(Ok(pair))) => pair,
        _ => {
            obs::count("gateway_forward_connect_failures_total", 1);
            write_immediate(
                client,
                fd,
                502,
                CONTENT_TYPE_JSON,
                br#"{"error":{"code":"gateway_forward_failed","message":"gateway unavailable"}}"#,
                false,
                ResponseHeaders::default(),
                config.write_timeout,
            )
            .await?;
            if uploaded.is_none() {
                close_rejected_upload(client, fd, head, tail.len()).await;
            }
            return Ok(());
        }
    };
    let mut wire = format!(
        "{} {} {}\r\n",
        head.method,
        head.path,
        if head.http10 { "HTTP/1.0" } else { "HTTP/1.1" }
    );
    for (name, value) in &head.headers {
        if uploaded.is_some()
            && ["content-length", "transfer-encoding", "trailer", "expect"]
                .iter()
                .any(|h| name.eq_ignore_ascii_case(h))
        {
            continue;
        }
        wire.push_str(name);
        wire.push(':');
        wire.push_str(value);
        wire.push_str("\r\n");
    }
    if let Some((body, _, _)) = &uploaded {
        wire.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    wire.push_str("\r\n");
    obs::count("gateway_forward_connections_total", 1);
    let buffered = tail.len();
    let uploading = uploaded.is_none();

    let first = (wire.into_bytes(), uploaded, tail);
    let result = duplex(client, fd, &remote, &remote_fd, first, config.write_timeout).await;
    if uploading && result.is_ok() {
        // The successor may reject before the upload has finished. The
        // downstream FIN and bounded drain protect the response from a reset.
        close_rejected_upload(client, fd, head, buffered).await;
    }
    result
}

async fn duplex(
    client: &TcpStream,
    fd: &AsyncFd,
    remote: &TcpStream,
    remote_fd: &AsyncFd,
    first: Initial,
    timeout: Duration,
) -> io::Result<()> {
    let mut up = std::pin::pin!(pump(client, fd, remote, remote_fd, Some(first), timeout));
    let mut down = std::pin::pin!(pump(remote, remote_fd, client, fd, None, timeout));
    // Poll both directions so early rejections and 100 Continue can
    // reach the caller even while upload writes are blocked.
    enum End {
        Response(io::Result<()>),
        Upload(io::Result<()>),
    }
    let completed = std::future::poll_fn(|cx| {
        if let Poll::Ready(r) = down.as_mut().poll(cx) {
            return Poll::Ready(End::Response(r));
        }
        up.as_mut().poll(cx).map(End::Upload)
    })
    .await;
    match completed {
        End::Response(result) => result,
        End::Upload(result) => {
            if let Err(e) = &result
                && !matches!(
                    e.kind(),
                    io::ErrorKind::BrokenPipe | io::ErrorKind::ConnectionReset
                )
            {
                return result;
            }
            // Forward FIN promptly for cancellation. A FIN also permits a
            // response already in flight, so allow a bounded drain on this leg.
            let _ = remote.shutdown(std::net::Shutdown::Write);
            keel_runtime::timeout(Duration::from_millis(250), down)
                .await
                .unwrap_or(result)
        }
    }
}

#[cfg(test)]
mod tests;
