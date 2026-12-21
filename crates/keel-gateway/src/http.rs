//! Native HTTP/1.1 + SSE ingress built directly on `keel-runtime::AsyncFd`.
//!
//! Zero external HTTP runtime dependencies: keeps all gateway I/O on `keel-runtime` loops,
//! supports Content-Length & Chunked Transfer Encoding (with RFC 9112 trailers), Keep-Alive,
//! CORS preflight, `/health` & `/ready` probes, SSE streaming, write timeouts, graceful drain,
//! and immediate disconnect detection wired into [`CancelGuard`].

mod access;
mod forward;
mod listener;
use crate::ingress::handoff::HttpRoute;
mod sse;
use access::Access;
pub(crate) use access::Prepared;
pub use access::RequestContext;
use keel_observability as obs;
pub use sse::{SseExtension, SseFields, SseMetadata};

use std::collections::HashMap;
use std::future::Future;
use std::io::{self, IoSlice, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::task::{Poll, Waker};
use std::time::{Duration, Instant};

use keel_protocol::{ApiError, Surface};
use keel_response::{CONTENT_TYPE_JSON, encode_error_json};
use keel_router::EncodedChunk;
use keel_runtime::sync::mpsc;
use keel_runtime::{AsyncFd, Interest, spawn_local};
use parking_lot::Mutex;

use crate::admission::{Budget, Permit, RequestLimits};
use crate::endpoints::{encode_health, encode_models};
use crate::lifecycle::CancelGuard;

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + 'a>>;

const MAX_CHUNK_LINE_BYTES: usize = 4096;
const KEEP_ALIVE_BUF_SHRINK_THRESHOLD: usize = 256 << 10;
const KEEP_ALIVE_BUF_BASE_CAPACITY: usize = 4096;
const ACCEPT_ERR_BACKOFF: Duration = Duration::from_millis(50);

/// Configuration for the HTTP/1.1 gateway server.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct HttpConfig {
    #[serde(skip)]
    pub admission: RequestLimits,
    #[serde(skip)]
    pub bind: SocketAddr,
    pub max_body_bytes: usize,
    pub max_header_bytes: usize,
    pub max_concurrent_requests: usize,
    /// Maximum number of simultaneously open client TCP connections (`0` disables the cap).
    pub max_connections: usize,
    /// Timeout for reading HTTP request headers (`Duration::ZERO` disables).
    pub header_read_timeout: Duration,
    /// Timeout for reading HTTP request body (`Duration::ZERO` disables).
    pub body_read_timeout: Duration,
    /// Timeout for writing response bytes to a client socket (`Duration::ZERO` disables).
    pub write_timeout: Duration,
    /// Send an SSE comment while waiting between events. Zero disables it.
    pub sse_keepalive_interval: Duration,
    /// Idle timeout awaiting the next request on a keep-alive connection (`Duration::ZERO` disables).
    pub idle_timeout: Duration,
    /// Maximum time `HttpServer::serve` waits for in-flight connections to finish on shutdown.
    pub shutdown_drain_timeout: Duration,
    /// Optional `Access-Control-Allow-Origin` header value enabling CORS headers & `OPTIONS` preflight.
    pub cors_allow_origin: Option<String>,
    /// Accept W3C trace links only behind a proxy that replaces inbound trace headers.
    pub trust_traceparent: bool,
}

impl Default for HttpConfig {
    fn default() -> Self {
        Self {
            admission: RequestLimits::default(),
            bind: "0.0.0.0:8000".parse().unwrap(),
            max_body_bytes: 64 << 20,
            max_header_bytes: 64 << 10,
            max_concurrent_requests: 4096,
            max_connections: 4096,
            header_read_timeout: Duration::from_secs(30),
            body_read_timeout: Duration::from_secs(60),
            write_timeout: Duration::from_secs(30),
            sse_keepalive_interval: Duration::from_secs(15),
            idle_timeout: Duration::from_secs(60),
            shutdown_drain_timeout: Duration::from_secs(15),
            cors_allow_origin: None,
            trust_traceparent: false,
        }
    }
}

/// Parsed inbound HTTP API request handed to [`GatewayHandler`].
#[derive(Debug, Clone)]
pub struct HttpApiRequest {
    pub context: RequestContext,
    pub surface: Surface,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

/// Response returned by [`GatewayHandler`] to the HTTP connection loop.
pub enum GatewayResponse {
    /// Complete response body sent with `Content-Length`.
    Immediate {
        status: u16,
        content_type: String,
        body: Vec<u8>,
    },
    /// Streaming response (typically `text/event-stream`) driven by encoded chunks arriving
    /// directly from a Decode Node Master over `keel-link`. Dropping `cancel_guard` without
    /// disarming cancels the upstream request immediately on client disconnect.
    Stream {
        status: u16,
        content_type: String,
        chunks: mpsc::Receiver<EncodedChunk>,
        cancel_guard: CancelGuard,
    },
}

/// Model/deployment assembly hook invoked by [`HttpServer`] for every validated API request.
pub trait GatewayHandler: Send + Sync + 'static {
    fn models(&self) -> Vec<String>;

    /// Share a gate between HTTP admission and the generation pipeline.
    fn handoff(&self) -> Option<crate::GatewayHandoff> {
        None
    }

    /// Freeze dynamic route defaults once before admission and upload.
    fn prepare_headers(&self, _headers: &mut Vec<(String, String)>) {}

    /// Select a service tier from headers before accepting an upload.
    fn admission_tier<'a>(&'a self, _headers: &'a [(String, String)]) -> &'a str {
        ""
    }

    /// Expose only tiers matched against a server-controlled catalogue.
    fn observed_tier<'a>(&'a self, _headers: &'a [(String, String)]) -> Option<&'a str> {
        None
    }

    /// Opt in to socket-level generation metrics using the handler's own tier selection.
    fn delivery_group<'a>(
        &'a self,
        _headers: &'a [(String, String)],
    ) -> Option<(&'a crate::DeliveryMetrics, &'a str)> {
        None
    }

    fn handle<'a>(&'a self, req: HttpApiRequest) -> BoxFuture<'a, GatewayResponse>;
}

/// Lightweight broadcast signal waking idle connections on server shutdown and waking the
/// drain loop as soon as all active connections exit.
///
/// Waiters register through an RAII [`NotifyWaiter`] guard keyed by a unique `u64` slot so
/// re-polls overwrite their own entry and dropping the future always removes the waker.
struct NotifySignal {
    triggered: AtomicBool,
    next_id: AtomicU64,
    waiters: Mutex<HashMap<u64, Waker>>,
}

impl Default for NotifySignal {
    fn default() -> Self {
        Self {
            triggered: AtomicBool::new(false),
            next_id: AtomicU64::new(1),
            waiters: Mutex::new(HashMap::new()),
        }
    }
}

impl NotifySignal {
    fn is_triggered(&self) -> bool {
        self.triggered.load(Ordering::Acquire)
    }

    fn trigger(&self) {
        self.triggered.store(true, Ordering::Release);
        let waiters = std::mem::take(&mut *self.waiters.lock());
        for (_, w) in waiters {
            w.wake();
        }
    }

    fn notify_all(&self) {
        let waiters = std::mem::take(&mut *self.waiters.lock());
        for (_, w) in waiters {
            w.wake();
        }
    }

    fn waiter(&self) -> NotifyWaiter<'_> {
        NotifyWaiter {
            signal: self,
            id: None,
        }
    }

    #[cfg(test)]
    fn waiter_count(&self) -> usize {
        self.waiters.lock().len()
    }
}

struct NotifyWaiter<'a> {
    signal: &'a NotifySignal,
    id: Option<u64>,
}

impl NotifyWaiter<'_> {
    fn poll_triggered(&mut self, cx: &mut std::task::Context<'_>) -> Poll<()> {
        if self.signal.is_triggered() {
            self.unregister();
            return Poll::Ready(());
        }
        self.register_waker(cx.waker());
        if self.signal.is_triggered() {
            self.unregister();
            return Poll::Ready(());
        }
        Poll::Pending
    }

    fn register_waker(&mut self, waker: &Waker) {
        let id = *self
            .id
            .get_or_insert_with(|| self.signal.next_id.fetch_add(1, Ordering::Relaxed));
        let candidate = waker.clone();
        let previous = self.signal.waiters.lock().insert(id, candidate);
        drop(previous);
    }

    fn unregister(&mut self) {
        if let Some(id) = self.id.take() {
            let previous = self.signal.waiters.lock().remove(&id);
            drop(previous);
        }
    }
}

impl Drop for NotifyWaiter<'_> {
    fn drop(&mut self) {
        self.unregister();
    }
}

struct ServerState {
    admission: Budget,
    sse_extension: Option<Arc<dyn SseExtension>>,
    inflight: Arc<AtomicUsize>,
    connections: Arc<AtomicUsize>,
    active_connections: AtomicUsize,
    shutdown: NotifySignal,
    force_close: NotifySignal,
    drain: NotifySignal,
    readiness: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
}

impl ServerState {
    fn is_ready(&self) -> bool {
        self.readiness.as_ref().is_none_or(|check| check())
    }
}

struct ConnectionGuard(Arc<ServerState>);

impl Drop for ConnectionGuard {
    fn drop(&mut self) {
        self.0.connections.fetch_sub(1, Ordering::AcqRel);
        if self.0.active_connections.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.0.drain.notify_all();
        }
    }
}

/// Requests retain a consistent read/write policy throughout an upload and response.
#[derive(Clone)]
pub struct HttpRuntime(Arc<parking_lot::RwLock<Arc<HttpConfig>>>);
impl HttpRuntime {
    pub fn validate(cfg: &HttpConfig) -> Result<(), String> {
        if cfg.max_concurrent_requests == 0 {
            return Err("HTTP max_concurrent_requests must be positive".into());
        }
        if cfg
            .cors_allow_origin
            .as_deref()
            .is_some_and(|v| !is_valid_header_value(v))
        {
            return Err("CORS origin contains invalid HTTP header bytes".into());
        }
        for d in [
            cfg.header_read_timeout,
            cfg.body_read_timeout,
            cfg.write_timeout,
            cfg.sse_keepalive_interval,
            cfg.idle_timeout,
            cfg.shutdown_drain_timeout,
        ] {
            if Instant::now().checked_add(d).is_none() {
                return Err("HTTP timeout out of range".into());
            }
        }
        Ok(())
    }
    pub fn install(&self, config: HttpConfig) -> Result<(), String> {
        Self::validate(&config)?;
        *self.0.write() = Arc::new(config);
        Ok(())
    }
    fn snapshot(&self) -> Arc<HttpConfig> {
        self.0.read().clone()
    }
}

/// Native `keel-runtime` HTTP/1.1 server handle.
pub struct HttpServer {
    inflight: Arc<AtomicUsize>,
    connections: Arc<AtomicUsize>,
    admission: Budget,
    sse_extension: Option<Arc<dyn SseExtension>>,
    listener: TcpListener,
    local_addr: SocketAddr,
    config: HttpRuntime,
    readiness_check: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
}

impl HttpServer {
    pub fn bind(config: HttpConfig) -> io::Result<Self> {
        Self::from_listener(TcpListener::bind(config.bind)?, config)
    }

    /// Independent accept queues sharing request and connection limits and live settings.
    pub fn bind_workers(config: HttpConfig, workers: usize) -> io::Result<Vec<Self>> {
        match workers {
            0 => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "HTTP needs at least one worker",
                ));
            }
            1 => return Ok(vec![Self::bind(config)?]),
            _ => {}
        }
        let first = Self::from_listener(listener::reuse_port(config.bind)?, config)?;
        let mut servers = vec![first];
        for _ in 1..workers {
            let first = &servers[0];
            servers.push(Self {
                listener: listener::reuse_port(first.local_addr)?,
                local_addr: first.local_addr,
                config: first.config.clone(),
                inflight: first.inflight.clone(),
                connections: first.connections.clone(),
                admission: first.admission.clone(),
                sse_extension: None,
                readiness_check: None,
            });
        }
        Ok(servers)
    }

    fn from_listener(listener: TcpListener, config: HttpConfig) -> io::Result<Self> {
        HttpRuntime::validate(&config)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        let admission = config
            .admission
            .budget(Some(config.max_concurrent_requests as u64))
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        listener.set_nonblocking(true)?;
        let local_addr = listener.local_addr()?;
        Ok(Self {
            inflight: Arc::default(),
            connections: Arc::default(),
            sse_extension: None,
            admission,
            listener,
            local_addr,
            config: HttpRuntime(Arc::new(parking_lot::RwLock::new(Arc::new(config)))),
            readiness_check: None,
        })
    }

    /// Install an application protocol before accepting connections.
    pub fn with_sse_extension(mut self, extension: Option<Arc<dyn SseExtension>>) -> Self {
        self.sse_extension = extension;
        self
    }

    pub fn enable_runtime(&mut self, live: &crate::admission::LiveAdmission) -> HttpRuntime {
        self.admission = live.http.clone();
        self.config.clone()
    }

    /// Registers an optional readiness probe invoked by `GET`/`HEAD /ready`.
    /// When omitted, `/ready` returns `200 OK` by default.
    pub fn with_readiness_check<F>(mut self, check: F) -> Self
    where
        F: Fn() -> bool + Send + Sync + 'static,
    {
        self.readiness_check = Some(Arc::new(check));
        self
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Runs the accept loop on the current `keel-runtime` event loop until `shutdown` resolves,
    /// then stops accepting new connections and waits up to `shutdown_drain_timeout` for in-flight
    /// connections to complete.
    pub async fn serve<H: GatewayHandler>(
        self,
        handler: Arc<H>,
        mut shutdown: impl Future<Output = ()> + Unpin,
    ) -> io::Result<()> {
        let async_fd = AsyncFd::new(self.listener.as_raw_fd(), Interest::READABLE)?;
        let config = self.config;
        let state = Arc::new(ServerState {
            admission: self.admission,
            sse_extension: self.sse_extension,
            inflight: self.inflight,
            connections: self.connections,
            active_connections: AtomicUsize::new(0),
            shutdown: NotifySignal::default(),
            force_close: NotifySignal::default(),
            drain: NotifySignal::default(),
            readiness: self.readiness_check,
        });

        static CONNECTIONS: AtomicU64 = AtomicU64::new(1);
        let mut last_warning = None::<Instant>;
        let mut suppressed = 0u64;
        let mut warn = |event: &'static str, connection: Option<u64>, err: Option<&io::Error>| {
            if !obs::enabled() {
                return;
            }
            if last_warning.is_some_and(|since| since.elapsed() < Duration::from_secs(1)) {
                suppressed = suppressed.saturating_add(1);
                return;
            }
            last_warning = Some(Instant::now());
            let mut warning = obs::Event::new("gateway", event)
                .warn()
                .num("suppressed", std::mem::take(&mut suppressed));
            if let Some(id) = connection {
                warning = warning.num("connection_id", id);
            }
            if let Some(code) = err.and_then(io::Error::raw_os_error) {
                warning = warning.num("errno", code as u64);
            }
            warning.emit();
        };
        loop {
            let mut accept_ready = std::pin::pin!(async_fd.readable());
            let accepted = std::future::poll_fn(|cx| {
                if Pin::new(&mut shutdown).poll(cx).is_ready() {
                    return Poll::Ready(Ok(None));
                }
                match accept_ready.as_mut().poll(cx) {
                    Poll::Ready(Ok(guard)) => Poll::Ready(Ok(Some(guard))),
                    Poll::Ready(Err(e)) => Poll::Ready(Err(e)),
                    Poll::Pending => Poll::Pending,
                }
            })
            .await?;

            let Some(mut guard) = accepted else {
                break;
            };

            let mut need_backoff = false;
            for attempt in 0..=64 {
                if attempt == 64 {
                    keel_runtime::yield_now().await;
                    break;
                }
                match self.listener.accept() {
                    Ok((stream, _peer)) => {
                        let connection_id = CONNECTIONS.fetch_add(1, Ordering::Relaxed);
                        let prev = state.connections.fetch_add(1, Ordering::AcqRel);
                        let cap = config.0.read().max_connections;
                        if cap > 0 && prev >= cap {
                            state.connections.fetch_sub(1, Ordering::AcqRel);
                            obs::count("http_connection_limit_total", 1);
                            warn("connection.limit", Some(connection_id), None);
                            drop(stream);
                            continue;
                        }
                        if let Err(err) = stream.set_nonblocking(true) {
                            warn("connection.setup_failed", Some(connection_id), Some(&err));
                            obs::count("http_socket_setup_errors_total", 1);
                            state.connections.fetch_sub(1, Ordering::AcqRel);
                            continue;
                        }
                        let _ = stream.set_nodelay(true);
                        let handler = handler.clone();
                        let config = config.clone();
                        state.active_connections.fetch_add(1, Ordering::AcqRel);
                        let conn_guard = ConnectionGuard(state.clone());
                        drop(spawn_local(async move {
                            let owner = conn_guard.0.clone();
                            let mut stop = owner.force_close.waiter();
                            let mut connection = std::pin::pin!(handle_connection(
                                stream,
                                handler,
                                config,
                                conn_guard,
                                connection_id
                            ));
                            let result = std::future::poll_fn(|cx| {
                                // Each detached task stays on this loop. A single registration
                                // also covers a request blocked on an unrelated upstream fd.
                                if stop.id.is_none() {
                                    stop.register_waker(cx.waker());
                                }
                                if owner.force_close.is_triggered() {
                                    return Poll::Ready(Ok(()));
                                }
                                connection.as_mut().poll(cx)
                            })
                            .await;
                            if result.is_err() {
                                obs::count("http_connection_errors_total", 1);
                            }
                        }));
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        guard.clear_ready();
                        break;
                    }
                    Err(e)
                        if matches!(
                            e.kind(),
                            io::ErrorKind::Interrupted
                                | io::ErrorKind::ConnectionAborted
                                | io::ErrorKind::ConnectionReset
                        ) =>
                    {
                        continue;
                    }
                    Err(e) => {
                        guard.clear_ready();
                        // Back off on fd exhaustion (`EMFILE`/`ENFILE`) or transient accept errors
                        // so the event loop does not busy-spin at 100% CPU.
                        obs::count("http_accept_errors_total", 1);
                        warn("connection.accept_failed", None, Some(&e));
                        need_backoff = true;
                        break;
                    }
                }
            }

            if need_backoff {
                let mut sleep_fut = std::pin::pin!(keel_runtime::sleep(ACCEPT_ERR_BACKOFF));
                let stopped = std::future::poll_fn(|cx| {
                    if Pin::new(&mut shutdown).poll(cx).is_ready() {
                        return Poll::Ready(true);
                    }
                    if sleep_fut.as_mut().poll(cx).is_ready() {
                        return Poll::Ready(false);
                    }
                    Poll::Pending
                })
                .await;
                if stopped {
                    break;
                }
            }
        }

        // Stop accepting new sockets and wake idle keep-alive connections so only active
        // requests remain to drain.
        drop(async_fd);
        drop(self.listener);
        state.shutdown.trigger();
        let config = config.snapshot();

        if state.active_connections.load(Ordering::Acquire) > 0
            && !config.shutdown_drain_timeout.is_zero()
        {
            let mut drain_waiter = state.drain.waiter();
            let drain_fut = std::future::poll_fn(|cx| {
                if state.active_connections.load(Ordering::Acquire) == 0 {
                    return Poll::Ready(());
                }
                drain_waiter.register_waker(cx.waker());
                if state.active_connections.load(Ordering::Acquire) == 0 {
                    Poll::Ready(())
                } else {
                    Poll::Pending
                }
            });
            let _ = keel_runtime::timeout(config.shutdown_drain_timeout, drain_fut).await;
        }
        // A runtime can outlive its HTTP service. Wake connections that never
        // saw another byte during drain, even with socket deadlines disabled.
        state.force_close.trigger();

        Ok(())
    }
}

struct ParsedHttpHead {
    http10: bool,
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    content_length: Option<usize>,
    chunked: bool,
    keep_alive: bool,
    expect_continue: bool,
}

impl ParsedHttpHead {
    fn has_body(&self) -> bool {
        self.chunked || self.content_length.is_some_and(|cl| cl > 0)
    }
}

/// Send FIN after the rejection, then allow an upload already on the wire
/// to leave the receive queue. Closing with unread data can reset the TCP
/// connection and hide a complete 429 or 503 from the client.
async fn close_rejected_upload(
    stream: &mut TcpStream,
    async_fd: &AsyncFd,
    head: &ParsedHttpHead,
    buffered: usize,
) {
    const LIMIT: usize = 64 * 1024;
    let mut left = if head.chunked {
        LIMIT
    } else {
        head.content_length
            .unwrap_or_default()
            .saturating_sub(buffered)
            .min(LIMIT)
    };
    if left == 0 || stream.shutdown(std::net::Shutdown::Write).is_err() {
        return;
    }
    let _ = keel_runtime::timeout(Duration::from_millis(25), async {
        let mut scratch = [0; 2048];
        while left != 0 {
            let len = scratch.len().min(left);
            match stream.read(&mut scratch[..len]) {
                Ok(0) => break,
                Ok(n) => left -= n,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    let Ok(mut guard) = async_fd.readable().await else {
                        break;
                    };
                    guard.clear_ready();
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
    })
    .await;
}

#[derive(Debug)]
enum HttpReadError {
    Admission(Surface),
    BadRequest(&'static str),
    NotImplemented(&'static str),
    HeadersTooLarge,
    PayloadTooLarge,
    Timeout,
    Io(io::Error),
}

enum ReadError {
    TimedOut,
    Shutdown,
    Io(io::Error),
}

impl From<io::Error> for HttpReadError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

#[derive(Default)]
struct ResponseHeaders<'a> {
    access: Option<&'a mut Access>,
    allow: Option<&'a str>,
    cors_origin: Option<&'a str>,
    cors_preflight: bool,
    omit_body: bool,
}

async fn handle_connection<H: GatewayHandler>(
    mut stream: TcpStream,
    handler: Arc<H>,
    runtime: HttpRuntime,
    conn_guard: ConnectionGuard,
    connection_id: u64,
) -> io::Result<()> {
    let state = conn_guard.0.clone();
    let handoff = handler.handoff();
    let async_fd = AsyncFd::new(stream.as_raw_fd(), Interest::READABLE | Interest::WRITABLE)?;
    let mut read_buf = Vec::with_capacity(KEEP_ALIVE_BUF_BASE_CAPACITY);
    let mut keep_alive_idle = false;
    let mut requests = 0u32;

    loop {
        if requests == 32 {
            keel_runtime::yield_now().await;
            requests = 0;
        }
        requests += 1;
        if state.shutdown.is_triggered() {
            return Ok(());
        }
        if keep_alive_idle
            && read_buf.is_empty()
            && read_buf.capacity() > KEEP_ALIVE_BUF_SHRINK_THRESHOLD
        {
            read_buf = Vec::with_capacity(KEEP_ALIVE_BUF_BASE_CAPACITY);
        }

        let config = runtime.snapshot();
        let mut start = Instant::now();
        let mut head = match read_http_head(
            &mut stream,
            &async_fd,
            &mut read_buf,
            &config,
            &state.shutdown,
            keep_alive_idle,
            &mut start,
        )
        .await
        {
            Ok(Some(head)) => head,
            Ok(None) => return Ok(()),
            Err(HttpReadError::Io(err)) if read_buf.is_empty() => return Err(err),
            Err(err) => {
                let mut access = Access::start(start, connection_id, "", "", None, None);
                access.read_error("http_headers", &err);
                write_read_error(
                    &mut stream,
                    &async_fd,
                    &config,
                    Surface::Chat,
                    err,
                    &mut access,
                )
                .await?;
                return Ok(());
            }
        };
        keep_alive_idle = true;

        let path = normalize_request_path(&head.path);
        let route_surface = match path {
            "/v1/chat/completions" => Some(Surface::Chat),
            "/v1/responses" => Some(Surface::Responses),
            "/v1/messages" => Some(Surface::Messages),
            "/v1/messages/count_tokens" => Some(Surface::CountTokens),
            _ => None,
        };

        if let Some(gate) = handoff.as_ref().filter(|h| h.queueing())
            && path != "/health"
        {
            match forward::select(
                gate,
                false,
                &mut stream,
                &async_fd,
                &config,
                &state,
                route_surface.unwrap_or(Surface::Chat),
            )
            .await?
            {
                Some(HttpRoute::Local(_)) => (),
                Some(HttpRoute::Forward(target)) => {
                    return forward::relay(
                        target,
                        &mut stream,
                        &async_fd,
                        &head,
                        None,
                        read_buf,
                        &config,
                    )
                    .await;
                }
                None => {
                    close_rejected_upload(&mut stream, &async_fd, &head, read_buf.len()).await;
                    return Ok(());
                }
            }
        }
        // The successor negotiates extensions and defaults independently.
        let original_headers = handoff
            .as_ref()
            .filter(|h| h.forwarding_enabled() && route_surface.is_some())
            .map(|_| head.headers.clone());
        let metadata = match &state.sse_extension {
            Some(extension) => extension.negotiate(route_surface, &mut head.headers),
            None => Ok(None),
        };
        handler.prepare_headers(&mut head.headers);
        let cors_origin = config.cors_allow_origin.as_deref();
        let parent = if config.trust_traceparent {
            access::traceparent(&head.headers)
        } else {
            None
        };
        let tier = if obs::enabled() {
            handler.observed_tier(&head.headers)
        } else {
            None
        };
        let mut access = Access::start(start, connection_id, &head.method, path, parent, tier);
        if head
            .content_length
            .is_some_and(|cl| cl > config.max_body_bytes)
        {
            let err = HttpReadError::PayloadTooLarge;
            access.read_error("http_headers", &err);
            write_read_error(
                &mut stream,
                &async_fd,
                &config,
                route_surface.unwrap_or(Surface::Chat),
                err,
                &mut access,
            )
            .await?;
            return Ok(());
        }
        let shutting_down = state.shutdown.is_triggered();
        let keep_alive = head.keep_alive && !shutting_down;

        // 1. CORS / HTTP OPTIONS preflight before reading any request body.
        if head.method == "OPTIONS" {
            let allow = allowed_methods_for_path(path);
            let Some(allow) = allow.or_else(|| cors_origin.map(|_| "GET, POST, HEAD, OPTIONS"))
            else {
                let err = ApiError::not_found("not_found", format!("unknown endpoint: {path}"));
                let (status, body) = encode_error_json(Surface::Chat, &err);
                let ka = keep_alive && !head.has_body();
                write_immediate(
                    &mut stream,
                    &async_fd,
                    status,
                    CONTENT_TYPE_JSON,
                    &body,
                    ka,
                    ResponseHeaders {
                        access: Some(&mut access),
                        cors_origin,
                        ..Default::default()
                    },
                    config.write_timeout,
                )
                .await?;
                if !ka {
                    return Ok(());
                }
                continue;
            };
            let ka = keep_alive && !head.has_body();
            write_immediate(
                &mut stream,
                &async_fd,
                204,
                CONTENT_TYPE_JSON,
                &[],
                ka,
                ResponseHeaders {
                    access: Some(&mut access),
                    allow: Some(allow),
                    cors_origin,
                    cors_preflight: cors_origin.is_some(),
                    omit_body: true,
                },
                config.write_timeout,
            )
            .await?;
            if !ka {
                return Ok(());
            }
            continue;
        }

        // 2. Non-generation probes and model discovery (`/health`, `/ready`, `/v1/models`).
        if path == "/health" {
            let ka = keep_alive && !head.has_body();
            if head.method == "GET" || head.method == "HEAD" {
                let body = encode_health();
                write_immediate(
                    &mut stream,
                    &async_fd,
                    200,
                    CONTENT_TYPE_JSON,
                    &body,
                    ka,
                    ResponseHeaders {
                        access: Some(&mut access),
                        cors_origin,
                        omit_body: head.method == "HEAD",
                        ..Default::default()
                    },
                    config.write_timeout,
                )
                .await?;
            } else {
                let err = ApiError::method_not_allowed("GET or HEAD required for /health");
                let (status, body) = encode_error_json(Surface::Chat, &err);
                write_immediate(
                    &mut stream,
                    &async_fd,
                    status,
                    CONTENT_TYPE_JSON,
                    &body,
                    ka,
                    ResponseHeaders {
                        access: Some(&mut access),
                        allow: Some("GET, HEAD, OPTIONS"),
                        cors_origin,
                        ..Default::default()
                    },
                    config.write_timeout,
                )
                .await?;
            }
            if !ka {
                return Ok(());
            }
            continue;
        }

        if path == "/ready" {
            let ka = keep_alive && !head.has_body();
            if head.method == "GET" || head.method == "HEAD" {
                let (status, body): (u16, &[u8]) =
                    if state.is_ready() && handoff.as_ref().is_none_or(|h| h.accepting()) {
                        (200, br#"{"status":"ready"}"#)
                    } else {
                        (503, br#"{"status":"not_ready"}"#)
                    };
                write_immediate(
                    &mut stream,
                    &async_fd,
                    status,
                    CONTENT_TYPE_JSON,
                    body,
                    ka,
                    ResponseHeaders {
                        access: Some(&mut access),
                        cors_origin,
                        omit_body: head.method == "HEAD",
                        ..Default::default()
                    },
                    config.write_timeout,
                )
                .await?;
            } else {
                let err = ApiError::method_not_allowed("GET or HEAD required for /ready");
                let (status, body) = encode_error_json(Surface::Chat, &err);
                write_immediate(
                    &mut stream,
                    &async_fd,
                    status,
                    CONTENT_TYPE_JSON,
                    &body,
                    ka,
                    ResponseHeaders {
                        access: Some(&mut access),
                        allow: Some("GET, HEAD, OPTIONS"),
                        cors_origin,
                        ..Default::default()
                    },
                    config.write_timeout,
                )
                .await?;
            }
            if !ka {
                return Ok(());
            }
            continue;
        }

        // Check every request, including the next upload on an idle connection.
        // Dispatch checks again after reading the body to close the upload race.
        let _request = match handoff.as_ref().map(|h| h.admit_http()).transpose() {
            Ok(permit) => permit,
            Err(error) => {
                access.context.api_error("http_admission", &error);
                let (status, body) =
                    encode_error_json(route_surface.unwrap_or(Surface::Chat), &error);
                write_immediate(
                    &mut stream,
                    &async_fd,
                    status,
                    CONTENT_TYPE_JSON,
                    &body,
                    false,
                    ResponseHeaders {
                        access: Some(&mut access),
                        cors_origin,
                        omit_body: head.method == "HEAD",
                        ..Default::default()
                    },
                    config.write_timeout,
                )
                .await?;
                close_rejected_upload(&mut stream, &async_fd, &head, read_buf.len()).await;
                return Ok(());
            }
        };
        if path == "/v1/models" {
            let ka = keep_alive && !head.has_body();
            if head.method == "GET" {
                let body = encode_models(&handler.models());
                write_immediate(
                    &mut stream,
                    &async_fd,
                    200,
                    CONTENT_TYPE_JSON,
                    &body,
                    ka,
                    ResponseHeaders {
                        access: Some(&mut access),
                        cors_origin,
                        ..Default::default()
                    },
                    config.write_timeout,
                )
                .await?;
            } else {
                let err = ApiError::method_not_allowed("GET required for /v1/models");
                let (status, body) = encode_error_json(Surface::Chat, &err);
                write_immediate(
                    &mut stream,
                    &async_fd,
                    status,
                    CONTENT_TYPE_JSON,
                    &body,
                    ka,
                    ResponseHeaders {
                        access: Some(&mut access),
                        allow: Some("GET, OPTIONS"),
                        cors_origin,
                        ..Default::default()
                    },
                    config.write_timeout,
                )
                .await?;
            }
            if !ka {
                return Ok(());
            }
            continue;
        }

        // 3. Validate API route, HTTP method, and concurrency watermark BEFORE sending
        //    `100 Continue` or reading the request body.
        let Some(surface) = route_surface else {
            let ka = keep_alive && !head.has_body();
            let err = ApiError::not_found("not_found", format!("unknown endpoint: {path}"));
            let (status, body) = encode_error_json(Surface::Chat, &err);
            write_immediate(
                &mut stream,
                &async_fd,
                status,
                CONTENT_TYPE_JSON,
                &body,
                ka,
                ResponseHeaders {
                    access: Some(&mut access),
                    cors_origin,
                    ..Default::default()
                },
                config.write_timeout,
            )
            .await?;
            if !ka {
                return Ok(());
            }
            continue;
        };

        if head.method != "POST" {
            let ka = keep_alive && !head.has_body();
            let err = ApiError::method_not_allowed(format!("POST required for {path}"));
            let (status, body) = encode_error_json(surface, &err);
            write_immediate(
                &mut stream,
                &async_fd,
                status,
                CONTENT_TYPE_JSON,
                &body,
                ka,
                ResponseHeaders {
                    access: Some(&mut access),
                    allow: Some("POST, OPTIONS"),
                    cors_origin,
                    ..Default::default()
                },
                config.write_timeout,
            )
            .await?;
            if !ka {
                return Ok(());
            }
            continue;
        }

        let metadata = match metadata {
            Ok(metadata) => metadata,
            Err(error) => {
                access.context.api_error("http_admission", &error);
                let (status, body) = encode_error_json(surface, &error);
                write_immediate(
                    &mut stream,
                    &async_fd,
                    status,
                    CONTENT_TYPE_JSON,
                    &body,
                    false,
                    ResponseHeaders {
                        access: Some(&mut access),
                        cors_origin,
                        ..Default::default()
                    },
                    config.write_timeout,
                )
                .await?;
                return Ok(());
            }
        };
        let mut permit = if state.admission.enabled() {
            let tier = handler.admission_tier(&head.headers);
            let bytes = head.content_length.unwrap_or_default() as u64;
            match state.admission.acquire(tier, [1, bytes]) {
                Ok(permit) => permit,
                Err(()) => {
                    let err = HttpReadError::Admission(surface);
                    access.read_error("http_admission", &err);
                    write_read_error(&mut stream, &async_fd, &config, surface, err, &mut access)
                        .await?;
                    close_rejected_upload(&mut stream, &async_fd, &head, read_buf.len()).await;
                    return Ok(());
                }
            }
        } else {
            Permit::default()
        };

        // Enforce global concurrency watermark prior to `100 Continue` and body upload.
        let prev = state.inflight.fetch_add(1, Ordering::AcqRel);
        if prev >= config.max_concurrent_requests {
            state.inflight.fetch_sub(1, Ordering::AcqRel);
            let ka = keep_alive && !head.has_body();
            let err =
                ApiError::rate_limited("rate_limit_exceeded", "gateway concurrency limit reached");
            let (status, body) = encode_error_json(surface, &err);
            write_immediate(
                &mut stream,
                &async_fd,
                status,
                CONTENT_TYPE_JSON,
                &body,
                ka,
                ResponseHeaders {
                    access: Some(&mut access),
                    cors_origin,
                    ..Default::default()
                },
                config.write_timeout,
            )
            .await?;
            if !ka {
                close_rejected_upload(&mut stream, &async_fd, &head, read_buf.len()).await;
                return Ok(());
            }
            continue;
        }
        let _inflight_guard = InflightGuard(state.clone());

        // 4. Route/method/admission validated: emit `100 Continue` if requested and read body.
        if head.expect_continue
            && (head.chunked || head.content_length.is_some_and(|cl| cl > read_buf.len()))
        {
            write_all_async(
                &mut stream,
                &async_fd,
                b"HTTP/1.1 100 Continue\r\n\r\n",
                config.write_timeout,
                Some(&mut access),
                false,
            )
            .await?;
        }

        if head.chunked || head.content_length.is_some_and(|n| n > read_buf.len()) {
            access.context.stage("gateway.upload", "body_upload");
        }
        let upload_start = Instant::now();
        let body = match read_http_body(
            &mut stream,
            &async_fd,
            &mut read_buf,
            &head,
            &config,
            &mut permit,
            surface,
        )
        .await
        {
            Ok(body) => body,
            Err(err) => {
                access.read_error("body_upload", &err);
                write_read_error(&mut stream, &async_fd, &config, surface, err, &mut access)
                    .await?;
                return Ok(());
            }
        };

        let mut context = access.context.clone();
        if let (Some(headers), Some(gate)) = (original_headers, handoff.as_ref()) {
            match forward::select(gate, true, &mut stream, &async_fd, &config, &state, surface)
                .await?
            {
                Some(HttpRoute::Local(preparation)) => {
                    context.preparation = preparation.map(Arc::new)
                }
                Some(HttpRoute::Forward(target)) => {
                    drop(_request);
                    access.forwarded();
                    head.headers = headers;
                    return forward::relay(
                        target,
                        &mut stream,
                        &async_fd,
                        &head,
                        Some((body, permit, _inflight_guard)),
                        read_buf,
                        &config,
                    )
                    .await;
                }
                None => {
                    access.disconnect("handoff_wait");
                    return Ok(());
                }
            }
        }
        let handler_start = Instant::now();
        access.uploaded(upload_start, handler_start, body.len());
        access.probe = if surface == Surface::CountTokens {
            None
        } else {
            handler
                .delivery_group(&head.headers)
                .map(|(metrics, tier)| metrics.begin(tier, handler_start))
                .or_else(|| obs::enabled().then(|| crate::delivery::Probe::new(handler_start)))
        };
        let response = await_with_disconnect(
            handler.handle(HttpApiRequest {
                context,
                surface,
                headers: head.headers,
                body,
            }),
            &async_fd,
        )
        .await
        .inspect_err(|err| access.io_error("await_response", err))?;
        let Some(response) = response else {
            access.disconnect("await_response");
            // Client closed the TCP connection while awaiting upstream processing;
            // dropping the handler future triggers any inner `CancelGuard`.
            return Ok(());
        };
        let has_invalid_content_type = match &response {
            GatewayResponse::Immediate { content_type, .. }
            | GatewayResponse::Stream { content_type, .. } => !is_valid_header_value(content_type),
        };
        let response = if has_invalid_content_type {
            access.invalid_response();
            invalid_response_header(surface)
        } else {
            response
        };

        let keep_alive = head.keep_alive && !state.shutdown.is_triggered();

        match response {
            GatewayResponse::Immediate {
                status,
                content_type,
                body,
            } => {
                write_immediate(
                    &mut stream,
                    &async_fd,
                    status,
                    &content_type,
                    &body,
                    keep_alive,
                    ResponseHeaders {
                        access: Some(&mut access),
                        cors_origin,
                        ..Default::default()
                    },
                    config.write_timeout,
                )
                .await?;
                if !keep_alive {
                    return Ok(());
                }
            }
            GatewayResponse::Stream {
                status,
                content_type,
                mut chunks,
                cancel_guard,
            } => {
                access.stream = true;
                let sse = (200..300).contains(&status)
                    && content_type
                        .split(';')
                        .next()
                        .is_some_and(|v| v.trim().eq_ignore_ascii_case("text/event-stream"));
                let mut metadata = metadata.filter(|_| sse);
                let keepalive = sse && !config.sse_keepalive_interval.is_zero();
                let mut at_boundary = true;
                let mut header = format!(
                    "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: {}\r\n",
                    status,
                    reason_phrase(status),
                    content_type,
                    if keep_alive { "keep-alive" } else { "close" }
                );
                if let Some(metadata) = &metadata {
                    header.push_str(metadata.headers());
                }
                append_trace_headers(&mut header, &access, cors_origin);
                header.push_str("\r\n");
                write_all_async(
                    &mut stream,
                    &async_fd,
                    header.as_bytes(),
                    config.write_timeout,
                    Some(&mut access),
                    false,
                )
                .await?;
                access.committed(status);

                let mut saw_final = false;
                let mut sent = 0u32;
                loop {
                    if sent == 64 {
                        keel_runtime::yield_now().await;
                        sent = 0;
                    }
                    sent += 1;
                    let recv = await_with_disconnect(chunks.recv(), &async_fd);
                    let next = if keepalive && at_boundary {
                        match keel_runtime::timeout(config.sse_keepalive_interval, recv).await {
                            Ok(next) => next,
                            Err(_) => {
                                // This is transport traffic. Keep it out of stream metadata
                                // and progress reports so stalled generation stays visible.
                                const COMMENT: &str = ": keep-alive\n\n";
                                let frame = format!("{:x}\r\n{COMMENT}\r\n", COMMENT.len());
                                write_all_async(
                                    &mut stream,
                                    &async_fd,
                                    frame.as_bytes(),
                                    config.write_timeout,
                                    Some(&mut access),
                                    false,
                                )
                                .await?;
                                access.bytes = access.bytes.saturating_add(COMMENT.len() as u64);
                                continue;
                            }
                        }
                    } else {
                        recv.await
                    };
                    let chunk = match next {
                        Ok(Some(Some(chunk))) => chunk,
                        Ok(Some(None)) => break,
                        Err(err) => {
                            access.io_error("http_delivery", &err);
                            return Err(err);
                        }
                        Ok(None) => {
                            access.disconnect("http_delivery");
                            return Ok(());
                        }
                    };
                    if !chunk.payload.is_empty() {
                        if keepalive {
                            at_boundary = chunk.payload.ends_with(b"\n\n")
                                || chunk.payload.ends_with(b"\r\n\r\n");
                        }
                        let prefix = match &mut metadata {
                            Some(metadata) => match metadata.render(&chunk) {
                                Ok(prefix) => prefix,
                                Err(e) => {
                                    access.io_error("http_delivery", &e);
                                    return Err(e);
                                }
                            },
                            None => &[][..],
                        };
                        let mut frame = [0; CHUNK_PREFIX];
                        let (written, used, len) = match try_write_chunk(
                            &mut stream,
                            &mut frame,
                            &chunk.payload,
                            prefix,
                        ) {
                            Ok(progress) => progress,
                            Err(e) => {
                                access.io_error("http_delivery", &e);
                                return Err(e);
                            }
                        };
                        access.bytes = access
                            .bytes
                            .saturating_add(written.saturating_sub(used).min(len) as u64);
                        if written < used + len + 2 {
                            // Resume even when the write stopped inside metadata or a data line.
                            for (bytes, payload) in
                                chunk_remainder(&frame[..used], &chunk.payload, prefix, written)
                            {
                                write_all_async(
                                    &mut stream,
                                    &async_fd,
                                    bytes,
                                    config.write_timeout,
                                    Some(&mut access),
                                    payload,
                                )
                                .await?;
                            }
                        }
                    }
                    let tokens = if chunk.payload.is_empty() {
                        Some(0)
                    } else {
                        chunk.output_tokens
                    };
                    access.frame(tokens, chunk.failed);
                    if chunk.is_final {
                        saw_final = true;
                        break;
                    }
                }
                if !saw_final {
                    access.truncated();
                    // Upstream closed without a final chunk: close TCP without writing the
                    // zero-length terminator so clients can detect truncation at the transport layer.
                    return Ok(());
                }
                write_all_async(
                    &mut stream,
                    &async_fd,
                    b"0\r\n\r\n",
                    config.write_timeout,
                    Some(&mut access),
                    false,
                )
                .await?;
                cancel_guard.disarm();
                access.finish();
                if !keep_alive {
                    return Ok(());
                }
            }
        }
    }
}

fn normalize_request_path(target: &str) -> &str {
    let without_query = target.split('?').next().unwrap_or(target);
    let path = if let Some(rest) = without_query
        .get(..7)
        .filter(|prefix| prefix.eq_ignore_ascii_case("http://"))
        .map(|_| &without_query[7..])
        .or_else(|| {
            without_query
                .get(..8)
                .filter(|prefix| prefix.eq_ignore_ascii_case("https://"))
                .map(|_| &without_query[8..])
        }) {
        rest.find('/').map_or("/", |idx| &rest[idx..])
    } else {
        without_query
    };
    path.strip_suffix('/')
        .filter(|p| !p.is_empty())
        .unwrap_or(path)
}

fn allowed_methods_for_path(path: &str) -> Option<&'static str> {
    match path {
        "/health" | "/ready" => Some("GET, HEAD, OPTIONS"),
        "/v1/models" => Some("GET, OPTIONS"),
        "/v1/chat/completions" | "/v1/responses" | "/v1/messages" | "/v1/messages/count_tokens" => {
            Some("POST, OPTIONS")
        }
        _ => None,
    }
}

async fn write_read_error(
    stream: &mut TcpStream,
    async_fd: &AsyncFd,
    config: &HttpConfig,
    surface: Surface,
    err: HttpReadError,
    access: &mut Access,
) -> io::Result<()> {
    let cors_origin = config.cors_allow_origin.as_deref();
    let (status, body) = match err {
        HttpReadError::Admission(surface) => {
            let api = ApiError::rate_limited(
                "gateway_tier_full",
                "gateway tier upload or request budget exhausted",
            );
            encode_error_json(surface, &api)
        }
        HttpReadError::BadRequest(msg) => {
            let api = ApiError::bad_request("invalid_http_request", msg);
            encode_error_json(surface, &api)
        }
        HttpReadError::NotImplemented(msg) => {
            let body = match surface {
                Surface::Messages | Surface::CountTokens => {
                    serde_json::to_vec(&serde_json::json!({
                        "type": "error",
                        "error": {
                            "type": "invalid_request_error",
                            "message": msg
                        }
                    }))
                }
                Surface::Chat | Surface::Responses => serde_json::to_vec(&serde_json::json!({
                    "error": {
                        "type": "invalid_request_error",
                        "code": "not_implemented",
                        "message": msg,
                        "param": serde_json::Value::Null
                    }
                })),
            }
            .unwrap_or_default();
            (501, body)
        }
        HttpReadError::HeadersTooLarge => {
            let api = ApiError::headers_too_large("HTTP headers exceed maximum allowed size");
            encode_error_json(surface, &api)
        }
        HttpReadError::PayloadTooLarge => {
            let api = ApiError::payload_too_large("HTTP body exceeds maximum allowed size");
            encode_error_json(surface, &api)
        }
        HttpReadError::Timeout => {
            let body = match surface {
                Surface::Messages | Surface::CountTokens => {
                    serde_json::to_vec(&serde_json::json!({
                        "type": "error",
                        "error": {
                            "type": "invalid_request_error",
                            "message": "HTTP request timed out"
                        }
                    }))
                }
                Surface::Chat | Surface::Responses => serde_json::to_vec(&serde_json::json!({
                    "error": {
                        "type": "invalid_request_error",
                        "code": "request_timeout",
                        "message": "HTTP request timed out",
                        "param": serde_json::Value::Null
                    }
                })),
            }
            .unwrap_or_default();
            (408, body)
        }
        HttpReadError::Io(e) => return Err(e),
    };
    write_immediate(
        stream,
        async_fd,
        status,
        CONTENT_TYPE_JSON,
        &body,
        false,
        ResponseHeaders {
            access: Some(access),
            cors_origin,
            ..Default::default()
        },
        config.write_timeout,
    )
    .await
}

struct InflightGuard(Arc<ServerState>);

impl Drop for InflightGuard {
    fn drop(&mut self) {
        self.0.inflight.fetch_sub(1, Ordering::AcqRel);
    }
}

const CHUNK_PREFIX: usize = 2 * size_of::<usize>() + 2;

// A chunk may contain several events. Keep the payload borrowed even when
// there are multiple metadata insertions.
fn annotated_sse<'a>(mut payload: &'a [u8], prefix: &'a [u8]) -> impl Iterator<Item = &'a [u8]> {
    let mut insert = !prefix.is_empty() && payload.starts_with(b"data:");
    std::iter::from_fn(move || {
        if insert {
            insert = false;
            return Some(prefix);
        }
        if payload.is_empty() {
            return None;
        }
        if !prefix.is_empty() {
            let mut offset = 0;
            for line in payload.split_inclusive(|&b| b == b'\n') {
                offset += line.len();
                if payload[offset..].starts_with(b"data:") {
                    insert = true;
                    let (part, rest) = payload.split_at(offset);
                    payload = rest;
                    return Some(part);
                }
            }
        }
        Some(std::mem::take(&mut payload))
    })
}

fn chunk_remainder<'a>(
    frame: &'a [u8],
    payload: &'a [u8],
    prefix: &'a [u8],
    mut written: usize,
) -> impl Iterator<Item = (&'a [u8], bool)> {
    std::iter::once((frame, false))
        .chain(annotated_sse(payload, prefix).map(|part| (part, true)))
        .chain(std::iter::once((b"\r\n".as_slice(), false)))
        .filter_map(move |(bytes, charge)| {
            let skip = written.min(bytes.len());
            written -= skip;
            (skip < bytes.len()).then_some((&bytes[skip..], charge))
        })
}

// Keep the iovec array off the suspended connection future. Longer chunks
// use the same continuation as a short socket write, with one HTTP length.
fn try_write_chunk(
    stream: &mut impl Write,
    frame: &mut [u8; CHUNK_PREFIX],
    payload: &[u8],
    prefix: &[u8],
) -> io::Result<(usize, usize, usize)> {
    let mut parts = [IoSlice::new(&[]); 16];
    let mut n = 1;
    let mut len = 0;
    for part in annotated_sse(payload, prefix) {
        len += part.len();
        if n < parts.len() {
            parts[n] = IoSlice::new(part);
            n += 1;
        }
    }
    if n < parts.len() {
        parts[n] = IoSlice::new(b"\r\n");
        n += 1;
    }
    let mut space = frame.as_mut_slice();
    write!(space, "{len:x}\r\n")?;
    let used = CHUNK_PREFIX - space.len();
    parts[0] = IoSlice::new(&frame[..used]);
    let written = match stream.write_vectored(&parts[..n]) {
        Ok(n) => n,
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
            ) =>
        {
            0
        }
        Err(e) => return Err(e),
    };
    Ok((written, used, len))
}

fn append_trace_headers(head: &mut String, access: &Access, cors_origin: Option<&str>) {
    use std::fmt::Write;
    let id = access.context.request_id();
    let _ = write!(head, "X-Request-Id: {id:032x}\r\n");
    if let Some(origin) = cors_origin {
        let _ = write!(
            head,
            "Access-Control-Allow-Origin: {origin}\r\nAccess-Control-Expose-Headers: X-Request-Id\r\n"
        );
    }
}

#[allow(clippy::too_many_arguments)]
async fn write_immediate(
    stream: &mut TcpStream,
    async_fd: &AsyncFd,
    status: u16,
    content_type: &str,
    body: &[u8],
    keep_alive: bool,
    mut extra: ResponseHeaders<'_>,
    write_timeout: Duration,
) -> io::Result<()> {
    if !is_valid_header_value(content_type) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "content type contains invalid HTTP header bytes",
        ));
    }
    // RFC 9110 §8.6: 204 No Content and 304 Not Modified responses must not include Content-Length or a body.
    let no_body_status = matches!(status, 204 | 304);
    let mut head = if no_body_status {
        format!(
            "HTTP/1.1 {} {}\r\nConnection: {}\r\n",
            status,
            reason_phrase(status),
            if keep_alive { "keep-alive" } else { "close" }
        )
    } else {
        format!(
            "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: {}\r\n",
            status,
            reason_phrase(status),
            content_type,
            body.len(),
            if keep_alive { "keep-alive" } else { "close" }
        )
    };
    if let Some(access) = extra.access.as_deref() {
        append_trace_headers(&mut head, access, extra.cors_origin);
    }
    if let Some(allow) = extra.allow {
        head.push_str("Allow: ");
        head.push_str(allow);
        head.push_str("\r\n");
    }
    if extra.cors_preflight {
        head.push_str("Access-Control-Allow-Methods: GET, POST, HEAD, OPTIONS\r\n");
        head.push_str(
                "Access-Control-Allow-Headers: Content-Type, Authorization, X-Api-Key, Anthropic-Version, Anthropic-Beta, X-Request-Id, traceparent\r\n",
            );
        head.push_str("Access-Control-Max-Age: 86400\r\n");
    }
    head.push_str("\r\n");
    write_all_async(
        stream,
        async_fd,
        head.as_bytes(),
        write_timeout,
        extra.access.as_deref_mut(),
        false,
    )
    .await?;
    if let Some(access) = extra.access.as_deref_mut() {
        access.committed(status);
    }
    if !no_body_status && !extra.omit_body && !body.is_empty() {
        write_all_async(
            stream,
            async_fd,
            body,
            write_timeout,
            extra.access.as_deref_mut(),
            true,
        )
        .await?;
    }
    if let Some(access) = extra.access {
        access.finish();
    }
    Ok(())
}

fn is_valid_header_value(value: &str) -> bool {
    value.bytes().all(|b| b >= b' ' && b != 0x7f)
}

fn invalid_response_header(surface: Surface) -> GatewayResponse {
    let error = ApiError::internal(
        "invalid_response_header",
        "gateway handler returned an invalid response header value",
    );
    let (status, body) = encode_error_json(surface, &error);
    GatewayResponse::Immediate {
        status,
        content_type: CONTENT_TYPE_JSON.into(),
        body,
    }
}

/// Preserve pipelined bytes for the next request. A level-triggered socket
/// stays readable while those bytes are queued, including after a peer FIN.
async fn wait_for_disconnect(async_fd: &AsyncFd) -> io::Result<()> {
    loop {
        let mut guard = async_fd.readable().await?;
        let mut socket = libc::pollfd {
            fd: async_fd.as_raw_fd(),
            events: libc::POLLIN | libc::POLLRDHUP,
            revents: 0,
        };
        // SAFETY: the registration borrows a live socket and poll receives one writable entry.
        if unsafe { libc::poll(&mut socket, 1, 0) } < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if socket.revents & (libc::POLLRDHUP | libc::POLLHUP | libc::POLLERR | libc::POLLNVAL) != 0
        {
            return Ok(());
        }
        if socket.revents & libc::POLLIN == 0 {
            guard.clear_ready();
        } else {
            // Only pipelined requests need a timer. Re-arming readable here
            // would spin the reactor without consuming the next request.
            keel_runtime::sleep(Duration::from_millis(100)).await;
        }
    }
}

async fn await_with_disconnect<T>(
    fut: impl Future<Output = T>,
    async_fd: &AsyncFd,
) -> io::Result<Option<T>> {
    let mut fut = std::pin::pin!(fut);
    let mut disconnect = std::pin::pin!(wait_for_disconnect(async_fd));
    std::future::poll_fn(|cx| {
        if let Poll::Ready(val) = fut.as_mut().poll(cx) {
            return Poll::Ready(Ok(Some(val)));
        }
        disconnect.as_mut().poll(cx).map_ok(|()| None)
    })
    .await
}

async fn read_http_head(
    stream: &mut TcpStream,
    async_fd: &AsyncFd,
    buf: &mut Vec<u8>,
    config: &HttpConfig,
    shutdown: &NotifySignal,
    keep_alive_idle: bool,
    start: &mut Instant,
) -> Result<Option<ParsedHttpHead>, HttpReadError> {
    if keep_alive_idle && buf.is_empty() {
        let idle_deadline =
            (!config.idle_timeout.is_zero()).then(|| keel_runtime::now() + config.idle_timeout);
        let result =
            read_more_idle_or_shutdown(stream, async_fd, buf, idle_deadline, shutdown).await;
        *start = Instant::now();
        match result {
            Ok(0) => return Ok(None),
            Ok(_) => {}
            Err(ReadError::TimedOut | ReadError::Shutdown) => return Ok(None),
            Err(ReadError::Io(e)) => return Err(HttpReadError::Io(e)),
        }
    }

    // Read until `\r\n\r\n` using an incremental cursor so fragmented headers stay O(N).
    let header_deadline = (!config.header_read_timeout.is_zero())
        .then(|| keel_runtime::now() + config.header_read_timeout);
    let mut scanned = 0usize;
    let header_end = loop {
        let search_start = scanned.saturating_sub(3);
        if let Some(rel) = find_subslice(&buf[search_start..], b"\r\n\r\n") {
            let pos = search_start + rel;
            if pos > config.max_header_bytes {
                return Err(HttpReadError::HeadersTooLarge);
            }
            break pos;
        }
        scanned = buf.len();
        if buf.len() > config.max_header_bytes {
            return Err(HttpReadError::HeadersTooLarge);
        }
        match read_more_async_deadline(stream, async_fd, buf, header_deadline).await {
            Ok(0) if buf.is_empty() => return Ok(None),
            Ok(0) => {
                return Err(HttpReadError::Io(io::Error::from(
                    io::ErrorKind::UnexpectedEof,
                )));
            }
            Ok(_) => {}
            Err(ReadError::TimedOut) => return Err(HttpReadError::Timeout),
            Err(ReadError::Shutdown) => return Ok(None),
            Err(ReadError::Io(e)) => return Err(HttpReadError::Io(e)),
        }
    };

    let head_bytes = &buf[..header_end];
    let head_str = std::str::from_utf8(head_bytes)
        .map_err(|_| HttpReadError::BadRequest("non-UTF8 HTTP headers"))?;
    let mut lines = head_str.split("\r\n");
    let req_line = lines
        .next()
        .ok_or(HttpReadError::BadRequest("missing request line"))?;
    let mut parts = req_line.split(' ');
    let method = parts
        .next()
        .ok_or(HttpReadError::BadRequest("missing HTTP method"))?;
    let path = parts
        .next()
        .ok_or(HttpReadError::BadRequest("missing HTTP path"))?;
    let version = parts
        .next()
        .ok_or(HttpReadError::BadRequest("missing HTTP version"))?;
    if parts.next().is_some()
        || method.is_empty()
        || !method.bytes().all(is_http_token_byte)
        || path.is_empty()
        || path.bytes().any(|b| b <= b' ' || b == 0x7f)
    {
        return Err(HttpReadError::BadRequest("malformed HTTP request line"));
    }
    if version != "HTTP/1.0" && version != "HTTP/1.1" {
        return Err(HttpReadError::BadRequest("unsupported HTTP version"));
    }
    let method = method.to_string();
    let path = path.to_string();

    let mut headers = Vec::new();
    let mut content_length: Option<usize> = None;
    let mut transfer_encoding_seen = false;
    let mut te_tokens: Vec<String> = Vec::new();
    let mut host_seen = false;
    let mut saw_close = false;
    let mut saw_keep_alive = false;
    let mut expect_continue = false;

    for line in lines {
        let Some((name, val)) = line.split_once(':') else {
            return Err(HttpReadError::BadRequest("malformed HTTP header"));
        };
        if name.is_empty() || !name.bytes().all(is_http_token_byte) {
            return Err(HttpReadError::BadRequest("invalid HTTP header name"));
        }
        if val.bytes().any(|b| (b < b' ' && b != b'\t') || b == 0x7f) {
            return Err(HttpReadError::BadRequest("invalid HTTP header value"));
        }
        let val_trim = val.trim_matches([' ', '\t']);
        if name.eq_ignore_ascii_case("content-length") {
            let parsed = val_trim
                .parse::<usize>()
                .map_err(|_| HttpReadError::BadRequest("invalid Content-Length header"))?;
            if let Some(prev) = content_length
                && prev != parsed
            {
                return Err(HttpReadError::BadRequest(
                    "conflicting Content-Length headers",
                ));
            }
            content_length = Some(parsed);
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            transfer_encoding_seen = true;
            for token in val_trim.split(',') {
                let t = token.trim();
                if t.is_empty() {
                    return Err(HttpReadError::BadRequest(
                        "malformed Transfer-Encoding header",
                    ));
                }
                te_tokens.push(t.to_ascii_lowercase());
            }
        } else if name.eq_ignore_ascii_case("connection") {
            for token in val_trim.split(',') {
                let token = token.trim();
                if token.eq_ignore_ascii_case("close") {
                    saw_close = true;
                } else if token.eq_ignore_ascii_case("keep-alive") {
                    saw_keep_alive = true;
                }
            }
        } else if name.eq_ignore_ascii_case("expect")
            && val_trim.eq_ignore_ascii_case("100-continue")
        {
            expect_continue = true;
        } else if name.eq_ignore_ascii_case("host") {
            if host_seen || val_trim.is_empty() {
                return Err(HttpReadError::BadRequest("invalid Host header"));
            }
            host_seen = true;
        }
        headers.push((name.to_string(), val_trim.to_string()));
    }

    if version == "HTTP/1.1" && !host_seen {
        return Err(HttpReadError::BadRequest("missing Host header"));
    }

    // RFC 9112 §6.3: reject requests specifying both Transfer-Encoding and Content-Length.
    if transfer_encoding_seen && content_length.is_some() {
        return Err(HttpReadError::BadRequest(
            "conflicting Transfer-Encoding and Content-Length headers",
        ));
    }

    let chunked = if transfer_encoding_seen {
        if te_tokens.is_empty() {
            return Err(HttpReadError::BadRequest("empty Transfer-Encoding header"));
        }
        let chunked_count = te_tokens
            .iter()
            .filter(|token| token.as_str() == "chunked")
            .count();
        if chunked_count > 1
            || (chunked_count == 1 && te_tokens.last().map(String::as_str) != Some("chunked"))
        {
            return Err(HttpReadError::BadRequest(
                "invalid chunked Transfer-Encoding",
            ));
        }
        if te_tokens.len() == 1 && te_tokens[0] == "chunked" {
            true
        } else {
            return Err(HttpReadError::NotImplemented(
                "only chunked Transfer-Encoding is supported",
            ));
        }
    } else {
        false
    };

    let keep_alive = if saw_close {
        false
    } else if version == "HTTP/1.0" {
        saw_keep_alive
    } else {
        true
    };

    let http10 = version == "HTTP/1.0";
    let body_start = header_end + 4;
    buf.drain(..body_start);

    Ok(Some(ParsedHttpHead {
        http10,
        method,
        path,
        headers,
        content_length,
        chunked,
        keep_alive,
        expect_continue,
    }))
}

pub(crate) fn is_http_token_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric()
        || matches!(
            byte,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | 0x60
                | b'|'
                | b'~'
        )
}

async fn read_http_body(
    stream: &mut TcpStream,
    async_fd: &AsyncFd,
    buf: &mut Vec<u8>,
    head: &ParsedHttpHead,
    config: &HttpConfig,
    permit: &mut Permit,
    surface: Surface,
) -> Result<Vec<u8>, HttpReadError> {
    let body_deadline = (!config.body_read_timeout.is_zero())
        .then(|| keel_runtime::now() + config.body_read_timeout);

    if head.chunked {
        read_chunked_body(
            stream,
            async_fd,
            buf,
            config,
            body_deadline,
            permit,
            surface,
        )
        .await
    } else if let Some(cl) = head.content_length {
        if cl == 0 {
            return Ok(Vec::new());
        }
        // A slow sender can declare a large body and send only its headers.
        if buf.len() < cl && cl <= 256 * 1024 {
            buf.reserve(cl - buf.len());
        }
        let mut upload = Upload::new(stream, async_fd, buf, body_deadline);
        while upload.available().len() < cl {
            upload.refill().await?;
        }
        if buf.len() == cl {
            Ok(std::mem::take(buf))
        } else {
            // Preserve the body allocation zero-copy and split only the pipelined tail into `buf`.
            let tail = buf.split_off(cl);
            Ok(std::mem::replace(buf, tail))
        }
    } else {
        Ok(Vec::new())
    }
}

// Continuously readable sockets can complete every read immediately. Bound
// both socket work and parsing work before handing the loop to other tasks.
struct Upload<'a> {
    stream: &'a mut TcpStream,
    fd: &'a AsyncFd,
    buf: &'a mut Vec<u8>,
    cursor: usize,
    deadline: Option<Instant>,
    reads: usize,
    lines: usize,
}

impl<'a> Upload<'a> {
    fn new(
        stream: &'a mut TcpStream,
        fd: &'a AsyncFd,
        buf: &'a mut Vec<u8>,
        deadline: Option<Instant>,
    ) -> Self {
        Self {
            stream,
            fd,
            buf,
            cursor: 0,
            deadline,
            reads: 0,
            lines: 0,
        }
    }

    fn available(&self) -> &[u8] {
        &self.buf[self.cursor..]
    }

    fn compact(&mut self) {
        if self.cursor != 0 {
            self.buf.drain(..self.cursor);
            self.cursor = 0;
        }
    }

    async fn checkpoint(&mut self) -> Result<(), HttpReadError> {
        if self.reads == 32 || self.lines == 256 {
            self.reads = 0;
            self.lines = 0;
            keel_runtime::yield_now().await;
        }
        self.check_deadline()
    }

    fn check_deadline(&self) -> Result<(), HttpReadError> {
        if self.deadline.is_some_and(|at| keel_runtime::now() >= at) {
            return Err(HttpReadError::Timeout);
        }
        Ok(())
    }

    async fn refill(&mut self) -> Result<(), HttpReadError> {
        self.checkpoint().await?;
        self.reads += 1;
        self.compact();
        match read_more_async_deadline(self.stream, self.fd, self.buf, self.deadline).await {
            Ok(0) => Err(HttpReadError::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "EOF reading HTTP body",
            ))),
            // A readable socket and its timer may wake on the same turn.
            Ok(_) => self.check_deadline(),
            Err(ReadError::TimedOut) => Err(HttpReadError::Timeout),
            Err(ReadError::Shutdown) => Err(HttpReadError::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "shutdown reading HTTP body",
            ))),
            Err(ReadError::Io(e)) => Err(HttpReadError::Io(e)),
        }
    }

    // Offsets are relative to the unread suffix so compaction during a
    // refill preserves split CRLF delimiters and pipelined requests.
    async fn line(
        &mut self,
        limit: usize,
        too_long: HttpReadError,
    ) -> Result<&[u8], HttpReadError> {
        if self.lines == 256 {
            self.checkpoint().await?;
        }
        self.lines += 1;
        let mut scanned = 0usize;
        loop {
            let start = scanned.saturating_sub(1);
            if let Some(rel) = find_subslice(&self.available()[start..], b"\r\n") {
                let len = start + rel;
                if len > limit {
                    return Err(too_long);
                }
                let offset = self.cursor;
                self.cursor += len + 2;
                return Ok(&self.buf[offset..offset + len]);
            }
            scanned = self.available().len();
            if scanned > limit.saturating_add(1) {
                return Err(too_long);
            }
            self.refill().await?;
        }
    }
}

async fn read_chunked_body(
    stream: &mut TcpStream,
    async_fd: &AsyncFd,
    buf: &mut Vec<u8>,
    config: &HttpConfig,
    deadline: Option<Instant>,
    permit: &mut Permit,
    surface: Surface,
) -> Result<Vec<u8>, HttpReadError> {
    let mut upload = Upload::new(stream, async_fd, buf, deadline);
    let mut out = Vec::new();
    loop {
        let line = upload
            .line(
                MAX_CHUNK_LINE_BYTES,
                HttpReadError::BadRequest("chunk size line too long"),
            )
            .await?;
        let size_str = std::str::from_utf8(line)
            .map_err(|_| HttpReadError::BadRequest("invalid chunk size"))?
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let chunk_len = usize::from_str_radix(size_str, 16)
            .map_err(|_| HttpReadError::BadRequest("bad hex chunk size"))?;
        if chunk_len == 0 {
            let mut remaining = config.max_header_bytes;
            loop {
                remaining = remaining
                    .checked_sub(2)
                    .ok_or(HttpReadError::HeadersTooLarge)?;
                let line = upload
                    .line(remaining, HttpReadError::HeadersTooLarge)
                    .await?;
                if line.is_empty() {
                    upload.compact();
                    return Ok(out);
                }
                remaining -= line.len();
            }
        }
        if chunk_len > config.max_body_bytes - out.len() {
            return Err(HttpReadError::PayloadTooLarge);
        }
        permit
            .grow_bytes(chunk_len as u64)
            .map_err(|()| HttpReadError::Admission(surface))?;
        let mut remaining = chunk_len;
        while remaining != 0 {
            if upload.available().is_empty() {
                upload.refill().await?;
            }
            let n = remaining.min(upload.available().len());
            out.extend_from_slice(&upload.available()[..n]);
            upload.cursor += n;
            remaining -= n;
        }
        while upload.available().len() < 2 {
            upload.refill().await?;
        }
        if !upload.available().starts_with(b"\r\n") {
            return Err(HttpReadError::BadRequest("missing CRLF after chunk data"));
        }
        upload.cursor += 2;
    }
}

async fn read_more_idle_or_shutdown(
    stream: &mut TcpStream,
    async_fd: &AsyncFd,
    buf: &mut Vec<u8>,
    deadline: Option<Instant>,
    shutdown: &NotifySignal,
) -> Result<usize, ReadError> {
    let read_fut = async {
        let mut read = std::pin::pin!(read_more_async(stream, async_fd, buf));
        let mut shutdown_waiter = shutdown.waiter();
        std::future::poll_fn(|cx| {
            if shutdown_waiter.poll_triggered(cx).is_ready() {
                return Poll::Ready(Err(ReadError::Shutdown));
            }
            match read.as_mut().poll(cx) {
                Poll::Ready(Ok(n)) => Poll::Ready(Ok(n)),
                Poll::Ready(Err(e)) => Poll::Ready(Err(ReadError::Io(e))),
                Poll::Pending => Poll::Pending,
            }
        })
        .await
    };
    match deadline {
        Some(at) => match keel_runtime::timeout_at(at, read_fut).await {
            Ok(res) => res,
            Err(_) => Err(ReadError::TimedOut),
        },
        None => read_fut.await,
    }
}

async fn read_more_async_deadline(
    stream: &mut TcpStream,
    async_fd: &AsyncFd,
    buf: &mut Vec<u8>,
    deadline: Option<Instant>,
) -> Result<usize, ReadError> {
    match deadline {
        Some(at) => {
            match keel_runtime::timeout_at(at, read_more_async(stream, async_fd, buf)).await {
                Ok(Ok(n)) => Ok(n),
                Ok(Err(e)) => Err(ReadError::Io(e)),
                Err(_) => Err(ReadError::TimedOut),
            }
        }
        None => read_more_async(stream, async_fd, buf)
            .await
            .map_err(ReadError::Io),
    }
}

async fn read_more_async(
    stream: &mut TcpStream,
    async_fd: &AsyncFd,
    buf: &mut Vec<u8>,
) -> io::Result<usize> {
    let mut tmp = [0u8; 8192];
    loop {
        match stream.read(&mut tmp) {
            Ok(0) => return Ok(0),
            Ok(n) => {
                buf.extend_from_slice(&tmp[..n]);
                return Ok(n);
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                let mut guard = async_fd.readable().await?;
                guard.clear_ready();
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
}

async fn write_all_async(
    stream: &mut TcpStream,
    async_fd: &AsyncFd,
    mut data: &[u8],
    write_timeout: Duration,
    mut access: Option<&mut Access>,
    payload: bool,
) -> io::Result<()> {
    let result = async {
        let deadline = (!write_timeout.is_zero()).then(|| keel_runtime::now() + write_timeout);
        while !data.is_empty() {
            match stream.write(data) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "failed to write to client socket",
                    ));
                }
                Ok(n) => {
                    if payload && let Some(access) = access.as_deref_mut() {
                        access.bytes = access.bytes.saturating_add(n as u64);
                    }
                    data = &data[n..];
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    let since = Instant::now();
                    let ready = match deadline {
                        Some(at) => match keel_runtime::timeout_at(at, async_fd.writable()).await {
                            Ok(res) => res,
                            Err(_) => Err(io::Error::new(
                                io::ErrorKind::TimedOut,
                                "HTTP write timed out",
                            )),
                        },
                        None => async_fd.writable().await,
                    };
                    if let Some(access) = access.as_deref_mut() {
                        access.blocked += since.elapsed();
                    }
                    ready?.clear_ready();
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
    .await;
    if let Err(err) = &result
        && let Some(access) = access
    {
        access.io_error("http_delivery", err);
    }
    result
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn reason_phrase(status: u16) -> &'static str {
    match status {
        100 => "Continue",
        200 => "OK",
        204 => "No Content",
        304 => "Not Modified",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        422 => "Unprocessable Entity",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        499 => "Client Closed Request",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        _ => "Unknown",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_runtime::{LoopConfig, Runtime};
    use std::task::Context;

    #[test]
    fn annotated_sse_preserves_wire_bytes_and_partial_write_offsets() {
        let count = b"offset: 37\n".as_slice();
        let many = "event: delta\ndata: x\n\n".repeat(12);
        let expected = "event: delta\noffset: 37\ndata: x\n\n".repeat(12);
        for (body, prefix, expected) in [
            ("data: x\n\n", count, "offset: 37\ndata: x\n\n"),
            ("data: x\n\n", &[][..], "data: x\n\n"),
            (
                "event: msg\ndata: x\n\ndata: [DONE]\n\n",
                count,
                "event: msg\noffset: 37\ndata: x\n\noffset: 37\ndata: [DONE]\n\n",
            ),
            (
                ": data: x\r\ndata:y\r\ndata:z",
                count,
                ": data: x\r\noffset: 37\ndata:y\r\noffset: 37\ndata:z",
            ),
            (many.as_str(), count, expected.as_str()),
        ] {
            let mut frame = [0; CHUNK_PREFIX];
            let mut wire = Vec::new();
            let (written, used, len) =
                try_write_chunk(&mut wire, &mut frame, body.as_bytes(), prefix).unwrap();
            assert_eq!(len, expected.len());
            let full = format!("{len:x}\r\n{expected}\r\n");
            assert_eq!(wire, full.as_bytes()[..written]);
            for offset in 0..=full.len() {
                let mut rest = Vec::new();
                let mut charged = offset.saturating_sub(used).min(len);
                for (bytes, charge) in
                    chunk_remainder(&frame[..used], body.as_bytes(), prefix, offset)
                {
                    rest.extend_from_slice(bytes);
                    if charge {
                        charged += bytes.len();
                    }
                }
                assert_eq!(rest, full.as_bytes()[offset..]);
                assert_eq!(charged, len);
            }
        }
    }

    pub(super) fn tcp_pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = TcpStream::connect(addr).unwrap();
        let (server, _) = listener.accept().unwrap();
        server.set_nonblocking(true).unwrap();
        server.set_nodelay(true).unwrap();
        client.set_nodelay(true).unwrap();
        (client, server)
    }

    #[test]
    fn a_zero_request_watermark_cannot_accept_traffic() {
        let config = HttpConfig {
            max_concurrent_requests: 0,
            ..Default::default()
        };
        assert!(HttpRuntime::validate(&config).is_err());
    }

    #[test]
    fn notify_signal_waiter_reuses_slot_and_cleans_up_on_drop() {
        let signal = NotifySignal::default();
        let mut cx = Context::from_waker(Waker::noop());
        {
            let mut waiter = signal.waiter();
            for _ in 0..8 {
                assert!(waiter.poll_triggered(&mut cx).is_pending());
                assert_eq!(signal.waiter_count(), 1);
            }
        }
        assert_eq!(signal.waiter_count(), 0);
    }

    #[test]
    fn keep_alive_idle_rounds_leave_zero_shutdown_waiters() {
        let rt = Runtime::builder()
            .add_loop(LoopConfig::thread("http-idle-waiters"))
            .build()
            .unwrap();
        let lp = rt.loops().next().unwrap().clone();
        let (mut client, mut server) = tcp_pair();

        let (round_tx, round_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let task = lp.spawn_local(move || async move {
            let async_fd =
                AsyncFd::new(server.as_raw_fd(), Interest::READABLE | Interest::WRITABLE).unwrap();
            let config = HttpConfig::default();
            let shutdown = NotifySignal::default();
            let mut buf = Vec::new();

            for round in 0..5 {
                let head = read_http_head(
                    &mut server,
                    &async_fd,
                    &mut buf,
                    &config,
                    &shutdown,
                    round > 0,
                    &mut Instant::now(),
                )
                .await
                .unwrap()
                .expect("request head");
                assert_eq!(head.path, format!("/r{round}"));
                assert_eq!(
                    shutdown.waiter_count(),
                    0,
                    "shutdown waiter leaked after idle round {round}"
                );
                let _ = round_tx.send(round);
            }

            // Final idle wait observes EOF and must also drop its shutdown waiter.
            let eof = read_http_head(
                &mut server,
                &async_fd,
                &mut buf,
                &config,
                &shutdown,
                true,
                &mut Instant::now(),
            )
            .await
            .unwrap();
            assert!(eof.is_none());
            assert_eq!(shutdown.waiter_count(), 0);
            let _ = done_tx.send(());
        });

        for round in 0..5 {
            if round > 0 {
                // Give the server task time to enter the idle poll before sending the next request.
                std::thread::sleep(Duration::from_millis(10));
            }
            let req = format!("GET /r{round} HTTP/1.1\r\nHost: localhost\r\n\r\n");
            client.write_all(req.as_bytes()).unwrap();
            assert_eq!(
                round_rx.recv_timeout(Duration::from_secs(3)).unwrap(),
                round
            );
        }
        std::thread::sleep(Duration::from_millis(10));
        drop(client);
        done_rx.recv_timeout(Duration::from_secs(3)).unwrap();
        drop(task);
        rt.shutdown();
    }

    #[test]
    fn content_length_read_moves_exact_buffer_and_splits_pipelined_tail() {
        let rt = Runtime::builder()
            .add_loop(LoopConfig::thread("http-zero-copy-body"))
            .build()
            .unwrap();
        let lp = rt.loops().next().unwrap().clone();
        let (mut client, mut server) = tcp_pair();

        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let task = lp.spawn_local(move || async move {
            let async_fd =
                AsyncFd::new(server.as_raw_fd(), Interest::READABLE | Interest::WRITABLE).unwrap();
            let config = HttpConfig::default();

            // Exact-length body already buffered: returned Vec must reuse the exact allocation.
            let mut exact_buf = b"0123456789abcdef".to_vec();
            let orig_ptr = exact_buf.as_ptr();
            let head = ParsedHttpHead {
                http10: false,
                method: "POST".into(),
                path: "/v1/chat/completions".into(),
                headers: Vec::new(),
                content_length: Some(exact_buf.len()),
                chunked: false,
                keep_alive: true,
                expect_continue: false,
            };
            let body = read_http_body(
                &mut server,
                &async_fd,
                &mut exact_buf,
                &head,
                &config,
                &mut Permit::default(),
                Surface::Chat,
            )
            .await
            .unwrap();
            assert_eq!(
                body.as_ptr(),
                orig_ptr,
                "expected zero-copy move of exact buffer"
            );
            assert_eq!(body, b"0123456789abcdef");
            assert!(exact_buf.is_empty());

            // Pipelined body + tail arriving from socket: body is moved and tail stays in buf.
            let mut pipe_buf = Vec::new();
            let head2 = ParsedHttpHead {
                http10: false,
                method: "POST".into(),
                path: "/v1/chat/completions".into(),
                headers: Vec::new(),
                content_length: Some(5),
                chunked: false,
                keep_alive: true,
                expect_continue: false,
            };
            let body2 = read_http_body(
                &mut server,
                &async_fd,
                &mut pipe_buf,
                &head2,
                &config,
                &mut Permit::default(),
                Surface::Chat,
            )
            .await
            .unwrap();
            assert_eq!(body2, b"hello");
            assert_eq!(pipe_buf, b"GET /health HTTP/1.1\r\n");

            let _ = done_tx.send(());
        });

        client.write_all(b"helloGET /health HTTP/1.1\r\n").unwrap();
        done_rx.recv_timeout(Duration::from_secs(3)).unwrap();
        drop(task);
        rt.shutdown();
    }

    #[test]
    fn stalled_large_content_length_keeps_a_small_buffer_until_timeout() {
        let (clock, manual) = keel_runtime::Clock::manual();
        let rt = Runtime::builder()
            .clock(clock)
            .add_loop(LoopConfig::current("slow-upload"))
            .build()
            .unwrap();
        let (_client, mut server) = tcp_pair();
        rt.block_on(keel_runtime::LoopId(0), async {
            let fd = AsyncFd::new(server.as_raw_fd(), Interest::READABLE).unwrap();
            let config = HttpConfig::default();
            let head = ParsedHttpHead {
                http10: false,
                method: "POST".into(),
                path: "/v1/responses".into(),
                headers: Vec::new(),
                content_length: Some(config.max_body_bytes),
                chunked: false,
                keep_alive: true,
                expect_continue: false,
            };
            let mut buf = vec![1; 16];
            let mut permit = Permit::default();
            {
                let mut upload = std::pin::pin!(read_http_body(
                    &mut server,
                    &fd,
                    &mut buf,
                    &head,
                    &config,
                    &mut permit,
                    Surface::Responses,
                ));
                let mut cx = Context::from_waker(Waker::noop());
                assert!(upload.as_mut().poll(&mut cx).is_pending());
                manual.advance(config.body_read_timeout);
                assert!(matches!(upload.await, Err(HttpReadError::Timeout)));
            }
            assert!(buf.capacity() < config.max_body_bytes);
        })
        .unwrap();
        rt.shutdown();
    }

    #[test]
    fn buffered_chunk_storm_yields_checks_deadlines_and_preserves_pipelining() {
        let (clock, manual) = keel_runtime::Clock::manual();
        let rt = Runtime::builder()
            .clock(clock)
            .add_loop(LoopConfig::current("chunk-backlog"))
            .build()
            .unwrap();
        let (_client, mut server) = tcp_pair();
        rt.block_on(keel_runtime::LoopId(0), async {
            let fd = AsyncFd::new(server.as_raw_fd(), Interest::READABLE).unwrap();
            let config = HttpConfig::default();
            let budget = RequestLimits {
                max_bytes: Some(1024),
                ..Default::default()
            }
            .budget(None)
            .unwrap();
            for expire in [true, false] {
                let mut buf = b"1\r\nx\r\n".repeat(1024);
                buf.extend_from_slice(b"0\r\n");
                buf.extend_from_slice(&b"X-Test: t\r\n".repeat(512));
                buf.extend_from_slice(b"\r\nGET /health HTTP/1.1\r\n");
                let mut permit = budget.acquire("default", [1, 0]).unwrap();
                let result = {
                    let mut upload = std::pin::pin!(read_chunked_body(
                        &mut server,
                        &fd,
                        &mut buf,
                        &config,
                        Some(manual.now() + Duration::from_secs(1)),
                        &mut permit,
                        Surface::Chat,
                    ));
                    let mut cx = Context::from_waker(Waker::noop());
                    assert!(upload.as_mut().poll(&mut cx).is_pending());
                    if expire {
                        manual.advance(Duration::from_secs(1));
                    }
                    upload.await
                };
                if expire {
                    assert!(matches!(result, Err(HttpReadError::Timeout)));
                } else {
                    assert_eq!(result.unwrap(), vec![b'x'; 1024]);
                    assert_eq!(buf, b"GET /health HTTP/1.1\r\n");
                    assert!(budget.acquire("default", [1, 1]).is_err());
                }
            }
            assert!(budget.acquire("default", [1, 1024]).is_ok());
        })
        .unwrap();
        rt.shutdown();
    }

    #[test]
    fn large_chunk_streams_across_reads_and_keeps_a_split_delimiter() {
        let rt = Runtime::builder()
            .add_loop(LoopConfig::current("chunk-large"))
            .build()
            .unwrap();
        let (mut client, mut server) = tcp_pair();
        let writer = std::thread::spawn(move || {
            client.write_all(b"\n").unwrap();
            client.write_all(&vec![7; 512 * 1024]).unwrap();
            client.write_all(b"\r\n0\r\n\r\n").unwrap();
        });
        rt.block_on(keel_runtime::LoopId(0), async {
            let fd = AsyncFd::new(server.as_raw_fd(), Interest::READABLE).unwrap();
            let mut buf = b"80000;".to_vec();
            buf.resize(MAX_CHUNK_LINE_BYTES, b'z');
            buf.push(b'\r');
            let body = read_chunked_body(
                &mut server,
                &fd,
                &mut buf,
                &HttpConfig::default(),
                Some(keel_runtime::now() + Duration::from_secs(3)),
                &mut Permit::default(),
                Surface::Chat,
            )
            .await
            .unwrap();
            assert_eq!(body, vec![7; 512 * 1024]);
            assert!(buf.is_empty());
            assert!(buf.capacity() < body.len());
        })
        .unwrap();
        writer.join().unwrap();
        rt.shutdown();
    }

    #[test]
    fn incremental_header_and_chunked_parsing_handles_delimiter_splits() {
        let rt = Runtime::builder()
            .add_loop(LoopConfig::thread("http-incremental-parse"))
            .build()
            .unwrap();
        let lp = rt.loops().next().unwrap().clone();
        let (mut client, mut server) = tcp_pair();

        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let task = lp.spawn_local(move || async move {
            let async_fd =
                AsyncFd::new(server.as_raw_fd(), Interest::READABLE | Interest::WRITABLE).unwrap();
            let config = HttpConfig::default();
            let shutdown = NotifySignal::default();
            let mut buf = Vec::new();

            let head = read_http_head(
                &mut server,
                &async_fd,
                &mut buf,
                &config,
                &shutdown,
                false,
                &mut Instant::now(),
            )
            .await
            .unwrap()
            .expect("parsed head");
            assert!(head.chunked);
            let body = read_http_body(
                &mut server,
                &async_fd,
                &mut buf,
                &head,
                &config,
                &mut Permit::default(),
                Surface::Chat,
            )
            .await
            .unwrap();
            assert_eq!(body, b"hello world");
            assert!(buf.is_empty());
            let _ = done_tx.send(());
        });

        // Split right across `\r\n\r` / `\n` in headers and across `\r` / `\n` in chunk size and trailers.
        let fragments: &[&[u8]] = &[
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r",
            b"\n5\r",
            b"\nhello\r\n6;ext=1\r",
            b"\n world\r\n0\r",
            b"\nX-Trailer: ok\r",
            b"\n\r",
            b"\n",
        ];
        for frag in fragments {
            client.write_all(frag).unwrap();
            std::thread::sleep(Duration::from_millis(5));
        }

        done_rx.recv_timeout(Duration::from_secs(3)).unwrap();
        drop(task);
        rt.shutdown();
    }

    #[test]
    fn write_immediate_omits_content_length_for_204_and_304() {
        let rt = Runtime::builder()
            .add_loop(LoopConfig::thread("http-204-304"))
            .build()
            .unwrap();
        let lp = rt.loops().next().unwrap().clone();
        let (mut client, mut server) = tcp_pair();

        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let task = lp.spawn_local(move || async move {
            let async_fd =
                AsyncFd::new(server.as_raw_fd(), Interest::READABLE | Interest::WRITABLE).unwrap();
            write_immediate(
                &mut server,
                &async_fd,
                204,
                CONTENT_TYPE_JSON,
                b"ignored",
                true,
                ResponseHeaders::default(),
                Duration::from_secs(2),
            )
            .await
            .unwrap();
            write_immediate(
                &mut server,
                &async_fd,
                304,
                CONTENT_TYPE_JSON,
                b"ignored",
                false,
                ResponseHeaders::default(),
                Duration::from_secs(2),
            )
            .await
            .unwrap();
            let _ = done_tx.send(());
        });

        done_rx.recv_timeout(Duration::from_secs(3)).unwrap();
        drop(task);
        let mut raw = String::new();
        client.read_to_string(&mut raw).unwrap();
        assert!(
            raw.contains("HTTP/1.1 204 No Content\r\nConnection: keep-alive\r\n\r\n"),
            "{raw}"
        );
        assert!(
            raw.contains("HTTP/1.1 304 Not Modified\r\nConnection: close\r\n\r\n"),
            "{raw}"
        );
        assert!(
            !raw.to_ascii_lowercase().contains("content-length"),
            "{raw}"
        );
        assert!(!raw.contains("ignored"), "{raw}");
        rt.shutdown();
    }
}
