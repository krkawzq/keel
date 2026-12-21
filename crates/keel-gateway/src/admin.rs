//! Native HTTP/1.1 administration, event streams and a blocking JSON client.

mod events;
mod observability;

use std::borrow::Cow;
use std::collections::HashMap;
use std::future::Future;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::os::fd::AsRawFd;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::task::Poll;
use std::time::{Duration, Instant};

use keel_link::{
    Addr, CallId, CallOpts, Endpoint, EndpointOpts, Flush, Incoming, Link, Method, Prio, ReplyBody,
    Value,
};
use keel_router::wire::{
    ADMIN_CHUNK_STATUS, ADMIN_CLUSTER_STATUS, ADMIN_REPLICA_ROLE, AdminChunkStatusReq,
    AdminClusterStatusReq, AdminOpReply, MANAGEMENT, ManagementReq,
};
use keel_runtime::sync::{Permit, Semaphore, oneshot};
use keel_runtime::{
    AsyncFd, Cx, FdKey, Flow, Interest, JoinHandle, LoopConfig, LoopHandle, LoopId, Registrar,
    Runtime, Source, SourceHandle, spawn_local,
};
use parking_lot::Mutex;
use serde_json::{Value as JsonValue, json};

// Limit simultaneous Router scans and retained replies independently per listener.
const MAX_SNAPSHOTS: usize = 4;
const MAX_HEADER_BYTES: usize = 64 << 10;
const IO_TIMEOUT: Duration = Duration::from_secs(30);
const ACCEPT_ERR_BACKOFF: Duration = Duration::from_millis(50);

static NEXT_ADMIN_EP_ID: AtomicU64 = AtomicU64::new(1);

/// Configuration for [`AdminHttpServer`].
#[derive(Debug, Clone)]
pub struct AdminHttpConfig {
    pub bind: SocketAddr,
    pub rpc_timeout: Duration,
    pub max_body_bytes: usize,
}

impl Default for AdminHttpConfig {
    fn default() -> Self {
        Self {
            bind: "127.0.0.1:19080".parse().expect("valid default admin bind"),
            rpc_timeout: Duration::from_secs(30),
            max_body_bytes: 4 << 20,
        }
    }
}

/// Embedded console assets for a dedicated, GET-only monitoring listener.
pub struct ReadOnlyUi {
    pub html: &'static str,
    pub css: &'static str,
    pub js: &'static str,
}

/// Optional process-local control plane. Never exposed on the monitoring listener.
pub trait RuntimeAdmin: Send + Sync {
    fn request<'a>(
        self: Arc<Self>,
        method: &'a str,
        action: &'a str,
        body: &'a [u8],
    ) -> crate::BoxFuture<'a, (u16, JsonValue)>;
}

/// Serve snapshots, management operations and events using the router control plane.
pub struct AdminHttpServer {
    listener: TcpListener,
    local_addr: SocketAddr,
    config: AdminHttpConfig,
    link: Link,
    router_addr: Addr,
    delivery: Option<crate::DeliveryMetrics>,
    read_only_ui: Option<ReadOnlyUi>,
    runtime: Option<Arc<dyn RuntimeAdmin>>,
    observability: Option<observability::Access>,
}

impl AdminHttpServer {
    pub fn new(config: AdminHttpConfig, link: Link, router_addr: Addr) -> io::Result<Self> {
        if Instant::now().checked_add(config.rpc_timeout).is_none() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "admin RPC timeout out of range",
            ));
        }
        let listener = TcpListener::bind(config.bind)?;
        listener.set_nonblocking(true)?;
        let local_addr = listener.local_addr()?;
        Ok(Self {
            listener,
            local_addr,
            config,
            link,
            router_addr,
            delivery: None,
            read_only_ui: None,
            runtime: None,
            observability: None,
        })
    }

    /// Restrict this listener to the console and its snapshot allowlist.
    pub fn with_read_only_ui(mut self, ui: ReadOnlyUi) -> Self {
        self.read_only_ui = Some(ui);
        self
    }

    /// Expose the master's observation registry and optional durable history.
    /// A read-only UI listener may query the same sanitized records.
    pub fn with_observability(mut self, history: Option<Arc<keel_history::History>>) -> Self {
        self.observability = Some(observability::Access { history });
        self
    }

    pub fn with_runtime(mut self, admin: Arc<dyn RuntimeAdmin>) -> Self {
        self.runtime = Some(admin);
        self
    }

    /// Attach the local gateway's read-only output measurements.
    pub fn with_delivery_metrics(mut self, metrics: crate::DeliveryMetrics) -> Self {
        self.delivery = Some(metrics);
        self
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Runs the Admin HTTP server on the current `keel-runtime` loop until `shutdown` resolves.
    pub async fn serve(self, mut shutdown: impl Future<Output = ()> + Unpin) -> io::Result<()> {
        let ep_name = format!(
            "admin-http-{}",
            NEXT_ADMIN_EP_ID.fetch_add(1, Ordering::Relaxed)
        );
        let endpoint = self
            .link
            .endpoint(&ep_name, EndpointOpts::default())
            .map_err(|e| io::Error::other(format!("bind admin link endpoint: {e}")))?;
        let rpc_inner = Arc::new(AdminRpcInner {
            endpoint: Mutex::new(endpoint),
            calls: Mutex::new(HashMap::new()),
            closed: AtomicBool::new(false),
        });
        let source_handle = keel_runtime::Local::current()
            .loop_handle()
            .attach(AdminRpcSource {
                inner: rpc_inner.clone(),
                fd_key: None,
            });
        let source_guard = DetachOnDrop(source_handle);
        source_guard.0.attached().await.map_err(io::Error::other)?;

        let ctx = Arc::new(AdminContext {
            snapshot_slots: Semaphore::new(MAX_SNAPSHOTS),
            rpc: rpc_inner,
            read_only_ui: self.read_only_ui,
            runtime: self.runtime,
            observability: self.observability,
            delivery: self.delivery,
            router_addr: self.router_addr,
            config: self.config,
        });

        let async_fd = AsyncFd::new(self.listener.as_raw_fd(), Interest::READABLE)?;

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
                        if stream.set_nonblocking(true).is_err() {
                            continue;
                        }
                        let _ = stream.set_nodelay(true);
                        let ctx = ctx.clone();
                        drop(spawn_local(async move {
                            let _ = handle_admin_connection(stream, ctx).await;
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
                    Err(_) => {
                        guard.clear_ready();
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

        drop(async_fd);
        drop(self.listener);
        Ok(())
    }

    /// Spawns [`Self::serve`] onto an existing `keel-runtime` [`LoopHandle`].
    pub fn serve_on(
        self,
        handle: &LoopHandle,
        shutdown: impl Future<Output = ()> + Send + Unpin + 'static,
    ) -> JoinHandle<io::Result<()>> {
        handle.spawn_local(move || async move { self.serve(shutdown).await })
    }

    /// Runs [`Self::serve`] synchronously on a dedicated single-threaded `keel-runtime` loop
    /// until `shutdown` becomes `true`.
    pub fn run_blocking(self, shutdown: Arc<AtomicBool>) -> io::Result<()> {
        let link = self.link.clone();
        let rt = Runtime::builder()
            .add_loop(LoopConfig::current("keel-admin-http"))
            .build()?;
        let loop_handle = rt.loop_handle(LoopId(0));
        let link_handle = link
            .runtime_source(|_, _| Flow::Idle)
            .ok()
            .map(|src| loop_handle.attach(src));
        let res = rt.block_on(LoopId(0), async move {
            let shutdown_fut = std::pin::pin!(async move {
                while !shutdown.load(Ordering::Acquire) {
                    keel_runtime::sleep(Duration::from_millis(20)).await;
                }
            });
            self.serve(shutdown_fut).await
        })?;
        if let Some(lh) = link_handle {
            lh.detach();
        }
        rt.shutdown();
        res
    }
}

struct DetachOnDrop(SourceHandle);

impl Drop for DetachOnDrop {
    fn drop(&mut self) {
        self.0.detach();
    }
}

struct AdminRpcInner {
    closed: AtomicBool,
    endpoint: Mutex<Endpoint>,
    calls: Mutex<HashMap<CallId, oneshot::Sender<Result<ReplyBody, keel_link::Error>>>>,
}

impl AdminRpcInner {
    fn poll_endpoint(&self, cx: &mut Cx<'_>) -> Flow {
        loop {
            let ev = {
                let mut ep = self.endpoint.lock();
                ep.poll()
            };
            let Some(ev) = ev else {
                break;
            };
            if let Incoming::Reply { call, result } = ev
                && let Some(tx) = self.calls.lock().remove(&call)
            {
                let _ = tx.send(result);
            }
            cx.consume(1);
            if cx.should_yield() {
                return Flow::Again;
            }
        }
        Flow::Idle
    }

    async fn call<Q: Value, R: Value>(
        self: &Arc<Self>,
        to: Addr,
        method: &Method<Q, R>,
        req: Q,
        timeout: Duration,
    ) -> Result<R, keel_link::Error> {
        if self.closed.load(Ordering::Acquire) {
            return Err(keel_link::Error::Closed);
        }
        let method = *method;
        let (tx, rx) = oneshot::channel();
        let call_id = {
            let ep = self.endpoint.lock();
            let call_id = ep.call(
                to,
                &method,
                req,
                CallOpts {
                    prio: Prio::Normal,
                    flush: Flush::Now,
                    deadline: Some(Instant::now() + timeout),
                },
            )?;
            self.calls.lock().insert(call_id, tx);
            call_id
        };
        let guard = AdminCallGuard {
            inner: self.clone(),
            call_id: Some(call_id),
        };
        let reply = rx.await.map_err(|_| keel_link::Error::Closed)??;
        guard.disarm();
        reply.take(&method)
    }
}

struct AdminCallGuard {
    inner: Arc<AdminRpcInner>,
    call_id: Option<CallId>,
}

impl AdminCallGuard {
    fn disarm(mut self) {
        self.call_id = None;
    }
}

impl Drop for AdminCallGuard {
    fn drop(&mut self) {
        if let Some(call_id) = self.call_id.take() {
            self.inner.calls.lock().remove(&call_id);
            self.inner.endpoint.lock().cancel(call_id);
        }
    }
}

struct AdminRpcSource {
    inner: Arc<AdminRpcInner>,
    fd_key: Option<FdKey>,
}

impl Source for AdminRpcSource {
    fn name(&self) -> &str {
        "keel-admin-rpc"
    }

    fn attach(&mut self, reg: &mut Registrar<'_>) -> io::Result<()> {
        let fd = self.inner.endpoint.lock().wait_fd().as_raw_fd();
        let key = reg.register(fd, Interest::READABLE)?;
        self.fd_key = Some(key);
        reg.waker().wake();
        Ok(())
    }

    fn drive(&mut self, cx: &mut Cx<'_>) -> Flow {
        self.inner.poll_endpoint(cx)
    }

    fn detach(&mut self, reg: &mut Registrar<'_>) {
        // Connection tasks may outlive the listener. Wake pending calls and prevent
        // long-lived watches from submitting requests to a detached endpoint.
        self.inner.closed.store(true, Ordering::Release);
        self.inner.calls.lock().clear();
        if let Some(key) = self.fd_key.take() {
            let _ = reg.deregister(key);
        }
    }
}

struct AdminContext {
    snapshot_slots: Semaphore,
    read_only_ui: Option<ReadOnlyUi>,
    runtime: Option<Arc<dyn RuntimeAdmin>>,
    observability: Option<observability::Access>,
    delivery: Option<crate::DeliveryMetrics>,
    rpc: Arc<AdminRpcInner>,
    router_addr: Addr,
    config: AdminHttpConfig,
}

struct AdminHttpResponse {
    status: u16,
    content_type: &'static str,
    body: Cow<'static, [u8]>,
    _observation_slot: Option<keel_runtime::sync::Permit<'static>>,
}

impl AdminHttpResponse {
    fn json<T: serde::Serialize>(status: u16, value: &T) -> Self {
        let body = serde_json::to_vec(value).unwrap_or_else(|e| {
            format!(r#"{{"ok":false,"message":"serialize error: {e}"}}"#).into_bytes()
        });
        Self {
            status,
            content_type: "application/json",
            _observation_slot: None,
            body: Cow::Owned(body),
        }
    }

    fn asset(content_type: &'static str, text: &'static str) -> Self {
        Self {
            status: 200,
            content_type,
            _observation_slot: None,
            body: Cow::Borrowed(text.as_bytes()),
        }
    }

    fn error(status: u16, message: impl Into<String>) -> Self {
        Self::json(status, &json!({ "ok": false, "message": message.into() }))
    }
}

async fn handle_admin_connection(mut stream: TcpStream, ctx: Arc<AdminContext>) -> io::Result<()> {
    let async_fd = AsyncFd::new(stream.as_raw_fd(), Interest::READABLE | Interest::WRITABLE)?;
    let mut read_buf = Vec::with_capacity(4096);
    let mut requests = 0u32;
    loop {
        if requests == 32 {
            keel_runtime::yield_now().await;
            requests = 0;
        }
        requests += 1;
        let req = match read_admin_request(
            &mut stream,
            &async_fd,
            &mut read_buf,
            ctx.config.max_body_bytes,
        )
        .await
        {
            Ok(Some(req)) => req,
            Ok(None) => return Ok(()),
            Err((status, msg)) => {
                let resp = AdminHttpResponse::error(status, msg);
                let _ = write_admin_response(&mut stream, &async_fd, &resp, false).await;
                return Ok(());
            }
        };

        let keep_alive = req.keep_alive;
        if req.accept_events && req.method == "GET" && req.path() == events::PATH {
            return events::serve(&ctx, req, &mut stream, &async_fd).await;
        }
        // Charge until delivery ends so blocked readers cannot accumulate large replies.
        let _snapshot = match req.snapshot_slot(&ctx.snapshot_slots) {
            Ok(slot) => slot,
            Err(error) => return write_admin_response(&mut stream, &async_fd, &error, false).await,
        };
        let audit = observability::mutation(&req);
        let resp = dispatch_admin_request(&ctx, req).await;
        if let Some(change) = audit {
            change.num("http_status", u64::from(resp.status)).emit();
        }
        write_admin_response(&mut stream, &async_fd, &resp, keep_alive).await?;
        if !keep_alive {
            return Ok(());
        }
    }
}

async fn dispatch_admin_request(ctx: &AdminContext, req: ParsedRequest) -> AdminHttpResponse {
    let path = req.path();

    if let Some(ui) = &ctx.read_only_ui {
        if req.method != "GET" {
            return AdminHttpResponse::error(405, "read-only listener requires GET");
        }
        match path {
            "/" => return AdminHttpResponse::asset("text/html; charset=utf-8", ui.html),
            "/app.css" => return AdminHttpResponse::asset("text/css; charset=utf-8", ui.css),
            "/app.js" => return AdminHttpResponse::asset("text/javascript; charset=utf-8", ui.js),
            "/health"
            | "/admin/v1/cluster"
            | "/admin/v1/delivery"
            | "/admin/v1/chunk-cache"
            | "/admin/v1/operations"
            | "/admin/v1/migrations"
            | "/admin/v1/retired-nodes"
            | events::PATH => {}
            _ if ctx.observability.is_some() && observability::matches(path) => {}
            _ => return AdminHttpResponse::error(404, "unknown monitoring endpoint"),
        }
    }

    if let Some(access) = &ctx.observability
        && observability::matches(path)
    {
        return access.respond(req, ctx.config.rpc_timeout).await;
    }

    if let Some(action) = path.strip_prefix("/admin/v1/runtime")
        && (action.is_empty() || action.starts_with('/'))
        && let Some(runtime) = &ctx.runtime
    {
        if req
            .target
            .split_once('?')
            .is_some_and(|(_, q)| !q.is_empty())
        {
            return AdminHttpResponse::error(400, "runtime operations take a JSON body");
        }
        let (code, value) = runtime
            .clone()
            .request(&req.method, action, &req.body)
            .await;
        return AdminHttpResponse::json(code, &value);
    }

    if path == "/health" {
        return match req.method.as_str() {
            "GET" => AdminHttpResponse::json(200, &json!({ "status": "ok" })),
            _ => AdminHttpResponse::error(405, "GET required for /health"),
        };
    }

    if req.chunk_snapshot() {
        if req.method != "GET" {
            return AdminHttpResponse::error(405, "GET required for cache status");
        }
        let status = match ctx
            .rpc
            .call(
                ctx.router_addr,
                &ADMIN_CHUNK_STATUS,
                AdminChunkStatusReq {},
                ctx.config.rpc_timeout,
            )
            .await
        {
            Ok(status) => status,
            Err(err) => return link_error_response(err),
        };
        if let Some(name) = path.strip_prefix("/admin/v1/chunk-cache/workers/") {
            let name = percent_decode(name);
            return match status.workers.iter().find(|w| w.proc_name == name) {
                Some(worker) => AdminHttpResponse::json(200, worker),
                None => AdminHttpResponse::error(404, "unknown chunk worker"),
            };
        }
        return if path.ends_with("/workers") {
            AdminHttpResponse::json(200, &status.workers)
        } else {
            AdminHttpResponse::json(200, &status)
        };
    }

    if path == "/admin/v1/delivery" {
        if req.method != "GET" {
            return AdminHttpResponse::error(405, "GET required for delivery metrics");
        }
        return match &ctx.delivery {
            Some(metrics) => AdminHttpResponse::json(200, &metrics.snapshot()),
            None => AdminHttpResponse::error(404, "no local gateway delivery metrics attached"),
        };
    }

    if path == "/admin/v1/cluster" || path == "/admin/v1/nodes" {
        if req.method != "GET" {
            return AdminHttpResponse::error(405, format!("GET required for {path}"));
        }
        if req.target == "/admin/v1/cluster?view=summary" {
            #[derive(serde::Serialize)]
            struct Summary {
                #[serde(flatten)]
                status: keel_router::wire::AdminClusterStatusReply,
                fleet: keel_router::wire::fleet::FleetStatus,
            }
            return match ctx
                .rpc
                .call(
                    ctx.router_addr,
                    &keel_router::wire::ADMIN_CLUSTER_SUMMARY,
                    AdminClusterStatusReq {},
                    ctx.config.rpc_timeout,
                )
                .await
            {
                Ok(reply) => AdminHttpResponse::json(
                    200,
                    &Summary {
                        status: reply.status,
                        fleet: reply.fleet,
                    },
                ),
                Err(err) => link_error_response(err),
            };
        }
        return match ctx
            .rpc
            .call(
                ctx.router_addr,
                &ADMIN_CLUSTER_STATUS,
                AdminClusterStatusReq {},
                ctx.config.rpc_timeout,
            )
            .await
        {
            Ok(reply) => AdminHttpResponse::json(200, &reply),
            Err(err) => link_error_response(err),
        };
    }

    // Serde also accepts positional arrays for structs. Administrative
    // mutations must identify the replica and generation by field name.
    if req.method == "POST"
        && matches!(
            path,
            "/admin/v1/replicas/resource"
                | "/admin/v1/replicas/role"
                | "/admin/v1/loans"
                | "/admin/v1/loans/preview"
        )
        && req.body.trim_ascii_start().first() != Some(&b'{')
    {
        return AdminHttpResponse::error(400, "expected a JSON object");
    }

    if path == "/admin/v1/replicas/resource" {
        if req.method != "POST" {
            return AdminHttpResponse::error(405, "POST required for replica resources");
        }
        let body = match serde_json::from_slice(&req.body) {
            Ok(body) => body,
            Err(error) => {
                return AdminHttpResponse::error(400, format!("invalid resource request: {error}"));
            }
        };
        return call_admin_op(ctx, &keel_router::wire::ADMIN_REPLICA_RESOURCE, body).await;
    }

    if path == "/admin/v1/loans" || path.starts_with("/admin/v1/loans/") {
        use keel_router::wire::{ADMIN_LOAN, LoanRequest};
        let rest = path.strip_prefix("/admin/v1/loans/").unwrap_or("");
        let op = match (req.method.as_str(), rest) {
            ("POST", "" | "preview") => match serde_json::from_slice(&req.body) {
                Ok(spec) if rest.is_empty() => LoanRequest::Submit(spec),
                Ok(spec) => LoanRequest::Preview(spec),
                Err(e) => {
                    return AdminHttpResponse::error(400, format!("invalid loan request {e}"));
                }
            },
            ("GET", "") => LoanRequest::List,
            ("GET", id) if !id.contains('/') => LoanRequest::Get(id.into()),
            ("POST", suffix)
                if suffix
                    .strip_suffix("/recall")
                    .is_some_and(|id| !id.is_empty() && !id.contains('/')) =>
            {
                LoanRequest::Recall(suffix.strip_suffix("/recall").unwrap().into())
            }
            _ => return AdminHttpResponse::error(405, "invalid loan operation"),
        };
        return match ctx
            .rpc
            .call(ctx.router_addr, &ADMIN_LOAN, op, ctx.config.rpc_timeout)
            .await
        {
            Ok(reply) => AdminHttpResponse {
                status: reply.status,
                content_type: "application/json",
                _observation_slot: None,
                body: Cow::Owned(reply.body.into_bytes()),
            },
            Err(err) => link_error_response(err),
        };
    }

    if path == "/admin/v1/replicas/role" {
        if req.method != "POST" {
            return AdminHttpResponse::error(405, "POST required for replica role change");
        }
        let body = match serde_json::from_slice(&req.body) {
            Ok(body) => body,
            Err(error) => {
                return AdminHttpResponse::error(400, format!("invalid role change: {error}"));
            }
        };
        return call_admin_op(ctx, &ADMIN_REPLICA_ROLE, body).await;
    }

    if let Some(rest) = path.strip_prefix("/admin/v1/replicas/")
        && let Some(id_seg) = rest.strip_suffix("/recover")
        && !id_seg.is_empty()
        && !id_seg.contains('/')
    {
        if req.method != "POST" {
            return AdminHttpResponse::error(405, "POST required for replica recovery");
        }
        let replica_id = match percent_decode(id_seg).parse::<u32>() {
            Ok(id) => keel_router::ReplicaId(id),
            Err(error) => {
                return AdminHttpResponse::error(
                    400,
                    format!("invalid replica id '{id_seg}': {error}"),
                );
            }
        };
        #[derive(serde::Deserialize, Default)]
        #[serde(default)]
        struct RecoverBody {
            force_cold: bool,
        }
        let body: RecoverBody = if req.body.iter().all(|b| b.is_ascii_whitespace()) {
            RecoverBody::default()
        } else {
            match serde_json::from_slice(&req.body) {
                Ok(parsed) => parsed,
                Err(error) => {
                    return AdminHttpResponse::error(
                        400,
                        format!("invalid recover request body: {error}"),
                    );
                }
            }
        };
        return call_admin_op(
            ctx,
            &keel_router::wire::ADMIN_REPLICA_RECOVER,
            keel_router::wire::AdminReplicaRecoverReq {
                replica_id,
                force_cold: body.force_cold,
            },
        )
        .await;
    }

    if req.method == "GET"
        && let Some(segment) = req.node_segment()
    {
        let decoded = percent_decode(segment);
        let reply = match ctx
            .rpc
            .call(
                ctx.router_addr,
                &ADMIN_CLUSTER_STATUS,
                AdminClusterStatusReq {},
                ctx.config.rpc_timeout,
            )
            .await
        {
            Ok(reply) => reply,
            Err(err) => return link_error_response(err),
        };
        let numeric_id = decoded.parse::<u32>().ok();
        let found = reply
            .nodes
            .iter()
            .filter(|n| match numeric_id {
                Some(id) => n.node_id.0 == id,
                None => n.name == decoded || n.proc_name == decoded,
            })
            .max_by_key(|n| (n.name == decoded, n.node_id));
        return match found {
            Some(node) => AdminHttpResponse::json(200, node),
            None => AdminHttpResponse::error(404, format!("unknown node '{decoded}'")),
        };
    }

    match path
        .strip_prefix("/admin/v1/")
        .and_then(|p| p.split('/').next())
    {
        Some("nodes" | "operations" | "events" | "retired-nodes" | "migrations") => {
            let Ok(body) = String::from_utf8(req.body) else {
                return AdminHttpResponse::error(400, "request body must be UTF-8");
            };
            call_management(
                ctx,
                ManagementReq {
                    method: req.method,
                    path: req.target,
                    body,
                },
            )
            .await
        }
        _ => AdminHttpResponse::error(404, format!("unknown admin endpoint: {path}")),
    }
}

async fn call_management(ctx: &AdminContext, req: ManagementReq) -> AdminHttpResponse {
    match ctx
        .rpc
        .call(ctx.router_addr, &MANAGEMENT, req, ctx.config.rpc_timeout)
        .await
    {
        Ok(reply) => AdminHttpResponse {
            status: reply.status,
            content_type: "application/json",
            _observation_slot: None,
            body: Cow::Owned(reply.body.into_bytes()),
        },
        Err(err) => link_error_response(err),
    }
}

async fn call_admin_op<Q: Value>(
    ctx: &AdminContext,
    method: &Method<Q, AdminOpReply>,
    req: Q,
) -> AdminHttpResponse {
    match ctx
        .rpc
        .call(ctx.router_addr, method, req, ctx.config.rpc_timeout)
        .await
    {
        Ok(reply) => {
            let status = if reply.ok {
                200
            } else if reply.node_id.is_none() {
                404
            } else {
                409
            };
            AdminHttpResponse::json(status, &reply)
        }
        Err(err) => link_error_response(err),
    }
}

fn link_error_response(err: keel_link::Error) -> AdminHttpResponse {
    let status = match err {
        keel_link::Error::NoRoute
        | keel_link::Error::PeerLost
        | keel_link::Error::NoEndpoint
        | keel_link::Error::Closed
        | keel_link::Error::Aborted
        | keel_link::Error::Full => 503,
        keel_link::Error::Timeout => 504,
        _ => 500,
    };
    AdminHttpResponse::error(status, format!("router RPC failed: {err}"))
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Minimal Async HTTP/1.1 Parsing & Writing
// ---------------------------------------------------------------------------

struct ParsedRequest {
    method: String,
    target: String,
    body: Vec<u8>,
    keep_alive: bool,
    accept_events: bool,
    last_event_id: Option<String>,
}

impl ParsedRequest {
    fn chunk_snapshot(&self) -> bool {
        let path = self.path();
        matches!(
            path,
            "/admin/v1/chunk-cache" | "/admin/v1/chunk-cache/workers"
        ) || path.starts_with("/admin/v1/chunk-cache/workers/")
    }

    fn node_segment(&self) -> Option<&str> {
        self.path()
            .strip_prefix("/admin/v1/nodes/")
            .filter(|name| !name.contains('/'))
    }

    fn snapshot_slot<'a>(
        &self,
        slots: &'a Semaphore,
    ) -> Result<Option<Permit<'a>>, AdminHttpResponse> {
        let snapshot = matches!(self.path(), "/admin/v1/cluster" | "/admin/v1/nodes")
            || self.chunk_snapshot()
            || self.node_segment().is_some();
        if self.method != "GET" || !snapshot {
            return Ok(None);
        }
        slots
            .try_acquire(1)
            .map(Some)
            .map_err(|_| AdminHttpResponse::error(429, "too many concurrent cluster snapshots"))
    }

    fn path(&self) -> &str {
        let path = self
            .target
            .split('?')
            .next()
            .unwrap_or("")
            .trim_end_matches('/');
        if path.is_empty() { "/" } else { path }
    }
}

async fn read_admin_request(
    stream: &mut TcpStream,
    async_fd: &AsyncFd,
    buf: &mut Vec<u8>,
    max_body_bytes: usize,
) -> Result<Option<ParsedRequest>, (u16, String)> {
    let mut budget = ReadBudget {
        deadline: keel_runtime::now() + IO_TIMEOUT,
        reads: 0,
        lines: 0,
    };
    let mut scanned = 0usize;
    let header_end = loop {
        let start = scanned.saturating_sub(3);
        if let Some(offset) = find_subslice(&buf[start..], b"\r\n\r\n") {
            let pos = offset + start;
            if pos > MAX_HEADER_BYTES {
                return Err((431, "HTTP headers too large".into()));
            }
            break pos;
        }
        scanned = buf.len();
        // Bytes past the limit may only belong to a split delimiter.
        if scanned > MAX_HEADER_BYTES
            && !(1..=3).any(|n| scanned - n <= MAX_HEADER_BYTES && buf.ends_with(&b"\r\n\r\n"[..n]))
        {
            return Err((431, "HTTP headers too large".into()));
        }
        match budget.read(stream, async_fd, buf).await {
            Ok(0) => return Ok(None),
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::TimedOut => {
                return Err((408, "request timed out".into()));
            }
            Err(_) => return Ok(None),
        }
    };

    let head_str = std::str::from_utf8(&buf[..header_end])
        .map_err(|_| (400u16, "non-UTF8 HTTP headers".to_string()))?;
    let mut lines = head_str.split("\r\n");
    let req_line = lines
        .next()
        .ok_or_else(|| (400u16, "missing HTTP request line".to_string()))?;
    let mut parts = req_line.split(' ');
    let method = parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| (400u16, "missing HTTP method".to_string()))?
        .to_owned();
    let target = parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| (400u16, "missing HTTP path".to_string()))?
        .to_owned();
    let version = parts
        .next()
        .ok_or_else(|| (400u16, "missing HTTP version".to_string()))?;
    if parts.next().is_some() || (version != "HTTP/1.1" && version != "HTTP/1.0") {
        return Err((400, "malformed HTTP request line".into()));
    }

    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    let mut saw_close = false;
    let mut saw_keep_alive = false;
    let mut accept_events = false;
    let mut last_event_id = None;
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let Some((name, value)) = line.split_once(':') else {
            return Err((400, "malformed HTTP header".into()));
        };
        if name.is_empty()
            || !name.bytes().all(crate::http::is_http_token_byte)
            || value.bytes().any(|b| (b < b' ' && b != b'\t') || b == 0x7f)
        {
            return Err((400, "malformed HTTP header".into()));
        }
        let val = value.trim_matches([' ', '\t']);
        if name.eq_ignore_ascii_case("content-length") {
            let parsed = val
                .parse::<usize>()
                .map_err(|_| (400u16, "invalid Content-Length".to_string()))?;
            if !val.bytes().all(|b| b.is_ascii_digit())
                || content_length.is_some_and(|n| n != parsed)
            {
                return Err((400, "invalid or conflicting Content-Length".into()));
            }
            content_length = Some(parsed);
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            if chunked || !val.eq_ignore_ascii_case("chunked") {
                return Err((400, "expected a single chunked Transfer-Encoding".into()));
            }
            chunked = true;
        } else if name.eq_ignore_ascii_case("accept") {
            accept_events |= events::accepted(val);
        } else if name.eq_ignore_ascii_case("last-event-id") && !val.is_empty() {
            last_event_id = Some(val.to_owned());
        } else if name.eq_ignore_ascii_case("connection") {
            for tok in val.split(',').map(str::trim) {
                if tok.eq_ignore_ascii_case("close") {
                    saw_close = true;
                } else if tok.eq_ignore_ascii_case("keep-alive") {
                    saw_keep_alive = true;
                }
            }
        }
    }

    if chunked && content_length.is_some() {
        return Err((400, "conflicting body framing".into()));
    }
    let keep_alive = if version == "HTTP/1.1" {
        !saw_close
    } else {
        saw_keep_alive && !saw_close
    };

    buf.drain(..header_end + 4);

    let body = if chunked {
        ChunkReader {
            stream,
            fd: async_fd,
            buf,
            cursor: 0,
            budget,
        }
        .body(max_body_bytes)
        .await?
    } else if let Some(len) = content_length {
        if len > max_body_bytes {
            return Err((413, "request body too large".into()));
        }
        while buf.len() < len {
            match budget.read(stream, async_fd, buf).await {
                Ok(0) => return Err((400, "unexpected EOF reading body".into())),
                Ok(_) => {}
                Err(e) if e.kind() == io::ErrorKind::TimedOut => {
                    return Err((408, "body read timed out".into()));
                }
                Err(e) => return Err((400, format!("body read failed: {e}"))),
            }
        }
        buf.drain(..len).collect()
    } else {
        Vec::new()
    };

    Ok(Some(ParsedRequest {
        method,
        target,
        body,
        keep_alive,
        accept_events,
        last_event_id,
    }))
}

// Ready sockets and fully buffered chunks can both bypass readiness waits.
struct ReadBudget {
    deadline: Instant,
    reads: usize,
    lines: usize,
}

impl ReadBudget {
    const LINES_PER_TURN: usize = 256;

    fn check_deadline(&self) -> io::Result<()> {
        if keel_runtime::now() >= self.deadline {
            return Err(io::ErrorKind::TimedOut.into());
        }
        Ok(())
    }

    async fn checkpoint(&mut self) -> io::Result<()> {
        if self.reads >= 32 || self.lines >= Self::LINES_PER_TURN {
            self.reads = 0;
            self.lines = 0;
            keel_runtime::yield_now().await;
        }
        self.check_deadline()
    }

    async fn read(
        &mut self,
        stream: &mut TcpStream,
        fd: &AsyncFd,
        buf: &mut Vec<u8>,
    ) -> io::Result<usize> {
        self.checkpoint().await?;
        self.reads += 1;
        let n = read_more_async(stream, fd, buf, self.deadline).await?;
        self.check_deadline()?;
        Ok(n)
    }
}

struct ChunkReader<'a> {
    stream: &'a mut TcpStream,
    fd: &'a AsyncFd,
    buf: &'a mut Vec<u8>,
    cursor: usize,
    budget: ReadBudget,
}

impl ChunkReader<'_> {
    fn available(&self) -> &[u8] {
        &self.buf[self.cursor..]
    }

    async fn refill(&mut self) -> Result<(), (u16, String)> {
        if self.cursor != 0 {
            self.buf.drain(..self.cursor);
            self.cursor = 0;
        }
        match self.budget.read(self.stream, self.fd, self.buf).await {
            Ok(0) => Err((400, "unexpected EOF in chunked body".into())),
            Ok(_) => Ok(()),
            Err(e) if e.kind() == io::ErrorKind::TimedOut => {
                Err((408, "chunked body read timed out".into()))
            }
            Err(e) => Err((400, format!("chunked read failed: {e}"))),
        }
    }

    async fn line(
        &mut self,
        limit: usize,
        error: (u16, &'static str),
    ) -> Result<&[u8], (u16, String)> {
        if self.budget.lines >= ReadBudget::LINES_PER_TURN {
            self.budget
                .checkpoint()
                .await
                .map_err(|_| (408, "chunked body read timed out".to_owned()))?;
        }
        self.budget.lines += 1;
        let mut scanned = 0usize;
        loop {
            // Offsets refer to the unread suffix, even if a refill moves it.
            let start = scanned.saturating_sub(1);
            if let Some(offset) = find_subslice(&self.available()[start..], b"\r\n") {
                let len = start + offset;
                if len > limit {
                    return Err((error.0, error.1.into()));
                }
                let pos = self.cursor;
                self.cursor += len + 2;
                return Ok(&self.buf[pos..pos + len]);
            }
            scanned = self.available().len();
            if scanned > limit && !(scanned == limit + 1 && self.available().ends_with(b"\r")) {
                return Err((error.0, error.1.into()));
            }
            self.refill().await?;
        }
    }

    async fn body(mut self, max_body_bytes: usize) -> Result<Vec<u8>, (u16, String)> {
        let mut out = Vec::new();
        loop {
            let line = self.line(4096, (400, "chunk size line too long")).await?;
            let size_line = std::str::from_utf8(line)
                .map_err(|_| (400u16, "non-UTF8 chunk size".to_string()))?;
            let hex = size_line.split(';').next().unwrap_or("").trim();
            let mut remaining = usize::from_str_radix(hex, 16)
                .map_err(|_| (400u16, "invalid chunk size".to_string()))?;
            if remaining == 0 {
                let mut space = MAX_HEADER_BYTES;
                loop {
                    let error = (431, "chunk trailers too large");
                    space = space
                        .checked_sub(2)
                        .ok_or_else(|| (error.0, error.1.to_owned()))?;
                    let trailer = self.line(space, error).await?;
                    if trailer.is_empty() {
                        self.buf.drain(..self.cursor);
                        return Ok(out);
                    }
                    space -= trailer.len();
                }
            }
            if remaining > max_body_bytes - out.len() {
                return Err((413, "request body too large".into()));
            }
            while remaining > 0 {
                if self.available().is_empty() {
                    self.refill().await?;
                }
                let n = remaining.min(self.available().len());
                out.extend_from_slice(&self.available()[..n]);
                self.cursor += n;
                remaining -= n;
            }
            while self.available().len() < 2 {
                self.refill().await?;
            }
            if !self.available().starts_with(b"\r\n") {
                return Err((400, "missing CRLF after chunk".into()));
            }
            self.cursor += 2;
        }
    }
}

async fn read_more_async(
    stream: &mut TcpStream,
    async_fd: &AsyncFd,
    buf: &mut Vec<u8>,
    deadline: Instant,
) -> io::Result<usize> {
    let mut tmp = [0u8; 4096];
    loop {
        match stream.read(&mut tmp) {
            Ok(n) => {
                buf.extend_from_slice(&tmp[..n]);
                return Ok(n);
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                let mut guard = keel_runtime::timeout_at(deadline, async_fd.readable())
                    .await
                    .map_err(|_| io::Error::new(io::ErrorKind::TimedOut, "read timed out"))??;
                match stream.read(&mut tmp) {
                    Ok(n) => {
                        buf.extend_from_slice(&tmp[..n]);
                        return Ok(n);
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        guard.clear_ready();
                    }
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e),
                }
            }
            Err(e) => return Err(e),
        }
    }
}

async fn write_admin_response(
    stream: &mut TcpStream,
    async_fd: &AsyncFd,
    resp: &AdminHttpResponse,
    keep_alive: bool,
) -> io::Result<()> {
    let header = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: {}\r\n\
         Cache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n\
         Content-Security-Policy: default-src 'self'; img-src 'self' data:; base-uri 'none'; frame-ancestors 'none'; form-action 'none'; object-src 'none'\r\n\r\n",
        resp.status,
        reason_phrase(resp.status),
        resp.content_type,
        resp.body.len(),
        if keep_alive { "keep-alive" } else { "close" }
    );
    let deadline = keel_runtime::now() + IO_TIMEOUT;
    write_all_async(stream, async_fd, header.as_bytes(), deadline).await?;
    if !resp.body.is_empty() {
        write_all_async(stream, async_fd, &resp.body, deadline).await?;
    }
    Ok(())
}

async fn write_all_async(
    stream: &mut TcpStream,
    async_fd: &AsyncFd,
    mut bytes: &[u8],
    deadline: Instant,
) -> io::Result<()> {
    while !bytes.is_empty() {
        match stream.write(bytes) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "socket closed during write",
                ));
            }
            Ok(n) => bytes = &bytes[n..],
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                let mut guard = keel_runtime::timeout_at(deadline, async_fd.writable())
                    .await
                    .map_err(|_| io::Error::new(io::ErrorKind::TimedOut, "write timed out"))??;
                match stream.write(bytes) {
                    Ok(0) => {
                        return Err(io::Error::new(
                            io::ErrorKind::WriteZero,
                            "socket closed during write",
                        ));
                    }
                    Ok(n) => bytes = &bytes[n..],
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        guard.clear_ready();
                    }
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e),
                }
            }
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        202 => "Accepted",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        409 => "Conflict",
        413 => "Payload Too Large",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        _ => "Status",
    }
}

// ---------------------------------------------------------------------------
// Minimal std-only HTTP/1.1 Admin Client
// ---------------------------------------------------------------------------

/// Minimal zero-dependency HTTP/1.1 client over `std::net::TcpStream` for talking to
/// [`AdminHttpServer`].
#[derive(Debug, Clone)]
pub struct AdminHttpClient {
    addr: String,
    timeout: Duration,
}

impl AdminHttpClient {
    /// Creates a client targeting `"http://host:port"` or `"host:port"`.
    pub fn new(base_url: impl Into<String>) -> Self {
        let raw = base_url.into();
        let trimmed = raw
            .trim()
            .strip_prefix("http://")
            .unwrap_or(raw.trim())
            .trim_end_matches('/')
            .to_owned();
        Self {
            addr: trimmed,
            timeout: Duration::from_secs(30),
        }
    }

    pub fn from_addr(addr: SocketAddr) -> Self {
        Self {
            addr: addr.to_string(),
            timeout: Duration::from_secs(30),
        }
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Sends one HTTP/1.1 request and returns `(status_code, response_body)`.
    pub fn request(
        &self,
        method: &str,
        path: &str,
        body: Option<&str>,
    ) -> io::Result<(u16, String)> {
        let sock_addr = self.addr.to_socket_addrs()?.next().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "cannot resolve admin addr")
        })?;
        let mut stream = TcpStream::connect_timeout(&sock_addr, self.timeout)?;
        stream.set_read_timeout(Some(self.timeout))?;
        stream.set_write_timeout(Some(self.timeout))?;

        let req_path = if path.starts_with('/') {
            path.to_owned()
        } else {
            format!("/{path}")
        };
        let body_bytes = body.map_or(&[][..], str::as_bytes);
        let mut req_head = format!(
            "{method} {req_path} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\nContent-Length: {}\r\n",
            self.addr,
            body_bytes.len()
        );
        if body.is_some() {
            req_head.push_str("Content-Type: application/json\r\n");
        }
        req_head.push_str("\r\n");

        stream.write_all(req_head.as_bytes())?;
        if !body_bytes.is_empty() {
            stream.write_all(body_bytes)?;
        }
        stream.flush()?;

        let mut raw = Vec::new();
        stream.read_to_end(&mut raw)?;

        let header_end = find_subslice(&raw, b"\r\n\r\n")
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "malformed HTTP response"))?;
        let head_str = std::str::from_utf8(&raw[..header_end])
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "non-UTF8 response headers"))?;
        let mut lines = head_str.split("\r\n");
        let status_line = lines
            .next()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing status line"))?;
        let status = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "invalid HTTP status code")
            })?;

        let mut chunked = false;
        let mut content_length: Option<usize> = None;
        for line in lines {
            if let Some((name, value)) = line.split_once(':') {
                let val = value.trim();
                if name.eq_ignore_ascii_case("transfer-encoding")
                    && val.to_ascii_lowercase().contains("chunked")
                {
                    chunked = true;
                } else if name.eq_ignore_ascii_case("content-length") {
                    content_length = Some(val.parse::<usize>().map_err(|_| {
                        io::Error::new(io::ErrorKind::InvalidData, "invalid response length")
                    })?);
                }
            }
        }

        let body_slice = &raw[header_end + 4..];
        let decoded_body = if chunked {
            decode_chunked_sync(body_slice)?
        } else if let Some(len) = content_length {
            body_slice
                .get(..len)
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::UnexpectedEof, "truncated admin response")
                })?
                .to_vec()
        } else {
            body_slice.to_vec()
        };

        let text = String::from_utf8(decoded_body)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "non-UTF8 response body"))?;
        Ok((status, text))
    }
}

fn decode_chunked_sync(mut input: &[u8]) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let Some(pos) = find_subslice(input, b"\r\n") else {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated chunked response",
            ));
        };
        let line = std::str::from_utf8(&input[..pos])
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid chunk header"))?;
        let hex = line.split(';').next().unwrap_or("").trim();
        let len = usize::from_str_radix(hex, 16)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid chunk length"))?;
        input = &input[pos + 2..];
        if len == 0 {
            if !input.starts_with(b"\r\n") && find_subslice(input, b"\r\n\r\n").is_none() {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated chunk trailers",
                ));
            }
            return Ok(out);
        }
        let Some(frame_len) = len.checked_add(2).filter(|&n| n <= input.len()) else {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated chunk payload",
            ));
        };
        if &input[len..frame_len] != b"\r\n" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "missing chunk terminator",
            ));
        }
        out.extend_from_slice(&input[..len]);
        input = &input[frame_len..];
    }
}

#[test]
fn chunked_admin_response_checks_frame_boundaries() {
    for len in [usize::MAX - 1, usize::MAX] {
        assert!(decode_chunked_sync(format!("{len:x}\r\n").as_bytes()).is_err());
    }
    assert!(decode_chunked_sync(b"1\r\naXX0\r\n").is_err());
    assert!(decode_chunked_sync(b"1\r\na\r\n0\r\n").is_err());
    assert_eq!(decode_chunked_sync(b"1\r\na\r\n0\r\n\r\n").unwrap(), b"a");
}

#[cfg(test)]
mod snapshot_tests {
    use super::*;

    #[test]
    fn saturated_snapshot_reads_leave_health_and_mutations_available() {
        let slots = Semaphore::new(MAX_SNAPSHOTS);
        let request = |method: &str, target: &str| ParsedRequest {
            method: method.into(),
            target: target.into(),
            body: vec![],
            keep_alive: true,
            accept_events: false,
            last_event_id: None,
        };
        let mut pending = Vec::new();
        for path in [
            "/admin/v1/cluster?view=summary",
            "/admin/v1/nodes",
            "/admin/v1/nodes/one",
            "/admin/v1/chunk-cache/workers/one",
        ]
        .into_iter()
        .cycle()
        .take(MAX_SNAPSHOTS)
        {
            let Ok(Some(slot)) = request("GET", path).snapshot_slot(&slots) else {
                panic!("expected a snapshot permit for {path}");
            };
            pending.push(slot);
        }
        for _ in 0..128 {
            assert!(matches!(
                request("GET", "/admin/v1/cluster/").snapshot_slot(&slots),
                Err(e) if e.status == 429
            ));
        }
        for (method, path) in [
            ("GET", "/health"),
            ("GET", "/admin/v1/nodes/1/health"),
            ("POST", "/admin/v1/nodes/1/drain"),
            ("DELETE", "/admin/v1/nodes/1"),
        ] {
            assert!(matches!(
                request(method, path).snapshot_slot(&slots),
                Ok(None)
            ));
        }
        pending.pop();
        assert!(matches!(
            request("GET", "/admin/v1/cluster").snapshot_slot(&slots),
            Ok(Some(_))
        ));
        drop(pending);
        assert_eq!(slots.available(), MAX_SNAPSHOTS);
    }
}

#[cfg(test)]
mod upload_tests {
    use super::*;
    use std::task::{Context, Waker};

    fn tcp_pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        server.set_nonblocking(true).unwrap();
        (client, server)
    }

    #[test]
    fn split_delimiters_at_admin_limits_and_excess_trailers() {
        let rt = Runtime::builder()
            .add_loop(LoopConfig::current("admin-boundaries"))
            .build()
            .unwrap();
        let (mut client, mut server) = tcp_pair();
        rt.block_on(LoopId(0), async {
            let fd = AsyncFd::new(server.as_raw_fd(), Interest::READABLE).unwrap();
            let head = b"POST /admin/v1/runtime HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n";
            let mut buf = head.to_vec();
            buf.extend_from_slice(b"1;");
            buf.extend_from_slice(&vec![b'x'; 4094]);
            buf.push(b'\r');
            client.write_all(b"\nx\r\n0\r\n\r\n").unwrap();
            let req = read_admin_request(&mut server, &fd, &mut buf, 1)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(req.body, b"x");
            assert!(buf.is_empty());

            for extra in [0, 1] {
                buf.clear();
                buf.extend_from_slice(head);
                buf.extend_from_slice(b"0\r\nX:");
                buf.extend_from_slice(&vec![b'y'; MAX_HEADER_BYTES - 6 + extra]);
                buf.extend_from_slice(b"\r\n\r\n");
                let result = read_admin_request(&mut server, &fd, &mut buf, 1).await;
                if extra == 0 {
                    assert!(result.unwrap().unwrap().body.is_empty());
                } else {
                    assert!(matches!(result, Err((431, _))));
                }
            }
        })
        .unwrap();
        rt.shutdown();
    }

    #[test]
    fn readable_content_length_cannot_outlive_the_admin_deadline() {
        let (clock, manual) = keel_runtime::Clock::manual();
        let rt = Runtime::builder()
            .clock(clock)
            .add_loop(LoopConfig::current("admin-deadline"))
            .build()
            .unwrap();
        let (mut client, mut server) = tcp_pair();
        rt.block_on(LoopId(0), async {
            let fd = AsyncFd::new(server.as_raw_fd(), Interest::READABLE).unwrap();
            let mut buf = b"POST /admin/v1/runtime HTTP/1.1\r\nContent-Length: 1\r\n\r\n".to_vec();
            let mut request = std::pin::pin!(read_admin_request(&mut server, &fd, &mut buf, 1));
            let mut cx = Context::from_waker(Waker::noop());
            assert!(request.as_mut().poll(&mut cx).is_pending());
            client.write_all(b"x").unwrap();
            manual.advance(IO_TIMEOUT);
            assert!(matches!(request.await, Err((408, _))));
        })
        .unwrap();
        rt.shutdown();
    }

    #[test]
    fn buffered_admin_chunks_yield_expire_and_preserve_pipeline() {
        let (clock, manual) = keel_runtime::Clock::manual();
        let rt = Runtime::builder()
            .clock(clock)
            .add_loop(LoopConfig::current("admin-upload"))
            .build()
            .unwrap();
        let (_client, mut server) = tcp_pair();
        rt.block_on(LoopId(0), async {
            let fd = AsyncFd::new(server.as_raw_fd(), Interest::READABLE).unwrap();
            for expire in [true, false] {
                let mut buf =
                    b"POST /admin/v1/runtime HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"
                        .to_vec();
                buf.extend_from_slice(&b"1\r\nx\r\n".repeat(1024));
                buf.extend_from_slice(b"0\r\n");
                buf.extend_from_slice(&b"X: a\r\n".repeat(512));
                buf.extend_from_slice(b"\r\nGET /health HTTP/1.1\r\n\r\n");
                let result = {
                    let mut request =
                        std::pin::pin!(read_admin_request(&mut server, &fd, &mut buf, 1024));
                    let mut cx = Context::from_waker(Waker::noop());
                    assert!(request.as_mut().poll(&mut cx).is_pending());
                    if expire {
                        manual.advance(IO_TIMEOUT);
                    }
                    request.await
                };
                if expire {
                    assert!(matches!(result, Err((408, _))));
                } else {
                    assert_eq!(result.unwrap().unwrap().body, vec![b'x'; 1024]);
                    let next = read_admin_request(&mut server, &fd, &mut buf, 1024)
                        .await
                        .unwrap()
                        .unwrap();
                    assert_eq!(next.path(), "/health");
                    assert!(buf.is_empty());
                }
            }
        })
        .unwrap();
        rt.shutdown();
    }
}
