//! Pooled multi-node preprocessing framework over `keel-link` and `keel-multithread`.
//!
//! `keel-gateway` stays model-agnostic: concrete models in `keel-models` implement
//! [`PreprocessHandler`] and mount [`PreprocessWorker`] on any Host node (including the
//! Gateway node itself and GPU Node Masters with idle Host CPU/RAM).

mod pressure;

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::io;
use std::os::fd::AsRawFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::admission::{Budget, MediaLimits, Permit, RequestLimits};
use bytes::Bytes;
use keel_link::{
    Addr, CallId, CallOpts, Endpoint, EpId, Incoming, Link, Method, Peer, PeerEvent, ProcName,
    RejectReason, RequestId as LinkRequestId, SessionId, Watch,
};
use keel_multithread::{Group, Lane, Pool};
use keel_protocol::{ApiError, Surface};
pub use keel_router::wire::{DECODE_MEDIA, DecodeMediaReply, DecodeMediaReq};
use keel_router::wire::{DROP_MEDIA, PreprocessLoadReport, RELEASE_PROGRAM, ReleaseProgramMsg};
use keel_router::{BillingIdentity, IngressReturn, PreprocessedJob, ReqId, TierId};
use keel_runtime::{Cx, FdKey, Flow, Interest, Registrar, Source};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Wire protocol between Gateway / Prefill Node Master and PreprocessWorker
// ---------------------------------------------------------------------------

/// Phase-A preprocessing request sent from Gateway to a selected Host `PreprocessWorker`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreprocessInput {
    pub trace_id: u128,
    pub key_hints: keel_router::KeyHints,
    pub req_id: ReqId,
    pub surface: Surface,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    pub tier: TierId,
    pub priority: i32,
    pub tenant: Vec<u8>,
    pub billing: BillingIdentity,
    pub ingress: IngressReturn,
}

/// Phase-A preprocessing outcome returned by a `PreprocessWorker`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum PreprocessOutcome {
    /// Lightweight job ready to enqueue in `keel-router` before Prefill.
    Job(Box<PreprocessedJob>),
    /// Direct response for `/v1/messages/count_tokens`.
    CountTokens { input_tokens: u32 },
}

impl PreprocessOutcome {
    /// Capture this before replacing worker-provided request or trace metadata.
    pub fn program_release(&self) -> Option<ReleaseProgramMsg> {
        match self {
            Self::Job(job) if job.engine_extra.has_compiled_constraint() => {
                Some(ReleaseProgramMsg {
                    req_id: job.req_id,
                    trace_id: job.trace_id,
                })
            }
            _ => None,
        }
    }
}

/// Structured preprocessing error alias using the canonical [`ApiError`] taxonomy.
pub type PreprocessError = ApiError;

pub const RUN_PREPROCESS: Method<PreprocessInput, Result<PreprocessOutcome, PreprocessError>> =
    Method::new("preprocess.run", 1);

// ---------------------------------------------------------------------------
// Bounded compressed media stash (keeps queued jobs small until Prefill)
// ---------------------------------------------------------------------------

struct StashEntry {
    _permit: Permit,
    req_id: ReqId,
    media_id: [u8; 16],
    bytes: Bytes,
    meta: Vec<u8>,
    inserted_at: Instant,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum StashKey {
    Blob(u64),
    Cancelled(ReqId),
}

struct StashInner {
    used_bytes: u64,
    blobs: HashMap<u64, StashEntry>,
    by_req: HashMap<ReqId, HashSet<u64>>,
    cancelled_reqs: HashMap<ReqId, Instant>,
    // Keep one timestamp per live entry so churn cannot grow a stale timer queue.
    expiry: BTreeSet<(Instant, StashKey)>,
}

impl StashInner {
    fn remove_blob(&mut self, id: u64, owner: Option<ReqId>) -> bool {
        let std::collections::hash_map::Entry::Occupied(slot) = self.blobs.entry(id) else {
            return false;
        };
        if owner.is_some_and(|owner| owner != slot.get().req_id) {
            return false;
        }
        let entry = slot.remove();
        self.used_bytes -= entry.bytes.len() as u64;
        self.expiry.remove(&(entry.inserted_at, StashKey::Blob(id)));
        if let Some(ids) = self.by_req.get_mut(&entry.req_id) {
            ids.remove(&id);
            if ids.is_empty() {
                self.by_req.remove(&entry.req_id);
            }
        }
        true
    }

    fn remove_req(&mut self, req_id: ReqId) -> usize {
        let Some(ids) = self.by_req.remove(&req_id) else {
            return 0;
        };
        ids.into_iter()
            .filter(|&id| self.remove_blob(id, None))
            .count()
    }
}

/// Bounded in-memory store for compressed image bytes held on a `PreprocessWorker`
/// while the owning request waits in `keel-router`'s Prefill queue.
pub struct MediaStash {
    admission: Budget,
    capacity_bytes: u64,
    next_blob_id: AtomicU64,
    inner: Mutex<StashInner>,
}

impl MediaStash {
    pub fn new(capacity_bytes: u64) -> Self {
        Self {
            admission: Budget::default(),
            capacity_bytes,
            next_blob_id: AtomicU64::new(1),
            inner: Mutex::new(StashInner {
                used_bytes: 0,
                blobs: HashMap::new(),
                by_req: HashMap::new(),
                cancelled_reqs: HashMap::new(),
                expiry: BTreeSet::new(),
            }),
        }
    }

    pub fn with_admission(mut self, limits: &MediaLimits) -> Result<Self, String> {
        if !self.inner.get_mut().blobs.is_empty() {
            return Err("media admission must be configured before staging blobs".into());
        }
        self.admission = limits.budget(self.capacity_bytes)?;
        Ok(self)
    }

    pub fn with_live_admission(mut self, live: &crate::admission::LiveAdmission) -> Self {
        self.admission = live.media.clone();
        self
    }

    pub fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes
    }

    pub fn used_bytes(&self) -> u64 {
        self.inner.lock().used_bytes
    }

    pub fn insert(
        &self,
        req_id: ReqId,
        media_id: [u8; 16],
        bytes: Bytes,
    ) -> Result<u64, PreprocessError> {
        self.insert_with_meta(req_id, media_id, bytes, Vec::new())
    }

    pub fn insert_with_meta(
        &self,
        req_id: ReqId,
        media_id: [u8; 16],
        bytes: Bytes,
        meta: Vec<u8>,
    ) -> Result<u64, PreprocessError> {
        self.insert_for_tier("", req_id, media_id, bytes, meta, 0)
    }

    /// Account actual compressed size and target pixels for the lifetime of
    /// the blob, including time spent queued at the router.
    pub fn insert_for_tier(
        &self,
        tier: &str,
        req_id: ReqId,
        media_id: [u8; 16],
        bytes: Bytes,
        meta: Vec<u8>,
        pixels: u64,
    ) -> Result<u64, PreprocessError> {
        let len = bytes.len() as u64;
        let mut inner = self.inner.lock();
        if inner.cancelled_reqs.contains_key(&req_id) {
            return Err(PreprocessError::unavailable(
                "cancelled",
                "request already cancelled",
            ));
        }
        if len > self.capacity_bytes - inner.used_bytes {
            return Err(ApiError::overloaded(
                "media_stash_full",
                "preprocess worker media stash capacity exceeded",
            ));
        }
        let permit = self.admission.acquire(tier, [pixels, len]).map_err(|()| {
            ApiError::overloaded(
                "media_tier_full",
                "media tier byte or pixel budget exhausted",
            )
        })?;
        let id = self.next_blob_id.fetch_add(1, Ordering::Relaxed);
        inner.used_bytes += len;
        let inserted_at = Instant::now();
        inner.expiry.insert((inserted_at, StashKey::Blob(id)));
        inner.blobs.insert(
            id,
            StashEntry {
                _permit: permit,
                req_id,
                media_id,
                bytes,
                meta,
                inserted_at,
            },
        );
        inner.by_req.entry(req_id).or_default().insert(id);
        Ok(id)
    }

    pub fn get(&self, blob_id: u64) -> Option<([u8; 16], Bytes)> {
        let inner = self.inner.lock();
        inner
            .blobs
            .get(&blob_id)
            .map(|e| (e.media_id, e.bytes.clone()))
    }

    pub fn get_with_meta(&self, blob_id: u64) -> Option<([u8; 16], Bytes, Vec<u8>)> {
        let inner = self.inner.lock();
        inner
            .blobs
            .get(&blob_id)
            .map(|e| (e.media_id, e.bytes.clone(), e.meta.clone()))
    }

    /// RPC access is scoped to the request that staged the blob.
    pub fn get_for_request(
        &self,
        req_id: ReqId,
        blob_id: u64,
    ) -> Option<([u8; 16], Bytes, Vec<u8>)> {
        let inner = self.inner.lock();
        let entry = inner.blobs.get(&blob_id).filter(|e| e.req_id == req_id)?;
        Some((entry.media_id, entry.bytes.clone(), entry.meta.clone()))
    }

    /// Releases specific blobs belonging to a completed or cancelled request.
    pub fn remove_blobs(&self, blob_ids: &[u64]) -> usize {
        self.remove_matching(None, blob_ids)
    }

    fn remove_matching(&self, owner: Option<ReqId>, blob_ids: &[u64]) -> usize {
        let mut inner = self.inner.lock();
        blob_ids
            .iter()
            .filter(|&&id| inner.remove_blob(id, owner))
            .count()
    }

    /// Releases all blobs associated with `req_id` immediately (e.g. on client disconnect).
    pub fn remove_req(&self, req_id: ReqId) -> usize {
        self.inner.lock().remove_req(req_id)
    }

    /// Atomically releases any existing blobs for `req_id` and records a cancellation tombstone so
    /// concurrent worker threads cannot stash orphaned blobs for this request afterwards.
    pub fn mark_cancelled(&self, req_id: ReqId) {
        let mut inner = self.inner.lock();
        inner.remove_req(req_id);
        let now = Instant::now();
        let key = StashKey::Cancelled(req_id);
        if let Some(previous) = inner.cancelled_reqs.insert(req_id, now) {
            inner.expiry.remove(&(previous, key));
        }
        inner.expiry.insert((now, key));
    }

    /// Drops expired blobs and cancellation tombstones older than `ttl` as a safety net against
    /// orphaned entries.
    pub fn sweep_expired(&self, ttl: Duration) -> usize {
        let now = Instant::now();
        let mut total = 0;
        loop {
            let (removed, more) = self.sweep_batch(now, ttl);
            total += removed;
            if !more {
                return total;
            }
        }
    }

    const SWEEP_BATCH: usize = 128;

    /// Return the blob count and whether another slice may be needed.
    fn sweep_batch(&self, now: Instant, ttl: Duration) -> (usize, bool) {
        let mut inner = self.inner.lock();
        let mut removed = 0;
        for _ in 0..Self::SWEEP_BATCH {
            let Some(&(at, key)) = inner.expiry.first() else {
                return (removed, false);
            };
            if now.checked_duration_since(at).is_none_or(|age| age < ttl) {
                return (removed, false);
            }
            match key {
                StashKey::Blob(id) => {
                    inner.remove_blob(id, None);
                    removed += 1;
                }
                StashKey::Cancelled(req_id) => {
                    inner.cancelled_reqs.remove(&req_id);
                    inner.expiry.pop_first();
                }
            }
        }
        (removed, !inner.expiry.is_empty())
    }
}

// ---------------------------------------------------------------------------
// Model-implemented handler trait & Host PreprocessWorker
// ---------------------------------------------------------------------------

/// Work resumed on the original compute group after an asynchronous wait.
pub type PreprocessFinish = Box<dyn FnOnce() -> Result<PreprocessOutcome, PreprocessError> + Send>;

type PreprocessWait = std::pin::Pin<Box<dyn Future<Output = PreprocessFinish> + Send>>;

pub enum PreprocessStep {
    Ready(PreprocessOutcome),
    Wait(PreprocessWait),
}

fn guarded<T>(f: impl FnOnce() -> Result<T, ApiError>) -> Result<T, ApiError> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|_| {
        Err(ApiError::internal(
            "preprocess_panic",
            "preprocess handler panicked",
        ))
    })
}

fn release_program(handler: &impl PreprocessHandler, msg: ReleaseProgramMsg) {
    if guarded(|| {
        handler.release_program(msg.req_id, msg.trace_id);
        Ok(())
    })
    .is_err()
    {
        keel_observability::count("constraint_program_release_failed_total", 1);
    }
}

async fn wait_for_stage(
    mut wait: PreprocessWait,
    mut cancelled: keel_runtime::sync::oneshot::Receiver<()>,
) -> Option<Result<PreprocessFinish, ApiError>> {
    use std::task::Poll;

    std::future::poll_fn(|cx| {
        if std::pin::Pin::new(&mut cancelled).poll(cx).is_ready() {
            return Poll::Ready(None);
        }
        match guarded(|| Ok(wait.as_mut().poll(cx))) {
            Ok(step) => step.map(|f| Some(Ok(f))),
            Err(e) => Poll::Ready(Some(Err(e))),
        }
    })
    .await
}

/// Separate process pressure, sampled without acquiring a blocking lock.
/// A running compiler may also occupy a shared CPU permit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompilerPressure {
    pub workers: u32,
    pub running: u32,
    pub queued: u32,
    pub recovering: u32,
}

/// Model-supplied preprocessing implementation assembled in `keel-models`.
pub trait PreprocessHandler: Send + Sync + 'static {
    /// Return immediately on contention. Never queue compiler work for a sample.
    fn compiler_pressure(&self) -> Option<CompilerPressure> {
        None
    }

    /// Release only a matching request and trace. This may run on the worker loop
    /// or a compute thread and must be nonblocking and idempotent.
    fn release_program(&self, _req_id: ReqId, _trace_id: u128) {}

    /// Phase A: normalize request, stash compressed media, render prompt, tokenize, and build
    /// chained `page_keys`. Runs on a `keel-multithread` worker thread.
    fn preprocess(
        &self,
        input: PreprocessInput,
        stash: &MediaStash,
        worker_proc: &str,
    ) -> Result<PreprocessOutcome, PreprocessError>;

    /// Phase A variant that also receives the worker's `keel-link` endpoint name so
    /// `MediaBlobRef.worker_ep` can be populated directly.
    fn preprocess_with_ep(
        &self,
        input: PreprocessInput,
        stash: &MediaStash,
        worker_proc: &str,
        _worker_ep: &str,
    ) -> Result<PreprocessOutcome, PreprocessError> {
        self.preprocess(input, stash, worker_proc)
    }

    /// Phase A variant receiving both the worker's `keel-link` endpoint name and its optional
    /// advertised dial address so `MediaBlobRef.worker_link_addr` can be populated directly.
    fn preprocess_with_target(
        &self,
        input: PreprocessInput,
        stash: &MediaStash,
        worker_proc: &str,
        worker_ep: &str,
        _worker_link_addr: Option<&str>,
    ) -> Result<PreprocessOutcome, PreprocessError> {
        self.preprocess_with_ep(input, stash, worker_proc, worker_ep)
    }

    /// Runs on a pool worker when the calling endpoint has a runtime loop.
    /// A deferred step waits on the loop and returns a final CPU closure.
    fn start_preprocess(
        self: Arc<Self>,
        input: PreprocessInput,
        stash: Arc<MediaStash>,
        worker_proc: Arc<String>,
        worker_ep: Arc<String>,
        link_addr: Option<Arc<String>>,
    ) -> Result<PreprocessStep, PreprocessError> {
        self.preprocess_with_target(
            input,
            &stash,
            &worker_proc,
            &worker_ep,
            link_addr.as_deref().map(String::as_str),
        )
        .map(PreprocessStep::Ready)
    }

    /// Phase B: decode a stashed compressed media blob into RGB8 pixels just before Prefill.
    fn decode_media(
        &self,
        media_id: [u8; 16],
        compressed: &[u8],
        req: &DecodeMediaReq,
    ) -> Result<DecodeMediaReply, PreprocessError>;

    /// Phase B variant that also receives the opaque metadata stashed alongside the blob.
    fn decode_media_with_meta(
        &self,
        media_id: [u8; 16],
        compressed: &[u8],
        _meta: &[u8],
        req: &DecodeMediaReq,
    ) -> Result<DecodeMediaReply, PreprocessError> {
        self.decode_media(media_id, compressed, req)
    }

    /// Transfer the stash's shared allocation to handlers that retain compressed bytes.
    fn decode_media_bytes(
        &self,
        media_id: [u8; 16],
        compressed: Bytes,
        meta: &[u8],
        req: &DecodeMediaReq,
    ) -> Result<DecodeMediaReply, PreprocessError> {
        self.decode_media_with_meta(media_id, &compressed, meta, req)
    }
}

/// Admission and the reservation count share one atomic. Once a barrier
/// observes zero, a request carrying an earlier locate reply cannot slip in.
#[derive(Default)]
struct Gate(AtomicU64);

impl Gate {
    const CLOSED: u64 = 1 << 63;

    fn enter(&self) -> bool {
        self.0
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |state| {
                (state < Self::CLOSED - 1).then(|| state + 1)
            })
            .is_ok()
    }

    fn leave(&self) {
        self.0.fetch_sub(1, Ordering::Release);
    }

    fn set_closed(&self, closed: bool) -> bool {
        let prev = if closed {
            self.0.fetch_or(Self::CLOSED, Ordering::AcqRel)
        } else {
            self.0.fetch_and(!Self::CLOSED, Ordering::AcqRel)
        };
        prev & !Self::CLOSED == 0
    }

    fn count(&self) -> u32 {
        (self.0.load(Ordering::Relaxed) & !Self::CLOSED).min(u64::from(u32::MAX)) as u32
    }

    fn is_closed(&self) -> bool {
        self.0.load(Ordering::Acquire) & Self::CLOSED != 0
    }
}

/// Thresholds controlling when a Gateway with a co-located [`PreprocessWorker`] keeps
/// Phase-A preprocessing local instead of offloading via `LOCATE_PREPROCESS`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalPreprocessPolicy {
    /// Whether co-located local preprocessing is preferred while below the thresholds below.
    pub enabled: bool,
    /// Keep preprocessing local while the local worker's in-flight request count is strictly
    /// below this limit. `0` (default) derives the threshold from the local worker pool's
    /// compute parallelism, including slots shared with external processes.
    pub max_inflight: u32,
    /// Offload once local queued request body bytes (including the incoming request) would
    /// exceed this limit (`0` = unlimited). Default: 64 MiB.
    pub max_queued_bytes: u64,
    /// Whether requests carrying media hints may also stay local while the local media stash
    /// has headroom (< 75% utilized). Default: `true`.
    pub allow_media: bool,
}

impl Default for LocalPreprocessPolicy {
    fn default() -> Self {
        Self {
            enabled: true,
            max_inflight: 0,
            max_queued_bytes: 64 * 1024 * 1024,
            allow_media: true,
        }
    }
}

impl LocalPreprocessPolicy {
    /// Disables local-first preprocessing and always delegates worker selection to Router.
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            ..Self::default()
        }
    }
}

struct LocalWorkerState {
    id: u64,
    proc_name: Arc<String>,
    ep_name: Arc<String>,
    link_addr: Mutex<Option<String>>,
    models: Mutex<Vec<String>>,
    metrics: Arc<WorkerMetrics>,
    stash: Arc<MediaStash>,
    pool: Pool,
    reserve_gate: Mutex<()>,
    reserved_inflight: AtomicU64,
    reserved_bytes: AtomicU64,
}

/// RAII reservation held while a local-first `RUN_PREPROCESS` call is in flight from
/// `GenerationPipeline` to a co-located `PreprocessWorker`. Prevents concurrent burst
/// callers from racing past `max_inflight` or `max_queued_bytes` before the worker polls.
pub(crate) struct LocalPreprocessReservation {
    state: Arc<LocalWorkerState>,
    body_bytes: u64,
}

impl Drop for LocalPreprocessReservation {
    fn drop(&mut self) {
        self.state.reserved_inflight.fetch_sub(1, Ordering::AcqRel);
        self.state
            .reserved_bytes
            .fetch_sub(self.body_bytes, Ordering::AcqRel);
    }
}

struct LocalWorkerGuard {
    id: u64,
    state: Arc<LocalWorkerState>,
}

impl Drop for LocalWorkerGuard {
    fn drop(&mut self) {
        let mut workers = local_workers().lock();
        workers.retain(|w| w.id != self.id);
    }
}

fn local_workers() -> &'static Mutex<Vec<Arc<LocalWorkerState>>> {
    static WORKERS: std::sync::OnceLock<Mutex<Vec<Arc<LocalWorkerState>>>> =
        std::sync::OnceLock::new();
    WORKERS.get_or_init(|| Mutex::new(Vec::new()))
}

fn next_local_worker_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum LocalMiss {
    Unavailable,
    Busy,
}

pub(crate) fn try_reserve_local_preprocess_worker(
    gateway_proc: &str,
    gateway_link_addr: Option<&str>,
    model_id: Option<&str>,
    tier: &str,
    body_bytes: u64,
    has_media_hint: bool,
    policy: LocalPreprocessPolicy,
) -> Result<(WorkerTarget, LocalPreprocessReservation), LocalMiss> {
    if !policy.enabled {
        return Err(LocalMiss::Unavailable);
    }
    let gw_addr = gateway_link_addr.filter(|s| !s.is_empty());
    let candidate = {
        let workers = local_workers().lock();
        let mut matched: Option<Arc<LocalWorkerState>> = None;
        let mut match_count = 0usize;
        for w in workers.iter() {
            if w.proc_name.as_str() != gateway_proc {
                continue;
            }
            let w_addr = w.link_addr.lock();
            if let (Some(a), Some(b)) = (gw_addr, w_addr.as_deref().filter(|s| !s.is_empty()))
                && a != b
            {
                continue;
            }
            match_count += 1;
            matched = Some(w.clone());
        }
        // If multiple distinct workers share a proc_name without link_addr disambiguation
        // (e.g. parallel in-process tests), defer to Router rather than guessing.
        if match_count == 1 { matched } else { None }
    }
    .ok_or(LocalMiss::Unavailable)?;

    if let Some(req_model) = model_id {
        let models = candidate.models.lock();
        if !models.is_empty() && !models.iter().any(|m| m == req_model) {
            return Err(LocalMiss::Unavailable);
        }
    }

    if candidate.pool.try_pressure().is_some_and(|p| {
        p.computing_workers.saturating_add(p.external_running) >= candidate.pool.parallelism()
            || p.queued_tasks >= candidate.pool.parallelism()
            || p.external_waiting > 0
    }) || candidate
        .metrics
        .window
        .try_lock()
        .is_some_and(|w| w.compiler_busy(Instant::now()))
    {
        return Err(LocalMiss::Busy);
    }
    let _guard = candidate.reserve_gate.lock();
    if candidate.metrics.inflight.is_closed() {
        return Err(LocalMiss::Busy);
    }
    let inflight_limit = if policy.max_inflight > 0 {
        u64::from(policy.max_inflight)
    } else {
        candidate.pool.parallelism().max(1) as u64
    };
    let eff_inflight = u64::from(candidate.metrics.inflight.count())
        .max(candidate.reserved_inflight.load(Ordering::Acquire));
    if eff_inflight >= inflight_limit {
        return Err(LocalMiss::Busy);
    }
    if policy.max_queued_bytes > 0 {
        let eff_queued = candidate
            .metrics
            .queued_bytes
            .load(Ordering::Relaxed)
            .max(candidate.reserved_bytes.load(Ordering::Acquire));
        if eff_queued.saturating_add(body_bytes) > policy.max_queued_bytes {
            return Err(LocalMiss::Busy);
        }
    }
    if !candidate
        .metrics
        .admission
        .has_headroom(tier, [1, body_bytes])
    {
        return Err(LocalMiss::Busy);
    }
    if has_media_hint {
        if !policy.allow_media || candidate.metrics.media.is_closed() {
            return Err(LocalMiss::Busy);
        }
        let cap = candidate.stash.capacity_bytes();
        if cap == 0
            || candidate
                .stash
                .inner
                .try_lock()
                .is_none_or(|s| s.used_bytes.saturating_mul(4) >= cap.saturating_mul(3))
        {
            return Err(LocalMiss::Busy);
        }
        if candidate.stash.admission.enabled()
            && !candidate.stash.admission.has_headroom(tier, [1, 1])
        {
            return Err(LocalMiss::Busy);
        }
    }

    candidate.reserved_inflight.fetch_add(1, Ordering::AcqRel);
    candidate
        .reserved_bytes
        .fetch_add(body_bytes, Ordering::AcqRel);
    let target = WorkerTarget {
        proc_name: (*candidate.proc_name).clone(),
        ep_name: (*candidate.ep_name).clone(),
    };
    drop(_guard);
    Ok((
        target,
        LocalPreprocessReservation {
            state: candidate,
            body_bytes,
        },
    ))
}

struct WorkerMetrics {
    window: Mutex<pressure::Window>,
    admission: Budget,
    inflight: Gate,
    media: Gate,
    queued_bytes: AtomicU64,
}

impl WorkerMetrics {
    fn report(
        &self,
        stash: &MediaStash,
        pool: &Pool,
        compiler: Option<CompilerPressure>,
    ) -> PreprocessLoadReport {
        let sample = pool.try_pressure();
        let mut fallback = pressure::Window::default();
        let pressure = self
            .window
            .try_lock()
            .as_deref_mut()
            .unwrap_or(&mut fallback)
            .sample(Instant::now(), pool.parallelism(), sample, compiler);
        PreprocessLoadReport {
            headroom: self.admission.headroom(&stash.admission),
            inflight: self.inflight.count(),
            queued_bytes: self.queued_bytes.load(Ordering::Relaxed),
            stash_used_bytes: stash
                .inner
                .try_lock()
                .map_or(stash.capacity_bytes(), |s| s.used_bytes),
            pressure,
        }
    }
}

struct ActiveCall {
    // Only preprocessing owns the retained blobs. A decode borrows them.
    owner: Option<ReqId>,
    group: Group,
    cancel_wait: Option<keel_runtime::sync::oneshot::Sender<()>>,
}

impl ActiveCall {
    fn cancel(self, stash: &MediaStash) {
        self.group.cancel();
        if let Some(cancel) = self.cancel_wait {
            let _ = cancel.send(());
        }
        if let Some(req_id) = self.owner {
            stash.mark_cancelled(req_id);
        }
    }
}

type ActiveCalls = Arc<Mutex<HashMap<u64, ActiveCall>>>;

#[derive(Default)]
struct WorkerSessions {
    // A fresh Arc is the ownership boundary for a reconnect. A late task can
    // only reach its original table even if both peer name and call ID repeat.
    active: HashMap<Peer, (Option<SessionId>, ActiveCalls)>,
    retired: VecDeque<std::collections::hash_map::IntoValues<u64, ActiveCall>>,
}

impl WorkerSessions {
    fn table(&mut self, peer: Peer, session: Option<SessionId>) -> ActiveCalls {
        if self.active.get(&peer).is_some_and(|(id, _)| *id != session) {
            self.retire(peer);
        }
        self.active
            .entry(peer)
            .or_insert_with(|| (session, ActiveCalls::default()))
            .1
            .clone()
    }

    fn disconnect(&mut self, peer: Peer, session: SessionId) {
        if self
            .active
            .get(&peer)
            .is_some_and(|(id, _)| *id == Some(session))
        {
            self.retire(peer);
        }
    }

    fn retire(&mut self, peer: Peer) {
        if let Some((_, active)) = self.active.remove(&peer) {
            let calls = std::mem::take(&mut *active.lock());
            if !calls.is_empty() {
                self.retired.push_back(calls.into_values());
            }
        }
    }

    fn cancel(&self, id: LinkRequestId, stash: &MediaStash) {
        // A remote cancel carries no session ID. Link queues it in the same
        // FIFO as requests and Down, before any replacement session's calls.
        let entry = self
            .active
            .get(&id.peer)
            .and_then(|(_, calls)| calls.lock().remove(&id.id));
        if let Some(entry) = entry {
            entry.cancel(stash);
        }
    }

    fn reap(&mut self, stash: &MediaStash, mut budget: usize) {
        while budget != 0
            && let Some(entries) = self.retired.front_mut()
        {
            for entry in entries.by_ref().take(budget) {
                entry.cancel(stash);
                budget -= 1;
            }
            if entries.len() == 0 {
                self.retired.pop_front();
            }
        }
    }
}

/// Cancellation can dispose queued tasks synchronously. Each task owns its
/// accounting until the closure exits, independently of its session's lifetime.
struct WorkerTaskGuard {
    metrics: Arc<WorkerMetrics>,
    calls: Option<ActiveCalls>,
    id: u64,
    input: Option<(Permit, u64)>,
}

impl WorkerTaskGuard {
    fn unregister(&mut self) -> bool {
        let Some(calls) = self.calls.take() else {
            return false;
        };
        let entry = calls.lock().remove(&self.id);
        entry.is_some()
    }
}

impl Drop for WorkerTaskGuard {
    fn drop(&mut self) {
        self.unregister();
        if let Some((_, body_len)) = &self.input {
            self.metrics.inflight.leave();
            self.metrics
                .queued_bytes
                .fetch_sub(*body_len, Ordering::Relaxed);
        } else {
            self.metrics.media.leave();
        }
    }
}

/// Host-side preprocessing worker mounted on a `keel-link::Endpoint` and backed by
/// `keel-multithread::Pool`. Can run on Gateway's own node and on any remote GPU Node Master.
pub struct PreprocessWorker<H: PreprocessHandler> {
    cache: Option<crate::chunk::ChunkController>,
    proc_name: Arc<String>,
    ep_name: Arc<String>,
    link_addr: Option<Arc<String>>,
    models: Vec<String>,
    endpoint: Endpoint,
    pool: Pool,
    lane: Lane,
    media_lane: Lane,
    handler: Arc<H>,
    stash: Arc<MediaStash>,
    metrics: Arc<WorkerMetrics>,
    sessions: WorkerSessions,
    local_reg: Option<LocalWorkerGuard>,
}

impl<H: PreprocessHandler> Drop for PreprocessWorker<H> {
    fn drop(&mut self) {
        // Deferred waits run on the host loop, which can outlive this worker.
        // Remove ownership before cancellation, since task destructors re-enter these maps.
        for peer in self.sessions.active.keys().copied().collect::<Vec<_>>() {
            self.sessions.retire(peer);
        }
        self.sessions.reap(&self.stash, usize::MAX);
    }
}

impl<H: PreprocessHandler> PreprocessWorker<H> {
    pub fn new(
        proc_name: ProcName,
        endpoint: Endpoint,
        pool: Pool,
        lane: Lane,
        handler: Arc<H>,
        stash: Arc<MediaStash>,
    ) -> Self {
        endpoint.watch(Watch::All);
        let ep_name = Arc::new(endpoint.name().to_owned());
        Self {
            cache: None,
            proc_name: Arc::new(proc_name),
            ep_name,
            link_addr: None,
            models: Vec::new(),
            endpoint,
            media_lane: pool.lane("media").unwrap_or_else(|| lane.clone()),
            pool,
            lane,
            handler,
            stash,
            metrics: Arc::new(WorkerMetrics {
                window: Mutex::default(),
                admission: Budget::default(),
                inflight: Gate::default(),
                media: Gate::default(),
                queued_bytes: AtomicU64::new(0),
            }),
            sessions: WorkerSessions::default(),
            local_reg: None,
        }
    }

    fn ensure_local_registered(&mut self) {
        if let Some(reg) = &self.local_reg {
            *reg.state.link_addr.lock() = self.link_addr.as_deref().cloned();
            *reg.state.models.lock() = self.models.clone();
            return;
        }
        let id = next_local_worker_id();
        let state = Arc::new(LocalWorkerState {
            id,
            proc_name: self.proc_name.clone(),
            ep_name: self.ep_name.clone(),
            link_addr: Mutex::new(self.link_addr.as_deref().cloned()),
            models: Mutex::new(self.models.clone()),
            metrics: self.metrics.clone(),
            stash: self.stash.clone(),
            pool: self.pool.clone(),
            reserve_gate: Mutex::new(()),
            reserved_inflight: AtomicU64::new(0),
            reserved_bytes: AtomicU64::new(0),
        });
        local_workers().lock().push(state.clone());
        self.local_reg = Some(LocalWorkerGuard { id, state });
    }

    /// Declares the model IDs served by this worker for co-located local-first routing.
    pub fn with_models(mut self, models: Vec<String>) -> Self {
        if let Some(reg) = &self.local_reg {
            *reg.state.models.lock() = models.clone();
        }
        self.models = models;
        self
    }

    pub fn with_admission(mut self, limits: &RequestLimits) -> Result<Self, String> {
        let metrics = Arc::get_mut(&mut self.metrics)
            .ok_or("configure worker admission before exporting a load provider")?;
        metrics.admission = limits.budget(None)?;
        Ok(self)
    }

    pub fn with_live_admission(
        mut self,
        live: &crate::admission::LiveAdmission,
    ) -> Result<Self, String> {
        Arc::get_mut(&mut self.metrics)
            .ok_or("configure admission before exporting load")?
            .admission = live.preprocess.clone();
        Ok(self)
    }

    pub fn live_chunk_sync(
        &mut self,
    ) -> Option<Arc<parking_lot::RwLock<crate::chunk::ChunkSyncConfig>>> {
        self.cache.as_mut().map(|c| c.live_sync())
    }

    /// Serialize a node handoff with the preprocessing loop without extending
    /// the lifetime of a retired workload or its endpoint.
    pub fn chunk_migration_control(&self) -> Option<crate::chunk::ChunkMigrationControl> {
        self.cache.as_ref().map(|cache| cache.migration_control())
    }

    pub fn has_chunk_cache(&self) -> bool {
        self.cache.is_some()
    }

    pub fn with_chunk_cache(
        mut self,
        link: Link,
        router: Addr,
        store: Arc<keel_tokenize::SharedChunkStore>,
        sync: crate::chunk::ChunkSyncConfig,
    ) -> Self {
        self.cache = Some(
            crate::chunk::ChunkController::new(
                link,
                router,
                &self.endpoint,
                self.link_addr().map(str::to_owned),
                store,
            )
            .with_sync_config(sync),
        );
        self
    }

    /// Configures the `keel-link` dial address (`tcp:ip:port` / `unix:path`) advertised to
    /// [`PreprocessHandler::preprocess_with_target`] for populating `MediaBlobRef.worker_link_addr`.
    pub fn with_link_addr(mut self, addr: impl Into<String>) -> Self {
        let addr = addr.into();
        if let Some(reg) = &self.local_reg {
            *reg.state.link_addr.lock() = Some(addr.clone());
        }
        self.link_addr = Some(Arc::new(addr));
        self
    }

    pub fn link_addr(&self) -> Option<&str> {
        self.link_addr.as_deref().map(String::as_str)
    }

    pub fn ep_name(&self) -> &str {
        &self.ep_name
    }

    pub fn endpoint(&self) -> &Endpoint {
        &self.endpoint
    }

    pub fn stash(&self) -> &Arc<MediaStash> {
        &self.stash
    }

    pub fn load_report(&self) -> PreprocessLoadReport {
        self.metrics
            .report(&self.stash, &self.pool, self.handler.compiler_pressure())
    }

    /// Sample the live worker counters on the heartbeat thread, including
    /// completions that do not cause another worker endpoint wakeup.
    pub fn load_provider(&self) -> Box<dyn Fn() -> PreprocessLoadReport + Send> {
        let metrics = self.metrics.clone();
        let stash = self.stash.clone();
        let pool = self.pool.clone();
        let handler = Arc::downgrade(&self.handler);
        Box::new(move || {
            let compiler = handler.upgrade().and_then(|h| h.compiler_pressure());
            metrics.report(&stash, &pool, compiler)
        })
    }

    /// Close new preprocessing on cordon. Requests already handed to a
    /// replica can still resolve media until the final execution barrier.
    /// Returns true when both classes have released their reservations.
    pub fn drain_control(&self) -> Box<dyn Fn(bool, bool) -> bool + Send> {
        let metrics = self.metrics.clone();
        Box::new(move |closed, close_media| {
            let idle = metrics.inflight.set_closed(closed);
            let media_idle = metrics.media.set_closed(close_media);
            idle && media_idle
        })
    }

    fn dispatch_preprocess(
        &self,
        active: ActiveCalls,
        id: u64,
        input: PreprocessInput,
        resp: keel_link::Responder<Result<PreprocessOutcome, ApiError>>,
    ) {
        let req_id = input.req_id;
        let body_len = input.body.len() as u64;
        let Ok(permit) = self
            .metrics
            .admission
            .acquire(input.tier.as_str(), [1, body_len])
        else {
            let _ = resp.reply(Err(ApiError::overloaded(
                "preprocess_tier_full",
                "preprocessing tier request or byte budget exhausted",
            )));
            return;
        };
        if !self.metrics.inflight.enter() {
            let _ = resp.reject(RejectReason::Dropped);
            return;
        }
        self.metrics
            .queued_bytes
            .fetch_add(body_len, Ordering::Relaxed);
        let group = self.pool.group(&self.lane);
        active.lock().insert(
            id,
            ActiveCall {
                owner: Some(req_id),
                group: group.clone(),
                cancel_wait: None,
            },
        );
        let mut guard = WorkerTaskGuard {
            metrics: self.metrics.clone(),
            calls: Some(active.clone()),
            id,
            input: Some((permit, body_len)),
        };
        let handler = self.handler.clone();
        let stash = self.stash.clone();
        let proc_name = self.proc_name.clone();
        let ep_name = self.ep_name.clone();
        let link_addr = self.link_addr.clone();
        let lp = keel_runtime::on_loop().then(|| keel_runtime::Local::current().loop_handle());
        let queued = Instant::now();
        group
            .spawn(move || {
                let started = Instant::now();
                let phase = guarded(|| {
                    if lp.is_some() {
                        handler.clone().start_preprocess(
                            input,
                            stash.clone(),
                            proc_name,
                            ep_name,
                            link_addr,
                        )
                    } else {
                        handler
                            .preprocess_with_target(
                                input,
                                &stash,
                                &proc_name,
                                &ep_name,
                                link_addr.as_deref().map(String::as_str),
                            )
                            .map(PreprocessStep::Ready)
                    }
                });
                let reply = move |result: Result<PreprocessOutcome, ApiError>,
                                  resume_wait: Duration| {
                    let release = result
                        .as_ref()
                        .ok()
                        .and_then(PreprocessOutcome::program_release);
                    if !guard.unregister() {
                        if let Some(msg) = release {
                            release_program(handler.as_ref(), msg);
                        }
                        return;
                    }
                    if let Some(mut window) = guard.metrics.window.try_lock() {
                        let now = Instant::now();
                        window.completed(
                            now,
                            started
                                .saturating_duration_since(queued)
                                .saturating_add(resume_wait),
                            now.saturating_duration_since(started)
                                .saturating_sub(resume_wait),
                        );
                    }
                    drop(guard);
                    if result.as_ref().is_err_and(|e| e.code == "preprocess_panic") {
                        stash.mark_cancelled(req_id);
                    }
                    let delivered = if matches!(result, Ok(PreprocessOutcome::Job(_))) {
                        resp.reply_bulk(result)
                    } else {
                        resp.reply(result)
                    };
                    if delivered.is_err() {
                        if let Some(msg) = release {
                            release_program(handler.as_ref(), msg);
                        }
                        stash.mark_cancelled(req_id);
                    }
                };
                match phase {
                    Err(err) => reply(Err(err), Duration::ZERO),
                    Ok(PreprocessStep::Ready(result)) => reply(Ok(result), Duration::ZERO),
                    Ok(PreprocessStep::Wait(wait)) => {
                        let lp = lp.expect("deferred preprocessing requires a loop");
                        let (tx, cancelled) = keel_runtime::sync::oneshot::channel();
                        let owner = {
                            let mut active = active.lock();
                            let Some(entry) = active.get_mut(&id) else {
                                return;
                            };
                            entry.cancel_wait = Some(tx);
                            entry.group.clone()
                        };
                        drop(lp.spawn(async move {
                            if let Some(finish) = wait_for_stage(wait, cancelled).await {
                                let queued = Instant::now();
                                owner
                                    .spawn(move || {
                                        let wait = queued.elapsed();
                                        reply(finish.and_then(guarded), wait)
                                    })
                                    .detach();
                            }
                        }));
                    }
                }
            })
            .detach();
    }

    /// Drains inbound `keel-link` preprocess / decode / drop-media messages without blocking,
    /// dispatching CPU-heavy work onto `keel-multithread`.
    pub fn poll(&mut self) -> usize {
        self.poll_until(|| false)
    }

    fn poll_until(&mut self, mut exhausted: impl FnMut() -> bool) -> usize {
        self.ensure_local_registered();
        let mut count = 0;
        while (count == 0 || !exhausted()) && count < 128 {
            let Some(ev) = self.endpoint.poll() else {
                break;
            };
            count += 1;
            if let Incoming::Peer(PeerEvent::Down { peer, session, .. }) = &ev {
                self.sessions.disconnect(*peer, *session);
            }
            if let Some(cache) = &mut self.cache
                && cache.consume(&ev)
            {
                cache.receive(&self.endpoint, ev);
                continue;
            }
            match ev {
                Incoming::Request(req) => {
                    // A local request can outlive its caller in the mailbox.
                    // Check before decoding the body or claiming a worker slot.
                    if req.is_expired() {
                        continue;
                    }
                    let method = req.method();
                    let LinkRequestId { peer, id } = req.id();
                    let session = req.source_session().map(|(session, _)| session);
                    if peer != Peer::LOCAL && session.is_none() {
                        continue;
                    }
                    let active = self.sessions.table(peer, session);
                    if method == RUN_PREPROCESS.id() {
                        if let Ok((input, resp)) = req.take(&RUN_PREPROCESS) {
                            self.dispatch_preprocess(active, id, input, resp);
                        }
                    } else if method == DECODE_MEDIA.id() {
                        if let Ok((dreq, resp)) = req.take(&DECODE_MEDIA) {
                            if !self.metrics.media.enter() {
                                let _ = resp.reject(RejectReason::Dropped);
                                continue;
                            }
                            let group = self.pool.group(&self.media_lane);
                            active.lock().insert(
                                id,
                                ActiveCall {
                                    owner: None,
                                    group: group.clone(),
                                    cancel_wait: None,
                                },
                            );
                            let mut guard = WorkerTaskGuard {
                                metrics: self.metrics.clone(),
                                calls: Some(active),
                                id,
                                input: None,
                            };
                            let handler = self.handler.clone();
                            let stash = self.stash.clone();
                            group
                                .spawn(move || {
                                    let res = match stash.get_for_request(dreq.req_id, dreq.blob_id)
                                    {
                                        Some((media_id, bytes, meta)) => std::panic::catch_unwind(
                                            std::panic::AssertUnwindSafe(|| {
                                                handler.decode_media_bytes(
                                                    media_id, bytes, &meta, &dreq,
                                                )
                                            }),
                                        )
                                        .unwrap_or_else(|_| {
                                            Err(ApiError::internal(
                                                "decode_media_panic",
                                                "decode_media handler panicked",
                                            ))
                                        }),
                                        None => Err(ApiError::upstream(
                                            "media_expired",
                                            "stashed media blob expired or already released",
                                        )),
                                    };
                                    if !guard.unregister() {
                                        return;
                                    }
                                    drop(guard);
                                    if res.is_ok() {
                                        let _ = resp.reply_bulk(res);
                                    } else {
                                        let _ = resp.reply(res);
                                    }
                                })
                                .detach();
                        }
                    } else {
                        req.reject(RejectReason::UnknownMethod);
                    }
                }
                Incoming::Cancel(id) => self.sessions.cancel(id, &self.stash),
                Incoming::Message(env) if env.method() == RELEASE_PROGRAM.id() => {
                    if let Ok(msg) = env.take(&RELEASE_PROGRAM) {
                        release_program(self.handler.as_ref(), msg);
                    }
                }
                Incoming::Message(env) if env.method() == DROP_MEDIA.id() => {
                    if let Ok(drop_msg) = env.take(&DROP_MEDIA) {
                        if drop_msg.blob_ids.is_empty() {
                            self.stash.remove_req(drop_msg.req_id);
                        } else {
                            self.stash
                                .remove_matching(Some(drop_msg.req_id), &drop_msg.blob_ids);
                        }
                    }
                }
                _ => {}
            }
        }
        self.sessions.reap(&self.stash, 128);
        if let Some(cache) = &mut self.cache {
            cache.drive(&self.endpoint, Instant::now());
        }
        count
    }
}

// ---------------------------------------------------------------------------
// Gateway-side Pooled Preprocess Client
// ---------------------------------------------------------------------------

/// Selected target worker returned by a [`PreprocessLocator`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerTarget {
    pub proc_name: ProcName,
    pub ep_name: String,
}

impl WorkerTarget {
    pub fn resolve_addr(&self, link: &Link) -> Addr {
        let peer = if self.proc_name == link.name() {
            Peer::LOCAL
        } else {
            link.peer(&self.proc_name)
        };
        Addr {
            peer,
            ep: EpId::of(&self.ep_name),
        }
    }
}

/// Strategy hook used by Gateway to choose which Host `PreprocessWorker` executes a request
/// (typically backed by `keel-router`'s `LOCATE_PREPROCESS` or a local cached cluster view).
pub trait PreprocessLocator: Send + Sync {
    fn select_worker(
        &self,
        model_hint: Option<&str>,
        body_bytes: u64,
        has_media_hint: bool,
        affinity_key: Option<u64>,
    ) -> Option<WorkerTarget>;

    /// Notifies a dynamic or caching locator that `failed` returned a transport/dead-peer error
    /// so a failover retry can select a surviving worker.
    fn invalidate_worker(&self, _model_hint: Option<&str>, _failed: &WorkerTarget) {}
}

/// Returns `true` when a `keel-link` failure on `RUN_PREPROCESS` indicates a dead, unreachable,
/// or torn-down worker and is safe to retry once on a surviving worker.
pub fn is_retryable_preprocess_link_error(err: &keel_link::Error) -> bool {
    matches!(
        err,
        keel_link::Error::PeerLost
            | keel_link::Error::NoRoute
            | keel_link::Error::NoEndpoint
            | keel_link::Error::Closed
            | keel_link::Error::Aborted
            | keel_link::Error::Rejected(RejectReason::Dropped)
    )
}

/// Static local-only locator (useful for single-node mode or testing).
pub struct LocalPreprocessLocator {
    pub proc_name: ProcName,
    pub ep_name: String,
}

impl PreprocessLocator for LocalPreprocessLocator {
    fn select_worker(
        &self,
        _: Option<&str>,
        _: u64,
        _: bool,
        _: Option<u64>,
    ) -> Option<WorkerTarget> {
        Some(WorkerTarget {
            proc_name: self.proc_name.clone(),
            ep_name: self.ep_name.clone(),
        })
    }
}

/// Non-blocking `keel-link` client used by Gateway to dispatch Phase-A preprocessing across
/// local and remote Host `PreprocessWorker`s and cancel in-flight calls on disconnect.
pub struct PreprocessClient {
    pub(crate) live_timeouts: Option<crate::handler::LiveTimeouts>,
    link: Link,
    default_timeout: Duration,
}

impl PreprocessClient {
    pub fn new(link: Link, default_timeout: Duration) -> Self {
        Self {
            link,
            default_timeout,
            live_timeouts: None,
        }
    }

    pub(crate) fn timeout(&self) -> Duration {
        self.live_timeouts
            .as_ref()
            .map_or(self.default_timeout, |t| {
                Duration::from_millis(t.read().preprocess_ms.into())
            })
    }
    pub fn submit(
        &self,
        ep: &Endpoint,
        target: &WorkerTarget,
        input: PreprocessInput,
    ) -> Result<CallId, keel_link::Error> {
        let addr = target.resolve_addr(&self.link);
        ep.call(
            addr,
            &RUN_PREPROCESS,
            input,
            CallOpts {
                deadline: Some(Instant::now() + self.timeout()),
                ..CallOpts::default()
            },
        )
    }

    pub fn cancel(&self, ep: &Endpoint, call_id: CallId) {
        ep.cancel(call_id);
    }

    /// Dispatches `RUN_PREPROCESS` using `locator` and retries once on a surviving worker if the
    /// first attempt fails with a transport or dead-peer error.
    pub fn run_with_failover(
        &self,
        ep: &mut Endpoint,
        locator: &dyn PreprocessLocator,
        model_hint: Option<&str>,
        has_media_hint: bool,
        affinity_key: Option<u64>,
        input: PreprocessInput,
    ) -> Result<(WorkerTarget, Result<PreprocessOutcome, PreprocessError>), keel_link::Error> {
        let body_bytes = input.body.len() as u64;
        let mut target = locator
            .select_worker(model_hint, body_bytes, has_media_hint, affinity_key)
            .ok_or(keel_link::Error::NoRoute)?;
        let mut input = Some(input);

        for attempt in 0..2 {
            let attempt_input = if attempt == 0 {
                input.as_ref().expect("input present").clone()
            } else {
                input.take().expect("input present")
            };
            let call_res = self.submit_and_wait_reply(ep, &target, attempt_input);
            match call_res {
                Ok(outcome) => return Ok((target, outcome)),
                Err(err) if attempt == 0 && is_retryable_preprocess_link_error(&err) => {
                    locator.invalidate_worker(model_hint, &target);
                    let Some(next_target) =
                        locator.select_worker(model_hint, body_bytes, has_media_hint, affinity_key)
                    else {
                        return Err(err);
                    };
                    target = next_target;
                    continue;
                }
                Err(err) => return Err(err),
            }
        }
        unreachable!("loop returns on attempt 1")
    }

    /// Async failover helper over [`crate::ResponseStreamMux`]: invokes `locate` to select a
    /// worker, calls `RUN_PREPROCESS`, and retries `locate` + `RUN_PREPROCESS` once on a
    /// transport or dead-peer error.
    pub async fn run_async_with_failover<F, Fut>(
        &self,
        mux: &crate::ResponseStreamMux,
        mut locate: F,
        input: PreprocessInput,
    ) -> Result<(WorkerTarget, Result<PreprocessOutcome, PreprocessError>), keel_link::Error>
    where
        F: FnMut(Option<&WorkerTarget>) -> Fut,
        Fut: std::future::Future<Output = Result<WorkerTarget, keel_link::Error>>,
    {
        let mut target = locate(None).await?;
        let mut input = Some(input);
        for attempt in 0..2 {
            let attempt_input = if attempt == 0 {
                input.as_ref().expect("input present").clone()
            } else {
                input.take().expect("input present")
            };
            let addr = target.resolve_addr(&self.link);
            let res = mux
                .call(
                    addr,
                    &RUN_PREPROCESS,
                    attempt_input,
                    CallOpts {
                        deadline: Some(Instant::now() + self.timeout()),
                        ..CallOpts::default()
                    },
                )
                .await;
            match res {
                Ok(outcome) => return Ok((target, outcome)),
                Err(err) if attempt == 0 && is_retryable_preprocess_link_error(&err) => {
                    target = match locate(Some(&target)).await {
                        Ok(next) => next,
                        Err(_) => return Err(err),
                    };
                    continue;
                }
                Err(err) => return Err(err),
            }
        }
        unreachable!("loop returns on attempt 1")
    }

    fn submit_and_wait_reply(
        &self,
        ep: &mut Endpoint,
        target: &WorkerTarget,
        input: PreprocessInput,
    ) -> Result<Result<PreprocessOutcome, PreprocessError>, keel_link::Error> {
        let deadline = Instant::now() + self.timeout();
        let call_id = self.submit(ep, target, input)?;
        loop {
            self.link.poll();
            if let Some(ev) = ep.poll() {
                if let Incoming::Reply { call, result } = ev
                    && call == call_id
                {
                    return result.and_then(|body| body.take(&RUN_PREPROCESS));
                }
                continue;
            }
            let now = Instant::now();
            if now >= deadline {
                ep.cancel(call_id);
                return Err(keel_link::Error::Timeout);
            }
            let slice = (deadline - now).min(Duration::from_millis(10));
            let start = Instant::now();
            let worked = self.link.poll_wait(Some(slice));
            if worked == 0 {
                let elapsed = start.elapsed();
                if elapsed < slice
                    && let Some(ev) = ep.poll_timeout(Some(slice - elapsed))
                    && let Incoming::Reply { call, result } = ev
                    && call == call_id
                {
                    return result.and_then(|body| body.take(&RUN_PREPROCESS));
                }
            }
        }
    }
}

/// `keel-runtime::Source` adapter driving a [`PreprocessWorker`] and periodic stash expiry.
pub struct PreprocessWorkerSource<H: PreprocessHandler> {
    worker: PreprocessWorker<H>,
    fd_key: Option<FdKey>,
    stash_ttl: Duration,
    sweep_interval: Duration,
    last_sweep: Instant,
    sweeping: bool,
}

impl<H: PreprocessHandler> PreprocessWorkerSource<H> {
    pub fn new(
        mut worker: PreprocessWorker<H>,
        stash_ttl: Duration,
        sweep_interval: Duration,
    ) -> Self {
        worker.ensure_local_registered();
        Self {
            worker,
            fd_key: None,
            stash_ttl,
            sweep_interval,
            last_sweep: Instant::now(),
            sweeping: false,
        }
    }

    pub fn worker(&self) -> &PreprocessWorker<H> {
        &self.worker
    }

    pub fn worker_mut(&mut self) -> &mut PreprocessWorker<H> {
        &mut self.worker
    }
}

impl<H: PreprocessHandler> Source for PreprocessWorkerSource<H> {
    fn name(&self) -> &str {
        "keel-preprocess-worker"
    }

    fn attach(&mut self, reg: &mut Registrar<'_>) -> io::Result<()> {
        let fd = self.worker.endpoint().wait_fd().as_raw_fd();
        let key = reg.register(fd, Interest::READABLE)?;
        self.fd_key = Some(key);
        // Schedule an initial drive pass so periodic stash expiry timers arm even while idle.
        reg.waker().wake();
        Ok(())
    }

    fn drive(&mut self, cx: &mut Cx<'_>) -> Flow {
        let mut yielded = false;
        let count = self.worker.poll_until(|| {
            cx.consume(1);
            yielded = cx.should_yield();
            yielded
        });
        let mut deadline = self.worker.cache.as_ref().map(|cache| cache.deadline());
        if !self.sweep_interval.is_zero() {
            if !self.sweeping && self.last_sweep.elapsed() >= self.sweep_interval {
                self.last_sweep = Instant::now();
                self.sweeping = true;
            }
            if self.sweeping {
                // Keep the cutoff fixed across yields so a busy producer cannot
                // extend this sweep indefinitely.
                self.sweeping = self
                    .worker
                    .stash()
                    .sweep_batch(self.last_sweep, self.stash_ttl)
                    .1;
            }
            let sweep = self.last_sweep + self.sweep_interval;
            deadline = Some(deadline.map_or(sweep, |d| d.min(sweep)));
        }
        if let Some(at) = deadline {
            cx.set_deadline(at);
        } else {
            cx.clear_deadline();
        }
        if yielded || count == 128 || self.sweeping || !self.worker.sessions.retired.is_empty() {
            Flow::Again
        } else {
            Flow::Idle
        }
    }

    fn detach(&mut self, reg: &mut Registrar<'_>) {
        if let Some(cache) = &mut self.worker.cache {
            cache.unregister(&self.worker.endpoint);
        }
        if let Some(key) = self.fd_key.take() {
            let _ = reg.deregister(key);
        }
    }
}

#[cfg(test)]
mod stash_tests {
    use super::*;

    #[test]
    fn admission_gate_tracks_accepted_tasks_across_drain_and_resume() {
        let gate = Gate::default();
        assert!(gate.enter());
        assert!(!gate.set_closed(true));
        assert!(!gate.enter());
        assert_eq!(gate.count(), 1);
        gate.leave();
        assert!(gate.set_closed(true));
        assert!(!gate.enter());
        assert!(gate.set_closed(false));
        assert!(gate.enter());
        gate.leave();
        assert_eq!(gate.count(), 0);
    }

    fn input(i: u64) -> PreprocessInput {
        PreprocessInput {
            trace_id: 0,
            key_hints: Default::default(),
            req_id: ReqId(i),
            surface: Surface::CountTokens,
            headers: vec![],
            body: vec![1],
            tier: TierId::new("test"),
            priority: 0,
            tenant: vec![],
            billing: Default::default(),
            ingress: IngressReturn {
                proc_name: "staged".into(),
                ep_id: 1,
                link_addr: None,
            },
        }
    }

    #[test]
    fn reused_remote_call_id_isolated_across_worker_lanes() {
        use keel_link::{DialSpec, LinkConfig, Retry};
        use keel_multithread::{LaneConfig, PoolConfig};
        use std::sync::mpsc;

        struct Hold(mpsc::Sender<(Group, mpsc::Sender<()>)>);
        impl Hold {
            fn pause(&self) {
                let (tx, rx) = mpsc::channel();
                self.0.send((Group::current().unwrap(), tx)).unwrap();
                rx.recv_timeout(Duration::from_secs(5)).unwrap();
            }
        }
        impl PreprocessHandler for Hold {
            fn preprocess(
                &self,
                input: PreprocessInput,
                _: &MediaStash,
                _: &str,
            ) -> Result<PreprocessOutcome, ApiError> {
                self.pause();
                Ok(PreprocessOutcome::CountTokens {
                    input_tokens: input.req_id.0 as u32,
                })
            }

            fn decode_media(
                &self,
                _: [u8; 16],
                _: &[u8],
                _: &DecodeMediaReq,
            ) -> Result<DecodeMediaReply, ApiError> {
                self.pause();
                Err(ApiError::internal("test", "decode finished"))
            }
        }

        let server = Link::new(LinkConfig {
            name: "worker".into(),
            listen: Some("tcp:127.0.0.1:0".parse().unwrap()),
            ..Default::default()
        })
        .unwrap();
        let endpoint = server.endpoint("pp", Default::default()).unwrap();
        let pool = Pool::new(PoolConfig {
            threads: 2,
            lanes: vec![LaneConfig::new("input")],
            ..Default::default()
        })
        .unwrap();
        let lane = pool.lane("input").unwrap();
        let (tx, rx) = mpsc::channel();
        let stash = Arc::new(MediaStash::new(8));
        let mut worker = PreprocessWorker::new(
            "worker".into(),
            endpoint,
            pool,
            lane,
            Arc::new(Hold(tx)),
            stash.clone(),
        );
        let mut held: Option<(CallId, Group, mpsc::Sender<()>)> = None;
        // Each new Link starts its own call counter. Hold the disconnected
        // task until the replacement with that ID is already running.
        for (n, decode) in [false, false, true, true, false].into_iter().enumerate() {
            let caller = Link::new(LinkConfig {
                name: "same-name".into(),
                ..Default::default()
            })
            .unwrap();
            let mut gateway = caller.endpoint("gateway", Default::default()).unwrap();
            let peer = caller
                .dial(DialSpec {
                    name: "worker".into(),
                    addr: server.local_addr().unwrap(),
                    retry: Retry::Never,
                })
                .unwrap();
            let until = Instant::now() + Duration::from_secs(4);
            let mut pump = || {
                assert!(Instant::now() < until);
                caller.poll();
                server.poll();
                worker.poll();
                std::thread::yield_now();
            };
            while caller.session(peer).is_none() {
                pump();
            }
            let addr = Addr {
                peer,
                ep: EpId::of("pp"),
            };
            let id = n as u64;
            let call = if decode {
                let blob_id = stash
                    .insert(ReqId(id), [0; 16], Bytes::from_static(b"x"))
                    .unwrap();
                gateway
                    .call(
                        addr,
                        &DECODE_MEDIA,
                        DecodeMediaReq {
                            req_id: ReqId(id),
                            blob_id,
                            target_width: 1,
                            target_height: 1,
                            grid_h: 1,
                            grid_w: 1,
                        },
                        CallOpts::default(),
                    )
                    .unwrap()
            } else {
                gateway
                    .call(addr, &RUN_PREPROCESS, input(id), CallOpts::default())
                    .unwrap()
            };
            let (group, release) = loop {
                pump();
                if let Ok(started) = rx.try_recv() {
                    break started;
                }
            };
            if let Some((previous, old, resume)) = held.take() {
                assert_eq!(previous, call);
                assert!(old.is_cancelled());
                resume.send(()).unwrap();
                while worker.metrics.inflight.count() + worker.metrics.media.count() > 1 {
                    assert!(Instant::now() < until);
                    std::thread::yield_now();
                }
                assert!(!group.is_cancelled());
            }
            if n == 4 {
                release.send(()).unwrap();
                let reply = loop {
                    caller.poll();
                    server.poll();
                    if let Some(Incoming::Reply { call: got, result }) = gateway.poll() {
                        assert_eq!(got, call);
                        break result.unwrap().take(&RUN_PREPROCESS).unwrap().unwrap();
                    }
                    assert!(Instant::now() < until);
                };
                assert!(matches!(
                    reply,
                    PreprocessOutcome::CountTokens { input_tokens: 4 }
                ));
            } else {
                if n == 3 {
                    // The old decode's guard has run. Cancellation must still
                    // reach the replacement decode without dropping its blob.
                    gateway.cancel(call);
                    while !group.is_cancelled() {
                        caller.poll();
                        server.poll();
                        worker.poll();
                        assert!(Instant::now() < until);
                    }
                }
                caller.close();
                while server.session(server.peer("same-name")).is_some() {
                    server.poll();
                    assert!(Instant::now() < until);
                }
                worker.poll();
                held = Some((call, group, release));
            }
        }
        assert_eq!(worker.load_report().inflight, 0);
        assert_eq!(worker.load_report().queued_bytes, 0);
        assert_eq!(worker.metrics.media.count(), 0);
        assert_eq!(stash.used_bytes(), 2);
    }

    #[test]
    fn cancel_interrupts_a_pending_stage_at_a_one_event_budget() {
        use keel_link::{EndpointOpts, LinkConfig};
        use keel_multithread::{LaneConfig, PoolConfig};
        use keel_runtime::{LoopConfig, Runtime};
        use std::sync::mpsc;

        struct Waiting(mpsc::Sender<&'static str>);
        struct Release(mpsc::Sender<&'static str>);
        impl Drop for Release {
            fn drop(&mut self) {
                let _ = self.0.send("released");
            }
        }
        impl PreprocessHandler for Waiting {
            fn preprocess(
                &self,
                _: PreprocessInput,
                _: &MediaStash,
                _: &str,
            ) -> Result<PreprocessOutcome, ApiError> {
                unreachable!()
            }
            fn decode_media(
                &self,
                _: [u8; 16],
                _: &[u8],
                _: &DecodeMediaReq,
            ) -> Result<DecodeMediaReply, ApiError> {
                unreachable!()
            }
            fn start_preprocess(
                self: Arc<Self>,
                _: PreprocessInput,
                _: Arc<MediaStash>,
                _: Arc<String>,
                _: Arc<String>,
                _: Option<Arc<String>>,
            ) -> Result<PreprocessStep, ApiError> {
                Ok(PreprocessStep::Wait(Box::pin(async move {
                    let _release = Release(self.0.clone());
                    self.0.send("waiting").unwrap();
                    std::future::pending().await
                })))
            }
        }

        let link = Link::new(LinkConfig {
            name: "staged".into(),
            ..Default::default()
        })
        .unwrap();
        let ep = link
            .endpoint("preprocess", EndpointOpts::default())
            .unwrap();
        let addr = ep.addr();
        let pool = Pool::new(PoolConfig {
            threads: 1,
            lanes: vec![LaneConfig::new("input")],
            ..Default::default()
        })
        .unwrap();
        let lane = pool.lane("input").unwrap();
        let (tx, rx) = mpsc::channel();
        let worker = PreprocessWorker::new(
            "staged".into(),
            ep,
            pool,
            lane,
            Arc::new(Waiting(tx)),
            Arc::new(MediaStash::new(1024)),
        )
        .with_admission(&RequestLimits {
            max_requests: Some(1),
            max_bytes: Some(1),
            ..Default::default()
        })
        .unwrap();
        let load = worker.load_provider();
        let rt = Runtime::builder()
            .add_loop(LoopConfig::thread("stage").source_budget(1))
            .build()
            .unwrap();
        // An abandoned backlog must not monopolize the sole permit ahead of live jobs.
        let abandoned = link.endpoint("abandoned", EndpointOpts::default()).unwrap();
        for id in 100..240 {
            abandoned
                .call(addr, &RUN_PREPROCESS, input(id), CallOpts::default())
                .unwrap();
        }
        drop(abandoned);
        let handle = rt
            .loops()
            .next()
            .unwrap()
            .attach_blocking(PreprocessWorkerSource::new(
                worker,
                Duration::ZERO,
                Duration::ZERO,
            ))
            .unwrap();
        for i in 0..3 {
            let gateway = link.endpoint("gateway", EndpointOpts::default()).unwrap();
            let call = gateway
                .call(addr, &RUN_PREPROCESS, input(i), CallOpts::default())
                .unwrap();
            assert_eq!(rx.recv_timeout(Duration::from_secs(3)).unwrap(), "waiting");
            assert_eq!(load().headroom[0].requests, 0);
            match i {
                0 => gateway.cancel(call),
                1 => drop(gateway),
                _ => handle.detach(),
            }
            assert_eq!(rx.recv_timeout(Duration::from_secs(3)).unwrap(), "released");
            let until = Instant::now() + Duration::from_secs(3);
            while load().headroom[0].requests != 1 {
                assert!(Instant::now() < until);
                std::thread::yield_now();
            }
            assert_eq!(load().headroom[0].body_bytes, 1);
            assert_eq!(load().inflight, 0);
            assert_eq!(load().queued_bytes, 0);
        }
        rt.shutdown();
    }

    #[test]
    fn media_reservations_follow_blobs_through_drop_cancel_and_expiry() {
        use crate::admission::MediaQuota;
        let stash = MediaStash::new(10)
            .with_admission(&MediaLimits {
                max_bytes: None,
                max_pixels: Some(100),
                tiers: [(
                    "fast".into(),
                    MediaQuota {
                        reserve_pixels: 20,
                        reserve_bytes: 3,
                        ..Default::default()
                    },
                )]
                .into(),
            })
            .unwrap();
        let save = |tier, req, len, pixels| {
            stash.insert_for_tier(
                tier,
                ReqId(req),
                [0; 16],
                vec![1; len].into(),
                vec![],
                pixels,
            )
        };
        assert!(save("other", 1, 8, 80).is_err());
        assert!(save("other", 1, 7, 81).is_err());
        let blob = save("other", 1, 7, 80).unwrap();
        save("fast", 2, 3, 20).unwrap();
        assert_eq!(stash.remove_blobs(&[blob]), 1);
        stash.mark_cancelled(ReqId(2));
        save("fast", 3, 10, 100).unwrap();
        assert_eq!(stash.sweep_expired(Duration::ZERO), 1);
        save("fast", 4, 10, 100).unwrap();
    }

    #[test]
    fn stash_expiry_yields_during_cancellation_bursts_and_preserves_new_entries() {
        let stash = MediaStash::new(1 << 20);
        let save = |req| stash.insert(ReqId(req), [1; 16], Bytes::from_static(b"x"));
        for id in 0..MediaStash::SWEEP_BATCH as u64 {
            save(id).unwrap();
            stash.mark_cancelled(ReqId(id));
            stash.mark_cancelled(ReqId(id));
        }
        let keep = MediaStash::SWEEP_BATCH as u64;
        let older = save(keep).unwrap();
        let dropped = save(keep).unwrap();
        assert_eq!(stash.remove_blobs(&[dropped, dropped]), 1);
        let until = Instant::now();
        let ttl = Duration::from_secs(10);
        let cutoff = until + ttl;
        assert_eq!(stash.sweep_batch(cutoff, ttl), (0, true));
        assert_eq!(stash.used_bytes(), 1);
        assert!(stash.get(older).is_some());
        assert_eq!(stash.inner.lock().expiry.len(), 1);
        assert_eq!(stash.sweep_batch(cutoff, ttl), (1, false));
        assert_eq!(stash.used_bytes(), 0);
        assert!(stash.inner.lock().by_req.is_empty());

        let fresh = save(0).unwrap();
        stash.mark_cancelled(ReqId(1));
        assert_eq!(stash.sweep_expired(Duration::from_secs(300)), 0);
        assert!(stash.get(fresh).is_some());
        assert!(save(1).is_err());
        assert_eq!(stash.sweep_expired(Duration::ZERO), 1);
        assert!(stash.inner.lock().expiry.is_empty());
        assert!(save(1).is_ok());
    }

    #[test]
    fn rpc_blob_lookup_and_cleanup_are_request_scoped() {
        let stash = MediaStash::new(64);
        let a = stash
            .insert(ReqId(1), [1; 16], Bytes::from_static(b"a"))
            .unwrap();
        let b = stash
            .insert(ReqId(2), [2; 16], Bytes::from_static(b"b"))
            .unwrap();
        assert!(stash.get_for_request(ReqId(2), a).is_none());
        assert_eq!(stash.remove_matching(Some(ReqId(1)), &[a, a, b]), 1);
        assert_eq!(stash.used_bytes(), 1);
        assert!(stash.get_for_request(ReqId(2), b).is_some());
    }

    #[test]
    fn local_preprocess_policy_keeps_large_idle_requests_local_and_offloads_when_busy() {
        use crate::admission::RequestLimits;
        use keel_link::{EndpointOpts, Link, LinkConfig};
        use keel_multithread::{LaneConfig, Pool, PoolConfig};

        #[derive(Default)]
        struct NoopHandler(std::sync::atomic::AtomicU32);
        impl PreprocessHandler for NoopHandler {
            fn compiler_pressure(&self) -> Option<CompilerPressure> {
                Some(CompilerPressure {
                    workers: 2,
                    recovering: self.0.load(Ordering::Relaxed),
                    ..Default::default()
                })
            }

            fn preprocess(
                &self,
                _input: PreprocessInput,
                _stash: &MediaStash,
                _worker_proc: &str,
            ) -> Result<PreprocessOutcome, PreprocessError> {
                Ok(PreprocessOutcome::CountTokens { input_tokens: 1 })
            }

            fn decode_media(
                &self,
                _media_id: [u8; 16],
                _compressed: &[u8],
                _req: &DecodeMediaReq,
            ) -> Result<DecodeMediaReply, PreprocessError> {
                Err(PreprocessError::internal("unsupported", "noop"))
            }
        }

        let proc_name = "master-local-policy-test".to_string();
        let link = Link::new(LinkConfig {
            name: proc_name.clone(),
            ..Default::default()
        })
        .unwrap();
        let ep = link
            .endpoint("preprocess", EndpointOpts::default())
            .unwrap();
        let pool = Pool::new(PoolConfig {
            threads: 2,
            lanes: vec![LaneConfig::new("pp")],
            ..Default::default()
        })
        .unwrap();
        let lane = pool.lane("pp").unwrap();
        let stash = Arc::new(
            MediaStash::new(1000)
                .with_admission(&MediaLimits {
                    max_bytes: None,
                    max_pixels: Some(100),
                    tiers: [(
                        "tight".into(),
                        crate::admission::MediaQuota {
                            max_pixels: Some(0),
                            ..Default::default()
                        },
                    )]
                    .into(),
                })
                .unwrap(),
        );
        let worker = PreprocessWorker::new(
            proc_name.clone(),
            ep,
            pool,
            lane,
            Arc::new(NoopHandler::default()),
            stash.clone(),
        )
        .with_admission(&RequestLimits {
            max_requests: Some(4),
            max_bytes: Some(2 * 1024 * 1024),
            ..Default::default()
        })
        .expect("with_admission must succeed before source registration")
        .with_models(vec!["model-a".into()])
        .with_link_addr("tcp:127.0.0.1:19999");

        // Before source registration or polling, worker is not advertised locally.
        let policy = LocalPreprocessPolicy::default();
        assert!(
            try_reserve_local_preprocess_worker(
                &proc_name,
                Some("tcp:127.0.0.1:19999"),
                Some("model-a"),
                "default",
                256 * 1024,
                false,
                policy,
            )
            .is_err()
        );

        let drain = worker.drain_control();
        let metrics = worker.metrics.clone();
        let source =
            PreprocessWorkerSource::new(worker, Duration::from_secs(60), Duration::from_secs(60));

        // 1. Large 256 KiB text prompt (> 64 KiB router fast-path) stays LOCAL while idle!
        let (picked, r1) = try_reserve_local_preprocess_worker(
            &proc_name,
            Some("tcp:127.0.0.1:19999"),
            Some("model-a"),
            "default",
            256 * 1024,
            false,
            policy,
        )
        .expect("idle local worker must handle large text request locally");
        assert_eq!(picked.proc_name, proc_name);
        assert_eq!(picked.ep_name, "preprocess");

        // 1b. Model mismatch (model-b on a model-a worker) MUST offload!
        assert!(
            try_reserve_local_preprocess_worker(
                &proc_name,
                Some("tcp:127.0.0.1:19999"),
                Some("model-b"),
                "default",
                1024,
                false,
                policy,
            )
            .is_err()
        );

        // 1c. Concurrent reservation race protection: pool has 2 threads -> r1 + r2 fill cap,
        //     3rd concurrent reservation BEFORE worker polls MUST offload!
        let (_picked2, r2) = try_reserve_local_preprocess_worker(
            &proc_name,
            Some("tcp:127.0.0.1:19999"),
            Some("model-a"),
            "default",
            256 * 1024,
            false,
            policy,
        )
        .expect("second concurrent request stays local");
        assert!(
            try_reserve_local_preprocess_worker(
                &proc_name,
                Some("tcp:127.0.0.1:19999"),
                Some("model-a"),
                "default",
                256 * 1024,
                false,
                policy,
            )
            .is_err(),
            "third concurrent request must offload even before worker polls"
        );
        drop(r1);
        drop(r2);

        let worker = source.worker();
        let reserve = || {
            try_reserve_local_preprocess_worker(
                &proc_name,
                Some("tcp:127.0.0.1:19999"),
                Some("model-a"),
                "default",
                1024,
                false,
                policy,
            )
        };
        let load = worker.load_provider();
        let deadline = Instant::now() + Duration::from_secs(2);
        let a = worker.pool.acquire_external(deadline, || false).unwrap();
        let b = worker.pool.acquire_external(deadline, || false).unwrap();
        // Compiler permits can exhaust the CPU budget even with no HTTP requests.
        let report = load();
        assert_eq!(report.inflight, 0);
        assert_eq!(report.pressure.cpu_busy_permille, 1000);
        assert!(matches!(reserve(), Err(LocalMiss::Busy)));
        drop((a, b));
        worker.handler.0.store(2, Ordering::Relaxed);
        assert_eq!(load().pressure.compiler_recovering, 2);
        assert!(matches!(reserve(), Err(LocalMiss::Busy)));
        worker.handler.0.store(0, Ordering::Relaxed);
        assert_eq!(load().pressure.compiler_recovering, 0);
        assert!(reserve().is_ok());

        let held = stash.inner.lock();
        let (tx, rx) = std::sync::mpsc::channel();
        let thread = std::thread::spawn(move || tx.send(load()).unwrap());
        let heartbeat = rx.recv_timeout(Duration::from_secs(2));
        drop(held);
        thread.join().unwrap();
        assert_eq!(heartbeat.unwrap().stash_used_bytes, stash.capacity_bytes());
        assert_eq!(worker.load_report().stash_used_bytes, 0);

        // 2. Disabled policy always offloads.
        assert!(
            try_reserve_local_preprocess_worker(
                &proc_name,
                Some("tcp:127.0.0.1:19999"),
                Some("model-a"),
                "default",
                1024,
                false,
                LocalPreprocessPolicy::disabled(),
            )
            .is_err()
        );

        // 3. Inflight saturation (pool has 2 threads -> default max_inflight = 2):
        //    1 inflight still stays local; 2 inflight offloads!
        assert!(metrics.inflight.enter());
        assert!(
            try_reserve_local_preprocess_worker(
                &proc_name,
                Some("tcp:127.0.0.1:19999"),
                Some("model-a"),
                "default",
                256 * 1024,
                false,
                policy,
            )
            .is_ok()
        );
        assert!(metrics.inflight.enter());
        assert!(
            try_reserve_local_preprocess_worker(
                &proc_name,
                Some("tcp:127.0.0.1:19999"),
                Some("model-a"),
                "default",
                256 * 1024,
                false,
                policy,
            )
            .is_err()
        );
        metrics.inflight.leave();
        metrics.inflight.leave();

        // 4. Queued bytes threshold triggers offload cleanly.
        let tight_bytes = LocalPreprocessPolicy {
            max_queued_bytes: 100 * 1024,
            ..policy
        };
        assert!(
            try_reserve_local_preprocess_worker(
                &proc_name,
                Some("tcp:127.0.0.1:19999"),
                Some("model-a"),
                "default",
                256 * 1024,
                false,
                tight_bytes,
            )
            .is_err()
        );

        // 5. Media tier headroom exhausted ("tight" tier has max_pixels=0) offloads media,
        //    and media stash >= 75% offloads media requests while keeping text local.
        assert!(
            try_reserve_local_preprocess_worker(
                &proc_name,
                Some("tcp:127.0.0.1:19999"),
                Some("model-a"),
                "tight",
                1024,
                true,
                policy,
            )
            .is_err()
        );
        let blob = stash
            .insert(ReqId(1), [7; 16], Bytes::from(vec![0u8; 800]))
            .unwrap();
        assert!(
            try_reserve_local_preprocess_worker(
                &proc_name,
                Some("tcp:127.0.0.1:19999"),
                Some("model-a"),
                "default",
                1024,
                true,
                policy,
            )
            .is_err()
        );
        assert!(
            try_reserve_local_preprocess_worker(
                &proc_name,
                Some("tcp:127.0.0.1:19999"),
                Some("model-a"),
                "default",
                1024,
                false,
                policy,
            )
            .is_ok()
        );
        stash.remove_blobs(&[blob]);

        // 6. Draining / cordoned worker immediately offloads.
        let _ = drain(true, false);
        assert!(
            try_reserve_local_preprocess_worker(
                &proc_name,
                Some("tcp:127.0.0.1:19999"),
                Some("model-a"),
                "default",
                1024,
                false,
                policy,
            )
            .is_err()
        );
        let _ = drain(false, false);
        assert!(
            try_reserve_local_preprocess_worker(
                &proc_name,
                Some("tcp:127.0.0.1:19999"),
                Some("model-a"),
                "default",
                1024,
                false,
                policy,
            )
            .is_ok()
        );

        // 7. Dropping source unregisters local worker cleanly.
        drop(source);
        assert!(
            try_reserve_local_preprocess_worker(
                &proc_name,
                Some("tcp:127.0.0.1:19999"),
                Some("model-a"),
                "default",
                1024,
                false,
                policy,
            )
            .is_err()
        );
    }
}
