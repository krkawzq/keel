//! Gateway-side ownership of a generation request from preprocessing to response delivery.
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::http::{Prepared, RequestContext};
use keel_link::CallOpts;
use keel_observability as obs;
use keel_router::wire::{LocatePreprocessReq, RELEASE_PROGRAM};
use keel_router::{BillingIdentity, ReqId, TierId};
use parking_lot::Mutex;

use crate::{
    ApiError, CancelGuard, GatewayResponse, HttpApiRequest, LocalPreprocessPolicy,
    PreprocessClient, PreprocessInput, PreprocessOutcome, RUN_PREPROCESS, ReqIdGenerator,
    ResponseStreamMux, RouterBridge, WorkerTarget, encode_count_tokens, error_response,
    link_error_to_api,
};

const DEFAULT_PREPROCESS_TIMEOUT: Duration = Duration::from_secs(30);
/// TTL for Router confirmation that the co-located local `PreprocessWorker` serves a
/// given `model_id` and is not cordoned/draining in the Router.
const LOCAL_WORKER_CONFIRM_TTL: Duration = Duration::from_secs(1);

/// Request metadata selected by the model's HTTP handler.
pub struct GenerationRoute {
    pub model_hint: Option<String>,
    pub has_media_hint: bool,
    pub affinity_key: Option<u64>,
    pub tier: TierId,
    pub priority: i32,
    pub tenant: Vec<u8>,
    pub billing: BillingIdentity,
}

/// Handles worker selection, lease of stashed media, Router submission and disconnects.
/// Models choose their routing metadata and can mount this on any generation surface.
pub struct GenerationPipeline {
    req_ids: Arc<ReqIdGenerator>,
    preprocess: Arc<PreprocessClient>,
    router: Arc<RouterBridge>,
    mux: ResponseStreamMux,
    fixed_worker: Option<WorkerTarget>,
    local_preprocess: LocalPreprocessPolicy,
    /// Per-model Router confirmation cache verifying that the co-located local worker is
    /// registered, model-compatible, and uncordon'd in Router before bypassing `LOCATE_PREPROCESS`.
    local_confirmed: Mutex<HashMap<Option<String>, (WorkerTarget, Instant)>>,
}

impl GenerationPipeline {
    pub fn new(
        req_ids: Arc<ReqIdGenerator>,
        preprocess: Arc<PreprocessClient>,
        router: RouterBridge,
        mux: ResponseStreamMux,
    ) -> Self {
        Self {
            req_ids,
            preprocess,
            router: Arc::new(router),
            mux,
            fixed_worker: None,
            local_preprocess: LocalPreprocessPolicy::default(),
            local_confirmed: Mutex::new(HashMap::new()),
        }
    }

    /// Convenience constructor deriving [`ResponseStreamMux`] and [`PreprocessClient`]
    /// from an existing [`RouterBridge`].
    pub fn from_router(req_ids: Arc<ReqIdGenerator>, router: RouterBridge) -> Self {
        let mux = router.mux().clone();
        let mut preprocess = PreprocessClient::new(mux.link().clone(), DEFAULT_PREPROCESS_TIMEOUT);
        preprocess.live_timeouts = router.live_timeouts();
        Self::new(req_ids, Arc::new(preprocess), router, mux)
    }

    pub fn with_preprocess_timeout(mut self, timeout: Duration) -> Self {
        self.preprocess = Arc::new(PreprocessClient::new(self.mux.link().clone(), timeout));
        self
    }

    /// Bypasses `LOCATE_PREPROCESS` and dispatches Phase-A preprocessing to a fixed worker target.
    pub fn with_fixed_worker(mut self, target: WorkerTarget) -> Self {
        self.fixed_worker = Some(target);
        self
    }

    /// Configures local-first preprocessing thresholds when a co-located [`crate::PreprocessWorker`]
    /// is running in the same process as this Gateway.
    pub fn with_local_preprocess_policy(mut self, policy: LocalPreprocessPolicy) -> Self {
        self.local_preprocess = policy;
        self
    }

    fn reserve_local_preprocess(
        &self,
        location: &LocatePreprocessReq,
    ) -> Result<
        (WorkerTarget, crate::preprocess::LocalPreprocessReservation),
        crate::preprocess::LocalMiss,
    > {
        let ingress = self.mux.ingress_return();
        crate::preprocess::try_reserve_local_preprocess_worker(
            &location.gateway_proc,
            ingress.link_addr.as_deref(),
            location.model_id.as_deref(),
            location.tier.as_str(),
            location.body_bytes,
            location.has_media_hint,
            self.local_preprocess,
        )
    }

    fn has_fresh_local_confirmation(&self, model_id: Option<&str>, target: &WorkerTarget) -> bool {
        let now = Instant::now();
        let cache = self.local_confirmed.lock();
        cache
            .get(&model_id.map(ToOwned::to_owned))
            .is_some_and(|(confirmed, ts)| {
                confirmed == target && now.saturating_duration_since(*ts) < LOCAL_WORKER_CONFIRM_TTL
            })
    }

    fn record_local_confirmation(&self, model_id: Option<&str>, target: Option<WorkerTarget>) {
        let mut cache = self.local_confirmed.lock();
        let key = model_id.map(ToOwned::to_owned);
        match target {
            Some(target) => {
                cache.insert(key, (target, Instant::now()));
            }
            None => {
                cache.remove(&key);
            }
        }
    }

    pub fn req_ids(&self) -> &Arc<ReqIdGenerator> {
        &self.req_ids
    }

    pub fn preprocess(&self) -> &Arc<PreprocessClient> {
        &self.preprocess
    }

    pub fn router(&self) -> &RouterBridge {
        &self.router
    }

    /// Exposes the shared [`RouterBridge`] handle (e.g. for `/ready` `CLUSTER_INFO` probes).
    pub fn router_bridge(&self) -> &Arc<RouterBridge> {
        &self.router
    }

    pub fn mux(&self) -> &ResponseStreamMux {
        &self.mux
    }

    pub async fn dispatch(&self, req: HttpApiRequest, route: GenerationRoute) -> GatewayResponse {
        let mut context = req.context;
        let admitted = context.preparation.take();
        let local = if admitted.is_none() {
            match self.router.begin_preparation() {
                Ok(permit) => Some(permit),
                Err(error) => {
                    context.api_error("http_admission", &error);
                    return error_response(req.surface, &error);
                }
            }
        } else {
            None
        };
        let preparation = (admitted, local);
        let req_id = match self.req_ids.allocate_prepared(&self.router).await {
            Ok(id) => id,
            Err(error) => {
                context.api_error("gateway_registration", &error);
                return error_response(req.surface, &error);
            }
        };
        if let Some(facts) = context.facts() {
            let _ = facts.req.set(req_id.0);
            obs::bind(req_id.0, context.trace_id);
        }
        context.stage("gateway.preprocess", "preprocess");
        let location = LocatePreprocessReq {
            tier: route.tier.clone(),
            model_id: route.model_hint,
            body_bytes: req.body.len() as u64,
            has_media_hint: route.has_media_hint,
            affinity_key: route.affinity_key,
            gateway_proc: self.mux.link().name().to_owned(),
        };
        let input = PreprocessInput {
            trace_id: context.trace_id,
            key_hints: self.router.key_hints(),
            req_id,
            surface: req.surface,
            headers: req.headers,
            body: req.body,
            tier: route.tier,
            priority: route.priority,
            tenant: route.tenant,
            billing: route.billing,
            ingress: self.mux.ingress_return(),
        };
        let start = Instant::now();
        let result = self.run_preprocess(input, location, &context).await;
        if let Some(facts) = context.facts() {
            let _ = facts.preprocess.set(start.elapsed());
        }
        let (target, outcome) = match result {
            Ok(result) => result,
            Err(err) => {
                context.api_error("preprocess", &err);
                return error_response(req.surface, &err);
            }
        };
        if let Some(facts) = context.facts() {
            let (prompt_tokens, max_output_tokens, media_count, stream) = match &outcome {
                PreprocessOutcome::CountTokens { input_tokens } => {
                    (*input_tokens as u64, None, 0, false)
                }
                PreprocessOutcome::Job(job) => {
                    let _ = facts.model.get_or_init(|| job.model_id.clone());
                    (
                        job.tokens.len() as u64,
                        Some(job.max_new_tokens),
                        job.media_spans.len(),
                        job.stream,
                    )
                }
            };
            let _ = facts.prepared.set(Prepared {
                worker: target.proc_name.clone(),
                logprobs: match &outcome {
                    PreprocessOutcome::Job(job) => job.logprobs,
                    PreprocessOutcome::CountTokens { .. } => None,
                },
                priority: route.priority,
                prompt_tokens,
                max_output_tokens,
                media_count,
                stream,
            });
        }
        let release = outcome.program_release();
        match outcome {
            PreprocessOutcome::CountTokens { input_tokens } => GatewayResponse::Immediate {
                status: 200,
                content_type: "application/json".into(),
                body: encode_count_tokens(input_tokens),
            },
            PreprocessOutcome::Job(mut job) => {
                let cancel_guard = CancelGuard::new(req_id, self.router.clone());
                let cancel_guard = if let Some(release) = release {
                    let mux = self.mux.clone();
                    let addr = target.resolve_addr(mux.link());
                    cancel_guard.with_finish(move || {
                        if mux
                            .send(addr, &RELEASE_PROGRAM, release, Default::default())
                            .is_err()
                        {
                            obs::count("constraint_program_release_failed_total", 1);
                        }
                    })
                } else {
                    cancel_guard
                };
                job.trace_id = context.trace_id;
                let stashed_blobs: Vec<(String, String, u64)> = job
                    .media_blobs
                    .iter()
                    .map(|b| {
                        let ep = if b.worker_ep.is_empty() {
                            target.ep_name.clone()
                        } else {
                            b.worker_ep.clone()
                        };
                        (b.worker_proc.clone(), ep, b.blob_id)
                    })
                    .collect();
                // Reclaim stashed blobs if submit_job is rejected, fails, or this future is
                // dropped on client disconnect before the Router takes ownership.
                let media_guard = MediaCleanupGuard::new(&self.router, req_id, stashed_blobs);
                let waiter = self.mux.register_observed(
                    req_id,
                    req.surface,
                    job.stream,
                    Some(self.router.router_addr().peer),
                    context.clone(),
                );
                cancel_guard.mark_submitted();

                context.stage("gateway.submit", "router_submit");
                let start = Instant::now();
                let result = self.router.submit_prepared(*job).await;
                if let Some(facts) = context.facts() {
                    let _ = facts.submit.set(start.elapsed());
                }
                match result {
                    Ok(reply) if reply.accepted => {
                        media_guard.disarm();
                        // The response now belongs to the local mux. A long stream must
                        // not keep the control-plane barrier open.
                        drop(preparation);
                        waiter.wait(cancel_guard).await
                    }
                    Ok(reply) => {
                        drop(media_guard);
                        self.mux.unregister(req_id);
                        cancel_guard.disarm();
                        let err = reply.reject_error.unwrap_or_else(|| {
                            ApiError::overloaded("router_rejected", "router rejected job")
                        });
                        context.api_error("router_admission", &err);
                        error_response(req.surface, &err)
                    }
                    Err(err) => {
                        // The job may have reached Router despite the RPC timeout/error.
                        // Actively send CANCEL_JOB before releasing stashed media to avoid zombies.
                        self.router.cancel_job(req_id);
                        cancel_guard.disarm();
                        drop(media_guard);
                        context.api_error("router_submit", &err);
                        error_response(req.surface, &err)
                    }
                }
            }
        }
    }

    async fn run_preprocess(
        &self,
        input: PreprocessInput,
        location: LocatePreprocessReq,
        context: &RequestContext,
    ) -> Result<(WorkerTarget, PreprocessOutcome), ApiError> {
        let cleanup = PendingMedia {
            router: &self.router,
            req_id: input.req_id,
            target: Mutex::new(None),
        };
        // The mux call cancels its RPC on drop. The independent guard also frees
        // blobs stashed by a worker which finished before cancellation arrived.
        let (target, result) = if let Some(target) = &self.fixed_worker {
            *cleanup.target.lock() = Some(target.clone());
            let result = self
                .mux
                .call(
                    target.resolve_addr(self.mux.link()),
                    &RUN_PREPROCESS,
                    input,
                    CallOpts {
                        deadline: Some(Instant::now() + self.preprocess.timeout()),
                        ..CallOpts::default()
                    },
                )
                .await
                .map_err(|e| link_error_to_api("preprocess", e))?;
            (target.clone(), result)
        } else {
            let locate_error = Mutex::new(None);
            let local_reservation = Mutex::new(None);
            let router = &self.router;
            let location_ref = &location;
            let cleanup_ref = &cleanup;
            let locate_error_ref = &locate_error;
            let local_reservation_ref = &local_reservation;
            self.preprocess
                .run_async_with_failover(
                    &self.mux,
                    |failed| {
                        let (mut local_attempt, avoid) = if let Some(previous) = failed {
                            local_reservation_ref.lock().take();
                            self.record_local_confirmation(location_ref.model_id.as_deref(), None);
                            if let Some(facts) = context.facts() {
                                let _ = facts.failover.set(());
                                context.stage("gateway.preprocess_failover", "worker_selection");
                                obs::count("preprocess_failover_total", 1);
                            }
                            cleanup_ref.release();
                            router.invalidate_cached_worker(location_ref.model_id.as_deref());
                            (None, Some(previous.proc_name.clone()))
                        } else {
                            match self.reserve_local_preprocess(location_ref) {
                                Ok(reservation) => (Some(reservation), None),
                                Err(crate::preprocess::LocalMiss::Unavailable) => (None, None),
                                Err(crate::preprocess::LocalMiss::Busy) => {
                                    self.record_local_confirmation(
                                        location_ref.model_id.as_deref(),
                                        None,
                                    );
                                    (None, Some(location_ref.gateway_proc.clone()))
                                }
                            }
                        };
                        async move {
                            if let Some((target, reservation)) =
                                local_attempt.take_if(|(target, _)| {
                                    self.has_fresh_local_confirmation(
                                        location_ref.model_id.as_deref(),
                                        target,
                                    )
                                })
                            {
                                if context.facts().is_some() {
                                    obs::Event::new("gateway", "gateway.worker_selection")
                                        .trace(context.trace_id)
                                        .req(cleanup_ref.req_id.0)
                                        .duration("duration_us", Duration::ZERO)
                                        .flag("selected", true)
                                        .detail()
                                        .emit();
                                }
                                *local_reservation_ref.lock() = Some(reservation);
                                *cleanup_ref.target.lock() = Some(target.clone());
                                return Ok(target);
                            }
                            // Confirmation is also a real placement. Send the full request
                            // hints so the Router can charge its provisional work exactly once.
                            let start = Instant::now();
                            let result = router
                                .locate_preprocess_away(location_ref.clone(), avoid)
                                .await;
                            if context.facts().is_some() {
                                obs::Event::new("gateway", "gateway.worker_selection")
                                    .trace(context.trace_id)
                                    .req(cleanup_ref.req_id.0)
                                    .duration("duration_us", start.elapsed())
                                    .flag("selected", result.is_ok())
                                    .detail()
                                    .emit();
                            }
                            match result {
                                Ok(reply) => {
                                    let target = WorkerTarget::from(reply);
                                    if let Some((local, reservation)) = local_attempt {
                                        let confirmed = (target == local).then_some(local);
                                        if confirmed.is_some() {
                                            *local_reservation_ref.lock() = Some(reservation);
                                        }
                                        self.record_local_confirmation(
                                            location_ref.model_id.as_deref(),
                                            confirmed,
                                        );
                                    }
                                    *cleanup_ref.target.lock() = Some(target.clone());
                                    Ok(target)
                                }
                                Err(error) => {
                                    context.api_error("worker_selection", &error);
                                    *locate_error_ref.lock() = Some(error);
                                    Err(keel_link::Error::NoRoute)
                                }
                            }
                        }
                    },
                    input,
                )
                .await
                .map_err(|error| {
                    self.router
                        .invalidate_cached_worker(location.model_id.as_deref());
                    locate_error
                        .lock()
                        .take()
                        .unwrap_or_else(|| link_error_to_api("preprocess", error))
                })?
        };
        let outcome = result?;
        cleanup.target.lock().take();
        Ok((target, outcome))
    }
}

struct PendingMedia<'a> {
    router: &'a RouterBridge,
    req_id: ReqId,
    target: Mutex<Option<WorkerTarget>>,
}

impl PendingMedia<'_> {
    fn release(&self) {
        let target = self.target.lock().take();
        if let Some(worker) = target {
            let _ =
                self.router
                    .drop_media(&worker.proc_name, &worker.ep_name, self.req_id, Vec::new());
        }
    }
}

impl Drop for PendingMedia<'_> {
    fn drop(&mut self) {
        self.release();
    }
}

struct MediaCleanupGuard<'a> {
    router: &'a RouterBridge,
    req_id: keel_router::ReqId,
    blobs: Vec<(String, String, u64)>,
    armed: bool,
}

impl<'a> MediaCleanupGuard<'a> {
    fn new(
        router: &'a RouterBridge,
        req_id: keel_router::ReqId,
        blobs: Vec<(String, String, u64)>,
    ) -> Self {
        let armed = !blobs.is_empty();
        Self {
            router,
            req_id,
            blobs,
            armed,
        }
    }

    fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for MediaCleanupGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            drop_stashed_media(self.router, self.req_id, &self.blobs);
        }
    }
}

fn drop_stashed_media(
    router: &RouterBridge,
    req_id: keel_router::ReqId,
    blobs: &[(String, String, u64)],
) {
    if blobs.is_empty() {
        return;
    }
    let mut by_worker: HashMap<(&str, &str), Vec<u64>> = HashMap::new();
    for (proc_name, worker_ep, blob_id) in blobs {
        by_worker
            .entry((proc_name.as_str(), worker_ep.as_str()))
            .or_default()
            .push(*blob_id);
    }
    for ((proc_name, worker_ep), blob_ids) in by_worker {
        let _ = router.drop_media(proc_name, worker_ep, req_id, blob_ids);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_link::{Incoming, Link, LinkConfig, RejectReason};
    use keel_router::wire::{LOCATE_PREPROCESS, LOCATE_PREPROCESS_AWAY, LocatePreprocessReply};
    use keel_runtime::{LoopConfig, Runtime};

    #[test]
    fn failed_worker_lookup_avoids_the_dead_process_and_preserves_placement_hints() {
        let rt = Runtime::builder()
            .add_loop(LoopConfig::thread("retry-gw"))
            .build()
            .unwrap();
        let lp = rt.loops().next().unwrap().clone();
        let link = Link::new(LinkConfig {
            name: "retry-host".into(),
            ..Default::default()
        })
        .unwrap();
        let mut router = link.endpoint("router", Default::default()).unwrap();
        let mut worker = link.endpoint("worker", Default::default()).unwrap();
        let gateway = link.endpoint("gateway", Default::default()).unwrap();
        let (mux, source) = ResponseStreamMux::new(link, gateway);
        let source = lp.attach(source);
        let bridge = RouterBridge::new(mux, router.addr(), Duration::from_secs(2));
        let pipeline = GenerationPipeline::from_router(Arc::new(ReqIdGenerator::new(1)), bridge)
            .with_local_preprocess_policy(LocalPreprocessPolicy::disabled());
        let (tx, rx) = std::sync::mpsc::channel();
        let task = lp.spawn_local(move || async move {
            for id in 1..=2 {
                let input = PreprocessInput {
                    trace_id: 0,
                    key_hints: Default::default(),
                    req_id: ReqId(id),
                    surface: keel_protocol::Surface::CountTokens,
                    headers: vec![],
                    body: vec![1; 64],
                    tier: TierId::new("test"),
                    priority: 0,
                    tenant: vec![],
                    billing: Default::default(),
                    ingress: pipeline.mux.ingress_return(),
                };
                let req = LocatePreprocessReq {
                    tier: input.tier.clone(),
                    model_id: Some("test-model".into()),
                    body_bytes: 64,
                    has_media_hint: true,
                    affinity_key: Some(9),
                    gateway_proc: "retry-host".into(),
                };
                let result = pipeline
                    .run_preprocess(input, req, &RequestContext::detached())
                    .await;
                tx.send(result.map(|(target, _)| target.proc_name)).unwrap();
            }
        });
        let reply = |name: &str| LocatePreprocessReply {
            worker_node: keel_router::NodeId(1),
            worker_proc: name.into(),
            worker_ep: "worker".into(),
            worker_link_addr: None,
        };
        let next = |ep: &mut keel_link::Endpoint| {
            let until = Instant::now() + Duration::from_secs(3);
            loop {
                if let Some(Incoming::Request(req)) = ep.poll() {
                    return req;
                }
                assert!(Instant::now() < until, "missing RPC");
                std::thread::sleep(Duration::from_millis(1));
            }
        };
        for old_router in [false, true] {
            let (_, resp) = next(&mut router).take(&LOCATE_PREPROCESS).unwrap();
            resp.reply(reply("dead-peer")).unwrap();
            let (req, resp) = next(&mut router).take(&LOCATE_PREPROCESS_AWAY).unwrap();
            assert_eq!(req.1, "dead-peer");
            let (req, resp) = if old_router {
                resp.reject(RejectReason::UnknownMethod).unwrap();
                next(&mut router).take(&LOCATE_PREPROCESS).unwrap()
            } else {
                (req.0, resp)
            };
            assert_eq!(req.body_bytes, 64);
            assert!(req.has_media_hint);
            assert_eq!(req.affinity_key, Some(9));
            resp.reply(reply("retry-host")).unwrap();
            let (_, resp) = next(&mut worker).take(&RUN_PREPROCESS).unwrap();
            resp.reply(Ok(PreprocessOutcome::CountTokens { input_tokens: 1 }))
                .unwrap();
            assert_eq!(
                rx.recv_timeout(Duration::from_secs(2)).unwrap().unwrap(),
                "retry-host"
            );
        }
        drop(task);
        drop(source);
        rt.shutdown();
    }
}
