//! The admin loop compiles a candidate against an immutable revision. Only
//! the router owner can publish it, between two scheduling turns.
use super::*;
mod admin;
mod migration;
mod settings;
use crate::billing::Billing;
use keel_gateway::{admin::RuntimeAdmin, admission::LiveAdmission, http::HttpRuntime};
use keel_router::RouterBudget;
use keel_runtime::{Cx, Registrar};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use settings::{Settings, diff, merge};
use std::{collections::BTreeMap, io, task::Waker};

type Command = Box<dyn FnOnce(&mut RouterSource<QosPolicy>) + Send>;
type Reply = (u16, Value);

struct Controlled {
    phase: Arc<std::sync::atomic::AtomicU8>,
    inner: RouterSource<QosPolicy>,
    mailbox: std_mpsc::Receiver<Command>,
    handoff_rx: std_mpsc::Receiver<Command>,
}
impl Source for Controlled {
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn attach(&mut self, reg: &mut Registrar<'_>) -> io::Result<()> {
        self.inner.attach(reg)
    }
    fn detach(&mut self, reg: &mut Registrar<'_>) {
        self.inner.detach(reg)
    }
    fn drive(&mut self, cx: &mut Cx<'_>) -> Flow {
        // Keep the controller independent of admin saturation. Give each
        // mailbox one turn followed by scheduling even under continuous load.
        let mut progress = false;
        for lane in [&self.handoff_rx, &self.mailbox] {
            if let Ok(op) = lane.try_recv() {
                op(&mut self.inner);
                progress = true;
            }
        }
        if progress {
            return match self.drive_router(cx) {
                Flow::Idle => Flow::Again,
                flow => flow,
            };
        }
        self.drive_router(cx)
    }
}

impl Controlled {
    fn drive_router(&mut self, cx: &mut Cx<'_>) -> Flow {
        if self.phase.load(Ordering::Acquire) >= handoff::PASSIVE {
            cx.clear_deadline();
            return Flow::Idle;
        }
        self.inner.drive(cx)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
struct Input {
    max_context_length: Option<u32>,
    extra_stop_ids: Vec<u32>,
}

/// Opaque to the router and node transport. The model worker validates its
/// own checkpoint and arena before publishing any new request settings.
#[derive(Serialize, Deserialize)]
struct WorkerSettings {
    extra: AssignedPreprocessExtra,
    input: Input,
    generation: Option<Value>,
}

impl WorkerSettings {
    fn validate_cache<M: JobEncoder>(&self, worker: &ModelPreprocessor<M>) -> Result<(), String> {
        if let Some(store) = worker.chunk_store()
            && Duration::from_millis(self.extra.chunk_fetch_timeout_ms)
                > store.arena().quarantine() / 2
        {
            return Err("chunk read timeout exceeds half of arena quarantine".into());
        }
        Ok(())
    }

    fn policy<D: Deployment>(
        &self,
        worker: &ModelPreprocessor<D::Model>,
    ) -> Result<keel_preprocess::InputPolicy, String> {
        let config = preprocess::input_config::<D>(worker.model(), &self.extra)?;
        let cap = self
            .input
            .max_context_length
            .into_iter()
            .chain(config.max_context_length)
            .filter(|n| *n != 0)
            .min()
            .unwrap_or(0);
        if let Some(max) = self.input.max_context_length
            && worker.model().context_limit() > 0
            && max > worker.model().context_limit()
        {
            return Err("input context exceeds model limit".into());
        }
        let prepare = self
            .generation
            .as_ref()
            .map(|v| D::prepare_generation(Some(worker.model().clone()), v.clone()))
            .transpose()?
            .flatten();
        Ok(keel_preprocess::InputPolicy {
            prepare,
            media_limits: config.media_limits,
            media_fetch_timeout: config.media_fetch_timeout,
            media_url_text_fallback: config.media_url_text_fallback,
            fetch_options: config.fetch_options,
            max_context_length: cap,
            extra_stop_ids: self.input.extra_stop_ids.clone().into(),
        })
    }
}

pub(super) fn worker_control<D: Deployment>(
    worker: &mut keel_preprocess::worker::Worker<D::Model>,
    admission: LiveAdmission,
) -> impl FnMut(&[u8]) -> Result<(), String> + Send + 'static {
    let handler = worker.handler.clone();
    let sync = worker.source.worker_mut().live_chunk_sync();
    let capacity = worker.info.stash_capacity_bytes;
    move |bytes| {
        let update: WorkerSettings = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        update.validate_cache(&handler)?;
        let policy = update.policy::<D>(&handler)?;
        let g = &update.extra;
        let next = LiveAdmission::new(&g.admission, usize::MAX, capacity)?;
        if let Some(store) = handler.chunk_store() {
            store.retune(
                Duration::from_millis(g.chunk_fetch_timeout_ms),
                g.chunk_cache.min_remote_gather_bytes,
                g.chunk_cache.remote_limits(),
            )?;
        }
        if let Some(config) = &sync {
            *config.write() = g.chunk_cache.sync;
        }
        admission.install(next);
        handler.set_input_policy(policy);
        Ok(())
    }
}

struct State<D: Deployment> {
    revision: u64,
    current: Arc<Settings<D>>,
    previous: Option<Arc<Settings<D>>>,
    startup: Arc<Settings<D>>,
}
pub(super) struct Live<D: Deployment> {
    epoch: u64,
    pub(super) awaiting_start: AtomicBool,
    pub(super) inherited_requests: std::sync::atomic::AtomicUsize,
    pub(super) phase: Arc<std::sync::atomic::AtomicU8>,
    hooks: Arc<crate::hooks::HookManager>,
    local_hooks: Arc<crate::hooks::LocalHooks>,
    state: Arc<RwLock<State<D>>>,
    pub admission: Arc<LiveAdmission>,
    pub tier: Arc<RwLock<TierId>>,
    pub timeouts: keel_gateway::handler::LiveTimeouts,
    pub http: Option<HttpRuntime>,
    pub worker: Option<Arc<ModelPreprocessor<D::Model>>>,
    pub sync: Option<Arc<RwLock<keel_gateway::chunk::ChunkSyncConfig>>>,
    pub ready: Vec<Arc<AtomicBool>>,
    pub(super) gates: Vec<keel_gateway::GatewayHandoff>,
    pub delivery: keel_gateway::DeliveryMetrics,
    sender: std_mpsc::SyncSender<Command>,
    handoff_tx: std_mpsc::SyncSender<Command>,
    wake: Waker,
}

type Attached<D> = (
    SourceHandle,
    Option<keel_router::runtime::UsageDrain>,
    Live<D>,
);
pub(super) fn attach<D: Deployment>(
    lp: &LoopHandle,
    endpoint: RouterEndpoint<QosPolicy>,
    passive: bool,
    cfg: &MasterConfig<D>,
    delivery: keel_gateway::DeliveryMetrics,
    hooks: Arc<crate::hooks::HookManager>,
    local_hooks: Arc<crate::hooks::LocalHooks>,
) -> Result<Attached<D>, String> {
    let initial = Arc::new(Settings::new(cfg.clone()));
    let admission = LiveAdmission::new(
        &cfg.gateway.admission,
        initial.http.max_concurrent_requests,
        stash_capacity(cfg),
    )?;
    let (sender, mailbox) = std_mpsc::sync_channel(8);
    // One synchronous controller and a slot for rollback behind an expired cut.
    let (handoff_tx, handoff_rx) = std_mpsc::sync_channel(2);
    let epoch = endpoint.router().master_epoch();
    let source = RouterSource::new(endpoint, Duration::from_millis(initial.tick_ms));
    let (inner, drain) = if cfg.router.qos.billing.snapshot.save.is_some() {
        let (source, d) = source.with_usage_drain();
        (source, Some(d))
    } else {
        (source, None)
    };
    let phase = Arc::new(std::sync::atomic::AtomicU8::new(if passive {
        handoff::PASSIVE
    } else {
        handoff::SERVING
    }));
    let handle = attach_service(
        lp,
        Controlled {
            inner,
            mailbox,
            handoff_rx,
            phase: phase.clone(),
        },
    )?;
    let live = Live {
        epoch,
        awaiting_start: AtomicBool::new(false),
        inherited_requests: std::sync::atomic::AtomicUsize::new(0),
        phase,
        hooks,
        local_hooks,
        state: Arc::new(RwLock::new(State {
            revision: 0,
            current: initial.clone(),
            startup: initial,
            previous: None,
        })),
        timeouts: Default::default(),
        admission: Arc::new(admission),
        tier: Arc::new(RwLock::new(TierId::new(cfg.gateway.default_tier.clone()))),
        http: None,
        worker: None,
        sync: None,
        ready: Vec::new(),
        gates: Vec::new(),
        delivery,
        sender,
        handoff_tx,
        wake: handle.waker(),
    };
    Ok((handle, drain, live))
}
fn stash_capacity<D: Deployment>(cfg: &MasterConfig<D>) -> u64 {
    if cfg.gateway.enabled && cfg.gateway.with_preprocess {
        cfg.gateway.stash_bytes.as_u64()
    } else {
        u64::MAX
    }
}

pub(super) struct Routing {
    policy: QosPolicy,
    planner: Option<keel_qos::QosPlanner>,
    balancer: Option<keel_qos::balance::RoleBalancer>,
}
impl Routing {
    pub(super) fn prepare<D: Deployment>(cfg: &MasterConfig<D>) -> Result<Self, String> {
        let policy = QosPolicy {
            prefill: cfg.router.prefill,
            cost: cfg.router.cost.clone(),
            handoff_lead: cfg.router.to_handoff_lead()?,
            media_units: D::media_units,
            ..Default::default()
        };
        let policy = D::scheduling(policy.with_qos(cfg.router.qos.scheduling.clone())?)?;
        let (policy, planner) = policy.prepare_router(
            cfg.model.model_id.as_str(),
            &cfg.router.to_router_config(&cfg.management),
        )?;
        let balancer = cfg.router.role_balance.enabled.then(|| {
            let mut b = keel_qos::balance::RoleBalancer::new(
                cfg.model.model_id.clone(),
                TierId::new(cfg.gateway.default_tier.clone()),
                cfg.router.role_balance.clone(),
            )
            .with_cost(policy.cost.clone())
            .with_media_units(policy.media_units);
            if let Some(model) = &policy.cost_model {
                b = b.with_cost_model(model.clone());
            }
            b
        });
        Ok(Self {
            policy,
            planner,
            balancer,
        })
    }
    fn install(mut self, router: &mut Router<QosPolicy>) -> Result<(), String> {
        self.policy.inherit_service(router.policy_mut());
        if let Some(planner) = self.planner {
            router.tune_policy_with_resources(self.policy, planner)?;
        } else {
            router.tune_policy(self.policy);
        }
        if let Some(balancer) = self.balancer {
            router.set_replica_role_policy(balancer);
        }
        Ok(())
    }
    pub(super) fn build<D: Deployment>(
        self,
        cfg: &MasterConfig<D>,
    ) -> Result<Router<QosPolicy>, String> {
        let billing = Billing::open(
            D::NAMESPACE,
            &cfg.model.model_id,
            cfg.router.qos.physical,
            cfg.router.qos.billing.clone(),
        )
        .map_err(|e| format!("open cache history: {e}"))?;
        let mut router = Router::new(
            QosPolicy::default(),
            cfg.router.to_router_config(&cfg.management),
        )
        .with_node_assigner(D::assigner(cfg))
        .with_prefill_assembly(Some(cfg.router.prefill))
        .with_managed_worker_tuning(true)
        .with_usage_policy(billing);
        router.set_require_compiled_constraints(cfg.requires_compiled_constraints());
        self.install(&mut router)?;
        crate::management::install(cfg, &mut router);
        Ok(router)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Write {
    expected_revision: u64,
    changes: Option<Value>,
}

fn error(status: u16, message: impl ToString) -> Reply {
    (status, json!({"ok":false,"message":message.to_string()}))
}

struct Plan {
    routing: Option<Routing>,
    admission: LiveAdmission,
    input: Option<keel_preprocess::InputPolicy>,
    assigner: Option<Box<dyn keel_router::NodeAssigner>>,
    structure: bool,
    workers: Option<Vec<u8>>,
    overrides: BTreeMap<String, keel_router::wire::NodeTuning>,
    audit: Vec<(String, String, String)>,
    changed: Vec<String>,
}

impl<D: Deployment> Live<D> {
    pub(super) fn set_worker(&mut self, worker: Arc<ModelPreprocessor<D::Model>>) {
        let generation = D::generation_defaults(Some(worker.model()));
        let mut state = self.state.write();
        let mut settings = Settings::new(state.current.cfg.clone());
        settings.generation = generation;
        state.current = Arc::new(settings);
        state.startup = state.current.clone();
        self.worker = Some(worker);
    }
    pub(super) fn drain_timeout(&self) -> Duration {
        Duration::from_secs(
            self.state
                .read()
                .current
                .cfg
                .cluster
                .drain_timeout_secs
                .min(30),
        )
    }

    fn prepare(&self, old: &Settings<D>, next: &Settings<D>) -> Result<Plan, String> {
        let mut changed = Vec::new();
        let before = old.view()?;
        let after = next.view()?;
        diff(&before, &after, "", &mut changed);
        let audit = changed
            .iter()
            .filter_map(|path| {
                // Dynamic map keys and model-defined settings are private.
                if !matches!(
                    path.as_str(),
                    "router.min_gather_tokens"
                        | "router.min_frontier_branch_tokens"
                        | "router.queue_during_decode_recovery"
                        | "router.max_retries"
                        | "router.decode_queue_timeout_ms"
                        | "router.prefill_queue_timeout_ms"
                        | "polling.tick_ms"
                        | "cluster.drain_timeout_secs"
                        | "http.max_concurrent_requests"
                        | "gateway.chunk_fetch_timeout_ms"
                        | "gateway.media_fetch_timeout_ms"
                        | "gateway.media_url_text_fallback"
                        | "router.qos.prefill_share_barrier"
                        | "router.qos.rebalance.enabled"
                        | "router.qos.rebalance.cooldown_ms"
                        | "router.qos.rebalance.interval_ms"
                        | "router.qos.rebalance.min_prefill_replicas"
                        | "model.startup_timeout_secs"
                        | "input.max_context_length"
                ) {
                    return None;
                }
                let pointer = format!("/{}", path.replace('.', "/"));
                let value = |v: &Value| {
                    v.pointer(&pointer)
                        .filter(|v| v.is_number() || v.is_boolean() || v.is_null())
                        .map(Value::to_string)
                };
                Some((path.clone(), value(&before)?, value(&after)?))
            })
            .collect();
        let cfg = &next.cfg;
        cfg.validate_for(next.http.max_concurrent_requests)?;
        let validate_node = |node: &keel_router::wire::NodeTuning| -> Result<(), String> {
            node.validate()?;
            if let Some(beat) = node.heartbeat_ms
                && cfg.management.heartbeat_timeout_secs > 0
                && u64::from(beat) >= cfg.management.heartbeat_timeout_secs.saturating_mul(1000)
            {
                return Err("node heartbeat must be shorter than router heartbeat timeout".into());
            }
            Ok(())
        };
        validate_node(&next.node)?;
        let mut overrides = BTreeMap::new();
        for (name, patch) in &next.node_overrides {
            if name.is_empty() || !patch.is_object() {
                return Err("node_overrides requires node names mapped to objects".into());
            }
            let mut base = json!(next.node);
            merge(&mut base, patch, "")?;
            let node =
                serde_json::from_value(base).map_err(|e| format!("node_overrides.{name}: {e}"))?;
            validate_node(&node)?;
            overrides.insert(name.clone(), node);
        }
        HttpRuntime::validate(&next.http)?;
        if next.timeouts.router_ms == 0 || next.timeouts.preprocess_ms == 0 {
            return Err("gateway RPC timeouts must be positive".into());
        }
        let g = &cfg.gateway;
        if g.default_tier.trim().is_empty()
            || g.default_tier.trim() != g.default_tier
            || g.default_tier.len() > 128
        {
            return Err("invalid gateway.default_tier".into());
        }
        if next.input.extra_stop_ids.len() > 1024 || next.input.max_context_length == Some(0) {
            return Err("expected positive context cap and at most 1024 extra stop IDs".into());
        }
        let b = next.budget;
        if !(1..=60_000).contains(&next.tick_ms)
            || [
                b.incoming,
                b.outbound,
                b.prefill_admissions,
                b.decode_candidates,
            ]
            .contains(&0)
        {
            return Err("polling requires positive budgets and tick_ms in 1..=60000".into());
        }
        let r = &cfg.router;
        r.prefill.validate()?;
        r.validate_reclaim_window()?;
        if r.reclaim_interval_ms == 0 {
            return Err("invalid reclaim interval".into());
        }
        let prev = &old.cfg.router;
        let old_groups = &prev.qos.scheduling.groups;
        let groups = &r.qos.scheduling.groups;
        let structure = !groups
            .iter()
            .map(|g| &g.tier)
            .eq(old_groups.iter().map(|g| &g.tier));
        let routing = (prev.qos.scheduling != r.qos.scheduling
            || prev.cost != r.cost
            || prev.prefill != r.prefill
            || prev.role_balance != r.role_balance
            || prev.handoff_select_lead_steps != r.handoff_select_lead_steps
            || prev.handoff_transfer_lead_steps != r.handoff_transfer_lead_steps
            || (r.role_balance.enabled && old.cfg.gateway.default_tier != g.default_tier))
            .then(|| Routing::prepare(cfg))
            .transpose()?;
        let admission = LiveAdmission::new(
            &g.admission,
            next.http.max_concurrent_requests,
            stash_capacity(cfg),
        )?;
        let input_changed = old.input != next.input
            || old.generation != next.generation
            || old.cfg.gateway.media_max_bytes != g.media_max_bytes
            || old.cfg.gateway.media_max_images != g.media_max_images
            || old.cfg.gateway.media_url_text_fallback != g.media_url_text_fallback
            || old.cfg.gateway.media_fetch_timeout_ms != g.media_fetch_timeout_ms;
        let worker_settings = WorkerSettings {
            extra: g.into(),
            input: next.input.clone(),
            generation: next.generation.clone(),
        };
        let input = if let Some(worker) = &self.worker {
            worker_settings.validate_cache(worker)?;
            input_changed
                .then(|| worker_settings.policy::<D>(worker))
                .transpose()?
        } else {
            if input_changed && let Some(settings) = &next.generation {
                D::prepare_generation(None, settings.clone())?;
            }
            None
        };
        let workers = if input_changed
            || old.node_overrides != next.node_overrides
            || old.node != next.node
            || r.prefill != prev.prefill
            || r.qos.scheduling.prefill_share_barrier != prev.qos.scheduling.prefill_share_barrier
            || g.chunk_cache != old.cfg.gateway.chunk_cache
            || g.chunk_fetch_timeout_ms != old.cfg.gateway.chunk_fetch_timeout_ms
            || g.admission.preprocess != old.cfg.gateway.admission.preprocess
            || g.admission.media != old.cfg.gateway.admission.media
        {
            let bytes = serde_json::to_vec(&worker_settings).map_err(|e| e.to_string())?;
            if bytes.len() > 256 * 1024 {
                return Err("preprocessing settings exceed 256 KiB".into());
            }
            Some(bytes)
        } else {
            None
        };
        let assigner = changed
            .iter()
            .any(|p| {
                p.starts_with("roles.")
                    || p.starts_with("model.")
                    || p.starts_with("gateway.")
                    || p.starts_with("router.qos.rebalance.")
            })
            .then(|| Box::new(D::assigner(cfg)) as Box<dyn keel_router::NodeAssigner>);
        Ok(Plan {
            audit,
            routing,
            admission,
            input,
            assigner,
            structure,
            changed,
            workers,
            overrides,
        })
    }

    fn commit(
        &self,
        source: &mut RouterSource<QosPolicy>,
        expected: u64,
        plan: Plan,
        next: Arc<Settings<D>>,
        preview: bool,
    ) -> Result<Value, Reply> {
        let current = {
            let state = self.state.read();
            if state.revision != expected {
                return Err(error(409, "revision changed while validating"));
            }
            state.current.clone()
        };
        let cfg = &next.cfg;
        let router = source.inner_mut().router_mut();
        if let Some(planner) = plan.routing.as_ref().and_then(|r| r.planner.as_ref()) {
            router
                .validate_resource_policy(planner)
                .map_err(|e| error(409, e))?;
        }
        if plan.structure {
            let prior = &current.cfg.router.qos.scheduling.groups;
            let groups = &cfg.router.qos.scheduling.groups;
            if router.active_count() != 0
                || router.prefill_queue_len() != 0
                || router.decode_queue_len() != 0
            {
                return Err(error(409, "drain requests before changing the tier list"));
            }
            if !groups
                .iter()
                .map(|g| &g.tier)
                .take(prior.len())
                .eq(prior.iter().map(|g| &g.tier))
                && router.cluster().all_replicas().next().is_some()
            {
                return Err(error(
                    409,
                    "registered replicas require stable numeric tier IDs",
                ));
            }
        }
        if preview && current.cfg.router.qos.billing != cfg.router.qos.billing {
            router
                .usage_mut::<Billing>()
                .ok_or_else(|| error(409, "billing policy unavailable"))?
                .validate_tuning(cfg.router.qos.physical, &cfg.router.qos.billing)
                .map_err(|e| error(409, e))?;
        }
        if preview || plan.changed.is_empty() {
            return Ok(
                json!({"ok":true,"revision":expected,"applied":false,"changed":plan.changed}),
            );
        }
        let revision = expected
            .checked_add(1)
            .ok_or_else(|| error(409, "revision exhausted"))?;
        let mut plan = plan;
        let changed = std::mem::take(&mut plan.changed);
        let audit = std::mem::take(&mut plan.audit);
        let queued = self.install(source, &current, &next, plan, Some(revision))?;
        let mut state = self.state.write();
        state.previous = Some(current);
        state.current = next;
        state.revision = revision;
        drop(state);
        keel_observability::Event::new("admin", "config.applied")
            .audit()
            .num("revision", revision)
            .num("previous_revision", expected)
            .num(
                "redacted_count",
                changed.len().saturating_sub(audit.len()) as u64,
            )
            .num("change_count", changed.len() as u64)
            .emit();
        for (field, old, new) in audit {
            keel_observability::Event::new("admin", "config.change")
                .audit()
                .num("revision", revision)
                .text("field", &field)
                .text("before", &old)
                .text("after", &new)
                .emit();
        }
        Ok(
            json!({"ok":true,"revision":revision,"applied":true,"changed":changed,"replica_updates_queued":queued}),
        )
    }

    // The migration shadow restores the endpoint's own tuning revision and
    // acknowledgements. Only a new admin write publishes worker settings.
    fn install(
        &self,
        source: &mut RouterSource<QosPolicy>,
        current: &Settings<D>,
        next: &Settings<D>,
        plan: Plan,
        publish: Option<u64>,
    ) -> Result<usize, Reply> {
        let router = source.inner_mut().router_mut();
        let cfg = &next.cfg;
        let r = &cfg.router;
        if current.cfg.router.qos.billing != r.qos.billing {
            let billing = router
                .usage_mut::<Billing>()
                .ok_or_else(|| error(409, "billing policy unavailable"))?;
            billing
                .retune(r.qos.physical, r.qos.billing.clone())
                .map_err(|e| error(409, e))?;
        }
        if let Some(assigner) = plan.assigner {
            router.set_node_assigner(assigner);
        }
        router.tune_limits(r.to_router_config(&cfg.management));
        if current.cfg.management != cfg.management
            || current.cfg.roles.configured_nodes() != cfg.roles.configured_nodes()
        {
            crate::management::install(cfg, router);
        }
        if let Some(routing) = plan.routing {
            routing.install(router).map_err(|e| error(409, e))?;
        }
        let queued = if let (Some(revision), Some(workers)) = (publish, plan.workers) {
            source.inner_mut().tune_nodes(
                revision,
                next.node,
                plan.overrides,
                Some(r.prefill),
                workers,
            )
        } else {
            0
        };
        if plan.structure {
            self.delivery
                .register_tiers(r.qos.scheduling.groups.iter().map(|g| g.tier.as_str()));
        }
        let g = &cfg.gateway;
        if g.admission != current.cfg.gateway.admission
            || next.http.max_concurrent_requests != current.http.max_concurrent_requests
        {
            self.admission.install(plan.admission);
        }
        if next.timeouts != current.timeouts {
            *self.timeouts.write() = next.timeouts;
        }
        if let Some(http) = &self.http
            && next.http != current.http
        {
            http.install(next.http.clone())
                .expect("validated HTTP settings");
        }
        if let Some(worker) = &self.worker {
            if let Some(input) = plan.input {
                worker.set_input_policy(input);
            }
            if let Some(store) = worker.chunk_store()
                && (g.chunk_cache != current.cfg.gateway.chunk_cache
                    || g.chunk_fetch_timeout_ms != current.cfg.gateway.chunk_fetch_timeout_ms)
            {
                store
                    .retune(
                        Duration::from_millis(g.chunk_fetch_timeout_ms),
                        g.chunk_cache.min_remote_gather_bytes,
                        g.chunk_cache.remote_limits(),
                    )
                    .expect("validated arena quarantine");
            }
            if let Some(sync) = &self.sync {
                *sync.write() = g.chunk_cache.sync;
            }
        }
        if current.cfg.gateway.default_tier != g.default_tier {
            let mut tier = self.tier.write();
            *tier = TierId::new(g.default_tier.clone());
            for ready in &self.ready {
                ready.store(false, Ordering::Release);
            }
        }
        if current.budget != next.budget || current.tick_ms != next.tick_ms {
            source.tune_polling(next.budget, Duration::from_millis(next.tick_ms));
        }
        Ok(queued)
    }
}

impl<D: Deployment> Live<D> {
    /// Serialize each host command with scheduling. Once enqueued a command
    /// must have an unambiguous outcome before deciding whether to resume A.
    pub(super) fn migration_call<T: Send + 'static>(
        self: &Arc<Self>,
        op: impl FnOnce(&Self, &mut RouterSource<QosPolicy>) -> Result<T, String> + Send + 'static,
    ) -> Result<T, String> {
        self.migration_call_until(Instant::now() + Duration::from_secs(15), op)
    }

    /// Cancellation and execution race for one claim. After ownership
    /// passes to the router a timeout cannot prove the operation was skipped.
    pub(super) fn migration_call_until<T: Send + 'static>(
        self: &Arc<Self>,
        deadline: Instant,
        op: impl FnOnce(&Self, &mut RouterSource<QosPolicy>) -> Result<T, String> + Send + 'static,
    ) -> Result<T, String> {
        let (tx, rx) = std_mpsc::sync_channel(1);
        let live = self.clone();
        let claimed = Arc::new(AtomicBool::new(false));
        let owner = claimed.clone();
        self.handoff_tx
            .try_send(Box::new(move |source| {
                if owner.swap(true, Ordering::AcqRel) {
                    return;
                }
                let result = if Instant::now() >= deadline {
                    Err("router handoff expired before dispatch".into())
                } else {
                    op(&live, source)
                };
                let _ = tx.send(result);
            }))
            .map_err(|_| "router handoff mailbox unavailable")?;
        self.wake.wake_by_ref();
        match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            Ok(reply) => reply,
            Err(std_mpsc::RecvTimeoutError::Timeout) if !claimed.swap(true, Ordering::AcqRel) => {
                Err("router handoff expired before dispatch".into())
            }
            Err(_) => rx.recv().map_err(|_| "router handoff command lost")?,
        }
    }
}
