//! Process replacement keeps the Master-owned workspace and the replica's epoll FD.
//! The reactor continues polling peers while one worker loads weights and prepares graphs.

use std::os::fd::OwnedFd;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread::{self, JoinHandle};

use crate::component::{AuxBufferHandle, PlanCheck, ReplicaComponent, RoleBuffers};
use crate::planning::{AuxBufferAttach, BufferPurpose, SharedMapping, SpawnConfig};

use super::*;
use crate::kv_pool::RankAttachment;

fn terminal_open_failure(error: &OpenError) -> bool {
    matches!(error, OpenError::Remote(failure) if !failure.retryable)
}

/// Engine client detached from a failing [`Replica`] so `NodeMaster` can run
/// `shutdown_fenced(false)` on a background cold-rebuild thread without blocking the reactor.
pub struct DetachedEngineClient {
    client: EngineClient,
    result: Option<Result<(), String>>,
    unfenced: Arc<AtomicBool>,
}

impl DetachedEngineClient {
    pub fn shutdown_fenced(&mut self, drain: bool) -> Result<(), String> {
        if let Some(result) = &self.result {
            return result.clone();
        }
        let result = if self.client.supervised_config().is_some() {
            self.client.shutdown_fenced(drain)
        } else {
            self.client.shutdown(drain)
        }
        .map_err(|e| e.to_string());
        if result.is_ok() {
            self.unfenced.store(false, Ordering::Release);
        }
        self.result = Some(result.clone());
        result
    }
}

impl Drop for DetachedEngineClient {
    fn drop(&mut self) {
        let _ = self.shutdown_fenced(false);
    }
}

/// Complete replacement configuration for a target-template role-switch restart.
pub struct RoleRestartPlan {
    /// Resident contract of the replacement template, independent of the old session.
    pub profiles: Option<super::ProfileSettings>,
    /// Replacement slave command, arguments, environment, and client timeouts.
    pub spawn: SpawnConfig,
    /// Replacement batch policy (e.g. target role's `prefill_chunk` / `adaptive_spec_widths`).
    pub policy: Box<dyn BatchPolicy>,
    /// Full target set of role-scoped components in installation order.
    /// Session-scoped components and their buffers stay attached.
    pub components: Vec<Box<dyn ReplicaComponent>>,
}

struct PendingRoleUpdate {
    profiles: Option<super::ProfileSettings>,
    policy: Box<dyn BatchPolicy>,
    components: Vec<Box<dyn ReplicaComponent>>,
    buffers: Vec<(BufferId, hooks::AuxEntry)>,
}

struct PreparedBuffers<'a> {
    retained: &'a HashMap<BufferId, hooks::AuxEntry>,
    staged: Vec<(BufferId, hooks::AuxEntry)>,
}

impl RoleBuffers for PreparedBuffers<'_> {
    fn allocate(
        &mut self,
        purpose: BufferPurpose,
        byte_len: usize,
    ) -> Result<(BufferId, AuxBufferHandle), ComponentError> {
        let id = (1..)
            .map(BufferId)
            .find(|id| {
                !self.retained.contains_key(id) && !self.staged.iter().any(|entry| entry.0 == *id)
            })
            .ok_or_else(|| ComponentError::Host {
                reason: "auxiliary buffer ID space exhausted".into(),
            })?;
        let (mapping, fd) = SharedMapping::create(c"keel-aux-buffer", byte_len).map_err(|e| {
            ComponentError::Host {
                reason: format!("alloc {}: {e}", purpose.as_str()),
            }
        })?;
        let handle = AuxBufferHandle {
            mapping: Arc::new(mapping),
            fd: Arc::new(fd),
        };
        self.staged.push((
            id,
            hooks::AuxEntry {
                purpose,
                byte_len,
                fd: handle.fd.clone(),
                handle: Some(handle.clone()),
            },
        ));
        Ok((id, handle))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecoveryPolicy {
    /// Attempt budget including the first hot replacement.
    pub attempts: u8,
    pub initial_backoff: Duration,
    pub max_backoff: Duration,
    /// Maximum Tier-2 cold rebuild attempts after hot reattach is unavailable or exhausted.
    pub cold_rebuild_attempts: u8,
    /// Sliding-window circuit breaker failure limit (`0` disables breaker).
    pub circuit_breaker_max_failures: u32,
    /// Sliding-window duration for circuit breaker failure counting.
    pub circuit_breaker_window: Duration,
    /// Optional automatic single-probe retry after quarantine cooldown (skipped on hardware faults).
    pub quarantine_cooldown: Option<Duration>,
}

impl Default for RecoveryPolicy {
    fn default() -> Self {
        Self {
            attempts: 3,
            initial_backoff: Duration::from_millis(250),
            max_backoff: Duration::from_secs(5),
            cold_rebuild_attempts: 2,
            circuit_breaker_max_failures: 3,
            circuit_breaker_window: Duration::from_secs(600),
            quarantine_cooldown: None,
        }
    }
}

/// Returns `true` when `reason` indicates a CUDA memory/launch/OOM or step fault
/// that may have left preserved GPU KV memory inconsistent and must bypass
/// Tier-1 `HotReattach` in favor of Tier-2 `ColdRebuild`.
pub fn requires_cold_rebuild(reason: &str) -> bool {
    let lower = reason.to_ascii_lowercase();
    is_hardware_fault(&lower)
        || lower.contains("unconfirmed slot mutation")
        || lower.contains("cuda_error_illegal_address")
        || lower.contains("illegal memory access")
        || lower.contains("cuda_error_launch_failed")
        || lower.contains("unspecified launch failure")
        || lower.contains("cuda_error_misaligned_address")
        || lower.contains("misaligned address")
        || lower.contains("device-side assert")
        || lower.contains("cuda out of memory")
        || lower.contains("outofmemoryerror")
        || lower.contains("stepfault")
        || lower.contains("opfault")
}

/// Returns `true` when `reason` indicates an unrecoverable GPU/hardware fault
/// that must bypass automatic hot/cold retries and enter terminal quarantine.
pub fn is_hardware_fault(reason: &str) -> bool {
    let lower = reason.to_ascii_lowercase();
    lower.contains("cuda_error_ecc_uncorrectable")
        || lower.contains("cuda_error_no_device")
        || lower.contains("cuda_error_devices_unavailable")
        || lower.contains("uncorrectable ecc")
        || lower.contains("nvlink")
        || lower.contains("illegal instruction")
        || lower.contains("hardware_fault")
        || lower.contains("hardware fault")
        || has_xid_token(&lower)
}

fn has_xid_token(lower: &str) -> bool {
    for (idx, _) in lower.match_indices("xid") {
        let before_ok = idx == 0 || !lower.as_bytes()[idx - 1].is_ascii_alphanumeric();
        let after_idx = idx + 3;
        let after_ok =
            after_idx == lower.len() || !lower.as_bytes()[after_idx].is_ascii_alphanumeric();
        if before_ok && after_ok {
            return true;
        }
    }
    false
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum RecoveryStatus {
    #[default]
    Online,
    Fencing,
    Starting {
        attempt: u8,
    },
    /// No new work may use this replica until an operator resolves the failure.
    Quarantined(String),
}

enum Event {
    Fenced(mpsc::Sender<()>),
    Starting(u8),
    Ready(Box<EngineClient>),
    Failed(String),
}

struct Worker {
    events: Receiver<Event>,
    cancel: Arc<AtomicBool>,
    handle: JoinHandle<()>,
}

type Profile = dyn Fn(ExecMode, &mut SpawnConfig) + Send + Sync;

const LAYOUT_FENCE_RETRY_TIMEOUT: Duration = Duration::from_secs(5);
const LAYOUT_FENCE_POLL_INTERVAL: Duration = Duration::from_millis(10);

struct PendingFence {
    resume: mpsc::Sender<()>,
    deadline: Instant,
    next_poll: Instant,
}

#[derive(Default)]
pub(super) struct Recovery {
    pub(super) policy: RecoveryPolicy,
    profile: Option<Arc<Profile>>,
    status: RecoveryStatus,
    worker: Option<Worker>,
    // A missing client alone does not prove that its process group has exited.
    unfenced: Arc<AtomicBool>,
    cause: Option<Lost>,
    cause_reason: Option<String>,
    result: Option<Result<(), String>>,
    fenced: Vec<Arc<crate::RegionTopology>>,
    pending_fence: Option<PendingFence>,
    #[cfg(test)]
    fence_timeout_override: Option<Duration>,
    pending_role: Option<PendingRoleUpdate>,
    /// Repeated exits immediately after a successful Prepare consume the same budget.
    pub(super) failures_without_progress: u8,
}

impl Recovery {
    fn fence_retry_timeout(&self) -> Duration {
        #[cfg(test)]
        if let Some(d) = self.fence_timeout_override {
            return d;
        }
        LAYOUT_FENCE_RETRY_TIMEOUT
    }

    pub(super) fn next_deadline(&self) -> Option<Instant> {
        self.pending_fence.as_ref().map(|p| p.next_poll)
    }

    /// Until the owner consumes Fenced, the worker cannot spawn a replacement.
    /// Keep its process-exit proof outstanding without joining it on the reactor.
    fn quarantine_during_fence(&mut self, reason: &str) -> bool {
        if self.status != RecoveryStatus::Fencing || self.cause.is_none() {
            return false;
        }
        let Some(worker) = &self.worker else {
            return false;
        };
        self.pending_fence = None;
        worker.cancel.store(true, Ordering::Release);
        worker.handle.thread().unpark();
        self.cause = None;
        self.cause_reason = Some(reason.to_owned());
        self.status = RecoveryStatus::Quarantined(reason.to_owned());
        self.result = None;
        true
    }

    pub(super) fn in_progress(&self) -> bool {
        self.status != RecoveryStatus::Online
    }

    pub(super) fn stop(&mut self) {
        self.pending_fence = None;
        if let Some(worker) = self.worker.take() {
            worker.cancel.store(true, Ordering::Release);
            worker.handle.thread().unpark();
            let _ = worker.handle.join();
            for event in worker.events.try_iter() {
                if let Event::Ready(mut client) = event
                    && client.shutdown_fenced(false).is_ok()
                {
                    self.unfenced.store(false, Ordering::Release);
                }
            }
        }
        self.pending_role = None;
    }

    fn fail(&mut self, reason: String) {
        self.status = RecoveryStatus::Quarantined(reason.clone());
        self.result = Some(Err(reason));
        self.pending_fence = None;
        self.worker = None;
        self.pending_role = None;
    }
}

impl Drop for Recovery {
    fn drop(&mut self) {
        self.stop();
    }
}

struct Launch {
    layouts: Arc<Layouts>,
    cfg: SpawnConfig,
    caps: Capabilities,
    fabric: Arc<Fabric>,
    attachments: Vec<RankAttachment>,
    unfenced: Arc<AtomicBool>,
    aux: Vec<(AuxBufferAttach, Arc<OwnedFd>)>,
    policy: RecoveryPolicy,
    role_switch: bool,
    checks: Vec<PlanCheck>,
    zero_attempt_reason: Option<String>,
}

pub(crate) fn compatible(old: &Capabilities, new: &Capabilities) -> bool {
    old == new
}

/// Compatibility check for explicit P↔D role-switch process restarts (`restart: true`).
///
/// Enforces strict KV storage and cache-domain identity invariance so Master-owned
/// preserved GPU/host KV pools (`preserve_kv_v1`) remain 100% valid, while allowing
/// execution/role capabilities (`max_seqs`, `max_batch_tokens`, `max_queue_depth`,
/// `modes`, `buckets`, `features`, `extensions` other than handoff tag) to change.
pub fn compatible_for_role_switch(old: &Capabilities, new: &Capabilities) -> bool {
    old.protocol_version == new.protocol_version
        && old.model_id == new.model_id
        && old.cache_compat == new.cache_compat
        && old.page_tokens == new.page_tokens
        && old.vocab_size == new.vocab_size
        && old.kv_kinds == new.kv_kinds
        && old.handoff_tag() == new.handoff_tag()
}

impl Launch {
    fn attach(&self, client: &mut EngineClient) -> Result<(), String> {
        if self.caps.kv_kinds != client.offer().kv_kinds {
            return Err("incompatible KV geometry changed".into());
        }
        for check in &self.checks {
            check(&client.plan).map_err(|e| e.to_string())?;
        }
        KvPool::attach_regions(
            &self.attachments,
            &self.fabric,
            &self.layouts,
            client,
            &self.aux,
            self.role_switch,
        )
        .map_err(|e| e.to_string())?;
        let caps_ok = if self.role_switch {
            compatible_for_role_switch(&self.caps, client.capabilities())
        } else {
            compatible(&self.caps, client.capabilities())
        };
        if !caps_ok {
            return Err("incompatible replacement differs from prepared session".into());
        }
        Ok(())
    }

    fn run(
        self,
        mut old: EngineClient,
        drain: bool,
        cancel: Arc<AtomicBool>,
        send: impl Fn(Event) -> bool,
    ) {
        if let Err(error) = old.shutdown_fenced(drain) {
            send(Event::Failed(format!("cannot fence old slave: {error}")));
            return;
        }
        drop(old);
        self.unfenced.store(false, Ordering::Release);
        let (resume, gate) = mpsc::channel();
        if !send(Event::Fenced(resume)) {
            return;
        }
        // Only the reactor sees Fabric completion. Do not reattach a
        // replacement while a load into this replica is still in flight.
        loop {
            if cancel.load(Ordering::Acquire) {
                return;
            }
            match gate.recv_timeout(Duration::from_millis(50)) {
                Ok(()) => break,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => return,
            }
        }
        if self.policy.attempts == 0 {
            // Cold retirement can run as soon as the reactor sees Failed.
            drop(self.attachments);
            let reason = self.zero_attempt_reason.unwrap_or_else(|| {
                "workspace reattachment disabled or no remaining restart attempts".into()
            });
            send(Event::Failed(reason));
            return;
        }
        let Some(retained) = self.attachments.first() else {
            send(Event::Failed("empty retained workspace".into()));
            return;
        };
        let mut delay = self.policy.initial_backoff.min(self.policy.max_backoff);
        for attempt in 1..=self.policy.attempts {
            if attempt > 1 {
                thread::park_timeout(delay);
                delay = delay.saturating_mul(2).min(self.policy.max_backoff);
            }
            if cancel.load(Ordering::Acquire) || !send(Event::Starting(attempt)) {
                return;
            }
            if self.fabric.dma_unconfirmed()
                || self.layouts.access_lost()
                || self.attachments.iter().any(|a| a.region.is_quarantined())
            {
                send(Event::Failed("workspace fenced before reattachment".into()));
                return;
            }
            let error = match retained.spawn_replacement(self.cfg.clone(), &self.layouts) {
                Ok(mut client) => {
                    if cancel.load(Ordering::Acquire) {
                        let _ = client.shutdown_fenced(false);
                        return;
                    }
                    self.unfenced.store(true, Ordering::Release);
                    match self.attach(&mut client) {
                        Ok(()) => {
                            send(Event::Ready(Box::new(client)));
                            return;
                        }
                        Err(reason) => {
                            if let Err(e) = client.shutdown_fenced(false) {
                                send(Event::Failed(format!(
                                    "{reason}, cannot fence replacement: {e}"
                                )));
                                return;
                            }
                            self.unfenced.store(false, Ordering::Release);
                            reason
                        }
                    }
                }
                Err(e) if terminal_open_failure(&e) => {
                    if let OpenError::Remote(failure) = &e {
                        keel_observability::Event::new("engine", "engine.replacement_rejected")
                            .num("attempt", u64::from(attempt))
                            .num("code", u64::from(failure.code))
                            .text("error", &failure.detail)
                            .warn()
                            .emit();
                    }
                    send(Event::Failed(format!(
                        "replacement rejected on attempt {attempt}: {e}"
                    )));
                    return;
                }
                Err(e) => e.to_string(),
            };
            if is_hardware_fault(&error) {
                send(Event::Failed(error));
                return;
            }
            if attempt == self.policy.attempts {
                send(Event::Failed(format!(
                    "slave replacement failed after {attempt} attempts: {error}"
                )));
                return;
            }
        }
    }
}

impl Replica {
    pub fn recovery_status(&self) -> &RecoveryStatus {
        &self.recovery.status
    }

    pub fn recovery_policy(&self) -> RecoveryPolicy {
        self.recovery.policy
    }

    pub fn recovery_cause(&self) -> Option<&str> {
        self.recovery.cause_reason.as_deref()
    }

    /// A detached engine may still be using its mapped workspace until the
    /// supervisor confirms exit of its entire process group.
    pub fn engine_fence_pending(&self) -> bool {
        self.recovery.unfenced.load(Ordering::Acquire)
    }

    pub fn has_pending_loads(&self) -> bool {
        !self.pending_loads.is_empty() || !self.chunked_loads.is_empty()
    }

    pub fn cancel_pending_loads(&mut self) {
        self.abort_all_chunked_loads(true);
        let now = Instant::now();
        for load in &mut self.pending_loads {
            load.cancelled_at.get_or_insert(now);
            load.transport_ticket.cancel();
        }
    }

    pub fn poll_pending_loads_settled(&mut self) -> bool {
        if self
            .pending_loads
            .iter()
            .any(|load| load.transport_ticket.try_get().is_none())
        {
            return false;
        }
        self.pending_loads.clear();
        self.clear_settled_chunked_loads();
        true
    }

    /// Move retired KV bindings to the cold-rebuild worker for destruction.
    /// The worker must confirm [release](crate::RetiredWorkspace::try_release)
    /// before sampling memory for a new engine.
    pub fn take_retired_workspace(&mut self) -> Result<crate::RetiredWorkspace, ReplicaError> {
        if !self.external_managed
            || self.client.is_some()
            || self.recovery.worker.is_some()
            || self.recovery.unfenced.load(Ordering::Acquire)
            || !matches!(self.recovery.status, RecoveryStatus::Quarantined(_))
            || !self.pending_loads.is_empty()
            || !self.chunked_loads.is_empty()
            || self.kv_pool.expansion_pending()
            || !self.kv_pool.layout_regions().is_empty()
        {
            return Err(ReplicaError::Invalid(
                "workspace still published or engine fence unconfirmed",
            ));
        }
        Ok(self.kv_pool.take_retired_bindings())
    }

    /// Stops any in-flight hot recovery worker and detaches the old engine client
    /// (removing its wait descriptor from epoll) so `NodeMaster` can call
    /// `shutdown_fenced(false)` on a background cold-rebuild thread without blocking.
    pub fn detach_client_for_cold_rebuild(
        &mut self,
        reason: String,
    ) -> Option<DetachedEngineClient> {
        self.cancel_kv_expansion();
        self.recovery.stop();
        self.recovery.result = None;
        self.recovery.cause = None;
        self.recovery.cause_reason = Some(reason.clone());
        self.recovery.fenced.clear();
        self.recovery.status = RecoveryStatus::Quarantined(reason);
        self.profiles.pending = None;
        self.cancel_pending_loads();
        let client = self.client.take()?;
        // SAFETY: both descriptors are live.
        unsafe {
            libc::epoll_ctl(
                self.epoll.as_raw_fd(),
                libc::EPOLL_CTL_DEL,
                client.wait_fd().as_raw_fd(),
                std::ptr::null_mut(),
            );
        }
        self.recovery.unfenced.store(true, Ordering::Release);
        Some(DetachedEngineClient {
            client,
            result: None,
            unfenced: self.recovery.unfenced.clone(),
        })
    }

    /// Terminates any in-flight hot recovery and immediately marks this replica quarantined
    /// (e.g. when the NodeMaster sliding-window circuit breaker trips).
    pub fn abort_recovery_to_quarantine(&mut self, reason: String) {
        if self.client.is_none() && self.recovery.quarantine_during_fence(&reason) {
            self.cancel_pending_loads();
            return;
        }
        if let Some(mut old) = self.detach_client_for_cold_rebuild(reason) {
            let _ = old.shutdown_fenced(false);
        }
    }

    /// Explicitly initiates Tier-1 hot recovery for an operator `RECOVER_REPLICA` command.
    pub fn force_hot_recovery(&mut self, reason: String) -> Result<(), ReplicaError> {
        if !self.external_managed || !self.can_restart() {
            return Err(ReplicaError::Invalid("replica cannot hot-reattach"));
        }
        self.recovery.failures_without_progress = 0;
        self.cancel_pending_loads();
        self.start_replacement(Some(Lost { reason }), None, None)
    }

    pub fn set_recovery_policy(&mut self, policy: RecoveryPolicy) {
        self.recovery.policy = policy;
    }

    /// Apply model-specific settings to the next cold transition. An automatic
    /// recovery reuses the exact last successful command.
    pub fn set_restart_profile(
        &mut self,
        configure: impl Fn(ExecMode, &mut SpawnConfig) + Send + Sync + 'static,
    ) {
        self.recovery.profile = Some(Arc::new(configure));
    }

    pub fn can_restart(&self) -> bool {
        self.recovery.policy.attempts > 0
            && self.kv_pool.safe_to_rebind(&self.caps)
            && self
                .client
                .as_ref()
                .is_some_and(EngineClient::reattach_allowed)
    }

    pub fn quiescent(&self) -> bool {
        self.active.is_empty()
            && self.queued.is_empty()
            && self.in_flight.is_empty()
            && self.pending_loads.is_empty()
            && self.chunked_loads.is_empty()
            && self.profiles.pending.is_none()
            && !self.kv_pool.expansion_pending()
            && self.pending_slot_releases.is_empty()
            && self.constraint_async.is_idle()
            && !self.recovery.in_progress()
    }

    pub fn take_recovery_result(&mut self) -> Option<Result<(), String>> {
        self.recovery.result.take()
    }

    pub fn restart(&mut self, mode: ExecMode) -> Result<(), ReplicaError> {
        if !self.external_managed
            || !self.can_restart()
            || (self.recovery.profile.is_none() && !self.caps.supports_mode(mode))
        {
            return Err(ReplicaError::Invalid(
                "incompatible or unsupervised replica",
            ));
        }
        if !self.quiescent() || self.draining || self.dead.is_some() {
            return Err(ReplicaError::Draining);
        }
        self.start_replacement(None, Some(mode), None)
    }

    /// Restart the supervised slave process using a complete target-role plan
    /// (`SpawnConfig`, `BatchPolicy`, and role-scoped components) while preserving
    /// Master-owned KV regions (`preserve_kv_v1`).
    pub fn restart_with_plan(&mut self, plan: RoleRestartPlan) -> Result<(), ReplicaError> {
        if !self.external_managed || !self.can_restart() {
            return Err(ReplicaError::Invalid(
                "incompatible or unsupervised replica",
            ));
        }
        if !self.quiescent() || self.draining || self.dead.is_some() {
            return Err(ReplicaError::Draining);
        }
        self.start_replacement(None, None, Some(plan))
    }

    pub(super) fn auto_recovery_enabled(&self) -> bool {
        self.external_managed
            && self
                .client
                .as_ref()
                .is_some_and(|client| client.supervised_config().is_some())
            && !self.recovery.in_progress()
    }

    pub(super) fn begin_recovery(&mut self, cause: Option<Lost>) {
        let _ = self.start_replacement(cause, None, None);
    }

    fn start_replacement(
        &mut self,
        cause: Option<Lost>,
        mode: Option<ExecMode>,
        plan: Option<RoleRestartPlan>,
    ) -> Result<(), ReplicaError> {
        self.cancel_kv_expansion();
        // Allocate and validate role resources before detaching the live slave.
        let mut checks = Vec::new();
        let mut retire = HashSet::new();
        let mut names = HashSet::new();
        let mut interfaces = HashSet::new();
        for component in self.components.iter_mut() {
            if plan.is_some()
                && let Some(binding) = component.role_binding()
            {
                for &id in binding.buffer_ids() {
                    if !self.aux.contains_key(&id) || !retire.insert(id) {
                        return Err(ReplicaError::Invalid("invalid component buffer ownership"));
                    }
                }
                continue;
            }
            names.insert(component.name());
            interfaces.extend(crate::ComponentPorts::interfaces(component)?);
            checks.extend(component.plan_check());
        }
        let (override_cfg, pending_role) = if let Some(mut plan) = plan {
            let mut buffers = PreparedBuffers {
                retained: &self.aux,
                staged: Vec::new(),
            };
            for component in &mut plan.components {
                if !names.insert(component.name()) {
                    return Err(ComponentError::DuplicateName {
                        component: component.name(),
                    }
                    .into());
                }
                for interface in crate::ComponentPorts::interfaces(component.as_ref())? {
                    if !interfaces.insert(interface) {
                        return Err(ReplicaError::Invalid("duplicate target component port"));
                    }
                }
                checks.extend(component.plan_check());
                let binding = component.role_binding().ok_or(ReplicaError::Invalid(
                    "role restart requires role-scoped components",
                ))?;
                let start = buffers.staged.len();
                binding.prepare(&mut buffers)?;
                let allocated = &buffers.staged[start..];
                let ids = binding.buffer_ids();
                if allocated.len() != ids.len() || !allocated.iter().all(|(id, _)| ids.contains(id))
                {
                    return Err(ReplicaError::Invalid("invalid target component buffers"));
                }
            }
            (
                Some(plan.spawn),
                Some(PendingRoleUpdate {
                    profiles: plan.profiles,
                    policy: plan.policy,
                    components: plan.components,
                    buffers: buffers.staged,
                }),
            )
        } else {
            (None, None)
        };

        let old = self.client.take().expect("supervised slave");
        let cfg = match override_cfg {
            Some(cfg) => cfg,
            None => {
                let mut cfg = old.supervised_config().expect("supervised command").clone();
                if let (Some(mode), Some(profile)) = (mode, self.recovery.profile.as_ref()) {
                    profile(mode, &mut cfg);
                }
                cfg
            }
        };
        // SAFETY: both descriptors are live. Keep the outer epoll registered at Node.
        unsafe {
            libc::epoll_ctl(
                self.epoll.as_raw_fd(),
                libc::EPOLL_CTL_DEL,
                old.wait_fd().as_raw_fd(),
                std::ptr::null_mut(),
            );
        }
        let mut aux: Vec<(AuxBufferAttach, Arc<OwnedFd>)> = old
            .pinned
            .values()
            .filter(|(meta, _)| !retire.contains(&meta.buffer_id))
            .cloned()
            .collect();
        for (buf_id, entry) in pending_role.iter().flat_map(|role| &role.buffers) {
            aux.push((
                AuxBufferAttach {
                    buffer_id: *buf_id,
                    generation: 1,
                    purpose: entry.purpose.clone(),
                    byte_len: entry.byte_len as u64,
                    access: keel_engine_protocol::AccessRights::READ_ONLY,
                },
                entry.fd.clone(),
            ));
        }
        aux.sort_by_key(|(meta, _)| meta.buffer_id);
        let mut policy = self.recovery.policy;
        let mut zero_attempt_reason = None;
        if let Some(lost) = cause.as_ref()
            && is_hardware_fault(&lost.reason)
        {
            policy.attempts = 0;
            zero_attempt_reason = Some(lost.reason.clone());
        } else if cause.is_some() && self.kv_pool.using_prepare_reserve() {
            // Hot recovery must preserve every published slot. Fence the
            // engine and let cold retirement reclaim the extension first.
            policy.attempts = 0;
            zero_attempt_reason = Some("expanded KV occupies engine prepare reserve".into());
        } else if !old.reattach_allowed()
            || self.draining
            || !self.kv_pool.safe_to_rebind(&self.caps)
        {
            policy.attempts = 0;
            let detail = if let Some(lost) = cause.as_ref() {
                format!("workspace not safe to rebind: {}", lost.reason)
            } else {
                "workspace reattachment disabled or unsafe to rebind".into()
            };
            zero_attempt_reason = Some(detail);
        }
        if cause.is_some() {
            policy.attempts = policy
                .attempts
                .saturating_sub(self.recovery.failures_without_progress);
            self.recovery.failures_without_progress =
                self.recovery.failures_without_progress.saturating_add(1);
        }
        self.recovery.unfenced.store(true, Ordering::Release);
        let launch = Launch {
            layouts: self.layouts.clone(),
            unfenced: self.recovery.unfenced.clone(),
            cfg,
            // Launch compares negotiated engine facts. The host adapter
            // projects its own requirements after the new session is bound.
            caps: old.capabilities().clone(),
            fabric: self.fabric.clone(),
            attachments: self.kv_pool.attachments(),
            aux,
            policy,
            role_switch: cause.is_none(),
            checks,
            zero_attempt_reason,
        };
        let (tx, events) = mpsc::channel();
        let notify = self.cache_notify.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let stop = cancel.clone();
        let drain = cause.is_none();
        self.recovery.status = RecoveryStatus::Fencing;
        self.recovery.cause_reason = cause.as_ref().map(|c| c.reason.clone());
        self.recovery.cause = cause;
        self.recovery.result = None;
        self.recovery.pending_role = pending_role;
        let spawn = thread::Builder::new()
            .name("keel-slave-restart".into())
            .spawn(move || {
                keel_engine_protocol::client::with_startup_cancel(stop.clone(), || {
                    launch.run(old, drain, stop, |ev| {
                        let sent = tx.send(ev).is_ok();
                        notify.notify();
                        sent
                    });
                });
            });
        match spawn {
            Ok(handle) => {
                self.recovery.worker = Some(Worker {
                    handle,
                    events,
                    cancel,
                })
            }
            Err(e) => self.fail_recovery(e.to_string()),
        }
        Ok(())
    }

    /// Attempts to finish a parked `Event::Fenced` by fencing published layouts.
    /// Returns `true` when resolved (fenced or terminally failed) and `false`
    /// while waiting for in-flight `KvMover` transfers to drop their topology
    /// references before the bounded retry deadline expires.
    fn try_complete_pending_fence(&mut self) -> bool {
        let Some(pending) = self.recovery.pending_fence.take() else {
            return true;
        };
        let ids = if self.global_region_ids.is_empty() {
            self.kv_pool.region_ids()
        } else {
            self.global_region_ids.clone()
        };
        if !self.kv_pool.binding_fenced() {
            match self.layouts.fence(&ids) {
                Ok(items) => self.recovery.fenced = items,
                Err(crate::layout::FenceError::Busy(region_id)) => {
                    let now = Instant::now();
                    if now < pending.deadline {
                        self.recovery.pending_fence = Some(PendingFence {
                            resume: pending.resume,
                            deadline: pending.deadline,
                            next_poll: (now + LAYOUT_FENCE_POLL_INTERVAL).min(pending.deadline),
                        });
                        return false;
                    }
                    if let Some(reason) = self.recovery.cause.take() {
                        self.finalize_death(reason, true);
                    }
                    let msg = self
                        .recovery
                        .cause_reason
                        .clone()
                        .filter(|r| is_hardware_fault(r))
                        .unwrap_or_else(|| {
                            format!(
                                "cannot prove transport quiescence: cache region {region_id:?} still referenced after {:?}",
                                self.recovery.fence_retry_timeout()
                            )
                        });
                    self.fail_recovery(msg);
                    return true;
                }
                Err(crate::layout::FenceError::Fatal(error)) => {
                    if let Some(reason) = self.recovery.cause.take() {
                        self.finalize_death(reason, true);
                    }
                    let msg = self
                        .recovery
                        .cause_reason
                        .clone()
                        .filter(|r| is_hardware_fault(r))
                        .unwrap_or_else(|| format!("cannot prove transport quiescence: {error}"));
                    self.fail_recovery(msg);
                    return true;
                }
            }
        }
        if let Some(reason) = self.recovery.cause.take() {
            self.finalize_death(reason, true);
        } else {
            self.components_slave_reset();
        }
        let _ = pending.resume.send(());
        true
    }

    pub(super) fn poll_recovery(&mut self) {
        if matches!(self.recovery.status, RecoveryStatus::Quarantined(_)) {
            // The cancelled worker owns the old process and mappings until exit.
            // Never acknowledge its Fenced event or admit a replacement.
            if self
                .recovery
                .worker
                .as_ref()
                .is_some_and(|w| w.handle.is_finished())
            {
                self.recovery.stop();
            }
            return;
        }
        // A dead slave cannot acknowledge Fabric copies. Keep all external
        // leases fenced until our own transport has stopped writing them.
        if self
            .pending_loads
            .iter()
            .any(|load| load.transport_ticket.try_get().is_none())
        {
            return;
        }
        if self.recovery.pending_fence.is_some()
            && (!self.try_complete_pending_fence()
                || matches!(self.recovery.status, RecoveryStatus::Quarantined(_)))
        {
            return;
        }
        loop {
            let Some(worker) = &self.recovery.worker else {
                return;
            };
            match worker.events.try_recv() {
                Ok(Event::Fenced(resume)) => {
                    self.pending_loads.clear();
                    self.clear_settled_chunked_loads();
                    let now = Instant::now();
                    self.recovery.pending_fence = Some(PendingFence {
                        resume,
                        deadline: now + self.recovery.fence_retry_timeout(),
                        next_poll: now,
                    });
                    if !self.try_complete_pending_fence()
                        || matches!(self.recovery.status, RecoveryStatus::Quarantined(_))
                    {
                        return;
                    }
                }
                Ok(Event::Starting(attempt)) => {
                    keel_observability::count("keel_engine_restarts_total", 1);
                    keel_observability::Event::new("engine", "engine.restarting")
                        .num("attempt", attempt.into())
                        .emit();
                    self.recovery.status = RecoveryStatus::Starting { attempt };
                }
                Ok(Event::Ready(client)) => {
                    self.recovery.worker = None;
                    self.client = Some(*client);
                    if let Err(error) = self.install_replacement() {
                        let mut reason = error.to_string();
                        if let Some(mut client) = self.client.take() {
                            match client.shutdown_fenced(false) {
                                Ok(()) => self.recovery.unfenced.store(false, Ordering::Release),
                                Err(e) => {
                                    reason.push_str(&format!(", cannot fence replacement: {e}"))
                                }
                            }
                        }
                        self.fail_recovery(reason);
                    } else {
                        self.recovery.unfenced.store(false, Ordering::Release);
                        self.recovery.status = RecoveryStatus::Online;
                        self.recovery.result = Some(Ok(()));
                    }
                    return;
                }
                Ok(Event::Failed(reason)) => {
                    if let Some(cause) = self.recovery.cause.take() {
                        self.finalize_death(cause, true);
                    }
                    self.fail_recovery(reason);
                    return;
                }
                Err(TryRecvError::Empty) => return,
                Err(TryRecvError::Disconnected) => {
                    if let Some(cause) = self.recovery.cause.take() {
                        self.finalize_death(cause, true);
                    }
                    self.fail_recovery("slave restart worker exited unexpectedly".into());
                    return;
                }
            }
        }
    }

    fn fail_recovery(&mut self, reason: String) {
        self.discard_role_components();
        self.aux.clear();
        self.recovery.fail(reason);
    }

    fn discard_role_components(&mut self) {
        let retiring = self
            .components
            .iter_mut()
            .filter_map(|component| {
                component.role_binding()?;
                Some(component.name())
            })
            .collect::<Vec<_>>();
        // These descriptors refer to the fenced process. Do not send detach
        // requests to the newly bound engine.
        let client = self.client.take();
        for name in retiring.into_iter().rev() {
            if let Some(mut component) = self.components.remove(name) {
                for fd in component.fds() {
                    // SAFETY: the component still owns its registered descriptors.
                    unsafe {
                        libc::epoll_ctl(
                            self.epoll.as_raw_fd(),
                            libc::EPOLL_CTL_DEL,
                            fd,
                            std::ptr::null_mut(),
                        );
                    }
                }
                if let Some(binding) = component.role_binding() {
                    for id in binding.buffer_ids() {
                        self.aux.remove(id);
                    }
                }
                component.shutdown(false);
                component.detach(self);
            }
        }
        self.client = client;
    }

    fn install_replacement(&mut self) -> Result<(), ReplicaError> {
        self.client
            .as_mut()
            .expect("replacement ready")
            .restore_result_bindings(&self.result_bindings)?;
        let client = self.client.as_ref().expect("replacement ready");
        let new_caps = self.replacement_capabilities(client)?;
        if self.recovery.pending_role.is_none() && new_caps.replay != self.caps.replay {
            return Err(ReplicaError::Invalid(
                "replay requirements changed during reattachment",
            ));
        }
        if !self.kv_pool.safe_to_rebind(&new_caps) {
            return Err(ReplicaError::Invalid(
                "workspace lost DMA or device identity guarantee",
            ));
        }
        if let Some(pending) = &self.recovery.pending_role
            && (!pending
                .policy
                .valid_spec_schedule(new_caps.max_batch_tokens)
                || new_caps
                    .check_spec_width(pending.policy.spec_width_hint())
                    .is_err())
        {
            return Err(ReplicaError::Invalid(
                "replacement batch policy incompatible with restarted capabilities",
            ));
        }
        let mut ev = libc::epoll_event {
            events: libc::EPOLLIN as u32,
            u64: 1,
        };
        // SAFETY: add the new live completion descriptor to the stable replica epoll.
        if unsafe {
            libc::epoll_ctl(
                self.epoll.as_raw_fd(),
                libc::EPOLL_CTL_ADD,
                client.wait_fd().as_raw_fd(),
                &mut ev,
            )
        } != 0
        {
            return Err(ReplicaError::Wake(io::Error::last_os_error()));
        }
        let pending_role = self.recovery.pending_role.take();
        let replacements = if let Some(mut pending) = pending_role {
            self.profiles = Default::default();
            self.profiles.settings = pending.profiles;
            self.discard_role_components();
            self.aux.extend(pending.buffers);
            if let Some(mut limits) = pending.policy.runtime_limits() {
                limits.lookahead &= new_caps.has_feature("lookahead_decode");
                pending.policy.apply_runtime_limits(limits);
            }
            if let Some(adapter) = &self.replay {
                pending
                    .policy
                    .set_draft_block_rows(adapter.draft_block_rows());
            }
            pending
                .policy
                .set_prefill_share_barrier(self.prefill_share_barrier);
            self.policy = pending.policy;
            pending.components
        } else {
            Vec::new()
        };
        self.sched_metrics.prefill_timing = Default::default();
        self.profiles.restore =
            self.profiles.registration.take().is_some() || self.profiles.settings.is_some();
        self.profiles.identity = None;
        self.caps = new_caps;
        let client = self.client.as_ref().expect("replacement ready");
        self.components.validate_schemas(client.extensions())?;
        self.components.validate(&self.caps)?;
        self.free_slots = (0..self.caps.max_seqs).collect();
        self.step_tpot_us = 0;
        self.dead = None;
        self.reattach_components()?;
        for component in replacements {
            self.install_component(component, false)?;
        }
        // Until every component has attached successfully, no transfer may
        // use the retained workspace or observe the new execution plan.
        if self.kv_pool.binding_fenced() {
            return Err(ReplicaError::Invalid("workspace fenced during replacement"));
        }
        self.layouts.reopen(&self.recovery.fenced)?;
        self.recovery.fenced.clear();
        self.kv_pool
            .commit_rebind(self.client.as_ref().expect("replacement ready"));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DefaultPolicy, Domain, KvPoolSpec, LocalCache, MediaComponent, Output};
    use keel_engine_mock::{MockConfig, mock_binary_path};
    use keel_engine_protocol::{StepBucket, VISION_BATCH_V1};
    use keel_render::FinishReason;
    use keel_transport::{Fabric, FabricConfig};
    use parking_lot::Mutex;

    #[derive(Default)]
    struct CollectOutput {
        tokens: Mutex<Vec<u32>>,
    }

    impl Output for CollectOutput {
        fn append(&self, _epoch: u32, tokens: &[u32]) -> bool {
            self.tokens.lock().extend_from_slice(tokens);
            true
        }
        fn finish(&self, _epoch: u32, _reason: FinishReason) -> bool {
            true
        }
    }

    #[test]
    fn compatible_for_role_switch_enforces_kv_invariance_and_allows_role_caps() {
        let base = MockConfig {
            max_seqs: 16,
            max_batch_tokens: 256,
            max_queue_depth: 2,
            ..Default::default()
        }
        .capabilities();

        // Legitimate P <-> D role capability differences must be allowed.
        let mut role_changed = base.clone();
        role_changed.max_seqs = 32;
        role_changed.max_batch_tokens = 1024;
        role_changed.max_queue_depth = 4;
        role_changed.modes = vec![ExecMode::Decode, ExecMode::SpecDraft, ExecMode::SpecVerify];
        role_changed.features.push(VISION_BATCH_V1.into());
        role_changed.buckets.push(StepBucket {
            mode: ExecMode::Prefill,
            rows: vec![64, 256],
            contexts: vec![4096],
        });
        role_changed.extensions["adaptive_spec_widths"] = serde_json::json!([[16, 3], [32, 1]]);
        role_changed.extensions["max_spec_tokens"] = serde_json::json!(3);
        assert!(!compatible(&base, &role_changed));
        assert!(compatible_for_role_switch(&base, &role_changed));

        // Any KV geometry or cache-domain identity change must be rejected.
        let mut bad_page = base.clone();
        bad_page.page_tokens *= 2;
        assert!(!compatible_for_role_switch(&base, &bad_page));

        let mut bad_compat = base.clone();
        bad_compat.cache_compat = format!("{:032x}", 0xdead_beefu128);
        assert!(!compatible_for_role_switch(&base, &bad_compat));

        let mut bad_model = base.clone();
        bad_model.model_id = "other-model".into();
        assert!(!compatible_for_role_switch(&base, &bad_model));

        let mut bad_vocab = base.clone();
        bad_vocab.vocab_size += 1;
        assert!(!compatible_for_role_switch(&base, &bad_vocab));

        let mut bad_proto = base.clone();
        bad_proto.protocol_version += 1;
        assert!(!compatible_for_role_switch(&base, &bad_proto));

        let mut bad_kv_kinds = base.clone();
        bad_kv_kinds.kv_kinds[0].ranks[0].slot_bytes *= 2;
        assert!(!compatible_for_role_switch(&base, &bad_kv_kinds));

        let mut bad_handoff = base.clone();
        bad_handoff.extensions["handoff"] = serde_json::json!("000000000000000000000000feedface");
        assert!(!compatible_for_role_switch(&base, &bad_handoff));
    }

    #[test]
    fn breaker_cancels_pending_launch_without_waiting_for_the_old_process() {
        let mut recovery = Recovery::default();
        recovery.status = RecoveryStatus::Fencing;
        recovery.cause = Some(Lost {
            reason: "disconnect".into(),
        });
        let pending = recovery.unfenced.clone();
        pending.store(true, Ordering::Release);
        let (tx, events) = mpsc::channel();
        let (release, gate) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let stopped = cancel.clone();
        let handle = thread::spawn(move || {
            gate.recv_timeout(Duration::from_secs(5)).unwrap();
            assert!(stopped.load(Ordering::Acquire));
            pending.store(false, Ordering::Release);
            let (resume, _) = mpsc::channel();
            assert!(tx.send(Event::Fenced(resume)).is_ok());
        });
        recovery.worker = Some(Worker {
            events,
            cancel,
            handle,
        });
        assert!(recovery.quarantine_during_fence("breaker"));
        assert!(recovery.unfenced.load(Ordering::Acquire));
        assert_eq!(
            recovery.status,
            RecoveryStatus::Quarantined("breaker".into())
        );
        release.send(()).unwrap();
        recovery.stop();
        assert!(!recovery.unfenced.load(Ordering::Acquire));
        assert!(recovery.result.is_none());
    }

    #[test]
    fn stopping_recovery_interrupts_a_replacement_waiting_for_hello() {
        use std::os::unix::fs::DirBuilderExt;

        let mut client =
            EngineClient::spawn_supervised(SpawnConfig::new(mock_binary_path())).unwrap();
        let fabric = Fabric::new(FabricConfig::default()).unwrap();
        let layouts = Arc::new(Layouts::default());
        let cache = Arc::new(LocalCache::new(Domain::of(client.capabilities())));
        let pool = KvPool::alloc_and_attach(
            &fabric,
            cache.as_ref(),
            &layouts,
            &mut client,
            &KvPoolSpec::default(),
        )
        .unwrap();
        let regions = pool.region_ids();
        let mut replica = Replica::open(
            client,
            pool,
            cache,
            fabric,
            layouts,
            Box::new(DefaultPolicy::default()),
            ReplicaConfig::default(),
        )
        .unwrap();
        replica.rebind_global_regions(regions);

        // The child keeps the inherited control socket open without replying.
        // Wait for its own readiness signal before testing interruption.
        let dir = std::env::temp_dir().join(format!("keel-recovery-{}", std::process::id()));
        std::fs::DirBuilder::new().mode(0o700).create(&dir).unwrap();
        let marker = dir.join("ready");
        let mut spawn = SpawnConfig::new("/bin/sh");
        spawn.args = vec![
            "-c".into(),
            "echo $$ > \"$1\"; exec sleep 15".into(),
            "keel-recovery".into(),
            marker.display().to_string(),
        ];
        replica
            .restart_with_plan(RoleRestartPlan {
                profiles: None,
                spawn,
                policy: Box::new(DefaultPolicy::default()),
                components: Vec::new(),
            })
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        let pid = loop {
            replica.poll();
            if let Ok(text) = std::fs::read_to_string(&marker)
                && let Some(line) = text.strip_suffix('\n')
                && let Ok(pid) = line.parse::<u32>()
            {
                break pid;
            }
            assert!(Instant::now() < deadline, "replacement did not start");
            thread::sleep(Duration::from_millis(5));
        };
        let start = Instant::now();
        replica.shutdown(false);
        let elapsed = start.elapsed();
        std::fs::remove_file(marker).unwrap();
        std::fs::remove_dir(dir).unwrap();
        assert!(!std::path::Path::new(&format!("/proc/{pid}")).exists());
        assert!(
            elapsed < Duration::from_secs(5),
            "shutdown blocked for {elapsed:?}"
        );
    }

    #[test]
    fn restart_with_plan_updates_capabilities_policy_media_and_preserves_kv() {
        let prefill_cfg = MockConfig {
            model_id: "pd-restart-unit".into(),
            page_tokens: 4,
            vocab_size: 128,
            max_seqs: 4,
            max_batch_tokens: 128,
            max_queue_depth: 2,
            has_boundary: false,
            has_handoff: true,
            support_spec: false,
            modes: Some(vec![
                ExecMode::Prefill,
                ExecMode::ChunkedPrefill,
                ExecMode::Decode,
            ]),
            disable_vision: false,
            ..Default::default()
        };
        let decode_cfg = MockConfig {
            max_seqs: 8,
            max_batch_tokens: 256,
            max_queue_depth: 2,
            support_spec: true,
            modes: Some(vec![
                ExecMode::Decode,
                ExecMode::SpecDraft,
                ExecMode::SpecVerify,
            ]),
            disable_vision: true,
            ..prefill_cfg.clone()
        };

        let make_spawn = |cfg: &MockConfig| {
            let mut spawn = SpawnConfig::new(mock_binary_path());
            spawn.args = vec!["--config-json".into(), serde_json::to_string(cfg).unwrap()];
            spawn
        };

        let mut client = EngineClient::spawn_supervised(make_spawn(&prefill_cfg)).unwrap();
        let old_pid = client.child_id().expect("supervised pid");
        let fabric = Fabric::new(FabricConfig::default()).unwrap();
        let layouts = Arc::new(Layouts::default());
        let cache = Arc::new(LocalCache::new(Domain::of(client.capabilities())));
        let kv_pool = KvPool::alloc_and_attach(
            &fabric,
            cache.as_ref(),
            &layouts,
            &mut client,
            &KvPoolSpec {
                every_page_slots: 16,
                boundary_slots: 0,
                handoff_slots: 4,
                ..Default::default()
            },
        )
        .unwrap();
        let region_ids = kv_pool.region_ids();
        let mut replica = Replica::builder(
            client,
            kv_pool,
            cache,
            fabric,
            layouts,
            Box::new(DefaultPolicy {
                prefill_chunk: 64,
                ..Default::default()
            }),
            ReplicaConfig::default(),
        )
        .component(MediaComponent::new(1 << 20))
        .build()
        .unwrap();
        let replay = keel_engine_protocol::ReplayRequirements {
            alignment: 3,
            residual_mask: 0x30,
            ..Default::default()
        };
        replica.set_replay_adapter(replay.clone()).unwrap();
        replica.rebind_global_regions(region_ids);
        assert!(replica.can_restart());
        assert!(replica.component_mut::<MediaComponent>().is_some());
        assert!(
            replica
                .registration_capabilities()
                .has_feature(VISION_BATCH_V1)
        );
        assert_eq!(replica.capabilities().max_seqs, 4);
        assert_eq!(replica.free_seq_slots(), 4);

        // Write a deterministic sentinel pattern into the Master-owned KV pool memory
        // (simulating populated KV pages) and verify it survives both restarts untouched.
        let kv_attachments = replica.kv_pool().attachments();
        let sentinel: Vec<u8> = (0..kv_attachments[0].region.len() as usize)
            .map(|i| ((i * 31 + 7) & 0xff) as u8)
            .collect();
        // SAFETY: replica is quiescent, no active engine steps or Fabric transfers.
        unsafe {
            std::ptr::copy_nonoverlapping(
                sentinel.as_ptr(),
                kv_attachments[0].region.host_ptr().unwrap(),
                sentinel.len(),
            );
        }

        assert!(
            replica
                .restart_with_plan(RoleRestartPlan {
                    profiles: None,
                    spawn: make_spawn(&decode_cfg),
                    policy: Box::new(DefaultPolicy::default()),
                    components: vec![
                        Box::new(MediaComponent::new(1 << 20)),
                        Box::new(MediaComponent::new(1 << 20)),
                    ],
                })
                .is_err()
        );
        assert_eq!(
            replica.engine_client_mut().unwrap().child_id(),
            Some(old_pid)
        );
        assert_eq!(replica.aux.len(), 1);

        // Switch 1: P (max_seqs=4, vision=true) -> D (max_seqs=8, vision=false, adaptive spec widths).
        replica
            .restart_with_plan(RoleRestartPlan {
                profiles: None,
                spawn: make_spawn(&decode_cfg),
                policy: Box::new(DefaultPolicy {
                    prefill_chunk: 0,
                    adaptive_spec_widths: vec![(4, 3), (8, 1)],
                    ..Default::default()
                }),
                components: Vec::new(),
            })
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            replica.poll();
            if let Some(res) = replica.take_recovery_result() {
                res.expect("P -> D restart must succeed");
                break;
            }
            assert!(Instant::now() < deadline, "P -> D restart timed out");
            std::thread::sleep(Duration::from_millis(5));
        }

        let mid_pid = replica.engine_client_mut().unwrap().child_id().unwrap();
        assert_ne!(mid_pid, old_pid);
        assert!(replica.can_restart());
        assert_eq!(replica.capabilities().max_seqs, 8);
        assert_eq!(replica.capabilities().max_batch_tokens, 256);
        assert_eq!(replica.free_seq_slots(), 8);
        assert!(replica.component_mut::<MediaComponent>().is_none());
        let mid_reg_caps = replica.registration_capabilities();
        assert!(!mid_reg_caps.has_feature(VISION_BATCH_V1));
        assert!(mid_reg_caps.has_feature("supervised_restart_v1"));
        assert_eq!(
            mid_reg_caps.extensions["adaptive_spec_widths"],
            serde_json::json!([[4, 3], [8, 1]])
        );
        assert!(replica.aux.is_empty());
        replica.begin_recovery(Some(Lost {
            reason: "decode slave lost".into(),
        }));
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            replica.poll();
            if let Some(res) = replica.take_recovery_result() {
                res.expect("automatic recovery must use the current decode plan");
                break;
            }
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_ne!(
            replica.engine_client_mut().unwrap().child_id(),
            Some(mid_pid)
        );
        assert_eq!(replica.free_seq_slots(), 8);
        assert!(replica.aux.is_empty());
        // Verify preserved KV memory bytes are 100% intact.
        let after_p2d = unsafe {
            std::slice::from_raw_parts(kv_attachments[0].region.host_ptr().unwrap(), sentinel.len())
        };
        assert_eq!(after_p2d, sentinel.as_slice());

        // Switch 2: D (max_seqs=8, vision=false) -> P (max_seqs=4, vision=true).
        replica
            .restart_with_plan(RoleRestartPlan {
                profiles: None,
                spawn: make_spawn(&prefill_cfg),
                policy: Box::new(DefaultPolicy {
                    prefill_chunk: 64,
                    ..Default::default()
                }),
                components: vec![Box::new(MediaComponent::new(1 << 20))],
            })
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            replica.poll();
            if let Some(res) = replica.take_recovery_result() {
                res.expect("D -> P restart must succeed");
                break;
            }
            assert!(Instant::now() < deadline, "D -> P restart timed out");
            std::thread::sleep(Duration::from_millis(5));
        }

        let final_pid = replica.engine_client_mut().unwrap().child_id().unwrap();
        assert_ne!(final_pid, mid_pid);
        assert!(replica.can_restart());
        assert_eq!(replica.capabilities().max_seqs, 4);
        assert_eq!(replica.free_seq_slots(), 4);
        assert!(replica.component_mut::<MediaComponent>().is_some());
        let final_reg_caps = replica.registration_capabilities();
        assert!(final_reg_caps.has_feature(VISION_BATCH_V1));
        assert!(
            final_reg_caps
                .extensions
                .get("adaptive_spec_widths")
                .is_none()
        );
        let after_d2p = unsafe {
            std::slice::from_raw_parts(kv_attachments[0].region.host_ptr().unwrap(), sentinel.len())
        };
        assert_eq!(after_d2p, sentinel.as_slice());
        assert_eq!(final_reg_caps.replay.as_ref(), Some(&replay));
        replica.force_hot_recovery("rebind".into()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            replica.poll();
            if let Some(result) = replica.take_recovery_result() {
                result.expect("reattach with host replay requirements");
                break;
            }
            assert!(Instant::now() < deadline, "reattach timed out");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(replica.registration_capabilities().replay, Some(replay));

        // Execute a real request on the restarted replica to confirm live IPC works cleanly.
        let out = Arc::new(CollectOutput::default());
        replica
            .submit(Request {
                id: 42,
                tokens: vec![1, 2, 3, 4, 5],
                media: Vec::new(),
                sampling: SamplingParams::default(),
                max_new_tokens: 2,
                priority: 0,
                tenant: b"t".to_vec(),
                top_logprobs: None,
                extra: Vec::new(),
                output: out.clone(),
            })
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            replica.poll();
            if replica
                .take_notices()
                .into_iter()
                .any(|n| matches!(n, Notice::Finished { id: 42, .. }))
            {
                break;
            }
            assert!(Instant::now() < deadline, "post-restart request timed out");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(out.tokens.lock().len(), 2);

        // A template may introduce profiles into a previously ordinary session.
        let profiled = MockConfig {
            extensions: keel_engine_protocol::ext::elastic_descriptors()
                .into_iter()
                .filter(|d| d.name == "profile_activation")
                .collect(),
            ..prefill_cfg.clone()
        };
        replica
            .restart_with_plan(RoleRestartPlan {
                profiles: Some(crate::ProfileSettings {
                    prefill: (128, 2),
                    decode: (64, 4),
                    require_decode_graph: false,
                }),
                spawn: make_spawn(&profiled),
                policy: Box::new(DefaultPolicy::default()),
                components: vec![Box::new(MediaComponent::new(1 << 20))],
            })
            .unwrap();
        for decode in [true, false] {
            let deadline = Instant::now() + Duration::from_secs(10);
            loop {
                replica.poll();
                if let Some(result) = replica.take_recovery_result() {
                    result.unwrap();
                    break;
                }
                assert!(Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(2));
            }
            assert!(replica.needs_profile_restore());
            assert!(replica.start_profile_change(decode).unwrap());
            while !replica.poll_profile_change().unwrap() {
                assert!(Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(2));
            }
            assert_eq!(replica.free_seq_slots(), if decode { 4 } else { 2 });
            assert_eq!(
                replica
                    .registration_capabilities()
                    .has_feature(VISION_BATCH_V1),
                !decode
            );
            if decode {
                replica
                    .force_hot_recovery("reattach profiled engine".into())
                    .unwrap();
            }
        }

        struct MissingFeature;
        impl crate::component::ReplicaComponent for MissingFeature {
            fn name(&self) -> &'static str {
                "test-vision"
            }
            fn required_features(&self) -> &'static [&'static str] {
                &[VISION_BATCH_V1]
            }
            fn attach(
                &mut self,
                _: &mut dyn crate::component::ComponentHost,
            ) -> Result<(), ComponentError> {
                Ok(())
            }
            fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
                self
            }
        }
        replica
            .install_component(Box::new(MissingFeature), false)
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !replica.quiescent() {
            replica.poll();
            assert!(Instant::now() < deadline);
        }
        replica
            .restart_with_plan(RoleRestartPlan {
                profiles: None,
                spawn: make_spawn(&decode_cfg),
                policy: Box::new(DefaultPolicy::default()),
                components: Vec::new(),
            })
            .unwrap();
        loop {
            replica.poll();
            if let Some(result) = replica.take_recovery_result() {
                assert!(result.unwrap_err().contains("test-vision"));
                break;
            }
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(replica.client.is_none());
        assert!(replica.aux.is_empty());
        assert!(replica.component_mut::<MediaComponent>().is_none());
        assert!(
            replica
                .layouts
                .snapshot(replica.kv_pool.region_ids())
                .is_err()
        );
        replica.shutdown(false);
    }

    #[test]
    fn replacement_honors_the_engine_retry_decision() {
        use keel_engine_protocol::{FaultDomain, FaultScope, MutationStatus, StructuredFailure};

        for retryable in [false, true] {
            let failure = StructuredFailure::new(
                FaultDomain::Negotiation,
                7,
                FaultScope::Session,
                retryable,
                MutationStatus::Unapplied,
                "insufficient private workspace",
            );
            let err = OpenError::Remote(Box::new(failure));
            assert_eq!(terminal_open_failure(&err), !retryable);
        }
        let disconnected = OpenError::Io(std::io::ErrorKind::ConnectionReset.into());
        assert!(!terminal_open_failure(&disconnected));
    }

    #[test]
    fn hardware_fault_classifier_matches_gpu_errors_and_avoids_false_positives() {
        for msg in [
            "CUDA_ERROR_ECC_UNCORRECTABLE on device 3",
            "driver returned cuda_error_no_device",
            "CUDA_ERROR_DEVICES_UNAVAILABLE",
            "NVRM: Xid (PCI:0000:1b:00): 79, GPU has fallen off the bus",
            "NVLink uncorrectable error detected",
            "an illegal instruction was encountered",
            "explicit hardware_fault marker",
            "fatal hardware fault on rank 2",
        ] {
            assert!(is_hardware_fault(msg), "expected hardware fault for: {msg}");
        }
        for benign in [
            "connection reset by peer",
            "CUDA_ERROR_ILLEGAL_ADDRESS in kernel",
            "peroxide solvent test string",
            "unexpected EOF on engine socket",
            "no engine completion before progress deadline",
        ] {
            assert!(
                !is_hardware_fault(benign),
                "unexpected hardware fault classification for: {benign}"
            );
        }
        let defaults = RecoveryPolicy::default();
        assert_eq!(defaults.attempts, 3);
        assert_eq!(defaults.cold_rebuild_attempts, 2);
        assert_eq!(defaults.circuit_breaker_max_failures, 3);
        assert_eq!(defaults.circuit_breaker_window, Duration::from_secs(600));
        assert_eq!(defaults.quarantine_cooldown, None);
    }

    #[test]
    fn layouts_fence_returns_busy_while_transfer_holds_topology_and_succeeds_after_drop() {
        let fabric = Fabric::new(FabricConfig {
            cuda: None,
            ..Default::default()
        })
        .unwrap();
        let layouts = Arc::new(Layouts::default());
        let region = fabric
            .alloc_host(
                64,
                keel_transport::HostOpts {
                    lock: false,
                    ..Default::default()
                },
            )
            .unwrap();
        layouts.insert(
            RegionId(10),
            vec![crate::RankPlace::local(
                0,
                region,
                keel_pages::Geometry::single(0, 8, 8),
            )],
        );
        let held = layouts.topology(RegionId(10)).unwrap();
        assert!(matches!(
            layouts.fence(&[RegionId(10)]),
            Err(crate::layout::FenceError::Busy(RegionId(10)))
        ));
        drop(held);
        let fenced = layouts.fence(&[RegionId(10)]).expect("fence after release");
        assert_eq!(fenced.len(), 1);
        assert!(!fenced[0].is_active());
        layouts.reopen(&fenced).unwrap();
        assert!(fenced[0].is_active());
    }
}
