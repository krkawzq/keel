//! Component plumbing for `Replica`: the `ComponentHost` implementation, shared buffers,
//! component installation and dispatch, and the builder.

use std::os::fd::{AsFd, AsRawFd, OwnedFd};
use std::sync::Arc;

use crate::planning::{
    AuxBufferAttach, BufferId, BufferPurpose, Capabilities, EngineClient, SharedMapping, StepBatch,
};

use super::{ChunkedRestoreConfig, Replica, ReplicaConfig, ReplicaError};
use crate::component::{
    AuxBuffer, AuxBufferHandle, ComponentError, ComponentHost, ComponentSet, MemberView,
    ReplicaComponent, SeqFacts,
};
use crate::component::{CompletionHost, OpCx, OpSchedule};
use crate::sched::{BatchPolicy, Phase, SchedView, SeqView};
use crate::{CacheControl, KvPool, Layouts};
use keel_transport::Fabric;

/// A buffer the replica allocated or attached for components. The replica keeps its fd so it
/// can re-attach the buffer to a replacement slave.
pub(super) struct AuxEntry {
    pub(super) purpose: BufferPurpose,
    pub(super) byte_len: usize,
    pub(super) fd: Arc<OwnedFd>,
    pub(super) handle: Option<AuxBufferHandle>,
}

/// Builds a `Replica` with its components installed up front.
pub struct ReplicaBuilder {
    client: EngineClient,
    kv_pool: KvPool,
    cache: Arc<dyn CacheControl>,
    fabric: Arc<Fabric>,
    layouts: Arc<Layouts>,
    policy: Box<dyn BatchPolicy>,
    config: ReplicaConfig,
    chunked_restore: Option<ChunkedRestoreConfig>,
    components: Vec<Box<dyn ReplicaComponent>>,
}

impl ReplicaBuilder {
    pub fn build_runtime(self) -> Result<crate::StepReplica, ReplicaError> {
        crate::StepReplica::new(self.build()?)
    }
    /// Adds a component. Components are called in the order they are added.
    pub fn component(mut self, component: impl ReplicaComponent) -> Self {
        self.components.push(Box::new(component));
        self
    }

    /// Configures chunked streaming prefix restore for large cold-tier KV loads.
    pub fn chunked_restore(mut self, config: ChunkedRestoreConfig) -> Self {
        self.chunked_restore = Some(config);
        self
    }

    /// Opens the replica, then validates and attaches every component in order.
    pub fn build(self) -> Result<Replica, ReplicaError> {
        let mut replica = Replica::open(
            self.client,
            self.kv_pool,
            self.cache,
            self.fabric,
            self.layouts,
            self.policy,
            self.config,
        )?;
        if let Some(cfg) = self.chunked_restore {
            replica.set_chunked_restore_config(cfg);
        }
        for component in self.components {
            if let Err(error) = replica.install_component(component, false) {
                replica.shutdown(false);
                return Err(error);
            }
        }
        Ok(replica)
    }
}

impl Replica {
    /// Starts a builder for a replica with the same inputs as `Replica::open`.
    #[allow(clippy::too_many_arguments)]
    pub fn builder(
        client: EngineClient,
        kv_pool: KvPool,
        cache: Arc<dyn CacheControl>,
        fabric: Arc<Fabric>,
        layouts: Arc<Layouts>,
        policy: Box<dyn BatchPolicy>,
        config: ReplicaConfig,
    ) -> ReplicaBuilder {
        ReplicaBuilder {
            client,
            kv_pool,
            cache,
            fabric,
            layouts,
            policy,
            config,
            chunked_restore: None,
            components: Vec::new(),
        }
    }

    /// Validates the new component against the current set, attaches it, and registers its
    /// file descriptors. With `replace`, an installed component of the same name is detached
    /// first.
    pub(super) fn install_component(
        &mut self,
        component: Box<dyn ReplicaComponent>,
        replace: bool,
    ) -> Result<(), ReplicaError> {
        let name = component.name();
        if replace && let Some(mut old) = self.components.remove(name) {
            self.unwatch_component_fds(old.as_ref());
            old.shutdown(false);
            self.with_components_mut(|_, host| old.detach(host));
        }
        self.components.push(component);
        if let Some(client) = &self.client
            && let Err(e) = self.components.validate_schemas(client.extensions())
        {
            self.components.pop();
            return Err(e.into());
        }
        if let Err(e) = self.components.validate(&self.caps) {
            self.components.pop();
            return Err(e.into());
        }
        let attached = self.with_components_mut(|set, host| {
            let c = set.iter_mut().last().expect("component pushed above");
            c.attach(host)
        });
        if let Err(e) = attached {
            let mut failed = self.components.pop().expect("component pushed");
            failed.shutdown(false);
            failed.detach(self);
            return Err(e.into());
        }
        let fds = self
            .components
            .iter()
            .last()
            .map(|c| c.fds())
            .unwrap_or_default();
        if let Err(e) = self.watch_component_fds(&fds) {
            let mut failed = self.components.pop().expect("component attached");
            failed.shutdown(false);
            failed.detach(self);
            return Err(e);
        }
        Ok(())
    }

    fn watch_component_fds(&self, fds: &[std::os::fd::RawFd]) -> Result<(), ReplicaError> {
        for (i, &fd) in fds.iter().enumerate() {
            let mut ev = libc::epoll_event {
                events: libc::EPOLLIN as u32,
                u64: 4 + i as u64,
            };
            // SAFETY: the replica epoll set and the component's fd are live.
            let epoll = self.epoll.as_raw_fd();
            if unsafe { libc::epoll_ctl(epoll, libc::EPOLL_CTL_ADD, fd, &mut ev) } != 0 {
                let error = std::io::Error::last_os_error();
                for &registered in &fds[..i] {
                    // SAFETY: remove only descriptors installed by this attempt.
                    unsafe {
                        libc::epoll_ctl(
                            epoll,
                            libc::EPOLL_CTL_DEL,
                            registered,
                            std::ptr::null_mut(),
                        )
                    };
                }
                return Err(ReplicaError::Wake(error));
            }
        }
        Ok(())
    }

    pub(super) fn unwatch_component_fds(&self, c: &dyn ReplicaComponent) {
        for fd in c.fds() {
            // SAFETY: unregister before the component can release or replace its descriptors.
            unsafe {
                libc::epoll_ctl(
                    self.epoll.as_raw_fd(),
                    libc::EPOLL_CTL_DEL,
                    fd,
                    std::ptr::null_mut(),
                );
            }
        }
    }

    pub(super) fn bind_programs(
        controller: &mut keel_constraints::runtime::ConstraintController,
        plan: &keel_engine_protocol::Plan,
        fabric: &Arc<keel_transport::Fabric>,
    ) -> Result<(), ReplicaError> {
        let supported = plan
            .generation
            .supports_constraints
            .iter()
            .any(|s| s == keel_engine_protocol::generation::COMPILED_CONSTRAINT);
        if supported && !controller.supports_async_compile() {
            return Err(ReplicaError::Invalid(
                "compiled programs require async installation",
            ));
        }
        // A session replacement retains the replica's Fabric. Rebinding must
        // never wait for an old connection to drain on the scheduling thread.
        if supported && !controller.has_program_resolver() {
            let broker = keel_constraints::distribution::Broker::new(fabric.clone())
                .map_err(ReplicaError::Aux)?;
            controller.set_program_resolver(Some(Box::new(broker)));
        }
        Ok(())
    }

    pub(super) fn reattach_components(&mut self) -> Result<(), ReplicaError> {
        if let Some(client) = self.client.as_ref() {
            self.constraint_async
                .bind(&client.plan, client.extensions());
            Self::bind_programs(&mut self.constraint_async, &client.plan, &self.fabric)?;
        }
        self.with_components_mut(|set, host| {
            for component in set.iter_mut() {
                component.attach(host)?;
                host.watch_component_fds(&component.fds())?;
            }
            Ok(())
        })
    }

    /// Runs `f` with the component set detached from `self`, so components can take
    /// `&Replica` as their host.
    pub(super) fn with_components<R>(
        &mut self,
        f: impl FnOnce(&mut ComponentSet, &Replica) -> R,
    ) -> R {
        let mut set = std::mem::take(&mut self.components);
        let out = f(&mut set, self);
        self.components = set;
        out
    }

    pub(super) fn with_components_mut<R>(
        &mut self,
        f: impl FnOnce(&mut ComponentSet, &mut Replica) -> R,
    ) -> R {
        let mut set = std::mem::take(&mut self.components);
        let out = f(&mut set, self);
        self.components = set;
        out
    }

    /// Admission gate over every installed component.
    pub(super) fn admitted(&self, seq: &SeqView<'_>, sched: &SchedView<'_>) -> bool {
        self.components
            .iter()
            .all(|c| c.admit(seq, sched) == crate::component::Gate::Ready)
    }

    /// True when some component needs drafted tokens on the host before verify steps.
    pub(super) fn host_draft_required(&self) -> bool {
        self.components
            .iter()
            .any(|c| c.requires_host_draft(&self.caps))
    }

    fn active_facts(seq: &super::ActiveSeq) -> SeqFacts<'_> {
        SeqFacts {
            epoch: seq.epoch,
            req: seq.req.id,
            phase: seq.phase,
            committed: seq.committed,
            upper: seq.upper,
            in_flight: seq.in_flight,
            prompt: &seq.req.tokens,
            emitted: &seq.emitted,
            replayed_emitted_len: seq.replayed_emitted_len,
            draft_tokens: &seq.draft_tokens,
            media: &seq.req.media,
            last_prefill_chunk: seq.last_prefill_chunk,
            has_handoff_resume: seq.has_handoff_resume,
            lookahead_blocked: seq.failed
                || seq.preempted
                || seq.cancelled
                || seq.held()
                || seq.constraint_compile_failed
                || seq.saving_prompt(),
            queued: false,
        }
    }

    /// Facts for every active sequence and every queued request.
    pub(super) fn seq_facts(&self) -> Vec<SeqFacts<'_>> {
        Self::collect_facts(&self.active, &self.queued)
    }

    fn collect_facts<'a>(
        active: &'a std::collections::HashMap<u64, super::ActiveSeq>,
        queued: &'a std::collections::VecDeque<super::PendingReq>,
    ) -> Vec<SeqFacts<'a>> {
        let mut out = Vec::with_capacity(active.len() + queued.len());
        out.extend(
            active
                .values()
                .filter(|s| !s.step_held())
                .map(Self::active_facts),
        );
        for pending in queued {
            out.push(SeqFacts {
                epoch: pending.epoch,
                req: pending.req.id,
                phase: Phase::Fenced,
                committed: 0,
                upper: 0,
                in_flight: 0,
                prompt: &pending.req.tokens,
                emitted: &[],
                replayed_emitted_len: 0,
                draft_tokens: &[],
                media: &pending.req.media,
                last_prefill_chunk: 0,
                has_handoff_resume: false,
                lookahead_blocked: true,
                queued: true,
            });
        }
        out
    }

    /// Members of `step` that belong to an active sequence, in batch order.
    pub(super) fn member_views(&self, step: &StepBatch) -> Vec<MemberView> {
        step.members
            .iter()
            .filter_map(|m| {
                let req = *self.slot_to_req.get(&m.slot)?;
                self.active.get(&req)?;
                Some(MemberView {
                    slot: m.slot,
                    req,
                    position: m.position,
                    tokens_offset: m.tokens_offset,
                    tokens_len: m.tokens_len,
                    input_source: m.input_source,
                    spec_width: m.spec_width,
                })
            })
            .collect()
    }

    /// Calls `on_ready` on every component, so each drains its asynchronous results.
    pub(super) fn components_ready(&mut self) {
        self.with_components_mut(|set, host| {
            for c in set.iter_mut() {
                c.on_ready(&mut crate::component::IoCx { host: &mut *host });
            }
        });
    }

    /// Resets per-slave state of every component after the slave was replaced or lost.
    pub(super) fn components_slave_reset(&mut self) {
        self.constraint_async.reset();
        self.with_components_mut(|set, host| {
            for c in set.iter_mut() {
                host.unwatch_component_fds(c);
                c.on_slave_reset();
            }
        });
    }

    /// Re-attaches every replica-owned buffer to the current slave.
    pub(super) fn reattach_aux_buffers(&mut self) -> Result<(), ReplicaError> {
        let Some(client) = self.client.as_mut() else {
            return Ok(());
        };
        let mut ids: Vec<BufferId> = self.aux.keys().copied().collect();
        ids.sort();
        for buf_id in ids {
            let entry = &self.aux[&buf_id];
            client.attach_buffer(
                AuxBufferAttach {
                    buffer_id: buf_id,
                    generation: 1,
                    purpose: entry.purpose.clone(),
                    byte_len: entry.byte_len as u64,
                    access: keel_engine_protocol::AccessRights::READ_ONLY,
                },
                entry.fd.as_fd(),
            )?;
        }
        Ok(())
    }

    /// Returns a mutable reference to the first installed component of type `T`.
    pub fn component_mut<T: ReplicaComponent>(&mut self) -> Option<&mut T> {
        self.components.find_mut::<T>()
    }

    pub fn port_mut<T: ?Sized + 'static>(&mut self) -> Option<&mut T> {
        self.components.port_mut::<T>()
    }
}

impl CompletionHost for Replica {
    fn fail_active(&mut self, affected: &dyn Fn(&SeqFacts<'_>) -> bool, reason: &str) {
        for seq in self.active.values_mut() {
            if !seq.failed && affected(&Self::active_facts(seq)) {
                seq.fail_after_drain(ReplicaError::Aux(reason.to_owned()));
            }
        }
    }
}

impl ComponentHost for Replica {
    fn schema_id(&self, d: &keel_engine_protocol::ExtensionDescriptor) -> Option<u16> {
        let registry = self.client.as_ref()?.extensions();
        registry
            .lookup(&d.namespace, &d.name, d.scope, d.direction)
            .filter(|&id| registry.get(id) == Some(d))
    }
    fn caps(&self) -> &Capabilities {
        &self.caps
    }

    fn prefill_submission_held(&self) -> bool {
        self.prefill_coalesce_deadline.is_some()
    }

    fn active_slot(&self, req: u64) -> Option<u32> {
        self.active.get(&req).map(|s| s.slot)
    }

    fn prefill_chunk_hint(&self) -> u32 {
        self.policy.prefill_chunk_hint()
    }

    fn alloc_buffer(
        &mut self,
        purpose: BufferPurpose,
        byte_len: usize,
    ) -> Result<AuxBuffer, ComponentError> {
        let buf_id = self.next_buffer_id();
        let name = c"keel-aux-buffer";
        let (mapping, fd) =
            SharedMapping::create(name, byte_len).map_err(|e| ComponentError::Host {
                reason: e.to_string(),
            })?;
        if let Some(client) = self.client.as_mut() {
            client
                .attach_buffer(
                    AuxBufferAttach {
                        buffer_id: buf_id,
                        generation: 1,
                        purpose: purpose.clone(),
                        byte_len: byte_len as u64,
                        access: keel_engine_protocol::AccessRights::READ_ONLY,
                    },
                    fd.as_fd(),
                )
                .map_err(|e| ComponentError::Host {
                    reason: e.to_string(),
                })?;
        }
        let fd = Arc::new(fd);
        let handle = AuxBufferHandle {
            mapping: Arc::new(mapping),
            fd: fd.clone(),
        };
        self.aux.insert(
            buf_id,
            AuxEntry {
                purpose,
                byte_len,
                fd,
                handle: Some(handle),
            },
        );
        Ok(AuxBuffer {
            buf_id,
            len: byte_len,
        })
    }

    fn attach_external_buffer(
        &mut self,
        purpose: BufferPurpose,
        byte_len: usize,
        fd: OwnedFd,
    ) -> Result<AuxBuffer, ComponentError> {
        let buf_id = self.next_buffer_id();
        if let Some(client) = self.client.as_mut() {
            client
                .attach_buffer(
                    AuxBufferAttach {
                        buffer_id: buf_id,
                        generation: 1,
                        purpose: purpose.clone(),
                        byte_len: byte_len as u64,
                        access: keel_engine_protocol::AccessRights::READ_ONLY,
                    },
                    fd.as_fd(),
                )
                .map_err(|e| ComponentError::Host {
                    reason: e.to_string(),
                })?;
        }
        self.aux.insert(
            buf_id,
            AuxEntry {
                purpose,
                byte_len,
                fd: Arc::new(fd),
                handle: None,
            },
        );
        Ok(AuxBuffer {
            buf_id,
            len: byte_len,
        })
    }

    fn detach_buffer(&mut self, buf_id: BufferId) {
        self.aux.remove(&buf_id);
        if let Some(client) = self.client.as_mut() {
            let _ = client.detach_buffer(buf_id);
        }
    }

    fn next_buffer_id(&mut self) -> BufferId {
        (1..)
            .map(BufferId)
            .find(|id| !self.aux.contains_key(id))
            .expect("buffer id space is not exhausted")
    }

    fn aux_buffer(&self, buf_id: BufferId) -> Option<AuxBufferHandle> {
        self.aux.get(&buf_id).and_then(|e| e.handle.clone())
    }
}

impl Replica {
    /// Runs `on_idle` on every component with the current sequence facts.
    pub(super) fn components_idle(&mut self) {
        self.with_components(|set, replica| {
            let seqs = replica.seq_facts();
            let cx = crate::component::IdleCx {
                host: replica,
                seqs: &seqs,
            };
            for c in set.iter_mut() {
                c.on_idle(&cx);
            }
        });
    }

    /// Delivers the terminal hook for one active-sequence entry to every component.
    pub(super) fn dispatch_seq_end(&mut self, req: u64, end: crate::component::SeqEnd) {
        for c in self.components.iter_mut() {
            c.on_seq_end(req, end);
        }
    }
}

impl Replica {
    /// A dedicated component round cannot share an engine ticket with slot work.
    pub(super) fn stage_step_ops(
        &mut self,
        ops: &mut Vec<crate::planning::SlotOp>,
    ) -> Result<(bool, bool), ComponentError> {
        if self.components.is_empty() {
            return Ok((false, false));
        }
        let mut dedicated = false;
        let mut failures = Vec::new();
        {
            let seqs = Self::collect_facts(&self.active, &self.queued);
            let ready = |eligible: &dyn Fn(&SeqFacts<'_>) -> bool| {
                let mut text = 0;
                let mut decode = 0;
                for seq in self
                    .active
                    .values()
                    .filter(|s| !s.step_held() && !s.failed && !s.cancelled)
                {
                    match seq.phase {
                        Phase::Running
                            if !seq.prefill_only
                                && seq.generated.saturating_add(seq.in_flight)
                                    < seq.req.max_new_tokens =>
                        {
                            text += 1;
                            decode += 1;
                        }
                        Phase::Prefill { next }
                            if next.max(seq.upper) < seq.req.tokens.len() as u64
                                && eligible(&Self::active_facts(seq)) =>
                        {
                            text += 1
                        }
                        _ => {}
                    }
                }
                (text, decode)
            };
            let mut cx = OpCx {
                ready: &ready,
                caps: &self.caps,
                policy: self.policy.as_mut(),
                tpot_us: self.step_tpot_us,
                seqs: &seqs,
                failures: &mut failures,
            };
            for c in self.components.iter_mut() {
                let start = ops.len();
                let schedule = c.step_ops(&mut cx, ops)?;
                if ops.len() < start
                    || (schedule == OpSchedule::Dedicated && (start != 0 || ops.is_empty()))
                    || (dedicated && ops.len() != start)
                    || (schedule == OpSchedule::Inline
                        && ops[start..]
                            .iter()
                            .any(crate::planning::SlotOp::requires_aux_ticket))
                {
                    return Err(ComponentError::Failed {
                        component: c.name(),
                        reason: "invalid operation ownership for dedicated round".into(),
                    });
                }
                dedicated |= schedule == OpSchedule::Dedicated;
            }
        }

        let mut fenced = false;
        for (id, reason) in failures {
            if let Some(seq) = self.active.get_mut(&id) {
                if !seq.failed {
                    seq.fail_after_drain(ReplicaError::Aux(reason));
                    fenced = true;
                }
            } else if let Some(i) = self.queued.iter().position(|p| p.req.id == id)
                && let Some(pending) = self.queued.remove(i)
            {
                self.notices.push(super::Notice::Failed {
                    id,
                    error: ReplicaError::Aux(reason),
                    usage: pending.prior_usage,
                });
            }
        }
        Ok((dedicated, fenced))
    }

    /// Tells every component that the batch being assembled was not sent.
    pub(super) fn notify_not_submitted(&mut self) {
        self.policy.on_not_submitted();
        self.with_components_mut(|set, _| {
            for c in set.iter_mut() {
                c.on_not_submitted();
            }
        });
    }
}

/// Bind component storage on the launch worker before Prepare. The driver
/// retains both the descriptor and the writable mapping through activation.
impl ComponentHost for crate::SessionDriver {
    fn caps(&self) -> &Capabilities {
        self.capabilities()
    }
    fn schema_id(&self, d: &keel_engine_protocol::ExtensionDescriptor) -> Option<u16> {
        self.extensions()
            .lookup(&d.namespace, &d.name, d.scope, d.direction)
            .filter(|&id| self.extensions().get(id) == Some(d))
    }
    fn next_buffer_id(&mut self) -> BufferId {
        (1..)
            .map(BufferId)
            .find(|b| !self.pinned.contains_key(b))
            .expect("buffer IDs exhausted")
    }
    fn alloc_buffer(
        &mut self,
        purpose: BufferPurpose,
        len: usize,
    ) -> Result<AuxBuffer, ComponentError> {
        let (mapping, fd) =
            SharedMapping::create(c"keel-aux", len).map_err(|e| ComponentError::Host {
                reason: e.to_string(),
            })?;
        let aux = self.attach_external_buffer(purpose, len, fd)?;
        self.component_handles.insert(
            aux.buf_id,
            AuxBufferHandle {
                mapping: Arc::new(mapping),
                fd: self.pinned[&aux.buf_id].1.clone(),
            },
        );
        Ok(aux)
    }
    fn attach_external_buffer(
        &mut self,
        purpose: BufferPurpose,
        len: usize,
        fd: OwnedFd,
    ) -> Result<AuxBuffer, ComponentError> {
        let buf_id = self.next_buffer_id();
        self.attach_buffer(
            AuxBufferAttach {
                buffer_id: buf_id,
                generation: 1,
                purpose,
                byte_len: len as u64,
                access: keel_engine_protocol::AccessRights::READ_ONLY,
            },
            fd.as_fd(),
        )
        .map_err(|e| ComponentError::Host {
            reason: e.to_string(),
        })?;
        Ok(AuxBuffer { buf_id, len })
    }
    fn aux_buffer(&self, id: BufferId) -> Option<AuxBufferHandle> {
        self.component_handles.get(&id).cloned()
    }
    fn detach_buffer(&mut self, id: BufferId) {
        if self.detach_buffer(id).is_ok() {
            self.component_handles.remove(&id);
        }
    }
}
