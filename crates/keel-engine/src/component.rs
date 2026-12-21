//! Replica component contract.
//!
//! A component is a unit of optional per-step work attached to one engine slave: it may
//! allocate shared buffers, gate admission, contribute `SlotOp`s and ext records to a step
//! batch, consume completions, own file descriptors, and release per-sequence state.
//! `Replica` owns the scheduling state machine and drives components through the trait
//! below. Components see sequences only through `SeqView` (admission) and `SeqFacts`
//! (step assembly), both read-only.

use std::any::{Any, TypeId};
use std::os::fd::{OwnedFd, RawFd};
use std::sync::Arc;

use crate::planning::{
    BufferId, BufferPurpose, Capabilities, Completion, ExecMode, InputSource, SharedMapping,
    SlotOp, Ticket,
};
use keel_render::FinishReason;

use crate::MediaInput;
use crate::sched::{Phase, SchedView, SeqView};

/// Admission decision for a sequence in the current scheduling round.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gate {
    Ready,
    /// The sequence must not enter a batch this round. It stays queued and is
    /// reconsidered on a later round.
    Blocked,
}

/// Outcome of a component's contribution to a step batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepFill {
    Ready,
    /// The component's result is not available yet. The whole batch is held back and
    /// retried after `on_ready` wakes the replica.
    Pending,
}

/// Terminal state of a sequence, passed to `ReplicaComponent::on_seq_end`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeqEnd {
    Finished(FinishReason),
    Failed,
    Cancelled,
    /// Released because the scheduler reclaimed the sequence's slot for another request,
    /// or because the slave was lost and the sequence is replayed.
    Preempted,
    /// Ownership of the sequence moved to another replica.
    Handoff,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Movability {
    Stateless,
    Rebuildable(keel_engine_protocol::elastic::StateCodec),
    Portable(keel_engine_protocol::elastic::StateCodec),
    Immovable,
}

/// A provider must finish all callbacks touching the selected request before
/// returning true from settle. Freeze is a repeatable read at a settled cut.
/// Restore reserves inactive state. on_seq_end releases it even after failure.
pub trait StateProvider: Send {
    fn contract(&self, phase: keel_engine_protocol::CutPhase) -> Movability;
    fn estimate(&self, seq: u64) -> u64;
    fn settle(&mut self, seq: u64) -> Result<bool, crate::RejectReason>;
    fn freeze(&mut self, seq: u64) -> Result<Vec<u8>, crate::RejectReason>;
    fn restore(
        &mut self,
        manifest: &crate::CheckpointManifest,
        bytes: &[u8],
    ) -> Result<(), crate::RejectReason>;
}

/// Unit of per-step work attached to one engine slave.
///
/// Call order, which the `Replica` guarantees:
///
/// 1. Components are invoked in registration order. `step_ops` and `fill_step` both follow
///    this order, so a component may rely on the ops and records of earlier components.
/// 2. If any component's `fill_step` returns `StepFill::Pending`, the batch is not
///    submitted. The replica retries after the component calls back through `on_ready`.
/// 3. Every step assembly ends in exactly one of `on_submitted` (the slave accepted the
///    batch) or `on_not_submitted` (it did not, or assembly was abandoned). Components
///    undo any state staged in `step_ops` or `fill_step` in the latter case.
/// 4. `on_seq_end` is called exactly once for every sequence that entered the active state,
///    on every terminal path: finalize (`SeqEnd::Finished`), fail, cancel, preempt release,
///    handoff, and slave loss. Components must not infer termination from other callbacks.
/// 5. `admit` is read-only and must not change component state.
pub trait ReplicaComponent: Any + Send {
    crate::runtime::optional_cut_controls!();

    /// Unknown state is immovable. Stateless participants explicitly opt in.
    fn movability(&self, _phase: keel_engine_protocol::CutPhase) -> Movability {
        Movability::Immovable
    }
    fn state_provider(&mut self) -> Option<&mut dyn StateProvider> {
        None
    }
    /// Stable name used in logs and for uniqueness checks within a `ComponentSet`.
    fn name(&self) -> &'static str;

    /// Publish optional control interfaces. Each interface has a single provider.
    fn ports(&self, _ports: &mut ComponentPorts) {}

    /// Role readiness ID required by this component, if enabled for the target.
    fn required_aux_id(&self, _engine: &Capabilities, _decode: bool) -> Option<&str> {
        None
    }

    /// Publish component capacities and enable supported auxiliary operations.
    /// The raw engine offer remains available when calculating the projection.
    fn advertise(&self, _registration: &mut ComponentRegistration<'_>) {}

    /// A role-scoped component is replaced as a unit when changing roles.
    /// A session-scoped component persists across role changes.
    fn role_binding(&mut self) -> Option<&mut dyn RoleBinding> {
        None
    }

    /// Executed on the launch worker before binding a replacement workspace.
    fn plan_check(&self) -> Option<PlanCheck> {
        None
    }

    /// Engine features the slave must declare. A missing feature is a build-time error
    /// (see `ComponentSet::validate`), not a runtime fallback.
    fn required_schemas(&self) -> &[keel_engine_protocol::ExtensionDescriptor] {
        &[]
    }
    fn required_features(&self) -> &'static [&'static str] {
        &[]
    }

    /// Called on first attach, and again after `Replica::replace` swaps in a new slave, so
    /// the component can re-establish buffers and mappings against the new engine.
    fn attach(&mut self, host: &mut dyn ComponentHost) -> Result<(), ComponentError>;

    /// Called when the component is stopped or its replica is closed. Releases resources
    /// the component holds through `host`.
    fn detach(&mut self, _host: &mut dyn ComponentHost) {}

    /// Scheduling gate for one sequence. Returning `Gate::Blocked` keeps the sequence out
    /// of this round's batch without changing any state.
    fn admit(&self, _seq: &SeqView<'_>, _sched: &SchedView<'_>) -> Gate {
        Gate::Ready
    }

    /// Shared staging capacity for speculative lookups and prompt batch refill.
    fn prefill_row_limit(&self, caps: &Capabilities) -> u32 {
        caps.max_batch_tokens
    }

    /// Stage work before text selection. Append only. Dedicated operations require
    /// an empty incoming list and must not be combined with another producer.
    fn step_ops(
        &mut self,
        _cx: &mut OpCx<'_>,
        _ops: &mut Vec<SlotOp>,
    ) -> Result<OpSchedule, ComponentError> {
        Ok(OpSchedule::Inline)
    }

    /// Writes this component's ext records for the current step through `cx.ext`.
    /// Returning `StepFill::Pending` holds the whole batch until `on_ready` wakes the replica.
    fn fill_step(&mut self, _cx: &mut StepCx<'_>) -> Result<StepFill, ComponentError> {
        Ok(StepFill::Ready)
    }

    /// Wake the scheduler when a component's batching window expires.
    fn next_deadline(&self) -> Option<std::time::Instant> {
        None
    }

    /// Called after a step batch was accepted by the slave. Used for bookkeeping that must
    /// only advance once the step is really in flight, such as advancing a ring slot.
    fn on_submitted(&mut self, _step: &SubmittedStep<'_>) {}

    /// Called instead of `on_submitted` when the batch was not sent. Undoes everything the
    /// component staged for that batch. Must be idempotent: the replica calls it on every
    /// component whenever a batch is abandoned.
    fn on_not_submitted(&mut self) {}

    /// Receives the part of an engine completion that belongs to this component.
    fn on_completion(&mut self, _cx: &mut CompletionCx<'_>, _comp: &Completion) {}

    /// Single terminal hook for a sequence. See the call-order rules on this trait.
    fn on_seq_end(&mut self, _req: u64, _end: SeqEnd) {}

    /// Runs once per replica poll, after completions and before step assembly, with the
    /// current sequence facts. Used for work that can start ahead of time, such as
    /// prefetching lookups for upcoming prefill chunks.
    fn on_idle(&mut self, _cx: &IdleCx<'_>) {}

    /// File descriptors owned by this component. The replica registers them with its
    /// epoll set and calls `on_ready` when one becomes readable.
    fn fds(&self) -> Vec<RawFd> {
        Vec::new()
    }

    /// Called when one of `fds()` is ready, and at the start of every poll, so the component
    /// can drain asynchronous results it is waiting for.
    fn on_ready(&mut self, _cx: &mut IoCx<'_>) {}

    /// The slave was replaced or lost, and every batch it had in flight is gone. Components
    /// drop per-batch bookkeeping and reset staging state. `attach` follows on replace.
    fn on_slave_reset(&mut self) {}

    /// Called on an idle replica. Return false to run normal component
    /// scheduling until session resources have been released, then retry.
    fn prepare_profile_change(&mut self) -> bool {
        true
    }

    /// Invalidate residency-dependent state without detaching session buffers.
    fn on_profile_activated(&mut self, _caps: &Capabilities) {}

    /// True when this component needs drafted tokens on the host before a speculative
    /// verify step may be scheduled.
    fn requires_host_draft(&self, _caps: &Capabilities) -> bool {
        false
    }

    /// Stops the component. `drain` is true when in-flight work should be allowed to finish
    /// before the component releases its resources.
    fn shutdown(&mut self, _drain: bool) {}

    /// Typed access for callers that own the concrete implementation.
    /// Core execution and orchestration use lifecycle hooks and declared ports.
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// A component may expose negotiated auxiliary features and report capacities.
/// Engine identity, execution limits and cache geometry stay with the session.
pub struct ComponentRegistration<'a> {
    engine: &'a Capabilities,
    registration: &'a mut Capabilities,
}

impl ComponentRegistration<'_> {
    pub fn enable(&mut self, feature: &str) {
        if self.engine.has_feature(feature) && !self.registration.has_feature(feature) {
            self.registration.features.push(feature.to_owned());
        }
    }

    pub fn capacity(&mut self, key: &'static str, value: u64) {
        if let Some(ext) = self.registration.extensions.as_object_mut() {
            ext.entry(key).or_insert_with(|| value.into());
        }
    }
}

/// Optional interface exposed by a component to its host. Projection is
/// registered once during assembly. Consumers depend only on the interface.
type Projection<T> = dyn Fn(&mut dyn ReplicaComponent) -> Option<&mut T> + Send;
struct Port<T: ?Sized>(Box<Projection<T>>);

#[derive(Default)]
pub struct ComponentPorts {
    entries: Vec<(TypeId, TypeId, Box<dyn Any + Send>)>,
}

impl ComponentPorts {
    pub(crate) fn interfaces(
        component: &dyn ReplicaComponent,
    ) -> Result<impl Iterator<Item = TypeId> + use<>, ComponentError> {
        let mut ports = Self::default();
        component.ports(&mut ports);
        if ports
            .entries
            .iter()
            .any(|(_, owner, _)| *owner != component.type_id())
        {
            return Err(ComponentError::Failed {
                component: component.name(),
                reason: "incorrect component port provider".into(),
            });
        }
        Ok(ports.entries.into_iter().map(|(id, _, _)| id))
    }

    pub fn provide<C: ReplicaComponent, T: ?Sized + 'static>(
        &mut self,
        project: fn(&mut C) -> &mut T,
    ) {
        let port = Port::<T>(Box::new(move |component| {
            component.as_any_mut().downcast_mut::<C>().map(project)
        }));
        self.entries
            .push((TypeId::of::<T>(), TypeId::of::<C>(), Box::new(port)));
    }
}

pub type PlanCheck = fn(&keel_engine_protocol::Plan) -> Result<(), keel_engine_protocol::OpenError>;

/// Buffers that must be available to a replacement engine before Prepare.
pub trait RoleBuffers {
    fn allocate(
        &mut self,
        purpose: BufferPurpose,
        byte_len: usize,
    ) -> Result<(BufferId, AuxBufferHandle), ComponentError>;
}

/// Resource declaration for a component whose lifetime follows a role.
pub trait RoleBinding {
    /// Every buffer held by the current role, including any external mappings.
    fn buffer_ids(&self) -> &[BufferId] {
        &[]
    }

    /// Allocate for the target role before the live process is detached.
    /// Attach must reuse these bindings once the replacement becomes active.
    fn prepare(&mut self, _buffers: &mut dyn RoleBuffers) -> Result<(), ComponentError> {
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OpSchedule {
    /// These operations may share a ticket with other operations and token work.
    Inline,
    /// Run on a dedicated ticket. The wire contract controls completion ordering.
    Dedicated,
}

pub(crate) type ReadyCounts<'a> = dyn Fn(&dyn Fn(&SeqFacts<'_>) -> bool) -> (usize, usize) + 'a;

/// Inputs for optional work that may compete with a token batch.
pub struct OpCx<'a> {
    pub caps: &'a Capabilities,
    pub policy: &'a mut dyn crate::BatchPolicy,
    pub tpot_us: u32,
    pub seqs: &'a [SeqFacts<'a>],
    pub(crate) failures: &'a mut Vec<(u64, String)>,
    pub(crate) ready: &'a ReadyCounts<'a>,
}

impl OpCx<'_> {
    /// Count ready token requests and the decode subset lazily. Call this
    /// only when competing with token work. The predicate gates prefill.
    pub fn token_demand(&self, eligible: &dyn Fn(&SeqFacts<'_>) -> bool) -> (usize, usize) {
        (self.ready)(eligible)
    }

    /// The replica fences active requests or removes queued requests before
    /// scheduling another token. Unrelated requests continue.
    pub fn reject(&mut self, request: u64, reason: String) {
        self.failures.push((request, reason));
    }
}

/// Completion callbacks can route faults to dependent requests, even for
/// operations performed outside the token batch.
pub trait CompletionHost: ComponentHost {
    fn fail_active(&mut self, affected: &dyn Fn(&SeqFacts<'_>) -> bool, reason: &str);
}

/// Capabilities of the owning replica as seen by a component.
///
/// `Replica` implements this trait. Tests use a fake implementation.
pub trait ComponentHost {
    fn caps(&self) -> &Capabilities;
    fn schema_id(&self, _descriptor: &keel_engine_protocol::ExtensionDescriptor) -> Option<u16> {
        None
    }

    fn has_feature(&self, name: &str) -> bool {
        self.caps().has_feature(name)
    }

    /// A coalescing window is holding prompt assembly. Ticket depth only gates submission.
    fn prefill_submission_held(&self) -> bool {
        false
    }

    /// Physical binding for a speculative prompt lookup, when exposed by the host.
    fn active_slot(&self, _req: u64) -> Option<u32> {
        None
    }

    /// Policy hint for per-step prefill chunk cap (`0` = unbounded / `max_batch_tokens`).
    fn prefill_chunk_hint(&self) -> u32 {
        0
    }

    /// Allocates a Master-side shared buffer and attaches it to the slave read-only.
    fn alloc_buffer(
        &mut self,
        purpose: BufferPurpose,
        byte_len: usize,
    ) -> Result<AuxBuffer, ComponentError>;

    /// Attaches an externally owned read-only shared-memory fd to the slave
    /// without mapping it into Master.
    fn attach_external_buffer(
        &mut self,
        _purpose: BufferPurpose,
        _byte_len: usize,
        _fd: OwnedFd,
    ) -> Result<AuxBuffer, ComponentError> {
        Err(ComponentError::Host {
            reason: "external buffer attach not supported by host".into(),
        })
    }

    fn detach_buffer(&mut self, buf_id: BufferId);

    /// Returns a buffer id that does not collide with any buffer the replica already holds,
    /// including buffers owned by other components.
    fn next_buffer_id(&mut self) -> BufferId;

    /// Mapping and memfd of a buffer returned by `alloc_buffer`. Both handles are shared so
    /// a component can keep them across calls without borrowing the host.
    fn aux_buffer(&self, buf_id: BufferId) -> Option<AuxBufferHandle>;
}

/// Shared handles to a buffer owned by the replica.
#[derive(Clone)]
pub struct AuxBufferHandle {
    pub mapping: Arc<SharedMapping>,
    pub fd: Arc<OwnedFd>,
}

/// Writer for the TLV ext container of a step batch.
///
/// Each pushed record is framed with a 8-byte extension header padded to an 8-byte boundary.
/// Member records of one slot are gathered into one contiguous TLV sub-container inside
/// `StepBatch.ext` when the batch is closed, so the offsets returned by `push_member_record`
/// are provisional.
pub trait ExtSink {
    /// Appends a step-level record and returns its provisional byte offset within
    /// `StepBatch.ext`.
    fn push_step_record(&mut self, schema_id: u16, payload: &[u8]) -> Result<u32, ComponentError>;

    /// Appends a member-level record for `slot` and returns its provisional
    /// `(ext_offset, ext_len)`. The final values are written to the matching `StepMember`
    /// when the batch is closed.
    fn push_member_record(
        &mut self,
        slot: u32,
        schema_id: u16,
        payload: &[u8],
    ) -> Result<(u32, u32), ComponentError>;
}

/// Per-sequence facts the replica exposes for step assembly and lookahead. The replica
/// builds one entry per active sequence and per queued request.
pub struct SeqFacts<'a> {
    /// Distinguishes retry histories at the same request and cursor.
    pub epoch: u32,
    pub req: u64,
    pub phase: Phase,
    pub committed: u64,
    pub upper: u64,
    pub in_flight: u32,
    /// Prompt tokens as submitted, including replayed history.
    pub prompt: &'a [u32],
    /// Tokens emitted by the engine so far.
    pub emitted: &'a [u32],
    /// Leading entries of `emitted` already appended to `prompt` by a prior replay.
    pub replayed_emitted_len: usize,
    /// Draft tokens returned by the last `SpecDraft`, not yet verified.
    pub draft_tokens: &'a [u32],
    pub media: &'a [MediaInput],
    pub last_prefill_chunk: u32,
    pub has_handoff_resume: bool,
    /// True once the sequence is fenced for failure or preemption and must not start new
    /// lookahead work.
    pub lookahead_blocked: bool,
    /// True for a request still in the queue, not yet active.
    pub queued: bool,
}

/// One member of a step batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemberView {
    pub slot: u32,
    pub req: u64,
    pub position: u64,
    pub tokens_offset: u32,
    pub tokens_len: u32,
    pub input_source: InputSource,
    pub spec_width: u16,
}

/// Context passed to `fill_step`.
pub struct StepCx<'a> {
    pub host: &'a dyn ComponentHost,
    pub ext: &'a mut dyn ExtSink,
    pub mode: ExecMode,
    /// Members of the batch being assembled in batch order.
    pub members: &'a [MemberView],
    /// Token buffer of the batch, indexed by each member's `tokens_offset`.
    pub tokens: &'a [u32],
    /// Facts for every sequence the batch may touch, including queued requests.
    pub seqs: &'a [SeqFacts<'a>],
}

/// Context passed to `on_idle`.
pub struct IdleCx<'a> {
    pub host: &'a dyn ComponentHost,
    pub seqs: &'a [SeqFacts<'a>],
}

/// Context passed to `on_completion`.
pub struct CompletionCx<'a> {
    pub host: &'a mut dyn CompletionHost,
}

/// Context passed to `on_ready`.
pub struct IoCx<'a> {
    pub host: &'a mut dyn ComponentHost,
}

/// Context passed to `on_submitted`.
pub struct SubmittedStep<'a> {
    pub ticket: Ticket,
    pub members: &'a [MemberView],
}

/// A shared buffer allocated through `ComponentHost::alloc_buffer`.
///
/// The mapping is held by the replica and is reached through `ComponentHost::aux_buffer`.
/// The component only keeps the id and the length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AuxBuffer {
    pub buf_id: BufferId,
    pub len: usize,
}

/// Errors produced by components, the host, and component-set validation.
///
/// Every variant carries enough context to identify the component in logs.
#[derive(Debug, thiserror::Error)]
pub enum ComponentError {
    #[error(
        "component `{component}` requires engine feature `{feature}`, which the slave did not declare"
    )]
    MissingFeature {
        component: &'static str,
        feature: &'static str,
    },
    #[error("component name `{component}` is registered more than once")]
    DuplicateName { component: &'static str },
    #[error("component `{component}`: {reason}")]
    Failed {
        component: &'static str,
        reason: String,
    },
    /// Error raised by the replica host or an ext writer. The host does not know which
    /// component made the call, so the replica attaches the component name when it
    /// propagates the error out of a component method.
    #[error("replica host: {reason}")]
    Host { reason: String },
}

/// Ordered set of components owned by one `Replica`.
///
/// The slice order is the registration order, which is also the call order described on
/// `ReplicaComponent`.
#[derive(Default)]
pub struct ComponentSet {
    components: Vec<Box<dyn ReplicaComponent>>,
    ports: Vec<ComponentPorts>,
}

impl ComponentSet {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.components.len()
    }

    pub fn is_empty(&self) -> bool {
        self.components.is_empty()
    }

    pub fn push(&mut self, component: Box<dyn ReplicaComponent>) {
        let mut ports = ComponentPorts::default();
        component.ports(&mut ports);
        self.ports.push(ports);
        self.components.push(component);
    }

    /// Removes and returns the most recently pushed component.
    pub fn pop(&mut self) -> Option<Box<dyn ReplicaComponent>> {
        self.ports.pop();
        self.components.pop()
    }

    /// Removes the component with the given name, if present, and returns it.
    pub fn remove(&mut self, name: &str) -> Option<Box<dyn ReplicaComponent>> {
        let idx = self.components.iter().position(|c| c.name() == name)?;
        self.ports.remove(idx);
        Some(self.components.remove(idx))
    }

    pub fn iter(&self) -> impl Iterator<Item = &dyn ReplicaComponent> {
        self.components.iter().map(|c| c.as_ref())
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut dyn ReplicaComponent> {
        self.components.iter_mut().map(|c| c.as_mut())
    }

    /// Project auxiliary engine features only when an installed provider uses them.
    pub(crate) fn advertise(&self, engine: &Capabilities, registration: &mut Capabilities) {
        registration
            .features
            .retain(|feature| !crate::planning::AUXILIARY_FEATURES.contains(&feature.as_str()));
        let mut projection = ComponentRegistration {
            engine,
            registration,
        };
        for component in self.iter() {
            component.advertise(&mut projection);
        }
    }

    /// Look up a declared interface without identifying its implementation.
    pub fn port_mut<T: ?Sized + 'static>(&mut self) -> Option<&mut T> {
        let id = TypeId::of::<T>();
        for (component, ports) in self.components.iter_mut().zip(&self.ports) {
            if let Some((_, _, entry)) = ports.entries.iter().find(|(t, _, _)| *t == id) {
                let port = entry.downcast_ref::<Port<T>>()?;
                return (port.0)(component.as_mut());
            }
        }
        None
    }

    /// Returns the first installed component of type `T`.
    pub fn find_mut<T: ReplicaComponent>(&mut self) -> Option<&mut T> {
        for c in self.components.iter_mut() {
            if let Some(t) = c.as_any_mut().downcast_mut::<T>() {
                return Some(t);
            }
        }
        None
    }

    /// Resolve stable identities against the selected session. A matching name
    /// alone cannot establish payload or mutability compatibility.
    pub fn validate_schemas(
        &self,
        registry: &keel_engine_protocol::ExtensionRegistry,
    ) -> Result<(), ComponentError> {
        for c in self.iter() {
            for d in c.required_schemas() {
                if registry
                    .lookup(&d.namespace, &d.name, d.scope, d.direction)
                    .and_then(|id| registry.get(id))
                    != Some(d)
                {
                    return Err(ComponentError::Host {
                        reason: format!("{} requires {}.{}", c.name(), d.namespace, d.name),
                    });
                }
            }
        }
        Ok(())
    }

    /// Checks that component names are unique and that every component's
    /// `required_features` are declared by `caps`. Returns the first violation found, scanning
    /// components in registration order.
    pub fn validate(&self, caps: &Capabilities) -> Result<(), ComponentError> {
        let mut provided = std::collections::HashSet::new();
        for (owner, ports) in self.components.iter().zip(&self.ports) {
            for (id, expected, _) in &ports.entries {
                if *expected != owner.as_ref().type_id() {
                    return Err(ComponentError::Failed {
                        component: owner.name(),
                        reason: "incorrect component port provider".into(),
                    });
                }
                if !provided.insert(*id) {
                    return Err(ComponentError::Failed {
                        component: owner.name(),
                        reason: "duplicate component port".into(),
                    });
                }
            }
        }
        let mut seen: Vec<&'static str> = Vec::with_capacity(self.components.len());
        for component in self.iter() {
            let name = component.name();
            if seen.contains(&name) {
                return Err(ComponentError::DuplicateName { component: name });
            }
            seen.push(name);
            for &feature in component.required_features() {
                if !caps.has_feature(feature) {
                    return Err(ComponentError::MissingFeature {
                        component: name,
                        feature,
                    });
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeHost {
        caps: Capabilities,
    }

    impl ComponentHost for FakeHost {
        fn caps(&self) -> &Capabilities {
            &self.caps
        }

        fn alloc_buffer(
            &mut self,
            _purpose: BufferPurpose,
            _byte_len: usize,
        ) -> Result<AuxBuffer, ComponentError> {
            Err(ComponentError::Host {
                reason: "fake host has no buffers".into(),
            })
        }

        fn detach_buffer(&mut self, _buf_id: BufferId) {}

        fn next_buffer_id(&mut self) -> BufferId {
            BufferId(0)
        }

        fn aux_buffer(&self, _buf_id: BufferId) -> Option<AuxBufferHandle> {
            None
        }
    }

    struct Named {
        name: &'static str,
        features: &'static [&'static str],
    }

    impl ReplicaComponent for Named {
        fn name(&self) -> &'static str {
            self.name
        }

        fn required_schemas(&self) -> &[keel_engine_protocol::ExtensionDescriptor] {
            &[]
        }
        fn required_features(&self) -> &'static [&'static str] {
            self.features
        }

        fn attach(&mut self, _host: &mut dyn ComponentHost) -> Result<(), ComponentError> {
            Ok(())
        }

        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    }

    fn caps_with(features: &[&str]) -> Capabilities {
        Capabilities {
            scheduling: Default::default(),
            replay: None,
            protocol_version: 0,
            engine_name: "fake".into(),
            build_id: "fake".into(),
            model_id: "fake".into(),
            cache_compat: "0".repeat(32),
            page_tokens: 16,
            vocab_size: 1,
            max_seqs: 1,
            max_batch_tokens: 1,
            max_queue_depth: 1,
            modes: Vec::new(),
            features: features.iter().map(|f| (*f).to_string()).collect(),
            kv_kinds: Vec::new(),
            buckets: Vec::new(),
            extensions: serde_json::Value::Null,
        }
    }

    fn set_of(components: Vec<Named>) -> ComponentSet {
        let mut set = ComponentSet::new();
        for c in components {
            set.push(Box::new(c));
        }
        set
    }

    #[test]
    fn typed_port_has_one_provider_and_projects_negotiated_features() {
        trait Counter {
            fn next(&mut self) -> u64;
        }
        struct Provider(&'static str, u64);
        impl Counter for Provider {
            fn next(&mut self) -> u64 {
                self.1 += 1;
                self.1
            }
        }
        impl ReplicaComponent for Provider {
            fn name(&self) -> &'static str {
                self.0
            }
            fn ports(&self, ports: &mut ComponentPorts) {
                ports.provide::<Self, dyn Counter>(|c| c);
            }
            fn advertise(&self, registration: &mut ComponentRegistration<'_>) {
                for feature in crate::planning::AUXILIARY_FEATURES {
                    registration.enable(feature);
                }
                registration.capacity("counter_limit", 1024);
            }
            fn attach(&mut self, _: &mut dyn ComponentHost) -> Result<(), ComponentError> {
                Ok(())
            }
            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
        }
        let engine = caps_with(&[crate::planning::VISION_BATCH_V1]);
        let mut registration = engine.clone();
        registration.extensions = serde_json::json!({});
        let mut set = ComponentSet::new();
        set.advertise(&engine, &mut registration);
        assert!(registration.features.is_empty());
        set.push(Box::new(Provider("a", 0)));
        set.validate(&engine).unwrap();
        set.advertise(&engine, &mut registration);
        assert_eq!(registration.features, engine.features);
        assert_eq!(registration.extensions["counter_limit"], 1024);
        assert_eq!(set.port_mut::<dyn Counter>().unwrap().next(), 1);
        set.push(Box::new(Provider("b", 100)));
        assert!(set.validate(&engine).is_err());
        set.remove("a");
        set.validate(&engine).unwrap();
        assert_eq!(set.port_mut::<dyn Counter>().unwrap().next(), 101);
        set.pop();
        assert!(set.port_mut::<dyn Counter>().is_none());
    }

    #[test]
    fn validate_accepts_unique_names_with_declared_features() {
        let host = FakeHost {
            caps: caps_with(&["feature_a", "feature_b"]),
        };
        let set = set_of(vec![
            Named {
                name: "alpha",
                features: &["feature_a"],
            },
            Named {
                name: "beta",
                features: &["feature_b"],
            },
        ]);
        set.validate(&host.caps).expect("valid set");
    }

    #[test]
    fn validate_rejects_duplicate_names() {
        let host = FakeHost {
            caps: caps_with(&[]),
        };
        let set = set_of(vec![
            Named {
                name: "dup",
                features: &[],
            },
            Named {
                name: "dup",
                features: &[],
            },
        ]);
        let err = set.validate(&host.caps).unwrap_err();
        assert!(matches!(
            err,
            ComponentError::DuplicateName { component: "dup" }
        ));
    }

    #[test]
    fn validate_reports_missing_feature_with_component_and_feature() {
        let host = FakeHost {
            caps: caps_with(&["feature_a"]),
        };
        let set = set_of(vec![Named {
            name: "needs-feature",
            features: &["feature_b"],
        }]);
        let err = set.validate(&host.caps).unwrap_err();
        assert!(matches!(
            err,
            ComponentError::MissingFeature {
                component: "needs-feature",
                feature: "feature_b",
            }
        ));
    }

    #[test]
    fn component_error_display_includes_component_name() {
        let cases = [
            ComponentError::MissingFeature {
                component: "alpha",
                feature: "feature_a",
            },
            ComponentError::DuplicateName { component: "alpha" },
            ComponentError::Failed {
                component: "alpha",
                reason: "table load failed".into(),
            },
        ];
        for err in cases {
            assert!(
                err.to_string().contains("alpha"),
                "display lacks component name: {err}"
            );
        }
    }
}
