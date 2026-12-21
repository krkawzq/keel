//! Asynchronous constraint compilation and host-cursor mask preparation controller.
//!
//! Coordinates two optional engine-side `AuxSubmit` / `AuxDone` tasks:
//! - `std.constraint_compile`: compiles and pre-warms constraints while a
//!   sequence loads KV or executes negotiated non-sampling Early chunks.
//!   The receipt reports cursor state in the item flags.
//! - `std.constraint_prepare`: after a host-cursor sequence commits a token,
//!   asynchronously pre-computes its next anchor mask off the scheduling critical path
//!   while `sched.rs` skips the pending slot and advances all ready peers uninterrupted.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::time::Instant;

use keel_engine_protocol::{
    ArtifactKey, AuxCancel, AuxDone, AuxItemStatus, AuxSubmit, CancelReason, Lost, RingCommand,
    SubmitError, Ticket, generation::GenerationOptions, sha256,
};

/// Nonblocking submission port. Tickets share a namespace with other
/// tasks in the session. A full ring leaves work in the controller.
pub trait AuxPort {
    fn next_ticket(&mut self) -> Result<Ticket, SubmitError>;
    fn submit_command(&mut self, command: &RingCommand) -> Result<(), SubmitError>;
    fn aux_capacity(&self) -> usize;
}

/// Bind a published program to the current engine process without doing I/O
/// on the scheduler thread. Implementations must return a stable locator.
pub trait ProgramResolver: Send + Sync {
    fn localize(&self, reference: &[u8]) -> Result<Vec<u8>, String>;
}

#[cfg(feature = "pool")]
impl ProgramResolver for crate::distribution::Broker {
    fn localize(&self, reference: &[u8]) -> Result<Vec<u8>, String> {
        self.register(reference)
    }
}

pub const CONSTRAINT_COMPILE_NAME: &str = "constraint_compile";
pub const CONSTRAINT_PREPARE_NAME: &str = "constraint_prepare";

pub use keel_engine_protocol::schema_constants::constraint_flags_wire::{
    HOST_CURSOR as CONSTRAINT_FLAG_HOST_CURSOR, IN_SELF_LOOP as CONSTRAINT_FLAG_IN_SELF_LOOP,
};

type CompileKey = [u8; 32];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrepareTarget {
    pub req_id: u64,
    pub slot: u32,
    pub slot_gen: u32,
    pub committed_pos: u64,
    pub epoch: u32,
}

#[derive(Debug, PartialEq, Eq)]
pub enum ConstraintAuxEvent {
    Retired,
    CompileDone {
        req_ids: Vec<u64>,
        ok: bool,
        host_cursor: bool,
        in_self_loop: bool,
    },
    PrepareDone {
        target: PrepareTarget,
        ok: bool,
        cancelled: bool,
        in_self_loop: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActivateCompileStatus {
    NoCompile,
    Ready {
        ok: bool,
        host_cursor: bool,
        in_self_loop: bool,
    },
    Waiting,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrecompileEntry {
    Pending,
    Completed {
        key: CompileKey,
        ok: bool,
        host_cursor: bool,
    },
}

/// Keep cancellable work ordered without walking unrelated requests or
/// retaining cancelled payloads behind a blocked queue head.
struct AuxQueue<K, V> {
    order: BTreeMap<u64, (K, V)>,
    positions: HashMap<K, u64>,
}

impl<K, V> Default for AuxQueue<K, V> {
    fn default() -> Self {
        Self {
            order: BTreeMap::new(),
            positions: HashMap::new(),
        }
    }
}

impl<K: Copy + Eq + std::hash::Hash, V> AuxQueue<K, V> {
    fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    fn remove(&mut self, key: K) -> bool {
        self.positions
            .remove(&key)
            .and_then(|pos| self.order.remove(&pos))
            .is_some()
    }

    fn push_back(&mut self, key: K, value: V) {
        let pos = self.order.last_key_value().map_or(0, |(&last, _)| last + 1);
        if let Some(old) = self.positions.insert(key, pos) {
            self.order.remove(&old);
        }
        self.order.insert(pos, (key, value));
    }

    fn pop_front(&mut self) -> Option<(K, V)> {
        let (_, pair) = self.order.pop_first()?;
        self.positions.remove(&pair.0);
        Some(pair)
    }

    // Only used on ring backpressure immediately after popping the head.
    fn restore_front(&mut self, key: K, value: V) {
        let pos = self
            .order
            .first_key_value()
            .map_or(0, |(&next, _)| next - 1);
        self.positions.insert(key, pos);
        self.order.insert(pos, (key, value));
    }

    fn len(&self) -> usize {
        self.order.len()
    }
}

struct DeferredReplays {
    extra: Vec<u8>,
    tokens: HashMap<u64, Vec<u32>>,
}

struct InFlightCompile {
    key: CompileKey,
    submitted_at: Instant,
    cancel_sent: bool,
}

struct InFlightPrepare {
    target: PrepareTarget,
    submitted_at: Instant,
    cancel_sent: bool,
}

/// Owns one session's warmups, compile waiters, mask work and cancellation receipts.
/// Drive submissions and completions from the same owner as the sequence table.
#[derive(Default)]
pub struct ConstraintController {
    program_resolver: Option<Box<dyn ProgramResolver>>,
    negotiated_programs: bool,
    compile_schema_id: Option<u16>,
    prepare_schema_id: Option<u16>,
    queued_compiles: AuxQueue<CompileKey, Vec<u8>>,
    waiter_positions: HashMap<u64, (CompileKey, usize)>,
    reservation_limit: Option<usize>,
    compile_waiters: HashMap<CompileKey, Vec<u64>>,
    in_flight_compiles: HashMap<Ticket, InFlightCompile>,
    precompiles: HashMap<u64, PrecompileEntry>,
    deferred_replays: HashMap<CompileKey, DeferredReplays>,
    queued_prepares: AuxQueue<u64, PrepareTarget>,
    in_flight_prepares: HashMap<Ticket, InFlightPrepare>,
    // Cancelled tickets retain credit until retirement but leave the owner
    // index immediately, so a reused request or key gets a fresh generation.
    prepare_tickets: BTreeSet<(u64, Ticket)>,
    compile_tickets: HashMap<CompileKey, Ticket>,
    pending_cancels: AuxQueue<Ticket, CancelReason>,
    watch: BTreeSet<(Instant, Ticket)>,
    last_was_prepare: bool,
}

impl ConstraintController {
    /// Bind to the selected plan and exact descriptors of one engine session.
    /// On replacement, the caller must retire the previous session first.
    pub fn bind(
        &mut self,
        plan: &keel_engine_protocol::Plan,
        reg: &keel_engine_protocol::ExtensionRegistry,
    ) {
        self.reset();
        self.negotiated_programs = plan
            .generation
            .supports_constraints
            .iter()
            .any(|s| s == keel_engine_protocol::generation::COMPILED_CONSTRAINT);
        self.reservation_limit = Some(plan.limits.max_active_requests as usize);
        if plan.limits.max_aux_tasks == 0 || plan.aux.max_concurrency == 0 {
            self.compile_schema_id = None;
            self.prepare_schema_id = None;
            return;
        }
        let descriptors = keel_engine_protocol::std_extension_descriptors();
        let resolve = |name: &str| {
            let d = descriptors.iter().find(|d| d.name == name)?;
            reg.lookup(&d.namespace, &d.name, d.scope, d.direction)
                .filter(|&id| reg.get(id) == Some(d))
        };
        self.compile_schema_id = resolve(CONSTRAINT_COMPILE_NAME);
        self.prepare_schema_id = resolve(CONSTRAINT_PREPARE_NAME);
    }

    pub fn reset(&mut self) {
        self.queued_compiles = AuxQueue::default();
        self.waiter_positions.clear();
        self.compile_waiters.clear();
        self.in_flight_compiles.clear();
        self.precompiles.clear();
        self.deferred_replays.clear();
        self.queued_prepares = AuxQueue::default();
        self.in_flight_prepares.clear();
        self.pending_cancels = AuxQueue::default();
        self.prepare_tickets.clear();
        self.compile_tickets.clear();
        self.watch.clear();
        self.last_was_prepare = false;
    }

    pub fn is_idle(&self) -> bool {
        self.in_flight_compiles.is_empty()
            && self.in_flight_prepares.is_empty()
            && self.queued_compiles.is_empty()
            && self.queued_prepares.is_empty()
            && self.precompiles.is_empty()
    }

    fn track_compile(&mut self, ticket: Ticket, entry: InFlightCompile) {
        self.compile_tickets.insert(entry.key, ticket);
        self.watch.insert((entry.submitted_at, ticket));
        self.in_flight_compiles.insert(ticket, entry);
    }

    fn track_prepare(&mut self, ticket: Ticket, entry: InFlightPrepare) {
        self.prepare_tickets.insert((entry.target.req_id, ticket));
        self.watch.insert((entry.submitted_at, ticket));
        self.in_flight_prepares.insert(ticket, entry);
    }

    pub fn oldest_in_flight(&self) -> Option<(Instant, Ticket)> {
        self.watch.first().copied()
    }

    pub fn task_kind(&self, ticket: Ticket) -> Option<&'static str> {
        if let Some(entry) = self.in_flight_compiles.get(&ticket) {
            Some(if entry.cancel_sent {
                "compile_cancel"
            } else {
                "constraint_compile"
            })
        } else {
            self.in_flight_prepares
                .contains_key(&ticket)
                .then_some("constraint_prepare")
        }
    }

    fn cancel_compile(
        &mut self,
        ticket: Ticket,
        reason: CancelReason,
        now: Instant,
    ) -> Option<CompileKey> {
        let entry = self.in_flight_compiles.get_mut(&ticket)?;
        if entry.cancel_sent {
            return None;
        }
        entry.cancel_sent = true;
        self.watch.remove(&(entry.submitted_at, ticket));
        entry.submitted_at = now;
        self.watch.insert((now, ticket));
        self.compile_tickets.remove(&entry.key);
        self.pending_cancels.push_back(ticket, reason);
        Some(entry.key)
    }

    /// Compilation owns only inline metadata. Fail this generation of waiters,
    /// keeping the ticket and its credit fenced until the cancellation retires.
    pub fn expire_compile(&mut self, ticket: Ticket, now: Instant) -> Option<Vec<u64>> {
        let key = self.cancel_compile(ticket, CancelReason::DeadlineExceeded, now)?;
        let mut waiters = self.compile_waiters.remove(&key).unwrap_or_default();
        self.deferred_replays.remove(&key);
        waiters.retain(|id| {
            self.waiter_positions.remove(id);
            // A speculative reservation can retry at activation. An active
            // request must fence its early chunks without sampling.
            self.precompiles.remove(id).is_none()
        });
        Some(waiters)
    }

    pub fn supports_async_compile(&self) -> bool {
        self.compile_schema_id.is_some()
    }

    pub fn supports_async_prepare(&self) -> bool {
        self.prepare_schema_id.is_some()
    }

    pub fn has_program_resolver(&self) -> bool {
        self.program_resolver.is_some()
    }

    pub fn set_program_resolver(&mut self, resolver: Option<Box<dyn ProgramResolver>>) {
        self.program_resolver = resolver;
    }

    fn encode_compile_payload(
        &self,
        extra: &[u8],
        replay_tokens: &[u32],
    ) -> Option<(CompileKey, Vec<u8>)> {
        if extra.is_empty() {
            return None;
        }
        let options = GenerationOptions::decode(extra).ok()?;
        let constraint = options.constraint?;
        let encoded = constraint.encode().ok()?;
        let replay = &replay_tokens[..replay_tokens.len().min(16)];
        let locator = match options.compiled {
            None => Vec::new(),
            Some(_) if !self.negotiated_programs => return None,
            Some(reference) => {
                let locator = self.program_resolver.as_ref()?.localize(&reference).ok()?;
                if locator.is_empty()
                    || locator.len() > keel_engine_protocol::generation::MAX_LOCAL_LOCATOR
                {
                    return None;
                }
                locator
            }
        };
        let mut metadata = Vec::with_capacity(8 + replay.len() * 4 + locator.len() + encoded.len());
        metadata.extend_from_slice(&(replay.len() as u32).to_le_bytes());
        metadata.extend_from_slice(&(locator.len() as u32).to_le_bytes());
        for &tok in replay {
            metadata.extend_from_slice(&tok.to_le_bytes());
        }
        metadata.extend_from_slice(&locator);
        metadata.extend_from_slice(&encoded);
        let key = sha256(&metadata);
        Some((key, metadata))
    }

    fn enqueue_compile_keyed(&mut self, req_id: u64, key: CompileKey, metadata: Vec<u8>) {
        if self.waiter_positions.contains_key(&req_id) {
            return;
        }
        self.compile_waiters.entry(key).or_insert_with(|| {
            self.queued_compiles.push_back(key, metadata);
            Vec::new()
        });
        self.join_compile(req_id, key);
    }

    fn join_compile(&mut self, req_id: u64, key: CompileKey) {
        let waiters = self.compile_waiters.get_mut(&key).expect("queued compile");
        self.waiter_positions.insert(req_id, (key, waiters.len()));
        waiters.push(req_id);
    }

    /// Enqueues async compilation if the engine advertises `std.constraint_compile`
    /// and `extra` contains a `std.constraint`. Returns `true` when the sequence must
    /// wait in `Phase::Loading` until compilation finishes.
    pub fn enqueue_compile(&mut self, req_id: u64, extra: &[u8], replay_tokens: &[u32]) -> bool {
        if !self.supports_async_compile() {
            return false;
        }
        let Some((key, metadata)) = self.encode_compile_payload(extra, replay_tokens) else {
            return false;
        };
        self.enqueue_compile_keyed(req_id, key, metadata);
        true
    }

    /// Starts early schema compilation with `replay_tokens = []` during P->D handoff
    /// reservation so Decode's cold compile overlaps with Prefill execution.
    pub fn enqueue_precompile(&mut self, req_id: u64, extra: &[u8]) -> bool {
        if !self.supports_async_compile() {
            return false;
        }
        if self.precompiles.contains_key(&req_id) {
            return true;
        }
        // A reservation only warms the cache. A saturated replica can still
        // admit the sequence later through the normal active compile path.
        if self
            .reservation_limit
            .is_some_and(|limit| self.precompiles.len() >= limit)
            || self.waiter_positions.contains_key(&req_id)
        {
            return false;
        }
        let Some((key, metadata)) = self.encode_compile_payload(extra, &[]) else {
            return false;
        };
        self.enqueue_compile_keyed(req_id, key, metadata);
        self.precompiles.insert(req_id, PrecompileEntry::Pending);
        true
    }

    fn defer_replay(&mut self, req_id: u64, extra: &[u8], replay: &[u32]) {
        if replay.is_empty() {
            return;
        }
        // Only the constraint in extra participates in compilation. Keep one
        // copy for the group and each waiter's wire-sized token prefix.
        let key = self.waiter_positions[&req_id].0;
        let group = self
            .deferred_replays
            .entry(key)
            .or_insert_with(|| DeferredReplays {
                extra: extra.to_vec(),
                tokens: HashMap::new(),
            });
        group
            .tokens
            .insert(req_id, replay[..replay.len().min(16)].to_vec());
    }

    /// A successful speculative compile warms the engine cache but does not
    /// convey a lease lifetime. Revalidate once on activation, including device
    /// plans, so a delayed handoff cannot rely on expired admission state.
    pub fn activate_compile(
        &mut self,
        req_id: u64,
        extra: &[u8],
        replay_tokens: &[u32],
    ) -> ActivateCompileStatus {
        match self.precompiles.remove(&req_id) {
            Some(PrecompileEntry::Pending) => {
                // A replay group can share metadata only while activation and
                // reservation agree on the exact constraint bytes.
                if self
                    .encode_compile_payload(extra, &[])
                    .is_none_or(|(key, _)| key != self.waiter_positions[&req_id].0)
                {
                    self.on_seq_end(req_id, CancelReason::Error);
                    return ActivateCompileStatus::Ready {
                        ok: false,
                        host_cursor: false,
                        in_self_loop: false,
                    };
                }
                self.defer_replay(req_id, extra, replay_tokens);
                ActivateCompileStatus::Waiting
            }
            Some(PrecompileEntry::Completed {
                key,
                ok,
                host_cursor,
            }) => {
                // Check the reserved declaration independently of the handoff
                // token. Device plans can share a revalidation across tokens.
                let Some((key, metadata)) = ok
                    .then(|| self.encode_compile_payload(extra, &[]))
                    .flatten()
                    .filter(|(current, _)| *current == key)
                    .and_then(|encoded| {
                        if host_cursor && !replay_tokens.is_empty() {
                            self.encode_compile_payload(extra, replay_tokens)
                        } else {
                            Some(encoded)
                        }
                    })
                else {
                    return ActivateCompileStatus::Ready {
                        ok: false,
                        host_cursor: false,
                        in_self_loop: false,
                    };
                };
                self.enqueue_compile_keyed(req_id, key, metadata);
                if !host_cursor {
                    self.defer_replay(req_id, extra, replay_tokens);
                }
                ActivateCompileStatus::Waiting
            }
            None if self.enqueue_compile(req_id, extra, replay_tokens) => {
                ActivateCompileStatus::Waiting
            }
            None if GenerationOptions::is_program_envelope(extra) => ActivateCompileStatus::Ready {
                ok: false,
                host_cursor: false,
                in_self_loop: false,
            },
            None => ActivateCompileStatus::NoCompile,
        }
    }

    pub fn cancel_precompile(&mut self, req_id: u64, reason: CancelReason) {
        if self.precompiles.contains_key(&req_id) {
            self.on_seq_end(req_id, reason);
        }
    }

    pub fn drain_precompiles(&mut self) {
        // Admission is closed. Activated waiters still own their compile and replay.
        let reservations: Vec<_> = self.precompiles.keys().copied().collect();
        for id in reservations {
            self.on_seq_end(id, CancelReason::Drain);
        }
    }

    /// Enqueues an async next-mask preparation for a host-cursor slot.
    pub fn enqueue_prepare(&mut self, target: PrepareTarget) -> bool {
        if !self.supports_async_prepare() {
            return false;
        }
        self.queued_prepares.push_back(target.req_id, target);
        true
    }

    pub fn drop_queued_prepare(&mut self, req_id: u64) {
        self.queued_prepares.remove(req_id);
    }

    pub fn cancel_in_flight_prepare(&mut self, req_id: u64, reason: CancelReason) {
        let owned = (req_id, Ticket(0))..=(req_id, Ticket(u64::MAX));
        while let Some(&key) = self.prepare_tickets.range(owned.clone()).next() {
            self.prepare_tickets.remove(&key);
            let ticket = key.1;
            let entry = self
                .in_flight_prepares
                .get_mut(&ticket)
                .expect("indexed mask");
            entry.cancel_sent = true;
            self.pending_cancels.push_back(ticket, reason);
        }
    }

    pub fn on_seq_end(&mut self, req_id: u64, reason: CancelReason) {
        self.precompiles.remove(&req_id);
        self.drop_queued_prepare(req_id);
        self.cancel_in_flight_prepare(req_id, reason);
        let Some((key, pos)) = self.waiter_positions.remove(&req_id) else {
            return;
        };
        if let Some(group) = self.deferred_replays.get_mut(&key) {
            group.tokens.remove(&req_id);
            if group.tokens.is_empty() {
                self.deferred_replays.remove(&key);
            }
        }
        let waiters = self.compile_waiters.get_mut(&key).expect("indexed compile");
        waiters.swap_remove(pos);
        if let Some(moved) = waiters.get(pos) {
            self.waiter_positions
                .get_mut(moved)
                .expect("indexed waiter")
                .1 = pos;
        }
        if !waiters.is_empty() {
            return;
        }
        // Detach this generation before another request reuses the key.
        self.compile_waiters.remove(&key);
        if self.queued_compiles.remove(key) {
            return;
        }
        if let Some(&ticket) = self.compile_tickets.get(&key) {
            self.cancel_compile(ticket, reason, Instant::now());
        }
    }

    pub fn flush_cancels(&mut self, client: &mut impl AuxPort) -> Result<(), Lost> {
        while let Some((ticket, reason)) = self.pending_cancels.pop_front() {
            if !self.in_flight_compiles.contains_key(&ticket)
                && !self.in_flight_prepares.contains_key(&ticket)
            {
                continue;
            }
            let cmd = RingCommand::AuxCancel(AuxCancel { ticket, reason });
            match client.submit_command(&cmd) {
                Ok(()) => {}
                Err(SubmitError::Full) => {
                    self.pending_cancels.restore_front(ticket, reason);
                    return Ok(());
                }
                Err(SubmitError::Lost(lost)) => return Err(lost),
                Err(SubmitError::Invalid(reason)) => {
                    return Err(Lost {
                        reason: format!("constraint aux cancel failed: {reason}"),
                    });
                }
            }
        }
        Ok(())
    }

    /// Flushes queued cancels, prepares, and compile `AuxSubmit` commands without blocking text steps.
    pub fn drive_submits(
        &mut self,
        client: &mut impl AuxPort,
        other_aux_in_flight: usize,
    ) -> Result<(), Lost> {
        self.flush_cancels(client)?;
        let max_aux = client.aux_capacity();
        let mut in_flight = other_aux_in_flight.saturating_add(self.watch.len());
        // Share a burst and alternate single credits. Continuous mask work
        // must leave a turn for newly admitted requests to compile.
        // Do not reserve the last free mask credit for a compile that
        // already reached its own limit.
        let compile_limit = if self.supports_async_prepare() && max_aux > 1 {
            max_aux - 1
        } else {
            max_aux
        };
        let reserve_compile = self.in_flight_compiles.len() < compile_limit
            && !self.queued_compiles.is_empty()
            && (self.last_was_prepare || max_aux.saturating_sub(in_flight) > 1);
        let prepare_limit = max_aux.saturating_sub(usize::from(reserve_compile));
        if let Some(schema_id) = self.prepare_schema_id {
            while in_flight < prepare_limit {
                let Some((_, target)) = self.queued_prepares.pop_front() else {
                    break;
                };
                let ticket = match client.next_ticket() {
                    Ok(t) => t,
                    Err(SubmitError::Full) => {
                        self.queued_prepares.restore_front(target.req_id, target);
                        return Ok(());
                    }
                    Err(err) => {
                        return Err(Lost {
                            reason: err.to_string(),
                        });
                    }
                };
                let mut meta = [0u8; 16];
                meta[0..4].copy_from_slice(&target.slot.to_le_bytes());
                meta[4..8].copy_from_slice(&target.slot_gen.to_le_bytes());
                meta[8..16].copy_from_slice(&target.committed_pos.to_le_bytes());
                let cmd = RingCommand::AuxSubmit(AuxSubmit {
                    ticket,
                    task_schema_id: schema_id,
                    flags: 0,
                    input_slices: Vec::new(),
                    output_grants: Vec::new(),
                    artifact_keys: vec![ArtifactKey {
                        artifact_id: meta,
                        content_digest: sha256(&meta),
                        scope_digest: [0; 16],
                        encoder_digest: [0; 16],
                    }],
                    dependencies: Vec::new(),
                    metadata: meta.to_vec(),
                    ext: Vec::new(),
                });
                match client.submit_command(&cmd) {
                    Ok(()) => {
                        self.last_was_prepare = true;
                        self.track_prepare(
                            ticket,
                            InFlightPrepare {
                                target,
                                submitted_at: Instant::now(),
                                cancel_sent: false,
                            },
                        );
                        in_flight += 1;
                    }
                    Err(SubmitError::Full) => {
                        self.queued_prepares.restore_front(target.req_id, target);
                        return Ok(());
                    }
                    Err(SubmitError::Lost(lost)) => return Err(lost),
                    Err(SubmitError::Invalid(reason)) => {
                        return Err(Lost {
                            reason: format!("constraint_prepare submit failed: {reason}"),
                        });
                    }
                }
            }
        }
        if let Some(schema_id) = self.compile_schema_id {
            while in_flight < max_aux && self.in_flight_compiles.len() < compile_limit {
                let Some((key, metadata)) = self.queued_compiles.pop_front() else {
                    break;
                };
                // Drop queued compile if every waiting sequence was already cancelled.
                if self.compile_waiters.get(&key).is_none_or(Vec::is_empty) {
                    self.compile_waiters.remove(&key);
                    continue;
                }
                let ticket = match client.next_ticket() {
                    Ok(t) => t,
                    Err(SubmitError::Full) => {
                        self.queued_compiles.restore_front(key, metadata);
                        return Ok(());
                    }
                    Err(err) => {
                        return Err(Lost {
                            reason: err.to_string(),
                        });
                    }
                };
                let mut artifact_id = [0u8; 16];
                artifact_id.copy_from_slice(&key[..16]);
                let cmd = RingCommand::AuxSubmit(AuxSubmit {
                    ticket,
                    task_schema_id: schema_id,
                    flags: 0,
                    input_slices: Vec::new(),
                    output_grants: Vec::new(),
                    artifact_keys: vec![ArtifactKey {
                        artifact_id,
                        content_digest: key,
                        scope_digest: [0; 16],
                        encoder_digest: [0; 16],
                    }],
                    dependencies: Vec::new(),
                    metadata,
                    ext: Vec::new(),
                });
                match client.submit_command(&cmd) {
                    Ok(()) => {
                        self.last_was_prepare = false;
                        self.track_compile(
                            ticket,
                            InFlightCompile {
                                key,
                                submitted_at: Instant::now(),
                                cancel_sent: false,
                            },
                        );
                        in_flight += 1;
                    }
                    Err(SubmitError::Full) => {
                        let RingCommand::AuxSubmit(submit) = cmd else {
                            unreachable!()
                        };
                        self.queued_compiles.restore_front(key, submit.metadata);
                        return Ok(());
                    }
                    Err(SubmitError::Lost(lost)) => return Err(lost),
                    Err(SubmitError::Invalid(reason)) => {
                        return Err(Lost {
                            reason: format!("constraint_compile submit failed: {reason}"),
                        });
                    }
                }
            }
        }
        Ok(())
    }

    pub fn take_aux_done(&mut self, done: &AuxDone) -> Option<ConstraintAuxEvent> {
        if let Some(entry) = self.in_flight_compiles.remove(&done.ticket) {
            self.watch.remove(&(entry.submitted_at, done.ticket));
            if entry.cancel_sent {
                self.pending_cancels.remove(done.ticket);
                return Some(ConstraintAuxEvent::Retired);
            }
            self.compile_tickets.remove(&entry.key);
            let raw_waiters = self.compile_waiters.remove(&entry.key).unwrap_or_default();
            let deferred = self.deferred_replays.remove(&entry.key);
            let item = done.items.first();
            let ok = item.is_some_and(|i| {
                done.items.len() == 1
                    && i.status == AuxItemStatus::Ok
                    && i.flags & !(CONSTRAINT_FLAG_HOST_CURSOR | CONSTRAINT_FLAG_IN_SELF_LOOP) == 0
                    && i.flags != CONSTRAINT_FLAG_IN_SELF_LOOP
            });
            let flags = item.map_or(0, |i| i.flags);
            let host_cursor = ok && (flags & CONSTRAINT_FLAG_HOST_CURSOR) != 0;
            let in_self_loop = ok && host_cursor && (flags & CONSTRAINT_FLAG_IN_SELF_LOOP) != 0;
            let mut ready_req_ids = Vec::with_capacity(raw_waiters.len());
            // A single receipt can wake thousands of handoffs. Hash the
            // declaration once per distinct replay in this compile group.
            let mut replays = HashMap::new();
            let mut replay_failed = false;
            for req_id in raw_waiters {
                self.waiter_positions.remove(&req_id);
                if let Some(pre) = self.precompiles.get_mut(&req_id) {
                    *pre = PrecompileEntry::Completed {
                        key: entry.key,
                        ok,
                        host_cursor,
                    };
                } else if host_cursor
                    && let Some(group) = &deferred
                    && let Some(tokens) = group.tokens.get(&req_id)
                {
                    if let Some(&key) = replays.get(tokens) {
                        self.join_compile(req_id, key);
                    } else if let Some((key, metadata)) =
                        self.encode_compile_payload(&group.extra, tokens)
                    {
                        replays.insert(tokens, key);
                        self.enqueue_compile_keyed(req_id, key, metadata);
                    } else {
                        // Never authorize an unreplayed cursor on a codec failure.
                        replay_failed = true;
                        ready_req_ids.push(req_id);
                    }
                } else {
                    ready_req_ids.push(req_id);
                }
            }
            return Some(ConstraintAuxEvent::CompileDone {
                req_ids: ready_req_ids,
                ok: ok && !replay_failed,
                host_cursor: host_cursor && !replay_failed,
                in_self_loop: in_self_loop && !replay_failed,
            });
        }
        if let Some(entry) = self.in_flight_prepares.remove(&done.ticket) {
            self.watch.remove(&(entry.submitted_at, done.ticket));
            if entry.cancel_sent {
                self.pending_cancels.remove(done.ticket);
                return Some(ConstraintAuxEvent::Retired);
            }
            self.prepare_tickets
                .remove(&(entry.target.req_id, done.ticket));
            let item = done.items.first();
            let ok = item.is_some_and(|i| {
                done.items.len() == 1
                    && i.status == AuxItemStatus::Ok
                    && i.flags & !CONSTRAINT_FLAG_IN_SELF_LOOP == 0
            });
            let cancelled = done.items.len() == 1
                && item.is_some_and(|i| i.status == AuxItemStatus::Cancelled && i.flags == 0);
            let in_self_loop = ok
                && !cancelled
                && item.is_some_and(|i| (i.flags & CONSTRAINT_FLAG_IN_SELF_LOOP) != 0);
            return Some(ConstraintAuxEvent::PrepareDone {
                target: entry.target,
                ok,
                cancelled,
                in_self_loop,
            });
        }
        None
    }

    #[cfg(test)]
    fn insert_test_inflight_prepare(
        &mut self,
        ticket: Ticket,
        target: PrepareTarget,
        submitted_at: Instant,
    ) {
        self.track_prepare(
            ticket,
            InFlightPrepare {
                target,
                submitted_at,
                cancel_sent: false,
            },
        );
    }

    #[cfg(test)]
    fn enable_test_schemas(&mut self) {
        self.compile_schema_id = Some(90);
        self.prepare_schema_id = Some(91);
    }

    pub fn queued_prepare_count(&self) -> usize {
        self.queued_prepares.len()
    }

    pub fn queued_compile_count(&self) -> usize {
        self.queued_compiles.len()
    }

    pub fn has_precompile(&self, req_id: u64) -> bool {
        self.precompiles.contains_key(&req_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_engine_protocol::{
        AuxItemResult, ConstraintActivation, ConstraintFormat, StdConstraint,
    };

    fn constraint_extra(schema: &str) -> Vec<u8> {
        let opts = GenerationOptions {
            constraint: Some(StdConstraint {
                format: ConstraintFormat::JsonSchema,
                activation: ConstraintActivation::Immediate,
                payload: schema.to_string(),
                trigger_token_ids: Vec::new(),
                bound_token_id: None,
                fallback: None,
                digest: [0; 16],
            }),
            ..Default::default()
        };
        opts.encode().expect("encode generation options")
    }

    #[test]
    fn a_full_port_preserves_shared_work_and_cancelled_waiters_do_not_resume() {
        #[derive(Default)]
        struct Port {
            ticket: u64,
            submitted: Vec<Ticket>,
        }
        impl AuxPort for Port {
            fn next_ticket(&mut self) -> Result<Ticket, SubmitError> {
                self.ticket += 1;
                Ok(Ticket(self.ticket))
            }

            fn submit_command(&mut self, command: &RingCommand) -> Result<(), SubmitError> {
                let RingCommand::AuxSubmit(submit) = command else {
                    panic!("unexpected cancel")
                };
                if self.ticket == 1 {
                    return Err(SubmitError::Full);
                }
                self.submitted.push(submit.ticket);
                Ok(())
            }

            fn aux_capacity(&self) -> usize {
                1
            }
        }

        let mut ctrl = ConstraintController::default();
        ctrl.enable_test_schemas();
        let mut port = Port::default();
        let extra = constraint_extra(r#"{"type":"string"}"#);
        for id in [13, 19] {
            assert!(ctrl.enqueue_compile(id, &extra, &[]));
        }
        ctrl.drive_submits(&mut port, 0).unwrap();
        assert_eq!(ctrl.queued_compile_count(), 1);
        assert!(ctrl.oldest_in_flight().is_none());
        ctrl.on_seq_end(13, CancelReason::Drain);
        ctrl.drive_submits(&mut port, 0).unwrap();
        assert_eq!(port.submitted, [Ticket(2)]);
        let receipt = AuxDone {
            ticket: Ticket(2),
            readers_released: true,
            items: vec![AuxItemResult {
                artifact_id: [0; 16],
                flags: 0,
                status: AuxItemStatus::Ok,
                fault_code: 0,
                valid_offset: 0,
                valid_bytes: 0,
            }],
            ext: vec![],
        };
        assert_eq!(
            ctrl.take_aux_done(&receipt),
            Some(ConstraintAuxEvent::CompileDone {
                req_ids: vec![19],
                ok: true,
                host_cursor: false,
                in_self_loop: false,
            })
        );
        assert!(ctrl.take_aux_done(&receipt).is_none());
        assert!(ctrl.is_idle());
    }

    #[test]
    fn cancellation_burst_preserves_live_waiters_and_fifo() {
        for shared in [true, false] {
            let mut ctrl = ConstraintController::default();
            let key = |id: u64| {
                let mut key = [0; 32];
                if !shared {
                    key[..8].copy_from_slice(&id.to_le_bytes());
                }
                key
            };
            for id in 0..4096 {
                ctrl.enqueue_compile_keyed(id, key(id), vec![]);
            }
            for id in (0..4096).step_by(2) {
                ctrl.on_seq_end(id, CancelReason::Drain);
            }
            assert_eq!(ctrl.waiter_positions.len(), 2048);
            assert_eq!(ctrl.queued_compile_count(), if shared { 1 } else { 2048 });
            for id in (1..4096).rev().step_by(2) {
                let (k, pos) = ctrl.waiter_positions[&id];
                assert_eq!(ctrl.compile_waiters[&k][pos], id);
                assert_eq!(
                    ctrl.queued_compiles.order.first_key_value().unwrap().1.0,
                    key(1)
                );
                ctrl.on_seq_end(id, CancelReason::Drain);
            }
            assert!(ctrl.is_idle());
            assert!(ctrl.waiter_positions.is_empty());
            assert!(ctrl.compile_waiters.is_empty());
        }
    }

    #[test]
    fn saturated_reservations_still_admit_live_work_and_recover_after_cancel() {
        let mut ctrl = ConstraintController {
            reservation_limit: Some(2),
            ..Default::default()
        };
        ctrl.enable_test_schemas();
        let extra = constraint_extra(r#"{"type":"string"}"#);
        for id in [1, 2, 2] {
            assert!(ctrl.enqueue_precompile(id, &extra));
        }
        assert!(!ctrl.enqueue_precompile(3, &extra));
        assert_eq!(
            ctrl.activate_compile(3, &extra, &[12]),
            ActivateCompileStatus::Waiting
        );
        assert_eq!(ctrl.queued_compile_count(), 2);
        ctrl.cancel_precompile(1, CancelReason::ClientDisconnected);
        assert!(ctrl.enqueue_precompile(4, &extra));
        ctrl.drain_precompiles();
        assert_eq!(ctrl.queued_compile_count(), 1);
        ctrl.on_seq_end(3, CancelReason::Drain);
        assert!(ctrl.is_idle());
    }

    #[test]
    fn mask_replacements_and_ring_backpressure_keep_only_the_latest_epoch() {
        let mut ctrl = ConstraintController::default();
        ctrl.enable_test_schemas();
        let target = |req_id, epoch| PrepareTarget {
            req_id,
            epoch,
            slot: req_id as u32,
            slot_gen: 1,
            committed_pos: 7,
        };
        for req in [1, 2, 3] {
            assert!(ctrl.enqueue_prepare(target(req, 1)));
        }
        let (req, head) = ctrl.queued_prepares.pop_front().unwrap();
        ctrl.queued_prepares.restore_front(req, head);
        ctrl.drop_queued_prepare(2);
        assert!(ctrl.enqueue_prepare(target(3, 2)));
        assert_eq!(ctrl.queued_prepares.pop_front(), Some((1, target(1, 1))));
        assert_eq!(ctrl.queued_prepares.pop_front(), Some((3, target(3, 2))));
        assert!(ctrl.is_idle());
    }

    #[test]
    fn mismatched_activation_cannot_supply_replay_metadata_to_a_peer() {
        let mut ctrl = ConstraintController::default();
        ctrl.enable_test_schemas();
        let extra = constraint_extra(r#"{"type":"string"}"#);
        for id in [1, 2] {
            assert!(ctrl.enqueue_precompile(id, &extra));
        }
        let wrong = constraint_extra(r#"{"type":"boolean"}"#);
        assert!(matches!(
            ctrl.activate_compile(1, &wrong, &[1]),
            ActivateCompileStatus::Ready { ok: false, .. }
        ));
        assert_eq!(
            ctrl.activate_compile(2, &extra, &[2]),
            ActivateCompileStatus::Waiting
        );
        let group = ctrl.deferred_replays.values().next().unwrap();
        assert_eq!(group.extra, extra);
        assert_eq!(group.tokens.len(), 1);
        assert_eq!(group.tokens[&2], [2]);
        ctrl.on_seq_end(2, CancelReason::Drain);
        assert!(ctrl.is_idle());
    }

    #[test]
    fn device_revalidation_coalesces_and_failure_does_not_loop() {
        let mut ctrl = ConstraintController::default();
        ctrl.enable_test_schemas();
        let extra = constraint_extra(r#"{"type":"boolean"}"#);
        for id in [1, 2] {
            assert!(ctrl.enqueue_precompile(id, &extra));
        }
        let finish = |ctrl: &mut ConstraintController, ticket, status| {
            let (key, metadata) = ctrl.queued_compiles.pop_front().unwrap();
            assert_eq!(&metadata[..4], &[0; 4]);
            ctrl.track_compile(
                ticket,
                InFlightCompile {
                    key,
                    submitted_at: Instant::now(),
                    cancel_sent: false,
                },
            );
            ctrl.take_aux_done(&AuxDone {
                ticket,
                readers_released: true,
                items: vec![AuxItemResult {
                    artifact_id: [0; 16],
                    status,
                    fault_code: 0,
                    valid_offset: 0,
                    flags: 0,
                    valid_bytes: 0,
                }],
                ext: vec![],
            })
            .unwrap()
        };
        finish(&mut ctrl, Ticket(1), AuxItemStatus::Ok);
        for id in [1, 2] {
            assert_eq!(
                ctrl.activate_compile(id, &extra, &[id as u32]),
                ActivateCompileStatus::Waiting
            );
        }
        assert_eq!(ctrl.queued_compile_count(), 1);
        assert_eq!(ctrl.deferred_replays.len(), 1);
        assert_eq!(
            ctrl.deferred_replays.values().next().unwrap().tokens.len(),
            2
        );
        ctrl.on_seq_end(1, CancelReason::ClientDisconnected);
        assert_eq!(
            ctrl.deferred_replays.values().next().unwrap().tokens.len(),
            1
        );
        assert_eq!(
            finish(&mut ctrl, Ticket(2), AuxItemStatus::Failed),
            ConstraintAuxEvent::CompileDone {
                req_ids: vec![2],
                ok: false,
                host_cursor: false,
                in_self_loop: false,
            }
        );
        assert!(ctrl.deferred_replays.is_empty());
        assert!(ctrl.is_idle());
    }

    #[test]
    fn compile_deadline_isolates_reservations_and_fences_late_completion() {
        let mut ctrl = ConstraintController::default();
        ctrl.enable_test_schemas();
        let extra = constraint_extra(r#"{"type":"object"}"#);
        assert!(ctrl.enqueue_precompile(246, &extra));
        assert!(ctrl.enqueue_compile(247, &extra, &[]));
        let (key, _) = ctrl.queued_compiles.pop_front().unwrap();
        let ticket = Ticket(2282);
        let now = Instant::now();
        ctrl.track_compile(
            ticket,
            InFlightCompile {
                key,
                submitted_at: now - std::time::Duration::from_secs(60),
                cancel_sent: false,
            },
        );
        assert_eq!(ctrl.expire_compile(ticket, now), Some(vec![247]));
        assert_eq!(ctrl.oldest_in_flight(), Some((now, ticket)));
        assert_eq!(
            ctrl.pending_cancels.order.values().next(),
            Some(&(ticket, CancelReason::DeadlineExceeded))
        );
        assert_eq!(ctrl.expire_compile(ticket, now), None);
        assert_eq!(
            ctrl.activate_compile(246, &extra, &[]),
            ActivateCompileStatus::Waiting
        );
        assert!(ctrl.enqueue_precompile(248, &extra));
        assert_eq!(
            ctrl.take_aux_done(&AuxDone {
                ticket,
                readers_released: true,
                items: vec![],
                ext: vec![],
            }),
            Some(ConstraintAuxEvent::Retired)
        );
        assert_eq!(ctrl.compile_waiters[&key], [246, 248]);
        assert!(ctrl.pending_cancels.is_empty());
    }

    #[test]
    fn coalesces_identical_compiles_and_separates_replay_tokens() {
        let mut ctrl = ConstraintController {
            compile_schema_id: Some(7),
            prepare_schema_id: Some(8),
            ..Default::default()
        };
        let extra = constraint_extra(r#"{"type":"object","properties":{"a":{"type":"integer"}}}"#);
        assert!(ctrl.enqueue_compile(10, &extra, &[]));
        assert!(ctrl.enqueue_compile(11, &extra, &[]));
        assert!(ctrl.enqueue_compile(12, &extra, &[42]));
        assert_eq!(ctrl.queued_compiles.len(), 2);

        let (key0, _) = ctrl.queued_compiles.pop_front().unwrap();
        let (key1, _) = ctrl.queued_compiles.pop_front().unwrap();
        let now = Instant::now();
        ctrl.track_compile(
            Ticket(1),
            InFlightCompile {
                key: key0,
                submitted_at: now,
                cancel_sent: false,
            },
        );
        ctrl.track_compile(
            Ticket(2),
            InFlightCompile {
                key: key1,
                submitted_at: now,
                cancel_sent: false,
            },
        );
        assert!(!ctrl.is_idle());
        assert_eq!(ctrl.oldest_in_flight(), Some((now, Ticket(1))));

        let ev0 = ctrl
            .take_aux_done(&AuxDone {
                ticket: Ticket(1),
                readers_released: true,
                items: vec![AuxItemResult {
                    artifact_id: [0; 16],
                    status: AuxItemStatus::Ok,
                    fault_code: 0,
                    valid_offset: 0,
                    flags: CONSTRAINT_FLAG_HOST_CURSOR,
                    valid_bytes: 0,
                }],
                ext: Vec::new(),
            })
            .expect("compile event");
        assert_eq!(
            ev0,
            ConstraintAuxEvent::CompileDone {
                req_ids: vec![10, 11],
                ok: true,
                host_cursor: true,
                in_self_loop: false,
            }
        );

        let ev1 = ctrl
            .take_aux_done(&AuxDone {
                ticket: Ticket(2),
                readers_released: true,
                items: vec![AuxItemResult {
                    artifact_id: [0; 16],
                    status: AuxItemStatus::Ok,
                    fault_code: 0,
                    valid_offset: 0,
                    flags: 0,
                    valid_bytes: 1,
                }],
                ext: Vec::new(),
            })
            .expect("compile event");
        assert_eq!(
            ev1,
            ConstraintAuxEvent::CompileDone {
                req_ids: vec![12],
                ok: true,
                host_cursor: false,
                in_self_loop: false,
            }
        );
    }

    #[test]
    fn on_seq_end_drops_cancelled_waiters_and_prepares() {
        let mut ctrl = ConstraintController {
            compile_schema_id: Some(7),
            prepare_schema_id: Some(8),
            ..Default::default()
        };
        let extra = constraint_extra(r#"{"type":"object"}"#);
        assert!(ctrl.enqueue_compile(1, &extra, &[]));
        assert!(ctrl.enqueue_compile(2, &extra, &[]));
        assert!(ctrl.enqueue_prepare(PrepareTarget {
            req_id: 1,
            slot: 3,
            slot_gen: 1,
            committed_pos: 5,
            epoch: 2,
        }));
        ctrl.on_seq_end(1, CancelReason::ClientDisconnected);
        assert!(ctrl.queued_prepares.is_empty());
        let (key, _) = ctrl.queued_compiles.order.first_key_value().unwrap().1;
        assert_eq!(ctrl.compile_waiters.get(key).unwrap(), &vec![2]);

        // Ending the last waiter prunes the unsubmitted compile too.
        ctrl.on_seq_end(2, CancelReason::ClientDisconnected);
        assert!(ctrl.queued_compiles.is_empty());
        assert!(ctrl.compile_waiters.is_empty());
    }

    #[test]
    fn on_seq_end_queues_aux_cancel_for_orphaned_inflight_tasks() {
        let mut ctrl = ConstraintController {
            compile_schema_id: Some(7),
            prepare_schema_id: Some(8),
            ..Default::default()
        };
        let extra = constraint_extra(r#"{"type":"object"}"#);
        assert!(ctrl.enqueue_compile(1, &extra, &[]));
        assert!(ctrl.enqueue_compile(2, &extra, &[]));
        let (key, _) = ctrl.queued_compiles.pop_front().unwrap();
        let t0 = Instant::now();
        ctrl.track_compile(
            Ticket(10),
            InFlightCompile {
                key,
                submitted_at: t0,
                cancel_sent: false,
            },
        );
        ctrl.track_prepare(
            Ticket(11),
            InFlightPrepare {
                target: PrepareTarget {
                    req_id: 1,
                    slot: 0,
                    slot_gen: 1,
                    committed_pos: 5,
                    epoch: 1,
                },
                submitted_at: t0,
                cancel_sent: false,
            },
        );
        assert!(!ctrl.is_idle());

        // Ending req 1 cancels its private prepare but keeps shared compile alive for req 2.
        ctrl.on_seq_end(1, CancelReason::ClientDisconnected);
        assert_eq!(
            ctrl.pending_cancels
                .order
                .values()
                .copied()
                .collect::<Vec<_>>(),
            vec![(Ticket(11), CancelReason::ClientDisconnected)]
        );

        // Ending req 2 orphans the shared compile and queues AuxCancel once.
        ctrl.on_seq_end(2, CancelReason::ClientDisconnected);
        assert_eq!(
            ctrl.pending_cancels
                .order
                .values()
                .copied()
                .collect::<Vec<_>>(),
            vec![
                (Ticket(11), CancelReason::ClientDisconnected),
                (Ticket(10), CancelReason::ClientDisconnected),
            ]
        );
    }

    #[test]
    fn draining_reservations_preserves_activated_compile_and_replay() {
        let mut ctrl = ConstraintController::default();
        ctrl.enable_test_schemas();
        let extra = constraint_extra(r#"{"type":"object"}"#);
        assert!(ctrl.enqueue_precompile(1, &extra));
        assert!(ctrl.enqueue_precompile(2, &extra));
        assert_eq!(
            ctrl.activate_compile(1, &extra, &[17]),
            ActivateCompileStatus::Waiting
        );
        ctrl.cancel_precompile(1, CancelReason::ClientDisconnected);
        ctrl.drain_precompiles();
        assert_eq!(
            ctrl.deferred_replays.values().next().unwrap().tokens[&1],
            [17]
        );
        assert_eq!(ctrl.compile_waiters.values().next().unwrap(), &[1]);
        assert!(!ctrl.has_precompile(2));
        ctrl.on_seq_end(1, CancelReason::Drain);
        assert!(ctrl.is_idle());
    }

    #[test]
    fn late_prepare_after_teardown_only_retires_the_ticket() {
        let mut ctrl = ConstraintController::default();
        let target = PrepareTarget {
            req_id: 1,
            slot: 0,
            slot_gen: 1,
            committed_pos: 5,
            epoch: 1,
        };
        ctrl.insert_test_inflight_prepare(Ticket(7), target, Instant::now());
        ctrl.on_seq_end(1, CancelReason::ClientDisconnected);
        assert_eq!(
            ctrl.take_aux_done(&AuxDone {
                ticket: Ticket(7),
                readers_released: true,
                items: vec![],
                ext: vec![],
            }),
            Some(ConstraintAuxEvent::Retired)
        );
        assert!(ctrl.is_idle());
    }

    #[test]
    fn cancelled_ticket_cannot_consume_new_waiters_for_the_same_schema() {
        let mut ctrl = ConstraintController::default();
        ctrl.enable_test_schemas();
        let extra = constraint_extra(r#"{"type":"object"}"#);
        assert!(ctrl.enqueue_precompile(1, &extra));
        assert!(!ctrl.is_idle());
        let (key, _) = ctrl.queued_compiles.pop_front().unwrap();
        ctrl.track_compile(
            Ticket(7),
            InFlightCompile {
                key,
                submitted_at: Instant::now(),
                cancel_sent: false,
            },
        );
        ctrl.cancel_precompile(1, CancelReason::ClientDisconnected);
        assert!(ctrl.enqueue_precompile(2, &extra));
        assert_eq!(ctrl.queued_compile_count(), 1);
        ctrl.take_aux_done(&AuxDone {
            ticket: Ticket(7),
            readers_released: true,
            items: vec![],
            ext: vec![],
        })
        .unwrap();
        assert_eq!(
            ctrl.activate_compile(2, &extra, &[]),
            ActivateCompileStatus::Waiting
        );
        assert_eq!(ctrl.compile_waiters[&key], [2]);
        ctrl.on_seq_end(2, CancelReason::ClientDisconnected);
        assert!(ctrl.is_idle());
    }

    #[test]
    fn decodes_flag_in_self_loop_for_compile_and_prepare() {
        let mut ctrl = ConstraintController {
            compile_schema_id: Some(7),
            prepare_schema_id: Some(8),
            ..Default::default()
        };
        let extra = constraint_extra(r#"{"type":"string"}"#);
        assert!(ctrl.enqueue_compile(10, &extra, &[]));
        let (key, _) = ctrl.queued_compiles.pop_front().unwrap();
        let now = Instant::now();
        ctrl.track_compile(
            Ticket(1),
            InFlightCompile {
                key,
                submitted_at: now,
                cancel_sent: false,
            },
        );
        let compile_ev = ctrl
            .take_aux_done(&AuxDone {
                ticket: Ticket(1),
                readers_released: true,
                items: vec![AuxItemResult {
                    artifact_id: [0; 16],
                    status: AuxItemStatus::Ok,
                    fault_code: 0,
                    valid_offset: 0,
                    flags: CONSTRAINT_FLAG_HOST_CURSOR | CONSTRAINT_FLAG_IN_SELF_LOOP,
                    valid_bytes: 0,
                }],
                ext: Vec::new(),
            })
            .expect("compile event");
        assert_eq!(
            compile_ev,
            ConstraintAuxEvent::CompileDone {
                req_ids: vec![10],
                ok: true,
                host_cursor: true,
                in_self_loop: true,
            }
        );

        let target = PrepareTarget {
            req_id: 10,
            slot: 2,
            slot_gen: 1,
            committed_pos: 16,
            epoch: 1,
        };
        ctrl.insert_test_inflight_prepare(Ticket(2), target, now);
        let prep_ev = ctrl
            .take_aux_done(&AuxDone {
                ticket: Ticket(2),
                readers_released: true,
                items: vec![AuxItemResult {
                    artifact_id: [0; 16],
                    status: AuxItemStatus::Ok,
                    fault_code: 0,
                    valid_offset: 0,
                    flags: CONSTRAINT_FLAG_IN_SELF_LOOP,
                    valid_bytes: 0,
                }],
                ext: Vec::new(),
            })
            .expect("prepare event");
        assert_eq!(
            prep_ev,
            ConstraintAuxEvent::PrepareDone {
                target,
                ok: true,
                cancelled: false,
                in_self_loop: true,
            }
        );
    }

    #[test]
    fn precompile_overlaps_handoff_coalesces_activate_and_cancels_cleanly() {
        let mut ctrl = ConstraintController {
            compile_schema_id: Some(7),
            prepare_schema_id: Some(8),
            ..Default::default()
        };
        let extra_plan =
            constraint_extra(r#"{"type":"object","properties":{"a":{"type":"integer"}}}"#);
        let extra_host =
            constraint_extra(r#"{"type":"object","additionalProperties":{"type":"string"}}"#);
        let now = Instant::now();

        // A completed warmup does not own a permanent engine admission lease.
        assert!(ctrl.enqueue_precompile(101, &extra_plan));
        assert!(ctrl.has_precompile(101));
        assert_eq!(ctrl.queued_compile_count(), 1);
        let (k1, _) = ctrl.queued_compiles.pop_front().unwrap();
        ctrl.track_compile(
            Ticket(10),
            InFlightCompile {
                key: k1,
                submitted_at: now,
                cancel_sent: false,
            },
        );
        let ev1 = ctrl
            .take_aux_done(&AuxDone {
                ticket: Ticket(10),
                readers_released: true,
                items: vec![AuxItemResult {
                    artifact_id: [0; 16],
                    status: AuxItemStatus::Ok,
                    fault_code: 0,
                    valid_offset: 0,
                    flags: 0,
                    valid_bytes: 0,
                }],
                ext: Vec::new(),
            })
            .expect("precompile done");
        assert_eq!(
            ev1,
            ConstraintAuxEvent::CompileDone {
                req_ids: Vec::new(),
                ok: true,
                host_cursor: false,
                in_self_loop: false,
            }
        );
        assert_eq!(
            ctrl.activate_compile(101, &extra_plan, &[77]),
            ActivateCompileStatus::Waiting
        );
        assert_eq!(ctrl.queued_compile_count(), 1);
        assert!(!ctrl.has_precompile(101));
        ctrl.on_seq_end(101, CancelReason::ClientDisconnected);

        // Case 2: Host-cursor pre-compile still in-flight when activate arrives with replay token ->
        // coalesces onto the in-flight ticket, then queues fast warm replay once precompile finishes.
        assert!(ctrl.enqueue_precompile(102, &extra_host));
        let (k2, _) = ctrl.queued_compiles.pop_front().unwrap();
        ctrl.track_compile(
            Ticket(11),
            InFlightCompile {
                key: k2,
                submitted_at: now,
                cancel_sent: false,
            },
        );
        assert_eq!(
            ctrl.activate_compile(102, &extra_host, &[88]),
            ActivateCompileStatus::Waiting
        );
        assert_eq!(ctrl.queued_compile_count(), 0);
        let ev2 = ctrl
            .take_aux_done(&AuxDone {
                ticket: Ticket(11),
                readers_released: true,
                items: vec![AuxItemResult {
                    artifact_id: [0; 16],
                    status: AuxItemStatus::Ok,
                    fault_code: 0,
                    valid_offset: 0,
                    flags: CONSTRAINT_FLAG_HOST_CURSOR,
                    valid_bytes: 0,
                }],
                ext: Vec::new(),
            })
            .expect("precompile done");
        assert_eq!(
            ev2,
            ConstraintAuxEvent::CompileDone {
                req_ids: Vec::new(),
                ok: true,
                host_cursor: true,
                in_self_loop: false,
            }
        );
        assert_eq!(ctrl.queued_compile_count(), 1);
        let (k2_replay, _) = ctrl.queued_compiles.pop_front().unwrap();
        ctrl.track_compile(
            Ticket(12),
            InFlightCompile {
                key: k2_replay,
                submitted_at: now,
                cancel_sent: false,
            },
        );
        let ev2_replay = ctrl
            .take_aux_done(&AuxDone {
                ticket: Ticket(12),
                readers_released: true,
                items: vec![AuxItemResult {
                    artifact_id: [0; 16],
                    status: AuxItemStatus::Ok,
                    fault_code: 0,
                    valid_offset: 0,
                    flags: CONSTRAINT_FLAG_HOST_CURSOR | CONSTRAINT_FLAG_IN_SELF_LOOP,
                    valid_bytes: 0,
                }],
                ext: Vec::new(),
            })
            .expect("replay done");
        assert_eq!(
            ev2_replay,
            ConstraintAuxEvent::CompileDone {
                req_ids: vec![102],
                ok: true,
                host_cursor: true,
                in_self_loop: true,
            }
        );

        // Case 3: Cancelled before activate cleans up precompile and queues AuxCancel cleanly.
        assert!(ctrl.enqueue_precompile(103, &extra_host));
        let (k3, _) = ctrl.queued_compiles.pop_front().unwrap();
        ctrl.track_compile(
            Ticket(13),
            InFlightCompile {
                key: k3,
                submitted_at: now,
                cancel_sent: false,
            },
        );
        ctrl.cancel_precompile(103, CancelReason::ClientDisconnected);
        assert!(!ctrl.has_precompile(103));
        assert_eq!(
            ctrl.pending_cancels
                .order
                .values()
                .copied()
                .collect::<Vec<_>>(),
            vec![(Ticket(13), CancelReason::ClientDisconnected)]
        );
    }
    struct Port {
        capacity: usize,
        issued: u64,
        full: bool,
        cancelled: Vec<Ticket>,
    }

    impl Port {
        fn new(capacity: usize) -> Self {
            Self {
                capacity,
                issued: 0,
                full: false,
                cancelled: Vec::new(),
            }
        }
    }

    impl AuxPort for Port {
        fn next_ticket(&mut self) -> Result<Ticket, SubmitError> {
            if self.full {
                return Err(SubmitError::Full);
            }
            self.issued += 1;
            Ok(Ticket(self.issued))
        }

        fn submit_command(&mut self, command: &RingCommand) -> Result<(), SubmitError> {
            if self.full {
                return Err(SubmitError::Full);
            }
            if let RingCommand::AuxCancel(cancel) = command {
                self.cancelled.push(cancel.ticket);
            }
            Ok(())
        }

        fn aux_capacity(&self) -> usize {
            self.capacity
        }
    }

    fn done(ticket: u64, flags: u8) -> AuxDone {
        AuxDone {
            ticket: Ticket(ticket),
            readers_released: true,
            items: vec![AuxItemResult {
                artifact_id: [0; 16],
                flags,
                status: AuxItemStatus::Ok,
                fault_code: 0,
                valid_offset: 0,
                valid_bytes: 0,
            }],
            ext: vec![],
        }
    }

    fn mask(req_id: u64, epoch: u32) -> PrepareTarget {
        PrepareTarget {
            req_id,
            epoch,
            slot: req_id as u32,
            slot_gen: 1,
            committed_pos: 8,
        }
    }

    #[test]
    fn masks_keep_advancing_while_compile_credits_are_saturated() {
        let mut ctrl = ConstraintController::default();
        ctrl.enable_test_schemas();
        let mut port = Port::new(2);
        let extra = constraint_extra("{}");
        for id in [1, 2] {
            assert!(ctrl.enqueue_compile(id, &extra, &[id as u32]));
        }
        ctrl.drive_submits(&mut port, 0).unwrap();
        assert_eq!(ctrl.queued_compile_count(), 1);
        for id in 3..67 {
            assert!(ctrl.enqueue_prepare(mask(id, 1)));
            ctrl.drive_submits(&mut port, 0).unwrap();
            assert_eq!(ctrl.queued_prepare_count(), 0);
            assert_eq!(ctrl.queued_compile_count(), 1);
            assert!(matches!(
                ctrl.take_aux_done(&done(id - 1, 0)),
                Some(ConstraintAuxEvent::PrepareDone { ok: true, .. })
            ));
        }
        ctrl.take_aux_done(&done(1, 0)).unwrap();
        ctrl.drive_submits(&mut port, 0).unwrap();
        ctrl.take_aux_done(&done(66, 0)).unwrap();
        assert!(ctrl.is_idle());
    }

    #[test]
    fn warmup_completion_does_not_change_activation_identity_checks() {
        for flags in [0, CONSTRAINT_FLAG_HOST_CURSOR] {
            let mut ctrl = ConstraintController::default();
            ctrl.enable_test_schemas();
            let mut port = Port::new(2);
            let extra = constraint_extra("{}");
            assert!(ctrl.enqueue_precompile(1, &extra));
            ctrl.drive_submits(&mut port, 0).unwrap();
            ctrl.take_aux_done(&done(1, flags)).unwrap();
            assert!(matches!(
                ctrl.activate_compile(1, &constraint_extra(r#"{"type":"array"}"#), &[17]),
                ActivateCompileStatus::Ready { ok: false, .. }
            ));
            assert!(ctrl.is_idle());
        }
    }

    #[test]
    fn ticket_backpressure_preserves_both_queues_and_their_order() {
        let mut ctrl = ConstraintController::default();
        ctrl.enable_test_schemas();
        let mut port = Port::new(1);
        let extra = constraint_extra("{}");
        for id in [1, 2] {
            assert!(ctrl.enqueue_prepare(mask(id, 1)));
            assert!(ctrl.enqueue_compile(id + 2, &extra, &[id as u32]));
        }
        for id in [1, 2] {
            for prepare in [true, false] {
                port.full = true;
                ctrl.drive_submits(&mut port, 0).unwrap();
                assert!(ctrl.oldest_in_flight().is_none());
                port.full = false;
                ctrl.drive_submits(&mut port, 0).unwrap();
                let reply = ctrl.take_aux_done(&done(port.issued, 0)).unwrap();
                if prepare {
                    assert!(
                        matches!(reply, ConstraintAuxEvent::PrepareDone { target, ok:true, .. } if target == mask(id, 1))
                    );
                } else {
                    assert!(
                        matches!(reply, ConstraintAuxEvent::CompileDone { req_ids, ok:true, .. } if req_ids == [id+2])
                    );
                }
            }
        }
        assert!(ctrl.is_idle());
    }

    #[test]
    fn malformed_cancelled_mask_receipt_reports_failure() {
        let mut ctrl = ConstraintController::default();
        ctrl.enable_test_schemas();
        let mut port = Port::new(1);
        for id in 1..=2 {
            assert!(ctrl.enqueue_prepare(mask(id, 1)));
            ctrl.drive_submits(&mut port, 0).unwrap();
            let mut receipt = done(id, 0);
            receipt.items[0].status = AuxItemStatus::Cancelled;
            if id == 1 {
                receipt.items.push(receipt.items[0]);
            } else {
                receipt.items[0].flags = CONSTRAINT_FLAG_HOST_CURSOR;
            }
            assert!(matches!(
                ctrl.take_aux_done(&receipt),
                Some(ConstraintAuxEvent::PrepareDone {
                    ok: false,
                    cancelled: false,
                    ..
                })
            ));
        }
        assert!(ctrl.is_idle());
    }

    #[test]
    fn invalid_compile_cursor_cannot_grant_sampling() {
        let mut ctrl = ConstraintController::default();
        ctrl.enable_test_schemas();
        let mut port = Port::new(1);
        assert!(ctrl.enqueue_compile(1, &constraint_extra("{}"), &[]));
        ctrl.drive_submits(&mut port, 0).unwrap();
        assert!(matches!(
            ctrl.take_aux_done(&done(1, CONSTRAINT_FLAG_IN_SELF_LOOP)),
            Some(ConstraintAuxEvent::CompileDone { ok: false, .. })
        ));
        assert!(ctrl.is_idle());
    }

    #[test]
    fn cancellation_storm_under_backpressure_retires_exactly_once() {
        let n = 4096u64;
        let mut ctrl = ConstraintController::default();
        ctrl.enable_test_schemas();
        let mut port = Port::new(2 * n as usize);
        for id in 0..n {
            assert!(ctrl.enqueue_prepare(mask(id, 1)));
            let mut key = [0; 32];
            key[..8].copy_from_slice(&id.to_le_bytes());
            ctrl.enqueue_compile_keyed(id, key, vec![]);
        }
        ctrl.drive_submits(&mut port, 0).unwrap();
        assert_eq!(port.issued, 2 * n);
        for id in 0..n {
            ctrl.on_seq_end(id, CancelReason::Drain);
        }
        port.full = true;
        ctrl.flush_cancels(&mut port).unwrap();
        assert!(port.cancelled.is_empty());
        for id in (1..=2 * n).rev().step_by(2) {
            assert_eq!(
                ctrl.take_aux_done(&done(id, 0)),
                Some(ConstraintAuxEvent::Retired)
            );
            assert!(ctrl.oldest_in_flight().is_some());
        }
        port.full = false;
        ctrl.flush_cancels(&mut port).unwrap();
        port.cancelled.sort_unstable();
        assert_eq!(
            port.cancelled,
            (1..2 * n).step_by(2).map(Ticket).collect::<Vec<_>>()
        );
        for ticket in port.cancelled {
            assert_eq!(
                ctrl.take_aux_done(&done(ticket.0, 0)),
                Some(ConstraintAuxEvent::Retired)
            );
        }
        assert!(ctrl.oldest_in_flight().is_none());
        assert!(ctrl.is_idle());
    }

    #[test]
    fn delayed_host_replays_keep_distinct_tokens_and_survive_group_cancellation() {
        let mut ctrl = ConstraintController::default();
        ctrl.enable_test_schemas();
        let mut port = Port::new(8);
        let extra = constraint_extra(&format!(r#"{{"description":"{}"}}"#, "a".repeat(16 * 1024)));
        for id in 0..128 {
            assert!(ctrl.enqueue_precompile(id, &extra));
            assert_eq!(
                ctrl.activate_compile(id, &extra, &[(id % 4) as u32]),
                ActivateCompileStatus::Waiting
            );
        }
        ctrl.drive_submits(&mut port, 0).unwrap();
        assert_eq!(port.issued, 1);
        let reply = ctrl
            .take_aux_done(&done(1, CONSTRAINT_FLAG_HOST_CURSOR))
            .unwrap();
        assert!(
            matches!(reply, ConstraintAuxEvent::CompileDone { ok: true, req_ids, .. } if req_ids.is_empty())
        );
        assert_eq!(ctrl.queued_compile_count(), 4);
        for id in (0..128).step_by(4) {
            ctrl.on_seq_end(id, CancelReason::Drain);
        }
        ctrl.drive_submits(&mut port, 0).unwrap();
        assert_eq!(port.issued, 4);
        for token in 1..4 {
            let reply = ctrl
                .take_aux_done(&done(1 + token, CONSTRAINT_FLAG_HOST_CURSOR))
                .unwrap();
            assert!(
                matches!(reply, ConstraintAuxEvent::CompileDone { ok: true, req_ids, .. }
                if req_ids == (token..128).step_by(4).collect::<Vec<_>>())
            );
        }
        assert!(ctrl.is_idle());
    }

    #[test]
    fn reused_prepare_owner_does_not_consume_prior_cancellations() {
        let mut ctrl = ConstraintController::default();
        ctrl.enable_test_schemas();
        let mut port = Port::new(3);
        for epoch in 1..=2 {
            assert!(ctrl.enqueue_prepare(mask(u64::MAX, epoch)));
            ctrl.drive_submits(&mut port, 0).unwrap();
        }
        ctrl.cancel_in_flight_prepare(u64::MAX, CancelReason::Drain);
        assert!(ctrl.enqueue_prepare(mask(u64::MAX, 3)));
        ctrl.drive_submits(&mut port, 0).unwrap();
        assert_eq!(port.cancelled, [Ticket(1), Ticket(2)]);
        assert_eq!(
            ctrl.take_aux_done(&done(2, 0)),
            Some(ConstraintAuxEvent::Retired)
        );
        assert!(
            matches!(ctrl.take_aux_done(&done(3, 0)), Some(ConstraintAuxEvent::PrepareDone { target, ok: true, .. }) if target == mask(u64::MAX, 3))
        );
        assert_eq!(
            ctrl.take_aux_done(&done(1, 0)),
            Some(ConstraintAuxEvent::Retired)
        );
        assert!(ctrl.is_idle());
    }
}

#[cfg(all(test, feature = "pool"))]
mod pooled_tests {
    use super::*;
    use crate::distribution::Broker;
    use crate::pool::{PoolConfig, ProgramPool};
    use keel_engine_protocol::{ConstraintActivation, ConstraintFormat, StdConstraint};
    use keel_transport::{Fabric, FabricConfig};
    use std::sync::Arc;

    fn declaration() -> GenerationOptions {
        GenerationOptions {
            constraint: Some(StdConstraint {
                activation: ConstraintActivation::Immediate,
                format: ConstraintFormat::Regex,
                trigger_token_ids: Vec::new(),
                bound_token_id: None,
                payload: "a[0-9]".into(),
                digest: [0; 16],
                fallback: None,
            }),
            ..Default::default()
        }
    }

    #[test]
    fn deferred_publication_reuses_the_staged_program_and_issues_independent_leases() {
        use std::task::{Context, Poll, Waker};
        let fabric = Fabric::new(FabricConfig {
            io: None,
            cuda: None,
            ..Default::default()
        })
        .unwrap();
        let options = declaration();
        let n = options.constraint.as_ref().unwrap().encode().unwrap().len() + 4;
        let extra = options.encode().unwrap();
        let cfg = PoolConfig {
            workers: 2,
            command: vec![
                "/bin/bash".into(),
                "-c".into(),
                format!(r"printf KCP1; head -c {n} >/dev/null; printf '\1\0\0\0X'; exec sleep 30"),
            ],
            ..Default::default()
        };
        let pool = Arc::new(
            ProgramPool::new(&cfg, fabric.clone(), &format!("loopback:{}", fabric.name())).unwrap(),
        );
        let first = pool.compile(&extra).unwrap().unwrap();
        let second = pool.start(&extra).unwrap().unwrap();
        let cancelled = pool.compile(&extra).unwrap().unwrap();
        drop(cancelled);
        let mut wait = std::pin::pin!(second.wait());
        let Poll::Ready(second) = wait.as_mut().poll(&mut Context::from_waker(Waker::noop()))
        else {
            panic!("the staged result should be ready immediately");
        };
        let (one, lease) = first.publish().unwrap();
        drop(lease);
        let (two, _lease) = second.publish().unwrap();
        assert_eq!(one, two);
        let (three, _another) = pool.compile(&extra).unwrap().unwrap().publish().unwrap();
        assert_eq!(one, three);
        assert_eq!(pool.stats().compiled, 1);
        assert_eq!(pool.stats().coalesced, 2);
        assert_eq!(pool.stats().staged_bytes, 0);
    }

    #[test]
    fn compiled_job_cannot_skip_installation_on_missing_broker_or_session_change() {
        let mut opts = declaration();
        opts.compiled = Some(vec![1, 2, 3]);
        let bytes = opts.encode().unwrap();
        let mut ctrl = ConstraintController::default();
        let denied = ActivateCompileStatus::Ready {
            ok: false,
            host_cursor: false,
            in_self_loop: false,
        };
        assert_eq!(ctrl.activate_compile(1, &bytes, &[]), denied);
        ctrl.enable_test_schemas();
        ctrl.negotiated_programs = true;
        assert_eq!(ctrl.activate_compile(2, &bytes, &[]), denied);
        let fabric = Fabric::new(FabricConfig {
            io: None,
            cuda: None,
            ..Default::default()
        })
        .unwrap();
        ctrl.set_program_resolver(Some(Box::new(Broker::new(fabric).unwrap())));
        assert_eq!(ctrl.activate_compile(3, &bytes, &[]), denied);
        assert!(ctrl.is_idle());
    }
}
