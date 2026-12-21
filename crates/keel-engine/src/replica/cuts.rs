//! Optional owner-loop controls. Phase keeps describing the submitted work
//! while motion independently controls eligibility for the next publication.

use super::{ActiveSeq, PageTable, PendingReq, Phase, Replica, Request, SeqEnd, Validation};
use crate::component::{Movability, ReplicaComponent};
use crate::{CutRequest, ExportedCut, RejectReason, ResourceGrant, SlotRequest};
use RejectReason::{Busy, Invalid, Unsupported};
use keel_constraints::cursor::{Cursor, CursorError};
use keel_engine_protocol::elastic::{
    self, ComponentState, Execution, Integrity, LocalMap, Logical, Memory, Output, SlotControl,
    SlotReply,
};
use keel_engine_protocol::{
    AttemptId, CheckpointManifest, CutPhase, CutReceipt, ExecutionRole, Lost, OpenError, SlotRef,
    sha256,
};

pub(super) struct PendingCut {
    pub(super) id: u64,
    pub(super) revoked: Vec<u64>,
    op: SlotControl,
    request: CutRequest,
    logical: Logical,
    memory: Memory,
    components: Vec<ComponentState>,
    output: Output,
}

pub(super) enum Motion {
    Freezing(CutRequest),
    Frozen(CutRequest, Box<CheckpointManifest>),
    Inactive(u64),
    Running { owner: u64, priority: bool },
}

impl ActiveSeq {
    #[inline]
    pub(super) fn held(&self) -> bool {
        matches!(
            self.motion.as_deref(),
            Some(Motion::Freezing(_) | Motion::Frozen(..) | Motion::Inactive(_))
        )
    }

    /// Only the paired Verify may finish a proposal after the hold starts.
    /// Wait for the Draft receipt so host-dependent components see its tokens.
    pub(super) fn settling_draft(&self) -> bool {
        matches!(self.motion.as_deref(), Some(Motion::Freezing(_)))
            && self.drafted
            && self.in_flight == 0
            && !self.draft_queued
            && !self.verify_in_flight
            && self.phase == Phase::Running
            && self.live_cut()
    }

    pub(super) fn step_held(&self) -> bool {
        self.held() && !self.settling_draft()
    }

    pub(super) fn resumed_priority(&self) -> bool {
        matches!(
            self.motion.as_deref(),
            Some(Motion::Running { priority: true, .. })
        )
    }

    pub(super) fn accept_progress(&mut self) {
        if let Some(Motion::Running { priority, .. }) = self.motion.as_deref_mut() {
            *priority = false;
        }
    }

    pub(super) fn live_cut(&self) -> bool {
        matches!(self.phase, Phase::Running | Phase::Prefill { .. })
            && !(self.prefill_only && self.phase == Phase::Running)
            && !self.failed
            && !self.cancelled
            && !self.preempted
            && self.pending_retry.is_none()
            && self.pending_finish.is_none()
            && matches!(self.validation, Validation::Open)
    }
}

fn policy(
    req: &Request,
    replay: Option<&keel_engine_protocol::ReplayRequirements>,
) -> Result<[u8; 32], RejectReason> {
    let data = serde_json::to_vec(&(
        &req.sampling,
        &req.extra,
        req.top_logprobs,
        req.max_new_tokens,
        replay,
    ))
    .map_err(|_| Invalid)?;
    Ok(sha256(&data))
}

fn prompt(req: &Request) -> [u8; 32] {
    let mut bytes: Vec<u8> = req.tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    for input in &req.media {
        bytes.extend_from_slice(&input.span.0.to_le_bytes());
        bytes.extend_from_slice(&input.span.1.to_le_bytes());
        bytes.extend_from_slice(&input.digest);
    }
    sha256(&bytes)
}

fn terminal_history(history: &[u32], eos: Option<u32>, stops: &[u32]) -> bool {
    if history.len() <= 8 || stops.len() <= 8 {
        return history
            .iter()
            .any(|&t| Some(t) == eos || stops.contains(&t));
    }
    let stop_ids: std::collections::HashSet<_> = stops.iter().copied().collect();
    history
        .iter()
        .any(|&t| Some(t) == eos || stop_ids.contains(&t))
}

fn replay_codec() -> elastic::StateCodec {
    elastic::StateCodec {
        name: "std.prompt_replay".into(),
        version: 1,
        schema_digest: sha256(b"json:keel_scheduling.kv.RestorePlan:v1"),
        max_bytes: 16 << 10,
    }
}

fn contract(c: &mut dyn ReplicaComponent, phase: CutPhase) -> Result<Movability, RejectReason> {
    let kind = match c.state_provider() {
        Some(p) => p.contract(phase),
        None => c.movability(phase),
    };
    match kind {
        Movability::Immovable => Err(Unsupported),
        Movability::Stateless => Ok(kind),
        _ if c.state_provider().is_none() => Err(Unsupported),
        _ => Ok(kind),
    }
}

impl Replica {
    pub(crate) fn inactive_import(&self, id: u64) -> bool {
        self.active
            .get(&id)
            .is_some_and(|seq| matches!(seq.motion.as_deref(), Some(Motion::Inactive(_))))
    }

    /// Drain the local step and auxiliary journals without blocking the owner.
    /// A ready result is valid only until the next poll or submission. Use it
    /// for one import, activation or abort on this owner thread.
    pub fn poll_cut_window(&mut self) -> Result<bool, RejectReason> {
        self.cut_support(false)?;
        if self.profile_change_pending() || self.kv_pool.extent_mutating() {
            self.cancel_cut_window();
            return Err(Busy);
        }
        let now = super::Instant::now();
        if self
            .cut_window_until
            .is_some_and(|deadline| deadline <= now)
        {
            self.cancel_cut_window();
            return Err(Busy);
        }
        if self.in_flight.is_empty()
            && self.pending_cut.is_none()
            && self
                .client
                .as_ref()
                .is_some_and(|c| c.in_flight_total() == 0 && !c.wire.has_pending_tickets())
            && self.constraint_async.oldest_in_flight().is_none()
        {
            self.cancel_cut_window();
            return Ok(true);
        }
        // Multiple waiting imports share the first deadline. An abandoned
        // operation cannot leave a permanent scheduling barrier.
        self.cut_window_until
            .get_or_insert_with(|| now + super::Duration::from_millis(250));
        Ok(false)
    }

    pub(crate) fn cut_window_active(&self) -> bool {
        self.cut_window_until.is_some()
    }

    pub fn cancel_cut_window(&mut self) {
        if self.cut_window_until.take().is_some() {
            self.cache_notify.notify();
        }
    }

    fn cut_support(&self, export: bool) -> Result<(), RejectReason> {
        let client = self.client.as_ref().ok_or(RejectReason::Lost)?;
        let names = if export {
            ["slot_freeze", "cut_receipt", "slot_thaw"]
        } else {
            ["resume_manifest", "slot_activate", "slot_thaw"]
        };
        let world = client.plan.identity.world_size;
        // The node transports every fixed KV plane, while a single engine
        // receipt binds all private rank state. Pipeline layouts require
        // their own coordination and cannot reuse tensor-parallel grants.
        if !client.plan.generation.exact_resume
            || self.variable_pages
            || self.caps.page_tokens == 0
            || self.every_kinds.len() > 64
            || world == 0
            || world != client.plan.identity.tp_size
            || client.plan.identity.pp_size != 1
            || world > 1
                && (!self.external_managed
                    || elastic::binding(
                        client.extensions(),
                        if export {
                            "cut_receipt_fd"
                        } else {
                            "resume_manifest_fd"
                        },
                    )
                    .is_none()
                    || self.caps.kv_kinds.iter().any(|kind| {
                        kind.ranks.len() != world as usize
                            || kind
                                .ranks
                                .iter()
                                .enumerate()
                                .any(|(i, r)| r.rank as usize != i)
                    }))
            || names
                .iter()
                .any(|name| elastic::binding(client.extensions(), name).is_none())
        {
            return Err(Unsupported);
        }
        if self.dead.is_some() || client.is_lost() || self.recovery.in_progress() {
            return Err(RejectReason::Lost);
        }
        Ok(())
    }

    fn slot_rpc(&mut self, op: SlotControl) -> Result<SlotReply, RejectReason> {
        if self.pending_cut.is_some() && !matches!(op, SlotControl::ExportSlotState { .. }) {
            return Err(Busy);
        }
        let client = self.client.as_mut().ok_or(RejectReason::Lost)?;
        match client.slot_control(&op) {
            Ok(reply) => Ok(reply),
            Err(_) if client.is_lost() => {
                self.handle_dead(Lost {
                    reason: "unconfirmed slot mutation".into(),
                });
                Err(RejectReason::Lost)
            }
            Err(OpenError::Unsupported(_)) => Err(Unsupported),
            Err(OpenError::ProbeTimedOut { .. }) => Err(Busy),
            Err(_) => Err(Invalid),
        }
    }

    fn applied(
        &mut self,
        op: SlotControl,
        expected: SlotRef,
        epoch: u64,
    ) -> Result<(), RejectReason> {
        if matches!(self.slot_rpc(op)?, SlotReply::Applied { slot, owner_epoch }
            if slot == expected && owner_epoch == epoch)
        {
            return Ok(());
        }
        self.handle_dead(Lost {
            reason: "unconfirmed slot mutation (wrong receipt)".into(),
        });
        Err(RejectReason::Lost)
    }

    fn physical_slot(&self, id: u64) -> Result<SlotRef, RejectReason> {
        let slot = self.active.get(&id).ok_or(Invalid)?.slot;
        let journal = &self.client.as_ref().ok_or(RejectReason::Lost)?.journal;
        Ok(SlotRef {
            slot,
            generation: *journal.generations.get(&slot).ok_or(Invalid)?,
        })
    }

    /// This call never drains a shared ticket. Assembly is synchronous on the
    /// owner thread, including the rollback of an unpublished step.
    pub fn begin_freeze(&mut self, id: u64, req: CutRequest) -> Result<(), RejectReason> {
        self.can_freeze(id, &req)?;
        let seq = self.active.get(&id).ok_or(Invalid)?;
        if !seq.req.media.is_empty() {
            let media = seq.req.media.clone();
            self.pin_source_cut_media(id, &media, seq.committed, seq.req.tokens.len() as u64)?;
        }
        let seq = self.active.get_mut(&id).ok_or(Invalid)?;
        seq.motion = Some(Box::new(Motion::Freezing(req)));
        seq.cancel_suffix_build();
        self.cache_notify.notify();
        Ok(())
    }

    pub fn can_freeze(&mut self, id: u64, req: &CutRequest) -> Result<(), RejectReason> {
        self.cut_support(true)?;
        if self.kv_pool.extent_mutating() || self.profile_change_pending() {
            return Err(Busy);
        }
        let seq = self.active.get(&id).ok_or(Invalid)?;
        if seq.held() || !seq.live_cut() || seq.grow_in_flight {
            return Err(Busy);
        }
        if !seq.constraint_compile_done {
            return Err(Busy);
        }
        if seq
            .req
            .media
            .iter()
            .any(|item| u64::from(item.span.1) > seq.committed)
            && self.client.as_ref().is_none_or(|client| {
                elastic::binding(client.extensions(), "cut_receipt_fd").is_none()
            })
        {
            return Err(Unsupported);
        }
        if seq.constrained {
            let plan = &self.client.as_ref().ok_or(RejectReason::Lost)?.plan;
            let opts = keel_engine_protocol::generation::GenerationOptions::decode(&seq.req.extra)
                .map_err(|_| Invalid)?;
            opts.check_capabilities(&plan.generation, plan.identity.vocab_size)
                .map_err(|_| Unsupported)?;
            if opts.constraint.is_none() || seq.constraint_compile_failed {
                return Err(Invalid);
            }
        }
        if seq.external_cache != self.external_managed
            || seq.publication_rejected
            || seq.replayed_emitted_len != 0
            || seq.req.output.waits_for_feedback() && req.output.is_none()
            || !seq.staged_ops.iter().all(|op| match op {
                super::SlotOp::SetPageTable { .. } | super::SlotOp::Acquire { .. } => true,
                // Only a fresh acquisition can publish its initial restore
                // without a sampling step. A retry still owns the old cursor.
                super::SlotOp::LoadState { .. }
                | super::SlotOp::LoadFrontier { .. }
                | super::SlotOp::Truncate { .. } => !seq.acquired_on_engine && seq.epoch == 0,
                _ => false,
            })
        {
            return Err(Unsupported);
        }
        if let Some(Motion::Running { owner, priority }) = seq.motion.as_deref()
            && (*owner != req.owner_epoch || *priority)
        {
            return Err(Invalid);
        }
        let phase = if seq.has_sampled {
            CutPhase::Generation
        } else {
            CutPhase::Prompt
        };
        for c in self.components.iter_mut() {
            contract(c, phase)?;
        }
        Ok(())
    }

    /// Call after driving ordinary completion and feedback progress. At most
    /// one receipt is returned per poll, and a blocked slot cannot hide a peer.
    pub fn poll_frozen(&mut self) -> Result<Option<CutReceipt>, RejectReason> {
        self.cut_support(true)?;
        if self.pending_cut.is_some() {
            return self.finish_cut();
        }
        let mut ids: Vec<_> = self
            .active
            .keys()
            .copied()
            .filter(|&id| self.cut_ready(id))
            .collect();
        ids.sort_unstable();
        for id in ids {
            self.seal_member(id)?;
            if self.pending_cut.is_some() {
                break;
            }
        }
        Ok(None)
    }

    /// Keep negative replies attributable to the member that issued the RPC.
    pub fn poll_frozen_member(&mut self, id: u64) -> Result<Option<CutReceipt>, RejectReason> {
        self.cut_support(true)?;
        if let Some(p) = &self.pending_cut {
            if p.id != id {
                return Ok(None);
            }
            return self.finish_cut();
        }
        if self.cut_ready(id) {
            self.seal_member(id)?;
        }
        Ok(None)
    }

    fn cut_ready(&self, id: u64) -> bool {
        self.active.get(&id).is_some_and(|s| {
            matches!(s.motion.as_deref(), Some(Motion::Freezing(_)))
                && s.live_cut()
                && s.in_flight == 0
                && !s.verify_in_flight
                && !s.draft_queued
                && !s.drafted
                && !s.handoff_saving
                && !s.saving_prompt()
                && s.pending_seals.is_empty()
                && !s.constraint_pending
                && s.own_prefix_done
                && s.optional_frontier_done
                && s.handoff_load_done
                && s.pending_shared_tickets.is_empty()
                && !self.local_frontier_leases.contains_key(&s.lease)
                && !self.chunked_loads.contains_key(&id)
                && self
                    .client
                    .as_ref()
                    .is_some_and(|c| !c.journal.touching(s.slot))
        })
    }

    fn seal_member(&mut self, id: u64) -> Result<(), RejectReason> {
        let seq = self.active.get(&id).ok_or(Invalid)?;
        if !seq.acquired_on_engine {
            return self.acquire_for_cut(id);
        }
        let slot = self.physical_slot(id)?;
        let Some(Motion::Freezing(request)) = seq.motion.as_deref() else {
            return Err(Invalid);
        };
        let request = request.clone();
        let owner_epoch = request.owner_epoch;
        let prompt_len = seq.req.tokens.len() as u64;
        let generated_count = seq.generated;
        let kv_cursor = seq.committed;
        let page = u64::from(self.caps.page_tokens);
        let protected_pages = if seq.detached_prompt_page {
            seq.matched_pages
        } else {
            // Generated blocks are copied into private mappings. The prompt
            // protection fence cannot extend into the retained sample history.
            seq.matched_pages
                .max(seq.sealed_pages.min((prompt_len / page) as usize))
        };
        let protected_end = (protected_pages as u64).checked_mul(page).ok_or(Invalid)?;
        let pending = seq.emitted.last().copied();
        let scores = seq.req.top_logprobs.is_some();
        let phase = if pending.is_some() {
            CutPhase::Generation
        } else {
            CutPhase::Prompt
        };
        if seq.upper != kv_cursor
            || seq.emitted.len() != generated_count as usize
            || protected_end > prompt_len
            || (generated_count == 0 && kv_cursor > prompt_len)
            || (generated_count > 0
                && prompt_len.checked_add(u64::from(generated_count - 1)) != Some(kv_cursor))
            || seq
                .page_tables
                .iter()
                .any(|t| (t.len() as u64) < kv_cursor.max(protected_end).div_ceil(page))
            || seq.publication_rejected
            || seq.has_sampled != pending.is_some()
            || generated_count >= seq.req.max_new_tokens
            || seq.emitted.len() > elastic::MANIFEST_LIMIT / 4
        {
            return Err(Invalid);
        }
        let mut attempt = self
            .client
            .as_ref()
            .unwrap()
            .journal
            .attempts
            .get(&id)
            .copied()
            .unwrap_or(AttemptId {
                request_id: id.into(),
                ..Default::default()
            });
        attempt.output_epoch = seq.epoch;
        // All producers must be idle before reading the first participant.
        // A later provider can still be retiring a shared dependency.
        for c in self.components.iter_mut() {
            contract(c, phase)?;
            if let Some(provider) = c.state_provider()
                && !provider.settle(id)?
            {
                return Ok(());
            }
        }
        // A busy writer can take many polls to settle. Defer component
        // snapshots and their digests until the output cursor also agrees.
        let mut remaining = elastic::MANIFEST_LIMIT;
        let output = match &request.output {
            Some(fence) => {
                let Some(out) = fence.poll_sealed(attempt, generated_count)? else {
                    return Ok(());
                };
                if !out.sealed
                    || out.epoch != seq.epoch
                    || out.retained != generated_count
                    || out.committed > generated_count
                    || out.checkpoint.len() > remaining
                {
                    return Err(Invalid);
                }
                Output {
                    requires_attach: true,
                    ..out
                }
            }
            None => Output {
                epoch: seq.epoch,
                retained: generated_count,
                committed: generated_count,
                sealed: true,
                ..Default::default()
            },
        };
        remaining -= output.checkpoint.len();
        let mut components = Vec::new();
        if seq.constrained {
            let cursor = Cursor::new(seq.constraint_host_cursor, seq.constraint_in_self_loop)
                .map_err(|_| Invalid)?;
            components.push(cursor.checkpoint());
            remaining = remaining.checked_sub(1).ok_or(Unsupported)?;
        }
        if phase == CutPhase::Prompt && self.caps.replay.is_some() {
            // Group anchors depend on the original restore cursor. Replanning
            // from the moving cut could shift a delayed group mid-prompt.
            let plan = seq.restore_plan.as_ref().ok_or(Unsupported)?;
            let codec = replay_codec();
            let bytes = serde_json::to_vec(plan).map_err(|_| Invalid)?;
            if bytes.len() as u64 > codec.max_bytes {
                return Err(Unsupported);
            }
            remaining = remaining.checked_sub(bytes.len()).ok_or(Unsupported)?;
            components.push(ComponentState {
                codec,
                rebuild: false,
                digest: sha256(&bytes),
                bytes,
            });
        }
        for c in self.components.iter_mut() {
            let kind = contract(c, phase)?;
            if matches!(kind, Movability::Stateless) {
                continue;
            }
            if components.len() >= 64 {
                return Err(Unsupported);
            }
            let provider = c.state_provider().ok_or(Unsupported)?;
            let rebuild = matches!(kind, Movability::Rebuildable(_));
            let (codec, bytes) = match kind {
                Movability::Portable(codec) => {
                    let n = provider.estimate(id);
                    if n > codec.max_bytes || n > remaining as u64 {
                        return Err(Unsupported);
                    }
                    let bytes = provider.freeze(id)?;
                    if bytes.len() as u64 > n {
                        return Err(Invalid);
                    }
                    (codec, bytes)
                }
                Movability::Rebuildable(codec) => (codec, vec![]),
                _ => continue,
            };
            remaining = remaining.checked_sub(bytes.len()).ok_or(Invalid)?;
            components.push(ComponentState {
                codec,
                rebuild,
                digest: sha256(&bytes),
                bytes,
            });
        }
        let logical = Logical {
            job: id,
            tier: seq.req.priority,
            policy_digest: policy(&seq.req, self.caps.replay.as_ref())?,
            ..Default::default()
        };
        let memory = Memory {
            page_tokens: self.caps.page_tokens,
            kinds: self.every_kinds.clone(),
            pages_per_kind: kv_cursor
                .max(protected_end)
                .div_ceil(page)
                .try_into()
                .map_err(|_| Invalid)?,
            tail_tokens: (kv_cursor % page) as u32,
            ranks: self.registration().identity.world_size,
        };
        let op = SlotControl::FreezeSlot {
            media: crate::components::media::cut_media(&seq.req.media, kv_cursor, prompt_len)?,
            slot,
            attempt,
            owner_epoch,
            prompt_len,
            generated_count,
            kv_cursor,
            protected_end,
            pending,
            scores,
        };
        if let Err(e) = self.client.as_mut().unwrap().start_slot_freeze(&op) {
            self.handle_dead(Lost {
                reason: format!("unconfirmed slot mutation ({e})"),
            });
            return Err(RejectReason::Lost);
        }
        self.pending_cut = Some(Box::new(PendingCut {
            id,
            revoked: Vec::new(),
            op,
            request,
            logical,
            memory,
            components,
            output,
        }));
        Ok(())
    }

    pub(super) fn drain_revoked_cut(&mut self) {
        if self
            .pending_cut
            .as_ref()
            .is_some_and(|p| self.active.get(&p.id).is_none_or(|s| !s.live_cut()))
        {
            let _ = self.finish_cut();
        }
    }

    fn finish_cut(&mut self) -> Result<Option<CutReceipt>, RejectReason> {
        let Some(client) = self.client.as_mut() else {
            return Err(RejectReason::Lost);
        };
        let result = client.poll_slot_freeze();
        if matches!(result, Ok(None)) {
            return Ok(None);
        }
        let PendingCut {
            id,
            op,
            request,
            logical,
            memory,
            components,
            output,
            revoked,
        } = *self.pending_cut.take().unwrap();
        if client.is_lost() {
            self.handle_dead(Lost {
                reason: "unconfirmed slot mutation (freeze)".into(),
            });
            return Err(RejectReason::Lost);
        }
        let Ok(Some(reply)) = result else {
            self.resume_retries(revoked);
            self.cache_notify.notify();
            // The client keeps the session alive only for an explicit unapplied
            // receipt. Release the publication hold without a device ThawSlot.
            if self.active.get(&id).is_some_and(|s| {
                s.live_cut() && matches!(s.motion.as_deref(), Some(Motion::Freezing(_)))
            }) {
                self.thaw_inner(id, false)?;
                return Err(Unsupported);
            }
            return Ok(None);
        };
        let SlotControl::FreezeSlot {
            slot,
            attempt,
            owner_epoch,
            prompt_len,
            generated_count,
            kv_cursor,
            protected_end,
            pending,
            scores,
            ..
        } = op
        else {
            unreachable!()
        };
        let phase = if pending.is_some() {
            CutPhase::Generation
        } else {
            CutPhase::Prompt
        };
        let (receipt, codec) = match reply {
            SlotReply::Frozen {
                slot: actual,
                receipt,
                codec,
            } if actual == slot
                && receipt.attempt == attempt
                && receipt.owner_epoch == owner_epoch
                && receipt.cut.validate().is_ok()
                && receipt.cut.prompt_len == prompt_len
                && receipt.cut.generated_count == generated_count
                && receipt.cut.kv_cursor == kv_cursor
                && receipt.cut.protected_end == protected_end
                && receipt.cut.pending_sample.as_ref().map(|p| p.token) == pending
                && receipt.cut.pending_sample.as_ref().is_none_or(|p| {
                    p.score.is_some() == scores
                        && p.score.as_ref().is_none_or(|score| {
                            self.active
                                .get(&id)
                                .and_then(|s| s.pending_logprob.as_ref())
                                .is_some_and(|published| {
                                    published.logprob == score.chosen_logprob
                                        && published.top_logprobs == score.top_scores
                                })
                        })
                })
                && !codec.name.is_empty()
                && codec.version > 0
                && codec.max_bytes > 0
                && receipt.rng_algo == self.registration().generation.rng_algo
                && receipt.cut.phase == phase =>
            {
                (receipt, codec)
            }
            _ => {
                self.handle_dead(Lost {
                    reason: "unconfirmed slot mutation (wrong freeze receipt)".into(),
                });
                return Err(RejectReason::Lost);
            }
        };
        // Thaw must use the committed anchor, with no dependency on a
        // speculative buffer belonging to the pre-freeze step journal.
        let model = self.registration().identity.clone();
        self.client.as_mut().unwrap().journal.reset_producer(slot);
        let Some(seq) = self
            .active
            .get_mut(&id)
            .filter(|s| s.live_cut() || s.pending_retry.is_some())
        else {
            self.resume_retries(revoked);
            self.cache_notify.notify();
            return Ok(None);
        };
        seq.draft_tokens.clear();
        seq.drafted = false;
        seq.drafted_width = 0;
        if let Some(d) = &mut seq.suffix {
            d.pending = false;
            d.continuing = false;
        }
        let manifest = CheckpointManifest {
            version: elastic::VERSION,
            logical,
            execution: Execution {
                receipt: receipt.clone(),
                model,
                prompt_digest: prompt(&seq.req),
                retained: seq.emitted.clone(),
                original_budget: seq.req.max_new_tokens,
                seed: seq.req.sampling.seed,
                codec,
            },
            memory,
            components,
            output,
            integrity: Integrity {
                namespace: sha256(&seq.req.tenant),
                ..Default::default()
            },
        };
        seq.motion = Some(Box::new(Motion::Frozen(request, Box::new(manifest))));
        self.resume_retries(revoked);
        if self.dead.is_some() {
            return Err(RejectReason::Lost);
        }
        Ok(self
            .active
            .get(&id)
            .is_some_and(ActiveSeq::live_cut)
            .then_some(receipt))
    }

    // Feedback closes the old epoch immediately. The physical thaw waits for
    // the one outstanding mutation, which may belong to another request.
    fn resume_retries(&mut self, ids: Vec<u64>) {
        for id in ids {
            if self
                .active
                .get(&id)
                .is_some_and(|s| s.pending_retry.is_some())
                && self.thaw_inner(id, true).is_err()
                && let Some(seq) = self.active.get_mut(&id)
            {
                seq.fail_after_drain(super::ReplicaError::Invalid("failed to revoke frozen cut"));
            }
        }
    }

    /// The node may borrow source indices only while the frozen grant is live.
    pub fn frozen_input(
        &self,
        id: u64,
    ) -> Option<(&Request, Vec<(keel_engine_protocol::KindId, &[u32])>)> {
        let seq = self.active.get(&id)?;
        let Motion::Frozen(_, m) = seq.motion.as_deref()? else {
            return None;
        };
        let n = m.memory.pages_per_kind as usize;
        let tables = self
            .every_kinds
            .iter()
            .copied()
            .zip(&seq.page_tables)
            .map(|(kind, table)| match table {
                PageTable::Fixed(v) => Some((kind, v.get(..n)?)),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()?;
        Some((&seq.req, tables))
    }

    pub fn frozen_directive(&self, id: u64) -> Option<super::PrefillRequestDirective> {
        let seq = self.active.get(&id)?;
        matches!(seq.motion.as_deref(), Some(Motion::Frozen(..))).then_some(seq.prefill_directive)
    }

    pub fn movement_cursor(&self, id: u64) -> Option<u64> {
        self.active
            .get(&id)
            .filter(|s| s.live_cut())
            .map(|s| s.committed)
    }

    pub fn export_cut(&mut self, id: u64) -> Result<ExportedCut, RejectReason> {
        self.cut_support(true)?;
        let slot = self.physical_slot(id)?;
        let seq = self.active.get(&id).ok_or(Invalid)?;
        let Some(Motion::Frozen(_, manifest)) = seq.motion.as_deref() else {
            return Err(Invalid);
        };
        if !seq.live_cut() {
            return Err(Invalid);
        }
        let mut manifest = (**manifest).clone();
        let SlotReply::Exported { state, .. } =
            self.slot_rpc(SlotControl::ExportSlotState { slot })?
        else {
            return Err(Invalid);
        };
        manifest.seal(&state).map_err(|_| Invalid)?;
        Ok(ExportedCut {
            manifest,
            state_bytes: state,
        })
    }

    pub fn thaw(&mut self, id: u64) -> Result<(), RejectReason> {
        // An owner may be settling a rejection that already reopened the slot.
        if self.active.get(&id).is_some_and(|s| {
            s.live_cut()
                && matches!(
                    s.motion.as_deref(),
                    Some(Motion::Running {
                        priority: false,
                        ..
                    })
                )
        }) {
            return Ok(());
        }
        self.thaw_inner(id, false)
    }

    fn thaw_inner(&mut self, id: u64, retry: bool) -> Result<(), RejectReason> {
        self.cut_support(true)?;
        if self.pending_cut.as_ref().is_some_and(|p| p.id == id) {
            return Err(Busy);
        }
        let seq = self.active.get(&id).ok_or(Invalid)?;
        if !seq.live_cut() && !(retry && seq.pending_retry.is_some()) {
            return Err(Invalid);
        }
        let (cut, frozen) = match seq.motion.as_deref() {
            Some(Motion::Frozen(cut, _)) => (cut.clone(), true),
            Some(Motion::Freezing(cut)) => (cut.clone(), false),
            _ => return Err(Invalid),
        };
        let owner_epoch = cut.owner_epoch;
        let mut attempt = self
            .client
            .as_ref()
            .unwrap()
            .journal
            .attempts
            .get(&id)
            .copied()
            .unwrap_or(AttemptId {
                request_id: id.into(),
                ..Default::default()
            });
        attempt.output_epoch = if retry {
            seq.epoch.checked_sub(1).ok_or(Invalid)?
        } else {
            seq.epoch
        };
        if frozen {
            let slot = self.physical_slot(id)?;
            self.applied(
                SlotControl::ThawSlot { slot, owner_epoch },
                slot,
                owner_epoch,
            )?;
        }
        if let Some(fence) = cut.output {
            fence.thaw(attempt);
        }
        self.active.get_mut(&id).ok_or(Invalid)?.motion = Some(Box::new(Motion::Running {
            owner: owner_epoch,
            priority: false,
        }));
        self.cache_notify.notify();
        Ok(())
    }

    /// An unpublished first batch has no device slot yet. Publish only the
    /// reserved mappings and initial restore, then wait for their journal receipt.
    fn acquire_for_cut(&mut self, id: u64) -> Result<(), RejectReason> {
        use crate::planning::{SubmitBatch, SubmitError};
        let seq = self.active.get(&id).ok_or(Invalid)?;
        if !matches!(seq.staged_ops.first(), Some(super::SlotOp::Acquire { .. })) {
            return Err(Invalid);
        }
        if !self.has_step_capacity() {
            return Ok(());
        }
        if self.waits_for_frozen_writer(&seq.staged_ops) {
            return Err(Busy);
        }
        let mut ops: Vec<_> = self
            .pending_slot_releases
            .iter()
            .map(|&slot| super::SlotOp::Release { slot })
            .collect();
        ops.extend_from_slice(&seq.staged_ops);
        let shared = self.share_sealed_pages(&mut ops);
        let client = self.client.as_mut().ok_or(RejectReason::Lost)?;
        let ticket = client.wire.next_ticket().map_err(|_| RejectReason::Lost)?;
        let batch = SubmitBatch {
            ticket,
            step: None,
            ops,
        };
        let context = crate::journal::Context {
            replay: self.replay.as_deref(),
            request: &seq.req,
            epoch: seq.epoch,
            advance: crate::Advance::Prefill {
                rows: 0,
                sample: false,
            },
            role: seq.execution_role(),
            protected: seq.matched_pages as u64 * u64::from(self.caps.page_tokens),
            history: &seq.emitted,
            restore_plan: seq.restore_plan.as_ref(),
        };
        match client.submit(&batch, &[(seq.slot, context)].into()) {
            Ok(()) => {}
            Err(SubmitError::Full) => {
                self.cache_notify.notify();
                return Ok(());
            }
            Err(SubmitError::Invalid(_)) => return Err(Invalid),
            Err(SubmitError::Lost(lost)) => {
                self.handle_dead(lost);
                return Err(RejectReason::Lost);
            }
        }
        self.pending_slot_releases.clear();
        self.release_for_import = false;
        for (owner, end) in shared {
            self.active.get_mut(&owner).unwrap().read_only_pages = end;
        }
        let seq = self.active.get_mut(&id).ok_or(Invalid)?;
        seq.acquired_on_engine = true;
        seq.staged_ops.clear();
        let now = super::Instant::now();
        if self.in_flight.is_empty() {
            self.progress_since = now;
        }
        self.in_flight.push_back(super::InFlightTicket {
            ticket,
            mode: None,
            target_vw: 0,
            members: vec![],
            releases: vec![],
            handoff_saves: vec![],
            handoff_loads: vec![],
            span_saves: vec![],
            boundary_saves: vec![],
            submitted_at: Some(now),
            ahead: self.in_flight.len(),
            auxiliary_ops: false,
            independent: false,
        });
        Ok(())
    }

    fn check_participants(
        &mut self,
        m: &CheckpointManifest,
        offset: usize,
        restore: bool,
    ) -> Result<(), RejectReason> {
        let phase = m.execution.receipt.cut.phase;
        let mut records = m.components.iter().skip(offset);
        for c in self.components.iter_mut() {
            let kind = contract(c, phase)?;
            let (codec, rebuild) = match kind {
                Movability::Rebuildable(codec) => (codec, true),
                Movability::Portable(codec) => (codec, false),
                _ => continue,
            };
            let record = records.next().ok_or(Unsupported)?;
            if record.codec != codec || record.rebuild != rebuild {
                return Err(Unsupported);
            }
            if restore {
                c.state_provider()
                    .ok_or(Unsupported)?
                    .restore(m, &record.bytes)?;
            }
        }
        if records.next().is_some() {
            return Err(Unsupported);
        }
        Ok(())
    }

    /// Construct only fresh grants. The caller supplies an independently
    /// verified request and writer. No ordinary handoff or prefix hit can replace
    /// the exact checkpoint, and no sample is published by this operation.
    pub fn import_inactive(
        &mut self,
        target: SlotRequest,
        m: &CheckpointManifest,
        state: &[u8],
    ) -> Result<(), RejectReason> {
        self.cut_support(false)?;
        if self.pending_cut.is_some()
            || self.kv_pool.extent_mutating()
            || self.profile_change_pending()
        {
            return Err(Busy);
        }
        // Avoid hashing and decoding a large checkpoint on each busy retry.
        // An inactive peer may be the only other occupant, with no ordinary
        // step to carry the Release that makes the next seat usable.
        let client = self.client.as_ref().ok_or(RejectReason::Lost)?;
        let Some(index) = client
            .journal
            .import_seat(&self.free_slots, &self.pending_slot_releases)
        else {
            if !self.pending_slot_releases.is_empty() && !self.release_for_import {
                self.release_for_import = true;
                self.cache_notify.notify();
            }
            return Err(Busy);
        };
        m.validate(state).map_err(|_| Invalid)?;
        let a = target.admission;
        let owner_epoch = target.owner_epoch;
        let req = &a.request;
        let id = req.id;
        let e = &m.execution;
        let cut = &e.receipt.cut;
        let managed = matches!(a.grant, ResourceGrant::Managed(_));
        let role = match (managed, cut.phase) {
            (true, CutPhase::Prompt) => ExecutionRole::Produce,
            (true, CutPhase::Generation) => ExecutionRole::Consume,
            _ => ExecutionRole::Generate,
        };
        if self.external_managed != managed
            || !matches!(a.grant, ResourceGrant::Local | ResourceGrant::Managed(_))
            || a.role != role
            || a.continuation.is_some()
            || a.frontier_capture
            || !a.optional_frontier_loads.is_empty()
            || a.prompt_keys.is_some()
            || !m.integrity.readers.is_empty()
            || m.integrity.expires_ns.is_some()
            || cut.phase == CutPhase::Prompt && cut.kv_cursor == cut.prompt_len
            || (req.output.waits_for_feedback()
                || m.output.requires_attach
                || !m.output.checkpoint.is_empty())
                && target.output_ack != Some(m.integrity.id)
        {
            return Err(Unsupported);
        }
        self.check_request(req).map_err(|_| Invalid)?;
        if self
            .profile_registration()
            .is_some_and(|r| !r.roles.contains(&role))
        {
            return Err(Unsupported);
        }
        let crate::journal::BoundGeneration { spec, constrained } =
            crate::runtime::check_admission(&a, client)?;
        if a.attempt != e.receipt.attempt
            || owner_epoch <= e.receipt.owner_epoch
            || e.receipt.rng_algo != client.plan.generation.rng_algo
            || m.logical.tier != req.priority
            || m.logical.policy_digest != policy(req, self.caps.replay.as_ref())?
            || e.model != client.plan.identity
            || e.prompt_digest != prompt(req)
            || cut.prompt_len != req.tokens.len() as u64
            || e.seed != req.sampling.seed
            || e.original_budget != req.max_new_tokens
            || sha256(&req.tenant) != m.integrity.namespace
            || m.memory.page_tokens != self.caps.page_tokens
            || m.memory.kinds != self.every_kinds
            || cut.pending_sample.as_ref().is_some_and(|p| {
                p.score.is_some() != req.top_logprobs.is_some()
                    || p.score.as_ref().is_some_and(|s| {
                        s.top_scores.len() > client.plan.generation.max_top_logprobs as usize
                    })
            })
            || terminal_history(
                &e.retained,
                req.sampling.eos_token,
                &req.sampling.stop_token_ids,
            )
        {
            return Err(Invalid);
        }
        let cursor = if constrained {
            Cursor::restore(m.components.first().ok_or(Invalid)?).map_err(|err| match err {
                CursorError::Unsupported => Unsupported,
                CursorError::Invalid => Invalid,
            })?
        } else {
            Cursor::Device
        };
        let mut offset = usize::from(constrained);
        let replay = if cut.phase == CutPhase::Prompt && self.caps.replay.is_some() {
            let record = m.components.get(offset).ok_or(Invalid)?;
            if record.codec != replay_codec() || record.rebuild {
                return Err(Unsupported);
            }
            let plan: keel_scheduling::kv::RestorePlan =
                serde_json::from_slice(&record.bytes).map_err(|_| Invalid)?;
            if plan.is_handoff
                || plan.prompt_len != cut.prompt_len
                || plan.cursor > cut.kv_cursor
                || plan.protected_end > cut.protected_end
            {
                return Err(Invalid);
            }
            let spans: Vec<_> = req.media.iter().map(|item| item.span).collect();
            keel_scheduling::kv::validate_restore_plan(
                &plan,
                &self.restore_policy(),
                &spans,
                plan.protected_end,
                u64::from(m.memory.pages_per_kind),
            )
            .map_err(|_| Invalid)?;
            offset += 1;
            Some(plan)
        } else {
            None
        };
        let media = req.media.clone();
        let restore_media =
            crate::components::media::cut_media(&media, cut.kv_cursor, cut.prompt_len)?;
        // A large grammar may exceed the inline JSON frame after encoding.
        // The bulk metadata bound is checked again on the complete request.
        let bulk = elastic::binding(client.extensions(), "resume_manifest_fd").is_some();
        if !bulk && (!restore_media.is_empty() || !elastic::check_size(&spec)) {
            return Err(Unsupported);
        }
        let mut map_budget = if bulk {
            elastic::MANIFEST_LIMIT
        } else {
            elastic::CONTROL_LIMIT
        } / 2;
        if !self.every_kinds.is_empty() {
            let pages = req
                .tokens
                .len()
                .div_ceil(self.caps.page_tokens as usize)
                .max(m.memory.pages_per_kind as usize)
                .saturating_add(self.config.decode_pages as usize)
                .min(self.logical_page_limit() as usize)
                .min(self.kv_pool.every_page_slots() as usize);
            if pages > map_budget / self.every_kinds.len() {
                return Err(Unsupported);
            }
        }
        let local = self.free_slots[index];
        let generation = client
            .journal
            .generations
            .get(&local)
            .copied()
            .unwrap_or(0)
            .checked_add(1)
            .ok_or(Invalid)?;
        let slot = SlotRef {
            slot: local,
            generation,
        };
        if !self.every_kinds.is_empty() && m.memory.pages_per_kind > self.kv_pool.every_page_slots()
        {
            return Err(Busy);
        }
        self.check_participants(m, offset, false)?;
        if let ResourceGrant::Managed(grant) = a.grant {
            // DMA and writer preparation are owned by the node. Import must not
            // start a second load or publish a first sample through admission.
            if !grant.loads.is_empty()
                || !grant.handoff_loads.is_empty()
                || !grant.shared_tickets.is_empty()
                || grant.load_ticket.is_some()
                || grant.first_token.is_some()
                || grant.first_token_logprob.is_some()
                || grant.restore_pos.is_some()
                || grant.restore_plan.is_some()
                || grant.matched_pages != 0
                || grant.snapshots.is_some()
                || !grant.boundary_slots.is_empty()
                || grant
                    .private_slots
                    .iter()
                    .enumerate()
                    .any(|(i, (kind, slot))| {
                        !self.handoff_kinds.contains(kind)
                            || slot.span.is_some()
                            || grant.private_slots[..i]
                                .iter()
                                .any(|(other, _)| kind == other)
                    })
                || grant.page_tables.len() != self.every_kinds.len()
                || self.every_kinds.iter().any(|kind| {
                    !grant
                        .page_tables
                        .iter()
                        .any(|(k, t)| kind == k && t.len() >= m.memory.pages_per_kind as usize)
                })
            {
                return Err(Invalid);
            }
            self.free_slots.swap(0, index);
            if self
                .submit_admitted_at_with_frontier(
                    a.request,
                    role == ExecutionRole::Produce,
                    *grant,
                    a.attempt.output_epoch,
                    vec![],
                    false,
                    None,
                    true,
                )
                .is_err()
            {
                self.free_slots.swap(0, index);
                return Err(Invalid);
            }
        } else {
            let pending = PendingReq::new(a.request, false, None, a.attempt.output_epoch);
            match self.admit_local(local, pending, Some(m.memory.pages_per_kind)) {
                Ok(None) => {}
                Ok(Some(_)) => return Err(Busy),
                Err(_) => return Err(Invalid),
            }
            self.free_slots.remove(index);
        }
        self.active.get_mut(&id).ok_or(Invalid)?.motion =
            Some(Box::new(Motion::Inactive(owner_epoch)));
        let result = (|| {
            let seq = self.active.get(&id).ok_or(Invalid)?;
            let mut maps = Vec::new();
            for (&kind, table) in self.every_kinds.iter().zip(&seq.page_tables) {
                let PageTable::Fixed(pages) = table else {
                    return Err(Unsupported);
                };
                if pages.len() < m.memory.pages_per_kind as usize {
                    return Err(Busy);
                }
                map_budget = map_budget.checked_sub(pages.len()).ok_or(Unsupported)?;
                maps.push(LocalMap {
                    kind,
                    region: self.kv_pool.engine_pool_id(kind),
                    pages: pages.clone(),
                });
            }
            let op = SlotControl::ImportSlotInactive {
                slot,
                owner_epoch,
                spec,
                maps,
                manifest: Box::new(m.clone()),
                state: state.to_vec(),
                media: restore_media,
            };
            if !elastic::check_slot_size(&op) || !bulk && !elastic::check_size(&op) {
                return Err(Unsupported);
            }
            self.check_participants(m, offset, true)?;
            if !media.is_empty() {
                self.stage_cut_media(id, &media, cut.kv_cursor, cut.prompt_len)?;
            }
            self.applied(op, slot, owner_epoch)?;
            if !media.is_empty() {
                self.commit_cut_media(id);
            }
            Ok(())
        })();
        if let Err(err) = result {
            if self.dead.is_none() && !self.recovery.in_progress() {
                self.release_import(id)?;
            }
            return Err(err);
        }
        let journal = &mut self.client.as_mut().unwrap().journal;
        journal.generations.insert(local, generation);
        journal.attempts.insert(id, a.attempt);
        let seq = self.active.get_mut(&id).ok_or(Invalid)?;
        seq.acquired_on_engine = true;
        seq.constrained = constrained;
        seq.constraint_host_cursor = cursor != Cursor::Device;
        seq.constraint_in_self_loop = cursor == Cursor::HostSelfLoop;
        seq.snapshot = super::kv::Snapshot::Disabled;
        seq.staged_ops.clear();
        seq.restore_plan = replay;
        seq.committed = cut.kv_cursor;
        seq.upper = cut.kv_cursor;
        seq.generated = cut.generated_count;
        seq.emitted.clone_from(&e.retained);
        seq.has_sampled = cut.pending_sample.is_some();
        seq.pending_logprob = cut
            .pending_sample
            .as_ref()
            .and_then(|p| p.score.as_ref())
            .map(|s| super::TokenLogprob {
                logprob: s.chosen_logprob,
                top_logprobs: s.top_scores.clone(),
            });
        seq.matched_pages = (cut.protected_end / u64::from(self.caps.page_tokens)) as usize;
        seq.cancel_suffix_build();
        seq.seal_conflicted = !managed || role != ExecutionRole::Produce;
        seq.phase = if seq.has_sampled {
            Phase::Running
        } else {
            Phase::Prefill {
                next: cut.kv_cursor,
            }
        };
        Ok(())
    }

    pub fn activate_imported(&mut self, id: u64, owner_epoch: u64) -> Result<(), RejectReason> {
        self.cut_support(false)?;
        let slot = self.physical_slot(id)?;
        let seq = self.active.get(&id).ok_or(Invalid)?;
        if !seq.live_cut()
            || !matches!(seq.motion.as_deref(), Some(Motion::Inactive(e)) if *e == owner_epoch)
        {
            return Err(Invalid);
        }
        self.applied(
            SlotControl::ActivateSlot { slot, owner_epoch },
            slot,
            owner_epoch,
        )?;
        self.active.get_mut(&id).ok_or(Invalid)?.motion = Some(Box::new(Motion::Running {
            owner: owner_epoch,
            priority: true,
        }));
        self.cache_notify.notify();
        Ok(())
    }

    pub fn abort_import(&mut self, id: u64) -> Result<(), RejectReason> {
        self.cut_support(false)?;
        let Some(seq) = self.active.get(&id) else {
            return if self.queued.iter().any(|q| q.req.id == id) {
                Err(Invalid)
            } else {
                Ok(())
            };
        };
        let Some(Motion::Inactive(epoch)) = seq.motion.as_deref() else {
            return Err(Invalid);
        };
        if !seq.live_cut() {
            return Err(Busy);
        }
        let owner_epoch = *epoch;
        let slot = self.physical_slot(id)?;
        self.applied(
            SlotControl::AbortImport { slot, owner_epoch },
            slot,
            owner_epoch,
        )?;
        self.release_import(id)
    }

    fn release_import(&mut self, id: u64) -> Result<(), RejectReason> {
        let mut seq = self.active.remove(&id).ok_or(Invalid)?;
        seq.cancel_suffix_build();
        self.dispatch_seq_end(id, SeqEnd::Cancelled);
        self.slot_to_req.remove(&seq.slot);
        self.client.as_mut().unwrap().journal.attempts.remove(&id);
        if !seq.external_cache && self.cache.release(seq.lease).is_err() {
            self.handle_dead(Lost {
                reason: "unconfirmed slot mutation (lease release)".into(),
            });
            return Err(RejectReason::Lost);
        }
        self.free_slots.push_front(seq.slot);
        self.clear_grow_backoffs();
        self.cache_notify.notify();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::terminal_history;

    #[test]
    fn wide_stop_lists_validate_the_whole_retained_history() {
        let mut history: Vec<_> = (0..65_536).collect();
        let stops: Vec<_> = (65_536..98_304).collect();
        assert!(!terminal_history(&history, None, &stops));
        assert!(terminal_history(&history, Some(65_535), &stops));
        history[31_999] = 98_303;
        assert!(terminal_history(&history, None, &stops));
    }
}
