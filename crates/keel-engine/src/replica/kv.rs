//! Device page tables and ownership of writes reported by the engine.
use super::{
    ActiveSeq, Advance, Completion, InFlightTicket, KindId, Notice, Phase, Replica, ReplicaError,
    SlotOp, SlotRef, tail_prev_tokens,
};
use crate::planning::{PoolId, SpanEntry, WriteResult};
use keel_engine_protocol::AccessRights;

/// A fixed table only needs one device index per page. Byte ranges carry the
/// original allocation identity, including the region chosen at admission.
#[derive(Debug)]
pub(super) enum PageTable {
    Fixed(Vec<u32>),
    Spans(Vec<SlotRef>),
}

impl PageTable {
    pub(super) fn new(slots: &[SlotRef], variable: bool) -> Self {
        if variable {
            Self::Spans(slots.to_vec())
        } else {
            Self::Fixed(slots.iter().map(|s| s.index).collect())
        }
    }

    pub(super) fn len(&self) -> usize {
        match self {
            Self::Fixed(v) => v.len(),
            Self::Spans(v) => v.len(),
        }
    }

    pub(super) fn swap_remove(&mut self, idx: usize) {
        match self {
            Self::Fixed(v) => {
                v.swap_remove(idx);
            }
            Self::Spans(v) => {
                v.swap_remove(idx);
            }
        }
    }

    pub(super) fn location(&self, index: usize, region: crate::RegionId) -> Option<SlotRef> {
        match self {
            Self::Fixed(ids) => Some(SlotRef {
                region,
                index: *ids.get(index)?,
                span: None,
            }),
            Self::Spans(ranges) => ranges.get(index).copied(),
        }
    }

    pub(super) fn install(
        &self,
        ops: &mut Vec<SlotOp>,
        slot: u32,
        kind: KindId,
        pool_id: PoolId,
        from: usize,
        protected: usize,
    ) {
        let first_page = from as u32;
        match self {
            Self::Fixed(pages) => {
                let split = protected.clamp(from, pages.len());
                for (range, access) in [
                    (from..split, AccessRights::READ_ONLY),
                    (split..pages.len(), AccessRights::READ_WRITE),
                ] {
                    if !range.is_empty() {
                        ops.push(SlotOp::SetPageTable {
                            slot,
                            kind,
                            pool_id,
                            first_page: range.start as u32,
                            access,
                            pages: pages[range].to_vec(),
                        });
                    }
                }
            }
            Self::Spans(ranges) => ops.push(SlotOp::SetSpanTable {
                slot,
                kind,
                pool_id,
                first_page,
                spans: ranges[from..]
                    .iter()
                    .map(|location| {
                        let span = location.span.expect("validated span table");
                        SpanEntry {
                            offset: span.offset,
                            capacity: span.capacity,
                            len: span.len,
                        }
                    })
                    .collect(),
            }),
        }
    }
}

impl ActiveSeq {
    pub(super) fn shared_prefix(&self) -> usize {
        // A rewind can replace the last published page with a private replay page.
        self.matched_pages.max(
            self.sealed_pages
                .saturating_sub(usize::from(self.detached_prompt_page)),
        )
    }

    pub(super) fn accepts_growth(&self, ki: usize, new: &[SlotRef]) -> bool {
        let variable = matches!(self.page_tables[ki], PageTable::Spans(_));
        new.iter()
            .all(|s| valid_address(*s, variable) && s.span.is_none_or(|p| p.len == 0))
    }

    pub(super) fn extend_table(&mut self, ki: usize, kind: KindId, pool: PoolId, new: &[SlotRef]) {
        if !self.accepts_growth(ki, new) {
            self.fail_after_drain(ReplicaError::Invalid("invalid page growth grant"));
            return;
        }
        let table = &mut self.page_tables[ki];
        let first = table.len();
        match table {
            PageTable::Fixed(ids) => ids.extend(new.iter().map(|s| s.index)),
            PageTable::Spans(spans) => spans.extend_from_slice(new),
        }
        self.sent_pages[ki] = table.len();
        table.install(&mut self.staged_ops, self.slot, kind, pool, first, 0);
    }
}

fn valid_address(location: SlotRef, variable: bool) -> bool {
    match location.span {
        Some(span) => {
            variable
                && span.capacity != 0
                && span.len <= span.capacity
                && span.offset.checked_add(span.capacity).is_some()
        }
        None => !variable,
    }
}

pub(super) fn save_state(
    slot: u32,
    kind: KindId,
    pool_id: PoolId,
    location: SlotRef,
    position: u64,
    handoff: bool,
    reusable: bool,
) -> SlotOp {
    match location.span {
        Some(span) => SlotOp::SaveFrontier {
            slot,
            kind,
            pool_id,
            position,
            handoff,
            offset: span.offset,
            capacity: span.capacity,
        },
        None if reusable => SlotOp::SaveFrontier {
            slot,
            kind,
            pool_id,
            position,
            handoff,
            offset: u64::from(location.index),
            capacity: 0,
        },
        None => SlotOp::SaveState {
            slot,
            kind,
            pool_id,
            state_slot: location.index,
            position,
        },
    }
}

pub(super) struct Resume<'a> {
    pub slot: u32,
    pub prefix: &'a [u32],
    pub first_token: Option<u32>,
    pub rng_stream: u64,
}

impl Resume<'_> {
    pub(super) fn load(
        &self,
        kind: KindId,
        pool_id: PoolId,
        src: SlotRef,
        checkpoint: bool,
    ) -> SlotOp {
        let (prev_tokens, prev_count) = tail_prev_tokens(self.prefix, self.first_token.as_slice());
        let slot = self.slot;
        let position = self.prefix.len() as u64;
        let rng_stream = self.rng_stream;
        if src.span.is_some() || checkpoint {
            let (offset, len) = src
                .span
                .map_or((u64::from(src.index), 0), |s| (s.offset, s.len));
            SlotOp::LoadFrontier {
                slot,
                kind,
                pool_id,
                position,
                prev_tokens,
                prev_count,
                rng_stream,
                offset,
                len,
                handoff: self.first_token.is_some(),
            }
        } else {
            SlotOp::LoadState {
                slot,
                kind,
                pool_id,
                state_slot: src.index,
                position,
                prev_tokens,
                prev_count,
                rng_stream,
            }
        }
    }
}

pub(super) struct RestoreAdmission<'a> {
    pub(super) req: &'a super::Request,
    pub(super) prefill_only: bool,
    pub(super) matched: usize,
    pub(super) restore: Option<u64>,
    pub(super) plan: Option<keel_scheduling::kv::RestorePlan>,
    pub(super) handoff: bool,
}

impl Replica {
    /// Page keys include their prefix chain. A borrowed page has the same
    /// logical depth and physical index in its producer's table.
    fn borrowed_end(&self, seq: &ActiveSeq, ops: &[SlotOp]) -> Option<usize> {
        let start = seq.read_only_pages;
        let end = seq.shared_prefix();
        if start >= end || !seq.acquired_on_engine || seq.phase == Phase::Released {
            return None;
        }
        let mut through = start;
        for op in ops {
            let SlotOp::SetPageTable {
                slot,
                kind,
                first_page,
                pages,
                access,
                ..
            } = op
            else {
                continue;
            };
            if access.write || *slot == seq.slot {
                continue;
            }
            let offset = *first_page as usize;
            let lo = through.max(offset);
            let hi = end.min(offset + pages.len());
            if lo >= hi {
                continue;
            }
            let ki = self.every_kinds.iter().position(|k| k == kind)?;
            let PageTable::Fixed(producer) = &seq.page_tables[ki] else {
                continue;
            };
            if let Some(last) = (lo..hi).rev().find(|&i| producer[i] == pages[i - offset]) {
                through = last + 1;
                if through == end {
                    break;
                }
            }
        }
        (through > start).then_some(through)
    }

    pub(super) fn waits_for_frozen_writer(&self, ops: &[SlotOp]) -> bool {
        ops.iter()
            .any(|op| matches!(op, SlotOp::SetPageTable { access, .. } if !access.write))
            && self
                .active
                .values()
                .any(|s| s.held() && self.borrowed_end(s, ops).is_some())
    }

    /// Order the permission change before the first borrower. Only advance
    /// the producer's watermark once the ring accepts the entire batch.
    pub(super) fn share_sealed_pages(&self, ops: &mut Vec<SlotOp>) -> Vec<(u64, usize)> {
        if !ops
            .iter()
            .any(|op| matches!(op, SlotOp::SetPageTable { access, .. } if !access.write))
        {
            return Vec::new();
        }
        let mut updates = Vec::new();
        let mut prefix = Vec::new();
        for (&id, seq) in &self.active {
            let Some(end) = self.borrowed_end(seq, ops) else {
                continue;
            };
            if ops
                .iter()
                .any(|op| matches!(op, SlotOp::Release { slot } if *slot == seq.slot))
            {
                continue;
            }
            let start = seq.read_only_pages;
            for (&kind, table) in self.every_kinds.iter().zip(&seq.page_tables) {
                if let PageTable::Fixed(pages) = table {
                    prefix.push(SlotOp::SetPageTable {
                        slot: seq.slot,
                        kind,
                        pool_id: self.kv_pool.engine_pool_id(kind),
                        first_page: start as u32,
                        access: AccessRights::READ_ONLY,
                        pages: pages[start..end].to_vec(),
                    });
                }
            }
            updates.push((id, end));
        }
        if !prefix.is_empty() {
            prefix.append(ops);
            *ops = prefix;
        }
        updates
    }

    pub(super) fn logical_page_limit(&self) -> u32 {
        self.caps
            .max_context_tokens()
            .div_ceil(self.caps.page_tokens.max(1))
    }

    pub(super) fn page_table(
        &self,
        kind: KindId,
        slots: &[SlotRef],
        matched: usize,
    ) -> Result<PageTable, ReplicaError> {
        let variable = self.caps.span_spec(kind).is_some();
        if slots.len() < matched
            || slots.len() > self.logical_page_limit() as usize
            || slots.iter().enumerate().any(|(idx, s)| {
                !valid_address(*s, variable)
                    || s.span.is_some_and(|p| (p.len != 0) != (idx < matched))
            })
        {
            return Err(ReplicaError::Invalid("invalid KV page grant"));
        }
        Ok(PageTable::new(slots, variable))
    }

    pub(super) fn restore_policy(&self) -> keel_scheduling::kv::RestorePolicy {
        keel_scheduling::kv::RestorePolicy::from_caps(&self.caps)
    }

    pub(super) fn validate_boundary(
        &self,
        slots: &[(KindId, SlotRef)],
    ) -> Result<(), ReplicaError> {
        for (index, &(kind, slot)) in slots.iter().enumerate() {
            if !self.boundary_kinds.contains(&kind)
                || slots[..index].iter().any(|&(other, _)| kind == other)
                || !valid_address(slot, self.caps.span_spec(kind).is_some())
                || slot.span.is_some_and(|span| span.len == 0)
            {
                return Err(ReplicaError::Invalid("invalid boundary snapshot grant"));
            }
        }
        Ok(())
    }

    pub(super) fn prepare_restore(
        &self,
        states: &std::collections::HashMap<KindId, SlotRef>,
        page_tables: &[PageTable],
        admission: RestoreAdmission<'_>,
    ) -> Result<keel_scheduling::kv::RestorePlan, ReplicaError> {
        let RestoreAdmission {
            req,
            prefill_only,
            matched,
            restore,
            plan: restore_plan,
            handoff,
        } = admission;
        let prompt = req.tokens.len();
        let media = &req.media;
        let width = u64::from(self.caps.page_tokens).max(1);
        let protected_end = (matched as u64) * width;
        if let Some(position) = restore {
            if handoff
                || position == 0
                || position >= prompt as u64
                || self.handoff_kinds.is_empty()
                || (!self.every_kinds.is_empty() && position / width > matched as u64)
                || self.handoff_kinds.iter().any(|&k| !self.caps.reusable(k))
            {
                return Err(ReplicaError::Invalid(
                    "invalid checkpoint position or coverage",
                ));
            }
            if !self.every_kinds.is_empty()
                && position > protected_end
                && page_tables.iter().any(|t| t.len() <= matched)
            {
                return Err(ReplicaError::Invalid(
                    "missing writable private tail page for restore position",
                ));
            }
        }
        if let Some(plan) = &restore_plan {
            if plan.prompt_len != prompt as u64
                || plan.is_handoff != handoff
                || (handoff && plan.cursor != prompt as u64)
                || (!handoff && plan.frontier.is_some().then_some(plan.cursor) != restore)
            {
                return Err(ReplicaError::Invalid(
                    "restore plan disagrees with admission",
                ));
            }
            let policy = self.restore_policy();
            let spans: Vec<(u32, u32)> = media.iter().map(|m| m.span).collect();
            let mapped_pages = if self.every_kinds.is_empty() {
                u64::MAX
            } else {
                page_tables
                    .iter()
                    .map(|t| t.len() as u64)
                    .min()
                    .unwrap_or(0)
            };
            keel_scheduling::kv::validate_restore_plan(
                plan,
                &policy,
                &spans,
                protected_end,
                mapped_pages,
            )
            .map_err(ReplicaError::Invalid)?;
        }
        if prefill_only || restore.is_some() || handoff {
            for &kind in &self.handoff_kinds {
                let Some(&state) = states.get(&kind) else {
                    return Err(ReplicaError::Invalid("missing frontier component"));
                };
                if !valid_address(state, self.caps.span_spec(kind).is_some())
                    || ((handoff || restore.is_some()) && state.span.is_some_and(|p| p.len == 0))
                {
                    return Err(ReplicaError::Invalid("invalid frontier grant"));
                }
            }
        }
        if let Some(plan) = restore_plan {
            return Ok(plan);
        }
        let policy = self.restore_policy();
        let pt = policy.page_tokens.max(1);
        let prompt_len = req.tokens.len() as u64;
        let protected_end = (matched as u64) * pt;
        if handoff {
            let (saved, residual) = policy.full_state(prompt_len);
            return keel_scheduling::kv::plan_handoff_restore(
                &policy,
                prompt_len,
                prompt_len,
                protected_end.min(prompt_len),
                0,
                saved,
                residual.valid_mask,
                residual.complete_at_cut,
            )
            .map_err(|_| ReplicaError::Invalid("unsupported handoff cut"));
        }
        let spans: Vec<(u32, u32)> = req.media.iter().map(|m| m.span).collect();
        if let Some(pos) = restore {
            return keel_scheduling::kv::plan_checkpoint(
                &policy,
                pos,
                protected_end,
                prompt_len,
                &spans,
            )
            .ok_or(ReplicaError::Invalid("unsupported checkpoint cut"));
        }
        Ok(keel_scheduling::kv::plan_restore(
            &policy,
            prompt_len,
            protected_end,
            &spans,
            &[],
        ))
    }

    pub(super) fn stage_frontier_loads(
        &self,
        resume: Resume<'_>,
        states: &std::collections::HashMap<KindId, SlotRef>,
        ops: &mut Vec<SlotOp>,
    ) {
        if self.handoff_kinds.is_empty() {
            let (prev_tokens, prev_count) =
                tail_prev_tokens(resume.prefix, resume.first_token.as_slice());
            ops.push(SlotOp::Truncate {
                slot: resume.slot,
                position: resume.prefix.len() as u64,
                prev_tokens,
                prev_count,
                rng_stream: resume.rng_stream,
            });
        }
        for &kind in &self.handoff_kinds {
            ops.push(resume.load(
                kind,
                self.kv_pool.engine_pool_id(kind),
                states[&kind],
                resume.first_token.is_none() || self.caps.reusable(kind),
            ));
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Snapshot {
    Disabled,
    Requested,
    Ready,
    Retained,
}

impl ActiveSeq {
    /// Only freeze the exact prompt cursor. A continuing sequence must never
    /// mutate a partial page retained as part of that checkpoint.
    pub(super) fn saving_prompt(&self) -> bool {
        self.snapshot == Snapshot::Requested
            && self.committed == self.req.tokens.len() as u64
            && self.has_sampled
            && !self.cancelled
            && !self.preempted
            && !self.failed
            && self.pending_finish != Some(super::StreamFinish::Abort)
    }
}

impl Replica {
    pub(super) fn reusable_frontier(&self) -> bool {
        keel_scheduling::kv::can_checkpoint(&self.caps)
    }

    pub(super) fn can_save_prompt(&self, req: &super::Request, frontier_capture: bool) -> bool {
        self.reusable_frontier()
            && (frontier_capture
                || self.every_kinds.is_empty()
                || req
                    .tokens
                    .len()
                    .is_multiple_of(self.caps.page_tokens as usize))
    }

    pub(super) fn hybrid_snapshot(
        &self,
        states: &std::collections::HashMap<KindId, SlotRef>,
        req: &super::Request,
        prefill_only: bool,
        handoff: bool,
        frontier_capture: bool,
    ) -> Snapshot {
        if !prefill_only
            && !handoff
            && self.can_save_prompt(req, frontier_capture)
            && self.handoff_kinds.iter().all(|&kind| {
                states
                    .get(&kind)
                    .is_some_and(|s| valid_address(*s, self.caps.span_spec(kind).is_some()))
            })
        {
            Snapshot::Requested
        } else {
            Snapshot::Disabled
        }
    }

    pub(super) fn checkpoint_metadata(
        &self,
        seq: &ActiveSeq,
    ) -> Option<(super::CheckpointKey, Vec<super::Key>)> {
        let pages = seq.req.tokens.len().checked_div(seq.salt.page_tokens())?;
        let keys = seq.page_keys.get(..pages)?;
        let key =
            crate::cache::checkpoint_key(&self.caps, &seq.req, keys, seq.req.tokens.len() as u64)?;
        Some((key, keys.to_vec()))
    }

    pub(super) fn retain_prompt(&mut self, seq: &mut ActiveSeq) {
        if seq.snapshot != Snapshot::Ready
            || seq.failed
            || seq.cancelled
            || seq.preempted
            || seq.pending_finish == Some(super::StreamFinish::Abort)
            || seq.pending_retry.is_some()
            || !seq.pending_seals.is_empty()
        {
            return;
        }
        seq.snapshot = Snapshot::Retained;
        // Emit optional prompt frontier capture at `P` (aligned or with private tail)
        // for host Frontier Group retention, independent of GPU workspace retention.
        let pt = self.caps.page_tokens.max(1) as u64;
        let pos = seq.req.tokens.len() as u64;
        let aligned = pos.is_multiple_of(pt);
        if seq.frontier_capture && self.reusable_frontier() && !seq.seal_conflicted {
            let full_pages = (pos / pt) as u32;
            let Some(p_keys) = seq.page_keys.get(..full_pages as usize) else {
                return;
            };
            let tail_len = (pos % pt) as u32;
            let tail_slots = if tail_len > 0 {
                self.collect_tail_slots(seq, full_pages as usize)
            } else {
                Vec::new()
            };
            let state_slots: Vec<(KindId, SlotRef)> =
                seq.state_slots.iter().map(|(&k, &s)| (k, s)).collect();
            let Some((intervals, residual)) = self.frontier_state(pos, &state_slots) else {
                return;
            };
            if seq.external_cache {
                self.notices.push(Notice::FrontierCaptureReady {
                    req_id: seq.req.id,
                    lease: seq.lease,
                    epoch: seq.epoch,
                    point: keel_pages::FrontierPoint::Prompt,
                    position: pos,
                    required_sealed_depth: full_pages,
                    tail_len,
                    tail_slots,
                    state_slots,
                    page_keys: p_keys.to_vec(),
                    tokens: seq.req.tokens.clone(),
                    media: seq.req.media.clone(),
                    tenant: seq.req.tenant.clone(),
                    intervals,
                    residual,
                    trim_mismatch: false,
                });
            } else if self.cache.has_frontier_pools() {
                self.start_local_frontier_capture(
                    None,
                    seq.lease,
                    keel_pages::FrontierPoint::Prompt,
                    u64::from(seq.epoch),
                    pos,
                    full_pages,
                    tail_len,
                    &tail_slots,
                    &state_slots,
                    p_keys,
                    &seq.req.tokens,
                    &seq.req.media,
                    &seq.req.tenant,
                    intervals,
                    residual,
                );
            }
        }
        if seq.frontier_capture {
            // Saving the terminal state into a prompt DMA source would race
            // the host copy. The lease keeps the original slots until release.
            seq.state_slots
                .retain(|kind, _| !self.handoff_kinds.contains(kind));
        }
        if aligned || self.every_kinds.is_empty() {
            if seq.external_cache {
                self.notices
                    .push(Notice::CheckpointReady { lease: seq.lease });
            } else if !self.cache.has_frontier_pools()
                && let Some((key, keys)) = self.checkpoint_metadata(seq)
            {
                let states: Vec<_> = seq
                    .state_slots
                    .iter()
                    .map(|(&kind, &s)| (kind, s))
                    .collect();
                let _ = self.cache.retain_checkpoint(seq.lease, key, &keys, &states);
            }
        }
    }
}

/// Captured at submission, after deferred Release ops have been prepended.
#[derive(Debug)]
pub(super) struct SpanSave {
    op_index: u32,
    slot: u32,
    kind: KindId,
    position: u64,
    offset: u64,
    capacity: u64,
}

impl SpanSave {
    pub(super) fn collect(ops: &[SlotOp]) -> Vec<Self> {
        ops.iter()
            .enumerate()
            .filter_map(|(i, op)| match *op {
                SlotOp::SaveFrontier {
                    slot,
                    kind,
                    position,
                    offset,
                    capacity,
                    ..
                } if capacity != 0 => Some(Self {
                    op_index: i as u32,
                    slot,
                    kind,
                    position,
                    offset,
                    capacity,
                }),
                _ => None,
            })
            .collect()
    }
}

#[derive(Clone, Copy)]
enum Destination {
    State(KindId),
    Boundary { page: usize, column: usize },
    Page { column: usize, page: usize },
}

impl Destination {
    fn address(self, seq: &mut ActiveSeq) -> Option<&mut SlotRef> {
        match self {
            Self::State(kind) => seq.state_slots.get_mut(&kind),
            Self::Boundary { page, column } => seq
                .pending_seals
                .iter_mut()
                .find(|ps| ps.page_idx == page)?
                .boundary_slots
                .get_mut(column),
            Self::Page { column, page } => match &mut seq.page_tables[column] {
                PageTable::Spans(v) => v.get_mut(page),
                PageTable::Fixed(_) => None,
            },
        }
    }
}

fn report_len(
    writes: &[WriteResult],
    key: (u32, u32, u32),
    capacity: u64,
) -> Result<u64, ReplicaError> {
    let idx = writes
        .binary_search_by_key(&key, |w| (w.op_index, w.slot, w.index))
        .map_err(|_| ReplicaError::Invalid("missing byte arena write report"))?;
    let len = writes[idx].len;
    if len == 0 || len > capacity {
        return Err(ReplicaError::Invalid("invalid byte arena write length"));
    }
    Ok(len)
}

impl Replica {
    /// Check the entire receipt before exposing any new address. An op-only
    /// Save has no MemberResult. It is correlated by ticket and op index.
    pub(super) fn commit_writes(
        &mut self,
        flight: &InFlightTicket,
        comp: &Completion,
    ) -> Result<(), ReplicaError> {
        if comp.writes.is_empty() && flight.span_saves.is_empty() && !self.variable_pages {
            return Ok(());
        }
        let writes = &comp.writes;
        if !writes.windows(2).all(|w| {
            (w[0].op_index, w[0].slot, w[0].index) < (w[1].op_index, w[1].slot, w[1].index)
        }) {
            return Err(ReplicaError::Invalid("duplicate or unordered span reports"));
        }
        let pt = u64::from(self.caps.page_tokens);
        let mut pending = Vec::new();
        let mut deferred_decode_spans = Vec::new();
        let mut seen = 0usize;
        for save in &flight.span_saves {
            if comp.op_faults.iter().any(|f| f.op_index == save.op_index) {
                continue;
            }
            let len = report_len(writes, (save.op_index, save.slot, 0), save.capacity)?;
            seen += 1;
            let dest =
                if let Some(column) = self.boundary_kinds.iter().position(|&k| k == save.kind) {
                    let page = (save.position / pt)
                        .checked_sub(1)
                        .ok_or(ReplicaError::Invalid("invalid boundary cursor"))?;
                    Destination::Boundary {
                        page: page as usize,
                        column,
                    }
                } else {
                    Destination::State(save.kind)
                };
            let id = *self
                .slot_to_req
                .get(&save.slot)
                .ok_or(ReplicaError::Invalid("orphan save report"))?;
            let seq = self
                .active
                .get_mut(&id)
                .ok_or(ReplicaError::Invalid("missing save owner"))?;
            let address = dest
                .address(seq)
                .and_then(|s| s.span)
                .ok_or(ReplicaError::Invalid("save destination is absent"))?;
            if address.offset != save.offset || address.capacity != save.capacity {
                return Err(ReplicaError::Invalid("stale save destination"));
            }
            pending.push((id, dest, len));
        }
        if self.variable_pages {
            for member in &flight.members {
                let Some(seq) = self.active.get(&member.req_id) else {
                    continue;
                };
                let Some(result) = comp.results.iter().find(|r| r.slot == member.slot) else {
                    continue;
                };
                if result.fault.is_some() || matches!(member.advance, Advance::SpecDraft { .. }) {
                    continue;
                }
                if seq.epoch != member.epoch
                    || seq.phase == Phase::Fenced
                    || !member.valid_cut(seq, result)
                {
                    // Discard these receipts. Completion handling fences invalid cursors
                    // without affecting the other members of this ticket.
                    seen += writes
                        .iter()
                        .filter(|w| w.slot == member.slot && w.page_kind().is_some())
                        .count();
                    continue;
                }
                let start = (seq.committed / pt) as usize;
                let end = (result.committed_pos / pt) as usize;
                for (column, table) in seq.page_tables.iter().enumerate() {
                    let PageTable::Spans(ranges) = table else {
                        continue;
                    };
                    let kind = self.every_kinds[column];
                    let pages = ranges
                        .get(start..end)
                        .ok_or(ReplicaError::Invalid("span cursor exceeds table"))?;
                    for (i, entry) in pages.iter().enumerate() {
                        let page = i + start;
                        let span = entry.span.expect("validated table");
                        if span.len != 0 {
                            continue;
                        }
                        let key = (u32::MAX - u32::from(kind.0), member.slot, page as u32);
                        let len = report_len(writes, key, span.capacity)?;
                        seen += 1;
                        // The output validator can rewind generated KV into the same
                        // private range. Only published prompt pages may shrink immediately;
                        // generated decode page spans are deferred until terminal publication.
                        if page < seq.req.tokens.len() / pt as usize
                            && page >= seq.queued_seal_pages
                        {
                            pending.push((member.req_id, Destination::Page { column, page }, len));
                        } else if page >= seq.queued_seal_pages {
                            deferred_decode_spans.push((member.req_id, column, page, len));
                        }
                    }
                }
            }
        }
        if seen != writes.len() {
            return Err(ReplicaError::Invalid("unexpected span report"));
        }
        for (id, target, len) in pending {
            let seq = self.active.get_mut(&id).expect("validated write owner");
            let lease = seq.lease;
            let external = seq.external_cache;
            let slot = target.address(seq).expect("validated destination");
            let span = slot.span.as_mut().expect("validated span");
            span.len = len;
            // Never advertise the unused suffix after returning it to the allocator.
            span.capacity = len;
            if external {
                let page = match target {
                    Destination::Page { column, page } => Some((self.every_kinds[column], page)),
                    _ => None,
                };
                self.notices.push(Notice::SpanWritten {
                    lease,
                    page,
                    slot: *slot,
                });
            } else {
                self.cache.commit_span(lease, *slot)?;
            }
        }
        for (id, column, page, len) in deferred_decode_spans {
            if let Some(seq) = self.active.get_mut(&id) {
                seq.pending_decode_spans.insert((column, page), len);
            }
        }
        Ok(())
    }

    /// Commits deferred variable-length decode spans in `start_page..end_page` during
    /// the terminal publication phase before sealing those pages.
    pub(super) fn commit_terminal_spans(
        &mut self,
        req_id: u64,
        start_page: usize,
        end_page: usize,
    ) -> bool {
        let mut to_commit = Vec::new();
        let Some(seq) = self.active.get(&req_id) else {
            return false;
        };
        for (column, table) in seq.page_tables.iter().enumerate() {
            let PageTable::Spans(ranges) = table else {
                continue;
            };
            for page in start_page..end_page {
                let Some(entry) = ranges.get(page) else {
                    return false;
                };
                let Some(span) = entry.span else {
                    return false;
                };
                if span.len != 0 {
                    continue;
                }
                let Some(&len) = seq.pending_decode_spans.get(&(column, page)) else {
                    return false;
                };
                if len == 0 || len > span.capacity {
                    return false;
                }
                to_commit.push((column, page, len));
            }
        }
        for (column, page, len) in to_commit {
            let seq = self.active.get_mut(&req_id).expect("active seq");
            let lease = seq.lease;
            let external = seq.external_cache;
            seq.pending_decode_spans.remove(&(column, page));
            let Some(slot) = (Destination::Page { column, page }).address(seq) else {
                return false;
            };
            let span = slot.span.as_mut().expect("validated span");
            span.len = len;
            span.capacity = len;
            if external {
                self.notices.push(Notice::SpanWritten {
                    lease,
                    page: Some((self.every_kinds[column], page)),
                    slot: *slot,
                });
            } else if self.cache.commit_span(lease, *slot).is_err() {
                return false;
            }
        }
        true
    }
}
