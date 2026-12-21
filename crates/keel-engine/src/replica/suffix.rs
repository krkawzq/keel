use super::*;
use crate::planning::InputSource;
use crate::sched::StepPlan;
use crate::suffix::{ASYNC_SUFFIX_BUILD_THRESHOLD, SharedSuffixRing};
use std::sync::atomic::Ordering;

/// Minimum exact suffix match length when every active member hits and GPU `SpecDraft` is skipped.
pub(super) const SUFFIX_ALL_HIT_MIN_MATCH: usize = 5;
/// Minimum exact suffix match length when replacing a neural draft in a mixed or Depth-2 wave.
pub(super) const SUFFIX_MIXED_MIN_MATCH: usize = 6;
/// Maximum distinct `cache_scope` (tenant) shared 128K suffix rings retained per `Replica`.
const MAX_SHARED_SUFFIX_SCOPES: usize = 64;

fn seq_tail_slice(
    prompt: &[u32],
    emitted: &[u32],
    buf: &mut [u32; crate::suffix::MAX_MATCH],
) -> usize {
    let total = prompt.len().saturating_add(emitted.len());
    let take = total.min(buf.len());
    if take == 0 {
        return 0;
    }
    let from_emitted = emitted.len().min(take);
    let from_prompt = take - from_emitted;
    if from_prompt > 0 {
        let p_start = prompt.len() - from_prompt;
        buf[..from_prompt].copy_from_slice(&prompt[p_start..]);
    }
    if from_emitted > 0 {
        let e_start = emitted.len() - from_emitted;
        buf[from_prompt..take].copy_from_slice(&emitted[e_start..]);
    }
    take
}

/// Pre-staging snapshot for one sequence mutated by host suffix drafting, restored if
/// step assembly is deferred (`StepFill::Pending`) or submission fails.
pub(super) struct StagedSuffixRollback {
    req_id: u64,
    prev_drafted: bool,
    prev_drafted_width: u16,
    prev_draft_tokens: Vec<u32>,
    prev_pending: bool,
    prev_continuing: bool,
}

pub(super) fn observe_depth2_rejected(members: u64) {
    if members != 0 {
        keel_observability::count("keel_engine_suffix_depth2_rejected_total", members);
    }
}

impl ActiveSeq {
    fn suffix_eligible(&self, width: u16, context: u64) -> bool {
        !self.constraint_host_cursor
            && !self.emitted.is_empty()
            && self.req.media.is_empty()
            && self.req.max_new_tokens.saturating_sub(self.generated) > u32::from(width)
            && context.saturating_sub(self.upper) > u64::from(width)
    }

    fn suffix_minimum(&self, adaptive: bool, width: u16, mixed: bool) -> usize {
        if adaptive {
            self.suffix_gate
                .minimum(&self.req.sampling, self.generated, width, mixed)
        } else if mixed {
            SUFFIX_MIXED_MIN_MATCH
        } else {
            SUFFIX_ALL_HIT_MIN_MATCH
        }
    }

    fn expect_continuation(&self, adaptive: bool, width: u16, context: u64) -> bool {
        let rows = 2 * (u32::from(width) + 1);
        !adaptive
            || (self.suffix_gate.continuing(self.generated, width)
                && self.req.max_new_tokens.saturating_sub(self.generated) >= rows
                && context.saturating_sub(self.upper) >= u64::from(rows))
    }

    /// Components and policy see the logical Verify input. Materialize its
    /// explicit wire slice only after the component records are ready.
    pub(super) fn write_host_proposal(&self, step: &mut StepBatch, index: usize) {
        let member = &mut step.members[index];
        debug_assert_eq!(member.slot, self.slot);
        debug_assert_eq!(usize::from(member.spec_width), self.draft_tokens.len());
        member.input_source = InputSource::Tokens;
        member.tokens_offset = step.tokens.len() as u32;
        member.tokens_len = u32::from(member.spec_width) + 1;
        step.tokens
            .push(*self.emitted.last().expect("staged Verify anchor"));
        step.tokens.extend_from_slice(&self.draft_tokens);
    }

    pub(super) fn cancel_suffix_build(&mut self) {
        if let Some(flag) = self.suffix_cancel.take() {
            flag.store(true, Ordering::Relaxed);
        }
    }
}

impl Replica {
    /// Launch off-thread 64K / dual-window suffix index construction when a long prompt
    /// is admitted so entering Decode never stalls the reactor thread.
    pub(super) fn maybe_start_async_suffix_build(&mut self, seq: &mut ActiveSeq) {
        if self.speculation.suffix_max_tokens == 0
            || seq.req.max_new_tokens.saturating_sub(seq.generated) <= 1
            || seq.prefill_only
            || !seq.req.media.is_empty()
            || seq.suffix.is_some()
            || seq.suffix_cancel.is_some()
        {
            return;
        }
        let prompt_len = seq
            .req
            .tokens
            .len()
            .saturating_sub(seq.replayed_emitted_len);
        if prompt_len < ASYNC_SUFFIX_BUILD_THRESHOLD {
            return;
        }
        let cancel = self
            .suffix_pool
            .submit(seq.req.id, seq.epoch, &seq.req.tokens[..prompt_len]);
        seq.suffix_cancel = cancel;
    }

    /// Non-blockingly install completed background suffix indices onto matching live sequences.
    pub(super) fn poll_suffix_builds(&mut self) {
        let mut ready = std::mem::take(&mut self.suffix_ready_buf);
        ready.clear();
        self.suffix_pool.drain_ready(&mut ready);
        for mut res in ready.drain(..) {
            if let Some(seq) = self.active.get_mut(&res.req_id)
                && seq.epoch == res.epoch
                && seq
                    .suffix_cancel
                    .as_ref()
                    .is_some_and(|handle| Arc::ptr_eq(handle, &res.cancel))
                && !seq.cancelled
                && !seq.failed
            {
                // A tenant-ring proposal can be staged while this index builds.
                if let Some(current) = &seq.suffix {
                    res.drafter.pending = current.pending;
                    res.drafter.continuing = current.continuing;
                }
                seq.suffix = Some(res.drafter);
                seq.suffix_cancel = None;
            }
        }
        self.suffix_ready_buf = ready;
    }

    /// Append newly committed tokens into this tenant's isolated 128K shared suffix ring.
    pub(super) fn record_shared_suffix_tokens(
        &mut self,
        tenant: &[u8],
        seq_id: u64,
        tokens: &[u32],
    ) {
        if self.speculation.suffix_max_tokens == 0 || tenant.is_empty() || tokens.is_empty() {
            return;
        }
        self.shared_suffix_touch = self.shared_suffix_touch.wrapping_add(1);
        let touch = self.shared_suffix_touch;
        if let Some(ring) = self.shared_suffix_rings.get_mut(tenant) {
            ring.append_for_seq(seq_id, tokens, touch);
            return;
        }
        if self.shared_suffix_rings.len() >= MAX_SHARED_SUFFIX_SCOPES
            && let Some(evict_key) = self
                .shared_suffix_rings
                .iter()
                .min_by_key(|(_, r)| r.last_touch)
                .map(|(k, _)| k.clone())
        {
            self.shared_suffix_rings.remove(&evict_key);
        }
        let mut ring = SharedSuffixRing::default();
        ring.append_for_seq(seq_id, tokens, touch);
        self.shared_suffix_rings.insert(tenant.to_vec(), ring);
    }

    fn query_shared_suffix(
        shared_rings: &HashMap<Vec<u8>, SharedSuffixRing>,
        seq: &ActiveSeq,
        prompt_len: usize,
        width: usize,
        min_match: usize,
        vocab_size: u32,
    ) -> Option<crate::suffix::SuffixProposal> {
        if seq.req.tenant.is_empty() {
            return None;
        }
        let ring = shared_rings.get(&seq.req.tenant)?;
        let mut tail_buf = [0u32; crate::suffix::MAX_MATCH];
        let n = seq_tail_slice(&seq.req.tokens[..prompt_len], &seq.emitted, &mut tail_buf);
        let prop = ring.propose_for_tail(&tail_buf[..n], width, min_match)?;
        prop.tokens
            .iter()
            .all(|&token| token < vocab_size)
            .then_some(prop)
    }

    /// Restores sequence state staged by `stage_suffix_drafts` or `stage_suffix_verify_overrides`
    /// when a planned step is deferred or fails before the engine owns the ticket.
    pub(super) fn rollback_staged_suffix(&mut self, rollbacks: Vec<StagedSuffixRollback>) {
        for rb in rollbacks {
            if let Some(seq) = self.active.get_mut(&rb.req_id) {
                seq.drafted = rb.prev_drafted;
                seq.drafted_width = rb.prev_drafted_width;
                seq.draft_tokens = rb.prev_draft_tokens;
                if let Some(d) = &mut seq.suffix {
                    d.pending = rb.prev_pending;
                    d.continuing = rb.prev_continuing;
                }
            }
        }
    }

    fn suffix_proposal(
        pool: &mut crate::suffix::SuffixBuildPool,
        shared: &HashMap<Vec<u8>, SharedSuffixRing>,
        seq: &mut ActiveSeq,
        width: usize,
        minimum: usize,
        vocab_size: u32,
    ) -> Option<crate::suffix::SuffixProposal> {
        let prompt_len = seq
            .req
            .tokens
            .len()
            .saturating_sub(seq.replayed_emitted_len);
        let prompt = &seq.req.tokens[..prompt_len];
        if (seq.suffix.is_none() || seq.suffix_cancel.is_some())
            && prompt_len >= ASYNC_SUFFIX_BUILD_THRESHOLD
        {
            if seq.suffix_cancel.is_none() {
                seq.suffix_cancel = pool.submit(seq.req.id, seq.epoch, prompt);
            }
        } else {
            let drafter = seq.suffix.get_or_insert_with(Default::default);
            drafter.sync(prompt, &seq.emitted);
            if let Some(p) = drafter.propose_with_min(width, minimum)
                && p.tokens.iter().all(|&token| token < vocab_size)
            {
                return Some(p);
            }
        }
        // Shared proposals always need at least six matching tokens.
        Self::query_shared_suffix(
            shared,
            seq,
            prompt_len,
            width,
            minimum.max(SUFFIX_MIXED_MIN_MATCH),
            vocab_size,
        )
    }

    /// A dependent fused Decode has no paired Verify. Probe the last committed
    /// prefix only to decide whether to wait. The next fresh turn must look up
    /// the actual anchor again before staging any tokens.
    pub(super) fn probe_fused_suffix(
        pool: &mut crate::suffix::SuffixBuildPool,
        shared: &HashMap<Vec<u8>, SharedSuffixRing>,
        seq: &mut ActiveSeq,
        limit: u16,
        caps: &Capabilities,
    ) -> bool {
        let width = seq.drafted_width;
        (1..=limit).contains(&width)
            && seq.suffix_eligible(width, u64::from(caps.max_context_tokens()))
            && Self::suffix_proposal(
                pool,
                shared,
                seq,
                usize::from(width),
                seq.suffix_minimum(true, width, false),
                caps.vocab_size,
            )
            .is_some()
    }

    /// Widen only a fully staged host batch. The policy reserved the neural
    /// shape, so additional rows must already be mapped for every member.
    pub(super) fn widen_suffix_verify(
        &mut self,
        plan: &mut StepPlan,
        staged: &[StagedSuffixRollback],
        fresh: bool,
    ) {
        if staged.is_empty()
            || staged.len() != plan.members.len()
            || plan.step.mode != ExecMode::SpecVerify
            || plan.step.verify_width.is_some()
        {
            return;
        }
        let Some(limit) = self.caps.extensions["max_host_verify_width"].as_u64() else {
            return;
        };
        let width = limit.min(u64::from(self.speculation.suffix_max_tokens)) as u16;
        let rows = u32::from(width) + 1;
        if plan.step.members.iter().any(|m| m.spec_width >= width)
            || plan.members.len() > (self.caps.max_batch_tokens / rows) as usize
            || self
                .client
                .as_ref()
                .is_none_or(|c| c.plan.resources.strict_graph_capture)
        {
            return;
        }
        let context = u64::from(self.caps.max_context_tokens());
        let adaptive = self.speculation.adaptive_suffix;
        let mut proposals = Vec::with_capacity(staged.len());
        for entry in staged {
            let seq = self.active.get_mut(&entry.req_id).unwrap();
            if !seq.suffix_gate.can_widen(seq.generated, width)
                || !seq.suffix_eligible(width, context)
                || seq.page_tables.first().is_some_and(|table| {
                    seq.upper + u64::from(rows)
                        > table.len() as u64 * u64::from(self.caps.page_tokens)
                })
            {
                return;
            }
            let Some(proposal) = Self::suffix_proposal(
                &mut self.suffix_pool,
                &self.shared_suffix_rings,
                seq,
                usize::from(width),
                seq.suffix_minimum(adaptive, width, !fresh),
                self.caps.vocab_size,
            ) else {
                return;
            };
            proposals.push(proposal);
        }
        for ((entry, proposal), (member, mp)) in staged
            .iter()
            .zip(proposals)
            .zip(plan.step.members.iter_mut().zip(&mut plan.members))
        {
            let seq = self.active.get_mut(&entry.req_id).unwrap();
            debug_assert_eq!(seq.slot, member.slot);
            seq.draft_tokens = proposal.tokens;
            seq.drafted_width = width;
            seq.suffix.as_mut().unwrap().continuing =
                proposal.has_continuation && seq.expect_continuation(adaptive, width, context);
            member.spec_width = width;
            mp.advance = Advance::SpecVerify { max_rows: rows };
        }
    }

    /// Only a complete wave can skip neural Draft on a fused or strict capture.
    pub(super) fn stage_suffix_drafts(&mut self, plan: &mut StepPlan) -> Vec<StagedSuffixRollback> {
        self.poll_suffix_builds();
        let Some(first) = plan.step.members.first() else {
            return Vec::new();
        };
        let width = first.spec_width;
        if width == 0
            || width > self.speculation.suffix_max_tokens
            || plan
                .step
                .members
                .iter()
                .any(|m| m.spec_width != width || m.input_source != InputSource::UseLastSampled)
        {
            return Vec::new();
        }
        let context = u64::from(self.caps.max_context_tokens());
        let vocab_size = self.caps.vocab_size;
        let mut hits = Vec::new();
        for m in &plan.step.members {
            let Some(&req_id) = self.slot_to_req.get(&m.slot) else {
                return Vec::new();
            };
            let Some(seq) = self.active.get_mut(&req_id) else {
                return Vec::new();
            };
            // Only an idle sequence owns the anchor for a fresh proposal.
            if seq.verify_in_flight
                || seq.in_flight != 0
                || seq.drafted
                || !seq.suffix_eligible(width, context)
            {
                continue;
            }
            if let Some(proposal) = Self::suffix_proposal(
                &mut self.suffix_pool,
                &self.shared_suffix_rings,
                seq,
                usize::from(width),
                seq.suffix_minimum(self.speculation.adaptive_suffix, width, false),
                vocab_size,
            ) {
                hits.push((seq.req.id, proposal));
            }
        }
        if hits.is_empty() {
            return Vec::new();
        }
        let all_hit = hits.len() == plan.members.len();
        if !all_hit {
            // An isolated hit cannot skip the fused peer kernel. Splitting the
            // ticket would also discard the dependent cursor chain.
            if plan.step.mode == ExecMode::Decode {
                return Vec::new();
            }
            if self
                .client
                .as_ref()
                .unwrap()
                .plan
                .resources
                .strict_graph_capture
            {
                return Vec::new();
            }
            hits.retain_mut(|(id, proposal)| {
                let seq = self.active.get_mut(id).unwrap();
                let minimum = seq.suffix_minimum(self.speculation.adaptive_suffix, width, true);
                if proposal.match_len >= minimum {
                    return true;
                }
                // A weaker local hit can hide an older match or a tenant continuation.
                let Some(stronger) = Self::suffix_proposal(
                    &mut self.suffix_pool,
                    &self.shared_suffix_rings,
                    seq,
                    usize::from(width),
                    minimum,
                    vocab_size,
                ) else {
                    return false;
                };
                *proposal = stronger;
                true
            });
            if hits.is_empty() {
                return Vec::new();
            }
        }
        let mut rollbacks = Vec::with_capacity(hits.len());
        for (id, proposal) in hits {
            let seq = self.active.get_mut(&id).unwrap();
            let (prev_pending, prev_continuing) = seq
                .suffix
                .as_ref()
                .map_or((false, false), |d| (d.pending, d.continuing));
            rollbacks.push(StagedSuffixRollback {
                req_id: id,
                prev_drafted: seq.drafted,
                prev_drafted_width: seq.drafted_width,
                prev_draft_tokens: std::mem::replace(&mut seq.draft_tokens, proposal.tokens),
                prev_pending,
                prev_continuing,
            });
            seq.drafted = true;
            seq.drafted_width = width;
            let continuing = all_hit
                && proposal.has_continuation
                && seq.expect_continuation(self.speculation.adaptive_suffix, width, context);
            let drafter = seq.suffix.get_or_insert_with(Default::default);
            drafter.pending = true;
            drafter.continuing = continuing;
        }
        let was_fused = plan.step.mode == ExecMode::Decode;
        if all_hit {
            plan.step.mode = ExecMode::SpecVerify;
            for (m, mp) in plan.step.members.iter_mut().zip(&mut plan.members) {
                m.input_source = InputSource::UseDraftBuffer;
                m.flags |= member_flags::SAMPLE;
                mp.advance = Advance::SpecVerify {
                    max_rows: u32::from(width) + 1,
                };
            }
        } else {
            let neural = |slot| !self.active[&self.slot_to_req[&slot]].drafted;
            plan.step.members.retain(|m| neural(m.slot));
            plan.members.retain(|m| neural(m.slot));
        }
        if was_fused {
            self.policy.on_draft_turn_rewritten();
        }
        rollbacks
    }

    /// Upgrade eligible members of a `SpecVerify` step (including Depth-2 waves where a
    /// dependent `SpecDraft` is still in flight with `in_flight == 1`) using
    /// host suffix matches once the prior `SpecVerify` has committed its anchor.
    pub(super) fn stage_suffix_verify_overrides(
        &mut self,
        plan: &mut StepPlan,
    ) -> Vec<StagedSuffixRollback> {
        self.poll_suffix_builds();
        let context = u64::from(self.caps.max_context_tokens());
        let vocab_size = self.caps.vocab_size;
        let mut rollbacks = Vec::new();
        for m in &plan.step.members {
            let width = m.spec_width;
            if width == 0
                || width > self.speculation.suffix_max_tokens
                || m.input_source != InputSource::UseDraftBuffer
            {
                continue;
            }
            let Some(&req_id) = self.slot_to_req.get(&m.slot) else {
                continue;
            };
            let Some(seq) = self.active.get_mut(&req_id) else {
                continue;
            };
            if seq.verify_in_flight
                || seq.in_flight > 1
                || seq.suffix.as_ref().is_some_and(|d| d.pending)
                || !seq.suffix_eligible(width, context)
            {
                continue;
            }
            if let Some(prop) = Self::suffix_proposal(
                &mut self.suffix_pool,
                &self.shared_suffix_rings,
                seq,
                usize::from(width),
                seq.suffix_minimum(self.speculation.adaptive_suffix, width, true),
                vocab_size,
            ) {
                let (prev_pending, prev_continuing) = seq
                    .suffix
                    .as_ref()
                    .map_or((false, false), |d| (d.pending, d.continuing));
                rollbacks.push(StagedSuffixRollback {
                    req_id,
                    prev_drafted: seq.drafted,
                    prev_drafted_width: seq.drafted_width,
                    prev_draft_tokens: std::mem::replace(&mut seq.draft_tokens, prop.tokens),
                    prev_pending,
                    prev_continuing,
                });
                let continuing = prop.has_continuation
                    && seq.expect_continuation(self.speculation.adaptive_suffix, width, context);
                let drafter = seq.suffix.get_or_insert_with(Default::default);
                drafter.pending = true;
                drafter.continuing = continuing;
            }
        }
        rollbacks
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::suffix::{SuffixDrafter, WINDOW};

    #[test]
    fn exact_copy_recovers_from_misses_in_each_window() {
        let source: Vec<u32> = (1000..1500).collect();
        for location in ["tail", "head", "ring"] {
            let mut ring = SharedSuffixRing::default();
            let mut prompt = source.clone();
            match location {
                "ring" => {
                    ring.append_for_seq(1, &source, 1);
                    prompt.clear();
                }
                "head" => prompt.resize(WINDOW + 1, 10),
                _ => {}
            }
            for temperature in [0.0, 0.6, 1.0] {
                let params = SamplingParams {
                    temperature,
                    ..Default::default()
                };
                let mut gate = suffix_gate::SuffixGate::default();
                let mut index = SuffixDrafter::default();
                let mut emitted: Vec<u32> = (10_000..10_200).collect();
                for end in 1..=200 {
                    gate.observe(end % 10 >= 9 || end % 10 == 0, 5, 0, 5, end);
                }
                assert_eq!(
                    gate.minimum(&params, 200, 5, true),
                    crate::suffix::MAX_MATCH
                );
                let mut copied = 0;
                let mut hits = 0;
                while copied + 6 <= source.len() {
                    index.sync(&prompt, &emitted);
                    let minimum = gate.minimum(&params, emitted.len() as u32, 5, true);
                    let mut tail = [0; crate::suffix::MAX_MATCH];
                    let n = seq_tail_slice(&prompt, &emitted, &mut tail);
                    let proposal = index
                        .propose_with_min(5, minimum)
                        .or_else(|| ring.propose_for_tail(&tail[..n], 5, minimum));
                    let host = proposal.is_some();
                    if let Some(p) = proposal {
                        assert_eq!(p.tokens, source[copied..copied + 5]);
                        hits += 1;
                    } else {
                        assert!(copied < 8);
                    }
                    let advance = if host { 6 } else { 1 };
                    emitted.extend_from_slice(&source[copied..copied + advance]);
                    copied += advance;
                    gate.observe(host, 5, if host { 5 } else { 0 }, 5, emitted.len() as u32);
                }
                assert_eq!(hits, 82);
                assert_eq!(copied, 500);
            }
        }
    }
}
