//! CPU slot fences. Single-rank local imports carry page planes. Multi-rank
//! imports require the node to deliver all page planes before activation.
//! A digest after the two private accumulators checks their logical order.

use super::*;
use keel_engine_protocol::elastic::{LocalMap, STATE_LIMIT, SlotControl, SlotReply, StateCodec};

pub(super) enum Barrier {
    Frozen(u64, Vec<u8>),
    Inactive(u64),
}

impl MockConfig {
    pub(super) fn supports_cuts(&self) -> bool {
        self.exact_resume
            && !self.request_mode
            && self.ranks > 0
            && self.gpu_ordinals.is_empty()
            && self.page_groups.is_empty()
            && !self.variable_pages
            && !self.variable_frontier
    }

    fn codec(&self) -> StateCodec {
        let schema = serde_json::to_vec(&(
            "mock.cpu.v2",
            self.slot_bytes,
            self.page_tokens,
            self.state_only,
            self.layout,
            (
                self.ranks,
                &self.state_ranks,
                self.replicated_pages,
                self.has_handoff,
                self.has_boundary,
                self.layer_planes,
            ),
            self.sample_vocab,
            &self.scripted_tokens,
            &self.script_scores,
            self.accept_proposals,
            self.fused,
            self.support_spec,
            self.reusable_frontier,
        ))
        .expect("serializable mock configuration");
        StateCodec {
            name: "mock.cpu".into(),
            version: 2,
            schema_digest: sha256(&schema),
            max_bytes: STATE_LIMIT as u64,
        }
    }
}

type Plane<'a> = (&'a SharedMapping, usize, usize);

impl MockSlave {
    fn planes(&self, slot: &SlotState, count: usize) -> Result<Vec<Plane<'_>>, &'static str> {
        let mut planes = Vec::new();
        if self.cfg.state_only || count == 0 {
            return Ok(planes);
        }
        let table = slot.page_tables.get(&KindId(0)).ok_or("missing table")?;
        let mut remaining = STATE_LIMIT - 16;
        for entry in table.get(..count).ok_or("short page table")? {
            let (region, page) = entry.ok_or("missing page")?;
            let ranks = self
                .ranks(region, KindId(0))
                .map_err(|_| "missing region")?;
            // Attachment order need not match the order of logical ranks.
            for expected in &self.caps.kv_kinds[0].ranks {
                let pool = ranks
                    .iter()
                    .find(|r| r.rank == expected.rank)
                    .ok_or("missing rank")?;
                let AttachedMemory::Host(ref map) = pool.mem else {
                    return Err("CPU only");
                };
                if page >= pool.num_slots {
                    return Err("invalid physical page");
                }
                for p in &pool.placements {
                    let off = u64::from(page)
                        .checked_mul(p.stride)
                        .and_then(|n| p.base.checked_add(n))
                        .ok_or("offset overflow")?;
                    let start = usize::try_from(off).map_err(|_| "offset")?;
                    let len = usize::try_from(p.len).map_err(|_| "plane length")?;
                    if start.checked_add(len).is_none_or(|end| end > map.len()) {
                        return Err("plane bounds");
                    }
                    remaining = remaining.checked_sub(len).ok_or("state limit")?;
                    planes.push((map, start, len));
                }
            }
        }
        Ok(planes)
    }

    fn snapshot(&self, st: &SlotState, count: usize) -> Result<Vec<u8>, &'static str> {
        let mut bytes = st.rolling_hash.to_le_bytes().to_vec();
        bytes.extend(st.penalty.map_or(0, |(_, h)| h).to_le_bytes());
        for (map, start, len) in self.planes(st, count)? {
            // SAFETY: checked host ranges, held source lease and retired slot producers.
            let plane = unsafe { std::slice::from_raw_parts(map.ptr().as_ptr().add(start), len) };
            bytes.extend_from_slice(plane);
        }
        if self.cfg.ranks > 1 {
            // Keep only the digest during a prolonged freeze.
            return Ok([&bytes[..16], &sha256(&bytes[16..])].concat());
        }
        Ok(bytes)
    }

    fn restore_inactive(
        &mut self,
        slot: SlotRef,
        spec: GenerationSpec,
        maps: Vec<LocalMap>,
        manifest: &CheckpointManifest,
        bytes: &[u8],
    ) -> Result<(), &'static str> {
        manifest.validate(bytes)?;
        let exec = &manifest.execution;
        let cut = &exec.receipt.cut;
        let mem = &manifest.memory;
        spec.validate(Some(self.cfg.vocab_size))?;
        if slot.slot >= self.cfg.max_seqs
            || self.slots.contains_key(&slot.slot)
            || cut
                .prompt_len
                .checked_add(u64::from(exec.original_budget))
                .is_none_or(|n| n > u64::from(self.caps.max_context_tokens()))
            || slot.generation <= self.state.generations.get(&slot.slot).copied().unwrap_or(0)
            || exec.codec != self.cfg.codec()
            || bytes.len() < 16
            || exec.model != self.state.plan.as_ref().ok_or("missing plan")?.identity
            || spec.seed != exec.seed
            || spec.prompt_len != cut.prompt_len
            || spec.max_new_tokens != exec.original_budget
            || exec.receipt.rng_algo != "counter-by-output-index-v1"
            || exec.receipt.rng_state != u64::from(cut.generated_count)
            || exec.receipt.lookback_includes_pending
            || exec
                .retained
                .iter()
                .any(|t| spec.eos_token_ids.contains(t) || spec.stop_token_ids.contains(t))
            || cut.phase == CutPhase::Prompt && cut.kv_cursor == cut.prompt_len
            || self
                .cfg
                .scripted_tokens
                .as_ref()
                .is_some_and(|t| t.len() <= cut.generated_count as usize)
            || mem.ranks != self.cfg.ranks
            || mem.page_tokens != self.cfg.page_tokens
            || maps.len() != mem.kinds.len()
            || maps.len() != usize::from(!self.cfg.state_only)
        {
            return Err("incompatible import");
        }
        let mut st = SlotState::new(sampling(&spec), spec.max_new_tokens);
        st.cut_identity = Some((exec.receipt.attempt, spec.prompt_len));
        let mut gate = controls(&spec, &self.state.registry, self.cfg.vocab_size, &mut st)?;
        if let Some(g) = &mut gate {
            g.restore(&exec.retained, &mut st);
        }
        st.rolling_hash = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        if let Some((_, history)) = &mut st.penalty {
            *history = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        }
        st.last_token = cut.pending_sample.as_ref().map(|p| p.token);
        st.generated = cut.generated_count;
        st.position = cut.kv_cursor;
        for map in maps {
            let ranks = self
                .ranks(map.region, map.kind)
                .map_err(|_| "destination region")?;
            let mut unique = HashSet::new();
            if map.kind != KindId(0)
                || mem.kinds != [map.kind]
                || map
                    .pages
                    .iter()
                    .any(|&i| ranks.iter().any(|r| i >= r.num_slots) || !unique.insert(i))
                || self
                    .slots
                    .values()
                    .filter_map(|s| s.page_tables.get(&map.kind))
                    .flatten()
                    .flatten()
                    .any(|(region, i)| *region == map.region && unique.contains(i))
            {
                return Err("invalid or overlapping destination grant");
            }
            st.page_tables.insert(
                map.kind,
                map.pages
                    .into_iter()
                    .map(|i| Some((map.region, i)))
                    .collect(),
            );
        }
        if self.cfg.ranks > 1 {
            // Never overwrite the destination with checkpoint bytes here.
            // A missing shard must reject the import before publishing the slot.
            if self.snapshot(&st, mem.pages_per_kind as usize)?[16..] != bytes[16..] {
                return Err("incomplete multi-rank KV transfer");
            }
        } else {
            let planes = self.planes(&st, mem.pages_per_kind as usize)?;
            if 16 + planes.iter().map(|p| p.2).sum::<usize>() != bytes.len() {
                return Err("state length");
            }
            let mut off = 16;
            for (map, start, len) in planes {
                // SAFETY: all ranges and lengths were checked before the first write.
                // The target owns fresh private pages and the input is a separate buffer.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        bytes.as_ptr().add(off),
                        map.ptr().as_ptr().add(start),
                        len,
                    );
                }
                off += len;
            }
        }
        if let Some(g) = gate {
            self.state.gates.insert(slot.slot, g);
        }
        self.state.generations.insert(slot.slot, slot.generation);
        self.slots.insert(slot.slot, st);
        Ok(())
    }

    pub(super) fn cut_control(
        &mut self,
        name: &str,
        params: Value,
        mut fds: Vec<OwnedFd>,
    ) -> Result<(Value, Vec<OwnedFd>), &'static str> {
        if !self.prepared || self.dispatch.is_some() || !elastic::check_size(&params) {
            return Err("unsupported session or request size");
        }
        let op: SlotControl = if name == "resume_manifest_fd" && fds.len() == 1 {
            elastic::bulk::decode_import(params, fds.pop().unwrap())
                .map_err(|_| "invalid import FD")?
        } else {
            if !fds.is_empty() {
                return Err("unexpected slot descriptor");
            }
            let op: SlotControl =
                serde_json::from_value(params).map_err(|_| "slot control encoding")?;
            if name != op.schema()
                && !(name == "cut_receipt_fd" && matches!(op, SlotControl::ExportSlotState { .. }))
            {
                return Err("wrong control schema");
            }
            op
        };
        let reply = match op {
            SlotControl::FreezeSlot {
                slot,
                attempt,
                owner_epoch,
                prompt_len,
                generated_count,
                kv_cursor,
                protected_end,
                pending,
                scores,
                media,
            } => {
                if !media.is_empty() {
                    return Err("mock cannot freeze pending media");
                }
                if self
                    .scenario
                    .as_mut()
                    .is_some_and(|s| std::mem::take(&mut s.fail_next_freeze))
                {
                    return Err("injected unapplied freeze");
                }
                let st = self.slots.get(&slot.slot).ok_or("missing source")?;
                let (bound, len) = st.cut_identity.ok_or("missing slot identity")?;
                if self.state.slot_ref(slot.slot) != slot
                    || st.finished
                    || len != prompt_len
                    || attempt.output_epoch < bound.output_epoch
                    || (AttemptId {
                        output_epoch: attempt.output_epoch,
                        ..bound
                    }) != attempt
                    || !protected_end.is_multiple_of(u64::from(self.cfg.page_tokens))
                    || self.state.cuts.contains_key(&slot)
                    || st.generated != generated_count
                    || st.position != kv_cursor
                    || (generated_count > 0 && st.last_token != pending)
                    || (generated_count == 0 && pending.is_some())
                {
                    return Err("source not at cut");
                }
                let n = kv_cursor
                    .max(protected_end)
                    .div_ceil(u64::from(self.cfg.page_tokens));
                let state = self.snapshot(st, n.try_into().map_err(|_| "page count")?)?;
                let cut = CutSummary {
                    prompt_len,
                    generated_count,
                    kv_cursor,
                    protected_end,
                    pending_sample: pending.map(|token| PendingSample {
                        token,
                        score: scores
                            .then(|| score_slice(&self.cfg, generated_count, &[token]).remove(0)),
                    }),
                    phase: if pending.is_some() {
                        CutPhase::Generation
                    } else {
                        CutPhase::Prompt
                    },
                    state_digest: sha256(&state),
                };
                cut.validate()?;
                // Draft only fills a proposal buffer. It never advances the draw counter.
                self.slots.get_mut(&slot.slot).unwrap().draft_tokens.clear();
                self.state.last.remove(&slot);
                self.state
                    .cuts
                    .insert(slot, Barrier::Frozen(owner_epoch, state));
                SlotReply::Frozen {
                    slot,
                    receipt: CutReceipt {
                        attempt,
                        owner_epoch,
                        cut,
                        rng_algo: "counter-by-output-index-v1".into(),
                        rng_state: u64::from(generated_count),
                        lookback_includes_pending: false,
                    },
                    codec: self.cfg.codec(),
                }
            }
            SlotControl::ExportSlotState { slot } => {
                if self
                    .scenario
                    .as_mut()
                    .is_some_and(|s| std::mem::take(&mut s.fail_next_export))
                {
                    return Err("injected export failure");
                }
                let Some(Barrier::Frozen(_, state)) = self.state.cuts.get(&slot) else {
                    return Err("not frozen");
                };
                if name == "cut_receipt_fd" {
                    let (header, fd) = elastic::bulk::encode_export(slot, state)
                        .map_err(|_| "cannot seal exported state")?;
                    return Ok((header, vec![fd]));
                }
                if state.len() > elastic::INLINE_STATE_LIMIT {
                    return Err("inline state limit");
                }
                SlotReply::Exported {
                    slot,
                    state: state.clone(),
                }
            }
            SlotControl::ImportSlotInactive {
                slot,
                owner_epoch,
                spec,
                maps,
                manifest,
                state,
                media,
            } => {
                if !media.is_empty() {
                    return Err("mock cannot restore pending media");
                }
                if self
                    .scenario
                    .as_mut()
                    .is_some_and(|s| std::mem::take(&mut s.fail_next_import))
                {
                    return Err("injected import failure");
                }
                if owner_epoch <= manifest.execution.receipt.owner_epoch {
                    return Err("stale epoch");
                }
                self.restore_inactive(slot, spec, maps, &manifest, &state)?;
                self.state.cuts.insert(slot, Barrier::Inactive(owner_epoch));
                SlotReply::Applied { slot, owner_epoch }
            }
            SlotControl::ActivateSlot { slot, owner_epoch }
            | SlotControl::AbortImport { slot, owner_epoch } => {
                if !matches!(self.state.cuts.get(&slot), Some(Barrier::Inactive(e)) if *e == owner_epoch)
                {
                    return Err("wrong target");
                }
                let abort = matches!(op, SlotControl::AbortImport { .. });
                if abort
                    && self
                        .scenario
                        .as_mut()
                        .is_some_and(|s| std::mem::take(&mut s.fail_next_abort))
                {
                    return Err("injected unapplied abort");
                }
                self.state.cuts.remove(&slot);
                if abort {
                    self.slots.remove(&slot.slot);
                    self.state.gates.remove(&slot.slot);
                }
                let owner_epoch = if abort
                    && self
                        .scenario
                        .as_mut()
                        .is_some_and(|s| std::mem::take(&mut s.corrupt_next_abort_receipt))
                {
                    owner_epoch ^ 1
                } else {
                    owner_epoch
                };
                SlotReply::Applied { slot, owner_epoch }
            }
            SlotControl::ThawSlot { slot, owner_epoch } => {
                if !matches!(self.state.cuts.get(&slot), Some(Barrier::Frozen(e, _)) if *e == owner_epoch)
                {
                    return Err("wrong source");
                }
                self.state.cuts.remove(&slot);
                SlotReply::Applied { slot, owner_epoch }
            }
        };
        serde_json::to_value(reply)
            .map(|v| (v, vec![]))
            .map_err(|_| "slot reply encoding")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_rank_snapshot_requires_every_shard_and_tail_plane() {
        let mut slave = MockSlave::new(MockConfig {
            ranks: 4,
            exact_resume: true,
            ..MockConfig::default()
        });
        let mut state = SlotState::new(SamplingParams::default(), 12);
        let region = slave.cfg.binding(KindId(0), 0, 2).region_id;
        state
            .page_tables
            .insert(KindId(0), vec![Some((region, 1)), Some((region, 0))]);
        for rank in [3, 1, 2, 0] {
            let spec = slave.cfg.binding(KindId(0), rank, 2);
            let (_, fd) = SharedMapping::create(c"mockcut", spec.backing_extent as usize).unwrap();
            slave.attach_pool(spec, vec![fd]).unwrap();
            if rank != 0 {
                assert!(slave.snapshot(&state, 2).is_err());
            }
        }
        for pool in &slave.pools[&region] {
            pool.write_signature(0, 17).unwrap();
            pool.write_signature(1, 19).unwrap();
        }
        let expected = slave.snapshot(&state, 2).unwrap();
        slave.pools.get_mut(&region).unwrap().reverse();
        assert_eq!(slave.snapshot(&state, 2).unwrap(), expected);
        for pool in &slave.pools[&region] {
            let AttachedMemory::Host(map) = &pool.mem else {
                unreachable!()
            };
            for plane in &pool.placements {
                let last = usize::try_from(plane.base + plane.len - 1).unwrap();
                assert!(last < map.len());
                // SAFETY: the test owns both mappings and no other readers run.
                let byte = unsafe { map.ptr().as_ptr().add(last) };
                unsafe {
                    *byte ^= 1;
                }
                assert_ne!(slave.snapshot(&state, 2).unwrap(), expected);
                unsafe {
                    *byte ^= 1;
                }
            }
        }
        assert_eq!(slave.snapshot(&state, 2).unwrap(), expected);
    }
}
