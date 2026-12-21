//! Virtual page slots are striped over disjoint rank groups. Shard order in
//! the group defines payload identity, independently of physical rank IDs.

use super::*;
use std::collections::HashSet;

impl MockConfig {
    pub(super) fn validate_groups(&self) -> Result<(), String> {
        let Some(first) = self.page_groups.first() else {
            return Ok(());
        };
        if self.state_only || self.variable_pages || self.slot_bytes < 16 {
            return Err("mock rank groups require fixed pages and two 8-byte state words".into());
        }
        let mut seen = HashSet::new();
        for group in &self.page_groups {
            if group.is_empty()
                || group.len() != first.len()
                || group
                    .iter()
                    .any(|&rank| rank >= self.ranks || !seen.insert(rank))
            {
                return Err("invalid page rank group".into());
            }
        }
        if let Some(pages) = self.state_ranks.first() {
            if pages.len() != seen.len() || !pages.iter().all(|r| seen.contains(r)) {
                return Err("page groups must partition the page participants".into());
            }
        } else if seen.len() != self.ranks as usize {
            return Err("page rank groups must cover all ranks".into());
        }
        Ok(())
    }
}

impl AttachedPool {
    pub(super) fn check_group_attachment(&self) -> Result<(), String> {
        let AttachedMemory::Host(ref map) = self.mem else {
            return Err("mock grouped pages require host backing".into());
        };
        let last = u64::from(self.num_slots.checked_sub(1).ok_or("empty rank backing")?);
        if self.placements.len() != 2
            || self.placements.iter().any(|p| {
                p.len < 8
                    || p.stride < p.len
                    || last
                        .checked_mul(p.stride)
                        .and_then(|delta| p.base.checked_add(delta))
                        .and_then(|offset| offset.checked_add(p.len))
                        .is_none_or(|end| end > map.len() as u64)
            })
        {
            return Err("invalid grouped page attachment".into());
        }
        Ok(())
    }

    /// The first word stores the full-page hash. The second stores the hash
    /// before its final token so a full prompt hit can replay that token.
    fn word(&self, physical: u32, part: usize) -> Result<(*mut u8, usize), u32> {
        let AttachedMemory::Host(ref map) = self.mem else {
            return Err(3);
        };
        let p = self.placements.get(part).ok_or(3u32)?;
        if physical >= self.num_slots {
            return Err(2);
        }
        let offset = u64::from(physical)
            .checked_mul(p.stride)
            .and_then(|delta| p.base.checked_add(delta))
            .ok_or(3u32)?;
        if p.len < 8
            || offset
                .checked_add(p.len)
                .is_none_or(|end| end > map.len() as u64)
        {
            return Err(3);
        }
        // SAFETY: Both words fit in the mapped backing retained by the lease.
        Ok((
            unsafe { map.ptr().as_ptr().add(offset as usize) },
            p.len as usize,
        ))
    }
}

fn for_page(
    cfg: &MockConfig,
    pools: &HashMap<PoolId, Vec<AttachedPool>>,
    st: &SlotState,
    index: u64,
    mut visit: impl FnMut(&AttachedPool, u32, u64) -> Result<(), u32>,
) -> Result<(), u32> {
    let &(pool_id, virtual_slot) = st
        .page_tables
        .get(&KindId(0))
        .and_then(|table| table.get(index as usize))
        .and_then(Option::as_ref)
        .ok_or(2u32)?;
    let ranks = pools.get(&pool_id).ok_or(20u32)?;
    let n = cfg.page_groups.len() as u32;
    let group = &cfg.page_groups[(virtual_slot % n) as usize];
    for (shard, &rank) in group.iter().enumerate() {
        let index = if ranks.len() == cfg.ranks as usize {
            rank as usize
        } else {
            ranks
                .binary_search_by_key(&rank, |r| r.rank)
                .map_err(|_| 20u32)?
        };
        let pool = ranks.get(index).ok_or(20u32)?;
        if pool.kind != KindId(0) || pool.rank != rank {
            return Err(20);
        }
        visit(pool, virtual_slot / n, shard as u64)?;
    }
    Ok(())
}

pub(super) fn write_page(
    cfg: &MockConfig,
    pools: &HashMap<PoolId, Vec<AttachedPool>>,
    st: &SlotState,
    previous: u64,
) -> Result<(), u32> {
    let index = (st.position - 1) / u64::from(cfg.page_tokens);
    for_page(cfg, pools, st, index, |pool, physical, shard| {
        for (part, state) in [st.rolling_hash, previous].into_iter().enumerate() {
            let data = (state ^ hash_u64(&[index, shard, part as u64])).to_le_bytes();
            let (ptr, len) = pool.word(physical, part)?;
            // SAFETY: The page table grants a writable slot for this step.
            // The full part is initialized for whole-slot transfers.
            unsafe {
                std::ptr::write_bytes(ptr, 0, len);
                std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());
            }
        }
        Ok(())
    })
}

pub(super) fn read_page(
    cfg: &MockConfig,
    pools: &HashMap<PoolId, Vec<AttachedPool>>,
    st: &SlotState,
    position: u64,
    replay_final_token: bool,
) -> Result<Option<u64>, u32> {
    let tokens = u64::from(cfg.page_tokens);
    if position == 0 || cfg.page_groups.is_empty() {
        return Ok(None);
    }
    let part = usize::from(replay_final_token && position % tokens == tokens - 1);
    let index = (position - 1) / tokens;
    let mut value = None;
    for_page(cfg, pools, st, index, |pool, physical, shard| {
        let (ptr, _) = pool.word(physical, part)?;
        // SAFETY: The lease holds the restored page until the read finishes.
        // Each part contains at least one potentially unaligned word.
        let encoded = unsafe { ptr.cast::<u64>().read_unaligned() };
        let hash = u64::from_le(encoded) ^ hash_u64(&[index, shard, part as u64]);
        if value.replace(hash).is_some_and(|old| old != hash) {
            return Err(3);
        }
        Ok(())
    })?;
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_engine_protocol::Ticket;

    fn config() -> MockConfig {
        MockConfig {
            ranks: 4,
            page_groups: vec![vec![2, 0], vec![1, 3]],
            slot_bytes: 32,
            page_tokens: 4,
            ..Default::default()
        }
    }

    #[test]
    fn page_groups_must_partition_the_ranks() {
        let mut cfg = config();
        cfg.validate().unwrap();
        assert_eq!(
            cfg.capabilities().extensions["cache_schema"][0]["rank_groups"],
            json!([[2, 0], [1, 3]])
        );
        cfg.variable_pages = true;
        assert!(cfg.validate().is_err());
        cfg.variable_pages = false;
        for invalid in [
            vec![vec![]],
            vec![vec![1, 3]],
            vec![vec![1, 3], vec![0, 1]],
            vec![vec![0], vec![1, 2, 3]],
            vec![vec![1, 3], vec![0, 4]],
        ] {
            cfg.page_groups = invalid;
            assert!(cfg.validate().is_err());
        }
    }

    #[test]
    fn striped_slots_preserve_shard_order_and_full_hit_replay() {
        exercise_stripes(config(), [0, 1, 2, 3]);
        let mut sparse = config();
        sparse.ranks = 8;
        sparse.state_ranks = vec![vec![1, 3, 5, 7], vec![0, 6], vec![2, 4]];
        sparse.page_groups = vec![vec![5, 1], vec![3, 7]];
        exercise_stripes(sparse, [1, 3, 5, 7]);
    }

    fn exercise_stripes(cfg: MockConfig, participants: [u32; 4]) {
        cfg.validate().unwrap();
        let mut slave = MockSlave::new(cfg);
        for rank in [3, 0, 1, 2] {
            let (_, fd) = SharedMapping::create(c"groups", 64).unwrap();
            slave
                .attach_pool(
                    slave.cfg.binding(KindId(0), participants[rank], 2),
                    vec![fd],
                )
                .unwrap();
        }
        let slot_ref = SlotRef {
            slot: 0,
            generation: 1,
        };
        let bind = |pages| SlotOp::MapPages {
            slot_ref,
            kind: KindId(0),
            region_id: RegionId(1),
            region_gen: 1,
            first_page: 0,
            access: AccessRights::READ_WRITE,
            entries: PageMapEntries::FixedPages(pages),
        };
        let ops = vec![
            SlotOp::Acquire {
                slot_ref,
                stream_id: StreamId(1),
                attempt: AttemptId::default(),
                role: ExecutionRole::Generate,
                flags: 0,
                spec: GenerationSpec::greedy(8, 8),
            },
            bind(vec![3, 0, 2, 1]),
        ];
        let tokens: Vec<u32> = (0..8).collect();
        let reply = slave
            .execute_batch(StepSubmit {
                ext: vec![],
                ticket: Ticket(1),
                ops,
                step: Some(StepBatch {
                    shape: StepShape {
                        mode: ExecMode::Prefill,
                        member_count: 1,
                        token_rows: 8,
                        spec_width: 0,
                        context_class: 8,
                        variant: 0,
                    },
                    physical_row_budget: 8,
                    step_ext_bytes: 0,
                    verify_width: None,
                    members: vec![StepMember {
                        slot_ref,
                        action: StepAction::Prefill,
                        chained: None,
                        max_output: 0,
                        protected_prefix_end: 0,
                        input_source: InputSource::Tokens,
                        spec_width: 0,
                        position: 0,
                        flags: 0,
                        tokens_offset: 0,
                        tokens_len: 8,
                        ext_offset: 0,
                        ext_len: 0,
                    }],
                    tokens: tokens.clone(),
                    ext: vec![],
                }),
            })
            .unwrap();
        assert!(
            reply
                .op_statuses
                .iter()
                .all(|o| o.status == OpStatusKind::Ok)
        );
        assert_eq!(reply.results[0].status, MemberStatus::Ok);
        let ranks = &slave.pools[&PoolId(1)];
        let mut reference = SlotState::new(SamplingParams::default(), 8);
        let mut hashes = vec![];
        for token in tokens {
            reference.mix_token(token);
            hashes.push(reference.rolling_hash);
        }
        for (rank, shard, physical, logical) in
            [(2, 0, 0, 1), (0, 1, 0, 1), (1, 0, 1, 0), (3, 1, 1, 0)]
        {
            let actual = ranks[rank].read_signature(physical).unwrap().unwrap();
            assert_eq!(
                actual,
                hashes[logical * 4 + 3] ^ hash_u64(&[logical as u64, shard, 0])
            );
            assert_eq!(ranks[rank].read_signature(1 - physical).unwrap(), Some(0));
        }
        let restore = |position| SlotOp::Restore {
            slot_ref,
            prompt_len: 8,
            cursor_c: position,
            protected_r: 0,
            generated_g: 0,
            original_budget: 8,
            rng_seed: 0,
            rng_state: 0,
            pending_token: None,
            pending_logprob: None,
            drop_stale_mappings: false,
            handoff: false,
            snapshots: vec![],
            history_tokens: vec![],
            ext: vec![],
        };
        slave.apply_op(restore(4), 0, &mut vec![]).unwrap();
        assert_eq!(slave.slots[&0].rolling_hash, hashes[3]);
        let restored = read_page(&slave.cfg, &slave.pools, &slave.slots[&0], 7, true).unwrap();
        assert_eq!(restored, Some(hashes[6]));
        assert!(slave.apply_op(bind(vec![4]), 0, &mut vec![]).is_err());
        slave.apply_op(restore(8), 0, &mut vec![]).unwrap();
        assert_eq!(slave.slots[&0].rolling_hash, hashes[7]);
    }
}
