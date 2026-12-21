//! Host-side mock storage for byte arenas and restorable checkpoints.

use super::*;
use std::ops::Range;

impl MockConfig {
    pub(super) fn declare_storage(&self, kinds: &mut Vec<KvKindSpec>) -> Value {
        let mut extensions = json!({"mock": true});
        if !(self.replicated_pages
            || self.variable_pages
            || self.variable_frontier
            || self.reusable_frontier
            || self.state_only
            || !self.page_groups.is_empty())
        {
            return extensions;
        }
        if self.state_only {
            kinds.retain(|k| k.coverage == Coverage::Handoff);
        }
        let schema: Vec<_> = kinds
            .iter_mut()
            .enumerate()
            .map(|(index, kind)| {
                kind.id = KindId(index as u16);
                let request = kind.coverage == Coverage::Handoff;
                let span = (self.variable_pages && kind.coverage == Coverage::EveryPage)
                    || (self.variable_frontier && request);
                let mut spec = json!({
                    "storage": if span { "span" } else { "fixed" },
                    "reusable": request && self.reusable_frontier,
                    "independent": self.state_only,
                    "format": "mock-kv"
                });
                if kind.coverage == Coverage::EveryPage && self.replicated_pages {
                    spec["replicated"] = json!(true);
                }
                if kind.coverage == Coverage::EveryPage && !self.page_groups.is_empty() {
                    spec["layout"] = json!("mock-page-groups");
                    spec["rank_groups"] = json!(self.page_groups);
                }
                if span {
                    spec["align"] = json!(8);
                    spec["max_object_bytes"] = json!(self.slot_bytes);
                    if let Some(bytes) = self.arena_bytes {
                        spec["arena_bytes"] = json!(bytes);
                    }
                    for rank in &mut kind.ranks {
                        rank.layout = KvLayout::SlotMajor;
                        rank.part_ids = vec!["payload".into()];
                        rank.parts = vec![PartSpec {
                            offset: 0,
                            len: self.slot_bytes,
                        }];
                    }
                }
                kind.schema = serde_json::from_value(spec.clone()).unwrap();
                spec
            })
            .collect();
        extensions["cache_schema"] = Value::Array(schema);
        extensions
    }
}

impl AttachedPool {
    fn host(&self) -> Result<&SharedMapping, u32> {
        match &self.mem {
            AttachedMemory::Host(map) => Ok(map),
            AttachedMemory::Device(_) => Err(3),
        }
    }

    fn range(&self, offset: u64, size: u64) -> Result<Range<usize>, u32> {
        let end = offset.checked_add(size).ok_or(3u32)?;
        if size == 0 || end > self.host()?.len() as u64 {
            return Err(3);
        }
        Ok(offset as usize..end as usize)
    }

    pub(super) fn span(&self, offset: u64, size: u64) -> Result<Range<usize>, u32> {
        let bytes = self.arena_bytes.ok_or(20u32)?;
        if !offset.is_multiple_of(8) || offset.checked_add(size).is_none_or(|end| end > bytes) {
            return Err(3);
        }
        self.range(offset, size)
    }

    fn snapshot_ranges(&self, offset: u64, size: u64) -> Result<Vec<Range<usize>>, u32> {
        if size != 0 {
            return Ok(vec![self.span(offset, size)?]);
        }
        if self.arena_bytes.is_some() || offset >= u64::from(self.num_slots) {
            return Err(2);
        }
        self.placements
            .iter()
            .map(|part| {
                let start = offset
                    .checked_mul(part.stride)
                    .and_then(|delta| part.base.checked_add(delta))
                    .ok_or(3u32)?;
                self.range(start, part.len)
            })
            .collect()
    }

    fn store(&self, range: Range<usize>, bytes: &[u8]) -> Result<(), u32> {
        let map = self.host()?;
        if bytes.len() > range.len() || range.end > map.len() {
            return Err(3);
        }
        // SAFETY: The submitted destination grant exclusively owns this range.
        // The sealed mapping cannot shrink and the source is stack storage.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                map.ptr().as_ptr().add(range.start),
                bytes.len(),
            );
        }
        Ok(())
    }

    fn snapshot_len(position: u64, capacity: u64) -> Result<usize, u32> {
        if capacity < 16 {
            return Err(3);
        }
        Ok((16 + 8 * (position % 3)).min(capacity) as usize)
    }

    pub(super) fn save(
        &self,
        offset: u64,
        capacity: u64,
        position: u64,
        hash: u64,
    ) -> Result<u64, u32> {
        let ranges = self.snapshot_ranges(offset, capacity)?;
        let mut payload = [0u8; 32];
        payload[..8].copy_from_slice(&position.to_le_bytes());
        payload[8..16].copy_from_slice(&hash.to_le_bytes());
        let count = Self::snapshot_len(position, ranges.iter().map(|r| r.len() as u64).sum())?;
        let mut copied = 0;
        for range in ranges {
            if capacity == 0 {
                let map = self.host()?;
                // SAFETY: Fixed snapshots are transferred as whole parts.
                // The save grant owns each validated destination range.
                unsafe {
                    std::ptr::write_bytes(map.ptr().as_ptr().add(range.start), 0, range.len())
                };
            }
            let end = copied + (count - copied).min(range.len());
            self.store(range, &payload[copied..end])?;
            copied = end;
        }
        Ok(count as u64)
    }

    pub(super) fn load(&self, offset: u64, len: u64, position: u64) -> Result<u64, u32> {
        let ranges = self.snapshot_ranges(offset, len)?;
        let map = self.host()?;
        let mut payload = [0u8; 16];
        let mut copied = 0;
        for range in ranges {
            let n = range.len().min(payload.len() - copied);
            // SAFETY: snapshot_ranges validates this range of the sealed
            // mapping. The read grant remains live until the completion.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    map.ptr().as_ptr().add(range.start),
                    payload[copied..].as_mut_ptr(),
                    n,
                );
            }
            copied += n;
            if copied == payload.len() {
                break;
            }
        }
        if copied != payload.len()
            || u64::from_le_bytes(payload[..8].try_into().unwrap()) != position
        {
            return Err(3);
        }
        Ok(u64::from_le_bytes(payload[8..].try_into().unwrap()))
    }

    pub(super) fn write_span_page(
        &self,
        entry: SpanEntry,
        index: u32,
        tag: u64,
        full: bool,
    ) -> Result<u64, u32> {
        let range = self.span(entry.offset, entry.capacity)?;
        let len = (8 + 8 * u64::from(index % 4)).min(entry.capacity);
        let stamp = hash_u64(&[tag, u64::from(self.rank), u64::from(index)]).to_le_bytes();
        let mut bytes = [0u8; 32];
        for word in bytes.chunks_exact_mut(8) {
            word.copy_from_slice(&stamp);
        }
        if !full {
            // The full writable grant can be copied on a fork or handoff.
            // Initialize the unused tail before exposing a partial page.
            let map = self.host()?;
            // SAFETY: span validates the exclusive range in the sealed mapping.
            unsafe { std::ptr::write_bytes(map.ptr().as_ptr().add(range.start), 0, range.len()) };
        }
        self.store(range, &bytes[..len as usize])?;
        Ok(len)
    }
}

impl MockSlave {
    pub(super) fn validate_arena(&self, spec: &RegionBinding) -> Result<Option<u64>, String> {
        spec.validate().map_err(|e| e.to_string())?;
        let k = self
            .caps
            .kv_kinds
            .get(spec.kind.0 as usize)
            .ok_or("missing kind")?;
        if k.schema.storage != spec.storage || !k.ranks.iter().any(|r| r.rank == spec.rank) {
            return Err("invalid rank or storage".into());
        }
        Ok((spec.storage == CacheStorage::Span).then_some(spec.backing_extent))
    }
    pub(super) fn ranks(&self, pool_id: PoolId, kind: KindId) -> Result<&[AttachedPool], u32> {
        let ranks = self.pools.get(&pool_id).ok_or(20u32)?;
        let expected = &self
            .caps
            .kv_kinds
            .get(usize::from(kind.0))
            .ok_or(20u32)?
            .ranks;
        if ranks.len() != expected.len() || ranks.is_empty() || ranks.iter().any(|r| r.kind != kind)
        {
            return Err(20);
        }
        Ok(ranks)
    }

    pub(super) fn bind_spans(
        &mut self,
        slot: u32,
        kind: KindId,
        pool_id: PoolId,
        first: u32,
        spans: Vec<SpanEntry>,
    ) -> Result<(), u32> {
        let ranks = self.ranks(pool_id, kind)?;
        if self.caps.kv_kinds[usize::from(kind.0)].coverage != Coverage::EveryPage
            || u64::from(first) + spans.len() as u64 > u64::from(ranks[0].num_slots)
        {
            return Err(3);
        }
        for span in &spans {
            if !span.valid()
                || span.capacity
                    > self
                        .cfg
                        .slot_bytes
                        .checked_next_multiple_of(8)
                        .ok_or(3u32)?
                || span.len > self.cfg.slot_bytes
            {
                return Err(3);
            }
            for pool in ranks {
                pool.span(span.offset, span.capacity)?;
            }
        }
        let st = self.slots.get_mut(&slot).ok_or(10u32)?;
        let table = st.span_tables.entry(kind).or_default();
        let end = first as usize + spans.len();
        if table.len() < end {
            table.resize(end, None);
        }
        for (i, span) in spans.into_iter().enumerate() {
            table[first as usize + i] = Some((pool_id, span));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_engine_protocol::Ticket;

    fn setup() -> MockSlave {
        let mut slave = MockSlave::new(MockConfig {
            ranks: 2,
            has_boundary: false,
            variable_frontier: true,
            reusable_frontier: true,
            variable_pages: true,
            arena_bytes: Some(256),
            ..MockConfig::default()
        });
        slave.caps.validate().unwrap();
        for i in 0..2 {
            for rank in 0..2 {
                let (_, fd) = SharedMapping::create(c"mockspan", 256).unwrap();
                slave
                    .attach_pool(slave.cfg.binding(KindId(i as u16), rank, 4), vec![fd])
                    .unwrap();
            }
        }
        slave
    }

    fn operations(slave: &mut MockSlave, ops: Vec<SlotOp>) -> StepDone {
        slave
            .execute_batch(StepSubmit {
                ext: vec![],
                ticket: Ticket(3),
                ops,
                step: None,
            })
            .unwrap()
    }

    #[test]
    fn frontier_restores_input_state_only_and_detects_rank_disagreement() {
        let mut slave = setup();
        let mut source = SlotState::new(SamplingParams::default(), 16);
        source.position = 390;
        source.rolling_hash = 912;
        source.generated = 9;
        slave.slots.insert(0, source);
        let slot_ref = slave.state.slot_ref(0);
        let save = SlotOp::Save {
            slot_ref,
            position: 390,
            handoff: false,
            targets: vec![SaveTarget {
                kind: KindId(1),
                storage_mode: StorageMode::ByteArenaSpans,
                flags: 0,
                region_id: 2,
                region_gen: 1,
                offset: 128,
                capacity: 128,
            }],
            ext: vec![],
        };
        let reply = operations(&mut slave, vec![save]);
        assert_eq!(reply.op_statuses[0].status, OpStatusKind::Ok);
        assert_eq!(
            reply.writes,
            vec![WriteReceipt {
                op_index: 0,
                slot_ref,
                target_index: 0,
                kind: KindId(1),
                written_bytes: 16
            }]
        );
        let load = SlotOp::Restore {
            slot_ref,
            prompt_len: 390,
            cursor_c: 390,
            protected_r: 0,
            generated_g: 0,
            original_budget: 16,
            rng_seed: 5,
            rng_state: 0,
            pending_token: None,
            pending_logprob: None,
            drop_stale_mappings: false,
            handoff: false,
            snapshots: vec![SnapshotRef {
                kind: KindId(1),
                storage_mode: StorageMode::ByteArenaSpans,
                flags: 0,
                region_id: 2,
                region_gen: 1,
                offset: 128,
                byte_len: 16,
            }],
            history_tokens: vec![],
            ext: vec![],
        };
        let reply = operations(&mut slave, vec![load.clone()]);
        assert!(reply.op_statuses[0].status == OpStatusKind::Ok);
        let state = &slave.slots[&0];
        assert_eq!(
            (
                state.position,
                state.rolling_hash,
                state.generated,
                state.sampling.seed,
                state.last_token
            ),
            (390, 912, 0, 5, None)
        );
        let pools = &slave.pools[&PoolId(2)];
        pools[1].save(128, 128, 390, 913).unwrap();
        let reply = operations(&mut slave, vec![load]);
        assert_eq!(reply.op_statuses[0].status, OpStatusKind::Failed);
        assert_eq!(slave.slots[&0].rolling_hash, 912);
    }

    #[test]
    fn page_receipts_exclude_partial_and_read_only_spans() {
        let mut slave = setup();
        let st = SlotState::new(SamplingParams::default(), 16);
        slave.slots.insert(0, st);
        let slot_ref = slave.state.slot_ref(0);
        let bind = |offset| SlotOp::MapPages {
            slot_ref,
            region_gen: 1,
            access: AccessRights::READ_WRITE,
            kind: KindId(0),
            region_id: PoolId(1),
            first_page: 0,
            entries: PageMapEntries::ByteArenaSpans(vec![
                SpanEntry {
                    offset: 0,
                    capacity: 64,
                    len: 8,
                },
                SpanEntry {
                    offset: 64,
                    capacity: 64,
                    len: 0,
                },
                SpanEntry {
                    offset,
                    capacity: 128,
                    len: 0,
                },
            ]),
        };
        for offset in [129, 192] {
            let bad = operations(&mut slave, vec![bind(offset)]);
            assert_eq!(bad.op_statuses[0].status, OpStatusKind::Failed);
            assert!(slave.slots[&0].span_tables.is_empty());
        }
        let reply = operations(&mut slave, vec![bind(128)]);
        assert!(reply.op_statuses[0].status == OpStatusKind::Ok);
        let mut writes = vec![];
        slave.write_kv_for_range(0, 0, 9, &mut writes).unwrap();
        assert_eq!(writes, vec![WriteReceipt::page(KindId(0), slot_ref, 1, 16)]);
        for rank in &slave.pools[&PoolId(1)] {
            assert_eq!(rank.load(0, 16, 0).unwrap(), 0);
        }
    }
}
