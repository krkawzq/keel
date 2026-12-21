//! Byte-arena and Save write-receipt validation (integrated from `f3d6616`).
//!
//! Matches `StepDone::writes` receipts against submitted `SlotOp::Save` byte-arena
//! targets and EveryPage byte-arena span limits.

use std::collections::HashSet;

use crate::profile::{CacheStorage, KvKindSpec};
use crate::protocol::{
    Coverage, ExecMode, KindId, OpStatusKind, SlotOp, SlotRef, StepDone, StepSubmit, StorageMode,
    SubmitError, Ticket, WriteReceipt,
};

#[derive(Debug, Clone, Default)]
pub struct SpanKinds {
    limits: Vec<(KindId, u64)>,
}

impl SpanKinds {
    pub fn from_kinds(kinds: &[KvKindSpec]) -> Self {
        let limits = kinds
            .iter()
            .filter(|k| k.coverage == Coverage::EveryPage && k.schema.storage == CacheStorage::Span)
            .map(|k| (k.id, k.schema.max_object_bytes))
            .collect();
        Self { limits }
    }

    pub fn is_empty(&self) -> bool {
        self.limits.is_empty()
    }

    pub fn max_bytes(&self, kind: KindId) -> Option<u64> {
        self.limits
            .iter()
            .find(|&&(id, _)| id == kind)
            .map(|&(_, max)| max)
    }
}

#[derive(Debug, Clone)]
struct ExpectedSaveReceipt {
    op_index: u32,
    slot_ref: SlotRef,
    target_index: u32,
    kind: KindId,
    capacity: u64,
}

#[derive(Debug, Clone)]
pub struct PendingStepWrites {
    pub ticket: Ticket,
    saves: Vec<ExpectedSaveReceipt>,
    slots: Vec<SlotRef>,
    ops: usize,
}

impl PendingStepWrites {
    pub fn new(
        submit: &StepSubmit,
        kinds: &SpanKinds,
        page_tokens: u32,
        ring_bytes: usize,
    ) -> Result<Self, SubmitError> {
        let mut saves = Vec::new();
        for (i, op) in submit.ops.iter().enumerate() {
            if let SlotOp::Save {
                slot_ref, targets, ..
            } = op
            {
                for (t_idx, target) in targets.iter().enumerate() {
                    if target.storage_mode == StorageMode::ByteArenaSpans && target.capacity != 0 {
                        saves.push(ExpectedSaveReceipt {
                            op_index: i as u32,
                            slot_ref: *slot_ref,
                            target_index: t_idx as u32,
                            kind: target.kind,
                            capacity: target.capacity,
                        });
                    }
                }
            }
        }

        let mut slots: Vec<_> = submit.ops.iter().map(SlotOp::slot_ref).collect();
        {
            let mut required = 8usize
                .saturating_add(32)
                .saturating_add(24 * submit.ops.len())
                .saturating_add(32 * saves.len());
            if let Some(step) = &submit.step {
                let pt = page_tokens.max(1);
                for member in &step.members {
                    slots.push(member.slot_ref);
                    let tokens = match step.shape.mode {
                        ExecMode::SpecDraft => 0,
                        ExecMode::SpecVerify => u32::from(member.spec_width) + 1,
                        _ => member.tokens_len.max(1),
                    };
                    let pages = tokens.div_ceil(pt) as usize;
                    required = required
                        .saturating_add(40)
                        .saturating_add((32 * kinds.limits.len()).saturating_mul(pages));
                }
            }
            if required > ring_bytes {
                return Err(SubmitError::Invalid(
                    "completion records exceed event ring capacity".into(),
                ));
            }
        }

        Ok(Self {
            ticket: submit.ticket,
            saves,
            slots,
            ops: submit.ops.len(),
        })
    }

    pub fn validate(&self, done: &StepDone, kinds: &SpanKinds) -> Result<(), &'static str> {
        let (ops, members) = self.slots.split_at(self.ops);
        if !done
            .results
            .iter()
            .map(|r| r.slot_ref)
            .eq(members.iter().copied())
        {
            return Err("completion members do not match submission");
        }
        if done.op_statuses.len() != ops.len()
            || done
                .op_statuses
                .iter()
                .enumerate()
                .any(|(i, s)| s.op_index as usize != i || ops[i] != s.slot_ref)
        {
            return Err("operation status does not match submission");
        }
        if self.saves.is_empty() && done.writes.is_empty() {
            return Ok(());
        }
        let non_ok_ops: HashSet<u32> = done
            .op_statuses
            .iter()
            .filter(|s| s.status != OpStatusKind::Ok)
            .map(|s| s.op_index)
            .collect();

        let mut writes = done.writes.iter();
        for save in &self.saves {
            if non_ok_ops.contains(&save.op_index) {
                continue;
            }
            let Some(write) = writes.next() else {
                return Err("missing Save byte-arena write receipt");
            };
            if write.op_index != save.op_index
                || write.slot_ref != save.slot_ref
                || write.target_index != save.target_index
                || write.kind != save.kind
                || write.written_bytes == 0
                || write.written_bytes > save.capacity
            {
                return Err("Save write receipt outside authorized byte-arena grant");
            }
        }

        if writes.len() == 0 {
            return Ok(());
        }
        if members.is_empty() || kinds.is_empty() {
            return Err("unexpected page write receipt");
        }
        let ok_slots: HashSet<SlotRef> = done
            .results
            .iter()
            .filter(|r| r.status == crate::protocol::MemberStatus::Ok)
            .map(|r| r.slot_ref)
            .collect();
        for write in writes {
            let kind = write
                .page_kind()
                .ok_or("unexpected Save op write receipt")?;
            if write.kind != kind
                || !ok_slots.contains(&write.slot_ref)
                || write.written_bytes == 0
                || kinds
                    .max_bytes(kind)
                    .is_none_or(|max| write.written_bytes > max)
            {
                return Err("invalid page write receipt");
            }
        }
        Ok(())
    }
}

/// Validates ordering, uniqueness, and non-zero byte counts of a `WriteReceipt` slice.
pub fn validate_write_receipts(
    writes: &[WriteReceipt],
    op_statuses: &[crate::protocol::OpStatus],
) -> Result<(), &'static str> {
    if writes.is_empty() {
        return Ok(());
    }
    let failed_ops: HashSet<u32> = op_statuses
        .iter()
        .filter(|s| s.status != OpStatusKind::Ok)
        .map(|s| s.op_index)
        .collect();
    let mut prev: Option<(u32, u32, u32, u32, u16)> = None;
    for w in writes {
        if w.written_bytes == 0 {
            return Err("write receipt written_bytes must be positive");
        }
        if failed_ops.contains(&w.op_index) {
            return Err("write receipt reported for failed/skipped op");
        }
        if let Some(kind) = w.page_kind()
            && w.kind != kind
        {
            return Err("page write receipt kind mismatch");
        }
        let key = (
            w.op_index,
            w.slot_ref.slot,
            w.slot_ref.generation,
            w.target_index,
            w.kind.0,
        );
        if prev.is_some_and(|p| p >= key) {
            return Err("duplicate or unordered write receipt");
        }
        prev = Some(key);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{OpStatus, SaveTarget};

    #[test]
    fn completion_requires_exactly_one_result_per_submitted_member_in_order() {
        let slot = |slot| SlotRef {
            slot,
            generation: 1,
        };
        let pending = PendingStepWrites {
            ticket: Ticket(1),
            saves: vec![],
            slots: vec![slot(5), slot(2)],
            ops: 0,
        };
        for slots in [vec![5], vec![2, 5], vec![5, 5], vec![5, 2, 1], vec![5, 2]] {
            let done = StepDone {
                ticket: pending.ticket,
                flags: 0,
                op_statuses: vec![],
                writes: vec![],
                ext: vec![],
                results: slots
                    .iter()
                    .map(|&s| crate::StepMemberResult {
                        slot_ref: slot(s),
                        committed_pos: 4,
                        accepted_proposals: 0,
                        finish_reason: None,
                        status: crate::MemberStatus::Ok,
                        fault_code: 0,
                        tokens: vec![],
                        scores: vec![],
                        ext: vec![],
                    })
                    .collect(),
            };
            assert_eq!(
                pending.validate(&done, &SpanKinds::default()).is_ok(),
                slots == [5, 2]
            );
        }
    }

    #[test]
    fn operations_only_save_requires_bounded_receipt_or_fault() {
        let slot_ref = SlotRef {
            slot: 4,
            generation: 2,
        };
        let submit = StepSubmit {
            ticket: Ticket(3),
            ops: vec![SlotOp::Save {
                slot_ref,
                position: 390,
                handoff: false,
                targets: vec![SaveTarget {
                    kind: KindId(2),
                    storage_mode: StorageMode::ByteArenaSpans,
                    flags: 0,
                    region_id: 9,
                    region_gen: 1,
                    offset: 1024,
                    capacity: 64,
                }],
                ext: Vec::new(),
            }],
            step: None,
            ext: Vec::new(),
        };
        let kinds = SpanKinds::default();
        let pending = PendingStepWrites::new(&submit, &kinds, 128, 4096).unwrap();

        let mut done = StepDone {
            ticket: submit.ticket,
            flags: 0,
            op_statuses: vec![OpStatus {
                op_index: 0,
                slot_ref,
                status: OpStatusKind::Ok,
                fault_code: 0,
            }],
            writes: Vec::new(),
            results: Vec::new(),
            ext: Vec::new(),
        };
        assert!(pending.validate(&done, &kinds).is_err());

        done.writes.push(WriteReceipt {
            op_index: 0,
            slot_ref,
            target_index: 0,
            kind: KindId(2),
            written_bytes: 65,
        });
        assert!(pending.validate(&done, &kinds).is_err());

        done.writes[0].written_bytes = 32;
        assert_eq!(pending.validate(&done, &kinds), Ok(()));

        done.op_statuses[0].status = OpStatusKind::Failed;
        done.op_statuses[0].fault_code = 7;
        assert!(pending.validate(&done, &kinds).is_err());

        done.writes.clear();
        assert_eq!(pending.validate(&done, &kinds), Ok(()));
        done.op_statuses[0].slot_ref.generation += 1;
        assert!(pending.validate(&done, &kinds).is_err());
        done.op_statuses[0].slot_ref = slot_ref;
        done.op_statuses[0].op_index = 1;
        assert!(pending.validate(&done, &kinds).is_err());
    }
}
