//! A range stays pinned through a failed copy. Only a successful Abort
//! receipt (or successful Release after activation) can retire it.
use keel_engine_protocol::{
    TransferCommand, TransferId, TransferOp, TransferResult, TransferStatus,
};
use std::collections::HashMap;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransferPhase {
    Reserve,
    Ready,
    Copy,
    Import,
    Commit,
    Retired,
    Aborting,
    Aborted,
    Quarantined,
}
struct Transaction {
    phase: TransferPhase,
    endpoint: Option<keel_engine_protocol::ExecutionRole>,
    read: bool,
    write: bool,
    generations: (u32, u32),
    digest: Option<[u8; 32]>,
    pending: Option<TransferCommand>,
    receipts: HashMap<TransferOp, (TransferCommand, TransferResult)>,
}
#[derive(Default)]
pub struct TransferCoordinator {
    transactions: HashMap<TransferId, Transaction>,
}
impl TransferCoordinator {
    pub fn active(&self) -> usize {
        self.transactions
            .values()
            .filter(|t| !matches!(t.phase, TransferPhase::Retired | TransferPhase::Aborted))
            .count()
    }
    pub(crate) fn holds(
        &self,
        stream: keel_engine_protocol::StreamId,
        reservation: Option<TransferId>,
    ) -> bool {
        self.transactions.iter().any(|(&id, tx)| {
            !matches!(tx.phase, TransferPhase::Retired | TransferPhase::Aborted)
                && (reservation == Some(id)
                    || tx.pending.as_ref().is_some_and(|c| c.stream_id == stream)
                    || tx.receipts.values().any(|(c, _)| c.stream_id == stream))
        })
    }
    pub fn tracked(&self) -> usize {
        self.transactions.len()
    }
    pub fn contains(&self, id: TransferId) -> bool {
        self.transactions.contains_key(&id)
    }
    pub fn phase(&self, id: TransferId) -> Option<TransferPhase> {
        self.transactions.get(&id).map(|t| t.phase)
    }
    pub fn acknowledge(&mut self, id: TransferId) -> bool {
        if matches!(
            self.phase(id),
            Some(TransferPhase::Retired | TransferPhase::Aborted)
        ) {
            self.transactions.remove(&id);
            true
        } else {
            false
        }
    }
    pub fn begin(&mut self, c: &TransferCommand) -> Result<Option<TransferResult>, &'static str> {
        self.begin_at(c, None)
    }
    pub(crate) fn begin_at(
        &mut self,
        c: &TransferCommand,
        endpoint: Option<keel_engine_protocol::ExecutionRole>,
    ) -> Result<Option<TransferResult>, &'static str> {
        use TransferOp::*;
        use TransferPhase::*;
        use keel_engine_protocol::ExecutionRole;
        if let Some(role) = endpoint
            && !matches!(
                (role, c.op),
                (
                    ExecutionRole::Produce,
                    ReserveRead | Execute | Release | Abort
                ) | (
                    ExecutionRole::Consume,
                    ReserveWrite | TransferOp::Import | Activate | Release | Abort
                )
            )
        {
            return Err("operation not authorized for this endpoint");
        }
        let generations = (c.src_grant_gen, c.dst_grant_gen);
        if c.ticket.0 == 0 || c.transfer_id.0 == 0 || generations.0 == 0 || generations.1 == 0 {
            return Err("zero ticket, transaction or generation");
        }
        for (i, r) in c.ranges.iter().enumerate() {
            if r.logical_len == 0
                || r.byte_len == 0
                || r.src_region_gen == 0
                || r.dst_region_gen == 0
                || r.logical_start.checked_add(r.logical_len).is_none()
                || r.byte_offset.checked_add(r.byte_len).is_none()
            {
                return Err("invalid transfer range");
            }
            if c.ranges[..i].iter().any(|p| {
                p.kind == r.kind
                    && p.part_id == r.part_id
                    && p.dst_rank == r.dst_rank
                    && p.byte_offset < r.byte_offset + r.byte_len
                    && r.byte_offset < p.byte_offset + p.byte_len
            }) {
                return Err("overlapping destination");
            }
        }
        if !self.contains(c.transfer_id) && !matches!(c.op, ReserveRead | ReserveWrite) {
            return Err("missing reservation");
        }
        let t = self
            .transactions
            .entry(c.transfer_id)
            .or_insert_with(|| Transaction {
                phase: Reserve,
                endpoint,
                read: false,
                write: false,
                generations,
                digest: None,
                pending: None,
                receipts: HashMap::new(),
            });
        if t.endpoint != endpoint || t.generations != generations {
            return Err("stale grant");
        }
        if let Some((old, result)) = t.receipts.get(&c.op) {
            let mut same = old.clone();
            same.ticket = c.ticket;
            if same != *c {
                return Err("conflicting duplicate");
            }
            let mut replay = result.clone();
            replay.ticket = c.ticket;
            return Ok(Some(replay));
        }
        if t.pending.is_some() {
            return Err("operation in flight");
        }
        // A remote mover is joined by the router. Import carries its
        // completion proof, Release carries the peer activation decision.
        let joined = matches!(
            (endpoint, t.phase, c.op),
            (Some(ExecutionRole::Consume), Ready, TransferOp::Import)
                | (Some(ExecutionRole::Produce), Copy, Release)
        );
        if !joined
            && !matches!(
                (t.phase, c.op),
                (Reserve, ReserveRead | ReserveWrite)
                    | (Ready, Execute)
                    | (Copy, TransferOp::Import)
                    | (TransferPhase::Import, Activate)
                    | (Commit, Release)
                    | (
                        Reserve | Ready | Copy | TransferPhase::Import | Aborting,
                        Abort
                    )
            )
        {
            return Err("out of order transfer");
        }
        if c.has_manifest {
            if t.digest.is_some_and(|d| d != c.manifest_digest) {
                return Err("manifest changed");
            }
            t.digest = Some(c.manifest_digest)
        } else if !matches!(c.op, ReserveRead | ReserveWrite | Abort) {
            return Err("manifest required");
        }
        t.pending = Some(c.clone());
        Ok(None)
    }
    pub fn complete(&mut self, r: &TransferResult) -> Result<(), &'static str> {
        use TransferPhase::*;
        let t = self
            .transactions
            .get_mut(&r.transfer_id)
            .ok_or("unknown transfer")?;
        let c = t.pending.as_ref().ok_or("no pending transfer")?;
        let grant = if c.op == TransferOp::ReserveRead {
            c.src_grant_gen
        } else {
            c.dst_grant_gen
        };
        if r.ticket != c.ticket
            || r.op != c.op
            || r.manifest_digest != c.manifest_digest
            || r.grant_gen != grant
        {
            return Err("transfer receipt mismatch");
        }
        t.phase = if r.status != TransferStatus::Ok {
            if matches!(
                c.op,
                TransferOp::Abort | TransferOp::Activate | TransferOp::Release
            ) || r.status == TransferStatus::Quarantined
            {
                Quarantined
            } else {
                Aborting
            }
        } else {
            match c.op {
                TransferOp::ReserveRead | TransferOp::ReserveWrite => {
                    t.read |= c.op == TransferOp::ReserveRead;
                    t.write |= c.op == TransferOp::ReserveWrite;
                    if t.endpoint.is_some() || (t.read && t.write) {
                        Ready
                    } else {
                        Reserve
                    }
                }
                TransferOp::Execute => Copy,
                TransferOp::Import => Import,
                TransferOp::Activate => Commit,
                TransferOp::Release => Retired,
                TransferOp::Abort => Aborted,
            }
        };
        t.receipts
            .insert(r.op, (t.pending.take().unwrap(), r.clone()));
        Ok(())
    }
}
