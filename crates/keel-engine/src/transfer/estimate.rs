//! Accounting for a prepared batch before any access to the backing memory.
use super::TransferPlan;
use keel_transport::{OpKind, RegionRef, Transfer};

/// Traffic and temporary storage of a single operation or concurrent batch.
/// Bytes count declared endpoints, not packets or retries. Scratch reservations
/// are summed because unrelated operations may all be active at once.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TransferEstimate {
    pub read_bytes: u64,
    pub write_bytes: u64,
    pub remote_read_bytes: u64,
    pub remote_write_bytes: u64,
    pub host_scratch_bytes: u64,
    pub device_scratch_bytes: u64,
    pub compute_ns: u64,
    pub operations: u64,
}

impl TransferEstimate {
    fn add(&mut self, other: Self) {
        self.read_bytes = self.read_bytes.saturating_add(other.read_bytes);
        self.write_bytes = self.write_bytes.saturating_add(other.write_bytes);
        self.remote_read_bytes = self
            .remote_read_bytes
            .saturating_add(other.remote_read_bytes);
        self.remote_write_bytes = self
            .remote_write_bytes
            .saturating_add(other.remote_write_bytes);
        self.host_scratch_bytes = self
            .host_scratch_bytes
            .saturating_add(other.host_scratch_bytes);
        self.device_scratch_bytes = self
            .device_scratch_bytes
            .saturating_add(other.device_scratch_bytes);
        self.compute_ns = self.compute_ns.saturating_add(other.compute_ns);
        self.operations = self.operations.saturating_add(other.operations);
    }
}

impl TransferPlan {
    fn transfers(&self) -> impl Iterator<Item = &Transfer> {
        self.fabric_ops().iter().flat_map(|op| match &op.kind {
            OpKind::Move(list)
            | OpKind::RemoteCopy {
                transfers: list, ..
            } => list.as_slice(),
            OpKind::Notify { .. } => &[],
        })
    }

    /// Fabric source bytes, counting a fanout once. Custom transforms can have
    /// asymmetric reads and writes and are included in `estimate` separately.
    pub fn payload_bytes(&self) -> u64 {
        self.transfers()
            .map(|t| t.src.len())
            .fold(0, u64::saturating_add)
    }

    /// An unpriced custom operation makes the batch cost unknown. The caller
    /// can compare candidate plans, then submit the chosen plan without
    /// invoking the model again or releasing its immutable mapping snapshot.
    pub fn estimate(&self) -> Option<TransferEstimate> {
        let mut total = TransferEstimate::default();
        for transfer in self.transfers() {
            let len = transfer.src.len();
            total.operations = total.operations.saturating_add(1);
            total.read_bytes = total.read_bytes.saturating_add(len);
            if transfer
                .src
                .loc()
                .is_some_and(|loc| matches!(loc.region(), RegionRef::Remote(_)))
            {
                total.remote_read_bytes = total.remote_read_bytes.saturating_add(len);
            }
            for dst in &transfer.dsts {
                total.write_bytes = total.write_bytes.saturating_add(dst.len());
                if matches!(dst.region(), RegionRef::Remote(_)) {
                    total.remote_write_bytes = total.remote_write_bytes.saturating_add(dst.len());
                }
            }
        }
        for op in &self.custom {
            total.add(op.estimate()?);
        }
        Some(total)
    }
}
