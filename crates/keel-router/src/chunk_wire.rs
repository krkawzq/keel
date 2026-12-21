//! Versioned directory protocol. Only the current registration may mutate its locations.
use crate::wire::{ChunkPeerWire, ChunkSpillMsg};
use keel_link::{Message, Method};
use serde::{Deserialize, Serialize};

pub type ChunkKey = [u8; 16];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WorkerIdentity {
    pub router_epoch: u64,
    pub worker_id: u64,
    pub arena_epoch: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ChunkLocation {
    pub worker: WorkerIdentity,
    pub generation: u64,
    pub offset: u64,
    pub len: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkCapacity {
    pub free_bytes: u64,
    pub live_bytes: u64,
    pub quarantined_bytes: u64,
    pub free_slots: [u32; 6],
    pub free_slabs: u32,
    pub spill_reserved_bytes: u64,
    pub accepting_spill: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChunkMode {
    #[default]
    Active,
    Cordoned,
    Draining,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkWorkerInfo {
    pub identity: WorkerIdentity,
    pub peer: ChunkPeerWire,
    pub mode: ChunkMode,
    pub capacity: ChunkCapacity,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkRegisterReq {
    pub peer: ChunkPeerWire,
    pub arena_epoch: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SyncAction {
    #[default]
    Continue,
    ReRegister,
    Resnapshot,
    Fenced,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkRegisterReply {
    pub drain_epoch: u64,
    pub identity: WorkerIdentity,
    pub action: SyncAction,
    pub ack_report_seq: u64,
    pub mode: ChunkMode,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Inventory {
    #[default]
    Live,
    Begin,
    Continue,
    End,
    Complete,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChunkMutation {
    Publish {
        source_drain_epoch: u64,
        key: ChunkKey,
        generation: u64,
        offset: u64,
        len: u32,
        /// A transfer from a draining worker must match the exact previous location.
        expected: Option<ChunkLocation>,
    },
    Evict {
        key: ChunkKey,
        generation: u64,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChunkChange {
    Peer(ChunkWorkerInfo),
    RemovePeer(WorkerIdentity),
    Upsert(ChunkKey, ChunkLocation),
    Remove(ChunkKey, ChunkLocation),
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkSyncRequest {
    pub drain_epoch: u64,
    pub identity: WorkerIdentity,
    pub applied_revision: u64,
    pub report_seq: u64,
    pub inventory: Inventory,
    pub mutations: Vec<ChunkMutation>,
    pub touches: Vec<(ChunkKey, ChunkLocation)>,
    /// Only confirmed stale locations. Transport failures are local observations.
    pub stale: Vec<(ChunkKey, ChunkLocation)>,
    pub capacity: ChunkCapacity,
    /// Issued only after writes stop and the complete inventory has been reported.
    pub drain_ready: bool,
    pub stats: ChunkCounters,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkSyncReply {
    pub drain_epoch: u64,
    pub migrate: Vec<(ChunkKey, ChunkLocation)>,
    pub router_epoch: u64,
    pub action: SyncAction,
    pub ack_report_seq: u64,
    pub from_revision: u64,
    pub to_revision: u64,
    pub changes: Vec<ChunkChange>,
    pub has_more: bool,
    pub mode: ChunkMode,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkSnapshotReq {
    pub identity: WorkerIdentity,
    /// None starts a new snapshot. Subsequent requests echo both reply cursors.
    pub base_revision: Option<u64>,
    pub after: Option<ChunkKey>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkSnapshotReply {
    pub action: SyncAction,
    pub base_revision: u64,
    pub peers: Vec<ChunkWorkerInfo>,
    pub entries: Vec<(ChunkKey, ChunkLocation)>,
    pub next: Option<ChunkKey>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkNotify {
    pub router_epoch: u64,
    pub revision: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkSpillRequest {
    pub drain_epoch: u64,
    pub source: WorkerIdentity,
    pub target: WorkerIdentity,
    pub batch_id: u64,
    pub entries: Vec<(ChunkSpillMsg, Option<ChunkLocation>)>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkSpillReply {
    pub batch_id: u64,
    pub accepted: Vec<ChunkKey>,
    pub rejected: Vec<ChunkKey>,
    pub capacity: ChunkCapacity,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkCounters {
    pub remote_unavailable: u64,
    pub remote_exhausted: u64,
    pub remote_transport_errors: u64,
    pub remote_invalid: u64,
    pub remote_check_failed: u64,
    pub remote_reused_tokens: u64,
    pub remote_wait_ns: u64,
    pub journal_overflows: u64,
    pub spill_accepted: u64,
    pub spill_rejected: u64,
    pub local_hits: u64,
    pub local_misses: u64,
    pub remote_hits: u64,
    pub remote_misses: u64,
    pub remote_timeouts: u64,
    pub remote_skipped: u64,
    pub staging_inflight_bytes: u64,
    pub staging_retired_bytes: u64,
    pub report_pending_bytes: u64,
    pub report_retries: u64,
    pub snapshot_count: u64,
    pub spill_pending_bytes: u64,
    pub migration_retries: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdminChunkStatusReq {}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkWorkerStatus {
    pub drain_epoch: u64,
    pub drain_timed_out: bool,
    pub proc_name: String,
    pub identity: WorkerIdentity,
    pub mode: ChunkMode,
    pub applied_revision: u64,
    pub revision_lag: u64,
    pub ack_report_seq: u64,
    pub capacity_bytes: u64,
    pub capacity: ChunkCapacity,
    pub entries: u64,
    pub moved: u64,
    pub drain_ready: bool,
    pub stats: ChunkCounters,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdminChunkStatusReply {
    pub router_epoch: u64,
    pub revision: u64,
    pub directory_entries: u64,
    pub used_bytes: u64,
    pub budget_bytes: u64,
    pub log_bytes: u64,
    pub stale_reports_rejected: u64,
    pub workers: Vec<ChunkWorkerStatus>,
}

pub const CHUNK_REGISTER: Method<ChunkRegisterReq, ChunkRegisterReply> =
    Method::new("router.chunk_register", 1);
pub const CHUNK_SYNC: Method<ChunkSyncRequest, ChunkSyncReply> =
    Method::new("router.chunk_sync", 1);
pub const CHUNK_SNAPSHOT: Method<ChunkSnapshotReq, ChunkSnapshotReply> =
    Method::new("router.chunk_snapshot", 1);
pub const CHUNK_NOTIFY: Message<ChunkNotify> = Message::new("preprocess.chunk_notify", 1);
pub const CHUNK_UNREGISTER: Method<WorkerIdentity, bool> =
    Method::new("router.chunk_unregister", 1);
pub const CHUNK_SPILL_RPC: Method<ChunkSpillRequest, ChunkSpillReply> =
    Method::new("preprocess.chunk_spill", 1);
pub const ADMIN_CHUNK_STATUS: Method<AdminChunkStatusReq, AdminChunkStatusReply> =
    Method::new("router.admin_chunk_status", 1);
