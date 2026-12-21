//! Core engine integration contract types: IDs, negotiation (`Offer`, `Plan`, `Selected`,
//! `Ready`, `Registration`), memory planning (`MemoryOffer`, `RegionBinding`), control RPCs,
//! structured failures, and all 16 data-plane ring message families.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

use crate::generation::{Continuation, GenerationSpec};
use crate::prepare::{PreparePurpose, Prepared};
use crate::profile::{CacheStorage, KvKindSpec, PartPlacement, ShardingSpec};
use crate::schema_constants::*;
use crate::sha256::{hex_decode, hex_encode, sha256_hex};

/// 128-bit session nonce per control connection, serialized as an array of 16 octets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SessionId(pub [u8; 16]);

impl SessionId {
    pub fn to_hex(&self) -> String {
        hex_encode(&self.0)
    }

    pub fn from_hex(s: &str) -> Result<Self, &'static str> {
        if s.len() != 32 {
            return Err("session_id must be 32 hex chars");
        }
        let bytes = hex_decode(s)?;
        let arr: [u8; 16] = bytes.try_into().map_err(|_| "invalid session_id length")?;
        if arr == [0u8; 16] {
            return Err("session_id must be non-zero");
        }
        Ok(Self(arr))
    }

    pub fn generate() -> Self {
        let mut bytes = [0u8; 16];
        // SAFETY: getrandom fills stack buffer with cryptographically strong randomness.
        let rc = unsafe { libc::getrandom(bytes.as_mut_ptr().cast(), bytes.len(), 0) };
        if rc != 16 || bytes == [0u8; 16] {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(1);
            let pid = std::process::id() as u128;
            let mix = now ^ (pid << 64) ^ 0x9e37_79b9_7f4a_7c15_d1b5_4a32_d192_ed03;
            bytes = mix.to_le_bytes();
            if bytes == [0u8; 16] {
                bytes[0] = 1;
            }
        }
        Self(bytes)
    }
}

impl Serialize for SessionId {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for SessionId {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let bytes = <[u8; 16]>::deserialize(deserializer)?;
        if bytes == [0; 16] {
            return Err(serde::de::Error::custom("session_id must be non-zero"));
        }
        Ok(Self(bytes))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct KindId(pub u16);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RegionId(pub u32);

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct BufferId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Ticket(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct StreamId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TransferId(pub u64);

/// Slot index paired with acquisition generation. Delayed results cannot mutate a reacquired slot.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
pub struct SlotRef {
    pub slot: u32,
    pub generation: u32,
}

/// Cluster attempt identity including replica incarnation and role generation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AttemptId {
    pub request_id: u128,
    pub dispatch_gen: u32,
    pub output_epoch: u32,
    pub replica_incarnation: u32,
    pub role_gen: u32,
}

/// Byte slice within an attached shared auxiliary buffer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BufferSlice {
    pub buffer_id: BufferId,
    pub generation: u32,
    pub offset: u64,
    pub byte_len: u64,
}

impl BufferSlice {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.generation == 0 {
            return Err("BufferSlice generation must be non-zero");
        }
        if self.offset.checked_add(self.byte_len).is_none() {
            return Err("BufferSlice offset + byte_len overflow");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct BufferPurpose(pub String);

impl BufferPurpose {
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<&str> for BufferPurpose {
    fn from(name: &str) -> Self {
        Self(name.to_owned())
    }
}

impl From<String> for BufferPurpose {
    fn from(name: String) -> Self {
        Self(name)
    }
}

impl std::fmt::Display for BufferPurpose {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

// ---------------------------------------------------------------------------
// Enums (matching schema/core_v1.json)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecMode {
    Prefill,
    ChunkedPrefill,
    Decode,
    Mixed,
    SpecDraft,
    SpecVerify,
}

impl ExecMode {
    pub fn to_wire(self) -> u16 {
        match self {
            Self::Prefill => exec_mode_wire::PREFILL,
            Self::ChunkedPrefill => exec_mode_wire::CHUNKED_PREFILL,
            Self::Decode => exec_mode_wire::DECODE,
            Self::Mixed => exec_mode_wire::MIXED,
            Self::SpecDraft => exec_mode_wire::SPEC_DRAFT,
            Self::SpecVerify => exec_mode_wire::SPEC_VERIFY,
        }
    }

    pub fn from_wire(v: u16) -> Option<Self> {
        match v {
            exec_mode_wire::PREFILL => Some(Self::Prefill),
            exec_mode_wire::CHUNKED_PREFILL => Some(Self::ChunkedPrefill),
            exec_mode_wire::DECODE => Some(Self::Decode),
            exec_mode_wire::MIXED => Some(Self::Mixed),
            exec_mode_wire::SPEC_DRAFT => Some(Self::SpecDraft),
            exec_mode_wire::SPEC_VERIFY => Some(Self::SpecVerify),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionRole {
    Generate,
    Produce,
    Consume,
}

impl ExecutionRole {
    pub fn to_wire(self) -> u8 {
        match self {
            Self::Generate => execution_role_wire::GENERATE,
            Self::Produce => execution_role_wire::PRODUCE,
            Self::Consume => execution_role_wire::CONSUME,
        }
    }

    pub fn from_wire(v: u8) -> Option<Self> {
        match v {
            execution_role_wire::GENERATE => Some(Self::Generate),
            execution_role_wire::PRODUCE => Some(Self::Produce),
            execution_role_wire::CONSUME => Some(Self::Consume),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SchedulerOwner {
    Request,
    Step,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheAuthority {
    Private,
    Leased,
    Managed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackingOwnership {
    Internal,
    EngineExport,
    NodeAllocation,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MovementKind {
    None,
    NativeConnector { name: String },
    Fabric,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Coverage {
    EveryPage,
    Boundary,
    Handoff,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvLayout {
    #[default]
    SlotMajor,
    LayerMajor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StorageMode {
    FixedPages,
    ByteArenaSpans,
}

impl StorageMode {
    pub fn to_wire(self) -> u8 {
        match self {
            Self::FixedPages => storage_mode_wire::FIXED_PAGES,
            Self::ByteArenaSpans => storage_mode_wire::BYTE_ARENA_SPANS,
        }
    }

    pub fn from_wire(v: u8) -> Option<Self> {
        match v {
            storage_mode_wire::FIXED_PAGES => Some(Self::FixedPages),
            storage_mode_wire::BYTE_ARENA_SPANS => Some(Self::ByteArenaSpans),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AccessRights {
    pub read: bool,
    pub write: bool,
}

impl AccessRights {
    pub const READ_ONLY: Self = Self {
        read: true,
        write: false,
    };
    pub const READ_WRITE: Self = Self {
        read: true,
        write: true,
    };

    pub fn to_wire(self) -> u8 {
        (if self.read {
            access_flags_wire::READ
        } else {
            0
        }) | (if self.write {
            access_flags_wire::WRITE
        } else {
            0
        })
    }

    pub fn from_wire(v: u8) -> Option<Self> {
        if v == 0 || (v & !(access_flags_wire::READ | access_flags_wire::WRITE)) != 0 {
            return None;
        }
        Some(Self {
            read: (v & access_flags_wire::READ) != 0,
            write: (v & access_flags_wire::WRITE) != 0,
        })
    }

    pub fn is_valid(self) -> bool {
        self.read || self.write
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepAction {
    Prefill,
    Decode,
    Draft,
    Verify,
}

impl StepAction {
    pub fn to_wire(self) -> u8 {
        match self {
            Self::Prefill => step_action_wire::PREFILL,
            Self::Decode => step_action_wire::DECODE,
            Self::Draft => step_action_wire::DRAFT,
            Self::Verify => step_action_wire::VERIFY,
        }
    }

    pub fn from_wire(v: u8) -> Option<Self> {
        match v {
            step_action_wire::PREFILL => Some(Self::Prefill),
            step_action_wire::DECODE => Some(Self::Decode),
            step_action_wire::DRAFT => Some(Self::Draft),
            step_action_wire::VERIFY => Some(Self::Verify),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputSource {
    Tokens,
    Chained,
}

impl InputSource {
    pub fn to_wire(self) -> u8 {
        match self {
            Self::Tokens => input_source_wire::TOKENS,
            Self::Chained => input_source_wire::CHAINED,
        }
    }

    pub fn from_wire(v: u8) -> Option<Self> {
        match v {
            input_source_wire::TOKENS => Some(Self::Tokens),
            input_source_wire::CHAINED => Some(Self::Chained),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChainResultKind {
    None,
    LastSampled,
    DraftProposal,
}

impl ChainResultKind {
    pub fn to_wire(self) -> u8 {
        match self {
            Self::None => chain_result_kind_wire::NONE,
            Self::LastSampled => chain_result_kind_wire::LAST_SAMPLED,
            Self::DraftProposal => chain_result_kind_wire::DRAFT_PROPOSAL,
        }
    }

    pub fn from_wire(v: u8) -> Option<Self> {
        match v {
            chain_result_kind_wire::NONE => Some(Self::None),
            chain_result_kind_wire::LAST_SAMPLED => Some(Self::LastSampled),
            chain_result_kind_wire::DRAFT_PROPOSAL => Some(Self::DraftProposal),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpStatusKind {
    Ok,
    Failed,
    Skipped,
}

impl OpStatusKind {
    pub fn to_wire(self) -> u8 {
        match self {
            Self::Ok => op_status_wire::OK,
            Self::Failed => op_status_wire::FAILED,
            Self::Skipped => op_status_wire::SKIPPED,
        }
    }

    pub fn from_wire(v: u8) -> Option<Self> {
        match v {
            op_status_wire::OK => Some(Self::Ok),
            op_status_wire::FAILED => Some(Self::Failed),
            op_status_wire::SKIPPED => Some(Self::Skipped),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemberStatus {
    Ok,
    Fault,
    Skipped,
}

impl MemberStatus {
    pub fn to_wire(self) -> u8 {
        match self {
            Self::Ok => member_status_wire::OK,
            Self::Fault => member_status_wire::FAULT,
            Self::Skipped => member_status_wire::SKIPPED,
        }
    }

    pub fn from_wire(v: u8) -> Option<Self> {
        match v {
            member_status_wire::OK => Some(Self::Ok),
            member_status_wire::FAULT => Some(Self::Fault),
            member_status_wire::SKIPPED => Some(Self::Skipped),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Eos,
    Stop,
    Length,
    Abort,
}

impl FinishReason {
    pub fn to_wire(self) -> u8 {
        match self {
            Self::Eos => finish_reason_wire::EOS,
            Self::Stop => finish_reason_wire::STOP,
            Self::Length => finish_reason_wire::LENGTH,
            Self::Abort => finish_reason_wire::ABORT,
        }
    }

    pub fn from_wire(v: u8) -> Option<Self> {
        match v {
            finish_reason_wire::EOS => Some(Self::Eos),
            finish_reason_wire::STOP => Some(Self::Stop),
            finish_reason_wire::LENGTH => Some(Self::Length),
            finish_reason_wire::ABORT => Some(Self::Abort),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequestOutcome {
    Eos,
    Stop,
    Length,
    Cancelled,
    Error,
    ProducedCut,
}

impl RequestOutcome {
    pub fn to_wire(self) -> u8 {
        match self {
            Self::Eos => request_outcome_wire::EOS,
            Self::Stop => request_outcome_wire::STOP,
            Self::Length => request_outcome_wire::LENGTH,
            Self::Cancelled => request_outcome_wire::CANCELLED,
            Self::Error => request_outcome_wire::ERROR,
            Self::ProducedCut => request_outcome_wire::PRODUCED_CUT,
        }
    }

    pub fn from_wire(v: u8) -> Option<Self> {
        match v {
            request_outcome_wire::EOS => Some(Self::Eos),
            request_outcome_wire::STOP => Some(Self::Stop),
            request_outcome_wire::LENGTH => Some(Self::Length),
            request_outcome_wire::CANCELLED => Some(Self::Cancelled),
            request_outcome_wire::ERROR => Some(Self::Error),
            request_outcome_wire::PRODUCED_CUT => Some(Self::ProducedCut),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CancelReason {
    ClientDisconnected,
    DeadlineExceeded,
    Preempted,
    ValidationStop,
    Drain,
    Error,
}

impl CancelReason {
    pub fn to_wire(self) -> u32 {
        match self {
            Self::ClientDisconnected => cancel_reason_wire::CLIENT_DISCONNECTED,
            Self::DeadlineExceeded => cancel_reason_wire::DEADLINE_EXCEEDED,
            Self::Preempted => cancel_reason_wire::PREEMPTED,
            Self::ValidationStop => cancel_reason_wire::VALIDATION_STOP,
            Self::Drain => cancel_reason_wire::DRAIN,
            Self::Error => cancel_reason_wire::ERROR,
        }
    }

    pub fn from_wire(v: u32) -> Option<Self> {
        match v {
            cancel_reason_wire::CLIENT_DISCONNECTED => Some(Self::ClientDisconnected),
            cancel_reason_wire::DEADLINE_EXCEEDED => Some(Self::DeadlineExceeded),
            cancel_reason_wire::PREEMPTED => Some(Self::Preempted),
            cancel_reason_wire::VALIDATION_STOP => Some(Self::ValidationStop),
            cancel_reason_wire::DRAIN => Some(Self::Drain),
            cancel_reason_wire::ERROR => Some(Self::Error),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuxItemStatus {
    Ok,
    Failed,
    Cancelled,
    Evicted,
}

impl AuxItemStatus {
    pub fn to_wire(self) -> u8 {
        match self {
            Self::Ok => aux_item_status_wire::OK,
            Self::Failed => aux_item_status_wire::FAILED,
            Self::Cancelled => aux_item_status_wire::CANCELLED,
            Self::Evicted => aux_item_status_wire::EVICTED,
        }
    }

    pub fn from_wire(v: u8) -> Option<Self> {
        match v {
            aux_item_status_wire::OK => Some(Self::Ok),
            aux_item_status_wire::FAILED => Some(Self::Failed),
            aux_item_status_wire::CANCELLED => Some(Self::Cancelled),
            aux_item_status_wire::EVICTED => Some(Self::Evicted),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransferOp {
    ReserveRead,
    ReserveWrite,
    Execute,
    Import,
    Activate,
    Release,
    Abort,
}

impl TransferOp {
    pub fn to_wire(self) -> u8 {
        match self {
            Self::ReserveRead => transfer_op_wire::RESERVE_READ,
            Self::ReserveWrite => transfer_op_wire::RESERVE_WRITE,
            Self::Execute => transfer_op_wire::EXECUTE,
            Self::Import => transfer_op_wire::IMPORT,
            Self::Activate => transfer_op_wire::ACTIVATE,
            Self::Release => transfer_op_wire::RELEASE,
            Self::Abort => transfer_op_wire::ABORT,
        }
    }

    pub fn from_wire(v: u8) -> Option<Self> {
        match v {
            transfer_op_wire::RESERVE_READ => Some(Self::ReserveRead),
            transfer_op_wire::RESERVE_WRITE => Some(Self::ReserveWrite),
            transfer_op_wire::EXECUTE => Some(Self::Execute),
            transfer_op_wire::IMPORT => Some(Self::Import),
            transfer_op_wire::ACTIVATE => Some(Self::Activate),
            transfer_op_wire::RELEASE => Some(Self::Release),
            transfer_op_wire::ABORT => Some(Self::Abort),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransferStatus {
    Ok,
    Declined,
    Failed,
    Quarantined,
}

impl TransferStatus {
    pub fn to_wire(self) -> u8 {
        match self {
            Self::Ok => transfer_status_wire::OK,
            Self::Declined => transfer_status_wire::DECLINED,
            Self::Failed => transfer_status_wire::FAILED,
            Self::Quarantined => transfer_status_wire::QUARANTINED,
        }
    }

    pub fn from_wire(v: u8) -> Option<Self> {
        match v {
            transfer_status_wire::OK => Some(Self::Ok),
            transfer_status_wire::DECLINED => Some(Self::Declined),
            transfer_status_wire::FAILED => Some(Self::Failed),
            transfer_status_wire::QUARANTINED => Some(Self::Quarantined),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheSyncOp {
    RequestSnapshot,
    AckSequence,
    ResetFeed,
}

impl CacheSyncOp {
    pub fn to_wire(self) -> u8 {
        match self {
            Self::RequestSnapshot => cache_sync_op_wire::REQUEST_SNAPSHOT,
            Self::AckSequence => cache_sync_op_wire::ACK_SEQUENCE,
            Self::ResetFeed => cache_sync_op_wire::RESET_FEED,
        }
    }

    pub fn from_wire(v: u8) -> Option<Self> {
        match v {
            cache_sync_op_wire::REQUEST_SNAPSHOT => Some(Self::RequestSnapshot),
            cache_sync_op_wire::ACK_SEQUENCE => Some(Self::AckSequence),
            cache_sync_op_wire::RESET_FEED => Some(Self::ResetFeed),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheEventKind {
    Store,
    Remove,
    Reset,
}

impl CacheEventKind {
    pub fn to_wire(self) -> u8 {
        match self {
            Self::Store => cache_event_kind_wire::STORE,
            Self::Remove => cache_event_kind_wire::REMOVE,
            Self::Reset => cache_event_kind_wire::RESET,
        }
    }

    pub fn from_wire(v: u8) -> Option<Self> {
        match v {
            cache_event_kind_wire::STORE => Some(Self::Store),
            cache_event_kind_wire::REMOVE => Some(Self::Remove),
            cache_event_kind_wire::RESET => Some(Self::Reset),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheMedium {
    Device,
    Host,
    Disk,
}

impl CacheMedium {
    pub fn to_wire(self) -> u8 {
        match self {
            Self::Device => cache_medium_wire::DEVICE,
            Self::Host => cache_medium_wire::HOST,
            Self::Disk => cache_medium_wire::DISK,
        }
    }

    pub fn from_wire(v: u8) -> Option<Self> {
        match v {
            cache_medium_wire::DEVICE => Some(Self::Device),
            cache_medium_wire::HOST => Some(Self::Host),
            cache_medium_wire::DISK => Some(Self::Disk),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThrottleState {
    Normal,
    Soft,
    Hard,
    Draining,
}

impl ThrottleState {
    pub fn to_wire(self) -> u8 {
        match self {
            Self::Normal => throttle_state_wire::NORMAL,
            Self::Soft => throttle_state_wire::SOFT,
            Self::Hard => throttle_state_wire::HARD,
            Self::Draining => throttle_state_wire::DRAINING,
        }
    }

    pub fn from_wire(v: u8) -> Option<Self> {
        match v {
            throttle_state_wire::NORMAL => Some(Self::Normal),
            throttle_state_wire::SOFT => Some(Self::Soft),
            throttle_state_wire::HARD => Some(Self::Hard),
            throttle_state_wire::DRAINING => Some(Self::Draining),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FaultDomain {
    #[default]
    None,
    Protocol,
    Negotiation,
    Memory,
    Execution,
    Transfer,
    Aux,
    System,
}

impl FaultDomain {
    pub fn to_wire(self) -> u8 {
        match self {
            Self::None => fault_domain_wire::NONE,
            Self::Protocol => fault_domain_wire::PROTOCOL,
            Self::Negotiation => fault_domain_wire::NEGOTIATION,
            Self::Memory => fault_domain_wire::MEMORY,
            Self::Execution => fault_domain_wire::EXECUTION,
            Self::Transfer => fault_domain_wire::TRANSFER,
            Self::Aux => fault_domain_wire::AUX,
            Self::System => fault_domain_wire::SYSTEM,
        }
    }

    pub fn from_wire(v: u8) -> Option<Self> {
        match v {
            fault_domain_wire::NONE => Some(Self::None),
            fault_domain_wire::PROTOCOL => Some(Self::Protocol),
            fault_domain_wire::NEGOTIATION => Some(Self::Negotiation),
            fault_domain_wire::MEMORY => Some(Self::Memory),
            fault_domain_wire::EXECUTION => Some(Self::Execution),
            fault_domain_wire::TRANSFER => Some(Self::Transfer),
            fault_domain_wire::AUX => Some(Self::Aux),
            fault_domain_wire::SYSTEM => Some(Self::System),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FaultScope {
    #[default]
    None,
    Operation,
    Member,
    Stream,
    Ticket,
    Transfer,
    Region,
    Rank,
    Session,
}

impl FaultScope {
    pub fn to_wire(self) -> u8 {
        match self {
            Self::None => fault_scope_wire::NONE,
            Self::Operation => fault_scope_wire::OPERATION,
            Self::Member => fault_scope_wire::MEMBER,
            Self::Stream => fault_scope_wire::STREAM,
            Self::Ticket => fault_scope_wire::TICKET,
            Self::Transfer => fault_scope_wire::TRANSFER,
            Self::Region => fault_scope_wire::REGION,
            Self::Rank => fault_scope_wire::RANK,
            Self::Session => fault_scope_wire::SESSION,
        }
    }

    pub fn from_wire(v: u8) -> Option<Self> {
        match v {
            fault_scope_wire::NONE => Some(Self::None),
            fault_scope_wire::OPERATION => Some(Self::Operation),
            fault_scope_wire::MEMBER => Some(Self::Member),
            fault_scope_wire::STREAM => Some(Self::Stream),
            fault_scope_wire::TICKET => Some(Self::Ticket),
            fault_scope_wire::TRANSFER => Some(Self::Transfer),
            fault_scope_wire::REGION => Some(Self::Region),
            fault_scope_wire::RANK => Some(Self::Rank),
            fault_scope_wire::SESSION => Some(Self::Session),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MutationStatus {
    #[default]
    None,
    Unapplied,
    Partial,
    Applied,
    Indeterminate,
}

impl MutationStatus {
    pub fn to_wire(self) -> u8 {
        match self {
            Self::None => mutation_status_wire::NONE,
            Self::Unapplied => mutation_status_wire::UNAPPLIED,
            Self::Partial => mutation_status_wire::PARTIAL,
            Self::Applied => mutation_status_wire::APPLIED,
            Self::Indeterminate => mutation_status_wire::INDETERMINATE,
        }
    }

    pub fn from_wire(v: u8) -> Option<Self> {
        match v {
            mutation_status_wire::NONE => Some(Self::None),
            mutation_status_wire::UNAPPLIED => Some(Self::Unapplied),
            mutation_status_wire::PARTIAL => Some(Self::Partial),
            mutation_status_wire::APPLIED => Some(Self::Applied),
            mutation_status_wire::INDETERMINATE => Some(Self::Indeterminate),
            _ => None,
        }
    }
}

/// Structured failure returned on control `Error` replies, `RequestDecision`, `RequestEnd`,
/// and `TransferResult`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructuredFailure {
    pub domain: FaultDomain,
    pub code: u32,
    pub scope: FaultScope,
    pub retryable: bool,
    pub mutation_status: MutationStatus,
    pub detail: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub op_index: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_id: Option<StreamId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ticket: Option<Ticket>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transfer_id: Option<TransferId>,
}

impl StructuredFailure {
    pub const MAX_DETAIL_BYTES: usize = 1024;

    pub fn new(
        domain: FaultDomain,
        code: u32,
        scope: FaultScope,
        retryable: bool,
        mutation_status: MutationStatus,
        detail: impl Into<String>,
    ) -> Self {
        let mut detail = detail.into();
        if detail.len() > Self::MAX_DETAIL_BYTES {
            let mut cut = Self::MAX_DETAIL_BYTES;
            while !detail.is_char_boundary(cut) {
                cut -= 1;
            }
            detail.truncate(cut);
        }
        Self {
            domain,
            code,
            scope,
            retryable,
            mutation_status,
            detail,
            rank: None,
            op_index: None,
            stream_id: None,
            ticket: None,
            transfer_id: None,
        }
    }
}

impl std::fmt::Display for StructuredFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:?}/{} ({:?}, retryable={}, mutation={:?}): {}",
            self.domain, self.code, self.scope, self.retryable, self.mutation_status, self.detail
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionState {
    Connected,
    Selected,
    Prepared,
    Active,
    Draining,
    Closed,
}

// ---------------------------------------------------------------------------
// Negotiation & Contract Types (Offer, Plan, Selected, Ready, Registration)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelIdentity {
    pub engine_name: String,
    pub build_id: String,
    pub model_id: String,
    pub model_revision: String,
    pub weights_fingerprint: String,
    pub tokenizer_id: String,
    pub control_tokens_digest: String,
    pub vocab_size: u32,
    pub numerical_config: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_adapter: Option<String>,
    pub world_size: u32,
    pub tp_size: u32,
    pub pp_size: u32,
    pub synthetic: bool,
    /// Prefix locality domain fingerprint (32 lowercase hex digits).
    pub prefix_fingerprint: String,
    /// Continuation handoff compatibility fingerprint (32 lowercase hex digits).
    pub handoff_fingerprint: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LocalLimits {
    pub max_context_tokens: u32,
    pub max_prompt_tokens: u32,
    pub max_active_requests: u32,
    pub max_unretired_tickets: u32,
    pub max_transfer_grants: u32,
    pub max_aux_tasks: u32,
    pub max_unconsumed_tokens: u64,
    pub max_unconsumed_bytes: u64,
}

impl Default for LocalLimits {
    fn default() -> Self {
        Self {
            max_context_tokens: 1_048_576,
            max_prompt_tokens: 1_048_576,
            max_active_requests: 4096,
            max_unretired_tickets: 16,
            max_transfer_grants: 16,
            max_aux_tasks: 16,
            max_unconsumed_tokens: 65536,
            max_unconsumed_bytes: 16 << 20,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResumeSupport {
    None,
    ExactContinuation,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestExecutionSpec {
    pub max_active: u32,
    pub max_queued: u32,
    pub max_delta_tokens: u32,
    pub resume: ResumeSupport,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeculationSupport {
    None,
    Fused { max_width: u16 },
    SplitDraftVerify { max_width: u16, uniform_width: bool },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StepShape {
    pub mode: ExecMode,
    pub member_count: u32,
    pub token_rows: u32,
    pub context_class: u64,
    pub spec_width: u16,
    pub variant: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepExecutionSpec {
    #[serde(default)]
    pub scheduling: SpeculationHints,
    pub modes: Vec<ExecMode>,
    pub page_tokens: u32,
    pub max_members: u32,
    pub max_rows: u32,
    pub max_tickets: u32,
    pub max_chain_depth: u16,
    pub device_cursor_resolution: bool,
    pub speculation: SpeculationSupport,
    /// Explicit host proposals, excluding the anchor. Requires host Verify.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_host_verify_width: Option<u16>,
    #[serde(default)]
    pub shapes: Vec<StepShape>,
    pub supports_masked_padding: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "owner", rename_all = "snake_case")]
pub enum ExecutionSpec {
    Request(RequestExecutionSpec),
    Step(StepExecutionSpec),
}

/// Optional engine-declared scheduling bounds. Zero disables each optimization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SpeculationHints {
    pub fused_max_members: u32,
    pub promoted_width: u16,
    pub promotion_max_members: u32,
    pub unconditional_members: u32,
    pub adaptive_min_members: u32,
    pub costs: Option<SpeculationCosts>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeculationCosts {
    pub base_ns: u32,
    pub member_ns: u32,
    pub row_ns: u32,
    pub context_row_ns: u32,
    pub context_unit: u32,
    pub max_context_units: u32,
    pub batch_unit: u32,
    pub min_width: u16,
    /// Base, batch and context marginal costs in parts per million, indexed by draft position.
    pub marginal_ppm: [[u32; 3]; 5],
    pub promotion_reference_members: u32,
    pub promotion_ppm: u32,
}

impl SpeculationHints {
    pub fn adaptive_threshold(self) -> usize {
        if self.adaptive_min_members == 0 {
            usize::MAX
        } else {
            self.adaptive_min_members as usize
        }
    }
    pub fn validate(self) -> Result<(), OpenError> {
        if self.promoted_width == 1
            || self.unconditional_members > self.promotion_max_members
            || (self.promoted_width == 0 && self.promotion_max_members != 0)
            || self.costs.is_some_and(|c| {
                c.context_unit == 0 || c.batch_unit == 0 || c.base_ns == 0 || c.min_width == 0
            })
        {
            return Err(OpenError::Invalid(
                "invalid speculation scheduling hints".into(),
            ));
        }
        Ok(())
    }
}

impl ExecutionSpec {
    pub fn owner(&self) -> SchedulerOwner {
        match self {
            Self::Request(_) => SchedulerOwner::Request,
            Self::Step(_) => SchedulerOwner::Step,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheSpec {
    pub authority: CacheAuthority,
    pub observation_feed: bool,
    pub supports_snapshots: bool,
    pub supports_prefix_reuse: bool,
    pub supports_persistence: bool,
    pub supports_replay: bool,
    pub supports_handoff: bool,
    pub tenant_isolation: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RegionHandleKind {
    SharedHostMemfd,
    CudaVmmFd,
    CudaLegacyIpc,
}

impl RegionHandleKind {
    pub fn expected_fd_count(self) -> u16 {
        match self {
            Self::SharedHostMemfd | Self::CudaVmmFd => 1,
            Self::CudaLegacyIpc => 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackingSpec {
    pub ownership: BackingOwnership,
    #[serde(default)]
    pub handle_kinds: Vec<RegionHandleKind>,
    pub supports_host_offload: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MovementSpec {
    pub kind: MovementKind,
    pub prefix_copy: bool,
    pub live_handoff: bool,
    pub host_store_load: bool,
    pub early_range_copy: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenerationCapabilities {
    pub supports_penalties: bool,
    pub supports_min_p: bool,
    pub supports_token_filter: bool,
    pub supports_control_gate: bool,
    pub supports_constraints: Vec<String>,
    pub max_top_logprobs: u16,
    pub exact_resume: bool,
    pub rng_algo: String,
}

impl GenerationCapabilities {
    fn validate_controls(&self, extensions: &[ExtensionDescriptor]) -> Result<(), OpenError> {
        for (name, enabled) in [
            ("constraint", !self.supports_constraints.is_empty()),
            ("control_gate", self.supports_control_gate),
        ] {
            if enabled
                && !extensions.iter().any(|d| {
                    d.namespace == "std" && d.name == name && d.scope == ExtensionScope::Generation
                })
            {
                return Err(OpenError::Invalid(format!("missing std.{name} binding")));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuxCapabilities {
    pub independent_execution: bool,
    pub max_concurrency: u32,
    #[serde(default)]
    pub input_formats: Vec<String>,
    #[serde(default)]
    pub required_components: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExtensionScope {
    Generation,
    Restore,
    Operation,
    Step,
    Member,
    Result,
    Aux,
    Control,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExtensionDirection {
    NodeToEngine,
    EngineToNode,
    Bidirectional,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExtensionCardinality {
    Singleton,
    Repeated,
}

/// Stable schema identity advertised in `Offer` and selected in `Plan`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExtensionDescriptor {
    pub namespace: String,
    pub name: String,
    pub schema_digest: String,
    pub scope: ExtensionScope,
    pub direction: ExtensionDirection,
    pub cardinality: ExtensionCardinality,
    pub required: bool,
    pub max_bytes: u32,
    /// For `ExtensionScope::Control`: whether invoking via `ExtCall` mutates session/engine state.
    #[serde(default)]
    pub control_mutating: bool,
    /// For `ExtensionScope::Control`: expected request/reply FD counts `(req_fds, reply_fds)`.
    #[serde(default)]
    pub control_fd_arity: (u16, u16),
}

impl ExtensionDescriptor {
    pub fn instance_key(&self) -> (&str, &str, ExtensionScope, ExtensionDirection) {
        (&self.namespace, &self.name, self.scope, self.direction)
    }

    pub fn candidate_key(&self) -> (&str, &str, &str, ExtensionScope, ExtensionDirection) {
        (
            &self.namespace,
            &self.name,
            &self.schema_digest,
            self.scope,
            self.direction,
        )
    }

    pub fn validate(&self) -> Result<(), OpenError> {
        let valid_ns = self.namespace == "std"
            || (self.namespace.starts_with("vendor.") && self.namespace.len() > "vendor.".len());
        if !valid_ns || self.name.is_empty() || self.schema_digest.len() != 64 {
            return Err(OpenError::Invalid(format!(
                "invalid extension descriptor {}.{} (namespace must be 'std' or 'vendor.<owner>' and digest 64 hex chars)",
                self.namespace, self.name
            )));
        }
        if hex_decode(&self.schema_digest).is_err() {
            return Err(OpenError::Invalid(format!(
                "extension {}.{} schema_digest is not valid hex",
                self.namespace, self.name
            )));
        }
        if self.namespace == "std"
            && matches!(
                self.name.as_str(),
                "constraint" | "control_gate" | "constraint_compile" | "constraint_prepare"
            )
        {
            let canonical = STD_EXTENSIONS.iter().find(|d| d.name == self.name).unwrap();
            if self.scope
                != (if canonical.scope == "aux" {
                    ExtensionScope::Aux
                } else {
                    ExtensionScope::Generation
                })
                || self.direction != ExtensionDirection::NodeToEngine
                || self.cardinality != ExtensionCardinality::Singleton
                || !self.required
                || self.control_mutating
                || self.control_fd_arity != (0, 0)
                || self.schema_digest != canonical.digest
                || self.max_bytes != canonical.max_bytes
            {
                return Err(OpenError::Invalid(format!(
                    "invalid std.{} binding",
                    self.name
                )));
            }
        }
        if self.control_fd_arity.0 > CTRL_MAX_FDS || self.control_fd_arity.1 > CTRL_MAX_FDS {
            return Err(OpenError::Invalid(
                "extension control_fd_arity exceeds CTRL_MAX_FDS".into(),
            ));
        }
        Ok(())
    }
}

/// Session-scoped dense nonzero `schema_id` assigned by `Select`.
/// Must NEVER appear in durable storage or cluster Link messages.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtensionBinding {
    pub schema_id: u16,
    pub descriptor: ExtensionDescriptor,
}

/// Per-rank device memory inventory reported in `Offer::memory`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RankMemoryOffer {
    pub rank: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_uuid: Option<[u8; 16]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_ordinal: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numa: Option<u16>,
    pub alloc_granularity: u64,
    pub supports_gpudirect: bool,
    pub handle_kinds: Vec<RegionHandleKind>,
    /// Current free bytes measured after synchronized persistent initialization.
    pub free_bytes: u64,
    /// Upper bound on additional live bytes at any instant through Prepare and serving.
    pub post_attach_live_peak_bytes: u64,
    /// Already resident model weights (diagnostic).
    pub resident_weights_bytes: u64,
    /// Already resident persistent workspaces (diagnostic).
    pub resident_workspace_bytes: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryOffer {
    pub ranks: Vec<RankMemoryOffer>,
    pub host_free_bytes: Option<u64>,
    pub pinned_free_bytes: Option<u64>,
}

/// Backing handle metadata accompanying `BindRegion` / `ExportRegion`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RegionBacking {
    SharedHostMemfd {
        len: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        numa: Option<u16>,
    },
    CudaDevice {
        /// Hex-encoded `keel_cuda::IpcDesc` bytes.
        desc_hex: String,
        handle_kind: RegionHandleKind,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlaneSpan {
    pub va_offset: u64,
    pub base_len: u64,
    pub ext_len: u64,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentedRegionSpec {
    pub base_slots: u32,
    pub total_slots: u32,
    pub granularity: u64,
    pub ext_initially_mapped: bool,
    pub planes: Vec<PlaneSpan>,
    pub base_alloc_len: u64,
    pub ext_alloc_len: u64,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KvExtentMap {
    pub region_id: u32,
    pub region_gen: u32,
    pub rank: u32,
    pub mapping_gen: u64,
    #[serde(default)]
    pub plane_index: u32,
    pub ext_alloc_len: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvExtentReply {
    pub ok: bool,
    pub region_id: u32,
    pub rank: u32,
    pub mapping_gen: u64,
    #[serde(default)]
    pub plane_index: u32,
    pub active_slots: u32,
    pub ext_mapped: bool,
}
/// Shared region descriptor for `BindRegion` and `ExportRegion`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegionBinding {
    pub region_id: RegionId,
    pub region_gen: u32,
    pub allocation_id: u64,
    pub view_id: u64,
    pub rank: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_uuid: Option<[u8; 16]>,
    pub kind: KindId,
    pub coverage: Coverage,
    #[serde(default)]
    pub storage: CacheStorage,
    pub part_ids: Vec<String>,
    pub dtype: String,
    pub packing: String,
    pub slot_count: u32,
    pub backing_extent: u64,
    pub offset: u64,
    pub placements: Vec<PartPlacement>,
    pub access: AccessRights,
    pub alignment: u64,
    pub handle_kind: RegionHandleKind,
    pub backing: RegionBacking,
    #[serde(default)]
    pub sharding: ShardingSpec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub segmented: Option<SegmentedRegionSpec>,
}
impl RegionBinding {
    pub fn expected_fd_count(&self) -> u16 {
        match &self.segmented {
            Some(s) => u16::try_from(s.planes.len())
                .unwrap_or(u16::MAX)
                .saturating_mul(if s.ext_initially_mapped { 2 } else { 1 }),
            None => self.handle_kind.expected_fd_count(),
        }
    }
    /// Validate checked last-byte bounds, alignment, handle kind, and non-overlapping internal parts.
    pub fn validate(&self) -> Result<(), OpenError> {
        if let Some(s) = &self.segmented {
            let invalid = || OpenError::Invalid("invalid segmented region".into());
            if self.handle_kind == RegionHandleKind::CudaLegacyIpc
                || self.offset != 0
                || s.base_slots == 0
                || s.base_slots >= s.total_slots
                || s.total_slots != self.slot_count
                || !s.granularity.is_power_of_two()
                || !self.backing_extent.is_multiple_of(s.granularity)
                || self.storage != CacheStorage::Fixed
                || s.planes.is_empty()
                || self.expected_fd_count() > CTRL_MAX_FDS
            {
                return Err(invalid());
            }
            let (mut base, mut ext, mut end) = (0u64, 0u64, 0u64);
            let mut planes = s.planes.iter().collect::<Vec<_>>();
            planes.sort_by_key(|p| p.va_offset);
            for p in planes {
                if p.va_offset < end
                    || p.base_len == 0
                    || p.ext_len == 0
                    || ![p.va_offset, p.base_len, p.ext_len]
                        .iter()
                        .all(|n| n.is_multiple_of(s.granularity))
                {
                    return Err(invalid());
                }
                base = base.checked_add(p.base_len).ok_or_else(invalid)?;
                ext = ext.checked_add(p.ext_len).ok_or_else(invalid)?;
                end = p
                    .va_offset
                    .checked_add(p.base_len)
                    .and_then(|v| v.checked_add(p.ext_len))
                    .ok_or_else(invalid)?;
            }
            if end > self.backing_extent
                || (base, ext) != (s.base_alloc_len, s.ext_alloc_len)
                || !self.placements.iter().all(|part| {
                    s.planes.iter().any(|p| {
                        part.base >= p.va_offset
                            && (part.base - p.va_offset)
                                .checked_add(part.len)
                                .is_some_and(|n| n <= part.stride)
                            && part.stride.checked_mul(s.base_slots.into()) == Some(p.base_len)
                            && part
                                .stride
                                .checked_mul((s.total_slots - s.base_slots).into())
                                == Some(p.ext_len)
                    })
                })
            {
                return Err(invalid());
            }
        }
        if self.region_gen == 0 {
            return Err(OpenError::Invalid(
                "RegionBinding region_gen must be non-zero".into(),
            ));
        }
        if self.backing_extent == 0 {
            return Err(OpenError::Invalid(
                "RegionBinding backing_extent must be non-zero".into(),
            ));
        }
        if !self.alignment.is_power_of_two() {
            return Err(OpenError::Invalid(
                "RegionBinding alignment must be a power of two".into(),
            ));
        }
        if !self.access.is_valid() {
            return Err(OpenError::Invalid(
                "RegionBinding access rights must grant read and/or write".into(),
            ));
        }
        if self.placements.is_empty() || self.part_ids.len() != self.placements.len() {
            return Err(OpenError::Invalid(
                "RegionBinding requires matching non-empty part_ids and placements".into(),
            ));
        }
        if self.offset > self.backing_extent {
            return Err(OpenError::Invalid(
                "RegionBinding offset exceeds backing_extent".into(),
            ));
        }
        match (&self.handle_kind, &self.backing) {
            (RegionHandleKind::SharedHostMemfd, RegionBacking::SharedHostMemfd { len, .. }) => {
                if *len < self.backing_extent {
                    return Err(OpenError::Invalid(
                        "SharedHostMemfd len smaller than backing_extent".into(),
                    ));
                }
            }
            (
                RegionHandleKind::CudaVmmFd | RegionHandleKind::CudaLegacyIpc,
                RegionBacking::CudaDevice { handle_kind, .. },
            ) if *handle_kind == self.handle_kind => {}
            _ => {
                return Err(OpenError::Invalid(
                    "RegionBinding handle_kind mismatches backing".into(),
                ));
            }
        }
        self.sharding.validate()?;

        let mut spans = Vec::with_capacity(self.placements.len());
        for (idx, p) in self.placements.iter().enumerate() {
            if p.len == 0 {
                return Err(OpenError::Invalid(format!(
                    "RegionBinding placement[{idx}] has zero length"
                )));
            }
            if !p.base.is_multiple_of(self.alignment) {
                return Err(OpenError::Invalid(format!(
                    "RegionBinding placement[{idx}] base not aligned to {}",
                    self.alignment
                )));
            }
            if self.slot_count > 1 && p.stride < p.len {
                return Err(OpenError::Invalid(format!(
                    "RegionBinding placement[{idx}] stride {} < len {}",
                    p.stride, p.len
                )));
            }
            if self.slot_count > 0 {
                let first_start = self
                    .offset
                    .checked_add(p.base)
                    .ok_or_else(|| OpenError::Invalid("placement base overflow".into()))?;
                let span_stride = u64::from(self.slot_count - 1)
                    .checked_mul(p.stride)
                    .ok_or_else(|| OpenError::Invalid("placement stride overflow".into()))?;
                let last_start = first_start
                    .checked_add(span_stride)
                    .ok_or_else(|| OpenError::Invalid("placement last_start overflow".into()))?;
                let last_end = last_start
                    .checked_add(p.len)
                    .ok_or_else(|| OpenError::Invalid("placement last_end overflow".into()))?;
                if last_end > self.backing_extent {
                    return Err(OpenError::Invalid(format!(
                        "RegionBinding placement[{idx}] last byte {last_end} exceeds backing_extent {}",
                        self.backing_extent
                    )));
                }
                spans.push((first_start, last_end, p.stride, p.len));
            }
        }

        // Check internal non-overlapping part ranges (especially for slot-major interleaved vs layer-major).
        for i in 0..spans.len() {
            for j in (i + 1)..spans.len() {
                if placement_ranges_overlap(
                    self.slot_count,
                    spans[i].0,
                    spans[i].2,
                    spans[i].3,
                    spans[j].0,
                    spans[j].2,
                    spans[j].3,
                ) {
                    return Err(OpenError::Invalid(format!(
                        "RegionBinding placements[{i}] and placements[{j}] overlap"
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn bounding_interval(&self) -> Option<(u64, u64)> {
        if self.slot_count == 0 || self.placements.is_empty() {
            return None;
        }
        let mut min_start = u64::MAX;
        let mut max_end = 0u64;
        for p in &self.placements {
            let start = self.offset.checked_add(p.base)?;
            let end = start
                .checked_add(u64::from(self.slot_count - 1).checked_mul(p.stride)?)?
                .checked_add(p.len)?;
            min_start = min_start.min(start);
            max_end = max_end.max(end);
        }
        Some((min_start, max_end))
    }
}

fn placement_ranges_overlap(
    slots: u32,
    start_a: u64,
    stride_a: u64,
    len_a: u64,
    start_b: u64,
    stride_b: u64,
    len_b: u64,
) -> bool {
    if slots == 0 {
        return false;
    }
    let end_a = start_a + u64::from(slots - 1) * stride_a + len_a;
    let end_b = start_b + u64::from(slots - 1) * stride_b + len_b;
    if end_a <= start_b || end_b <= start_a {
        return false;
    }
    // For equal strides the relative offsets repeat. Compare the later
    // plane's first slot with the two nearest starts in the earlier plane.
    if stride_a == stride_b && stride_a > 0 {
        let (early, late) = if start_a <= start_b {
            (len_a, len_b)
        } else {
            (len_b, len_a)
        };
        let distance = start_a.abs_diff(start_b);
        let slot = distance / stride_a;
        let offset = distance % stride_a;
        return (slot < u64::from(slots) && offset < early)
            || (slot < u64::from(slots - 1) && stride_a - offset < late);
    }
    // General fallback: bounding intervals overlap.
    true
}

/// Match exactly the declared (kind, rank) pairs before activation or reattachment.
/// A rank participating in execution may have no persistent state at all.
pub fn validate_state_bindings<'a>(
    kinds: &[KvKindSpec],
    bindings: impl IntoIterator<Item = &'a RegionBinding>,
) -> Result<(), OpenError> {
    let mut expected: BTreeMap<_, _> = kinds
        .iter()
        .flat_map(|k| k.ranks.iter().map(move |r| ((k.id, r.rank), (k, r))))
        .collect();
    for b in bindings {
        let Some((kind, rank)) = expected.remove(&(b.kind, b.rank)) else {
            return Err(OpenError::Invalid(format!(
                "duplicate or undeclared binding for {:?} rank {}",
                b.kind, b.rank
            )));
        };
        // Placement may change strides, but a binding cannot reinterpret
        // a stage's semantic parts, sharding or backing ownership.
        let schema = &kind.schema;
        if b.gpu_uuid != rank.gpu_uuid
            || b.coverage != kind.coverage
            || b.storage != schema.storage
            || b.alignment != schema.align
            || b.sharding != schema.sharding()
            || b.dtype != rank.dtype
            || b.packing != rank.packing
            || (!rank.part_ids.is_empty() && b.part_ids != rank.part_ids)
            || (b.storage == CacheStorage::Fixed
                && !b
                    .placements
                    .iter()
                    .map(|p| p.len)
                    .eq(rank.parts.iter().map(|p| p.len)))
        {
            return Err(OpenError::Invalid(format!(
                "binding disagrees with the offered layout for {:?} rank {}",
                b.kind, b.rank
            )));
        }
    }
    if let Some(((kind, rank), _)) = expected.first_key_value() {
        return Err(OpenError::Invalid(format!(
            "missing binding for {kind:?} rank {rank}"
        )));
    }
    Ok(())
}

/// Rejects any overlapping writable views sharing the same `(allocation_id, rank)`.
pub fn validate_non_overlapping_views(bindings: &[RegionBinding]) -> Result<(), OpenError> {
    let mut by_alloc: BTreeMap<(u64, u32), Vec<&RegionBinding>> = BTreeMap::new();
    for b in bindings {
        b.validate()?;
        by_alloc
            .entry((b.allocation_id, b.rank))
            .or_default()
            .push(b);
    }
    for ((alloc_id, rank), group) in by_alloc {
        for i in 0..group.len() {
            for j in (i + 1)..group.len() {
                let a = group[i];
                let b = group[j];
                if !a.access.write && !b.access.write {
                    continue;
                }
                let (Some((as0, ae0)), Some((bs0, be0))) =
                    (a.bounding_interval(), b.bounding_interval())
                else {
                    continue;
                };
                if as0 < be0 && bs0 < ae0 {
                    return Err(OpenError::Invalid(format!(
                        "overlapping writable views {} and {} on allocation {alloc_id} rank {rank}",
                        a.view_id, b.view_id
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Deterministic SHA-256 binding digest over a sorted set of `RegionBinding`s.
pub fn compute_binding_digest(bindings: &[RegionBinding]) -> String {
    let mut sorted = bindings.to_vec();
    sorted.sort_by_key(|b| (b.region_id, b.region_gen, b.rank, b.kind));
    let json = serde_json::to_vec(&sorted).expect("RegionBinding serializes to JSON");
    sha256_hex(&json)
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourcesSpec {
    pub strict_graph_capture: bool,
    #[serde(default)]
    pub allow_eager_fallback_shapes: Vec<StepShape>,
    pub requires_kv_preservation: bool,
    pub reserved_private_peak_bytes: u64,
}

/// Complete legal combination validator per `docs/architecture/engine-contract.md`:
/// - `Request + Private + Internal` (movement = `None`)
/// - `Request + Leased + Internal` (movement = `NativeConnector`)
/// - `Request + Leased + EngineExport` (movement = `Fabric`)
/// - `Step + Managed + NodeAllocation` (movement = `None` or `Fabric`)
/// - `Step + Managed + EngineExport` (movement = `None` or `Fabric`)
///
/// All other combinations are rejected.
pub fn validate_legal_combination(
    owner: SchedulerOwner,
    cache: CacheAuthority,
    backing: BackingOwnership,
    movement: &MovementKind,
) -> Result<(), OpenError> {
    let ok = match (owner, cache, backing) {
        (SchedulerOwner::Request, CacheAuthority::Private, BackingOwnership::Internal) => {
            matches!(movement, MovementKind::None)
        }
        (SchedulerOwner::Request, CacheAuthority::Leased, BackingOwnership::Internal) => {
            matches!(movement, MovementKind::NativeConnector { name } if !name.is_empty())
        }
        (SchedulerOwner::Request, CacheAuthority::Leased, BackingOwnership::EngineExport) => {
            matches!(movement, MovementKind::Fabric)
        }
        (
            SchedulerOwner::Step,
            CacheAuthority::Managed,
            BackingOwnership::NodeAllocation | BackingOwnership::EngineExport,
        ) => matches!(movement, MovementKind::None | MovementKind::Fabric),
        _ => false,
    };
    if !ok {
        return Err(OpenError::Unsupported(format!(
            "illegal engine contract combination: execution={owner:?}, cache={cache:?}, backing={backing:?}, movement={movement:?}"
        )));
    }
    Ok(())
}

/// Immutable record 1: what the engine can implement (returned from `Hello`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Offer {
    pub protocol_version: u32,
    pub session_id: SessionId,
    pub core_schema_digest: String,
    pub identity: ModelIdentity,
    pub limits: LocalLimits,
    pub execution_options: Vec<ExecutionSpec>,
    pub roles: Vec<ExecutionRole>,
    pub cache_options: Vec<CacheSpec>,
    pub backing_options: Vec<BackingSpec>,
    pub movement_options: Vec<MovementSpec>,
    pub generation: GenerationCapabilities,
    pub aux: AuxCapabilities,
    #[serde(default)]
    pub extensions: Vec<ExtensionDescriptor>,
    pub memory: MemoryOffer,
    #[serde(default)]
    pub kv_kinds: Vec<KvKindSpec>,
}

impl Offer {
    pub fn validate(&self, expected_session_id: SessionId) -> Result<(), OpenError> {
        if self.protocol_version != PROTOCOL_VERSION {
            return Err(OpenError::Unsupported(format!(
                "engine protocol_version {} != {PROTOCOL_VERSION}",
                self.protocol_version
            )));
        }
        if self.session_id != expected_session_id {
            return Err(OpenError::Invalid(
                "Offer session_id does not match Hello nonce".into(),
            ));
        }
        if self.core_schema_digest != CORE_SCHEMA_DIGEST {
            return Err(OpenError::SchemaMismatch {
                expected: CORE_SCHEMA_DIGEST.to_owned(),
                actual: self.core_schema_digest.clone(),
            });
        }
        if self.identity.vocab_size == 0 || self.identity.world_size == 0 {
            return Err(OpenError::Invalid(
                "Offer identity vocab_size and world_size must be non-zero".into(),
            ));
        }
        if self.execution_options.is_empty() || self.roles.is_empty() {
            return Err(OpenError::Invalid(
                "Offer must declare at least one execution option and role".into(),
            ));
        }
        // Size from the received inventory, never an untrusted world size.
        let mut devices = vec![None; self.memory.ranks.len()];
        if (!self.kv_kinds.is_empty() || !devices.is_empty())
            && devices.len() != self.identity.world_size as usize
        {
            return Err(OpenError::Invalid("partial rank memory inventory".into()));
        }
        for m in &self.memory.ranks {
            if devices
                .get_mut(m.rank as usize)
                .is_none_or(|slot| slot.replace(m.gpu_uuid).is_some())
            {
                return Err(OpenError::Invalid(format!(
                    "duplicate or invalid inventory rank {}",
                    m.rank
                )));
            }
        }
        for (idx, kind) in self.kv_kinds.iter().enumerate() {
            if usize::from(kind.id.0) != idx {
                return Err(OpenError::Invalid(format!(
                    "Offer kv_kinds must have dense KindId (got {:?} at {idx})",
                    kind.id
                )));
            }
            kind.validate()?;
            for r in &kind.ranks {
                if devices.get(r.rank as usize) != Some(&Some(r.gpu_uuid)) {
                    return Err(OpenError::Invalid(format!(
                        "KV kind {} rank {} disagrees with memory inventory",
                        kind.name, r.rank
                    )));
                }
            }
        }
        let mut candidates = std::collections::HashSet::new();
        for ext in &self.extensions {
            ext.validate()?;
            if !candidates.insert(ext.candidate_key()) {
                return Err(OpenError::Invalid("duplicate offer candidate".into()));
            }
        }
        self.generation.validate_controls(&self.extensions)
    }
}

/// Immutable record 2: one selected configuration frozen by `Select`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Plan {
    pub identity: ModelIdentity,
    pub execution: ExecutionSpec,
    pub roles: Vec<ExecutionRole>,
    pub cache: CacheSpec,
    pub backing: BackingSpec,
    pub movement: MovementSpec,
    pub generation: GenerationCapabilities,
    pub aux: AuxCapabilities,
    pub limits: LocalLimits,
    #[serde(default)]
    pub extensions: Vec<ExtensionDescriptor>,
    pub resources: ResourcesSpec,
}

pub fn limits_within(a: LocalLimits, b: LocalLimits) -> bool {
    a.max_context_tokens <= b.max_context_tokens
        && a.max_prompt_tokens <= b.max_prompt_tokens
        && a.max_active_requests <= b.max_active_requests
        && a.max_unretired_tickets <= b.max_unretired_tickets
        && a.max_aux_tasks <= b.max_aux_tasks
        && a.max_transfer_grants <= b.max_transfer_grants
        && a.max_unconsumed_tokens <= b.max_unconsumed_tokens
        && a.max_unconsumed_bytes <= b.max_unconsumed_bytes
}

impl Plan {
    pub(crate) fn host_verify_limit(&self) -> Option<u16> {
        let ExecutionSpec::Step(StepExecutionSpec {
            speculation: SpeculationSupport::SplitDraftVerify { max_width, .. },
            max_host_verify_width,
            ..
        }) = &self.execution
        else {
            return None;
        };
        self.extensions
            .contains(&crate::ext::host_verify_descriptor())
            .then_some(max_host_verify_width.unwrap_or(*max_width))
    }

    pub fn validate(&self, offer: &Offer) -> Result<(), OpenError> {
        validate_legal_combination(
            self.execution.owner(),
            self.cache.authority,
            self.backing.ownership,
            &self.movement.kind,
        )?;
        let offered: std::collections::HashSet<_> = offer.extensions.iter().collect();
        if self.identity != offer.identity
            || !offer.execution_options.contains(&self.execution)
            || !offer.cache_options.contains(&self.cache)
            || !offer.backing_options.contains(&self.backing)
            || !offer.movement_options.contains(&self.movement)
            || self.generation != offer.generation
            || self.aux != offer.aux
            || self.extensions.iter().any(|x| !offered.contains(x))
        {
            return Err(OpenError::Invalid("unoffered plan fields".into()));
        }
        if self.limits.max_active_requests == 0
            || self.limits.max_unconsumed_tokens == 0
            || self.limits.max_unconsumed_bytes == 0
            || matches!(self.execution, ExecutionSpec::Step(_))
                && self.limits.max_unretired_tickets == 0
        {
            return Err(OpenError::Invalid("zero admission limit".into()));
        }
        if !limits_within(self.limits, offer.limits) {
            return Err(OpenError::Invalid("limits exceed offer".into()));
        }
        if let ExecutionSpec::Request(x) = &self.execution
            && (x.max_active == 0 || x.max_delta_tokens == 0)
        {
            return Err(OpenError::Invalid("zero request capacity".into()));
        }
        if let ExecutionSpec::Step(x) = &self.execution {
            x.scheduling.validate()?;
            if let Some(limit) = x.max_host_verify_width
                && (!matches!(x.speculation, SpeculationSupport::SplitDraftVerify { max_width, .. }
                    if max_width > 0 && limit >= max_width)
                    || limit == u16::MAX
                    || !x.modes.contains(&ExecMode::SpecVerify)
                    || self.host_verify_limit().is_none())
            {
                return Err(OpenError::Invalid("invalid host Verify capability".into()));
            }
        }
        if let ExecutionSpec::Step(x) = &self.execution
            && (self.resources.strict_graph_capture && x.shapes.is_empty()
                || x.shapes.iter().any(|s| {
                    !x.modes.contains(&s.mode)
                        || s.token_rows == 0
                        || s.member_count == 0
                        || s.token_rows > x.max_rows
                        || s.member_count > x.max_members
                }))
        {
            return Err(OpenError::Invalid("invalid shape tuple".into()));
        }
        if self.roles.is_empty() {
            return Err(OpenError::Invalid(
                "Plan must select at least one execution role".into(),
            ));
        }
        for role in &self.roles {
            if !offer.roles.contains(role) {
                return Err(OpenError::Unsupported(format!(
                    "Plan role {role:?} not offered by engine"
                )));
            }
        }
        if self.cache.authority == CacheAuthority::Managed {
            if offer.kv_kinds.is_empty() {
                return Err(OpenError::Invalid(
                    "Managed step engine must declare complete KV geometry".into(),
                ));
            }
            if let ExecutionSpec::Step(ref step) = self.execution
                && (step.page_tokens == 0
                    || step.modes.is_empty()
                    || step.max_members == 0
                    || step.max_rows == 0
                    || step.max_tickets == 0)
            {
                return Err(OpenError::Invalid(
                    "Step execution plan requires non-zero modes, page_tokens, members, rows, tickets"
                        .into(),
                ));
            }
        }
        if self.resources.requires_kv_preservation
            && !(self.cache.authority == CacheAuthority::Managed
                && self.backing.ownership == BackingOwnership::NodeAllocation)
        {
            return Err(OpenError::Unsupported(
                "KV preservation / reattach is only legal for Managed + NodeAllocation".into(),
            ));
        }
        self.generation.validate_controls(&self.extensions)?;
        crate::ExtensionRegistry::assign(&self.extensions)?;
        Ok(())
    }
}

/// Reply to `Select(plan_id, plan)`: freezes per-direction limits and dense nonzero extension IDs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Selected {
    pub plan_id: u64,
    pub effective_limits: LocalLimits,
    pub extension_table: Vec<ExtensionBinding>,
}

impl Selected {
    pub fn validate(
        &self,
        plan_id: u64,
        plan: &Plan,
    ) -> Result<crate::ExtensionRegistry, OpenError> {
        if plan_id == 0
            || self.plan_id != plan_id
            || self.effective_limits != plan.limits
            || self.extension_table != crate::ExtensionRegistry::assign(&plan.extensions)?
        {
            return Err(OpenError::Invalid(
                "Selected receipt differs from Plan".into(),
            ));
        }
        crate::ExtensionRegistry::from_bindings(&self.extension_table)
    }
}

/// Typed router registration projection built from accepted `Ready` (NO JSON capabilities round-trip!).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Registration {
    pub identity: ModelIdentity,
    pub execution: ExecutionSpec,
    pub roles: Vec<ExecutionRole>,
    pub cache: CacheSpec,
    pub backing: BackingOwnership,
    pub movement: MovementSpec,
    pub generation: GenerationCapabilities,
    pub aux: AuxCapabilities,
    pub limits: LocalLimits,
    #[serde(default)]
    pub kv_kinds: Vec<KvKindSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub captured_shapes: Option<Vec<StepShape>>,
}

/// Immutable record 3: attested readiness returned by `Activate(plan_id)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ready {
    pub plan_id: u64,
    pub session_id: SessionId,
    pub registration: Registration,
}

// ---------------------------------------------------------------------------
// Control Plane Requests & Replies
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuxBufferAttach {
    pub buffer_id: BufferId,
    pub generation: u32,
    pub purpose: BufferPurpose,
    pub byte_len: u64,
    pub access: AccessRights,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum ControlRequest {
    Hello {
        protocol_version: u32,
        session_id: SessionId,
        core_schema_digest: String,
        node_name: String,
        build_id: String,
        limits: LocalLimits,
    },
    Select {
        plan_id: u64,
        plan: Box<Plan>,
    },
    AttachRing {
        plan_id: u64,
        cmd_capacity: u64,
        evt_capacity: u64,
    },
    BindRegion(Box<RegionBinding>),
    ExportRegion {
        region_id: RegionId,
        region_gen: u32,
        rank: u32,
        kind: KindId,
    },
    UnbindRegion {
        region_id: RegionId,
        region_gen: u32,
    },
    AttachBuffer(AuxBufferAttach),
    DetachBuffer {
        buffer_id: BufferId,
        generation: u32,
    },
    Prepare {
        plan_id: u64,
        purpose: PreparePurpose,
        binding_digest: String,
    },
    Activate {
        plan_id: u64,
    },
    Health,
    Shutdown {
        drain: bool,
    },
    ExtCall {
        schema_id: u16,
        #[serde(default)]
        mutating: bool,
        #[serde(default)]
        params: Value,
    },
}

impl ControlRequest {
    /// Read-only probes (`Health` and non-mutating `ExtCall`) may correlate independently
    /// of serialized state-transition/mapping mutations.
    pub fn is_read_only_probe(&self) -> bool {
        matches!(
            self,
            Self::Health
                | Self::ExtCall {
                    mutating: false,
                    ..
                }
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ControlReply {
    Offer(Box<Offer>),
    Selected(Selected),
    RingAttached {
        plan_id: u64,
    },
    RegionBound {
        region_id: RegionId,
        region_gen: u32,
    },
    RegionExported {
        binding: Box<RegionBinding>,
    },
    RegionUnbound {
        region_id: RegionId,
        region_gen: u32,
    },
    BufferAttached {
        buffer_id: BufferId,
        generation: u32,
    },
    BufferDetached {
        buffer_id: BufferId,
        generation: u32,
    },
    Prepared(Box<Prepared>),
    Ready(Box<Ready>),
    HealthOk {
        ready: bool,
        session_state: SessionState,
        #[serde(default)]
        detail: String,
    },
    ShutdownAck,
    ExtReply {
        schema_id: u16,
        #[serde(default)]
        result: Value,
    },
    Error(Box<StructuredFailure>),
}

// ---------------------------------------------------------------------------
// Data Plane Types (All 16 Ring Message Families)
// ---------------------------------------------------------------------------

/// Byte-arena span entry (`len == 0` writable, `len > 0` sealed immutable bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpanEntry {
    pub offset: u64,
    pub capacity: u64,
    pub len: u64,
}

impl SpanEntry {
    pub fn valid(&self) -> bool {
        self.capacity > 0
            && self.len <= self.capacity
            && self.offset.checked_add(self.capacity).is_some()
    }
}

/// Snapshot reference in `Restore` and `Continuation`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotRef {
    pub kind: KindId,
    pub storage_mode: StorageMode,
    pub flags: u8,
    pub region_id: u32,
    pub region_gen: u32,
    /// Fixed slot index when `FixedPages`, or arena byte offset when `ByteArenaSpans`.
    pub offset: u64,
    /// Zero when `FixedPages`, strictly positive readable bytes when `ByteArenaSpans`.
    pub byte_len: u64,
}

impl SnapshotRef {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.region_gen == 0 {
            return Err("SnapshotRef region_gen must be non-zero");
        }
        match self.storage_mode {
            StorageMode::FixedPages => {
                if self.byte_len != 0 || self.offset > u64::from(u32::MAX) {
                    return Err("FixedPages SnapshotRef requires byte_len == 0 and u32 slot index");
                }
            }
            StorageMode::ByteArenaSpans => {
                if self.byte_len == 0 || self.offset.checked_add(self.byte_len).is_none() {
                    return Err(
                        "ByteArenaSpans SnapshotRef requires positive non-overflowing span",
                    );
                }
            }
        }
        Ok(())
    }
}

/// Destination target in `SlotOp::Save`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SaveTarget {
    pub kind: KindId,
    pub storage_mode: StorageMode,
    pub flags: u8,
    pub region_id: u32,
    pub region_gen: u32,
    /// Fixed slot index when `FixedPages`, or arena byte offset when `ByteArenaSpans`.
    pub offset: u64,
    /// Zero when `FixedPages`, strictly positive writable capacity when `ByteArenaSpans`.
    pub capacity: u64,
}

impl SaveTarget {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.region_gen == 0 {
            return Err("SaveTarget region_gen must be non-zero");
        }
        match self.storage_mode {
            StorageMode::FixedPages => {
                if self.capacity != 0 || self.offset > u64::from(u32::MAX) {
                    return Err("FixedPages SaveTarget requires capacity == 0 and u32 slot index");
                }
            }
            StorageMode::ByteArenaSpans => {
                if self.capacity == 0 || self.offset.checked_add(self.capacity).is_none() {
                    return Err(
                        "ByteArenaSpans SaveTarget requires positive non-overflowing capacity",
                    );
                }
            }
        }
        Ok(())
    }
}

/// Fixed page indices or byte-arena spans inside `SlotOp::MapPages`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PageMapEntries {
    FixedPages(Vec<u32>),
    ByteArenaSpans(Vec<SpanEntry>),
}

/// Five canonical slot state transitions in `StepSubmit`.
#[derive(Debug, Clone, PartialEq)]
pub enum SlotOp {
    Acquire {
        slot_ref: SlotRef,
        stream_id: StreamId,
        attempt: AttemptId,
        role: ExecutionRole,
        flags: u8,
        spec: GenerationSpec,
    },
    MapPages {
        slot_ref: SlotRef,
        kind: KindId,
        region_id: RegionId,
        region_gen: u32,
        first_page: u32,
        access: AccessRights,
        entries: PageMapEntries,
    },
    Restore {
        slot_ref: SlotRef,
        prompt_len: u64,
        cursor_c: u64,
        protected_r: u64,
        generated_g: u32,
        original_budget: u32,
        rng_seed: u64,
        rng_state: u64,
        pending_token: Option<u32>,
        pending_logprob: Option<f32>,
        drop_stale_mappings: bool,
        handoff: bool,
        snapshots: Vec<SnapshotRef>,
        history_tokens: Vec<u32>,
        ext: Vec<u8>,
    },
    Save {
        slot_ref: SlotRef,
        position: u64,
        handoff: bool,
        targets: Vec<SaveTarget>,
        ext: Vec<u8>,
    },
    Release {
        slot_ref: SlotRef,
        flags: u32,
    },
}

impl SlotOp {
    pub fn slot_ref(&self) -> SlotRef {
        match self {
            Self::Acquire { slot_ref, .. }
            | Self::MapPages { slot_ref, .. }
            | Self::Restore { slot_ref, .. }
            | Self::Save { slot_ref, .. }
            | Self::Release { slot_ref, .. } => *slot_ref,
        }
    }
}

/// Chained predecessor descriptor on a `StepMember`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChainedInput {
    pub producer_slot_ref: SlotRef,
    pub producer_ticket: Ticket,
    pub result_kind: ChainResultKind,
}

/// Logical member descriptor inside `StepBatch`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepMember {
    pub slot_ref: SlotRef,
    pub action: StepAction,
    pub input_source: InputSource,
    pub chained: Option<ChainedInput>,
    pub spec_width: u16,
    pub max_output: u16,
    pub position: u64,
    pub protected_prefix_end: u64,
    pub flags: u32,
    pub tokens_offset: u32,
    pub tokens_len: u32,
    pub ext_offset: u32,
    pub ext_len: u32,
}

/// Step capability for an explicit target verify width.
pub const ADAPTIVE_VERIFY_VW_FEATURE: &str = "vendor.keel.adaptive_verify_vw";
/// Step marker for fused draft and verification within declared member limits.
pub const FUSED_SPEC_FAST_FEATURE: &str = "vendor.keel.fused_spec_fast";
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepBatch {
    pub shape: StepShape,
    pub physical_row_budget: u32,
    /// Verify rows per member including the anchor. None leaves selection to the engine.
    pub verify_width: Option<u16>,
    pub members: Vec<StepMember>,
    pub tokens: Vec<u32>,
    /// Length of step-level extension prefix `[0, step_ext_bytes)` within `ext`.
    pub step_ext_bytes: u32,
    /// Shared extension container holding `[0, step_ext_bytes)` plus disjoint exhaustive member slices.
    pub ext: Vec<u8>,
}

impl StepBatch {
    pub fn validate_width(&self, support: &SpeculationSupport) -> Result<(), &'static str> {
        self.validate_wire_width(Some(support))
    }

    /// Check the selected input source even when the engine chooses the row count.
    pub fn validate_selected_width(
        &self,
        support: &SpeculationSupport,
        host_limit: Option<u16>,
    ) -> Result<(), &'static str> {
        let (neural, uniform) = match support {
            SpeculationSupport::SplitDraftVerify {
                max_width,
                uniform_width,
            } => (*max_width, *uniform_width),
            SpeculationSupport::Fused { max_width } => (*max_width, true),
            SpeculationSupport::None => (0, true),
        };
        let width = self.shape.spec_width;
        let Some(host_limit) = host_limit.filter(|_| {
            self.shape.mode == ExecMode::SpecVerify
                && matches!(support, SpeculationSupport::SplitDraftVerify { .. })
        }) else {
            if width > neural
                || self.members.iter().any(|m| {
                    m.spec_width > neural
                        || (m.action == StepAction::Verify && m.input_source == InputSource::Tokens)
                })
            {
                return Err("speculation outside selected envelope");
            }
            return self.validate_width(support);
        };
        let mut has_host = false;
        let mut largest = 0;
        for m in &self.members {
            let host = m.input_source == InputSource::Tokens && m.chained.is_none();
            let limit = if host { host_limit } else { neural };
            if m.action != StepAction::Verify
                || m.spec_width == 0
                || m.spec_width > limit
                || (host
                    && (m.tokens_len != u32::from(m.spec_width) + 1
                        || m.tokens_offset as usize + m.tokens_len as usize > self.tokens.len()))
                || (!host && (m.input_source != InputSource::Chained || m.chained.is_none()))
                || (self.verify_width.is_none() && m.spec_width != width)
            {
                return Err("invalid Verify source or width");
            }
            has_host |= host;
            largest = largest.max(m.spec_width);
        }
        if largest != width
            || (uniform && !has_host && self.members.iter().any(|m| m.spec_width != width))
        {
            return Err("invalid Verify shape");
        }
        self.validate_wire_width(None)
    }

    pub(crate) fn validate_wire_width(
        &self,
        support: Option<&SpeculationSupport>,
    ) -> Result<(), &'static str> {
        if self.shape.mode == ExecMode::SpecVerify {
            // An explicit target can shorten verification, but every input includes
            // its anchor and the entire proposal span.
            let rows: u64 = self
                .members
                .iter()
                .map(|m| u64::from(m.spec_width) + 1)
                .sum();
            if rows > u64::from(self.shape.token_rows)
                || self.shape.token_rows > self.physical_row_budget
            {
                return Err("Verify rows outside shape or physical row budget");
            }
        }
        if let Some(width) = self.verify_width {
            let (max_width, uniform_width) = match support {
                Some(SpeculationSupport::SplitDraftVerify {
                    max_width,
                    uniform_width,
                }) => (*max_width, *uniform_width),
                Some(_) => return Err("explicit verify width requires split speculation"),
                None => (u16::MAX, false),
            };
            if self.shape.mode != ExecMode::SpecVerify
                || width < 2
                || self.shape.spec_width > max_width
                || width - 1 > self.shape.spec_width
                || self.members.iter().any(|m| {
                    m.action != StepAction::Verify
                        || m.spec_width < width - 1
                        || m.spec_width > self.shape.spec_width
                        || (uniform_width && m.spec_width != self.shape.spec_width)
                })
            {
                return Err("verify width outside selected speculation envelope");
            }
        }
        Ok(())
    }
}

/// Tag 1 (Node -> Engine): `StepSubmit(ticket, ops, step?)`.
#[derive(Debug, Clone, PartialEq)]
pub struct StepSubmit {
    pub ticket: Ticket,
    pub ops: Vec<SlotOp>,
    pub step: Option<StepBatch>,
    pub ext: Vec<u8>,
}

/// Per-operation status in `StepDone`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpStatus {
    pub op_index: u32,
    pub slot_ref: SlotRef,
    pub status: OpStatusKind,
    pub fault_code: u32,
}

/// Byte-arena or Save write receipt (preserves `f3d6616` write-receipt semantics with `SlotRef`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriteReceipt {
    pub op_index: u32,
    pub slot_ref: SlotRef,
    pub target_index: u32,
    pub kind: KindId,
    pub written_bytes: u64,
}

impl WriteReceipt {
    pub fn page(kind: KindId, slot_ref: SlotRef, logical_page: u32, written_bytes: u64) -> Self {
        Self {
            op_index: u32::MAX - u32::from(kind.0),
            slot_ref,
            target_index: logical_page,
            kind,
            written_bytes,
        }
    }

    pub fn page_kind(&self) -> Option<KindId> {
        u16::try_from(u32::MAX - self.op_index).ok().map(KindId)
    }
}

/// Per-token log-probability score entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoreEntry {
    pub chosen_logprob: f32,
    pub top_scores: Vec<(u32, f32)>,
}

impl ScoreEntry {
    pub fn validate(&self) -> Result<(), &'static str> {
        if !self.chosen_logprob.is_finite() {
            return Err("ScoreEntry chosen_logprob must be finite");
        }
        for &(_, lp) in &self.top_scores {
            if !lp.is_finite() {
                return Err("ScoreEntry top score must be finite");
            }
        }
        Ok(())
    }
}

/// Per-member result in `StepDone`.
#[derive(Debug, Clone, PartialEq)]
pub struct StepMemberResult {
    pub slot_ref: SlotRef,
    pub committed_pos: u64,
    pub accepted_proposals: u16,
    pub finish_reason: Option<FinishReason>,
    pub status: MemberStatus,
    pub fault_code: u32,
    pub tokens: Vec<u32>,
    pub scores: Vec<ScoreEntry>,
    pub ext: Vec<u8>,
}

/// Tag 2 (Engine -> Node): `StepDone(ticket, op_status, writes, results)`.
#[derive(Debug, Clone, PartialEq)]
pub struct StepDone {
    pub ticket: Ticket,
    pub flags: u32,
    pub op_statuses: Vec<OpStatus>,
    pub writes: Vec<WriteReceipt>,
    pub results: Vec<StepMemberResult>,
    pub ext: Vec<u8>,
}

/// Maps a member-relative token range to an artifact row range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactSpan {
    pub artifact_id: [u8; 16],
    pub token_offset: u32,
    pub token_len: u32,
    pub row_offset: u32,
    pub row_len: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenInput {
    Inline(Vec<u32>),
    Slice(BufferSlice),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransferReservation {
    pub transfer_id: TransferId,
    pub grant_id: u64,
    pub grant_gen: u32,
    pub flags: u32,
    pub handle: Vec<u8>,
}

/// Tag 3 (Node -> Engine): `RequestStart`.
#[derive(Debug, Clone, PartialEq)]
pub struct RequestStart {
    pub stream_id: StreamId,
    pub attempt: AttemptId,
    pub role: ExecutionRole,
    pub adapter_id: String,
    pub cache_scope: String,
    pub tokens: TokenInput,
    pub artifact_spans: Vec<ArtifactSpan>,
    pub spec: GenerationSpec,
    pub continuation: Option<Continuation>,
    pub transfer_reservation: Option<TransferReservation>,
    pub priority: i32,
    pub remaining_budget_ms: u64,
    pub initial_credit_tokens: u64,
    pub initial_credit_bytes: u64,
    pub ext: Vec<u8>,
}

/// Tag 4 (Engine -> Node): `RequestDecision`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestDecision {
    pub stream_id: StreamId,
    pub accepted: bool,
    pub failure: Option<StructuredFailure>,
    pub ext: Vec<u8>,
}

/// Tag 5 (Node -> Engine): `RequestCancel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequestCancel {
    pub stream_id: StreamId,
    pub reason: CancelReason,
}

/// Tag 6 (Engine -> Node): `RequestDelta`.
#[derive(Debug, Clone, PartialEq)]
pub struct RequestDelta {
    pub stream_id: StreamId,
    pub sequence: u64,
    pub prompt_progress: u64,
    pub first_index: u32,
    pub tokens: Vec<u32>,
    pub scores: Vec<ScoreEntry>,
    pub cached_tokens: Option<u32>,
    pub ext: Vec<u8>,
}

/// Tag 7 (Node -> Engine): `Credit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Credit {
    pub stream_id: StreamId,
    pub cumulative_tokens: u64,
    pub cumulative_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestUsage {
    pub prompt_tokens: u64,
    pub generated_tokens: u64,
    pub cached_tokens: Option<u64>,
    pub replayed_tokens: Option<u64>,
}

/// Tag 8 (Engine -> Node): `RequestEnd`.
#[derive(Debug, Clone, PartialEq)]
pub struct RequestEnd {
    pub stream_id: StreamId,
    pub next_sequence: u64,
    pub final_count: u32,
    pub outcome: RequestOutcome,
    pub usage: RequestUsage,
    pub failure: Option<StructuredFailure>,
    pub cut: Option<Continuation>,
    pub ext: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ArtifactKey {
    pub artifact_id: [u8; 16],
    pub content_digest: [u8; 32],
    pub scope_digest: [u8; 16],
    pub encoder_digest: [u8; 16],
}

/// Tag 9 (Node -> Engine): `AuxSubmit`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuxSubmit {
    pub ticket: Ticket,
    pub task_schema_id: u16,
    pub flags: u16,
    pub input_slices: Vec<BufferSlice>,
    pub output_grants: Vec<BufferSlice>,
    pub artifact_keys: Vec<ArtifactKey>,
    pub dependencies: Vec<Ticket>,
    pub metadata: Vec<u8>,
    pub ext: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AuxItemResult {
    pub flags: u8,
    pub artifact_id: [u8; 16],
    pub status: AuxItemStatus,
    pub fault_code: u32,
    pub valid_offset: u64,
    pub valid_bytes: u64,
}

/// Tag 10 (Engine -> Node): `AuxDone`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuxDone {
    pub ticket: Ticket,
    pub readers_released: bool,
    pub items: Vec<AuxItemResult>,
    pub ext: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransferRange {
    pub kind: KindId,
    pub part_id: u16,
    pub src_rank: u32,
    pub dst_rank: u32,
    pub src_region_gen: u32,
    pub dst_region_gen: u32,
    pub logical_start: u64,
    pub logical_len: u64,
    pub byte_offset: u64,
    pub byte_len: u64,
}

/// Tag 11 (Node -> Engine): `TransferCommand`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransferCommand {
    pub ticket: Ticket,
    pub transfer_id: TransferId,
    pub op: TransferOp,
    pub has_manifest: bool,
    pub src_grant_gen: u32,
    pub dst_grant_gen: u32,
    pub flags: u32,
    pub manifest_digest: [u8; 32],
    pub stream_id: StreamId,
    pub ranges: Vec<TransferRange>,
    pub opaque_handle: Vec<u8>,
    pub ext: Vec<u8>,
}

/// Tag 12 (Engine -> Node): `TransferResult`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransferResult {
    pub ticket: Ticket,
    pub transfer_id: TransferId,
    pub op: TransferOp,
    pub status: TransferStatus,
    pub grant_gen: u32,
    pub manifest_digest: [u8; 32],
    pub bytes_transferred: u64,
    pub opaque_handle: Vec<u8>,
    pub failure: Option<StructuredFailure>,
    pub ext: Vec<u8>,
}

/// Tag 13 (Node -> Engine): `CacheSync`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheSync {
    pub feed_incarnation: u64,
    pub after_sequence: u64,
    pub op: CacheSyncOp,
    pub scope: String,
    pub ext: Vec<u8>,
}

/// Tag 14 (Engine -> Node): `CacheEvent`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheEvent {
    pub feed_incarnation: u64,
    pub sequence: u64,
    pub kind: CacheEventKind,
    pub medium: CacheMedium,
    pub gap_reset: bool,
    pub group_id: u32,
    pub depth: u32,
    pub parent_key: Option<[u8; 32]>,
    pub scope: String,
    pub key_space: String,
    pub block_keys: Vec<[u8; 32]>,
    pub ext: Vec<u8>,
}

/// Tag 15 (Node -> Engine): `AuxCancel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AuxCancel {
    pub ticket: Ticket,
    pub reason: CancelReason,
}

/// Tag 16 (Engine -> Node): `Pressure`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PressureSample {
    pub incarnation: u64,
    pub sequence: u64,
    pub interval_ms: u32,
    pub active_requests: u32,
    pub queued_requests: u32,
    pub throttle_state: ThrottleState,
    pub queued_tokens: u64,
    pub active_tokens: u64,
    pub free_blocks: Option<u64>,
    pub free_bytes: Option<u64>,
    pub ext: Vec<u8>,
}

/// Unified enum of all 8 Node -> Engine ring commands (odd tags).
#[derive(Debug, Clone, PartialEq)]
#[expect(
    clippy::large_enum_variant,
    reason = "The public IPC API transfers owned records directly without a box per request or terminal"
)]
pub enum RingCommand {
    StepSubmit(StepSubmit),
    RequestStart(RequestStart),
    RequestCancel(RequestCancel),
    Credit(Credit),
    AuxSubmit(AuxSubmit),
    TransferCommand(TransferCommand),
    CacheSync(CacheSync),
    AuxCancel(AuxCancel),
}

impl RingCommand {
    pub fn tag(&self) -> u16 {
        match self {
            Self::StepSubmit(_) => ring_tags::STEP_SUBMIT,
            Self::RequestStart(_) => ring_tags::REQUEST_START,
            Self::RequestCancel(_) => ring_tags::REQUEST_CANCEL,
            Self::Credit(_) => ring_tags::CREDIT,
            Self::AuxSubmit(_) => ring_tags::AUX_SUBMIT,
            Self::TransferCommand(_) => ring_tags::TRANSFER_COMMAND,
            Self::CacheSync(_) => ring_tags::CACHE_SYNC,
            Self::AuxCancel(_) => ring_tags::AUX_CANCEL,
        }
    }
}

/// Unified enum of all 8 Engine -> Node ring events/results (even tags).
#[derive(Debug, Clone, PartialEq)]
#[expect(
    clippy::large_enum_variant,
    reason = "The public IPC API transfers owned records directly without a box per request or terminal"
)]
pub enum RingEvent {
    StepDone(StepDone),
    RequestDecision(RequestDecision),
    RequestDelta(RequestDelta),
    RequestEnd(RequestEnd),
    AuxDone(AuxDone),
    TransferResult(TransferResult),
    CacheEvent(CacheEvent),
    Pressure(PressureSample),
}

impl RingEvent {
    pub fn tag(&self) -> u16 {
        match self {
            Self::StepDone(_) => ring_tags::STEP_DONE,
            Self::RequestDecision(_) => ring_tags::REQUEST_DECISION,
            Self::RequestDelta(_) => ring_tags::REQUEST_DELTA,
            Self::RequestEnd(_) => ring_tags::REQUEST_END,
            Self::AuxDone(_) => ring_tags::AUX_DONE,
            Self::TransferResult(_) => ring_tags::TRANSFER_RESULT,
            Self::CacheEvent(_) => ring_tags::CACHE_EVENT,
            Self::Pressure(_) => ring_tags::PRESSURE,
        }
    }
}

// ---------------------------------------------------------------------------
// Error Types
// ---------------------------------------------------------------------------

#[derive(Debug, Error)]
pub enum OpenError {
    #[error("engine IPC I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("engine transport error: {0}")]
    Transport(#[from] keel_transport::Error),
    #[error("core schema digest mismatch: expected {expected}, got {actual}")]
    SchemaMismatch { expected: String, actual: String },
    #[error("engine rejected request: {0}")]
    Remote(Box<StructuredFailure>),
    #[error("unsupported engine configuration: {0}")]
    Unsupported(String),
    #[error("invalid engine protocol response: {0}")]
    Invalid(String),
    #[error("read-only control probe timed out (tombstone recorded for rpc_id={rpc_id})")]
    ProbeTimedOut { rpc_id: u64 },
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("engine session lost: {reason}")]
pub struct Lost {
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SubmitError {
    #[error("command ring or queue full")]
    Full,
    #[error("invalid submission: {0}")]
    Invalid(String),
    #[error(transparent)]
    Lost(#[from] Lost),
}
