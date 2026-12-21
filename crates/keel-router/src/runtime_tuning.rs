//! Versioned node overrides travel separately from the engine IPC protocol.
use crate::{IncarnationId, NodeId, ReplicaId};
use keel_link::Message;
pub use keel_scheduling::BatchTuning;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct NodeTuning {
    pub heartbeat_ms: Option<u32>,
    pub rpc_timeout_ms: Option<u32>,
    pub max_pending_frames: Option<usize>,
    pub max_pending_bytes: Option<usize>,
    pub stream_min_tokens: Option<usize>,
    pub stream_flush_ms: Option<u32>,
    pub first_token_immediate: Option<bool>,
    pub stream_max_retries: Option<u8>,
    pub prefill_timeout_ms: Option<u32>,
    pub decode_timeout_ms: Option<u32>,
    pub auxiliary_timeout_ms: Option<u32>,
    pub load_timeout_ms: Option<u32>,
    pub recovery_attempts: Option<u8>,
    pub recovery_initial_ms: Option<u32>,
    pub recovery_max_ms: Option<u32>,
    pub cold_rebuild_attempts: Option<u8>,
    pub circuit_breaker_max_failures: Option<u32>,
    pub circuit_breaker_window_secs: Option<u64>,
    pub quarantine_cooldown_secs: Option<u64>,
    pub vision_wait_ms: Option<u32>,
    pub vision_wait_rounds: Option<u32>,
    pub vision_target_images: Option<usize>,
    pub batch: BatchTuning,
}
impl NodeTuning {
    pub fn validate(&self) -> Result<(), String> {
        if self.heartbeat_ms == Some(0)
            || self.rpc_timeout_ms == Some(0)
            || self.stream_min_tokens == Some(0)
            || self.max_pending_frames == Some(0)
            || self.max_pending_bytes == Some(0)
            || self.vision_target_images == Some(0)
            || self.circuit_breaker_window_secs == Some(0)
        {
            return Err("node intervals, pending limits and batch targets must be positive".into());
        }
        if matches!((self.recovery_initial_ms,self.recovery_max_ms),(Some(a),Some(b)) if a>b) {
            return Err("recovery_initial_ms exceeds recovery_max_ms".into());
        }
        Ok(())
    }
}

/// The first replica distinguishes registrations within the same assignment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TuningStamp {
    pub node_id: NodeId,
    pub incarnation: IncarnationId,
    pub assignment_generation: u64,
    pub replica: ReplicaId,
    pub revision: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TuneNode {
    pub preprocess: Vec<u8>,
    pub stamp: TuningStamp,
    pub settings: NodeTuning,
    pub assembly: Option<crate::PrefillAssemblyConfig>,
    #[serde(default)]
    pub prefill_share_barrier: Option<bool>,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum TuningRejection {
    InvalidLimits,
    BatchPolicy,
    BackoffRange,
    VisionTarget,
    PreprocessUnavailable,
    PreprocessSettings,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct TuningAck {
    pub stamp: TuningStamp,
    pub rejection: Option<TuningRejection>,
}
pub const TUNE_NODE: Message<TuneNode> = Message::new("node.tune", 2);
pub const TUNING_ACK: Message<TuningAck> = Message::new("router.tuning_ack", 1);
