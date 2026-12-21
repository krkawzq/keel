//! Versioned control descriptors. Bulk checkpoint data never enters a queue.
use super::*;
use crate::PartWire;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoanSpec {
    #[serde(default)]
    pub operation_id: String,
    pub replica_id: ReplicaId,
    pub expected_generation: u64,
    pub role: ReplicaRole,
    pub tier: Option<TierId>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum LoanRequest {
    Preview(LoanSpec),
    Submit(LoanSpec),
    List,
    Get(String),
    Recall(String),
}

pub const ADMIN_LOAN: Method<LoanRequest, ManagementReply> = Method::new("router.admin.loan", 1);

/// Placement retained by a standalone node across router sessions. Encoded
/// only on registration and stripped before publishing engine capabilities.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RegistrationHome {
    pub role: ReplicaRole,
    pub tier: Option<TierId>,
}

impl RegistrationHome {
    const KEY: &'static str = "keel.registration_home.v1";

    pub fn attach(&self, caps: &mut Capabilities) -> Result<(), String> {
        if caps.extensions.is_null() {
            caps.extensions = serde_json::json!({});
        }
        let ext = caps
            .extensions
            .as_object_mut()
            .ok_or("invalid capability extensions")?;
        ext.insert(
            Self::KEY.into(),
            serde_json::to_value(self).map_err(|e| e.to_string())?,
        );
        Ok(())
    }

    pub(crate) fn take(caps: &mut Capabilities) -> Result<Option<Self>, String> {
        let Some(value) = caps
            .extensions
            .as_object_mut()
            .and_then(|e| e.remove(Self::KEY))
        else {
            return Ok(None);
        };
        let home: Self = serde_json::from_value(value).map_err(|e| e.to_string())?;
        if home.role.can_decode() != home.tier.is_some()
            || home
                .tier
                .as_ref()
                .is_some_and(|t| t.as_str().trim().is_empty())
        {
            return Err("invalid registration home".into());
        }
        Ok(Some(home))
    }
}

/// The physical lease identifies one attempt, even across retries of the same move.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MoveKey {
    pub req: ReqId,
    pub sequence: u64,
    pub owner_epoch: u64,
    pub lease: LeaseId,
    pub replica: ReplicaId,
    pub replica_epoch: u64,
    pub generation: u64,
    pub node: NodeId,
    pub incarnation: IncarnationId,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FreezeMoveReq {
    pub key: MoveKey,
    pub prompt: bool,
    pub min_cursor: u64,
    pub direct: bool,
    pub reservation: u64,
    pub max_requests: u32,
    pub max_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DirectPages {
    pub rank: u32,
    pub kind: KindId,
    pub descriptor: Vec<u8>,
    pub parts: Vec<PartWire>,
    pub indices: Vec<u32>,
}

/// Metadata is an immutable Fabric region. In parked mode it also holds the
/// ordered full pages and private last page for every kind.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FreezeMoveDone {
    pub key: MoveKey,
    pub cut: keel_engine_protocol::elastic::CutSummary,
    pub directive: PrefillRequestDirective,
    pub digest: [u8; 32],
    pub sealed_seq: Option<u64>,
    pub descriptor: Vec<u8>,
    pub payload_digest: [u8; 32],
    pub payload_bytes: u64,
    pub bytes: u64,
    pub direct: Vec<DirectPages>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportMoveReq {
    pub dispatch: u64,
    pub key: MoveKey,
    pub checkpoint: FreezeMoveDone,
    pub peer: String,
    pub ingress: crate::IngressReturn,
    pub page_tables: Vec<(KindId, Vec<SlotRef>)>,
    pub boundary_slots: Vec<(KindId, SlotRef)>,
    pub private_slots: Vec<(KindId, SlotRef)>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ImportMoveDone {
    pub key: MoveKey,
    pub digest: [u8; 32],
}

pub type ActivateMoveReq = ImportMoveDone;
pub type ActivateMoveDone = ImportMoveDone;
pub type AbortMoveReq = MoveKey;
pub type ThawMoveReq = MoveKey;
pub type RetireCheckpointReq = MoveKey;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum MoveCommand {
    Reserve(FreezeMoveReq),
    Freeze(FreezeMoveReq),
    Park(MoveKey),
    Import(ImportMoveReq),
    Activate(ActivateMoveReq),
    Thaw(ThawMoveReq),
    Abort(AbortMoveReq),
    Retire(RetireCheckpointReq),
}

impl MoveCommand {
    pub fn key(&self) -> MoveKey {
        match self {
            Self::Reserve(m) | Self::Freeze(m) => m.key,
            Self::Import(m) => m.key,
            Self::Activate(m) => m.key,
            Self::Park(k) | Self::Thaw(k) | Self::Abort(k) | Self::Retire(k) => *k,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum MoveReceipt {
    Reserved(MoveKey),
    Frozen(FreezeMoveDone),
    Ready(ImportMoveDone),
    Activated(ActivateMoveDone),
    Thawed(MoveKey),
    Rejected(MoveKey),
    Aborted(MoveKey),
    Retired(MoveKey),
    Failed(MoveKey),
}

impl MoveReceipt {
    pub fn key(&self) -> MoveKey {
        match self {
            Self::Frozen(m) => m.key,
            Self::Ready(m) | Self::Activated(m) => m.key,
            Self::Reserved(k)
            | Self::Thawed(k)
            | Self::Rejected(k)
            | Self::Aborted(k)
            | Self::Retired(k)
            | Self::Failed(k) => *k,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WriterGrant {
    pub key: MoveKey,
    pub proc_name: ProcName,
    pub ep: u64,
    pub accepted_seq: u64,
}

pub const ELASTIC_MOVE_V2: &str = "keel.node.elastic_move.v2";
pub const MOVE_COMMAND: Message<MoveCommand> = Message::new("router.elastic.command", 2);
pub const MOVE_RECEIPT: Message<MoveReceipt> = Message::new("router.elastic.receipt", 2);
/// Verify a pending HTTP writer against the Router's actual freeze attempt.
/// The Gateway and Router observe the same source process incarnation on separate Link sessions.
pub const CHECK_WRITER_SOURCE: Method<(MoveKey, String, u64, u64), bool> =
    Method::new("router.elastic.check_writer_source", 1);
pub const WRITER_GRANT: Message<WriterGrant> = Message::new("router.elastic.writer", 1);

/// Encoded only at a movement boundary. The router never decodes this section.
#[derive(Serialize, Deserialize)]
pub struct MovePayload {
    pub manifest: keel_engine_protocol::CheckpointManifest,
    #[serde(with = "blob")]
    pub state: Vec<u8>,
    pub media: Vec<crate::MediaSpanInput>,
    pub prompt: Vec<u32>,
    pub sampling: keel_engine_protocol::SamplingParams,
    #[serde(with = "blob")]
    pub extra: Vec<u8>,
    pub top_logprobs: Option<u8>,
    pub tenant: Vec<u8>,
    pub model: String,
    #[serde(with = "blob")]
    pub init: Vec<u8>,
    #[serde(with = "blob")]
    pub output: Vec<u8>,
    pub usage: Option<(PageKey, usize, Vec<u32>, Option<[u8; 16]>)>,
}

// Keep opaque bytes as MessagePack bin values, including bytes >= 128.
// Reject sequence representations and check lengths before copying.
mod blob {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(bytes: &[u8], s: S) -> Result<S::Ok, S::Error> {
        s.serialize_bytes(bytes)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
        let bytes = <&[u8]>::deserialize(d)?;
        if bytes.len()
            > keel_engine_protocol::elastic::STATE_LIMIT.max(super::MovePayload::LIMIT as usize)
        {
            return Err(serde::de::Error::custom("checkpoint field too large"));
        }
        Ok(bytes.to_vec())
    }
}

impl MovePayload {
    /// Non-engine metadata, including the bounded output checkpoint.
    pub const LIMIT: u64 = 40 << 20;
    pub const MAX_BYTES: u64 = Self::LIMIT + keel_engine_protocol::elastic::STATE_LIMIT as u64;

    /// Count once before crossing the irreversible output publication barrier.
    pub fn encoded_len(&self) -> Option<u64> {
        #[derive(Default)]
        struct Size(u64);
        impl std::io::Write for Size {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0 = self.0.saturating_add(bytes.len() as u64);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        if self.state.len() > keel_engine_protocol::elastic::STATE_LIMIT {
            return None;
        }
        let mut count = Size::default();
        rmp_serde::encode::write_named(&mut count, self).ok()?;
        (count.0 <= Self::LIMIT + self.state.len() as u64).then_some(count.0)
    }

    pub fn encode(&self) -> Option<Vec<u8>> {
        let len = self.encoded_len()?;
        let mut bytes = Vec::with_capacity(len as usize);
        rmp_serde::encode::write_named(&mut bytes, self).ok()?;
        Some(bytes)
    }

    /// Write the exact frame into an unpublished host registration. A size
    /// mismatch can never expose a partial or stale suffix to a peer.
    pub fn encode_into(&self, mut out: &mut [u8]) -> Option<()> {
        if self.state.len() > keel_engine_protocol::elastic::STATE_LIMIT
            || out.len() as u64 > Self::LIMIT + self.state.len() as u64
        {
            return None;
        }
        rmp_serde::encode::write_named(&mut out, self).ok()?;
        out.is_empty().then_some(())
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() as u64 > Self::MAX_BYTES {
            return None;
        }
        let image: Self = rmp_serde::from_slice(bytes).ok()?;
        if bytes.len() as u64 > Self::LIMIT + image.state.len() as u64 {
            return None;
        }
        image.manifest.validate(&image.state).ok()?;
        Some(image)
    }
}

#[test]
fn opaque_checkpoint_data_is_binary_and_round_trips_high_bytes() {
    #[derive(Serialize, Deserialize)]
    struct State(#[serde(with = "blob")] Vec<u8>);
    let state = State(vec![0xff; 128 << 10]);
    let encoded = rmp_serde::to_vec(&state).unwrap();
    assert_eq!(encoded.len(), state.0.len() + 5);
    assert_eq!(rmp_serde::from_slice::<State>(&encoded).unwrap().0, state.0);
    assert!(rmp_serde::from_slice::<State>(&encoded[..encoded.len() - 1]).is_err());
    assert!(rmp_serde::from_slice::<State>(&[0x92, 1, 2]).is_err());
}
