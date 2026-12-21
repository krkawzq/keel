//! Optional bounded v1 cut controls. See ../ELASTIC.md for the wire contract.
//! Logical checkpoints never contain a session-local extension ID, page address or FD.

use crate::{
    AttemptId, ExecutionRole, GenerationSpec, KindId, ModelIdentity, RegionId, ScoreEntry, SlotRef,
    StepShape, sha256,
};
use serde::{Deserialize, Serialize};

pub const VERSION: u16 = 1;
pub const CONTROL_LIMIT: usize = 1024 * 1024;
pub mod bulk;
pub const STATE_LIMIT: usize = 128 << 20;
pub const MANIFEST_LIMIT: usize = 8 << 20;
pub const INLINE_STATE_LIMIT: usize = 128 << 10;
pub const INLINE_MANIFEST_LIMIT: usize = 256 << 10;
pub type Digest = [u8; 32];

/// Count compact JSON without allocating a serialized copy of untrusted fields.
fn encoded_size<T: Serialize>(value: &T, limit: usize) -> Result<usize, &'static str> {
    struct Budget(usize);
    impl std::io::Write for Budget {
        fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
            self.0 = self
                .0
                .checked_sub(data.len())
                .ok_or_else(|| std::io::Error::other("JSON budget exceeded"))?;
            Ok(data.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut budget = Budget(limit);
    serde_json::to_writer(&mut budget, value).map_err(|_| "invalid or oversized JSON")?;
    Ok(limit - budget.0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CutPhase {
    Prompt,
    Generation,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhaseSet {
    pub prompt: bool,
    pub generation: bool,
}

impl PhaseSet {
    pub fn contains(self, phase: CutPhase) -> bool {
        match phase {
            CutPhase::Prompt => self.prompt,
            CutPhase::Generation => self.generation,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateCodec {
    pub name: String,
    pub version: u16,
    pub schema_digest: Digest,
    pub max_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContinuationSupport {
    pub version: u16,
    pub export: PhaseSet,
    pub import: PhaseSet,
    pub codecs: Vec<StateCodec>,
    pub max_checkpoint_bytes: u64,
    pub history: Vec<String>,
    pub output: Vec<String>,
}

impl ContinuationSupport {
    pub fn compatible(&self, target: &Self, phase: CutPhase, bytes: u64) -> bool {
        self.version == VERSION
            && target.version == VERSION
            && self.export.contains(phase)
            && target.import.contains(phase)
            && bytes != 0
            && bytes <= self.max_checkpoint_bytes.min(target.max_checkpoint_bytes)
            && self.codecs.iter().all(|c| target.codecs.contains(c))
            && self.history.iter().any(|h| target.history.contains(h))
            && self.output.iter().any(|o| target.output.contains(o))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionLimits {
    pub rows: u32,
    pub members: u32,
    pub context: u64,
    pub tickets: u32,
    pub auxiliary: u32,
    pub modes: Vec<crate::ExecMode>,
    pub shapes: Vec<StepShape>,
    pub batch_policy: String,
}

pub type CapabilitySet = Vec<String>;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProfileSpec {
    pub version: u16,
    pub id: String,
    pub roles: Vec<ExecutionRole>,
    pub limits: ExecutionLimits,
    pub capabilities: CapabilitySet,
    pub resources: Vec<(String, u64)>,
    pub transitions: Vec<String>,
    pub continuation: Option<ContinuationSupport>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidentProfile {
    pub version: u16,
    /// Digest of the full replica incarnation and engine session identity.
    pub replica: Digest,
    pub profile: String,
    pub profile_generation: u64,
    pub mapping_generation: u64,
    pub limits: ExecutionLimits,
    pub ready: CapabilitySet,
    pub receipt: Digest,
}

impl ResidentProfile {
    pub fn within(&self, envelope: &ProfileSpec) -> bool {
        let l = &self.limits;
        let max = &envelope.limits;
        self.version == VERSION
            && envelope.version == VERSION
            && self.profile == envelope.id
            && self.profile_generation != 0
            && self.mapping_generation != 0
            && self.receipt != [0; 32]
            && self.replica != [0; 32]
            && l.batch_policy == max.batch_policy
            && (1..=max.rows).contains(&l.rows)
            && (1..=max.members).contains(&l.members)
            && (1..=max.context).contains(&l.context)
            && (1..=max.tickets).contains(&l.tickets)
            && l.auxiliary <= max.auxiliary
            && l.modes.iter().all(|m| max.modes.contains(m))
            && l.shapes.iter().all(|s| {
                max.shapes.contains(s)
                    && l.modes.contains(&s.mode)
                    && s.member_count <= l.members
                    && s.token_rows <= l.rows
                    && s.context_class <= l.context
            })
            && self.ready.iter().all(|c| envelope.capabilities.contains(c))
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PendingSample {
    pub token: u32,
    pub score: Option<ScoreEntry>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CutSummary {
    pub prompt_len: u64,
    pub generated_count: u32,
    pub kv_cursor: u64,
    pub protected_end: u64,
    pub pending_sample: Option<PendingSample>,
    pub phase: CutPhase,
    pub state_digest: Digest,
}

impl CutSummary {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.prompt_len == 0 || self.protected_end > self.prompt_len {
            return Err("invalid prompt or protected extent");
        }
        match (self.phase, self.generated_count, &self.pending_sample) {
            (CutPhase::Prompt, 0, None) if self.kv_cursor <= self.prompt_len => Ok(()),
            (CutPhase::Generation, g, Some(p))
                if g > 0
                    && self.prompt_len.checked_add(u64::from(g - 1)) == Some(self.kv_cursor)
                    && p.score.as_ref().is_none_or(|s| {
                        s.chosen_logprob.is_finite()
                            && s.top_scores.iter().all(|(_, v)| v.is_finite())
                    }) =>
            {
                Ok(())
            }
            _ => Err("inconsistent committed cut"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CutReceipt {
    pub attempt: AttemptId,
    pub owner_epoch: u64,
    pub cut: CutSummary,
    pub rng_algo: String,
    pub rng_state: u64,
    pub lookback_includes_pending: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Logical {
    pub job: u64,
    pub tier: i32,
    pub ingress: u64,
    pub deadline_ns: Option<u64>,
    pub billing: u64,
    pub service: u64,
    pub policy_digest: Digest,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Execution {
    pub receipt: CutReceipt,
    pub model: ModelIdentity,
    pub prompt_digest: Digest,
    pub retained: Vec<u32>,
    pub original_budget: u32,
    pub seed: u64,
    pub codec: StateCodec,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Memory {
    pub page_tokens: u32,
    /// Fixed pages in logical order, including the last private partial page.
    pub kinds: Vec<KindId>,
    pub pages_per_kind: u32,
    pub tail_tokens: u32,
    pub ranks: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComponentState {
    pub codec: StateCodec,
    pub rebuild: bool,
    pub digest: Digest,
    pub bytes: Vec<u8>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Output {
    pub epoch: u32,
    pub retained: u32,
    pub committed: u32,
    pub frame_seq: u64,
    pub retries_left: u32,
    pub sealed: bool,
    pub requires_attach: bool,
    pub checkpoint: Vec<u8>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Integrity {
    pub id: Digest,
    pub namespace: Digest,
    pub readers: Vec<Digest>,
    pub expires_ns: Option<u64>,
    pub section_bytes: [u32; 5],
    pub state_bytes: u64,
    pub total_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CheckpointManifest {
    pub version: u16,
    pub logical: Logical,
    pub execution: Execution,
    pub memory: Memory,
    pub components: Vec<ComponentState>,
    pub output: Output,
    pub integrity: Integrity,
}

impl CheckpointManifest {
    /// A logical view for consumers of Continuation. Physical snapshots and
    /// dense extension records must be constructed in the destination session.
    pub fn continuation(&self) -> crate::Continuation {
        let e = &self.execution;
        let r = &e.receipt;
        let cut = &r.cut;
        crate::Continuation {
            attempt: r.attempt,
            prompt_len: cut.prompt_len,
            generated_g: cut.generated_count,
            cursor_c: cut.kv_cursor,
            protected_r: cut.protected_end,
            original_budget: e.original_budget,
            pending_token: cut.pending_sample.as_ref().map(|p| p.token),
            pending_logprob: cut
                .pending_sample
                .as_ref()
                .and_then(|p| p.score.as_ref().map(|score| score.chosen_logprob)),
            seed: e.seed,
            rng_algo: r.rng_algo.clone(),
            rng_state: r.rng_state,
            policy_digest: self.logical.policy_digest,
            lookback_includes_pending: r.lookback_includes_pending,
            history: crate::RetainedHistory::Inline(e.retained.clone()),
            snapshots: Vec::new(),
            ext: Vec::new(),
        }
    }

    fn measure(&self, state: &[u8]) -> Result<Integrity, &'static str> {
        let e = &self.execution;
        let cut = &e.receipt.cut;
        let m = &self.memory;
        let v = e.model.vocab_size;
        cut.validate()?;
        if self.version != VERSION
            || state.len() > STATE_LIMIT
            || state.is_empty()
            || state.len() as u64 > e.codec.max_bytes
            || e.codec.version == 0
            || e.codec.name.is_empty()
            || e.receipt.rng_algo.is_empty()
            || self.logical.job as u128 != e.receipt.attempt.request_id
            || e.retained.len() != cut.generated_count as usize
            || e.retained.len() > MANIFEST_LIMIT / 4
            || e.retained.iter().any(|&id| id >= v)
            || cut.generated_count >= e.original_budget
            || cut
                .prompt_len
                .checked_add(u64::from(e.original_budget))
                .is_none()
            || e.retained.last().copied() != cut.pending_sample.as_ref().map(|s| s.token)
            || cut
                .pending_sample
                .as_ref()
                .and_then(|s| s.score.as_ref())
                .is_some_and(|s| s.top_scores.iter().any(|&(id, _)| id >= v))
            || !self.output.sealed
            || self.output.epoch != e.receipt.attempt.output_epoch
            || self.output.retained != cut.generated_count
            || self.output.committed > self.output.retained
            || !self.output.requires_attach
                && (self.output.committed != self.output.retained
                    || !self.output.checkpoint.is_empty())
            || self.output.checkpoint.len() > MANIFEST_LIMIT
            || m.page_tokens == 0
            || !cut.protected_end.is_multiple_of(u64::from(m.page_tokens))
            || m.ranks == 0
            || m.ranks != e.model.world_size
            || u64::from(m.tail_tokens) != cut.kv_cursor % u64::from(m.page_tokens)
            || u64::from(m.pages_per_kind)
                != cut
                    .kv_cursor
                    .max(cut.protected_end)
                    .div_ceil(u64::from(m.page_tokens))
            || m.kinds.len() > 64
            || m.kinds
                .iter()
                .enumerate()
                .any(|(i, k)| m.kinds[..i].contains(k))
            || self.components.len() > 64
            || self.integrity.readers.len() > 64
            || sha256(state) != cut.state_digest
        {
            return Err("incompatible checkpoint bounds, history or state");
        }
        let mut left = MANIFEST_LIMIT;
        for (i, c) in self.components.iter().enumerate() {
            left = left.checked_sub(c.bytes.len()).ok_or("component budget")?;
            if c.codec.version == 0
                || c.codec.name.is_empty()
                || c.bytes.len() as u64 > c.codec.max_bytes
                || c.rebuild && !c.bytes.is_empty()
                || self.components[..i]
                    .iter()
                    .any(|p| p.codec.name == c.codec.name)
                || sha256(&c.bytes) != c.digest
            {
                return Err("invalid component");
            }
        }
        fn len<T: Serialize>(s: &T) -> Result<u32, &'static str> {
            Ok(encoded_size(s, MANIFEST_LIMIT)? as u32)
        }
        let sizes = [
            len(&self.logical)?,
            len(e)?,
            len(m)?,
            len(&self.components)?,
            len(&self.output)?,
        ];
        let mut integrity = Integrity {
            id: [0; 32],
            state_bytes: state.len() as u64,
            section_bytes: sizes,
            total_bytes: sizes.iter().map(|&n| u64::from(n)).sum::<u64>() + state.len() as u64,
            ..self.integrity.clone()
        };
        // The zero-ID header and ordered sections bind all interpretation metadata.
        let sections = (
            self.version,
            &self.logical,
            e,
            m,
            &self.components,
            &self.output,
            &integrity,
        );
        encoded_size(&sections, MANIFEST_LIMIT - 512)?;
        let encoded = serde_json::to_vec(&sections).map_err(|_| "checkpoint encoding")?;
        integrity.id = sha256(&encoded);
        Ok(integrity)
    }

    pub fn seal(&mut self, state: &[u8]) -> Result<(), &'static str> {
        self.integrity = self.measure(state)?;
        Ok(())
    }

    pub fn validate(&self, state: &[u8]) -> Result<(), &'static str> {
        if self.measure(state)? != self.integrity {
            return Err("manifest digest or length");
        }
        Ok(())
    }

    pub fn decode(bytes: &[u8], state: &[u8]) -> Result<Self, &'static str> {
        if bytes.len() > MANIFEST_LIMIT || state.len() > STATE_LIMIT {
            return Err("checkpoint bound");
        }
        let manifest: Self = serde_json::from_slice(bytes).map_err(|_| "manifest encoding")?;
        manifest.validate(state)?;
        Ok(manifest)
    }
}

/// The descriptor selects the operation family. The single external tag
/// selects the action within that family.
#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ProfileControl {
    Profile {},
    ReconfigureProfile {
        role: ExecutionRole,
        profile_generation: u64,
        mapping_generation: u64,
        #[serde(skip_serializing_if = "Option::is_none")]
        max_rows: Option<u32>,
        #[serde(skip_serializing_if = "Option::is_none")]
        max_members: Option<u32>,
        require_graph: bool,
        required_aux_ids: Vec<String>,
    },
}

/// Only these mappings and the regenerated generation spec are session-local.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LocalMap {
    pub kind: KindId,
    pub region: RegionId,
    pub pages: Vec<u32>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum SlotControl {
    FreezeSlot {
        slot: SlotRef,
        attempt: AttemptId,
        owner_epoch: u64,
        prompt_len: u64,
        generated_count: u32,
        kv_cursor: u64,
        protected_end: u64,
        pending: Option<u32>,
        scores: bool,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        media: Vec<(String, u32)>,
    },
    ExportSlotState {
        slot: SlotRef,
    },
    ImportSlotInactive {
        slot: SlotRef,
        owner_epoch: u64,
        spec: GenerationSpec,
        maps: Vec<LocalMap>,
        manifest: Box<CheckpointManifest>,
        state: Vec<u8>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        media: Vec<(String, u32)>,
    },
    ActivateSlot {
        slot: SlotRef,
        owner_epoch: u64,
    },
    AbortImport {
        slot: SlotRef,
        owner_epoch: u64,
    },
    ThawSlot {
        slot: SlotRef,
        owner_epoch: u64,
    },
}

impl SlotControl {
    pub fn schema(&self) -> &'static str {
        match self {
            Self::FreezeSlot { .. } => "slot_freeze",
            Self::ExportSlotState { .. } => "cut_receipt",
            Self::ImportSlotInactive { .. } => "resume_manifest",
            Self::ActivateSlot { .. } => "slot_activate",
            Self::AbortImport { .. } | Self::ThawSlot { .. } => "slot_thaw",
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum SlotReply {
    Frozen {
        slot: SlotRef,
        receipt: CutReceipt,
        codec: StateCodec,
    },
    Exported {
        slot: SlotRef,
        state: Vec<u8>,
    },
    Applied {
        slot: SlotRef,
        owner_epoch: u64,
    },
}

pub fn binding(registry: &crate::ExtensionRegistry, name: &str) -> Option<u16> {
    static DESCRIPTORS: std::sync::OnceLock<Vec<crate::ExtensionDescriptor>> =
        std::sync::OnceLock::new();
    let d = DESCRIPTORS
        .get_or_init(crate::ext::elastic_descriptors)
        .iter()
        .find(|d| d.name == name)?;
    let id = registry.lookup("std", name, d.scope, d.direction)?;
    (registry.get(id) == Some(d)).then_some(id)
}

pub fn check_size<T: Serialize>(value: &T) -> bool {
    encoded_size(value, CONTROL_LIMIT).is_ok()
}

/// Bulk imports carry only their header in the control frame.
pub fn check_slot_size(op: &SlotControl) -> bool {
    if matches!(op, SlotControl::ImportSlotInactive { .. }) {
        bulk::fits_import(op)
    } else {
        check_size(op)
    }
}

pub(crate) fn valid_payload(value: &serde_json::Value) -> bool {
    if !check_size(value) {
        return false;
    }
    if let Some(import) = value.get("import_slot_inactive")
        && import
            .get("manifest")
            .is_none_or(|m| encoded_size(m, INLINE_MANIFEST_LIMIT).is_err())
    {
        return false;
    }
    for key in ["import_slot_inactive", "exported"] {
        if let Some(body) = value.get(key)
            && body
                .get("state")
                .and_then(|s| s.as_array())
                .is_none_or(|s| s.is_empty() || s.len() > INLINE_STATE_LIMIT)
        {
            return false;
        }
    }
    true
}

/// The core reader already bounds the frame. Inspect borrowed slices before
/// serde expands numeric arrays into a Value tree. Dense IDs are session local.
pub(crate) fn preflight(body: &[u8], ids: &[u16]) -> std::io::Result<()> {
    use serde_json::value::RawValue;
    #[derive(Deserialize)]
    struct Frame<'a> {
        schema_id: Option<u16>,
        #[serde(borrow)]
        params: Option<&'a RawValue>,
        #[serde(borrow)]
        result: Option<&'a RawValue>,
    }
    #[derive(Deserialize)]
    struct Payload<'a> {
        #[serde(borrow)]
        import_slot_inactive: Option<Sections<'a>>,
        #[serde(borrow)]
        exported: Option<Sections<'a>>,
    }
    #[derive(Deserialize)]
    struct Sections<'a> {
        #[serde(borrow)]
        manifest: Option<&'a RawValue>,
        #[serde(borrow)]
        state: &'a RawValue,
    }
    if ids.is_empty() || body.len() <= INLINE_STATE_LIMIT {
        return Ok(());
    }
    let frame: Frame<'_> = serde_json::from_slice(body)?;
    if !frame.schema_id.is_some_and(|id| ids.contains(&id)) {
        return Ok(());
    }
    let over = || std::io::Error::new(std::io::ErrorKind::InvalidData, "oversized cut payload");
    for raw in [frame.params, frame.result].into_iter().flatten() {
        if raw.get().len() > CONTROL_LIMIT {
            return Err(over());
        }
        let p: Payload<'_> = serde_json::from_str(raw.get())?;
        for s in [p.import_slot_inactive, p.exported].into_iter().flatten() {
            if s.manifest
                .is_some_and(|m| m.get().len() > INLINE_MANIFEST_LIMIT)
                || s.state.get().bytes().filter(|&b| b == b',').count() >= INLINE_STATE_LIMIT
            {
                return Err(over());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_control_uses_external_tags_and_optional_limits() {
        use serde_json::{json, to_value};
        assert_eq!(
            to_value(ProfileControl::Profile {}).unwrap(),
            json!({"profile":{}})
        );
        let control = ProfileControl::ReconfigureProfile {
            role: ExecutionRole::Produce,
            profile_generation: 3,
            mapping_generation: 1,
            max_rows: None,
            max_members: None,
            require_graph: false,
            required_aux_ids: vec!["vision".into()],
        };
        assert_eq!(
            to_value(control).unwrap(),
            json!({"reconfigure_profile":{
                "role":"produce","profile_generation":3,"mapping_generation":1,
                "require_graph":false,"required_aux_ids":["vision"],
            }})
        );
    }

    #[test]
    fn cut_preflight_checks_nested_limits_only_for_bound_ids() {
        let mut frame = serde_json::json!({
            "schema_id": 7, "method": "ext_call",
            "params": { "import_slot_inactive": { "state": [1], "manifest": {} } }
        });
        let encode = |v: &serde_json::Value| serde_json::to_vec(v).unwrap();
        let key = "import_slot_inactive";
        frame["params"][key]["manifest"] = "a".repeat(INLINE_MANIFEST_LIMIT - 2).into();
        preflight(&encode(&frame), &[7]).unwrap();
        frame["params"][key]["manifest"] = "a".repeat(INLINE_MANIFEST_LIMIT).into();
        assert!(preflight(&encode(&frame), &[7]).is_err());
        preflight(&encode(&frame), &[8]).unwrap();
        let state = vec![1u8; INLINE_STATE_LIMIT + 1];
        let reply = serde_json::json!({"schema_id": 5, "result": {"exported": {"state": state}}});
        assert!(preflight(&encode(&reply), &[5]).is_err());
        assert!(!valid_payload(&reply["result"]));
        assert!(!check_size(&"a".repeat(CONTROL_LIMIT)));
    }

    #[test]
    fn generation_requires_one_anchor_without_overflow_and_prompt_allows_replay() {
        let mut cut = CutSummary {
            prompt_len: 1000,
            generated_count: 0,
            kv_cursor: 15,
            protected_end: 16,
            pending_sample: None,
            phase: CutPhase::Prompt,
            state_digest: [8; 32],
        };
        cut.validate().unwrap();
        cut.pending_sample = Some(PendingSample {
            token: 7,
            score: None,
        });
        assert!(cut.validate().is_err());
        cut.phase = CutPhase::Generation;
        cut.generated_count = 7;
        cut.kv_cursor = 1006;
        cut.validate().unwrap();
        cut.kv_cursor += 1;
        assert!(cut.validate().is_err());
        cut.prompt_len = u64::MAX;
        assert!(cut.validate().is_err());
        cut.pending_sample = None;
        assert!(cut.validate().is_err());
    }

    #[test]
    fn resident_limits_require_both_envelope_and_generation() {
        let spec = ProfileSpec {
            id: "text".into(),
            version: VERSION,
            roles: vec![ExecutionRole::Generate],
            limits: ExecutionLimits {
                rows: 32,
                members: 4,
                context: 1024,
                tickets: 2,
                auxiliary: 0,
                modes: vec![crate::ExecMode::Decode],
                shapes: vec![],
                batch_policy: "bounded".into(),
            },
            capabilities: vec!["scores".into()],
            resources: vec![],
            transitions: vec![],
            continuation: None,
        };
        let mut profile = ResidentProfile {
            version: VERSION,
            replica: [1; 32],
            profile: spec.id.clone(),
            profile_generation: 1,
            mapping_generation: 2,
            limits: spec.limits.clone(),
            ready: vec![],
            receipt: [3; 32],
        };
        assert!(profile.within(&spec));
        profile.limits.tickets += 1;
        assert!(!profile.within(&spec));
        profile.limits.tickets = 1;
        profile.mapping_generation = 0;
        assert!(!profile.within(&spec));
    }

    #[test]
    fn directed_support_and_exact_descriptor_negotiation() {
        let support = ContinuationSupport {
            version: VERSION,
            export: PhaseSet {
                prompt: true,
                generation: true,
            },
            import: PhaseSet {
                prompt: true,
                generation: false,
            },
            codecs: vec![],
            max_checkpoint_bytes: 1024,
            history: vec!["inline".into()],
            output: vec!["synchronous".into()],
        };
        assert!(support.compatible(&support, CutPhase::Prompt, 1024));
        assert!(!support.compatible(&support, CutPhase::Generation, 1));
        assert!(!support.compatible(&support, CutPhase::Prompt, 1025));
        let mut desc = crate::ext::elastic_descriptors();
        desc.reverse();
        let bind = |ds: &[crate::ExtensionDescriptor]| {
            let table = crate::ExtensionRegistry::assign(ds).unwrap();
            crate::ExtensionRegistry::from_bindings(&table).unwrap()
        };
        let reg = bind(&desc);
        for d in &desc {
            assert!(binding(&reg, &d.name).is_some());
        }
        for (name, arity) in [("kv_extent_map", (1, 0)), ("kv_extent_unmap", (0, 0))] {
            let d = desc.iter().find(|d| d.name == name).unwrap();
            assert_eq!(d.control_fd_arity, arity);
            assert_eq!(
                d.schema_digest,
                crate::sha256_hex(format!("std.{name}:elastic-json-v1").as_bytes())
            );
        }
        desc.iter_mut()
            .find(|d| d.name == "slot_thaw")
            .unwrap()
            .control_mutating = false;
        assert!(binding(&bind(&desc), "slot_thaw").is_none());
        let fixture = SlotControl::ActivateSlot {
            slot: SlotRef {
                slot: 3,
                generation: 7,
            },
            owner_epoch: 19,
        };
        assert_eq!(
            serde_json::to_value(fixture).unwrap(),
            serde_json::json!({
                "activate_slot": {"slot":{"slot":3,"generation":7}, "owner_epoch":19}
            })
        );
    }
}
