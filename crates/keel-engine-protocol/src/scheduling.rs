//! In-process scheduling projection. Never encoded on the control socket or the rings.
use crate::{CacheKindSchema, Coverage, ExecMode, KindId, KvKindSpec, OpenError, ShardingSpec};
use serde::{Deserialize, Serialize};
use serde_json::Value;
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepBucket {
    pub mode: ExecMode,
    pub rows: Vec<u32>,
    pub contexts: Vec<u64>,
}

/// History available to one independently restorable state group. Group indices
/// have meaning only within the cache domain agreed by the adapter and peer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GroupRule {
    pub window: u64,
    /// Zero keeps the stage active over the whole prompt.
    pub restart_tail: u64,
}

impl GroupRule {
    pub fn anchor(self, cursor: u64, prompt: u64) -> u64 {
        if self.restart_tail == 0 {
            cursor
        } else {
            cursor.max(prompt.saturating_sub(self.restart_tail))
        }
    }
}

/// Host-side execution requirements. Published once with the replica, including
/// after replacement. The planner derives the page geometry from the same caps.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayRequirements {
    pub alignment: u64,
    /// Sources required to resume a cut between alignment boundaries.
    pub residual_mask: u32,
    /// Minimum prompt suffix to execute when no snapshot covers the cut.
    pub replay_tokens: u64,
    pub groups: Vec<GroupRule>,
}

impl Default for ReplayRequirements {
    fn default() -> Self {
        Self {
            alignment: 1,
            residual_mask: 0,
            replay_tokens: 0,
            groups: Vec::new(),
        }
    }
}

impl ReplayRequirements {
    pub fn validate(&self) -> Result<(), &'static str> {
        Self::validate_rules(self.alignment, self.residual_mask, &self.groups)
    }

    pub fn validate_rules(
        alignment: u64,
        residual_mask: u32,
        groups: &[GroupRule],
    ) -> Result<(), &'static str> {
        if alignment == 0 || (alignment == 1 && residual_mask != 0) {
            return Err("invalid replay alignment or residual requirements");
        }
        if groups.len() > u32::BITS as usize {
            return Err("too many restore groups for selection mask");
        }
        if groups
            .iter()
            .any(|g| g.restart_tail != 0 && g.restart_tail < g.window)
        {
            return Err("restart suffix cannot cover group history");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Capabilities {
    #[serde(default)]
    pub scheduling: crate::SpeculationHints,
    /// Absent when the peer needs an exact boundary snapshot. A default
    /// projection permits ordinary page reuse through the last logit row.
    pub replay: Option<ReplayRequirements>,
    pub protocol_version: u32,
    pub engine_name: String,
    pub build_id: String,
    pub model_id: String,
    /// 128-bit compatibility fingerprint encoded as 32 lowercase hex digits.
    pub cache_compat: String,
    pub page_tokens: u32,
    pub vocab_size: u32,
    pub max_seqs: u32,
    pub max_batch_tokens: u32,
    /// Maximum number of step batches allowed in flight simultaneously.
    pub max_queue_depth: u32,
    pub modes: Vec<ExecMode>,
    #[serde(default)]
    pub features: Vec<String>,
    pub kv_kinds: Vec<KvKindSpec>,
    #[serde(default)]
    pub buckets: Vec<StepBucket>,
    #[serde(default)]
    pub extensions: Value,
}

impl Capabilities {
    pub fn cache_compat_u128(&self) -> Option<u128> {
        u128::from_str_radix(&self.cache_compat, 16).ok()
    }

    pub fn supports_mode(&self, mode: ExecMode) -> bool {
        self.modes.contains(&mode)
    }

    pub fn has_feature(&self, name: &str) -> bool {
        self.features.iter().any(|f| f == name)
    }
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: u64,
    pub eos_token: Option<u32>,
    #[serde(default)]
    pub stop_token_ids: Vec<u32>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: -1,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 0,
            eos_token: None,
            stop_token_ids: Vec::new(),
        }
    }
}

impl Capabilities {
    pub fn validate(&self) -> Result<(), OpenError> {
        self.scheduling.validate()?;
        if let Some(spec) = &self.replay {
            spec.validate().map_err(|e| OpenError::Invalid(e.into()))?;
        }
        if self.kv_kinds.len() > 64
            || self.page_tokens == 0
            || self.prefix_tag().is_none()
            || self.handoff_tag().is_none()
        {
            return Err(OpenError::Invalid("invalid managed cache domain".into()));
        }
        for (i, k) in self.kv_kinds.iter().enumerate() {
            if i != usize::from(k.id.0) {
                return Err(OpenError::Invalid("non-dense kind ID".into()));
            }
            k.validate()?;
        }
        Ok(())
    }
    pub fn prefix_tag(&self) -> Option<u128> {
        self.cache_compat_u128()
    }
    pub fn handoff_tag(&self) -> Option<u128> {
        u128::from_str_radix(
            self.extensions["handoff"]
                .as_str()
                .unwrap_or(&self.cache_compat),
            16,
        )
        .ok()
    }
    pub fn cache_schema(&self) -> Result<Vec<CacheKindSchema>, OpenError> {
        self.validate()?;
        Ok(self.kv_kinds.iter().map(|k| k.schema.clone()).collect())
    }
    fn schema(&self, k: KindId) -> &CacheKindSchema {
        &self.kv_kinds[k.0 as usize].schema
    }
    pub fn span_spec(&self, k: KindId) -> Option<(u64, u64)> {
        self.schema(k).span_spec()
    }
    pub fn sharding(&self, k: KindId) -> ShardingSpec {
        self.schema(k).sharding()
    }
    pub fn replicated(&self, k: KindId) -> bool {
        self.schema(k).replicated
    }
    pub fn arena_bytes(&self, k: KindId) -> Option<u64> {
        self.schema(k).arena_bytes
    }
    pub fn aligned_payload(&self, k: KindId) -> bool {
        self.schema(k).aligned_payload
    }
    pub fn reusable(&self, k: KindId) -> bool {
        self.schema(k).reusable
    }
    pub fn cache_format(&self, k: KindId) -> &str {
        &self.schema(k).format
    }
    pub fn physical_slots(&self, k: KindId, n: u32) -> u32 {
        self.kv_kinds[k.0 as usize].physical_slots(n)
    }
    pub fn has_page_cache(&self) -> bool {
        self.kv_kinds
            .iter()
            .any(|k| k.coverage == Coverage::EveryPage)
    }
    pub fn max_context_tokens(&self) -> u32 {
        self.extensions["max_context_tokens"]
            .as_u64()
            .unwrap_or(u32::MAX as _) as u32
    }
    pub fn max_spec_tokens(&self) -> Option<u16> {
        self.extensions["max_spec_tokens"]
            .as_u64()
            .and_then(|x| x.try_into().ok())
    }
    pub fn check_spec_width(&self, width: u16) -> Result<(), OpenError> {
        if self.max_spec_tokens().is_some_and(|w| width > w) {
            return Err(OpenError::Unsupported("speculative width".into()));
        }
        Ok(())
    }
    pub fn set_components<'a>(&mut self, names: impl Iterator<Item = &'a str>) {
        self.extensions["components"] = serde_json::json!(names.collect::<Vec<_>>());
    }
}

impl Capabilities {
    pub fn compatible_geometry(&self, dst: &Self) -> bool {
        self.page_tokens == dst.page_tokens
            && self.kv_kinds.len() == dst.kv_kinds.len()
            && self.kv_kinds.iter().zip(&dst.kv_kinds).all(|(a, b)| {
                a.can_direct_copy_to(b)
                    && a.schema.layout == b.schema.layout
                    && a.schema.routes == b.schema.routes
                    && a.schema.rank_groups == b.schema.rank_groups
                    && a.schema.replicated == b.schema.replicated
            })
    }
    pub fn shares_prefix_domain(&self, dst: &Self) -> bool {
        self.page_tokens == dst.page_tokens
            && self
                .prefix_tag()
                .is_some_and(|tag| Some(tag) == dst.prefix_tag())
            && self.kv_kinds.len() == dst.kv_kinds.len()
            && self.kv_kinds.iter().zip(&dst.kv_kinds).all(|(a, b)| {
                a.id == b.id
                    && a.name == b.name
                    && a.coverage == b.coverage
                    && a.schema.span_spec() == b.schema.span_spec()
                    && a.schema.aligned_payload == b.schema.aligned_payload
                    && (a.coverage == Coverage::Handoff
                        || (a.schema.format == b.schema.format
                            && (a.can_transfer_to(b)
                                || (!a.schema.layout.is_empty()
                                    && !b.schema.layout.is_empty()
                                    && a.schema.layout != b.schema.layout))))
            })
    }
    pub fn same_prefix_layout(&self, other: &Self) -> bool {
        self.kv_kinds.len() == other.kv_kinds.len()
            && self
                .kv_kinds
                .iter()
                .zip(&other.kv_kinds)
                .all(|(a, b)| a.coverage == Coverage::Handoff || a.schema.layout == b.schema.layout)
    }

    pub fn prefix_compatible(&self, dst: &Self) -> bool {
        self.shares_prefix_domain(dst)
            && self
                .kv_kinds
                .iter()
                .zip(&dst.kv_kinds)
                .all(|(a, b)| a.coverage == Coverage::Handoff || a.can_transfer_to(b))
    }
    pub fn handoff_compatible(&self, dst: &Self) -> bool {
        self.model_id == dst.model_id
            && self.vocab_size == dst.vocab_size
            && self.shares_prefix_domain(dst)
            && self
                .handoff_tag()
                .is_some_and(|tag| Some(tag) == dst.handoff_tag())
            && self
                .kv_kinds
                .iter()
                .zip(&dst.kv_kinds)
                .all(|(a, b)| a.can_transfer_to(b))
    }
    pub fn same_handoff_class(&self, dst: &Self) -> bool {
        self.handoff_compatible(dst) && self.compatible_geometry(dst)
    }
}
