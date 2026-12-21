//! Preparation receipts, per-rank validation, and Reattach preservation checks.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::profile::ModeWorkspace;
use crate::protocol::{LocalLimits, OpenError, Plan, StepShape};

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreparePurpose {
    #[default]
    Fresh,
    Reattach,
}

/// Per-rank receipt returned inside `Prepared` after binding, warmup, and graph capture.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RankPrepareReceipt {
    pub rank: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_uuid: Option<[u8; 16]>,
    pub preserved_kv: bool,
    pub mapped_region_bytes: u64,
    pub post_prepare_free_bytes: u64,
    /// `None` means capture evidence unknown; `Some(vec![])` means explicitly no captures.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub captured_shapes: Option<Vec<StepShape>>,
}

/// Response to `ControlRequest::Prepare(plan_id, purpose, binding_digest)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Prepared {
    pub plan_id: u64,
    pub purpose: PreparePurpose,
    pub binding_digest: String,
    pub preserved_kv: bool,
    pub effective_limits: LocalLimits,
    /// Intersected complete shape tuples actually captured across all ranks.
    /// `None` means unknown; `Some(vec![])` means explicitly none captured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub captured_shapes: Option<Vec<StepShape>>,
    /// Shapes running via eager fallback (must be allowed by the selected Plan).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub eager_fallback_shapes: Vec<StepShape>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mode_workspaces: Vec<ModeWorkspace>,
    pub rank_receipts: Vec<RankPrepareReceipt>,
}

impl Prepared {
    /// Validate a `Prepared` receipt against the selected `Plan`, expected purpose,
    /// binding digest, and required rank count / shape policy.
    pub fn validate(
        &self,
        plan: &Plan,
        expected_plan_id: u64,
        expected_purpose: PreparePurpose,
        expected_binding_digest: &str,
    ) -> Result<(), OpenError> {
        if self.plan_id != expected_plan_id {
            return Err(OpenError::Invalid(format!(
                "Prepared plan_id {} != expected {expected_plan_id}",
                self.plan_id
            )));
        }
        if self.purpose != expected_purpose {
            return Err(OpenError::Invalid(format!(
                "Prepared purpose {:?} != expected {expected_purpose:?}",
                self.purpose
            )));
        }
        if self.binding_digest != expected_binding_digest {
            return Err(OpenError::Invalid(
                "Prepared binding_digest does not match bound regions".into(),
            ));
        }
        if expected_purpose == PreparePurpose::Reattach
            && (!self.preserved_kv || self.rank_receipts.iter().any(|r| !r.preserved_kv))
        {
            return Err(OpenError::Invalid(
                "Reattach requires explicit KV preservation receipt on every rank".into(),
            ));
        }
        if self.rank_receipts.len() != plan.identity.world_size as usize {
            return Err(OpenError::Invalid(
                "partial execution group prepare receipt".into(),
            ));
        }
        let mut seen_ranks = vec![false; self.rank_receipts.len()];
        for receipt in &self.rank_receipts {
            if seen_ranks
                .get_mut(receipt.rank as usize)
                .is_none_or(|seen| std::mem::replace(seen, true))
            {
                return Err(OpenError::Invalid(format!(
                    "duplicate or invalid prepare receipt for rank {}",
                    receipt.rank
                )));
            }
        }

        let mut seen_ws_modes = HashSet::new();
        for ws in &self.mode_workspaces {
            if !seen_ws_modes.insert(ws.mode) {
                return Err(OpenError::Invalid(format!(
                    "duplicate mode workspace for {:?}",
                    ws.mode
                )));
            }
        }

        // Strict graph execution requires capture evidence for every selected required shape
        // unless eager fallback was explicitly allowed for that shape.
        if let crate::protocol::ExecutionSpec::Step(ref step_spec) = plan.execution {
            for shape in &step_spec.shapes {
                let captured = self
                    .captured_shapes
                    .as_ref()
                    .is_some_and(|cs| cs.contains(shape));
                let allowed_eager = plan.resources.allow_eager_fallback_shapes.contains(shape)
                    && self.eager_fallback_shapes.contains(shape);
                if plan.resources.strict_graph_capture && !captured && !allowed_eager {
                    return Err(OpenError::Invalid(format!(
                        "strict graph capture missing evidence for required shape {shape:?}"
                    )));
                }
            }
            for fallback in &self.eager_fallback_shapes {
                if !plan
                    .resources
                    .allow_eager_fallback_shapes
                    .contains(fallback)
                {
                    return Err(OpenError::Invalid(format!(
                        "unpermitted eager fallback shape {fallback:?}"
                    )));
                }
            }
        }

        Ok(())
    }
}
