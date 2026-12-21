//! Replica-local batch assembly and execution-mode selection policy.

use crate::planning::{
    Capabilities, ExecMode, InputSource, KindId, StepBatch, StepMember, member_flags,
};

use crate::{BoundaryGrant, MediaInput, SlotRef};
use keel_engine_protocol::SpeculationCosts;
use keel_scheduling::allocation::{ChunkAllocation, ChunkAllocator, ChunkRequest};
use keel_scheduling::kv::{effective_late_tail, prefill_late_rows};
pub(crate) use keel_scheduling::speculative::graph_bucket;
use keel_scheduling::speculative::{promotion_limit, supports_fused, supports_promotion};

#[cfg(test)]
mod grouped_tests;
#[cfg(test)]
mod isolation_tests;

/// Negotiated Step marker for engines that accept excess provisional rows
/// and stop each member at its own generation budget.
pub(crate) const SPEC_BUDGET_TRUNCATION: &str = "vendor.keel.spec_budget_truncation";

pub(crate) const SPEC_DEPTH2_DRAFT: &str = "vendor.keel.spec_depth2_draft";

pub(crate) const FUSED_SPEC_FAST: &str = keel_engine_protocol::FUSED_SPEC_FAST_FEATURE;

pub(crate) fn spec_depth2_marker() -> keel_engine_protocol::ExtensionDescriptor {
    step_marker("spec_depth2_draft")
}

pub(crate) fn fused_spec_fast_marker() -> keel_engine_protocol::ExtensionDescriptor {
    step_marker("fused_spec_fast")
}

pub(crate) fn spec_budget_marker() -> keel_engine_protocol::ExtensionDescriptor {
    step_marker("spec_budget_truncation")
}

pub(crate) fn step_marker(name: &str) -> keel_engine_protocol::ExtensionDescriptor {
    use keel_engine_protocol::{
        ExtensionCardinality, ExtensionDescriptor, ExtensionDirection, ExtensionScope, sha256_hex,
    };
    ExtensionDescriptor {
        namespace: "vendor.keel".into(),
        name: name.into(),
        schema_digest: sha256_hex(format!("vendor.keel.{name}:step:v1").as_bytes()),
        scope: ExtensionScope::Step,
        direction: ExtensionDirection::NodeToEngine,
        cardinality: ExtensionCardinality::Singleton,
        required: true,
        max_bytes: 0,
        control_mutating: false,
        control_fd_arity: (0, 0),
    }
}

/// Lifecycle phase of an active sequence inside `Replica`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Admitting,
    Loading,
    Prefill { next: u64 },
    Running,
    Fenced,
    Released,
}

/// How much context one scheduled member may write during a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Advance {
    /// Prefill `rows` prompt tokens; sample the first output token if `sample` is true.
    Prefill { rows: u32, sample: bool },
    /// Standard single-token decode (or lookahead decode).
    Decode { max_rows: u32 },
    /// Speculative draft generation (`SpecDraft`), writes no committed KV rows yet.
    SpecDraft { width: u16 },
    /// Speculative verification (`SpecVerify`), may commit up to `max_rows` tokens.
    SpecVerify { max_rows: u32 },
}

impl Advance {
    pub(crate) fn rows(self) -> u64 {
        u64::from(match self {
            Self::Prefill { rows, .. } => rows,
            Self::Decode { max_rows } => max_rows,
            Self::SpecDraft { .. } => 0,
            Self::SpecVerify { max_rows } => max_rows,
        })
    }
}

/// One member selected by `BatchPolicy::plan`.
#[derive(Clone, Copy, Debug)]
pub struct MemberPlan {
    pub slot: u32,
    pub advance: Advance,
}

/// Worker-assembled execution step ready for page-table reservation and async submission.
pub struct StepPlan {
    pub step: StepBatch,
    /// Member plans in the exact order of `step.members`.
    pub members: Vec<MemberPlan>,
}

/// How to restore cached prefix state for a sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RestorePlan {
    /// Recompute from input position zero, preserving all shared page write fences.
    Fresh,
    /// Restore a specific state kind, or recompute if it is unavailable.
    Snapshot(KindId),
    /// Restore the complete set of granted boundary kinds at this position.
    AllSnapshots,
    /// Resume at the safe snapshotless cursor, which can precede the boundary.
    Truncate,
}

/// A nonzero prefix cursor and the snapshots valid at exactly that cut.
pub struct PrefixHit<'a> {
    pub position: u64,
    /// The safe replay cursor when declining the offered boundary state.
    pub without_snapshot: u64,
    pub snapshots: &'a [(KindId, SlotRef)],
}

pub use keel_scheduling::{PrefillAssemblyConfig, PrefillRequestDirective};

/// Read-only view of one runnable sequence visible to `BatchPolicy::plan`.
pub struct SeqView<'a> {
    pub id: u64,
    pub slot: u32,
    pub phase: Phase,
    pub committed: u64,
    pub upper: u64,
    pub in_flight: u32,
    /// The sole pending member is a Verify eligible to supply a dependent Draft.
    pub can_chain_draft: bool,
    pub drafted: bool,
    /// Speculative draft width actually produced for this sequence's pending draft buffer (`0` = none).
    pub drafted_width: u16,
    pub has_sampled: bool,
    pub generated: u32,
    pub max_new_tokens: u32,
    pub tokens: &'a [u32],
    pub media: &'a [MediaInput],
    pub prompt_len: u64,
    pub priority: i32,
    pub prefill_only: bool,
    pub wait_ms: u64,
    pub service_age: keel_scheduling::turns::ServiceAge,
    pub prefill_directive: PrefillRequestDirective,
    /// True while an async host-cursor constraint mask is still computing off-path.
    pub constraint_pending: bool,
    /// True when this sequence uses a host-cursor schema program rather than a device Plan.
    pub constraint_host_cursor: bool,
    /// A host-only wave may speculate here. A proposal can still exit the loop.
    pub constraint_in_self_loop: bool,
}

/// Aggregate outcome of one completed `SpecVerify` step for adaptive width control.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VerifyObservation<'a> {
    pub scheduling: keel_engine_protocol::SpeculationHints,
    /// Draft width `K` verified in this step.
    pub width: u16,
    /// Number of verified members contributing to `survived` and `accepted_drafts`.
    pub members: usize,
    /// Count of members accepting at least `j + 1` draft tokens, for `j in 0..5`.
    pub survived: [u32; 5],
    /// Count of members whose effective verify width actually tested draft position `j`
    /// (`eff_k_b > j`). All zeros means uncensored (`members` tested all `j < width`).
    pub tested: [u32; 5],
    /// Total accepted draft tokens across all verified members in this step.
    pub accepted_drafts: u64,
    /// Step wall time in microseconds (`0` if unavailable).
    pub cycle_us: u64,
    /// Mean committed context length (tokens) of the verified batch.
    pub mean_context_tokens: u64,
    /// Maximum committed context length (tokens) of the verified batch.
    pub max_context_tokens: u64,
    /// Counterfactual expected accepted proposals by target verification width.
    pub expected_drafts: Option<&'a std::collections::BTreeMap<u16, f32>>,
    /// Survival probability at the promoted width.
    pub promotion_survival: Option<f32>,
    /// Rounded mean of reported `selected_k + 1` (`0` without usable ragged feedback).
    pub adaptive_vw_used: u16,
}

/// Per-position speculative survival EMA, counterfactual mass EMA, and 3-step hysteresis state.
#[derive(Debug, Clone, Default)]
pub struct SpecAcceptanceTracker {
    scheduling: keel_engine_protocol::SpeculationHints,
    /// Exponentially smoothed probability that draft position `j` (`0`-indexed) survives.
    pub pos_survival_ema: [f32; 5],
    /// Exponentially smoothed verify cycle wall time in microseconds.
    pub cycle_us_ema: f32,
    /// Exponentially smoothed aggregate draft acceptance rate in `[0.0, 1.0]`.
    pub accept_rate_ema: f32,
    /// Mean committed context length (tokens) from the latest observation or draft plan.
    pub mean_context_tokens: u64,
    /// Maximum committed context length (tokens) from the latest observation or draft plan.
    pub max_context_tokens: u64,
    /// Number of completed `SpecVerify` observations ingested.
    pub samples: u64,
    /// Currently active hysteresis-stabilized draft width (`0` = uninitialized).
    pub active_k: u16,
    pending_k: u16,
    pending_streak: u8,
    measured_survival: [Option<f32>; 5],
    measurement_weight: [f32; 5],
    /// Smoothed accepted proposals by target verification width.
    pub expected_ema: std::collections::BTreeMap<u16, f32>,
    /// Smoothed survival at the promoted width.
    pub promotion_ema: Option<f32>,
    /// Currently active hysteresis-stabilized authoritative verify width (`0` = uninitialized).
    pub active_target_vw: u16,
    pending_vw: u16,
    pending_vw_streak: u8,
    /// Hysteresis-stabilized gate for profitable promotions.
    pub promotion_active: bool,
    pending_promotion_gated: Option<bool>,
    pending_promotion_streak: u8,
    last_promotion_bucket: usize,
}

/// Number of consecutive agreeing observations required before changing dynamic `K` or `target_vw`.
const DYNAMIC_SPEC_HYSTERESIS_STEPS: u8 = 3;
/// EMA smoothing for measured survival and cycle timing.
const DYNAMIC_SPEC_EMA_ALPHA: f32 = 0.125;
/// EMA smoothing for counterfactual statistics.
const DYNAMIC_SPEC_CONF_EMA_ALPHA: f32 = 0.25;
/// Minimum expected TPS advantage over full `max_vw` required before shrinking `target_vw`.
/// Protects uniform low-entropy batches from noise-driven downshifts while admitting
/// mixed and high-entropy batches cleanly.
const DYNAMIC_SPEC_VW_DOWNSHIFT_MARGIN: f32 = 1.025;

fn context_scale(cost: &SpeculationCosts, tokens: u64) -> f32 {
    (tokens as f32 / cost.context_unit.max(1) as f32).min(cost.max_context_units as f32)
}

fn cycle_ms(cost: &SpeculationCosts, bucket: usize, width: u16, tokens: u64) -> f32 {
    let members = bucket.max(1) as f32;
    let row = cost.row_ns as f32 + cost.context_row_ns as f32 * context_scale(cost, tokens);
    (cost.base_ns as f32 + members * (cost.member_ns as f32 + f32::from(width) * row)) / 1e6
}

fn marginal_ratio(cost: &SpeculationCosts, k: u16, batch: usize, tokens: u64) -> f32 {
    let Some(&[base, b, l]) = cost.marginal_ppm.get(usize::from(k.saturating_sub(1))) else {
        return 0.0;
    };
    (base as f32
        + b as f32 * (batch as f32 / cost.batch_unit.max(1) as f32).min(2.0)
        + l as f32 * context_scale(cost, tokens))
        / 1e6
}

impl SpecAcceptanceTracker {
    /// Ingest one completed `SpecVerify` observation and update survival EMAs, counterfactual
    /// mass EMAs, and 3-step hysteresis controllers.
    pub fn record(&mut self, obs: VerifyObservation, max_eval_k: u16) {
        self.record_bucket(obs, max_eval_k, obs.members);
    }

    fn record_bucket(&mut self, obs: VerifyObservation, max_eval_k: u16, bucket: usize) {
        if obs.members == 0 || obs.width == 0 || max_eval_k == 0 {
            return;
        }
        self.scheduling = obs.scheduling;
        let observed_w = usize::from(obs.width).min(self.pos_survival_ema.len());
        let has_explicit_tested = obs.tested.iter().any(|&c| c > 0);
        let mut total_tested_positions = 0u64;
        let mut highest_tested_w = 0usize;
        for j in 0..observed_w {
            let tested_j = if has_explicit_tested {
                obs.tested[j]
            } else {
                obs.members as u32
            };
            if tested_j == 0 {
                // Adaptive truncation censored position `j` for the entire batch;
                // never treat untested draft positions as rejections.
                continue;
            }
            highest_tested_w = j + 1;
            total_tested_positions = total_tested_positions.saturating_add(u64::from(tested_j));
            let frac = (obs.survived[j] as f32 / tested_j as f32).clamp(0.0, 1.0);
            let alpha = DYNAMIC_SPEC_EMA_ALPHA;
            let measured = if let Some(prev) = self.measured_survival[j] {
                let weight = self.measurement_weight[j] * (1.0 - alpha) + alpha;
                self.measurement_weight[j] = weight;
                prev + (alpha / weight) * (frac - prev)
            } else {
                self.measurement_weight[j] = 1.0;
                if self.samples == 0 {
                    frac
                } else {
                    let prior = self.pos_survival_ema[j];
                    prior + alpha * (frac - prior)
                }
            };
            self.measured_survival[j] = Some(measured);
            self.pos_survival_ema[j] = if j == 0 {
                measured
            } else {
                measured.min(self.pos_survival_ema[j - 1])
            };
        }
        // A reduced width censors its tail. Ease previously measured positions
        // toward the forecast, without counting predictions as accepted tokens
        // when that position is probed again.
        let tail_start = highest_tested_w.max(1);
        let cond = if tail_start >= 2 && self.pos_survival_ema[tail_start - 2] > 1e-4 {
            (self.pos_survival_ema[tail_start - 1] / self.pos_survival_ema[tail_start - 2])
                .clamp(0.0, 0.98)
        } else {
            self.pos_survival_ema[tail_start - 1].clamp(0.0, 0.98)
        };
        for j in tail_start..self.pos_survival_ema.len() {
            if j < observed_w && has_explicit_tested && obs.tested[j] > 0 {
                continue;
            }
            self.measurement_weight[j] *= 1.0 - DYNAMIC_SPEC_EMA_ALPHA;
            let predicted = self.pos_survival_ema[j - 1] * cond;
            let prior = self.pos_survival_ema[j];
            self.pos_survival_ema[j] = if self.measured_survival[j].is_some() {
                (prior + DYNAMIC_SPEC_EMA_ALPHA * (predicted - prior))
                    .min(self.pos_survival_ema[j - 1])
            } else {
                predicted
            };
        }
        if obs.cycle_us > 0 {
            let cycle = obs.cycle_us as f32;
            if self.cycle_us_ema == 0.0 {
                self.cycle_us_ema = cycle;
            } else {
                self.cycle_us_ema += DYNAMIC_SPEC_EMA_ALPHA * (cycle - self.cycle_us_ema);
            }
        }
        let rate_denom = if total_tested_positions > 0 {
            total_tested_positions as f32
        } else {
            (obs.members as f32 * f32::from(obs.width)).max(1.0)
        };
        let step_rate = (obs.accepted_drafts as f32 / rate_denom).clamp(0.0, 1.0);
        if self.samples == 0 {
            self.accept_rate_ema = step_rate;
        } else {
            self.accept_rate_ema += DYNAMIC_SPEC_EMA_ALPHA * (step_rate - self.accept_rate_ema);
        }
        if obs.mean_context_tokens > 0 {
            self.mean_context_tokens = obs.mean_context_tokens;
        }
        if obs.max_context_tokens > 0 {
            self.max_context_tokens = obs.max_context_tokens;
        }
        self.samples = self.samples.saturating_add(1);

        if let Some(masses) = obs.expected_drafts {
            self.expected_ema
                .retain(|width, _| masses.contains_key(width));
            for (&width, &mass) in masses {
                let ema = self.expected_ema.entry(width).or_insert(mass);
                *ema += DYNAMIC_SPEC_CONF_EMA_ALPHA * (mass - *ema);
            }
            if bucket >= self.scheduling.adaptive_threshold() {
                let max_vw = obs.width.saturating_add(1);
                let desired_vw = self.desired_target_vw(max_vw, bucket, self.mean_context_tokens);
                if self.active_target_vw == 0 {
                    self.active_target_vw = max_vw;
                }
                if desired_vw == self.active_target_vw {
                    self.pending_vw = 0;
                    self.pending_vw_streak = 0;
                } else {
                    if self.pending_vw == desired_vw {
                        self.pending_vw_streak = self.pending_vw_streak.saturating_add(1);
                    } else {
                        self.pending_vw = desired_vw;
                        self.pending_vw_streak = 1;
                    }
                    if self.pending_vw_streak >= DYNAMIC_SPEC_HYSTERESIS_STEPS {
                        self.active_target_vw = desired_vw;
                        self.pending_vw = 0;
                        self.pending_vw_streak = 0;
                    }
                }
            }
        }
        if let Some(survival) = obs.promotion_survival {
            let probability = survival.clamp(0.0, 1.0);
            self.promotion_ema = Some(match self.promotion_ema {
                None => probability,
                Some(prev) => prev + DYNAMIC_SPEC_CONF_EMA_ALPHA * (probability - prev),
            });
        } else {
            // Buckets without a confidence head must follow measured survival
            // and the censored-tail forecast instead of a stale prediction.
            self.promotion_ema = None;
        }
        self.last_promotion_bucket = bucket;
        let want_promotion = self.profitable_promotion(bucket, self.mean_context_tokens);
        if want_promotion == self.promotion_active {
            self.pending_promotion_gated = None;
            self.pending_promotion_streak = 0;
        } else {
            if self.pending_promotion_gated == Some(want_promotion) {
                self.pending_promotion_streak = self.pending_promotion_streak.saturating_add(1);
            } else {
                self.pending_promotion_gated = Some(want_promotion);
                self.pending_promotion_streak = 1;
            }
            if self.pending_promotion_streak >= DYNAMIC_SPEC_HYSTERESIS_STEPS {
                self.promotion_active = want_promotion;
                self.pending_promotion_gated = None;
                self.pending_promotion_streak = 0;
            }
        }

        let eval_cap = max_eval_k.min(self.pos_survival_ema.len() as u16);
        if self.active_k == 0 {
            self.active_k = obs.width.clamp(1, eval_cap);
        }
        let desired = self.desired_width(eval_cap, bucket, self.mean_context_tokens);
        if desired == self.active_k {
            self.pending_k = 0;
            self.pending_streak = 0;
        } else {
            if self.pending_k == desired {
                self.pending_streak = self.pending_streak.saturating_add(1);
            } else {
                self.pending_k = desired;
                self.pending_streak = 1;
            }
            if self.pending_streak >= DYNAMIC_SPEC_HYSTERESIS_STEPS {
                self.active_k = desired;
                self.pending_k = 0;
                self.pending_streak = 0;
            }
        }
    }

    fn profitable_promotion(&self, bucket: usize, context: u64) -> bool {
        let Some(cost) = self.scheduling.costs else {
            return false;
        };
        let k = self.scheduling.promoted_width;
        if !(2..=self.pos_survival_ema.len() as u16).contains(&k) {
            return false;
        }
        let idx = usize::from(k - 1);
        let emit = 1.0 + self.pos_survival_ema[..idx].iter().sum::<f32>();
        let marginal = |n, ctx| {
            let base = cycle_ms(&cost, n, k, ctx);
            (cycle_ms(&cost, n, k + 1, ctx) - base) / base
        };
        let ratio = cost.promotion_ppm as f32 / 1e6 + marginal(bucket, context)
            - marginal(cost.promotion_reference_members as usize, 0);
        self.promotion_ema.unwrap_or(self.pos_survival_ema[idx]) > emit * ratio
    }

    /// Pick the most productive target width at the padded batch size.
    pub fn desired_target_vw(&self, max_vw: u16, batch_size: usize, mean_ctx_tokens: u64) -> u16 {
        let cap = max_vw;
        let Some(&full_mass) = self.expected_ema.get(&cap) else {
            return cap;
        };
        let Some(cost) = self.scheduling.costs else {
            return cap;
        };
        let full_tps =
            (1.0 + full_mass) / cycle_ms(&cost, batch_size, cap, mean_ctx_tokens).max(0.1);
        let mut best_vw = cap;
        let mut best_tps = full_tps;
        for (&vw, &m_per_req) in self.expected_ema.range(..cap) {
            if vw < 2 {
                continue;
            }
            let expected_emit = 1.0 + m_per_req;
            let t_ms = cycle_ms(&cost, batch_size, vw, mean_ctx_tokens);
            let tps = expected_emit / t_ms.max(0.1);
            if tps >= full_tps * DYNAMIC_SPEC_VW_DOWNSHIFT_MARGIN && tps > best_tps {
                best_tps = tps;
                best_vw = vw;
            }
        }
        best_vw
    }

    /// Evaluate marginal utility within the declared draft limits.
    pub fn desired_width(&self, max_k: u16, batch_size: usize, mean_ctx_tokens: u64) -> u16 {
        let cap = max_k.min(self.pos_survival_ema.len() as u16);
        let Some(cost) = self.scheduling.costs else {
            return cap;
        };
        if cap <= cost.min_width {
            return cap;
        }
        let mut k = cap;
        while k > cost.min_width {
            let idx = usize::from(k - 1);
            let mut expected_prev = 1.0f32;
            for j in 0..idx {
                expected_prev += self.pos_survival_ema[j];
            }
            let marginal_gain = self.pos_survival_ema[idx] / expected_prev;
            let marginal_cost = marginal_ratio(&cost, k, batch_size, mean_ctx_tokens);
            if marginal_gain < marginal_cost {
                k -= 1;
            } else {
                break;
            }
        }
        k
    }

    /// Smoothed acceptance rate in permille (`0..=1000`), or `None` before the first observation.
    pub fn accept_rate_permille(&self) -> Option<u16> {
        (self.samples > 0).then(|| (self.accept_rate_ema.clamp(0.0, 1.0) * 1000.0).round() as u16)
    }
}

/// Scheduling snapshot visible to `BatchPolicy::plan`.
pub struct SchedView<'a> {
    pub caps: &'a Capabilities,
    pub ready: &'a [SeqView<'a>],
    pub in_flight_steps: usize,
}

/// Auxiliary work independent of token sequence slots.
#[derive(Debug, Clone, Copy)]
pub struct AuxDemand {
    pub component: &'static str,
    pub items: usize,
    pub cost: u64,
    pub output_units: u64,
    pub text_ready: usize,
    pub decode_ready: usize,
    pub target_items: usize,
    pub max_cost: u64,
    pub rounds_waited: u32,
    pub urgent: bool,
    pub tpot_us: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionRound {
    Text,
    Auxiliary { budget: u64 },
}

impl AuxDemand {
    pub fn choose(self) -> ExecutionRound {
        if !self.urgent
            && self.text_ready > 0
            && (self.items < self.target_items
                || (self.decode_ready > 0 && self.rounds_waited == 0))
        {
            return ExecutionRound::Text;
        }
        // Leave room for a text round under decode pressure. A single
        // admissible item can exceed the soft cap to ensure progress.
        let budget = if self.decode_ready > 0 {
            self.max_cost / self.target_items.max(1) as u64
        } else {
            self.max_cost
        };
        ExecutionRound::Auxiliary { budget }
    }
}

/// Launch limits that may be restored after a temporary override.
#[derive(Clone, Copy)]
pub struct BatchLimits {
    pub prefill_chunk: u32,
    pub max_batch_members: u32,
    pub allow_mixed: bool,
    pub lookahead: bool,
}

/// Pluggable replica-local batch assembly & execution mode selection policy.
pub trait BatchPolicy: Send {
    fn prefill_coalesce_window(&self) -> std::time::Duration {
        std::time::Duration::from_millis(2)
    }

    /// True when another loading request could still enlarge an idle prompt batch.
    fn prefill_has_room(&self, view: &SchedView<'_>) -> bool {
        prefill_demand(
            view.ready.iter(),
            view.caps,
            self.prefill_chunk_hint(),
            0,
            view.caps.max_batch_tokens as usize,
        )
        .has_room
    }

    /// Policies without adjustable batch limits explicitly decline this extension.
    fn runtime_limits(&self) -> Option<BatchLimits> {
        None
    }
    fn apply_runtime_limits(&mut self, _limits: BatchLimits) {}

    /// Choose between one auxiliary round and text assembly. The component
    /// enforces the configured starvation bound even under custom policies.
    fn select_round(&mut self, demand: AuxDemand) -> ExecutionRound {
        demand.choose()
    }

    /// Configure the model's minimum positional footprint independently of K.
    fn set_draft_block_rows(&mut self, _rows: u32) {}

    fn plan(&mut self, view: &SchedView<'_>) -> Option<StepPlan>;

    /// Optional expansion must fit the shared staging capacity. Initial members
    /// still go through normal component validation and per-request errors.
    fn plan_with_refill_limit(&mut self, view: &SchedView<'_>, _rows: u32) -> Option<StepPlan> {
        self.plan(view)
    }

    /// Reserve the first turn within a tier and phase. Preserve paired Verify
    /// and existing pipeline dependencies. Called only with unserved imports.
    fn resumed_priority(&self, ready: &mut Vec<SeqView<'_>>, resumed: &[u64]) {
        if resumed.is_empty() {
            return;
        }
        // A wave of imports can span the entire replica. Index both lookups
        // without changing the order presented to the batch policy.
        let mut ids = resumed.to_vec();
        ids.sort_unstable();
        let tier = |s: &SeqView<'_>| (s.priority, s.phase == Phase::Running);
        let mut tiers: Vec<_> = ready
            .iter()
            .filter(|s| ids.binary_search(&s.id).is_ok())
            .map(tier)
            .collect();
        tiers.sort_unstable();
        tiers.dedup();
        ready.retain(|s| {
            s.drafted
                || s.in_flight != 0
                || ids.binary_search(&s.id).is_ok()
                || tiers.binary_search(&tier(s)).is_err()
        });
    }

    /// The retained members may differ from the plan after page checks.
    fn on_submitted(&mut self, _step: &crate::SubmittedStep<'_>) {}

    /// Marks the planned turn as a split draft turn when host-side suffix staging
    /// rewrites a fused speculative step into `SpecDraft` or `SpecVerify`.
    fn on_draft_turn_rewritten(&mut self) {}

    /// No execution took place. Discard the outstanding selection, if any.
    fn on_not_submitted(&mut self) {}

    /// Result of an accepted Prefill chunk. An aborted chunk may have used GPU
    /// time, but does not represent successful work for downstream consumers.
    fn on_prefill_result(&mut self, _chunk: ChunkAllocation, _completed: bool) {}

    /// Observe the aggregate outcome of one completed `SpecVerify` step.
    fn on_verify_result(&mut self, _obs: VerifyObservation) {}

    /// Padding affects execution cost but never the survival denominator.
    fn on_verify_bucket(&mut self, obs: VerifyObservation, _bucket: usize) {
        self.on_verify_result(obs);
    }

    /// Discard measurements when the engine session ends.
    fn reset_spec_observations(&mut self) {}

    /// Maximum draft width to reserve before planning a new wave.
    fn reservation_width(&self, _caps: &Capabilities) -> u16 {
        self.spec_width_hint()
    }

    /// Live effective speculative width selected by the policy (`0` if disabled or unobserved).
    fn live_spec_width(&self) -> u16 {
        0
    }

    /// Live smoothed draft acceptance rate in permille (`0..=1000`), or `None` before observations.
    fn live_accept_rate_permille(&self) -> Option<u16> {
        None
    }

    /// Select the action for a prefix-only hit, including fallback after an
    /// optional snapshot transfer failed. A handoff or an explicitly admitted
    /// checkpoint already specifies its required state and bypasses this hook.
    fn resume(&mut self, _seq: &SeqView<'_>, hit: &PrefixHit<'_>) -> RestorePlan {
        if hit.snapshots.is_empty() {
            RestorePlan::Truncate
        } else {
            RestorePlan::AllSnapshots
        }
    }

    /// Boundary kinds required at the selected prefix truncation point during admission.
    fn required_boundary(&self, _caps: &Capabilities) -> Vec<KindId> {
        Vec::new()
    }

    /// Periodic/final Boundary snapshot slot reservation plan during admission.
    fn boundary_grant(&self, _caps: &Capabilities, _prompt_pages: u32) -> Option<BoundaryGrant> {
        None
    }

    /// Updates runtime prefill assembly parameters when supported by the policy.
    fn set_prefill_assembly_config(&mut self, _cfg: PrefillAssemblyConfig) {}

    fn set_prefill_share_barrier(&mut self, _enabled: bool) {}

    fn prefill_share_barrier(&self) -> bool {
        true
    }

    /// Hint for the policy's per-step prefill chunk cap (`0` = unbounded / `max_batch_tokens`).
    fn prefill_chunk_hint(&self) -> u32 {
        0
    }

    /// Configured batch-size thresholds and draft widths for capacity planning.
    fn adaptive_spec_widths(&self) -> &[(usize, u16)] {
        &[]
    }

    /// Check the configured bucket order and largest verification row count.
    fn valid_spec_schedule(&self, max_batch_tokens: u32) -> bool {
        let adaptive = self.adaptive_spec_widths();
        let fixed = if adaptive.is_empty() {
            self.spec_width_hint()
        } else {
            0
        };
        let schedule = keel_scheduling::SpecSchedule { fixed, adaptive };
        schedule.validate(max_batch_tokens).is_ok()
            && schedule.max_width() == self.spec_width_hint()
    }

    /// Hint for the policy's speculative draft width (`0` = speculation disabled).
    fn spec_width_hint(&self) -> u16 {
        0
    }
}

/// Automatic Late-row budget. Other values select a fixed cap (zero disables it).
pub const DEFAULT_MAX_PREFILL_LATE_ROWS: u32 = 2048;
struct PrefillDemand {
    late_limit: usize,
    has_room: bool,
}

/// Measure the rows eligible for the next launch, excluding cached positions.
/// A launch dominated by Late work is kept whole. Only page-aligned
/// Early chunks count as potential backfill.
fn prefill_demand<'a>(
    ready: impl Iterator<Item = &'a SeqView<'a>>,
    caps: &Capabilities,
    chunk: u32,
    configured: u32,
    budget: usize,
) -> PrefillDemand {
    let tail = effective_late_tail(caps);
    let chunked = caps.supports_mode(ExecMode::ChunkedPrefill);
    let target = if chunk > 0 {
        budget.min(chunk as usize)
    } else {
        budget
    };
    let page = caps.page_tokens.max(1) as usize;
    let mut early = 0usize;
    let mut oversized_early = 0usize;
    let mut tokens = 0usize;
    let mut late = 0usize;
    let mut base_tokens = 0usize;
    let mut mixed_tokens = 0usize;
    let mut mixed_late = 0usize;
    for s in ready {
        let Phase::Prefill { next } = s.phase else {
            continue;
        };
        let start = next.max(s.upper);
        let remaining = s.prompt_len.saturating_sub(start) as usize;
        let cap = if chunked {
            target.min(
                s.prefill_directive
                    .max_chunk_tokens
                    .filter(|&n| n > 0)
                    .unwrap_or(u32::MAX) as usize,
            )
        } else {
            budget
        };
        let rows = remaining.min(cap);
        let cost = prefill_late_rows(start, rows, s.prompt_len, tail);
        tokens = tokens.saturating_add(rows);
        late = late.saturating_add(cost);
        if late <= DEFAULT_MAX_PREFILL_LATE_ROWS as usize {
            base_tokens = base_tokens.saturating_add(rows);
        }
        let mut backfill = 0;
        if chunked
            && tail > 0
            && (remaining.saturating_sub(tail as usize) > tail as usize || rows < remaining)
        {
            let room = remaining.saturating_sub(tail as usize).min(rows);
            backfill = align_prefill_chunk_end(start, room, remaining, page);
            if backfill < page {
                backfill = 0;
            }
            early = early.saturating_add(backfill);
            if remaining >= budget || rows < remaining {
                oversized_early = oversized_early.saturating_add(backfill);
            }
        }
        if backfill == 0 && mixed_late + cost <= 1024 {
            mixed_late += cost;
            mixed_tokens += rows;
        }
    }
    let mut limit = configured as usize;
    let fits_single_step = tokens <= budget && late <= limit;
    let backfill = !fits_single_step
        && oversized_early > 0
        && oversized_early.saturating_add(mixed_tokens) >= budget;
    if configured == DEFAULT_MAX_PREFILL_LATE_ROWS && tail > 0 {
        if backfill {
            limit = limit.min(1024);
        } else if early == 0 && base_tokens < budget {
            limit = (limit * 2).min(4096).min(budget);
        }
    }
    PrefillDemand {
        late_limit: limit,
        has_room: tokens > 0 && tokens < target && (limit == 0 || late < limit),
    }
}

/// Follow one physical slot across Draft, Decode and changes in tail eligibility.
/// New arrivals behind the cursor must wait for it to wrap.
#[derive(Debug, Default, Clone)]
struct PriorityRotation {
    next: u32,
    bypasses: u8,
    pending: Option<u32>,
}

impl PriorityRotation {
    fn consider(&mut self, slot: u32) {
        if self
            .pending
            .is_none_or(|prev| slot.wrapping_sub(self.next) < prev.wrapping_sub(self.next))
        {
            self.pending = Some(slot);
        }
    }

    fn due(&self) -> Option<u32> {
        self.pending.filter(|_| self.bypasses >= 3)
    }

    fn reserve(&self, sorted: &mut [&SeqView<'_>], limit: usize) {
        if limit > 0
            && let Some(slot) = self.due()
            && let Some(index) = sorted.iter().position(|s| s.slot == slot)
        {
            // Variable-width Decode can consume the row budget before the last seat.
            sorted.swap(index, 0);
        }
    }

    fn submitted(&mut self, members: &[crate::MemberView], paired: bool) {
        let slot = if paired {
            // A mixed suffix hit is absent from the compacted neural Draft.
            if self.bypasses == 0 {
                return;
            }
            self.next
        } else if let Some(slot) = self.pending.take() {
            slot
        } else {
            return;
        };
        if members
            .iter()
            .any(|m| m.slot == slot && m.input_source != InputSource::Tokens)
        {
            self.next = slot.wrapping_add(1);
            self.bypasses = 0;
        } else if !paired {
            self.next = slot;
            self.bypasses = self.bypasses.saturating_add(1);
        }
    }
}

/// Service history of accepted text batches. Each replica owns one cursor.
/// Replanning, rejected commands and control-only tickets do not advance it.
#[derive(Debug, Default, Clone)]
pub struct TextProgress {
    decode_due: bool,
    whole_due: bool,
    pending_whole: bool,
    next_whole_slot: u32,
    last_verify: bool,
    // Split tails earn a turn only on successful submission.
    tails_due: bool,
    pending_split: bool,
    pending_draft: bool,
    pending_chain: bool,
    waves_since_host: u8,
    pending_host_turn: bool,
    pending_anchor: Option<u32>,
    last_host_turn: bool,
    next_host_slot: u32,
    direct_verify: bool,
    next_decode_slot: Option<u32>,
    next_draft_slot: Option<u32>,
    rotation: PriorityRotation,
    pending_spec_turn: bool,
    allocator: Option<Box<ChunkAllocator>>,
}

impl TextProgress {
    fn submitted(&mut self, members: &[crate::MemberView]) {
        let Some(last) = members.last() else { return };
        // Mixed plans pack explicit prompt rows before the Decode suffix.
        // Page-table validation may remove either side before submission.
        self.decode_due = last.input_source == InputSource::Tokens;
        if members[0].input_source == InputSource::Tokens {
            if self.whole_due && !self.pending_whole {
                self.next_whole_slot = members[0].slot.wrapping_add(1);
            }
            self.whole_due = self.pending_whole;
        }
        self.last_verify = last.input_source == InputSource::UseDraftBuffer
            || (last.input_source == InputSource::UseLastSampled
                && last.spec_width > 0
                && !self.pending_draft);
        self.direct_verify = self.last_verify && self.pending_spec_turn;
        self.last_host_turn =
            self.pending_host_turn && last.input_source == InputSource::UseLastSampled;
        if self.pending_anchor == Some(last.slot) {
            self.next_host_slot = last.slot.wrapping_add(1);
        } else if self.last_host_turn {
            self.waves_since_host = 0;
            self.next_host_slot = last.slot.wrapping_add(1);
            self.rotation.submitted(members, false);
            return;
        }
        if self.pending_spec_turn && last.spec_width > 0 {
            self.waves_since_host = self.waves_since_host.saturating_add(1);
        }
        // A complete host proposal can submit Verify on the draft turn.
        if last.input_source == InputSource::UseLastSampled
            || (self.last_verify && self.pending_draft)
        {
            // Only open rounds rotate past waiting peers, including fused drafts.
            if !self.pending_chain {
                let next = Some(last.slot.wrapping_add(1));
                if self.pending_spec_turn {
                    self.next_draft_slot = next;
                } else {
                    self.next_decode_slot = next;
                }
                self.rotation.submitted(members, false);
            }
            self.tails_due = self.pending_split && last.spec_width > 0;
        } else if self.last_verify {
            self.rotation.submitted(members, true);
        }
    }

    fn decode_rank(&self, seq: &SeqView<'_>) -> u32 {
        // Rotation in physical slot order keeps new short streams from
        // overtaking a long stream indefinitely under a tight graph bucket.
        self.next_decode_slot
            .map_or(seq.generated, |next| seq.slot.wrapping_sub(next))
    }
}

/// General replica-local batching policy supporting Prefill, ChunkedPrefill, Decode,
/// Mixed batching, asynchronous Lookahead Decode, and optional SpecDraft/SpecVerify.
#[derive(Debug, Clone)]
pub struct DefaultPolicy {
    /// Maximum prompt tokens per prefill chunk (`0` = no chunking, bounded by `max_batch_tokens`).
    pub prefill_chunk: u32,
    /// Maximum number of members per step (`0` = `caps.max_seqs`).
    pub max_batch_members: u32,
    /// Whether to combine Prefill and Decode members into `ExecMode::Mixed`.
    pub allow_mixed: bool,
    /// Speculative draft width (`0` disables speculation unless `adaptive_spec_widths` is set).
    pub spec_width: u16,
    /// Positions needed by a fixed-size draft backbone, including the anchor.
    pub draft_block_rows: u32,
    /// Optional batch-adaptive speculative width schedule as `(max_batch_size, width)` tiers
    /// sorted ascending by `max_batch_size` (e.g. `[(64, 4), (256, 3), (512, 2)]`).
    /// When non-empty, `SpecDraft` selects the first tier with `batch_size <= max_batch_size`,
    /// or `0` (falling back to standard `Decode`) when `batch_size` exceeds all tiers.
    pub adaptive_spec_widths: Vec<(usize, u16)>,
    /// Enable acceptance-aware and context-aware dynamic `K` adjustment within precaptured bounds.
    pub dynamic_spec_width: bool,
    /// Live per-position survival EMA and hysteresis controller for dynamic `K`.
    pub spec_acceptance: SpecAcceptanceTracker,
    /// Whether to allow queuing lookahead decode steps while a prior step is still in flight.
    pub lookahead: bool,
    /// Maximum idle delay when another prompt is already loading.
    pub prefill_coalesce_window: std::time::Duration,
    /// 2048 selects automatic sizing, zero disables the cap, other values are fixed.
    pub max_prefill_late_rows: u32,
    /// Rolling cost window and physical packing limits.
    pub prefill_assembly: PrefillAssemblyConfig,
    /// Enforce inter-group Prefill share ratios when assembling ragged steps.
    pub prefill_share_barrier: bool,
    pub progress: TextProgress,
}

impl Default for DefaultPolicy {
    fn default() -> Self {
        Self {
            prefill_chunk: 0,
            max_batch_members: 0,
            allow_mixed: true,
            spec_width: 0,
            draft_block_rows: 0,
            adaptive_spec_widths: Vec::new(),
            dynamic_spec_width: true,
            spec_acceptance: SpecAcceptanceTracker::default(),
            lookahead: true,
            prefill_coalesce_window: std::time::Duration::from_millis(2),
            max_prefill_late_rows: DEFAULT_MAX_PREFILL_LATE_ROWS,
            prefill_assembly: PrefillAssemblyConfig::default(),
            prefill_share_barrier: true,
            progress: TextProgress::default(),
        }
    }
}

impl BatchPolicy for DefaultPolicy {
    fn prefill_coalesce_window(&self) -> std::time::Duration {
        self.prefill_coalesce_window
    }

    fn prefill_has_room(&self, view: &SchedView<'_>) -> bool {
        prefill_demand(
            view.ready.iter(),
            view.caps,
            self.prefill_chunk,
            self.max_prefill_late_rows,
            view.caps.max_batch_tokens as usize,
        )
        .has_room
    }

    fn set_draft_block_rows(&mut self, rows: u32) {
        self.draft_block_rows = rows;
    }

    fn runtime_limits(&self) -> Option<BatchLimits> {
        Some(BatchLimits {
            prefill_chunk: self.prefill_chunk,
            max_batch_members: self.max_batch_members,
            allow_mixed: self.allow_mixed,
            lookahead: self.lookahead,
        })
    }
    fn apply_runtime_limits(&mut self, limits: BatchLimits) {
        self.prefill_chunk = limits.prefill_chunk;
        self.max_batch_members = limits.max_batch_members;
        self.allow_mixed = limits.allow_mixed;
        self.lookahead = limits.lookahead;
    }

    fn plan(&mut self, view: &SchedView<'_>) -> Option<StepPlan> {
        self.plan_core(view, None, view.caps.max_batch_tokens)
    }

    fn plan_with_refill_limit(&mut self, view: &SchedView<'_>, rows: u32) -> Option<StepPlan> {
        self.plan_core(view, None, rows)
    }

    fn on_submitted(&mut self, step: &crate::SubmittedStep<'_>) {
        self.progress.submitted(step.members);
        if let Some(groups) = &mut self.progress.allocator {
            groups.submitted_rows(
                step.members
                    .iter()
                    .filter(|m| m.input_source == InputSource::Tokens)
                    .map(|m| (m.req, m.tokens_len)),
            );
        }
    }

    fn on_draft_turn_rewritten(&mut self) {
        self.progress.pending_draft = true;
    }

    fn on_not_submitted(&mut self) {
        self.progress.pending_whole = false;
        self.progress.pending_split = false;
        self.progress.pending_draft = false;
        self.progress.pending_chain = false;
        self.progress.pending_host_turn = false;
        self.progress.pending_anchor = None;
        self.progress.pending_spec_turn = false;
        self.progress.rotation.pending = None;
        if let Some(groups) = &mut self.progress.allocator {
            groups.discard();
        }
    }

    fn on_verify_result(&mut self, obs: VerifyObservation) {
        self.on_verify_bucket(obs, obs.members);
    }

    fn on_verify_bucket(&mut self, obs: VerifyObservation, bucket: usize) {
        if !self.dynamic_spec_width || self.spec_width_hint() == 0 {
            return;
        }
        let table_k = self
            .spec_schedule()
            .effective_width(obs.members.max(1), u32::MAX, None);
        let max_eval_k = if bucket <= obs.scheduling.promotion_max_members as usize
            && table_k.saturating_add(1) == obs.scheduling.promoted_width
        {
            obs.scheduling.promoted_width
        } else {
            table_k.max(obs.width)
        };
        self.spec_acceptance.record_bucket(obs, max_eval_k, bucket);
    }

    fn reset_spec_observations(&mut self) {
        self.spec_acceptance = SpecAcceptanceTracker::default();
        self.progress = TextProgress::default();
    }

    fn reservation_width(&self, caps: &Capabilities) -> u16 {
        let hint = self.spec_width_hint();
        if self.dynamic_spec_width
            && hint.saturating_add(1) == caps.scheduling.promoted_width
            && supports_promotion(caps, 1)
        {
            caps.scheduling.promoted_width
        } else {
            hint
        }
    }

    fn live_spec_width(&self) -> u16 {
        if self.dynamic_spec_width && self.spec_acceptance.samples > 0 {
            self.spec_acceptance.active_k
        } else {
            self.spec_width_hint()
        }
    }

    fn live_accept_rate_permille(&self) -> Option<u16> {
        self.spec_acceptance.accept_rate_permille()
    }

    fn set_prefill_assembly_config(&mut self, cfg: PrefillAssemblyConfig) {
        self.prefill_assembly = cfg;
    }

    fn set_prefill_share_barrier(&mut self, enabled: bool) {
        self.prefill_share_barrier = enabled;
    }

    fn prefill_share_barrier(&self) -> bool {
        self.prefill_share_barrier
    }

    fn prefill_chunk_hint(&self) -> u32 {
        self.prefill_chunk
    }

    fn adaptive_spec_widths(&self) -> &[(usize, u16)] {
        &self.adaptive_spec_widths
    }

    fn valid_spec_schedule(&self, max_batch_tokens: u32) -> bool {
        self.spec_schedule().validate(max_batch_tokens).is_ok()
    }

    fn spec_width_hint(&self) -> u16 {
        self.spec_schedule().max_width()
    }
}

/// A worker chooses the number of rows to spend on each eligible prompt.
/// Step construction and all engine hard limits stay in DefaultPolicy.
pub trait PrefillAllocator {
    fn allocate(
        &mut self,
        tokens: u32,
        max_members: usize,
        page_tokens: u32,
        ready: &[ChunkRequest],
    ) -> Vec<ChunkAllocation>;
}

// A bucket shared by several widths only proves capture for the widths
// present in the rank intersection. Keep a sorted local index for lookups.
pub(crate) const CAPTURED_SPEC: &str = "keel_local_captured_spec";

fn capture_key(mode: ExecMode, members: u32, width: u16) -> u64 {
    (u64::from(mode.to_wire()) << 48) | (u64::from(members) << 16) | u64::from(width)
}

fn captured_spec(caps: &Capabilities, mode: ExecMode, batch: usize, width: u16) -> bool {
    let Some(keys) = caps.extensions[CAPTURED_SPEC].as_array() else {
        return true;
    };
    let members = if mode == ExecMode::Decode {
        keel_scheduling::speculative::fused_bucket(caps, batch)
    } else {
        graph_bucket(caps, mode, batch)
    };
    captured_physical(keys, mode, members as u32, width)
}

fn captured_physical(keys: &[serde_json::Value], mode: ExecMode, members: u32, width: u16) -> bool {
    let key = capture_key(mode, members, width);
    keys.binary_search_by_key(&key, |v| v.as_u64().unwrap_or_default())
        .is_ok()
}

fn snap_captured_spec_width(caps: &Capabilities, batch: usize, preferred: u16, ceil_k: u16) -> u16 {
    let Some(keys) = caps.extensions[CAPTURED_SPEC].as_array() else {
        return preferred;
    };
    if preferred == 0 {
        return preferred;
    }
    // Search only captured widths in this bucket. Even a u16::MAX ceiling
    // must cost no more than the size of the negotiated shape index.
    let select = |mode, members, eligible: &dyn Fn(u16) -> bool| {
        let first = capture_key(mode, members, 1);
        let last = capture_key(mode, members, ceil_k);
        let start = keys.partition_point(|v| v.as_u64().unwrap_or_default() < first);
        let mut smaller = None;
        for key in &keys[start..] {
            let key = key.as_u64().unwrap_or_default();
            if key > last {
                break;
            }
            let width = key as u16;
            if eligible(width) {
                if width >= preferred {
                    return Some(width);
                }
                smaller = Some(width);
            }
        }
        smaller
    };
    let draft = graph_bucket(caps, ExecMode::SpecDraft, batch) as u32;
    let verify = graph_bucket(caps, ExecMode::SpecVerify, batch) as u32;
    if let Some(w) = select(ExecMode::SpecDraft, draft, &|w| {
        captured_physical(keys, ExecMode::SpecVerify, verify, w)
    }) {
        return w;
    }
    if supports_fused(caps, batch) && caps.supports_mode(ExecMode::Decode) {
        let fused = keel_scheduling::speculative::fused_bucket(caps, batch) as u32;
        return select(ExecMode::Decode, fused, &|_| true).unwrap_or(preferred);
    }
    preferred
}

pub(crate) fn index_captured_spec(
    caps: &mut Capabilities,
    shapes: &[keel_engine_protocol::StepShape],
) {
    if !caps.has_feature(crate::planning::PADDED_STEP_BUCKETS_V1) {
        return;
    }
    let mut keys = Vec::new();
    for s in shapes {
        if s.spec_width == 0
            || s.member_count == 0
            || s.member_count > caps.max_seqs
            || s.token_rows > caps.max_batch_tokens
        {
            continue;
        }
        let rows = u32::from(s.spec_width) + u32::from(s.mode != ExecMode::SpecDraft);
        if s.member_count.checked_mul(rows) == Some(s.token_rows) {
            keys.push(capture_key(s.mode, s.member_count, s.spec_width));
        }
    }
    keys.sort_unstable();
    keys.dedup();
    if !shapes.is_empty() {
        caps.extensions[CAPTURED_SPEC] = keys.into();
    } else if let Some(map) = caps.extensions.as_object_mut() {
        map.remove(CAPTURED_SPEC);
    }
}

/// Project physical member buckets once, keeping token rows out of the batch axis.
pub(crate) fn project_graph_buckets(
    caps: &mut Capabilities,
    shapes: &[keel_engine_protocol::StepShape],
) {
    if !caps.has_feature(crate::planning::PADDED_STEP_BUCKETS_V1) {
        return;
    }
    let promoted = caps.scheduling.promoted_width;
    let mut fast_limit = promotion_limit(caps);
    if let Some(obj) = caps.extensions.as_object_mut() {
        obj.remove("fused_spec_buckets");
    }
    let mut fused = shapes
        .iter()
        .filter(|s| s.mode == ExecMode::Decode && s.spec_width > 0 && s.member_count > 0)
        .map(|s| s.member_count)
        .collect::<Vec<_>>();
    fused.sort_unstable();
    fused.dedup();
    if !fused.is_empty() {
        caps.extensions["fused_spec_buckets"] = fused.into();
    }
    for mode in [ExecMode::SpecDraft, ExecMode::SpecVerify, ExecMode::Decode] {
        let mut rows = Vec::new();
        let mut contexts = Vec::new();
        let mut eligible = std::collections::BTreeSet::new();
        for shape in shapes.iter().filter(|s| {
            s.mode == mode && s.member_count > 0 && (mode != ExecMode::Decode || s.spec_width == 0)
        }) {
            rows.push(shape.member_count);
            contexts.push(shape.context_class);
            if promoted > 0
                && shape.spec_width == promoted
                && shape
                    .member_count
                    .checked_mul(u32::from(promoted) + u32::from(mode == ExecMode::SpecVerify))
                    == Some(shape.token_rows)
            {
                eligible.insert(shape.member_count);
            }
        }
        rows.sort_unstable();
        rows.dedup();
        if mode != ExecMode::Decode {
            // Every smaller drain bucket must also accept the promoted width.
            let limit = rows
                .iter()
                .take_while(|&&n| eligible.contains(&n))
                .last()
                .copied()
                .unwrap_or(0);
            fast_limit = fast_limit.min(limit as usize);
        }
        // The session projection contains token rows, including fused Decode.
        caps.buckets.retain(|b| b.mode != mode);
        if !rows.is_empty() {
            contexts.sort_unstable();
            contexts.dedup();
            caps.buckets.push(crate::planning::StepBucket {
                mode,
                rows,
                contexts,
            });
        }
    }
    caps.scheduling.promotion_max_members = fast_limit as u32;
    caps.scheduling.unconditional_members =
        caps.scheduling.unconditional_members.min(fast_limit as u32);
}

impl DefaultPolicy {
    fn spec_schedule(&self) -> keel_scheduling::SpecSchedule<'_> {
        keel_scheduling::SpecSchedule {
            fixed: self.spec_width,
            adaptive: &self.adaptive_spec_widths,
        }
    }

    pub fn effective_spec_width(&self, caps: &Capabilities, batch_size: usize) -> u16 {
        self.width_for_context(caps, batch_size, self.spec_acceptance.mean_context_tokens)
    }

    fn width_for_context(&self, caps: &Capabilities, batch_size: usize, context: u64) -> u16 {
        let ceil_k = self.spec_schedule().effective_width(
            batch_size,
            caps.max_batch_tokens,
            caps.max_spec_tokens(),
        );
        if ceil_k == 0 {
            return 0;
        }
        let bucket = graph_bucket(caps, ExecMode::SpecVerify, batch_size);
        let ceil_k = if self.adaptive_spec_widths.is_empty() {
            ceil_k
        } else {
            let rows = caps.max_batch_tokens as usize / bucket.max(1);
            (ceil_k as usize).min(rows.saturating_sub(1)) as u16
        };
        if !self.dynamic_spec_width || ceil_k == 0 {
            return ceil_k;
        }
        if caps.scheduling.costs.is_none() && caps.scheduling.promoted_width == 0 {
            return snap_captured_spec_width(caps, batch_size, ceil_k, ceil_k);
        }
        let tracker = &self.spec_acceptance;
        let promoted = caps.scheduling.promoted_width;
        if promoted > 1
            && (ceil_k == promoted - 1 || ceil_k == promoted)
            && supports_promotion(caps, batch_size)
            && (bucket <= caps.scheduling.unconditional_members as usize
                || (tracker.promotion_active
                    && (tracker.last_promotion_bucket == bucket
                        || tracker.profitable_promotion(bucket, context))))
        {
            return snap_captured_spec_width(caps, batch_size, promoted, promoted);
        }
        // A live EMA or configured ceiling cannot override a missing graph.
        let ceil_k = if promoted > 1 && ceil_k == promoted {
            promoted - 1
        } else {
            ceil_k
        };
        if ceil_k == 0 {
            return 0;
        }
        // Keep the full proposal pool when the engine allocates Verify rows.
        if (bucket >= caps.scheduling.adaptive_threshold()
            && caps.has_feature(keel_engine_protocol::ADAPTIVE_VERIFY_VW_FEATURE))
            || self.spec_acceptance.active_k == 0
            || usize::from(ceil_k) > tracker.pos_survival_ema.len()
        {
            return snap_captured_spec_width(caps, batch_size, ceil_k, ceil_k);
        }
        let k = self.spec_acceptance.active_k.clamp(1, ceil_k);
        let k = if k == promoted && !supports_promotion(caps, batch_size) {
            promoted - 1
        } else {
            k
        };
        snap_captured_spec_width(caps, batch_size, k, ceil_k)
    }

    /// Authoritative target `verify_width` encoded into `StepBatch.verify_width` for `SpecVerify`.
    /// Requires negotiated adaptive Verify and the declared minimum batch.
    pub fn effective_verify_width(
        &self,
        caps: &Capabilities,
        batch_size: usize,
        draft_k: u16,
    ) -> Option<u16> {
        if !self.dynamic_spec_width
            || graph_bucket(caps, ExecMode::SpecVerify, batch_size)
                < caps.scheduling.adaptive_threshold()
            || draft_k == 0
            || !caps.has_feature(keel_engine_protocol::ADAPTIVE_VERIFY_VW_FEATURE)
        {
            return None;
        }
        let max_vw = draft_k.checked_add(1)?;
        let target = self.spec_acceptance.active_target_vw;
        let masses = &self.spec_acceptance.expected_ema;
        if target >= 2
            && target < max_vw
            && masses.contains_key(&target)
            && masses.contains_key(&max_vw)
        {
            Some(target)
        } else {
            Some(max_vw)
        }
    }

    pub fn max_verify_batch_for_width(&self, caps: &Capabilities, target_k: u16) -> usize {
        if target_k > 0 && target_k == caps.scheduling.promoted_width && self.dynamic_spec_width {
            let limit = promotion_limit(caps)
                .min(caps.max_batch_tokens as usize / (usize::from(target_k) + 1));
            if graph_bucket(caps, ExecMode::SpecVerify, limit) <= limit {
                return limit;
            }
            // The limit pads up past capacity. Only a physical bucket at
            // or below it can be the largest admissible logical batch.
            caps.buckets
                .iter()
                .find(|b| b.mode == ExecMode::SpecVerify && !b.rows.is_empty())
                .into_iter()
                .flat_map(|b| b.rows.iter().copied())
                .map(|n| n as usize)
                .filter(|&n| n <= limit)
                .max()
                .unwrap_or(0)
        } else {
            self.spec_schedule().max_batch_for_width(
                target_k,
                caps.max_batch_tokens,
                caps.max_spec_tokens(),
            )
        }
    }

    /// Delegate prompt allocation while retaining the same mode selection,
    /// lookahead, Decode reservation and packed-member construction.
    pub fn plan_with_allocator(
        &mut self,
        view: &SchedView<'_>,
        allocator: &mut dyn PrefillAllocator,
    ) -> Option<StepPlan> {
        self.plan_core(view, Some(allocator), view.caps.max_batch_tokens)
    }

    fn allocate_prefills<'a>(
        &mut self,
        ready: &[&'a SeqView<'a>],
        max_members: usize,
        tokens: u32,
        page: u32,
        chunked: bool,
        allocator: Option<&mut dyn PrefillAllocator>,
    ) -> Vec<(&'a SeqView<'a>, u64, usize)> {
        let cfg = self.prefill_assembly;
        let max_members = if cfg.max_concurrent_prefills > 0 {
            max_members.min(cfg.max_concurrent_prefills as usize)
        } else {
            max_members
        };
        let mut candidates = Vec::with_capacity(ready.len());
        let mut by_id = std::collections::HashMap::with_capacity(ready.len());
        for &seq in ready {
            let Phase::Prefill { next } = seq.phase else {
                continue;
            };
            let start = next.max(seq.upper);
            let remaining = (seq.prompt_len - start).min(u64::from(u32::MAX)) as u32;
            let mut directive = seq.prefill_directive;
            if !self.prefill_share_barrier {
                directive.group = None;
            }
            let cap = if chunked {
                let step = if self.prefill_chunk > 0 {
                    tokens.min(self.prefill_chunk)
                } else {
                    tokens
                };
                directive.chunk_limit().min(step).min(remaining)
            } else {
                remaining.min(tokens)
            };
            directive.min_chunk_tokens = Some(if chunked {
                directive.min_chunk_tokens.unwrap_or(cfg.min_chunk_tokens)
            } else {
                cap
            });
            directive.max_chunk_tokens = Some(cap);
            candidates.push(ChunkRequest {
                id: seq.id,
                start,
                remaining,
                directive,
            });
            by_id.insert(seq.id, (seq, start, cap));
        }
        let chunks = match allocator {
            Some(allocator) => allocator.allocate(tokens, max_members, page, &candidates),
            None => self
                .progress
                .allocator
                .get_or_insert_with(Default::default)
                .plan_window(tokens, max_members, page, &candidates, cfg),
        };
        let mut left = tokens;
        let mut planned = Vec::with_capacity(max_members.min(chunks.len()));
        for chunk in chunks {
            let Some((seq, start, cap)) = by_id.remove(&chunk.id) else {
                continue;
            };
            if chunk.rows == 0
                || chunk.rows > left
                || chunk.rows > cap
                || (!chunked && chunk.rows < cap)
            {
                continue;
            }
            left -= chunk.rows;
            planned.push((seq, start, chunk.rows as usize));
            if planned.len() == max_members || left == 0 {
                break;
            }
        }
        planned
    }

    fn plan_core(
        &mut self,
        view: &SchedView<'_>,
        allocator: Option<&mut dyn PrefillAllocator>,
        refill_limit: u32,
    ) -> Option<StepPlan> {
        self.on_not_submitted();
        if view.in_flight_steps >= view.caps.max_queue_depth as usize || view.ready.is_empty() {
            return None;
        }
        let max_members = if self.max_batch_members == 0 {
            view.caps.max_seqs as usize
        } else {
            (self.max_batch_members as usize).min(view.caps.max_seqs as usize)
        };
        let token_budget = view.caps.max_batch_tokens as usize;

        let fused_only = view.caps.has_feature("fused");
        let use_spec = self.spec_width_hint() > 0
            && !fused_only
            && view.caps.supports_mode(ExecMode::SpecDraft)
            && view.caps.supports_mode(ExecMode::SpecVerify);
        let supports_chunked = view.caps.supports_mode(ExecMode::ChunkedPrefill);

        let mut prefills: Vec<&SeqView<'_>> = Vec::new();
        let mut decodes: Vec<&SeqView<'_>> = Vec::new();
        let allow_chunk_lookahead = self.lookahead && supports_chunked;
        let step_chunk_cap = if self.prefill_chunk > 0 {
            u64::from(self.prefill_chunk).min(token_budget as u64)
        } else {
            token_budget as u64
        };
        for seq in view.ready {
            match seq.phase {
                Phase::Prefill { next } => {
                    let start_pos = next.max(seq.upper);
                    if start_pos < seq.prompt_len {
                        let remaining = seq.prompt_len - start_pos;
                        // Cap chunked lookahead to at most 1 queued chunk per sequence and
                        // avoid over-queuing non-final multi-chunk pairs past depth 2.
                        let can_lookahead = allow_chunk_lookahead
                            && seq.in_flight == 1
                            && (view.in_flight_steps < 2
                                || remaining
                                    <= seq
                                        .prefill_directive
                                        .max_chunk_tokens
                                        .filter(|&n| n > 0)
                                        .map_or(step_chunk_cap, |n| {
                                            step_chunk_cap.min(u64::from(n))
                                        }));
                        if seq.in_flight == 0 || can_lookahead {
                            prefills.push(seq);
                        }
                    }
                }
                Phase::Running
                    if !seq.prefill_only
                        && !seq.constraint_pending
                        && !seq.drafted
                        && (!use_spec || seq.drafted_width == 0)
                        && (seq.in_flight == 0
                            || (!fused_only
                                && self.lookahead
                                && seq.has_sampled
                                && !seq.constraint_host_cursor)) =>
                {
                    let planned_gen = seq.generated.saturating_add(seq.in_flight);
                    if planned_gen < seq.max_new_tokens {
                        if seq.in_flight == 0 {
                            self.progress.rotation.consider(seq.slot);
                        }
                        decodes.push(seq);
                    }
                }
                _ => {}
            }
        }

        // Give a fresh Draft its paired Verify, then let a ready prompt
        // run before draining further width or graph-bucket fragments.
        let mut spec_fallback_to_decode = false;
        if use_spec && (prefills.is_empty() || !self.progress.last_verify) {
            match self.try_plan_spec(view, max_members, !prefills.is_empty()) {
                SpecDecision::Plan(plan) => {
                    self.progress.pending_spec_turn = plan.step.mode != ExecMode::SpecVerify;
                    self.progress.pending_draft = plan.step.mode == ExecMode::SpecDraft;
                    return Some(plan);
                }
                SpecDecision::FallbackToDecode => spec_fallback_to_decode = true,
                SpecDecision::HostTurn => {
                    self.progress.pending_host_turn = true;
                    decodes.retain(|s| s.in_flight == 0 && s.constraint_host_cursor);
                    spec_fallback_to_decode = true;
                }
                SpecDecision::DecodeTails(k) => {
                    let context = u64::from(view.caps.max_context_tokens());
                    let truncate = view.caps.has_feature(SPEC_BUDGET_TRUNCATION);
                    decodes.retain(|s| {
                        s.in_flight == 0
                            && ((s.constraint_host_cursor
                                && (max_members > 1 || !s.constraint_in_self_loop))
                                || !draft_fits(s, context, self.draft_block_rows, truncate, k))
                    });
                    spec_fallback_to_decode = true;
                }
                SpecDecision::Defer => {}
            }
        }
        if use_spec && !spec_fallback_to_decode {
            decodes.clear();
        }

        let late_tail = effective_late_tail(view.caps);
        decodes.sort_by_key(|s| {
            if self.progress.pending_host_turn {
                return (
                    std::cmp::Reverse(0),
                    0,
                    s.slot.wrapping_sub(self.progress.next_host_slot),
                    s.id,
                );
            }
            (
                std::cmp::Reverse(s.priority),
                s.in_flight,
                self.progress.decode_rank(s),
                s.id,
            )
        });

        let raw_mixed = self.allow_mixed
            && !prefills.is_empty()
            && !decodes.is_empty()
            && view.caps.supports_mode(ExecMode::Mixed);
        let candidate_reserve = if raw_mixed && max_members >= 2 && token_budget >= 2 {
            decodes
                .len()
                .min(max_members / 2)
                .max(1)
                .min(token_budget - 1)
        } else {
            0
        };
        let mut use_mixed = raw_mixed;
        if !supports_chunked && candidate_reserve > 0 {
            // A stream of small Mixed members must leave turns for prompts
            // that fit only without the Decode reservation.
            let needs_whole = |s: &&SeqView<'_>| {
                let Phase::Prefill { next } = s.phase else {
                    return false;
                };
                let rem = s.prompt_len.saturating_sub(next.max(s.upper)) as usize;
                rem > token_budget - candidate_reserve && rem <= token_budget
            };
            if self.progress.whole_due
                && !self.progress.decode_due
                && let Some(&seq) = prefills
                    .iter()
                    .filter(|s| needs_whole(s))
                    .min_by_key(|s| s.slot.wrapping_sub(self.progress.next_whole_slot))
            {
                prefills.clear();
                prefills.push(seq);
                use_mixed = false;
            } else if prefills.iter().all(needs_whole) {
                use_mixed = false;
            } else {
                let before = prefills.len();
                prefills.retain(|s| !needs_whole(s));
                self.progress.pending_whole = prefills.len() < before;
            }
        }
        let decode_due = self.progress.decode_due && !decodes.is_empty();
        if decode_due && (!use_mixed || candidate_reserve == 0) {
            prefills.clear();
        }
        let reserve_decodes = if use_mixed { candidate_reserve } else { 0 };
        let prefill_max_members = max_members.saturating_sub(reserve_decodes);
        let prefill_token_budget = token_budget.saturating_sub(reserve_decodes);

        let mut members = Vec::new();
        let mut member_plans = Vec::new();
        let mut tokens = Vec::new();
        let mut used_tokens = 0usize;

        let mut has_prefill = false;
        let mut is_chunked = false;
        if !prefills.is_empty() && prefill_max_members > 0 && prefill_token_budget > 0 {
            let page = view.caps.page_tokens.max(1);
            let internal = allocator.is_none();
            let assigned = self.allocate_prefills(
                &prefills,
                prefill_max_members,
                prefill_token_budget as u32,
                page,
                supports_chunked,
                allocator,
            );
            let max_late_rows = prefill_demand(
                assigned.iter().map(|(seq, _, _)| *seq),
                view.caps,
                self.prefill_chunk,
                self.max_prefill_late_rows,
                prefill_token_budget,
            )
            .late_limit;
            let planned = self.pack_prefills(
                assigned,
                late_tail,
                page as usize,
                supports_chunked,
                view.in_flight_steps,
                max_late_rows,
                internal,
                &prefills,
                prefill_max_members,
                prefill_token_budget.min((refill_limit as usize).saturating_sub(reserve_decodes)),
            );
            for (seq, start_pos, rows) in planned {
                let is_last_chunk = start_pos + rows as u64 == seq.prompt_len;
                is_chunked |= !is_last_chunk;
                let start = start_pos as usize;
                let tok_off = tokens.len() as u32;
                tokens.extend_from_slice(&seq.tokens[start..start + rows]);
                used_tokens += rows;
                has_prefill = true;
                members.push(StepMember {
                    slot: seq.slot,
                    input_source: InputSource::Tokens,
                    spec_width: 0,
                    position: start_pos,
                    flags: if is_last_chunk {
                        member_flags::SAMPLE
                    } else {
                        0
                    },
                    tokens_offset: tok_off,
                    tokens_len: rows as u32,
                    ext_offset: 0,
                    ext_len: 0,
                });
                member_plans.push(MemberPlan {
                    slot: seq.slot,
                    advance: Advance::Prefill {
                        rows: rows as u32,
                        sample: is_last_chunk,
                    },
                });
            }
        }

        // A backend grouping by query length would treat a final one-token
        // prompt chunk as Decode, bypassing its Prefill-specific state.
        let unambiguous = !has_prefill
            || !members.iter().any(|m| m.tokens_len == 1)
            || view
                .caps
                .has_feature(crate::planning::MIXED_INPUT_SOURCE_V1);
        // Only the assembled rows reveal a one-token suffix that cannot
        // safely share this batch. Drop the speculative prompt plan without
        // charging it and spend this turn on Decode.
        if decode_due && !unambiguous {
            members.clear();
            member_plans.clear();
            tokens.clear();
            used_tokens = 0;
            has_prefill = false;
        }
        if (!has_prefill || (use_mixed && unambiguous)) && !decodes.is_empty() {
            // Coalescing barrier for non-spec Decode: never launch a disjoint Decode subset
            // while another Decode step is in flight unless existing in-flight sequences are
            // lookahead-extended into this batch.
            let uncoalesced_decode = !has_prefill
                && !self.progress.pending_host_turn
                && view.in_flight_steps > 0
                && decodes.iter().all(|s| s.in_flight == 0);
            if !uncoalesced_decode {
                let avail_members = max_members.saturating_sub(members.len());
                let avail_tokens = token_budget.saturating_sub(used_tokens);
                let decode_limit = if has_prefill {
                    avail_members
                        .min(avail_tokens)
                        .min((refill_limit as usize).saturating_sub(used_tokens))
                } else {
                    align_to_bucket(
                        view.caps,
                        ExecMode::Decode,
                        decodes.len(),
                        avail_members.min(avail_tokens),
                    )
                };
                if !self.progress.pending_host_turn {
                    self.progress.rotation.reserve(&mut decodes, decode_limit);
                }
                for seq in decodes.iter().take(decode_limit) {
                    if used_tokens >= token_budget {
                        break;
                    }
                    let width = if fused_only {
                        self.effective_spec_width(view.caps, decode_limit)
                            .min(
                                seq.max_new_tokens
                                    .saturating_sub(seq.generated + 1)
                                    .min(u16::MAX.into()) as u16,
                            )
                            .min((token_budget - used_tokens - 1).min(u16::MAX as usize) as u16)
                    } else {
                        0
                    };
                    used_tokens += usize::from(width) + 1;
                    members.push(StepMember {
                        slot: seq.slot,
                        input_source: InputSource::UseLastSampled,
                        spec_width: width,
                        position: seq.upper,
                        flags: member_flags::SAMPLE,
                        tokens_offset: tokens.len() as u32,
                        tokens_len: 0,
                        ext_offset: 0,
                        ext_len: 0,
                    });
                    member_plans.push(MemberPlan {
                        slot: seq.slot,
                        advance: Advance::Decode {
                            max_rows: u32::from(width) + 1,
                        },
                    });
                }
            }
        }

        if members.is_empty() {
            return None;
        }

        let mode = if has_prefill
            && members
                .iter()
                .any(|m| m.input_source == InputSource::UseLastSampled)
        {
            ExecMode::Mixed
        } else if has_prefill {
            if is_chunked && view.caps.supports_mode(ExecMode::ChunkedPrefill) {
                ExecMode::ChunkedPrefill
            } else {
                ExecMode::Prefill
            }
        } else {
            ExecMode::Decode
        };

        Some(StepPlan {
            step: StepBatch {
                mode,
                verify_width: None,
                members,
                tokens,
                ext: Vec::new(),
            },
            members: member_plans,
        })
    }
}

impl DefaultPolicy {
    /// Physical validation can drop or shorten a proposed member. Allocation
    /// credit is settled after page checks, using only submitted rows.
    #[allow(clippy::too_many_arguments)]
    fn pack_prefills<'a>(
        &self,
        assigned: Vec<(&'a SeqView<'a>, u64, usize)>,
        late_tail: u64,
        page: usize,
        chunked: bool,
        in_flight_steps: usize,
        max_late_rows: usize,
        internal: bool,
        ready: &[&'a SeqView<'a>],
        max_members: usize,
        budget: usize,
    ) -> Vec<(&'a SeqView<'a>, u64, usize)> {
        let mut used_late = 0usize;
        let mut spare = 0usize;
        let mut kept = assigned;
        let mut accepted = 0;
        kept.retain_mut(|(seq, start, rows)| {
            let remaining = (seq.prompt_len - *start) as usize;
            let offered = *rows;
            let mut late = prefill_late_rows(*start, offered, seq.prompt_len, late_tail);
            // One indivisible member can exceed the tail cap to make progress.
            if accepted > 0
                && late > 0
                && max_late_rows > 0
                && used_late.saturating_add(late) > max_late_rows
            {
                *rows = if chunked {
                    early_rows(*start, offered, remaining, late_tail as usize, page)
                } else {
                    0
                };
                late = 0;
            }
            // A tail trim or reduced allocation can turn a final chunk into
            // a nonfinal one. Never push those beyond the lookahead depth.
            if *rows < remaining && seq.in_flight > 0 && in_flight_steps >= 2 {
                *rows = 0;
            }
            spare += offered - *rows;
            if *rows == 0 {
                return false;
            }
            used_late += late;
            accepted += 1;
            true
        });
        if !internal || spare == 0 {
            return kept;
        }
        let mut room = budget.saturating_sub(kept.iter().map(|(_, _, n)| n).sum::<usize>());
        if chunked && room > 0 {
            for (seq, start, rows) in &mut kept {
                let cap = seq.prefill_directive.chunk_limit();
                let cap = if self.prefill_chunk > 0 {
                    cap.min(self.prefill_chunk)
                } else {
                    cap
                };
                let expanded = early_rows(
                    *start,
                    (*rows + room).min(cap as usize),
                    (seq.prompt_len - *start) as usize,
                    late_tail as usize,
                    page,
                );
                if expanded > *rows {
                    room -= expanded - *rows;
                    *rows = expanded;
                    if room == 0 {
                        break;
                    }
                }
            }
        }
        let member_cap = match self.prefill_assembly.max_concurrent_prefills {
            0 => max_members,
            n => max_members.min(n as usize),
        };
        if room > 0
            && kept.len() < member_cap
            && ready.len() > kept.len()
            && let Some(allocator) = &self.progress.allocator
        {
            let by_id: std::collections::HashMap<_, _> =
                ready.iter().map(|&seq| (seq.id, seq)).collect();
            for (id, minimum, cap) in allocator.refill_candidates() {
                if room == 0 || kept.len() >= member_cap {
                    break;
                }
                let Some(&seq) = by_id.get(&id) else { continue };
                let Phase::Prefill { next } = seq.phase else {
                    continue;
                };
                let start = next.max(seq.upper);
                let remaining = (seq.prompt_len - start) as usize;
                let mut rows = room.min(cap as usize);
                if max_late_rows != 0 {
                    let early = remaining.saturating_sub(late_tail as usize);
                    rows = rows.min(early.saturating_add(max_late_rows.saturating_sub(used_late)));
                }
                if rows < remaining {
                    if !chunked || (seq.in_flight > 0 && in_flight_steps >= 2) {
                        continue;
                    }
                    rows = align_prefill_chunk_end(start, rows, remaining, page);
                    if !(start + rows as u64).is_multiple_of(page as u64) {
                        continue;
                    }
                }
                if rows == 0 || rows < minimum as usize {
                    continue;
                }
                used_late += prefill_late_rows(start, rows, seq.prompt_len, late_tail);
                room -= rows;
                kept.push((seq, start, rows));
            }
        }
        kept
    }

    fn try_plan_spec(
        &mut self,
        view: &SchedView<'_>,
        max_members: usize,
        has_prefills: bool,
    ) -> SpecDecision {
        let can_pipeline = self.lookahead && view.caps.max_queue_depth >= 2;
        let chain_wave = can_pipeline
            && view.in_flight_steps == 1
            && !has_prefills
            && (view.caps.has_feature(SPEC_DEPTH2_DRAFT) || view.caps.has_feature(FUSED_SPEC_FAST))
            && view.ready.iter().all(|s| {
                s.phase != Phase::Running
                    || s.prefill_only
                    || s.constraint_pending
                    || s.generated >= s.max_new_tokens
                    || s.in_flight == 1
                    || (s.in_flight == 0 && s.constraint_host_cursor && !s.drafted)
            });
        let mut to_verify = Vec::new();
        let mut to_draft = Vec::new();
        let mut has_ready_host_constraint = false;
        let mut has_loop = false;
        for seq in view.ready {
            if seq.phase != Phase::Running || seq.prefill_only || seq.constraint_pending {
                continue;
            }
            if seq.generated >= seq.max_new_tokens {
                continue;
            }
            if seq.drafted {
                if seq.in_flight == 0 || (can_pipeline && seq.in_flight == 1) {
                    to_verify.push(seq);
                }
            } else if seq.constraint_host_cursor && !seq.constraint_in_self_loop {
                // The peer width is selected before reserving physical anchor rows.
                if seq.in_flight == 0 {
                    has_ready_host_constraint = true;
                }
            } else if seq.in_flight == 0
                || (chain_wave && seq.can_chain_draft && !seq.constraint_host_cursor)
            {
                has_loop |= seq.constraint_host_cursor;
                to_draft.push(seq);
            }
        }
        // Choose the physical width from the peer cohort. An idle cursor
        // can join a split Draft with its own retired anchor. It never
        // depends on a Verify that is still advancing the same cursor.
        let mut anchors = Vec::new();
        let split = can_pipeline
            && view.caps.has_feature(SPEC_DEPTH2_DRAFT)
            && view.caps.supports_mode(ExecMode::SpecDraft)
            && view.caps.supports_mode(ExecMode::SpecVerify);
        if (has_loop || has_ready_host_constraint)
            && (max_members > 1 || chain_wave)
            && (!to_verify.is_empty() || to_draft.iter().any(|s| !s.constraint_host_cursor))
        {
            to_draft.retain(|s| !s.constraint_host_cursor);
            has_ready_host_constraint = true;
            if split && !has_prefills && to_verify.is_empty() {
                anchors.extend(view.ready.iter().filter(|s| {
                    s.phase == Phase::Running
                        && !s.prefill_only
                        && s.constraint_host_cursor
                        && !s.constraint_pending
                        && !s.drafted
                        && s.in_flight == 0
                        && s.has_sampled
                        && s.generated < s.max_new_tokens
                }));
            }
        }
        let paced = has_ready_host_constraint
            && can_pipeline
            && !has_prefills
            && view.caps.supports_mode(ExecMode::Decode)
            && (view.caps.has_feature(SPEC_DEPTH2_DRAFT) || view.caps.has_feature(FUSED_SPEC_FAST))
            && (!to_verify.is_empty() || !to_draft.is_empty());
        if paced {
            if !split
                && self.progress.waves_since_host >= 4
                && (!chain_wave || self.progress.direct_verify || !to_verify.is_empty())
                && view.in_flight_steps <= 1
            {
                return SpecDecision::HostTurn;
            }
            has_ready_host_constraint = false;
        }
        to_verify.sort_by_key(|s| (std::cmp::Reverse(s.priority), s.generated, s.id));

        if !to_verify.is_empty() {
            // Preserve uniform `spec_width` within each SpecVerify batch (CUDA Graph friendly)
            // using the exact width drafted for the highest-priority sequence.
            let target_k = if to_verify[0].drafted_width > 0 {
                to_verify[0].drafted_width
            } else {
                self.effective_spec_width(view.caps, to_verify.len().min(max_members))
                    .max(self.spec_width)
            };
            if target_k == 0
                || view
                    .caps
                    .max_spec_tokens()
                    .is_some_and(|max| target_k > max)
            {
                return SpecDecision::Defer;
            }
            let verify_rows = usize::from(target_k) + 1;
            let max_verify_by_tokens = view.caps.max_batch_tokens as usize / verify_rows;
            if max_verify_by_tokens == 0 {
                return SpecDecision::Defer;
            }
            let host = to_verify[0].constraint_host_cursor;
            to_verify.retain(|s| {
                (split || s.constraint_host_cursor == host)
                    && (s.drafted_width == 0 || s.drafted_width == target_k)
            });
            // A staged proposal owns its width even when the fast path is unavailable.
            // Drain one member with the negotiated execution fallback in that case.
            let max_verify_by_tier = self.max_verify_batch_for_width(view.caps, target_k).max(1);
            let mut limit = align_step(
                view.caps,
                ExecMode::SpecVerify,
                to_verify.len(),
                max_members.min(max_verify_by_tier),
                verify_rows,
            )
            .max(1);
            // Coalescing can cross into a bucket captured only at a different
            // width. Keep the staged width and use a smaller matching batch.
            if let Some(keys) = view.caps.extensions[CAPTURED_SPEC].as_array()
                && !captured_spec(view.caps, ExecMode::SpecVerify, limit, target_k)
            {
                limit = view
                    .caps
                    .buckets
                    .iter()
                    .filter(|b| b.mode == ExecMode::SpecVerify)
                    .flat_map(|b| b.rows.iter().copied())
                    .filter(|&n| {
                        n > 0
                            && (n as usize) < limit
                            && captured_physical(keys, ExecMode::SpecVerify, n, target_k)
                    })
                    .max()
                    .unwrap_or(1) as usize;
            }
            let mut members = Vec::with_capacity(limit);
            let mut plans = Vec::with_capacity(limit);
            for seq in to_verify.into_iter().take(limit) {
                members.push(StepMember {
                    slot: seq.slot,
                    input_source: InputSource::UseDraftBuffer,
                    spec_width: target_k,
                    position: seq.upper,
                    flags: member_flags::SAMPLE,
                    tokens_offset: 0,
                    tokens_len: 0,
                    ext_offset: 0,
                    ext_len: 0,
                });
                plans.push(MemberPlan {
                    slot: seq.slot,
                    advance: Advance::SpecVerify {
                        max_rows: u32::from(target_k) + 1,
                    },
                });
            }
            let verify_width = self.effective_verify_width(view.caps, limit, target_k);
            return SpecDecision::Plan(StepPlan {
                step: StepBatch {
                    mode: ExecMode::SpecVerify,
                    verify_width,
                    members,
                    tokens: Vec::new(),
                    ext: Vec::new(),
                },
                members: plans,
            });
        }
        // A debt from a submitted split survives its paired Verify, even if
        // the coalescing barrier hides idle peers from this dependent plan.
        if chain_wave && (self.progress.tails_due || to_draft.is_empty()) {
            if has_ready_host_constraint {
                keel_observability::count("keel_engine_depth2_policy_host_turn_total", 1);
            }
            return SpecDecision::Defer;
        }
        if !to_draft.is_empty() {
            let context = u64::from(view.caps.max_context_tokens());
            let truncate = view.caps.has_feature(SPEC_BUDGET_TRUNCATION);
            let mut split_width = 0;
            let mut ctx_sum = 0u64;
            let mut max_width = 0;
            to_draft.retain(|seq| {
                if !draft_fits(seq, context, self.draft_block_rows, truncate, 1) {
                    split_width = 1;
                    return false;
                }
                let room = context.saturating_sub(seq.upper).saturating_sub(1);
                let budget = if !truncate && seq.in_flight > 0 {
                    draft_budget(seq).saturating_sub(u32::from(seq.drafted_width) + 1)
                } else {
                    draft_budget(seq)
                };
                max_width = max_width.max(room.min(u64::from(budget)));
                ctx_sum = ctx_sum.saturating_add(seq.committed.max(seq.upper));
                true
            });
            if max_width == 0 {
                return if chain_wave {
                    SpecDecision::Defer
                } else {
                    SpecDecision::FallbackToDecode
                };
            }
            let k = loop {
                let mean_context = ctx_sum / to_draft.len() as u64;
                let batch = to_draft.len().min(max_members);
                let width = self.width_for_context(view.caps, batch, mean_context);
                let mut k = u64::from(width).min(max_width) as u16;
                if self.dynamic_spec_width
                    && width > k
                    && k > 0
                    && k == view.caps.scheduling.promoted_width
                    && !supports_promotion(view.caps, batch)
                {
                    k -= 1;
                }
                if self.dynamic_spec_width && width > k {
                    k = snap_captured_spec_width(view.caps, batch, k, k);
                }
                if k == 0 {
                    return if chain_wave {
                        SpecDecision::Defer
                    } else {
                        SpecDecision::FallbackToDecode
                    };
                }
                let count = to_draft.len();
                to_draft.retain(|s| {
                    let keep = draft_fits(s, context, self.draft_block_rows, truncate, k);
                    if !keep {
                        ctx_sum = ctx_sum.saturating_sub(s.committed.max(s.upper));
                    }
                    keep
                });
                if to_draft.is_empty() {
                    return if chain_wave {
                        SpecDecision::Defer
                    } else {
                        SpecDecision::FallbackToDecode
                    };
                }
                // Removing tails can move the healthy cohort to a wider tier.
                if to_draft.len() == count {
                    break k;
                }
                split_width = split_width.max(k);
            };
            let any_running_in_flight = view
                .ready
                .iter()
                .any(|s| s.phase == Phase::Running && !s.prefill_only && s.in_flight > 0);
            let behind_host = self.progress.last_host_turn
                && view.in_flight_steps == 1
                && view
                    .ready
                    .iter()
                    .all(|s| s.in_flight == 0 || s.constraint_host_cursor)
                && to_draft.iter().all(|s| !s.constraint_host_cursor);
            if !chain_wave
                && !behind_host
                && (any_running_in_flight || (view.in_flight_steps > 0 && !has_prefills))
            {
                return SpecDecision::Defer;
            }
            if has_prefills && !self.progress.decode_due {
                return SpecDecision::Defer;
            }
            if has_ready_host_constraint || split_width > 0 {
                let waiting_tail = !chain_wave
                    && self
                        .progress
                        .rotation
                        .due()
                        .is_some_and(|slot| !to_draft.iter().any(|s| s.slot == slot));
                if self.progress.tails_due || waiting_tail {
                    return SpecDecision::DecodeTails(k.max(split_width));
                }
                self.progress.pending_split = true;
            }
            let verify_rows = usize::from(k) + 1;
            to_draft.sort_by_key(|s| {
                (
                    std::cmp::Reverse(s.priority),
                    self.progress
                        .next_draft_slot
                        .map_or(s.generated, |next| s.slot.wrapping_sub(next)),
                    s.id,
                )
            });
            // Each graph must fit its own workspace before publishing a new proposal.
            let verify_cap = align_step(
                view.caps,
                ExecMode::SpecVerify,
                to_draft.len(),
                max_members,
                verify_rows,
            );
            let limit = align_step(
                view.caps,
                ExecMode::SpecDraft,
                to_draft.len(),
                verify_cap,
                usize::from(k),
            );
            if limit == 0 {
                return if chain_wave {
                    SpecDecision::Defer
                } else {
                    SpecDecision::FallbackToDecode
                };
            }
            // Rotation can bring a host-cursor member into the selected prefix.
            if !chain_wave {
                self.progress.rotation.reserve(&mut to_draft, limit);
            }
            let fused_spec_eligible = supports_fused(view.caps, limit)
                && view.caps.supports_mode(ExecMode::Decode)
                && to_draft
                    .iter()
                    .take(limit)
                    .all(|s| !s.constraint_host_cursor)
                && keel_scheduling::speculative::fused_bucket(view.caps, limit)
                    <= view.caps.max_batch_tokens as usize / verify_rows
                && captured_spec(view.caps, ExecMode::Decode, limit, k);
            if !fused_spec_eligible
                && !(captured_spec(view.caps, ExecMode::SpecDraft, limit, k)
                    && captured_spec(view.caps, ExecMode::SpecVerify, limit, k))
            {
                return if chain_wave {
                    SpecDecision::Defer
                } else {
                    SpecDecision::FallbackToDecode
                };
            }
            let mut limit = limit;
            if split && paced {
                let waiting = anchors.len();
                anchors.retain(|s| draft_fits(s, context, self.draft_block_rows, truncate, k));
                if anchors.len() < waiting && self.progress.waves_since_host >= 4 {
                    return SpecDecision::HostTurn;
                }
                anchors.sort_by_key(|s| s.slot.wrapping_sub(self.progress.next_host_slot));
                let total = limit + anchors.len();
                let cap = align_step(
                    view.caps,
                    ExecMode::SpecVerify,
                    total,
                    max_members.min(self.max_verify_batch_for_width(view.caps, k)),
                    verify_rows,
                );
                let joined = align_step(view.caps, ExecMode::SpecDraft, total, cap, usize::from(k));
                if !fused_spec_eligible
                    && joined > limit
                    && captured_spec(view.caps, ExecMode::SpecDraft, joined, k)
                    && captured_spec(view.caps, ExecMode::SpecVerify, joined, k)
                {
                    to_draft.truncate(limit);
                    to_draft.extend(anchors.into_iter().take(joined - limit));
                    self.progress.pending_anchor = Some(to_draft[joined - 1].slot);
                    limit = joined;
                } else if self.progress.waves_since_host >= 4 && view.in_flight_steps <= 1 {
                    return SpecDecision::HostTurn;
                }
            }
            self.progress.pending_chain = chain_wave;
            let mut members = Vec::with_capacity(limit);
            let mut plans = Vec::with_capacity(limit);
            for seq in to_draft.into_iter().take(limit) {
                let dep_flag = if chain_wave && seq.can_chain_draft {
                    keel_engine_protocol::schema_constants::member_flags_wire::DEPENDENT_POS
                } else {
                    0
                };
                members.push(StepMember {
                    slot: seq.slot,
                    input_source: InputSource::UseLastSampled,
                    spec_width: k,
                    position: seq.upper,
                    flags: if fused_spec_eligible {
                        member_flags::SAMPLE | dep_flag
                    } else {
                        dep_flag
                    },
                    tokens_offset: 0,
                    tokens_len: 0,
                    ext_offset: 0,
                    ext_len: 0,
                });
                plans.push(MemberPlan {
                    slot: seq.slot,
                    advance: if fused_spec_eligible {
                        Advance::Decode {
                            max_rows: u32::from(k) + 1,
                        }
                    } else {
                        Advance::SpecDraft { width: k }
                    },
                });
            }
            return SpecDecision::Plan(StepPlan {
                step: StepBatch {
                    mode: if fused_spec_eligible {
                        ExecMode::Decode
                    } else {
                        ExecMode::SpecDraft
                    },
                    verify_width: None,
                    members,
                    tokens: Vec::new(),
                    ext: Vec::new(),
                },
                members: plans,
            });
        }
        if has_ready_host_constraint {
            return SpecDecision::FallbackToDecode;
        }
        SpecDecision::Defer
    }
}

fn draft_fits(seq: &SeqView<'_>, context: u64, block_rows: u32, truncate: bool, k: u16) -> bool {
    let room = context.saturating_sub(seq.upper);
    let producer = if seq.in_flight == 0 {
        0
    } else {
        u32::from(seq.drafted_width) + 1
    };
    room >= u64::from(block_rows.max(u32::from(k) + 1))
        && (truncate || draft_budget(seq) >= producer + u32::from(k))
}

fn draft_budget(seq: &SeqView<'_>) -> u32 {
    seq.max_new_tokens
        .saturating_sub(seq.generated)
        .saturating_sub(1)
}

enum SpecDecision {
    HostTurn,
    DecodeTails(u16),
    Plan(StepPlan),
    FallbackToDecode,
    Defer,
}

/// Early backfill stops at a whole page so it cannot spend Late capacity.
fn early_rows(start: u64, offered: usize, remaining: usize, tail: usize, page: usize) -> usize {
    let early = remaining.saturating_sub(tail);
    if early <= tail {
        return 0;
    }
    let n = align_prefill_chunk_end(start, early.min(offered), remaining, page);
    if n < page { 0 } else { n }
}

/// Aligns a non-final prefill chunk `rows` down so its end position `(start_pos + rows)`
/// falls on a `page_tokens` boundary whenever the chunk crosses at least one boundary.
fn align_prefill_chunk_end(
    start_pos: u64,
    rows: usize,
    remaining: usize,
    page_tokens: usize,
) -> usize {
    if rows >= remaining || page_tokens <= 1 {
        return rows;
    }
    let pt = page_tokens as u64;
    let end = start_pos.saturating_add(rows as u64);
    let aligned_end = (end / pt) * pt;
    if aligned_end > start_pos {
        (aligned_end - start_pos) as usize
    } else {
        rows
    }
}

fn align_to_bucket(
    caps: &Capabilities,
    mode: ExecMode,
    candidate_count: usize,
    limit: usize,
) -> usize {
    align_step(caps, mode, candidate_count, limit, 1)
}

/// A membership limit may cut through a bucket, but the token workspace
/// must accommodate all physical rows of the selected graph.
fn align_step(
    caps: &Capabilities,
    mode: ExecMode,
    candidate_count: usize,
    limit: usize,
    rows_per_member: usize,
) -> usize {
    let row_limit = caps.max_batch_tokens as usize / rows_per_member;
    let limit = limit.min(row_limit);
    let cap = candidate_count.min(limit);
    if cap == 0 {
        return 0;
    }
    let Some(bucket) = caps
        .buckets
        .iter()
        .find(|b| b.mode == mode && !b.rows.is_empty())
    else {
        return cap;
    };
    if caps.has_feature(crate::planning::PADDED_STEP_BUCKETS_V1) {
        return bucket
            .rows
            .iter()
            .copied()
            .map(|r| r as usize)
            .filter(|&r| r > 0 && r <= row_limit)
            .max()
            .unwrap_or(if mode == ExecMode::Decode { cap } else { 0 })
            .min(cap);
    }
    bucket
        .rows
        .iter()
        .copied()
        .map(|r| r as usize)
        .filter(|&r| r > 0 && r <= cap)
        .max()
        .unwrap_or(cap)
}

#[cfg(test)]
mod tests {
    use crate::planning::{
        Capabilities, Coverage, ExecMode, InputSource, KindId, KvKindSpec, KvLayout, KvRankSpec,
        PartSpec, StepBucket,
    };

    use super::*;

    fn test_hints() -> keel_engine_protocol::SpeculationHints {
        keel_engine_protocol::SpeculationHints {
            fused_max_members: 8,
            promoted_width: 5,
            promotion_max_members: 8,
            unconditional_members: 4,
            adaptive_min_members: 32,
            costs: Some(SpeculationCosts {
                base_ns: 13300000,
                member_ns: 41000,
                row_ns: 32000,
                context_row_ns: 2500,
                context_unit: 131072,
                max_context_units: 8,
                batch_unit: 64,
                min_width: 2,
                marginal_ppm: [
                    [40000, 25000, 15000],
                    [40000, 25000, 15000],
                    [48000, 22000, 16000],
                    [55000, 42000, 32000],
                    [55000, 50000, 15000],
                ],
                promotion_reference_members: 8,
                promotion_ppm: 49200,
            }),
        }
    }
    fn verify_cycle_model_ms(b: usize, k: u16, l: u64) -> f32 {
        cycle_ms(&test_hints().costs.unwrap(), b, k, l)
    }
    fn marginal_spec_cost_ratio(k: u16, b: usize, l: u64) -> f32 {
        marginal_ratio(&test_hints().costs.unwrap(), k, b, l)
    }
    #[test]
    fn verification_feedback_is_indexed_by_reported_width() {
        let mut caps = test_caps(2, vec![]);
        caps.scheduling.adaptive_min_members = 1;
        caps.features
            .push(keel_engine_protocol::ADAPTIVE_VERIFY_VW_FEATURE.into());
        let mut policy = DefaultPolicy {
            spec_width: 9,
            ..Default::default()
        };
        let expected = std::collections::BTreeMap::from([(6, 3.0), (10, 3.05)]);
        for _ in 0..3 {
            policy.on_verify_result(VerifyObservation {
                scheduling: caps.scheduling,
                width: 9,
                members: 64,
                expected_drafts: Some(&expected),
                ..Default::default()
            });
        }
        assert_eq!(policy.effective_verify_width(&caps, 64, 9), Some(6));
        assert_eq!(policy.effective_verify_width(&caps, 64, 7), Some(8));
    }

    #[test]
    fn promotion_uses_declared_width_and_intersected_row_limits() {
        let mut caps = test_caps(2, vec![]);
        caps.extensions = serde_json::json!({"max_spec_tokens":9});
        caps.scheduling = Default::default();
        let policy = DefaultPolicy {
            spec_width: 6,
            ..Default::default()
        };
        assert_eq!(policy.effective_spec_width(&caps, 1), 6);
        caps.scheduling.promoted_width = 7;
        caps.scheduling.promotion_max_members = 13;
        caps.scheduling.unconditional_members = 11;
        assert_eq!(policy.effective_spec_width(&caps, 11), 7);
        assert_eq!(policy.effective_spec_width(&caps, 12), 6);
        caps.max_batch_tokens = 87;
        assert_eq!(policy.effective_spec_width(&caps, 11), 6);
    }

    pub(super) fn test_caps(max_queue_depth: u32, buckets: Vec<StepBucket>) -> Capabilities {
        Capabilities {
            scheduling: test_hints(),
            replay: None,
            protocol_version: 1,
            engine_name: "test".into(),
            build_id: "1".into(),
            model_id: "test".into(),
            cache_compat: "00000000000000000000000000000001".into(),
            page_tokens: 16,
            vocab_size: 1024,
            max_seqs: 16,
            max_batch_tokens: 128,
            max_queue_depth,
            modes: vec![
                ExecMode::Prefill,
                ExecMode::ChunkedPrefill,
                ExecMode::Decode,
                ExecMode::Mixed,
                ExecMode::SpecDraft,
                ExecMode::SpecVerify,
            ],
            features: Vec::new(),
            kv_kinds: vec![KvKindSpec {
                schema: Default::default(),
                id: KindId(0),
                name: "kv".into(),
                coverage: Coverage::EveryPage,
                ranks: vec![KvRankSpec {
                    rank: 0,
                    gpu_uuid: None,
                    gpu_ordinal: None,
                    numa: None,
                    slot_bytes: 1024,
                    parts: vec![PartSpec {
                        offset: 0,
                        len: 1024,
                    }],
                    layout: KvLayout::SlotMajor,
                    part_ids: vec![],
                    dtype: String::new(),
                    packing: String::new(),
                }],
            }],
            buckets,
            extensions: serde_json::Value::Null,
        }
    }

    pub(super) fn running_seq<'a>(
        id: u64,
        slot: u32,
        in_flight: u32,
        drafted: bool,
        generated: u32,
        tokens: &'a [u32],
    ) -> SeqView<'a> {
        SeqView {
            id,
            slot,
            phase: Phase::Running,
            committed: tokens.len() as u64 + u64::from(generated),
            upper: tokens.len() as u64 + u64::from(generated),
            in_flight,
            drafted,
            can_chain_draft: false,
            drafted_width: 0,
            has_sampled: true,
            generated,
            max_new_tokens: 32,
            tokens,
            media: &[],
            prompt_len: tokens.len() as u64,
            priority: 0,
            prefill_only: false,
            wait_ms: 0,
            service_age: Default::default(),
            prefill_directive: PrefillRequestDirective::default(),
            constraint_pending: false,
            constraint_host_cursor: false,
            constraint_in_self_loop: false,
        }
    }

    #[test]
    fn spec_pipeline_allows_back_to_back_verify_with_lookahead_and_blocks_without() {
        let prompt = [1u32, 2, 3, 4];
        let caps = test_caps(2, Vec::new());

        // With lookahead=true and max_queue_depth>=2: drafted + in_flight==1 plans SpecVerify immediately.
        let mut pol = DefaultPolicy {
            spec_width: 3,
            lookahead: true,
            ..Default::default()
        };
        let ready = [running_seq(1, 0, 1, true, 1, &prompt)];
        let view = SchedView {
            caps: &caps,
            ready: &ready,
            in_flight_steps: 1,
        };
        let plan = pol.plan(&view).expect("should pipeline SpecVerify");
        assert_eq!(plan.step.mode, ExecMode::SpecVerify);
        assert_eq!(
            plan.step.members[0].input_source,
            InputSource::UseDraftBuffer
        );
        assert_eq!(plan.step.members[0].spec_width, 3);

        // With lookahead=false: in_flight==1 must wait until SpecDraft completes.
        let mut pol_no_la = DefaultPolicy {
            spec_width: 3,
            lookahead: false,
            ..Default::default()
        };
        assert!(pol_no_la.plan(&view).is_none());

        // Once SpecDraft completes (in_flight==0, drafted==true), lookahead=false plans SpecVerify.
        let ready_done = [running_seq(1, 0, 0, true, 1, &prompt)];
        let view_done = SchedView {
            caps: &caps,
            ready: &ready_done,
            in_flight_steps: 0,
        };
        let plan_done = pol_no_la.plan(&view_done).expect("verify after completion");
        assert_eq!(plan_done.step.mode, ExecMode::SpecVerify);
    }

    #[test]
    fn padded_graphs_keep_partial_batches_within_mode_and_token_limits() {
        for mode in [ExecMode::Decode, ExecMode::SpecDraft, ExecMode::SpecVerify] {
            let mut caps = test_caps(
                4,
                vec![StepBucket {
                    mode,
                    rows: vec![1, 2, 4, 8],
                    contexts: Vec::new(),
                }],
            );
            caps.features
                .push(crate::planning::PADDED_STEP_BUCKETS_V1.into());
            assert_eq!(align_to_bucket(&caps, mode, 7, 8), 7);
            assert_eq!(align_to_bucket(&caps, mode, 7, 5), 5);
            assert_eq!(align_to_bucket(&caps, mode, 11, 16), 8);
        }
    }

    #[test]
    fn capabilities_buckets_align_decode_and_spec_batches_without_starvation() {
        let prompt = [1u32, 2, 3, 4];
        let buckets = vec![
            StepBucket {
                mode: ExecMode::Decode,
                rows: vec![1, 2, 4, 8],
                contexts: Vec::new(),
            },
            StepBucket {
                mode: ExecMode::SpecDraft,
                rows: vec![1, 2, 4],
                contexts: Vec::new(),
            },
            StepBucket {
                mode: ExecMode::SpecVerify,
                rows: vec![1, 2, 4],
                contexts: Vec::new(),
            },
        ];
        let caps = test_caps(4, buckets);
        let mut pol = DefaultPolicy::default();

        // 5 ready decode sequences -> bucket 4, then remaining 1 -> bucket 1.
        let ready5: Vec<SeqView<'_>> = (0..5)
            .map(|i| running_seq(i + 1, i as u32, 0, false, 0, &prompt))
            .collect();
        let plan1 = pol
            .plan(&SchedView {
                caps: &caps,
                ready: &ready5,
                in_flight_steps: 0,
            })
            .expect("bucket 4");
        assert_eq!(plan1.step.mode, ExecMode::Decode);
        assert_eq!(plan1.step.members.len(), 4);

        // Next round with first 4 now having generated=1 -> seq 5 (generated=0) is prioritized first!
        let ready5_next: Vec<SeqView<'_>> = (0..5)
            .map(|i| {
                running_seq(
                    i + 1,
                    i as u32,
                    0,
                    false,
                    if i < 4 { 1 } else { 0 },
                    &prompt,
                )
            })
            .collect();
        let plan2 = pol
            .plan(&SchedView {
                caps: &caps,
                ready: &ready5_next,
                in_flight_steps: 0,
            })
            .expect("fair bucket 4");
        assert_eq!(plan2.step.members.len(), 4);
        assert_eq!(
            plan2.step.members[0].slot, 4,
            "lagging seq 5 must not starve"
        );

        // 10 ready decode sequences -> capped at max bucket 8 (never overflows to eager mode).
        let ready10: Vec<SeqView<'_>> = (0..10)
            .map(|i| running_seq(i + 1, i as u32, 0, false, 0, &prompt))
            .collect();
        let plan10 = pol
            .plan(&SchedView {
                caps: &caps,
                ready: &ready10,
                in_flight_steps: 0,
            })
            .expect("bucket 8");
        assert_eq!(plan10.step.members.len(), 8);

        // SpecDraft / SpecVerify also align to their declared buckets (5 -> 4).
        let mut spec_pol = DefaultPolicy {
            spec_width: 2,
            lookahead: true,
            ..Default::default()
        };
        let spec_plan = spec_pol
            .plan(&SchedView {
                caps: &caps,
                ready: &ready5,
                in_flight_steps: 0,
            })
            .expect("spec draft bucket 4");
        assert_eq!(spec_plan.step.mode, ExecMode::SpecDraft);
        assert_eq!(spec_plan.step.members.len(), 4);
    }

    #[test]
    fn chunked_prefill_lookahead_queues_subsequent_chunks_from_upper() {
        let prompt: Vec<u32> = (0..20).collect();
        let caps = test_caps(4, Vec::new());
        let mut pol = DefaultPolicy {
            prefill_chunk: 8,
            lookahead: true,
            ..Default::default()
        };

        // Chunk 0 already in flight (upper=8, in_flight=1, phase=Prefill{next:0}).
        let ready = [SeqView {
            id: 1,
            slot: 0,
            phase: Phase::Prefill { next: 0 },
            committed: 0,
            upper: 8,
            in_flight: 1,
            drafted: false,
            can_chain_draft: false,
            drafted_width: 0,
            has_sampled: false,
            generated: 0,
            max_new_tokens: 8,
            tokens: &prompt,
            media: &[],
            prompt_len: 20,
            priority: 0,
            prefill_only: false,
            wait_ms: 0,
            service_age: Default::default(),
            prefill_directive: PrefillRequestDirective::default(),
            constraint_pending: false,
            constraint_host_cursor: false,
            constraint_in_self_loop: false,
        }];
        let plan = pol
            .plan(&SchedView {
                caps: &caps,
                ready: &ready,
                in_flight_steps: 1,
            })
            .expect("chunk 1 lookahead");
        assert_eq!(plan.step.mode, ExecMode::ChunkedPrefill);
        assert_eq!(plan.step.members[0].position, 8);
        assert_eq!(plan.step.members[0].tokens_len, 8);
        assert_eq!(plan.step.tokens, (8..16).collect::<Vec<u32>>());
    }

    fn prefill_seq<'a>(
        id: u64,
        slot: u32,
        tokens: &'a [u32],
        wait_ms: u64,
        directive: PrefillRequestDirective,
    ) -> SeqView<'a> {
        SeqView {
            id,
            slot,
            phase: Phase::Prefill { next: 0 },
            committed: 0,
            upper: 0,
            in_flight: 0,
            drafted: false,
            can_chain_draft: false,
            drafted_width: 0,
            has_sampled: false,
            generated: 0,
            max_new_tokens: 16,
            tokens,
            media: &[],
            prompt_len: tokens.len() as u64,
            priority: 0,
            prefill_only: true,
            wait_ms,
            service_age: Default::default(),
            prefill_directive: directive,
            constraint_pending: false,
            constraint_host_cursor: false,
            constraint_in_self_loop: false,
        }
    }

    fn member_rows(plan: &StepPlan, slot: u32) -> Option<(u32, bool)> {
        plan.members.iter().find_map(|m| {
            if m.slot == slot {
                match m.advance {
                    Advance::Prefill { rows, sample } => Some((rows, sample)),
                    _ => None,
                }
            } else {
                None
            }
        })
    }

    #[test]
    fn late_trim_refills_a_vacated_seat_with_aligned_early_rows() {
        let mut caps = test_caps(4, Vec::new());
        caps.max_batch_tokens = 16;
        caps.page_tokens = 4;
        caps.extensions = serde_json::json!({"late_tail": 8});
        let mut policy = DefaultPolicy {
            max_batch_members: 2,
            max_prefill_late_rows: 8,
            ..Default::default()
        };
        policy.prefill_assembly.min_chunk_tokens = 8;
        let ready = [
            prefill_seq(1, 0, &[1; 8], 0, Default::default()),
            prefill_seq(2, 1, &[2; 8], 0, Default::default()),
            prefill_seq(3, 2, &[3; 32], 0, Default::default()),
        ];
        let plan = policy
            .plan(&SchedView {
                caps: &caps,
                ready: &ready,
                in_flight_steps: 0,
            })
            .unwrap();
        assert_eq!(member_rows(&plan, 0), Some((8, true)));
        assert_eq!(member_rows(&plan, 1), None);
        assert_eq!(member_rows(&plan, 2), Some((8, false)));
        assert_eq!(plan.step.tokens, [[1; 8], [3; 8]].concat());
        let smaller = policy
            .plan_with_refill_limit(
                &SchedView {
                    caps: &caps,
                    ready: &ready,
                    in_flight_steps: 0,
                },
                12,
            )
            .unwrap();
        assert_eq!(smaller.step.tokens, [1; 8]);
        assert_eq!(
            policy
                .progress
                .allocator
                .as_ref()
                .unwrap()
                .refill_candidates()
                .map(|(id, _, _)| id)
                .collect::<Vec<_>>(),
            [3]
        );
    }

    #[test]
    fn intermediate_rows_cannot_take_every_contested_turn() {
        let mut caps = test_caps(4, Vec::new());
        caps.max_seqs = 1;
        let tokens = vec![1; 140_000];
        let ready: Vec<_> = [65_536, 0, 131_073]
            .into_iter()
            .enumerate()
            .map(|(i, pos)| {
                let rem = if i == 0 { 1 } else { 128 };
                let mut seq = prefill_seq(
                    i as u64,
                    i as u32,
                    &tokens[..pos + rem],
                    0,
                    Default::default(),
                );
                seq.phase = Phase::Prefill { next: pos as u64 };
                seq.upper = pos as u64;
                seq
            })
            .collect();
        let mut policy = DefaultPolicy::default();
        let mut seen = [false; 3];
        for _ in 0..256 {
            let plan = policy
                .plan(&SchedView {
                    caps: &caps,
                    ready: &ready,
                    in_flight_steps: 0,
                })
                .unwrap();
            seen[plan.step.members[0].slot as usize] = true;
            accept(&mut policy, &plan);
        }
        assert_eq!(seen, [true; 3]);
    }

    #[test]
    fn ragged_prefill_packs_all_cursors_and_advances_under_arrivals() {
        let mut caps = test_caps(4, Vec::new());
        caps.max_batch_tokens = 16384;
        let tokens = vec![1; 2_097_152];
        let mut policy = DefaultPolicy::default();
        let mut cursor = 1_048_576;
        for turn in 0..32 {
            let starts = [0, 16_384, 262_144, cursor];
            let mut ready = Vec::new();
            for (slot, start) in starts.into_iter().enumerate() {
                let long = slot == 3;
                let mut seq = prefill_seq(
                    if long { 0 } else { 1 + 3 * turn + slot as u64 },
                    slot as u32,
                    if long {
                        &tokens
                    } else {
                        &tokens[..start + 2048]
                    },
                    0,
                    Default::default(),
                );
                seq.upper = start as u64;
                seq.phase = Phase::Prefill { next: seq.upper };
                ready.push(seq);
            }
            let plan = policy
                .plan(&SchedView {
                    caps: &caps,
                    ready: &ready,
                    in_flight_steps: 0,
                })
                .unwrap();
            assert_eq!(plan.step.tokens.len(), 16384);
            assert_eq!(plan.step.members.len(), 4);
            for member in &plan.step.members {
                assert_eq!(member.position, starts[member.slot as usize] as u64);
            }
            let advance = plan
                .step
                .members
                .iter()
                .find(|m| m.slot == 3)
                .unwrap()
                .tokens_len as usize;
            assert!(advance >= 10240);
            cursor += advance;
            accept(&mut policy, &plan);
        }
    }

    #[test]
    fn each_planned_member_obeys_its_own_chunk_and_the_shared_token_budget() {
        let mut caps = test_caps(4, Vec::new());
        caps.page_tokens = 16;
        caps.max_batch_tokens = 128;
        let prompt = [1; 512];
        let ready = [
            prefill_seq(
                1,
                0,
                &prompt,
                0,
                PrefillRequestDirective {
                    max_chunk_tokens: Some(32),
                    ..Default::default()
                },
            ),
            prefill_seq(2, 1, &prompt, 0, Default::default()),
        ];
        let plan = DefaultPolicy::default()
            .plan(&SchedView {
                caps: &caps,
                ready: &ready,
                in_flight_steps: 0,
            })
            .unwrap();
        assert_eq!(member_rows(&plan, 0), Some((32, false)));
        assert_eq!(member_rows(&plan, 1), Some((96, false)));
    }

    #[test]
    fn minimum_chunks_and_member_limit_apply_to_a_full_virtual_window() {
        let mut caps = test_caps(4, Vec::new());
        caps.page_tokens = 16;
        caps.max_batch_tokens = 128;
        let prompt = [1; 512];
        let ready: Vec<_> = (0..8)
            .map(|slot| prefill_seq(slot.into(), slot, &prompt, 0, Default::default()))
            .collect();
        for (min, members) in [(64, 8), (16, 2)] {
            let mut policy = DefaultPolicy::default();
            policy.set_prefill_assembly_config(PrefillAssemblyConfig {
                min_chunk_tokens: min,
                max_concurrent_prefills: members,
                ..Default::default()
            });
            let mut seen = std::collections::HashSet::new();
            for _ in 0..32 {
                let plan = policy
                    .plan(&SchedView {
                        caps: &caps,
                        ready: &ready,
                        in_flight_steps: 0,
                    })
                    .unwrap();
                assert!(plan.members.len() <= 2);
                assert_eq!(plan.step.tokens.len(), 128);
                for m in &plan.step.members {
                    assert!(m.tokens_len >= min && m.tokens_len.is_multiple_of(16));
                    seen.insert(m.slot);
                }
                accept(&mut policy, &plan);
            }
            assert_eq!(seen.len(), 8);
        }
    }

    #[test]
    fn one_row_prompt_suffix_requires_unambiguous_mixed_members() {
        let prompt = [1, 2, 3];
        let mut suffix = prefill_seq(1, 0, &prompt, 0, PrefillRequestDirective::default());
        suffix.phase = Phase::Prefill { next: 2 };
        suffix.committed = 2;
        suffix.upper = 2;
        let ready = [suffix, running_seq(2, 1, 0, false, 1, &prompt)];
        let mut caps = test_caps(4, Vec::new());
        let plan = |caps: &Capabilities| {
            DefaultPolicy::default()
                .plan(&SchedView {
                    caps,
                    ready: &ready,
                    in_flight_steps: 0,
                })
                .unwrap()
        };
        let separate = plan(&caps);
        assert_eq!(separate.step.mode, ExecMode::Prefill);
        assert_eq!(separate.step.tokens, [3]);
        caps.features
            .push(crate::planning::MIXED_INPUT_SOURCE_V1.into());
        let combined = plan(&caps);
        assert_eq!(combined.step.mode, ExecMode::Mixed);
        assert_eq!(combined.step.members[0].input_source, InputSource::Tokens);
        assert_eq!(
            combined.step.members[1].input_source,
            InputSource::UseLastSampled
        );
    }

    #[test]
    fn a_mixed_launch_preserves_atomic_prompts_without_chunk_support() {
        let mut caps = test_caps(4, Vec::new());
        caps.modes.retain(|m| *m != ExecMode::ChunkedPrefill);
        caps.max_batch_tokens = 128;
        let prompt = [1; 128];
        let ready = [
            prefill_seq(1, 0, &prompt, 0, Default::default()),
            prefill_seq(2, 1, &prompt[..32], 0, Default::default()),
            running_seq(3, 2, 0, false, 1, &prompt),
        ];
        let plan = DefaultPolicy::default()
            .plan(&SchedView {
                caps: &caps,
                ready: &ready,
                in_flight_steps: 0,
            })
            .unwrap();
        assert_eq!(plan.step.mode, ExecMode::Mixed);
        assert_eq!(member_rows(&plan, 0), None);
        assert_eq!(member_rows(&plan, 1), Some((32, true)));
    }

    #[test]
    fn whole_prompts_rotate_with_short_arrivals_and_decode() {
        let mut caps = test_caps(4, Vec::new());
        caps.modes.retain(|m| *m != ExecMode::ChunkedPrefill);
        let tokens = [1; 128];
        for short in [1, 32] {
            let mut policy = DefaultPolicy::default();
            let mut served = [0; 4];
            for turn in 0..12 {
                let ready = [
                    prefill_seq(1, 0, &tokens, 0, Default::default()),
                    prefill_seq(2, 1, &tokens, 0, Default::default()),
                    prefill_seq(10 + turn, 2, &tokens[..short], 0, Default::default()),
                    running_seq(3, 3, 0, false, 1, &tokens),
                ];
                let view = SchedView {
                    caps: &caps,
                    ready: &ready,
                    in_flight_steps: 0,
                };
                let preview = policy.plan(&view).unwrap();
                let plan = policy.plan(&view).unwrap();
                assert_eq!(preview.step.mode, plan.step.mode);
                for m in &plan.members {
                    if m.slot < 2 {
                        assert_eq!(member_rows(&plan, m.slot), Some((128, true)));
                    }
                    served[m.slot as usize] += 1;
                }
                accept(&mut policy, &plan);
            }
            assert!(served.iter().all(|&n| n > 0), "{served:?}");
        }
    }

    #[test]
    fn mixed_batch_reserves_decode_quota_under_large_prefill() {
        let large_prompt: Vec<u32> = (0..512).collect();
        let dec_prompt = [1u32, 2, 3, 4];
        let mut caps = test_caps(4, Vec::new());
        caps.max_seqs = 8;
        caps.max_batch_tokens = 128;

        let ready = [
            prefill_seq(1, 0, &large_prompt, 0, PrefillRequestDirective::default()),
            running_seq(2, 1, 0, false, 1, &dec_prompt),
            running_seq(3, 2, 0, false, 1, &dec_prompt),
            running_seq(4, 3, 0, false, 1, &dec_prompt),
        ];

        let mut pol = DefaultPolicy {
            allow_mixed: true,
            ..Default::default()
        };
        let plan = pol
            .plan(&SchedView {
                caps: &caps,
                ready: &ready,
                in_flight_steps: 0,
            })
            .expect("mixed plan");
        assert_eq!(plan.step.mode, ExecMode::Mixed);
        let decode_count = plan
            .members
            .iter()
            .filter(|m| matches!(m.advance, Advance::Decode { .. }))
            .count();
        assert_eq!(
            decode_count, 3,
            "all 3 decodes must be reserved in Mixed batch"
        );
        let room = caps.max_batch_tokens - decode_count as u32;
        assert_eq!(
            member_rows(&plan, 0),
            Some((room / caps.page_tokens * caps.page_tokens, false))
        );
    }

    pub(super) fn accept(policy: &mut DefaultPolicy, plan: &StepPlan) {
        let members: Vec<_> = plan
            .step
            .members
            .iter()
            .map(|m| crate::MemberView {
                slot: m.slot,
                req: u64::from(m.slot),
                position: m.position,
                tokens_offset: m.tokens_offset,
                tokens_len: m.tokens_len,
                input_source: m.input_source,
                spec_width: m.spec_width,
            })
            .collect();
        policy.on_submitted(&crate::SubmittedStep {
            ticket: crate::planning::Ticket(1),
            members: &members,
        });
    }

    #[test]
    fn competing_prompts_and_draft_cycles_keep_both_phases_progressing() {
        let caps = test_caps(2, Vec::new());
        let prompt = [1; 16];
        let mut ready = [
            prefill_seq(1, 0, &prompt, 0, Default::default()),
            running_seq(2, 1, 0, false, 1, &prompt),
        ];
        let mut pol = DefaultPolicy {
            spec_width: 3,
            ..Default::default()
        };
        for expected in [ExecMode::Prefill, ExecMode::SpecDraft, ExecMode::SpecVerify]
            .into_iter()
            .cycle()
            .take(30)
        {
            let view = SchedView {
                caps: &caps,
                ready: &ready,
                in_flight_steps: 0,
            };
            let plan = pol.plan(&view).unwrap();
            assert_eq!(plan.step.mode, expected);
            pol.on_not_submitted();
            pol.on_submitted(&crate::SubmittedStep {
                ticket: crate::planning::Ticket(7),
                members: &[],
            });
            let retry = pol.plan(&view).unwrap();
            assert_eq!(retry.step.mode, expected);
            accept(&mut pol, &retry);
            ready[1].drafted = expected == ExecMode::SpecDraft;
            ready[1].drafted_width = if ready[1].drafted { 3 } else { 0 };
        }
    }

    #[test]
    fn direct_host_verify_rotates_past_fresh_short_requests() {
        let caps = test_caps(2, Vec::new());
        let ready = [
            running_seq(1, 0, 0, false, 1, &[1; 8]),
            running_seq(2, 1, 0, false, 20, &[1; 8]),
        ];
        let view = SchedView {
            caps: &caps,
            ready: &ready,
            in_flight_steps: 0,
        };
        let mut policy = DefaultPolicy {
            spec_width: 3,
            max_batch_members: 1,
            ..Default::default()
        };
        for slot in [0, 1, 0, 1] {
            let mut plan = policy.plan(&view).unwrap();
            assert_eq!(plan.step.mode, ExecMode::SpecDraft);
            assert_eq!(plan.step.members[0].slot, slot);
            plan.step.members[0].input_source = InputSource::UseDraftBuffer;
            accept(&mut policy, &plan);
        }
    }

    #[test]
    fn exclusive_prompt_turns_share_with_decodes_and_rotate_busy_slots() {
        for (allow_mixed, rows) in [(false, 8), (true, 1)] {
            let caps = test_caps(
                2,
                vec![StepBucket {
                    mode: ExecMode::Decode,
                    rows: vec![1],
                    contexts: Vec::new(),
                }],
            );
            let prompt = [1; 8];
            let ready = [
                prefill_seq(1, 0, &prompt[..rows], 0, Default::default()),
                running_seq(2, 1, 0, false, 30, &prompt),
                running_seq(3, 2, 0, false, 0, &prompt),
            ];
            let mut pol = DefaultPolicy {
                allow_mixed,
                ..Default::default()
            };
            let view = SchedView {
                caps: &caps,
                ready: &ready,
                in_flight_steps: 0,
            };
            let mut served = [0; 3];
            for _ in 0..32 {
                let plan = pol.plan(&view).unwrap();
                assert_eq!(plan.step.members.len(), 1);
                served[plan.step.members[0].slot as usize] += 1;
                accept(&mut pol, &plan);
            }
            assert_eq!(served, [16, 8, 8]);
        }
    }

    #[test]
    fn adaptive_fallback_can_mix_but_never_decodes_an_unfinished_verify() {
        let caps = test_caps(4, Vec::new());
        let prompt = [1; 16];
        let mut ready = [
            prefill_seq(1, 0, &prompt, 0, Default::default()),
            running_seq(2, 1, 0, false, 1, &prompt),
            running_seq(3, 2, 0, false, 1, &prompt),
            running_seq(4, 3, 1, false, 1, &prompt),
        ];
        ready[3].drafted_width = 3;
        let mut pol = DefaultPolicy {
            adaptive_spec_widths: vec![(1, 3)],
            ..Default::default()
        };
        let view = SchedView {
            caps: &caps,
            ready: &ready,
            in_flight_steps: 1,
        };
        let mixed = pol.plan(&view).unwrap();
        assert_eq!(mixed.step.mode, ExecMode::Mixed);
        assert_eq!(mixed.members.len(), 3);
        assert!(mixed.members.iter().all(|m| m.slot != 3));
    }

    #[test]
    fn split_verification_turns_interleave_prompts_without_losing_drafts() {
        let caps = test_caps(4, Vec::new());
        let prompt = [1; 16];
        let mut ready = [
            prefill_seq(1, 0, &prompt, 0, Default::default()),
            running_seq(2, 1, 0, true, 1, &prompt),
            running_seq(3, 2, 0, true, 1, &prompt),
        ];
        ready[1].drafted_width = 3;
        ready[2].drafted_width = 2;
        let mut pol = DefaultPolicy {
            spec_width: 3,
            ..Default::default()
        };
        for (mode, width) in [
            (ExecMode::SpecVerify, 3),
            (ExecMode::Prefill, 0),
            (ExecMode::SpecVerify, 2),
        ] {
            let view = SchedView {
                caps: &caps,
                ready: &ready,
                in_flight_steps: 0,
            };
            let plan = pol.plan(&view).unwrap();
            assert_eq!(plan.step.mode, mode);
            assert_eq!(plan.step.members[0].spec_width, width);
            accept(&mut pol, &plan);
            ready[1].drafted = false;
            ready[1].drafted_width = 0;
        }
    }

    #[test]
    fn spec_mode_does_not_starve_prefill_and_checks_verify_budget() {
        let prompt: Vec<u32> = (0..16).collect();
        let mut caps = test_caps(4, Vec::new());
        caps.max_batch_tokens = 128;

        let mut pol = DefaultPolicy {
            spec_width: 3,
            lookahead: true,
            ..Default::default()
        };

        // 1. When a drafted sequence is ready to verify, SpecVerify finishes first.
        let drafted_and_prefill = [
            running_seq(1, 0, 0, true, 1, &prompt),
            prefill_seq(2, 1, &prompt, 0, PrefillRequestDirective::default()),
        ];
        let p_verify = pol
            .plan(&SchedView {
                caps: &caps,
                ready: &drafted_and_prefill,
                in_flight_steps: 0,
            })
            .expect("verify completes pending draft");
        assert_eq!(p_verify.step.mode, ExecMode::SpecVerify);

        // 2. Once to_verify is empty, waiting Prefill runs instead of continuously re-drafting.
        let undrafted_and_prefill = [
            running_seq(1, 0, 0, false, 1, &prompt),
            prefill_seq(2, 1, &prompt, 0, PrefillRequestDirective::default()),
        ];
        let p_prefill = pol
            .plan(&SchedView {
                caps: &caps,
                ready: &undrafted_and_prefill,
                in_flight_steps: 0,
            })
            .expect("prefill must not starve behind SpecDraft");
        assert_eq!(p_prefill.step.mode, ExecMode::Prefill);
        assert_eq!(p_prefill.step.members[0].slot, 1);

        // 3. SpecVerify budget check: max_batch_tokens < k + 1 must not schedule over-budget verify.
        caps.max_batch_tokens = 3; // < spec_width (3) + 1 = 4
        let only_verify = [running_seq(1, 0, 0, true, 1, &prompt)];
        assert!(
            pol.plan(&SchedView {
                caps: &caps,
                ready: &only_verify,
                in_flight_steps: 0,
            })
            .is_none(),
            "must not schedule SpecVerify when max_batch_tokens < spec_width + 1"
        );
    }

    #[test]
    fn prefill_aligns_end_position_and_respects_unchunked_capability() {
        let tokens: Vec<u32> = (0..256).collect();
        let mut pol = DefaultPolicy::default();
        // End-position page alignment with unaligned start_pos=10, single-candidate path:
        // cap=50, start_pos=10 -> end=60 -> aligned_end=48 -> rows=38 so (10+38)%16 == 0.
        let mut single_unaligned =
            prefill_seq(10, 0, &tokens, 0, PrefillRequestDirective::default());
        single_unaligned.phase = Phase::Prefill { next: 10 };
        single_unaligned.committed = 10;
        single_unaligned.upper = 10;
        let mut caps_small = test_caps(4, Vec::new());
        caps_small.page_tokens = 16;
        caps_small.max_batch_tokens = 50;
        let plan_single = pol
            .plan(&SchedView {
                caps: &caps_small,
                ready: &[single_unaligned],
                in_flight_steps: 0,
            })
            .expect("single unaligned plan");
        let (rows, sample) = member_rows(&plan_single, 0).expect("single member");
        assert!(!sample);
        assert_eq!(
            rows, 38,
            "end position (10 + 38 = 48) must align to page_tokens=16"
        );
        assert_eq!((10 + rows) % 16, 0);

        // Without ChunkedPrefill capability, do not proactively split prompts <= token_budget.
        let mut caps_no_chunk = test_caps(4, Vec::new());
        caps_no_chunk.page_tokens = 16;
        caps_no_chunk.max_batch_tokens = 128;
        caps_no_chunk
            .modes
            .retain(|&m| m != ExecMode::ChunkedPrefill);
        let prompt_100: Vec<u32> = (0..100).collect();
        let ready_two = [
            prefill_seq(1, 0, &prompt_100, 0, PrefillRequestDirective::default()),
            prefill_seq(2, 1, &prompt_100, 0, PrefillRequestDirective::default()),
        ];
        let mut pol_chunk = DefaultPolicy {
            prefill_chunk: 32,
            ..Default::default()
        };
        let plan_no_chunk = pol_chunk
            .plan(&SchedView {
                caps: &caps_no_chunk,
                ready: &ready_two,
                in_flight_steps: 0,
            })
            .expect("unchunked plan");
        assert_eq!(plan_no_chunk.step.mode, ExecMode::Prefill);
        assert_eq!(plan_no_chunk.step.members.len(), 1);
        assert_eq!(member_rows(&plan_no_chunk, 0), Some((100, true)));
    }

    #[test]
    fn mixed_output_budgets_share_width_but_never_exceed_context() {
        let mut caps = test_caps(4, vec![]);
        caps.max_seqs = 128;
        caps.max_batch_tokens = 1024;
        caps.features
            .push("vendor.keel.spec_budget_truncation".into());
        caps.extensions = serde_json::json!({"max_context_tokens": 100, "max_spec_tokens": 4});
        let mut policy = DefaultPolicy {
            adaptive_spec_widths: vec![(64, 4), (128, 3)],
            ..Default::default()
        };
        let mut ready: Vec<_> = (0..128)
            .map(|i| running_seq(u64::from(i), i, 0, false, 1, &[4]))
            .collect();
        let mut check = |ready: &[SeqView<'_>], width| {
            let plan = policy
                .plan(&SchedView {
                    caps: &caps,
                    ready,
                    in_flight_steps: 0,
                })
                .unwrap();
            assert_eq!(
                plan.step.mode,
                if width == 0 {
                    ExecMode::Decode
                } else {
                    ExecMode::SpecDraft
                }
            );
            assert_eq!(plan.step.members.len(), ready.len());
            assert!(plan.step.members.iter().all(|m| m.spec_width == width));
        };
        for budget in 2..=4 {
            ready[0].max_new_tokens = budget;
            check(&ready, 3);
            check(&ready[..64], 4);
            check(&ready[..1], (budget - 2) as u16);
        }
        ready[0].max_new_tokens = 2;
        ready[0].upper = 2;
        for s in &mut ready {
            s.max_new_tokens = 2;
        }
        check(&ready, 0);
        ready[63].max_new_tokens = 4;
        check(&ready, 2);
    }

    #[test]
    fn priority_rotation_survives_replanning_and_changes_of_cohort() {
        for fused in [false, true] {
            let mut caps = test_caps(2, vec![]);
            if fused {
                caps.features.push(FUSED_SPEC_FAST.into());
            }
            caps.extensions = serde_json::json!({"max_context_tokens": 100, "max_spec_tokens": 4});
            let mut policy = DefaultPolicy {
                spec_width: 4,
                max_batch_members: 1,
                ..Default::default()
            };
            let mut ready: Vec<_> = (0..6)
                .map(|i| running_seq(i.into(), i, 0, false, 1, &[4]))
                .collect();
            ready[0].priority = 20;
            ready[1].priority = 10;
            ready[2].priority = 20;
            ready[2].constraint_host_cursor = true;
            ready[3].upper = 99;
            ready[4].constraint_host_cursor = true;
            let mut served = [0; 6];
            for round in 0..60 {
                ready[0].id += 100;
                ready[4].constraint_in_self_loop = round % 2 == 0;
                let view = SchedView {
                    caps: &caps,
                    ready: &ready,
                    in_flight_steps: 0,
                };
                let rejected = policy.plan(&view).unwrap();
                policy.on_not_submitted();
                let plan = policy.plan(&view).unwrap();
                let m = &plan.step.members[0];
                assert_eq!(m.slot, rejected.step.members[0].slot);
                assert_eq!(plan.step.members.len(), 1);
                if m.slot == 2 || m.slot == 3 || (m.slot == 4 && round % 2 != 0) {
                    assert_eq!(m.spec_width, 0);
                }
                served[m.slot as usize] += 1;
                accept(&mut policy, &plan);
            }
            assert!(served.iter().all(|&n| n > 0), "{served:?}");
            assert!(served[0] > served[5]);
        }
    }

    #[test]
    fn compacted_suffix_gets_rotation_credit_on_paired_verify() {
        let caps = test_caps(2, vec![]);
        let mut ready: Vec<_> = (0..3)
            .map(|i| running_seq(i.into(), i, 0, false, 1, &[4]))
            .collect();
        ready[0].priority = 20;
        ready[1].priority = 10;
        let mut policy = DefaultPolicy {
            spec_width: 3,
            max_batch_members: 2,
            ..Default::default()
        };
        let view = SchedView {
            caps: &caps,
            ready: &ready,
            in_flight_steps: 0,
        };
        let mut draft = policy.plan(&view).unwrap();
        draft.step.members.remove(0);
        accept(&mut policy, &draft);
        assert_eq!(policy.progress.rotation.bypasses, 1);
        for seq in &mut ready[..2] {
            seq.drafted = true;
            seq.drafted_width = 3;
        }
        let verify = policy
            .plan(&SchedView {
                caps: &caps,
                ready: &ready,
                in_flight_steps: 0,
            })
            .unwrap();
        assert_eq!(verify.step.mode, ExecMode::SpecVerify);
        accept(&mut policy, &verify);
        assert_eq!(policy.progress.rotation.next, 1);
        assert_eq!(policy.progress.rotation.bypasses, 0);
    }

    #[test]
    fn fused_only_decode_rotates_when_one_member_consumes_all_rows() {
        let mut caps = test_caps(2, vec![]);
        caps.features.push("fused".into());
        caps.max_batch_tokens = 4;
        let mut policy = DefaultPolicy {
            spec_width: 3,
            ..Default::default()
        };
        let mut ready = [
            running_seq(1, 0, 0, false, 1, &[4]),
            running_seq(2, 1, 0, false, 1, &[4]),
        ];
        ready[0].priority = 10;
        let mut seen = [false; 2];
        for _ in 0..6 {
            let plan = policy
                .plan(&SchedView {
                    caps: &caps,
                    ready: &ready,
                    in_flight_steps: 0,
                })
                .unwrap();
            assert_eq!(plan.step.members.len(), 1);
            seen[plan.step.members[0].slot as usize] = true;
            accept(&mut policy, &plan);
        }
        assert_eq!(seen, [true; 2]);
    }

    #[test]
    fn blocked_tails_do_not_push_healthy_members_past_the_final_tier() {
        let mut caps = test_caps(2, vec![]);
        caps.extensions = serde_json::json!({"max_context_tokens": 100});
        let mut policy = DefaultPolicy {
            adaptive_spec_widths: vec![(1, 4)],
            draft_block_rows: 5,
            ..Default::default()
        };
        let mut ready = [
            running_seq(1, 0, 0, false, 1, &[4]),
            running_seq(2, 1, 0, false, 1, &[4]),
        ];
        ready[1].upper = 98;
        ready[1].max_new_tokens = 3;
        let view = SchedView {
            caps: &caps,
            ready: &ready,
            in_flight_steps: 0,
        };
        let wide = policy.plan(&view).unwrap();
        assert_eq!(wide.step.mode, ExecMode::SpecDraft);
        assert_eq!((wide.step.members.len(), wide.step.members[0].slot), (1, 0));
        accept(&mut policy, &wide);
        let tail = policy.plan(&view).unwrap();
        assert_eq!(tail.step.mode, ExecMode::Decode);
        assert_eq!((tail.step.members.len(), tail.step.members[0].slot), (1, 1));
    }

    #[test]
    fn headroom_tails_rotate_after_submitted_wide_drafts() {
        let mut caps = test_caps(2, vec![]);
        caps.extensions = serde_json::json!({"max_context_tokens": 100, "max_spec_tokens": 4});
        caps.features.push(SPEC_BUDGET_TRUNCATION.into());
        let mut policy = DefaultPolicy {
            spec_width: 4,
            draft_block_rows: 5,
            max_batch_members: 1,
            ..Default::default()
        };
        let mut ready: Vec<_> = (0..4)
            .map(|i| running_seq(i.into(), i, 0, false, 1, &[4]))
            .collect();
        ready[0].upper = 97;
        ready[1].upper = 99;
        let view = SchedView {
            caps: &caps,
            ready: &ready,
            in_flight_steps: 0,
        };
        let rejected = policy.plan(&view).unwrap();
        assert_eq!(rejected.step.members[0].spec_width, 4);
        policy.on_not_submitted();
        for slot in [2, 0, 3, 1, 2, 0] {
            let plan = policy.plan(&view).unwrap();
            let m = &plan.step.members[0];
            assert_eq!(m.slot, slot);
            assert_eq!(m.spec_width, if slot < 2 { 0 } else { 4 });
            assert!(m.position + u64::from(m.spec_width) < 100);
            accept(&mut policy, &plan);
        }
    }

    #[test]
    fn narrow_proposals_still_need_room_for_a_fixed_draft_block() {
        let mut caps = test_caps(4, vec![]);
        caps.extensions = serde_json::json!({"max_context_tokens": 100});
        let mut policy = DefaultPolicy {
            spec_width: 2,
            ..Default::default()
        };
        policy.set_draft_block_rows(5);
        let mut ready = [running_seq(1, 0, 0, false, 1, &[1])];
        for (pos, expected) in [(95, ExecMode::SpecDraft), (96, ExecMode::Decode)] {
            ready[0].upper = pos;
            let plan = policy.plan(&SchedView {
                caps: &caps,
                ready: &ready,
                in_flight_steps: 0,
            });
            assert_eq!(plan.unwrap().step.mode, expected);
        }
    }

    #[test]
    fn single_member_turns_rotate_within_draft_and_deferred_decode() {
        let caps = test_caps(2, vec![]);
        let mut policy = DefaultPolicy {
            max_batch_members: 1,
            spec_width: 4,
            ..Default::default()
        };
        let mut ready: Vec<_> = (0..5)
            .map(|i| running_seq(u64::from(i), i, 0, false, 1, &[4]))
            .collect();
        ready[0].constraint_host_cursor = true;
        ready[1].constraint_host_cursor = true;
        ready[2].max_new_tokens = 2;
        ready[3].constraint_host_cursor = true;
        ready[3].constraint_in_self_loop = true;
        let view = SchedView {
            caps: &caps,
            ready: &ready,
            in_flight_steps: 0,
        };
        let mut served = [0; 5];
        for _ in 0..12 {
            let plan = policy.plan(&view).unwrap();
            let slot = plan.step.members[0].slot as usize;
            assert_eq!(
                plan.step.mode,
                if slot < 3 {
                    ExecMode::Decode
                } else {
                    ExecMode::SpecDraft
                }
            );
            served[slot] += 1;
            accept(&mut policy, &plan);
        }
        assert_eq!(served, [2, 2, 2, 3, 3]);
    }

    #[test]
    fn strict_budget_engine_rotates_deferred_tails_only_after_submission() {
        let caps = test_caps(4, vec![]);
        let mut policy = DefaultPolicy {
            spec_width: 4,
            ..Default::default()
        };
        let mut ready: Vec<_> = (0..5)
            .map(|i| running_seq(u64::from(i), i, 0, false, 1, &[4]))
            .collect();
        for (s, budget) in ready.iter_mut().zip([2, 3, 4]) {
            s.max_new_tokens = budget;
        }
        let view = SchedView {
            caps: &caps,
            ready: &ready,
            in_flight_steps: 0,
        };
        for _ in 0..2 {
            let draft = policy.plan(&view).unwrap();
            assert_eq!(draft.step.mode, ExecMode::SpecDraft);
            assert_eq!(draft.step.members.len(), 2);
            assert!(
                draft
                    .step
                    .members
                    .iter()
                    .all(|m| m.slot >= 3 && m.spec_width == 4)
            );
            policy.on_not_submitted();
        }
        let draft = policy.plan(&view).unwrap();
        accept(&mut policy, &draft);
        let tails = policy.plan(&view).unwrap();
        assert_eq!(tails.step.mode, ExecMode::Decode);
        assert_eq!(tails.step.members.len(), 3);
        assert!(tails.step.members.iter().all(|m| m.slot < 3));
        accept(&mut policy, &tails);
        assert_eq!(policy.plan(&view).unwrap().step.mode, ExecMode::SpecDraft);
    }

    #[test]
    fn spec_draft_caps_batch_to_verify_token_capacity_and_adapts_width() {
        let prompt = [1u32, 2, 3, 4];
        let mut caps = test_caps(4, Vec::new());
        caps.max_seqs = 600;
        caps.max_batch_tokens = 1024;
        caps.extensions = serde_json::json!({"max_spec_tokens": 4});

        // 1. Fixed K=4 with B=256 and max_batch_tokens=1024:
        //    max_verify_by_tokens = 1024 / 5 = 204 -> SpecDraft MUST cap at 204 (not 256!)
        //    so every drafted batch fits into a single paired SpecVerify step.
        let mut fixed_pol = DefaultPolicy {
            spec_width: 4,
            ..Default::default()
        };
        let ready256: Vec<SeqView<'_>> = (0..256)
            .map(|i| running_seq(i + 1, i as u32, 0, false, 1, &prompt))
            .collect();
        let draft_fixed = fixed_pol
            .plan(&SchedView {
                caps: &caps,
                ready: &ready256,
                in_flight_steps: 0,
            })
            .expect("fixed spec draft");
        assert_eq!(draft_fixed.step.mode, ExecMode::SpecDraft);
        assert_eq!(draft_fixed.step.members.len(), 204);
        assert!(draft_fixed.step.members.iter().all(|m| m.spec_width == 4));

        // 2. Adaptive schedule [(64, 4), (256, 3), (512, 2)]:
        //    - B=32 -> K=4 (32 * 5 = 160 <= 1024)
        //    - B=256 -> K=3 (256 * 4 = 1024 <= 1024 -> all 256 fit in ONE Verify step!)
        //    - B=512 -> K=2 (512 * 3 = 1536 -> capped to 1024/3 = 341)
        //    - B=600 -> K=0 -> gracefully falls back to ExecMode::Decode (zero stall!)
        let mut adapt_pol = DefaultPolicy {
            adaptive_spec_widths: vec![(64, 4), (256, 3), (384, 2), (512, 1)],
            ..Default::default()
        };
        let ready32: Vec<SeqView<'_>> = (0..32)
            .map(|i| running_seq(i + 1, i as u32, 0, false, 1, &prompt))
            .collect();
        let p32 = adapt_pol
            .plan(&SchedView {
                caps: &caps,
                ready: &ready32,
                in_flight_steps: 0,
            })
            .expect("B=32 adaptive draft");
        assert_eq!(p32.step.mode, ExecMode::SpecDraft);
        assert_eq!(p32.step.members.len(), 32);
        assert!(p32.step.members.iter().all(|m| m.spec_width == 4));

        let p256 = adapt_pol
            .plan(&SchedView {
                caps: &caps,
                ready: &ready256,
                in_flight_steps: 0,
            })
            .expect("B=256 adaptive draft");
        assert_eq!(p256.step.mode, ExecMode::SpecDraft);
        assert_eq!(p256.step.members.len(), 256);
        assert!(p256.step.members.iter().all(|m| m.spec_width == 3));

        let ready600: Vec<SeqView<'_>> = (0..600)
            .map(|i| running_seq(i + 1, i as u32, 0, false, 1, &prompt))
            .collect();
        let p600 = adapt_pol
            .plan(&SchedView {
                caps: &caps,
                ready: &ready600,
                in_flight_steps: 0,
            })
            .expect("B=600 adaptive decode fallback");
        assert_eq!(p600.step.mode, ExecMode::Decode);
        assert_eq!(p600.step.members.len(), 600);

        // 3. Mixed drafted_widths in SpecVerify (e.g., batch shifted from B=32 K=4 to B=128 K=3):
        //    SpecVerify groups by uniform drafted_width without ever mismatching Draft width!
        let mut s_k4 = running_seq(1, 0, 0, true, 1, &prompt);
        s_k4.drafted_width = 4;
        let mut s_k3 = running_seq(2, 1, 0, true, 1, &prompt);
        s_k3.drafted_width = 3;
        let ready_mixed_ver = [s_k4, s_k3];
        let pv = adapt_pol
            .plan(&SchedView {
                caps: &caps,
                ready: &ready_mixed_ver,
                in_flight_steps: 0,
            })
            .expect("uniform width verify");
        assert_eq!(pv.step.mode, ExecMode::SpecVerify);
        assert_eq!(pv.step.members.len(), 1);
        assert_eq!(pv.step.members[0].slot, 0);
        assert_eq!(pv.step.members[0].spec_width, 4);
    }

    #[test]
    fn hot_pd_requires_matching_padded_draft_and_verify_widths() {
        use keel_engine_protocol::StepShape;
        let mut caps = test_caps(2, vec![]);
        caps.max_seqs = 2;
        caps.max_batch_tokens = 10;
        caps.features
            .push(crate::planning::PADDED_STEP_BUCKETS_V1.into());
        caps.extensions = serde_json::json!({"max_spec_tokens": 4});
        let shape = |mode, width: u16| StepShape {
            mode,
            member_count: 2,
            token_rows: 2 * (u32::from(width) + u32::from(mode == ExecMode::SpecVerify)),
            context_class: 0,
            spec_width: width,
            variant: 0,
        };
        let mut policy = DefaultPolicy {
            adaptive_spec_widths: vec![(2, 4)],
            ..Default::default()
        };
        let ready = [running_seq(1, 0, 0, false, 1, &[1, 2])];
        for (width, expected) in [(3, ExecMode::Decode), (4, ExecMode::SpecDraft)] {
            let shapes = [
                shape(ExecMode::SpecDraft, 4),
                shape(ExecMode::SpecVerify, width),
            ];
            project_graph_buckets(&mut caps, &shapes);
            index_captured_spec(&mut caps, &shapes);
            let plan = policy
                .plan(&SchedView {
                    caps: &caps,
                    ready: &ready,
                    in_flight_steps: 0,
                })
                .unwrap();
            assert_eq!(plan.step.mode, expected);
            assert_eq!(plan.step.members.len(), 1);
        }
    }

    #[test]
    fn resume_wave_preserves_dependencies_and_uncontested_tiers_in_order() {
        let mut ready = vec![
            running_seq(1, 0, 0, false, 1, &[1]),
            running_seq(2, 1, 0, true, 1, &[1]),
            running_seq(3, 2, 1, false, 1, &[1]),
            running_seq(4, 3, 0, false, 1, &[1]),
            running_seq(5, 4, 0, false, 1, &[1]),
            prefill_seq(6, 5, &[1], 0, Default::default()),
            prefill_seq(7, 6, &[1], 0, Default::default()),
            prefill_seq(8, 7, &[1], 0, Default::default()),
        ];
        ready[4].priority = 1;
        ready[6].priority = 1;
        ready[7].priority = 1;
        DefaultPolicy::default().resumed_priority(&mut ready, &[8, 4, 99]);
        let ids: Vec<_> = ready.iter().map(|s| s.id).collect();
        assert_eq!(ids, [2, 3, 4, 5, 6, 8]);
    }

    #[test]
    fn promoted_verify_respects_gaps_in_the_physical_member_ladder() {
        let mut caps = test_caps(
            2,
            vec![StepBucket {
                mode: ExecMode::SpecVerify,
                rows: vec![3, 8, 64],
                contexts: vec![],
            }],
        );
        caps.max_seqs = 128;
        caps.max_batch_tokens = 768;
        caps.features
            .push(crate::planning::PADDED_STEP_BUCKETS_V1.into());
        let policy = DefaultPolicy::default();
        for (limit, expected) in [(2, 0), (3, 3), (7, 3), (8, 8), (63, 8), (64, 64), (65, 65)] {
            caps.scheduling.promotion_max_members = limit;
            assert_eq!(policy.max_verify_batch_for_width(&caps, 5), expected);
        }
    }

    #[test]
    fn sparse_dependent_draft_reserves_the_inflight_verify_before_snapping() {
        use ExecMode::{SpecDraft, SpecVerify};
        let mut caps = captured_caps(
            16,
            &[
                (SpecDraft, 4, 3),
                (SpecVerify, 4, 3),
                (SpecDraft, 4, 1),
                (SpecVerify, 4, 1),
            ],
        );
        caps.features.push(SPEC_DEPTH2_DRAFT.into());
        let mut policy = DefaultPolicy {
            spec_width: 3,
            lookahead: true,
            ..Default::default()
        };
        // A pending three-token proposal can still consume four positions.
        for (generated, expected) in [(55, Some(3)), (56, Some(1)), (57, Some(1)), (58, None)] {
            let mut seq = running_seq(1, 0, 1, false, generated, &[1]);
            seq.max_new_tokens = 63;
            seq.drafted_width = 3;
            seq.can_chain_draft = true;
            seq.upper = seq.committed + 4;
            let plan = policy.plan(&SchedView {
                caps: &caps,
                ready: &[seq],
                in_flight_steps: 1,
            });
            let actual = plan.map(|p| {
                assert_eq!(p.step.mode, SpecDraft);
                let m = &p.step.members[0];
                assert_eq!(m.position, u64::from(generated) + 5);
                assert!(m.position + u64::from(m.spec_width) < 64);
                m.spec_width
            });
            assert_eq!(actual, expected, "generated={generated}");
            policy.on_not_submitted();
        }
    }

    fn captured_caps(budget: u32, shapes: &[(ExecMode, u32, u16)]) -> Capabilities {
        let mut caps = test_caps(2, vec![]);
        caps.max_batch_tokens = budget;
        caps.features
            .push(crate::planning::PADDED_STEP_BUCKETS_V1.into());
        caps.extensions = serde_json::json!({"max_spec_tokens": 4, "max_context_tokens": 64});
        let shapes: Vec<_> = shapes
            .iter()
            .map(
                |&(mode, member_count, spec_width)| keel_engine_protocol::StepShape {
                    mode,
                    member_count,
                    spec_width,
                    token_rows: member_count
                        * (u32::from(spec_width) + u32::from(mode != ExecMode::SpecDraft)),
                    context_class: 0,
                    variant: 0,
                },
            )
            .collect();
        project_graph_buckets(&mut caps, &shapes);
        index_captured_spec(&mut caps, &shapes);
        caps
    }

    #[test]
    fn sparse_captures_respect_both_physical_ladders_and_tail_budgets() {
        use ExecMode::{Decode, SpecDraft, SpecVerify};
        // The only common widths at logical batch three are one and three.
        let caps = captured_caps(
            32,
            &[
                (SpecDraft, 4, 3),
                (SpecDraft, 4, 2),
                (SpecDraft, 4, 1),
                (SpecVerify, 8, 1),
                (SpecVerify, 8, 3),
                (SpecVerify, 2, 2),
            ],
        );
        let mut policy = DefaultPolicy {
            adaptive_spec_widths: vec![(4, 4)],
            ..Default::default()
        };
        policy.spec_acceptance.active_k = 2;
        for (remaining, mode, width) in [
            (5, SpecDraft, 3),
            (4, SpecDraft, 3),
            (3, SpecDraft, 1),
            (2, SpecDraft, 1),
            (1, Decode, 0),
        ] {
            let ready: Vec<_> = (0..3)
                .map(|slot| {
                    let mut s = running_seq(u64::from(slot), slot, 0, false, 63 - remaining, &[1]);
                    s.max_new_tokens = 63;
                    s
                })
                .collect();
            let plan = policy
                .plan(&SchedView {
                    caps: &caps,
                    ready: &ready,
                    in_flight_steps: 0,
                })
                .unwrap();
            assert_eq!(plan.step.mode, mode, "remaining={remaining}");
            assert_eq!(plan.step.members.len(), 3);
            for member in plan.step.members {
                assert_eq!(member.spec_width, width);
                assert!(member.position + u64::from(width) < 64);
            }
            policy.on_not_submitted();
        }
    }

    #[test]
    fn sparse_verify_drains_coalesced_widths_without_reinterpreting_proposals() {
        use ExecMode::{SpecDraft, SpecVerify};
        let caps = captured_caps(
            40,
            &[
                (SpecDraft, 2, 4),
                (SpecVerify, 2, 4),
                (SpecDraft, 8, 2),
                (SpecVerify, 8, 2),
            ],
        );
        let mut policy = DefaultPolicy {
            spec_width: 4,
            ..Default::default()
        };
        let mut ready: Vec<_> = (0..7)
            .map(|slot| {
                let mut s = running_seq(u64::from(slot), slot, 0, true, 1, &[1]);
                s.drafted_width = if slot < 4 { 4 } else { 2 };
                s.priority = if slot == 4 { 2 } else { 1 };
                s
            })
            .collect();
        for (width, count) in [(2, 3), (4, 2), (4, 2)] {
            let plan = policy
                .plan(&SchedView {
                    caps: &caps,
                    ready: &ready,
                    in_flight_steps: 0,
                })
                .unwrap();
            assert_eq!(plan.step.mode, SpecVerify);
            assert_eq!(plan.step.members.len(), count);
            for member in &plan.step.members {
                let i = ready.iter().position(|s| s.slot == member.slot).unwrap();
                assert_eq!(ready.remove(i).drafted_width, width);
                assert_eq!(member.spec_width, width);
                assert_eq!(member.input_source, InputSource::UseDraftBuffer);
            }
            accept(&mut policy, &plan);
        }
        assert!(ready.is_empty());
    }

    #[test]
    fn sparse_draft_retry_and_paired_verify_preserve_the_waiting_tail_turn() {
        use ExecMode::{Decode, SpecDraft, SpecVerify};
        let caps = captured_caps(16, &[(SpecDraft, 4, 3), (SpecVerify, 4, 3)]);
        let mut policy = DefaultPolicy {
            spec_width: 4,
            ..Default::default()
        };
        let mut ready = [
            running_seq(1, 0, 0, false, 1, &[1]),
            running_seq(2, 1, 0, false, 1, &[1]),
            running_seq(3, 2, 0, false, 1, &[1]),
        ];
        ready[0].priority = 10;
        ready[1].max_new_tokens = 2;
        ready[2].constraint_host_cursor = true;
        for (mode, slots) in [(SpecDraft, &[0][..]), (SpecVerify, &[0]), (Decode, &[1, 2])] {
            let view = SchedView {
                caps: &caps,
                ready: &ready,
                in_flight_steps: 0,
            };
            for submit in [false, true] {
                let plan = policy.plan(&view).unwrap();
                assert_eq!(plan.step.mode, mode);
                assert_eq!(plan.step.members.len(), slots.len());
                for &slot in slots {
                    let m = plan.step.members.iter().find(|m| m.slot == slot).unwrap();
                    assert_eq!(m.spec_width, if mode == Decode { 0 } else { 3 });
                }
                if submit {
                    accept(&mut policy, &plan);
                } else {
                    policy.on_not_submitted();
                }
            }
            ready[0].drafted = mode == SpecDraft;
            ready[0].drafted_width = if ready[0].drafted { 3 } else { 0 };
        }
    }

    #[test]
    fn dynamic_spec_width_snaps_to_captured_bucket_width_instead_of_disabling_spec() {
        use keel_engine_protocol::StepShape;
        let mut caps = test_caps(2, vec![]);
        caps.max_seqs = 32;
        caps.max_batch_tokens = 2048;
        caps.features
            .push(crate::planning::PADDED_STEP_BUCKETS_V1.into());
        caps.extensions = serde_json::json!({"max_spec_tokens": 5});
        caps.scheduling.promoted_width = 5;
        caps.scheduling.promotion_max_members = 4;
        caps.scheduling.unconditional_members = 4;
        let shape = |mode, members: u32, width: u16| StepShape {
            mode,
            member_count: members,
            token_rows: members * (u32::from(width) + u32::from(mode == ExecMode::SpecVerify)),
            context_class: 0,
            spec_width: width,
            variant: 0,
        };
        // B=16 only precaptures steady-state K=4 (not K=1/2/3).
        let shapes = [
            shape(ExecMode::SpecDraft, 16, 4),
            shape(ExecMode::SpecVerify, 16, 4),
            shape(ExecMode::Decode, 16, 0),
        ];
        project_graph_buckets(&mut caps, &shapes);
        index_captured_spec(&mut caps, &shapes);

        let mut policy = DefaultPolicy {
            adaptive_spec_widths: vec![(96, 4), (384, 3), (512, 2)],
            dynamic_spec_width: true,
            ..Default::default()
        };
        // Simulate SpecAcceptanceTracker downshifting active_k to 2 after low-acceptance wave.
        policy.spec_acceptance.pos_survival_ema = [0.6, 0.3, 0.1, 0.05, 0.0];
        policy.spec_acceptance.active_k = 2;
        policy.spec_acceptance.samples = 16;

        let prompt = [1u32, 2, 3, 4];
        let ready: Vec<_> = (0..12)
            .map(|i| running_seq(i as u64 + 1, i as u32, 0, false, 1, &prompt))
            .collect();
        let plan = policy
            .plan(&SchedView {
                caps: &caps,
                ready: &ready,
                in_flight_steps: 0,
            })
            .unwrap();
        assert_eq!(plan.step.mode, ExecMode::SpecDraft);
        assert_eq!(plan.step.members.len(), 12);
        assert_eq!(plan.step.members[0].spec_width, 4);
        for _ in 0..12 {
            policy.on_verify_bucket(
                VerifyObservation {
                    scheduling: caps.scheduling,
                    width: 4,
                    members: ready.len(),
                    ..Default::default()
                },
                16,
            );
            assert_eq!(policy.effective_spec_width(&caps, 12), 4);
        }

        let narrow = [
            shape(ExecMode::SpecDraft, 16, 3),
            shape(ExecMode::SpecVerify, 16, 3),
        ];
        index_captured_spec(&mut caps, &narrow);
        policy.reset_spec_observations();
        assert_eq!(policy.effective_spec_width(&caps, 12), 3);
        assert_eq!(snap_captured_spec_width(&caps, 12, u16::MAX, u16::MAX), 3);
        caps.scheduling.adaptive_min_members = 16;
        caps.features
            .push(keel_engine_protocol::ADAPTIVE_VERIFY_VW_FEATURE.into());
        policy.spec_acceptance.active_k = 2;
        assert_eq!(policy.effective_spec_width(&caps, 12), 3);
        let mut tail = running_seq(1, 0, 0, false, 1, &prompt);
        tail.max_new_tokens = 4;
        let view = SchedView {
            caps: &caps,
            ready: &[tail],
            in_flight_steps: 0,
        };
        assert!(matches!(
            policy.try_plan_spec(&view, 1, false),
            SpecDecision::FallbackToDecode
        ));
    }

    #[test]
    fn rotated_host_cursor_member_requires_split_speculation() {
        let mut caps = test_caps(2, vec![]);
        caps.features.push(FUSED_SPEC_FAST.into());
        caps.extensions = serde_json::json!({"max_spec_tokens": 4});
        let mut policy = DefaultPolicy {
            spec_width: 4,
            ..Default::default()
        };
        let mut ready = [
            running_seq(1, 0, 0, false, 1, &[1]),
            running_seq(2, 1, 0, false, 1, &[2]),
        ];
        ready[1].constraint_host_cursor = true;
        ready[1].constraint_in_self_loop = true;
        policy.progress.rotation.pending = Some(1);
        policy.progress.rotation.bypasses = 3;
        let view = SchedView {
            caps: &caps,
            ready: &ready,
            in_flight_steps: 0,
        };
        let SpecDecision::Plan(plan) = policy.try_plan_spec(&view, 1, false) else {
            panic!("expected a split draft");
        };
        assert_eq!(plan.step.members[0].slot, 1);
        assert_eq!(plan.step.mode, ExecMode::SpecDraft);
    }

    #[test]
    fn hot_pd_uses_the_same_policy_for_full_prompt_and_bounded_draft_steps() {
        let mut caps = test_caps(2, vec![]);
        caps.max_batch_tokens = 16_384;
        caps.extensions = serde_json::json!({"max_spec_tokens": 4});
        let tokens = vec![1; 32_768];
        let mut policy = DefaultPolicy {
            prefill_chunk: 16_384,
            adaptive_spec_widths: vec![(96, 4), (384, 3), (512, 2)],
            ..Default::default()
        };
        let prefill = [prefill_seq(1, 0, &tokens, 0, Default::default())];
        let step = policy
            .plan(&SchedView {
                caps: &caps,
                ready: &prefill,
                in_flight_steps: 0,
            })
            .unwrap();
        assert_eq!(member_rows(&step, 0), Some((16_384, false)));
        assert_eq!(step.step.members[0].spec_width, 0);
        let decode = [running_seq(2, 0, 0, false, 1, &tokens[..4])];
        let draft = policy
            .plan(&SchedView {
                caps: &caps,
                ready: &decode,
                in_flight_steps: 0,
            })
            .unwrap();
        assert_eq!(draft.step.mode, ExecMode::SpecDraft);
        assert_eq!(draft.step.members[0].spec_width, 4);

        caps.max_batch_tokens = 2048;
        for chunk in [0, 16_384] {
            let mut native_decode = DefaultPolicy {
                prefill_chunk: chunk,
                ..Default::default()
            };
            let step = native_decode
                .plan(&SchedView {
                    caps: &caps,
                    ready: &prefill,
                    in_flight_steps: 0,
                })
                .unwrap();
            assert_eq!(member_rows(&step, 0), Some((2048, false)));
        }
    }

    #[test]
    fn adaptive_spec_width_is_smooth_across_continuous_batches_and_padded_buckets() {
        let prompt = [1u32, 2, 3, 4];
        let dense_rows: Vec<u32> = (1..=8)
            .chain((10..=24).step_by(2))
            .chain((28..=64).step_by(4))
            .chain((72..=128).step_by(8))
            .chain((144..=256).step_by(16))
            .chain((288..=512).step_by(32))
            .collect();
        let mut caps = test_caps(
            4,
            vec![
                StepBucket {
                    mode: ExecMode::Decode,
                    rows: dense_rows.clone(),
                    contexts: Vec::new(),
                },
                StepBucket {
                    mode: ExecMode::SpecDraft,
                    rows: dense_rows.clone(),
                    contexts: Vec::new(),
                },
                StepBucket {
                    mode: ExecMode::SpecVerify,
                    rows: dense_rows,
                    contexts: Vec::new(),
                },
            ],
        );
        caps.max_seqs = 600;
        caps.max_batch_tokens = 1024;
        caps.extensions = serde_json::json!({"max_spec_tokens": 4});
        caps.features
            .push(crate::planning::PADDED_STEP_BUCKETS_V1.into());

        let mut pol = DefaultPolicy {
            adaptive_spec_widths: vec![(64, 4), (256, 3), (384, 2), (512, 1)],
            ..Default::default()
        };

        // Monotonic non-increasing K across every continuous batch size 1..=600,
        // and every drafted batch fits into ONE single paired SpecVerify step!
        let mut prev_k = u16::MAX;
        for b in [1, 7, 17, 64, 65, 129, 256, 257, 341, 342, 384, 512, 513] {
            let k = pol.effective_spec_width(&caps, b);
            assert!(
                k <= prev_k,
                "K must be non-increasing at B={b}: {k} > {prev_k}"
            );
            prev_k = k;
            if k > 0 {
                assert!(
                    b * (usize::from(k) + 1) <= caps.max_batch_tokens as usize,
                    "B={b}, K={k} must fit inside max_batch_tokens={}",
                    caps.max_batch_tokens
                );
            }
        }
        // Under max_batch_tokens=1024:
        // - B=300 -> K=2 (300*3=900 <= 1024)
        // - B=384 -> smooth step down to K=1 (384*2=768 <= 1024, avoids splitting 384 into 341+43!)
        // - B=512 -> K=1 (512*2=1024 <= 1024, all 512 verified in ONE step!)
        // - B=513 -> K=0 (Decode fallback)
        assert_eq!(pol.effective_spec_width(&caps, 300), 2);
        assert_eq!(pol.effective_spec_width(&caps, 384), 1);
        assert_eq!(pol.effective_spec_width(&caps, 512), 1);
        assert_eq!(pol.effective_spec_width(&caps, 513), 0);

        // With padded_step_buckets_v1, irregular B=300 stays intact (no down-truncation to 288)
        // and both SpecDraft and SpecVerify schedule the exact same 300 members!
        let ready300: Vec<SeqView<'_>> = (0..300)
            .map(|i| running_seq(i + 1, i as u32, 0, false, 1, &prompt))
            .collect();
        let draft300 = pol
            .plan(&SchedView {
                caps: &caps,
                ready: &ready300,
                in_flight_steps: 0,
            })
            .expect("B=300 padded draft");
        assert_eq!(draft300.step.mode, ExecMode::SpecDraft);
        assert_eq!(draft300.step.members.len(), 300);
        assert!(draft300.step.members.iter().all(|m| m.spec_width == 2));

        // When SpecVerify has a smaller max bucket than SpecDraft (e.g. 128 vs 256),
        // SpecDraft caps at 128 so paired SpecVerify never splits.
        caps.buckets[2].rows.retain(|&r| r <= 128);
        let draft_capped = pol
            .plan(&SchedView {
                caps: &caps,
                ready: &ready300,
                in_flight_steps: 0,
            })
            .expect("verify-bucket-capped draft");
        assert_eq!(draft_capped.step.mode, ExecMode::SpecDraft);
        assert_eq!(draft_capped.step.members.len(), 128);
    }

    #[test]
    fn depth2_draft_obeys_lookahead_wave_and_reservation_limits() {
        let mut caps = test_caps(2, vec![]);
        caps.extensions = serde_json::json!({"max_spec_tokens": 4});
        caps.features.push(SPEC_DEPTH2_DRAFT.into());
        let prompt = [1; 8];
        let mut pol = DefaultPolicy {
            lookahead: true,
            spec_width: 3,
            ..Default::default()
        };
        let mut ready: Vec<_> = (0..16)
            .map(|i| {
                let mut seq = running_seq(i.into(), i, 1, false, 1, &prompt);
                seq.drafted_width = 3;
                seq.upper = seq.committed + 4;
                seq.can_chain_draft = true;
                seq
            })
            .collect();
        let plan = |pol: &mut DefaultPolicy, caps: &Capabilities, ready: &[SeqView<'_>]| {
            pol.plan(&SchedView {
                caps,
                ready,
                in_flight_steps: 1,
            })
        };
        for n in 1..=16 {
            let next = plan(&mut pol, &caps, &ready[..n]).unwrap();
            assert_eq!(next.step.mode, ExecMode::SpecDraft);
            assert_eq!(next.members.len(), n);
        }
        pol.lookahead = false;
        assert!(plan(&mut pol, &caps, &ready).is_none());
        pol.lookahead = true;
        ready[0].can_chain_draft = false;
        let peers = plan(&mut pol, &caps, &ready).unwrap();
        assert_eq!(peers.members.len(), 15);
        assert!(peers.members.iter().all(|m| m.slot != 0));
        ready[0].can_chain_draft = true;
        ready[0].max_new_tokens = 8;
        let peers = plan(&mut pol, &caps, &ready).unwrap();
        assert_eq!(peers.members.len(), 15);
        assert!(peers.members.iter().all(|m| m.slot != 0));
        caps.features.push(SPEC_BUDGET_TRUNCATION.into());
        assert!(plan(&mut pol, &caps, &ready).is_some());
        caps.extensions["max_context_tokens"] = serde_json::json!(100);
        ready[0].upper = 99;
        let peers = plan(&mut pol, &caps, &ready).unwrap();
        assert_eq!(peers.members.len(), 15);
        assert!(
            peers
                .step
                .members
                .iter()
                .all(|m| m.slot != 0 && m.spec_width == 3)
        );
        assert!(plan(&mut pol, &caps, &ready[..1]).is_none());
    }

    #[test]
    fn staggered_spec_arrivals_coalesce_into_single_batch_under_queue_depth_4() {
        let mut caps = test_caps(4, Vec::new());
        caps.max_seqs = 64;
        caps.max_batch_tokens = 1024;
        caps.extensions = serde_json::json!({"max_spec_tokens": 4});
        let prompt = [1u32; 16];

        let mut pol = DefaultPolicy {
            spec_width: 4,
            lookahead: true,
            ..Default::default()
        };

        // Tick 1: Seq 1 arrives alone -> launches SpecDraft([1]), then paired SpecVerify([1]).
        let mut seqs: Vec<SeqView<'_>> = vec![running_seq(1, 0, 0, false, 1, &prompt)];
        let d1 = pol
            .plan(&SchedView {
                caps: &caps,
                ready: &seqs,
                in_flight_steps: 0,
            })
            .expect("initial draft for seq 1");
        assert_eq!(d1.step.mode, ExecMode::SpecDraft);
        assert_eq!(d1.step.members.len(), 1);
        seqs[0].in_flight = 1;
        seqs[0].drafted = true;
        seqs[0].drafted_width = 4;

        let v1 = pol
            .plan(&SchedView {
                caps: &caps,
                ready: &seqs,
                in_flight_steps: 1,
            })
            .expect("paired SpecVerify for seq 1 must pipeline");
        assert_eq!(v1.step.mode, ExecMode::SpecVerify);
        assert_eq!(v1.step.members.len(), 1);
        seqs[0].in_flight = 2;
        seqs[0].drafted = false;

        // Ticks 2..4: Staggered arrivals (+1, +2, +28 -> 32 total) arrive while seq 1 is in flight
        // with max_queue_depth=4 (2 free queue slots!). Coalescing barrier MUST defer new SpecDraft.
        for &(start_id, count) in &[(2u64, 1usize), (3, 2), (5, 28)] {
            for offset in 0..count {
                let id = start_id + offset as u64;
                seqs.push(running_seq(id, (id - 1) as u32, 0, false, 1, &prompt));
            }
            let blocked = pol.plan(&SchedView {
                caps: &caps,
                ready: &seqs,
                in_flight_steps: 2,
            });
            assert!(
                blocked.is_none(),
                "must NOT launch fragmented SpecDraft while in_flight_steps=2 (total seqs={})",
                seqs.len()
            );
        }

        // Round 2: Seq 1's SpecVerify finishes -> in_flight_steps drops to 0.
        // All 32 sequences MUST coalesce into ONE unified B=32 SpecDraft -> B=32 SpecVerify!
        seqs[0].in_flight = 0;
        seqs[0].drafted_width = 0;
        seqs[0].generated += 3;

        let d32 = pol
            .plan(&SchedView {
                caps: &caps,
                ready: &seqs,
                in_flight_steps: 0,
            })
            .expect("unified B=32 SpecDraft");
        assert_eq!(d32.step.mode, ExecMode::SpecDraft);
        assert_eq!(d32.step.members.len(), 32);

        for s in &mut seqs {
            s.in_flight = 1;
            s.drafted = true;
            s.drafted_width = 4;
        }
        let v32 = pol
            .plan(&SchedView {
                caps: &caps,
                ready: &seqs,
                in_flight_steps: 1,
            })
            .expect("unified B=32 paired SpecVerify");
        assert_eq!(v32.step.mode, ExecMode::SpecVerify);
        assert_eq!(v32.step.members.len(), 32);
    }

    #[test]
    fn chunked_lookahead_caps_per_seq_in_flight_to_avoid_hol_over_queuing() {
        let mut caps = test_caps(4, Vec::new());
        caps.max_batch_tokens = 8192;
        caps.page_tokens = 64;
        let prompt = vec![9u32; 32768];
        let mut pol = DefaultPolicy {
            prefill_chunk: 8192,
            lookahead: true,
            ..Default::default()
        };

        // in_flight=1, in_flight_steps=1 -> allowed (1 lookahead chunk).
        let mut s = prefill_seq(1, 0, &prompt, 0, Default::default());
        s.upper = 8192;
        s.in_flight = 1;
        assert!(
            pol.plan(&SchedView {
                caps: &caps,
                ready: &[s],
                in_flight_steps: 1,
            })
            .is_some()
        );

        // in_flight=2, in_flight_steps=2 -> blocked (never queue 3+ chunks per seq).
        let mut s2 = prefill_seq(1, 0, &prompt, 0, Default::default());
        s2.upper = 16384;
        s2.in_flight = 2;
        assert!(
            pol.plan(&SchedView {
                caps: &caps,
                ready: &[s2],
                in_flight_steps: 2,
            })
            .is_none()
        );

        // in_flight=1, in_flight_steps=2 with non-final giant (rem=24576 > 8192) -> blocked.
        let mut s_nonfinal = prefill_seq(1, 0, &prompt, 0, Default::default());
        s_nonfinal.upper = 8192;
        s_nonfinal.in_flight = 1;
        assert!(
            pol.plan(&SchedView {
                caps: &caps,
                ready: &[s_nonfinal],
                in_flight_steps: 2,
            })
            .is_none()
        );

        // in_flight=1, in_flight_steps=2 with final chunk (rem=4096 <= 8192) -> allowed.
        let mut s_final = prefill_seq(1, 0, &prompt, 0, Default::default());
        s_final.upper = 28672;
        s_final.in_flight = 1;
        assert!(
            pol.plan(&SchedView {
                caps: &caps,
                ready: &[s_final],
                in_flight_steps: 2,
            })
            .is_some()
        );
    }

    #[test]
    fn default_late_budget_batches_cached_multi_turn_suffixes() {
        let mut caps = test_caps(4, Vec::new());
        caps.max_seqs = 32;
        caps.page_tokens = 64;
        caps.max_batch_tokens = 8192;
        caps.replay = Some(keel_engine_protocol::ReplayRequirements {
            groups: vec![keel_engine_protocol::GroupRule {
                window: 0,
                restart_tail: 140,
            }],
            ..Default::default()
        });
        for suffix in [140, 256] {
            let prompt = vec![1; 8192 + suffix];
            let ready: Vec<_> = (0..32)
                .map(|slot| {
                    let mut seq = prefill_seq(slot.into(), slot, &prompt, 0, Default::default());
                    seq.phase = Phase::Prefill { next: 8192 };
                    seq.committed = 8192;
                    seq.upper = 8192;
                    seq
                })
                .collect();
            for exponent in [0., 0.5, 1.] {
                let mut policy = DefaultPolicy::default();
                policy.set_prefill_assembly_config(PrefillAssemblyConfig {
                    cost_exponent: exponent,
                    ..Default::default()
                });
                let plan = policy
                    .plan(&SchedView {
                        caps: &caps,
                        ready: &ready,
                        in_flight_steps: 0,
                    })
                    .unwrap();
                assert_eq!(plan.members.len(), 29);
                assert_eq!(plan.step.tokens.len(), 29 * suffix);
                for member in &plan.step.members {
                    assert_eq!(member.position, 8192);
                    assert_ne!(member.flags & member_flags::SAMPLE, 0);
                }
            }
        }
    }

    #[test]
    fn explicit_late_limit_preserves_at_least_one_indivisible_member() {
        let mut caps = test_caps(4, Vec::new());
        caps.max_seqs = 32;
        caps.page_tokens = 64;
        caps.max_batch_tokens = 16384;
        caps.replay = Some(keel_engine_protocol::ReplayRequirements {
            groups: vec![keel_engine_protocol::GroupRule {
                window: 0,
                restart_tail: 128,
            }],
            ..Default::default()
        });
        let prompt = vec![1; 128];
        let ready: Vec<_> = (0..16)
            .map(|slot| prefill_seq(slot.into(), slot, &prompt, 0, Default::default()))
            .collect();
        for (limit, expected) in [(512, 4), (256, 2), (64, 1), (0, 16)] {
            let plan = DefaultPolicy {
                max_prefill_late_rows: limit,
                ..Default::default()
            }
            .plan(&SchedView {
                caps: &caps,
                ready: &ready,
                in_flight_steps: 0,
            })
            .unwrap();
            assert_eq!(plan.members.len(), expected);
            assert!(
                plan.step
                    .members
                    .iter()
                    .all(|m| m.tokens_len == 128 && m.flags & member_flags::SAMPLE != 0)
            );
        }
    }

    #[test]
    fn incremental_turns_expand_only_without_sufficient_early_backfill() {
        let mut caps = test_caps(4, Vec::new());
        caps.max_seqs = 64;
        caps.page_tokens = 64;
        let prompt = vec![1; 32768 + 256];
        let burst = vec![2; 19000];
        for exponent in [0., 0.5, 1.] {
            for budget in [8192, 16384] {
                for (tail, count) in [(140, 29), (128, 32)] {
                    caps.max_batch_tokens = budget;
                    caps.extensions = serde_json::json!({"late_tail": tail});
                    let mut policy = DefaultPolicy {
                        prefill_chunk: budget,
                        ..Default::default()
                    };
                    policy.prefill_assembly.cost_exponent = exponent;
                    let mut ready: Vec<_> = (0..32)
                        .map(|slot| {
                            let mut s =
                                prefill_seq(slot.into(), slot, &prompt, 0, Default::default());
                            s.upper = 32768;
                            s
                        })
                        .collect();
                    let plan = policy
                        .plan(&SchedView {
                            caps: &caps,
                            ready: &ready,
                            in_flight_steps: 0,
                        })
                        .unwrap();
                    assert_eq!(plan.members.len(), count);
                    assert_eq!(plan.step.tokens.len(), count * 256);
                    ready.truncate(20);
                    ready.push(prefill_seq(33, 32, &burst, 0, Default::default()));
                    let plan = policy
                        .plan(&SchedView {
                            caps: &caps,
                            ready: &ready,
                            in_flight_steps: 0,
                        })
                        .unwrap();
                    let total_late = |p: &StepPlan| {
                        p.step
                            .members
                            .iter()
                            .map(|m| {
                                prefill_late_rows(
                                    m.position,
                                    m.tokens_len as usize,
                                    if m.slot == 32 { 19000 } else { 32768 + 256 },
                                    tail as u64,
                                )
                            })
                            .sum::<usize>()
                    };
                    assert!(total_late(&plan) <= 1024);
                    assert_eq!(plan.step.tokens.len(), budget as usize);
                    let (rows, sample) = member_rows(&plan, 32).unwrap();
                    assert!(!sample && rows.is_multiple_of(64));
                    policy.max_prefill_late_rows = 420;
                    let plan = policy
                        .plan(&SchedView {
                            caps: &caps,
                            ready: &ready,
                            in_flight_steps: 0,
                        })
                        .unwrap();
                    assert!(total_late(&plan) <= 420);
                    assert_eq!(plan.step.tokens.len(), budget as usize);
                }
            }
        }
    }

    #[test]
    fn prefill_late_row_cap_bounds_packed_short_suffixes_and_coschedules_early_chunks() {
        let mut caps = test_caps(4, Vec::new());
        caps.max_seqs = 128;
        caps.page_tokens = 64;
        caps.max_batch_tokens = 16384;
        caps.replay = Some(keel_engine_protocol::ReplayRequirements {
            groups: vec![keel_engine_protocol::GroupRule {
                window: 0,
                restart_tail: 140,
            }],
            ..Default::default()
        });

        let short_tok = vec![5u32; 256];
        let large_tok = vec![6u32; 16384];
        let mut ready: Vec<SeqView<'_>> = (0..64)
            .map(|i| prefill_seq(i as u64 + 1, i as u32, &short_tok, 0, Default::default()))
            .collect();
        ready.push(prefill_seq(65, 64, &large_tok, 0, Default::default()));

        // A full 64x256 step would exceed the Late row cap. A compatible
        // prompt should absorb the spare aligned rows under any exponent.
        for exponent in [-1.0, 0., 0.5, 1.] {
            let mut policy = DefaultPolicy::default();
            policy.prefill_assembly.cost_exponent = exponent;
            policy.prefill_assembly.min_chunk_tokens = 128;
            let plan = policy
                .plan(&SchedView {
                    caps: &caps,
                    ready: &ready,
                    in_flight_steps: 0,
                })
                .unwrap();
            let total_late: usize = plan
                .step
                .members
                .iter()
                .map(|m| {
                    let plen = if m.slot < 64 { 256 } else { 16384 };
                    prefill_late_rows(m.position, m.tokens_len as usize, plen, 140)
                })
                .sum();
            assert!(
                total_late <= 1024,
                "exponent={exponent}, Late rows={total_late}"
            );
            assert_eq!(plan.step.tokens.len(), 16384, "exponent={exponent}");
            assert!(member_rows(&plan, 64).is_some());
        }
        let mut policy = DefaultPolicy::default();
        let mut weighted = DefaultPolicy::default();
        weighted.prefill_assembly.cost_exponent = -1.0;
        // A straddling medium prompt can finish or end at an aligned boundary.
        let medium_tok = vec![7u32; 12850];
        let mut ready_med: Vec<SeqView<'_>> = (0..14)
            .map(|i| prefill_seq(i as u64 + 1, i as u32, &short_tok, 0, Default::default()))
            .collect();
        ready_med.push(prefill_seq(15, 14, &medium_tok, 0, Default::default()));
        let med_plan = policy
            .plan(&SchedView {
                caps: &caps,
                ready: &ready_med,
                in_flight_steps: 0,
            })
            .expect("straddling trim plan");
        let (med_rows, med_sample) = member_rows(&med_plan, 14).expect("medium prompt");
        if !med_sample {
            assert!(med_rows.is_multiple_of(64));
        }
        let late: usize = med_plan
            .step
            .members
            .iter()
            .map(|m| {
                prefill_late_rows(
                    m.position,
                    m.tokens_len as usize,
                    if m.slot == 14 { 12850 } else { 256 },
                    140,
                )
            })
            .sum();
        assert!(late <= 2048);
        // Verify both a fully admitted wave and a partial tail.
        //    (a) 15 x 1025 tokens under 16384 budget (total_cap <= token_budget fast path)
        let med1025 = vec![8u32; 1025];
        let ready_15: Vec<SeqView<'_>> = (0..15)
            .map(|i| prefill_seq(i as u64 + 1, i as u32, &med1025, 0, Default::default()))
            .collect();
        let w15 = weighted
            .plan(&SchedView {
                caps: &caps,
                ready: &ready_15,
                in_flight_steps: 0,
            })
            .expect("weighted 15x1025 plan");
        let w15_late: usize = w15
            .step
            .members
            .iter()
            .map(|m| prefill_late_rows(m.position, m.tokens_len as usize, 1025, 140))
            .sum();
        assert!(
            w15_late <= 2048,
            "weighted 15x1025 exceeded cap: {w15_late}"
        );

        //    (b) 14 x 256 + 12850 straddling in weighted mode
        let wmed = weighted
            .plan(&SchedView {
                caps: &caps,
                ready: &ready_med,
                in_flight_steps: 0,
            })
            .expect("weighted straddling plan");
        let wmed_late: usize = wmed
            .step
            .members
            .iter()
            .map(|m| {
                let plen = if m.slot < 14 { 256 } else { 12850 };
                prefill_late_rows(m.position, m.tokens_len as usize, plen, 140)
            })
            .sum();
        assert!(
            wmed_late <= 2048,
            "weighted straddling exceeded cap: {wmed_late}"
        );

        // 5. Capabilities without suffix stages
        //    report `effective_late_tail == 0` so non-split backends are not artificially capped.
        let mut generic_caps = test_caps(4, Vec::new());
        generic_caps.max_seqs = 128;
        generic_caps.max_batch_tokens = 16384;
        assert_eq!(effective_late_tail(&generic_caps), 0);
        let gplan = policy
            .plan(&SchedView {
                caps: &generic_caps,
                ready: &ready[..64],
                in_flight_steps: 0,
            })
            .expect("generic uncapped plan");
        assert_eq!(gplan.step.members.len(), 64);
    }

    #[test]
    fn directive_cap_restricts_depth_two_lookahead() {
        let mut caps = test_caps(4, Vec::new());
        caps.max_seqs = 32;
        caps.page_tokens = 64;
        caps.max_batch_tokens = 8192;
        let giant = vec![1u32; 16384];
        // Post-allocation depth-2 lookahead guard: request-level max_chunk_tokens=1024
        //    makes a rem=4096 candidate non-final, so it must NOT launch at in_flight_steps=2.
        let mut pol_la = DefaultPolicy {
            prefill_chunk: 8192,
            lookahead: true,
            ..Default::default()
        };
        let mut s_capped = prefill_seq(
            1,
            0,
            &giant,
            0,
            PrefillRequestDirective {
                max_chunk_tokens: Some(1024),
                ..Default::default()
            },
        );
        s_capped.upper = 12288; // rem = 4096 <= 8192, but max_chunk_tokens=1024 => non-final!
        s_capped.in_flight = 1;
        assert!(
            pol_la
                .plan(&SchedView {
                    caps: &caps,
                    ready: &[s_capped],
                    in_flight_steps: 2,
                })
                .is_none(),
            "non-final directive-capped chunk must not lookahead past depth 2"
        );
    }

    #[test]
    fn spec_verify_caps_coalesced_batch_at_adaptive_tier_bound() {
        let mut caps = test_caps(
            2,
            vec![
                StepBucket {
                    mode: ExecMode::SpecDraft,
                    rows: vec![1, 8, 16, 32, 64, 80, 128, 256, 384, 512],
                    contexts: vec![],
                },
                StepBucket {
                    mode: ExecMode::SpecVerify,
                    rows: vec![1, 8, 16, 32, 64, 80, 128, 256, 384, 512],
                    contexts: vec![],
                },
            ],
        );
        caps.max_seqs = 512;
        caps.max_batch_tokens = 2048;
        caps.modes = vec![ExecMode::Decode, ExecMode::SpecDraft, ExecMode::SpecVerify];
        caps.features
            .push(crate::planning::PADDED_STEP_BUCKETS_V1.into());
        caps.extensions["max_spec_tokens"] = serde_json::json!(4);

        let mut policy = DefaultPolicy {
            adaptive_spec_widths: vec![(64, 4), (384, 3), (512, 2)],
            ..Default::default()
        };
        let prompt = [1u32, 2, 3, 4];
        // Simulate 70 sequences (e.g. 40 + 30 coalesced from two earlier B<=64 drafts)
        // all holding drafted_width = 4. SpecVerify must cap at 64 so bucket 80 never
        // receives an uncaptured K=4 (verify_width=5) batch.
        let ready: Vec<SeqView<'_>> = (0..70u32)
            .map(|i| {
                let mut s = running_seq(u64::from(i + 1), i, 0, true, 1, &prompt);
                s.drafted_width = 4;
                s
            })
            .collect();
        let plan = policy
            .plan(&SchedView {
                caps: &caps,
                ready: &ready,
                in_flight_steps: 0,
            })
            .expect("coalesced K=4 verify should plan");
        assert_eq!(plan.step.mode, ExecMode::SpecVerify);
        assert_eq!(plan.step.members.len(), 64);
        assert!(plan.step.members.iter().all(|m| m.spec_width == 4));
    }

    #[test]
    fn skips_constraint_pending_slots_and_advances_ready_peers() {
        let mut caps = test_caps(1, vec![]);
        caps.max_seqs = 32;
        caps.max_batch_tokens = 256;
        let prompt = [1u32, 2, 3, 4];
        let mut ready: Vec<SeqView<'_>> = (0..16u32)
            .map(|i| running_seq(u64::from(i + 1), i, 0, false, 1, &prompt))
            .collect();
        // Slot 0 is waiting for async host-cursor mask preparation.
        ready[0].constraint_host_cursor = true;
        ready[0].constraint_pending = true;

        let mut policy = DefaultPolicy::default();
        let plan = policy
            .plan(&SchedView {
                caps: &caps,
                ready: &ready,
                in_flight_steps: 0,
            })
            .expect("ready peers should advance without waiting for pending slot");
        assert_eq!(plan.step.mode, ExecMode::Decode);
        assert_eq!(plan.step.members.len(), 15);
        assert!(plan.step.members.iter().all(|m| m.slot != 0));

        // Once AuxDone clears constraint_pending, slot 0 seamlessly rejoins.
        ready[0].constraint_pending = false;
        let plan2 = policy
            .plan(&SchedView {
                caps: &caps,
                ready: &ready,
                in_flight_steps: 0,
            })
            .expect("slot 0 should rejoin once ready");
        assert_eq!(plan2.step.mode, ExecMode::Decode);
        assert_eq!(plan2.step.members.len(), 16);
        assert!(plan2.step.members.iter().any(|m| m.slot == 0));
    }

    #[test]
    fn spec_mode_decouples_host_cursor_without_collapsing_peer_k() {
        let mut caps = test_caps(2, vec![]);
        caps.max_seqs = 32;
        caps.max_batch_tokens = 256;
        caps.modes = vec![ExecMode::Decode, ExecMode::SpecDraft, ExecMode::SpecVerify];
        caps.extensions["max_spec_tokens"] = serde_json::json!(3);

        let prompt = [1u32, 2, 3, 4];
        let mut ready: Vec<SeqView<'_>> = (0..16u32)
            .map(|i| running_seq(u64::from(i + 1), i, 0, false, 1, &prompt))
            .collect();
        ready[0].constraint_host_cursor = true;
        ready[0].constraint_pending = true;

        let mut policy = DefaultPolicy {
            spec_width: 3,
            ..Default::default()
        };

        // While host-cursor slot 0 is pending, all 15 peers run full K=3 SpecDraft.
        let p_draft = policy
            .plan(&SchedView {
                caps: &caps,
                ready: &ready,
                in_flight_steps: 0,
            })
            .expect("peers should spec-draft");
        assert_eq!(p_draft.step.mode, ExecMode::SpecDraft);
        assert_eq!(p_draft.step.members.len(), 15);
        assert!(
            p_draft
                .step
                .members
                .iter()
                .all(|m| m.slot != 0 && m.spec_width == 3)
        );
        accept(&mut policy, &p_draft);

        // Once host-cursor slot 0 finishes preparing its mask, it never enters SpecDraft;
        // peers still keep K=3 and slot 0 gets a dedicated Decode turn via DecodeHostConstraints.
        ready[0].constraint_pending = false;
        let mut saw_host_decode = false;
        let mut saw_peer_spec_draft = false;
        for _ in 0..8 {
            let plan = policy
                .plan(&SchedView {
                    caps: &caps,
                    ready: &ready,
                    in_flight_steps: 0,
                })
                .expect("should schedule either peer spec or host decode");
            accept(&mut policy, &plan);
            match plan.step.mode {
                ExecMode::Decode => {
                    assert_eq!(plan.step.members.len(), 1);
                    assert_eq!(plan.step.members[0].slot, 0);
                    saw_host_decode = true;
                }
                ExecMode::SpecDraft => {
                    assert_eq!(plan.step.members.len(), 15);
                    assert!(
                        plan.step
                            .members
                            .iter()
                            .all(|m| m.slot != 0 && m.spec_width == 3)
                    );
                    saw_peer_spec_draft = true;
                }
                other => panic!("unexpected mode {other:?}"),
            }
        }
        assert!(
            saw_host_decode,
            "ready host-cursor slot must receive a Decode turn"
        );
        assert!(
            saw_peer_spec_draft,
            "peers must retain full K=3 SpecDraft turns"
        );
    }

    #[test]
    fn host_cursor_disables_blind_lookahead() {
        let mut caps = test_caps(2, vec![]);
        caps.max_seqs = 16;
        caps.max_batch_tokens = 256;
        let prompt = [1u32, 2, 3, 4];
        let mut host = running_seq(1, 0, 1, false, 1, &prompt);
        host.constraint_host_cursor = true;
        let peer = running_seq(2, 1, 1, false, 1, &prompt);

        let mut policy = DefaultPolicy {
            lookahead: true,
            ..Default::default()
        };
        let plan = policy
            .plan(&SchedView {
                caps: &caps,
                ready: &[host, peer],
                in_flight_steps: 1,
            })
            .expect("normal peer should still lookahead");
        assert_eq!(plan.step.mode, ExecMode::Decode);
        assert_eq!(plan.step.members.len(), 1);
        assert_eq!(plan.step.members[0].slot, 1);
    }

    #[test]
    fn host_cursor_self_loop_speculates_alone_and_leaves_peer_drafts_independent() {
        let mut caps = test_caps(2, vec![]);
        caps.max_seqs = 16;
        caps.max_batch_tokens = 256;
        caps.modes = vec![ExecMode::Decode, ExecMode::SpecDraft, ExecMode::SpecVerify];
        caps.extensions["max_spec_tokens"] = serde_json::json!(3);
        let prompt = [1u32, 2, 3, 4];
        let mut policy = DefaultPolicy {
            spec_width: 3,
            ..Default::default()
        };

        let mut ready = vec![
            running_seq(1, 0, 0, false, 1, &prompt),
            running_seq(2, 1, 0, false, 1, &prompt),
        ];
        ready[0].constraint_host_cursor = true;
        ready[0].constraint_in_self_loop = true;
        let single = policy
            .plan(&SchedView {
                caps: &caps,
                ready: &ready[..1],
                in_flight_steps: 0,
            })
            .unwrap();
        assert_eq!(single.step.mode, ExecMode::SpecDraft);
        assert_eq!(single.step.members[0].spec_width, 3);
        let plan_loop = policy
            .plan(&SchedView {
                caps: &caps,
                ready: &ready,
                in_flight_steps: 0,
            })
            .expect("plain peer should speculate independently");
        assert_eq!(plan_loop.step.mode, ExecMode::SpecDraft);
        assert_eq!(plan_loop.step.members.len(), 1);
        assert!(
            plan_loop
                .step
                .members
                .iter()
                .any(|m| m.slot == 1 && m.spec_width == 3)
        );

        // Once self_loop exits (in_self_loop = false), slot 0 falls back to K=0 plain Decode
        // while peer slot 1 keeps speculating at K=3.
        ready[0].constraint_in_self_loop = false;
        let plan_fallback = policy
            .plan(&SchedView {
                caps: &caps,
                ready: &ready,
                in_flight_steps: 0,
            })
            .expect("non-self-loop host cursor should stay out of SpecDraft");
        if plan_fallback.step.mode == ExecMode::SpecDraft {
            assert_eq!(plan_fallback.step.members.len(), 1);
            assert_eq!(plan_fallback.step.members[0].slot, 1);
        } else {
            assert_eq!(plan_fallback.step.mode, ExecMode::Decode);
            assert_eq!(plan_fallback.step.members.len(), 1);
            assert_eq!(plan_fallback.step.members[0].slot, 0);
        }

        // Host-cursor self_loop slot must never chain depth-2 Draft behind Verify.
        caps.features.push(SPEC_DEPTH2_DRAFT.into());
        ready[0].constraint_in_self_loop = true;
        ready[0].in_flight = 1;
        ready[0].can_chain_draft = false;
        ready[1].in_flight = 1;
        ready[1].can_chain_draft = true;
        let chained = policy
            .plan(&SchedView {
                caps: &caps,
                ready: &ready,
                in_flight_steps: 1,
            })
            .unwrap();
        assert_eq!(chained.members.len(), 1);
        assert_eq!(chained.members[0].slot, 1);
    }

    #[test]
    fn concurrent_8k_and_short_prefills_fitting_budget_do_not_shrink_late_limit() {
        let mut caps = test_caps(4, Vec::new());
        caps.max_seqs = 32;
        caps.page_tokens = 64;
        caps.max_batch_tokens = 16384;
        caps.replay = Some(keel_engine_protocol::ReplayRequirements {
            groups: vec![keel_engine_protocol::GroupRule {
                window: 0,
                restart_tail: 140,
            }],
            ..Default::default()
        });

        // Two 8K prompts (2 x 8192 = 16384) must pack into one whole step without splitting.
        let p8k = vec![1u32; 8192];
        let ready_2x8k = [
            prefill_seq(1, 0, &p8k, 0, Default::default()),
            prefill_seq(2, 1, &p8k, 0, Default::default()),
        ];
        let mut policy = DefaultPolicy::default();
        let plan = policy
            .plan(&SchedView {
                caps: &caps,
                ready: &ready_2x8k,
                in_flight_steps: 0,
            })
            .expect("2x8K plan");
        assert_eq!(plan.step.mode, ExecMode::Prefill);
        assert_eq!(plan.step.members.len(), 2);
        assert_eq!(plan.step.tokens.len(), 16384);
        assert!(
            plan.step
                .members
                .iter()
                .all(|m| m.tokens_len == 8192 && m.flags & member_flags::SAMPLE != 0)
        );

        // 1x8192 + 8x1024 (= 16384 tokens, 9*140 = 1260 <= 2048 late rows) must also fit in one step,
        // without artificially shrinking late_limit to 1024 and fragmenting into a 2nd step.
        let p1k = vec![2u32; 1024];
        let mut ready_mixed = vec![prefill_seq(1, 0, &p8k, 0, Default::default())];
        for i in 0..8 {
            ready_mixed.push(prefill_seq(
                i + 2,
                (i + 1) as u32,
                &p1k,
                0,
                Default::default(),
            ));
        }
        let plan_mixed = policy
            .plan(&SchedView {
                caps: &caps,
                ready: &ready_mixed,
                in_flight_steps: 0,
            })
            .expect("8K + 8x1K plan");
        assert_eq!(plan_mixed.step.mode, ExecMode::Prefill);
        assert_eq!(plan_mixed.step.members.len(), 9);
        assert_eq!(plan_mixed.step.tokens.len(), 16384);
        assert!(
            plan_mixed
                .step
                .members
                .iter()
                .all(|m| m.flags & member_flags::SAMPLE != 0)
        );

        // 2x8K + 8x256 (none oversized: all remaining < budget) keeps late_limit = 2048 so the
        // first 8K stays whole instead of being trimmed to 8000 + 192 orphan rows.
        let p256 = vec![3u32; 256];
        let mut ready_over = vec![
            prefill_seq(1, 0, &p8k, 0, Default::default()),
            prefill_seq(2, 1, &p8k, 0, Default::default()),
        ];
        for i in 0..8 {
            ready_over.push(prefill_seq(
                i + 3,
                (i + 2) as u32,
                &p256,
                0,
                Default::default(),
            ));
        }
        let demand = prefill_demand(
            ready_over.iter(),
            &caps,
            0,
            DEFAULT_MAX_PREFILL_LATE_ROWS,
            16384,
        );
        assert_eq!(demand.late_limit, DEFAULT_MAX_PREFILL_LATE_ROWS as usize);
    }

    fn synth_verify_obs(
        width: u16,
        members: usize,
        alpha: f32,
        mean_ctx: u64,
        cycle_us: u64,
    ) -> VerifyObservation<'static> {
        let mut survived = [0u32; 5];
        let mut accepted = 0u64;
        let mut p = alpha;
        for slot in survived.iter_mut().take(usize::from(width).min(5)) {
            let count = (members as f32 * p).round().clamp(0.0, members as f32) as u32;
            *slot = count;
            accepted += u64::from(count);
            p *= alpha;
        }
        VerifyObservation {
            scheduling: test_hints(),
            width,
            members,
            survived,
            accepted_drafts: accepted,
            cycle_us,
            mean_context_tokens: mean_ctx,
            max_context_tokens: mean_ctx,
            ..Default::default()
        }
    }

    #[test]
    fn dynamic_spec_width_downshifts_on_low_and_medium_alpha_and_expands_k5_on_small_batch() {
        let mut caps = test_caps(2, vec![]);
        caps.max_seqs = 128;
        caps.max_batch_tokens = 1024;
        caps.modes = vec![ExecMode::Decode, ExecMode::SpecDraft, ExecMode::SpecVerify];
        caps.extensions["max_spec_tokens"] = serde_json::json!(4);

        let make_policy = || DefaultPolicy {
            adaptive_spec_widths: vec![(64, 4), (256, 3), (512, 2)],
            ..Default::default()
        };

        // Zero observations preserve exact configured table ceiling.
        let cold = make_policy();
        assert_eq!(cold.effective_spec_width(&caps, 64), 4);
        assert_eq!(cold.effective_spec_width(&caps, 128), 3);

        // 1. Low alpha (0.32) downshifts 4 -> 2.
        let mut low = make_policy();
        for _ in 0..20 {
            let w = low.effective_spec_width(&caps, 64);
            low.on_verify_result(synth_verify_obs(w, 64, 0.32, 131_072, 21_000));
        }
        assert_eq!(low.effective_spec_width(&caps, 64), 2);
        assert_eq!(low.live_spec_width(), 2);

        // 2. Medium alpha (0.56) at B=64, L=128K downshifts 4 -> 3 and holds 3.
        let mut med = make_policy();
        for _ in 0..20 {
            let w = med.effective_spec_width(&caps, 64);
            med.on_verify_result(synth_verify_obs(w, 64, 0.56, 131_072, 21_800));
        }
        assert_eq!(med.effective_spec_width(&caps, 64), 3);

        // 3. High alpha (0.80) stays 4 at B=64, L=128K.
        let mut high = make_policy();
        for _ in 0..20 {
            let w = high.effective_spec_width(&caps, 64);
            high.on_verify_result(synth_verify_obs(w, 64, 0.80, 131_072, 21_800));
        }
        assert_eq!(high.effective_spec_width(&caps, 64), 4);

        // 4. High alpha (0.80) on B<=8 expands cleanly to K=5 ONLY when max_spec_tokens >= 5,
        //    and clamps back to 4 when B > 8 or max_spec_tokens == 4 (zero CG churn).
        let mut caps_k5 = caps.clone();
        caps_k5.extensions["max_spec_tokens"] = serde_json::json!(5);
        let mut small_high = make_policy();
        for _ in 0..20 {
            let w = small_high.effective_spec_width(&caps_k5, 4);
            small_high.on_verify_result(synth_verify_obs(w, 4, 0.80, 131_072, 9_500));
        }
        assert_eq!(small_high.effective_spec_width(&caps_k5, 4), 5);
        assert_eq!(small_high.effective_spec_width(&caps_k5, 8), 5);
        assert_eq!(small_high.effective_spec_width(&caps_k5, 9), 4);
        assert_eq!(small_high.effective_spec_width(&caps, 4), 4);
        assert_eq!(small_high.max_verify_batch_for_width(&caps_k5, 5), 8);
        assert_eq!(small_high.reservation_width(&caps_k5), 5);
        assert_eq!(small_high.reservation_width(&caps), 4);
        caps_k5
            .features
            .push(crate::planning::PADDED_STEP_BUCKETS_V1.into());
        caps_k5.buckets.push(StepBucket {
            mode: ExecMode::SpecVerify,
            rows: vec![4, 8],
            contexts: vec![],
        });
        caps_k5.max_batch_tokens = 40;
        assert_eq!(small_high.effective_spec_width(&caps_k5, 6), 4);
        assert_eq!(small_high.effective_spec_width(&caps_k5, 4), 5);
        small_high.reset_spec_observations();
        assert_eq!(small_high.live_accept_rate_permille(), None);
        // Cold start retains the unconditional tier and clears the survival gate.
        assert_eq!(small_high.effective_spec_width(&caps_k5, 4), 5);
        assert_eq!(small_high.effective_spec_width(&caps_k5, 8), 4);

        // 5. Non-geometric cliff (high S0/S1, sharp drop at S2/S3) downshifts directly to K=2.
        let mut non_geom = make_policy();
        for _ in 0..16 {
            non_geom.on_verify_result(VerifyObservation {
                scheduling: test_hints(),
                width: 4,
                members: 100,
                survived: [95, 90, 4, 1, 0],
                accepted_drafts: 190,
                cycle_us: 18_000,
                mean_context_tokens: 32_768,
                max_context_tokens: 32_768,
                ..Default::default()
            });
        }
        assert_eq!(non_geom.effective_spec_width(&caps, 64), 2);
        assert!(non_geom.spec_acceptance.pos_survival_ema[1] > 0.85);
        assert!(non_geom.spec_acceptance.pos_survival_ema[2] < 0.08);
    }

    #[test]
    fn censored_drafts_do_not_count_as_observations_of_a_rejected_tail() {
        let mut tracker = SpecAcceptanceTracker::default();
        let cliff = VerifyObservation {
            scheduling: test_hints(),
            width: 4,
            members: 64,
            survived: [64, 64, 0, 0, 0],
            accepted_drafts: 128,
            ..Default::default()
        };
        for _ in 0..3 {
            tracker.record(cliff, 4);
        }
        assert_eq!(tracker.active_k, 2);
        for _ in 0..3 {
            tracker.record(VerifyObservation { width: 2, ..cliff }, 4);
        }
        assert_eq!(tracker.active_k, 2);
        tracker.record(cliff, 4);
        assert_eq!(&tracker.pos_survival_ema[..4], &[1.0, 1.0, 0.0, 0.0]);
        tracker.record(VerifyObservation::default(), 4);
        assert_eq!(tracker.samples, 7);
    }

    #[test]
    fn dynamic_spec_width_hysteresis_prevents_thrashing_and_recovers() {
        let mut caps = test_caps(2, vec![]);
        caps.max_seqs = 128;
        caps.max_batch_tokens = 1024;
        caps.modes = vec![ExecMode::Decode, ExecMode::SpecDraft, ExecMode::SpecVerify];
        caps.extensions["max_spec_tokens"] = serde_json::json!(4);

        let mut pol = DefaultPolicy {
            adaptive_spec_widths: vec![(64, 4), (256, 3), (512, 2)],
            ..Default::default()
        };

        // 2 consecutive low-alpha steps from a cold start must NOT switch yet (3-step hysteresis).
        let mut cold_dip = DefaultPolicy {
            adaptive_spec_widths: vec![(64, 4), (256, 3), (512, 2)],
            ..Default::default()
        };
        cold_dip.on_verify_result(synth_verify_obs(4, 64, 0.30, 131_072, 20_000));
        assert_eq!(cold_dip.effective_spec_width(&caps, 64), 4);
        cold_dip.on_verify_result(synth_verify_obs(4, 64, 0.30, 131_072, 20_000));
        assert_eq!(cold_dip.effective_spec_width(&caps, 64), 4);
        // A 3rd consecutive low-alpha step confirms the downshift.
        cold_dip.on_verify_result(synth_verify_obs(4, 64, 0.30, 131_072, 20_000));
        assert_eq!(cold_dip.effective_spec_width(&caps, 64), 2);

        // Warmed up at high alpha, a brief 2-step low-alpha dip followed by recovery never thrashes.
        for _ in 0..8 {
            pol.on_verify_result(synth_verify_obs(4, 64, 0.85, 131_072, 20_000));
        }
        assert_eq!(pol.effective_spec_width(&caps, 64), 4);
        for _ in 0..2 {
            pol.on_verify_result(synth_verify_obs(4, 64, 0.30, 131_072, 20_000));
        }
        assert_eq!(pol.effective_spec_width(&caps, 64), 4);
        for _ in 0..4 {
            pol.on_verify_result(synth_verify_obs(4, 64, 0.85, 131_072, 20_000));
        }
        assert_eq!(pol.effective_spec_width(&caps, 64), 4);

        // Sustained low acceptance eventually switches 4 -> 2 after EMA + 3-step confirmation.
        for _ in 0..30 {
            let w = pol.effective_spec_width(&caps, 64);
            pol.on_verify_result(synth_verify_obs(w, 64, 0.30, 131_072, 20_000));
        }
        assert_eq!(pol.effective_spec_width(&caps, 64), 2);

        // Sustained high acceptance recovers smoothly back up to K=4.
        for _ in 0..40 {
            let w = pol.effective_spec_width(&caps, 64);
            pol.on_verify_result(synth_verify_obs(w, 64, 0.85, 131_072, 20_000));
        }
        assert_eq!(pol.effective_spec_width(&caps, 64), 4);

        // Opt-out disables dynamic width adjustment completely.
        pol.dynamic_spec_width = false;
        assert_eq!(pol.effective_spec_width(&caps, 64), 4);
    }

    #[test]
    fn padded_verify_cycle_tracks_width_context_and_adaptive_boundary() {
        let mut caps = test_caps(2, vec![]);
        caps.features
            .push(crate::planning::PADDED_STEP_BUCKETS_V1.into());
        caps.features
            .push(keel_engine_protocol::ADAPTIVE_VERIFY_VW_FEATURE.into());
        caps.max_batch_tokens = 1024;
        let mut policy = DefaultPolicy {
            spec_width: 4,
            ..Default::default()
        };
        caps.buckets.push(StepBucket {
            mode: ExecMode::SpecVerify,
            rows: vec![10, 30, 32, 34, 38, 42, 46, 48, 52, 136, 272, 528, 1056],
            contexts: vec![],
        });
        let bucket = |n| graph_bucket(&caps, ExecMode::SpecVerify, n);
        let time = |n, vw, l| verify_cycle_model_ms(bucket(n), vw, l);
        for (n, padded) in [
            (9, 10),
            (31, 32),
            (33, 34),
            (37, 38),
            (41, 42),
            (45, 46),
            (47, 48),
            (49, 52),
            (129, 136),
            (257, 272),
            (513, 528),
            (1025, 1056),
        ] {
            assert_eq!(bucket(n), padded);
            assert_eq!(time(n, 4, 0), time(padded, 4, 0));
            assert!(time(n, 4, 0) < time(n, 5, 0));
            assert!(time(n, 4, 0) < time(n, 4, 524_288));
        }
        assert!(time(32, 5, 0) < time(33, 5, 0));
        let masses = std::collections::BTreeMap::from([(3, 1.0), (4, 1.0), (5, 1.0)]);
        let obs = VerifyObservation {
            scheduling: test_hints(),
            width: 4,
            members: 31,
            expected_drafts: Some(&masses),
            ..Default::default()
        };
        for _ in 0..3 {
            policy.on_verify_bucket(obs, bucket(31));
        }
        assert_eq!(policy.effective_verify_width(&caps, 30, 4), None);
        for n in [31, 32] {
            assert_eq!(policy.effective_spec_width(&caps, n), 4);
            assert_eq!(policy.effective_verify_width(&caps, n, 4), Some(3));
        }
        caps.features
            .retain(|f| f != crate::planning::PADDED_STEP_BUCKETS_V1);
        assert_eq!(policy.effective_verify_width(&caps, 31, 4), None);
    }

    #[test]
    fn fifth_position_without_confidence_tracks_current_rejections() {
        let mut policy = DefaultPolicy {
            spec_width: 4,
            ..Default::default()
        };
        let mut caps = test_caps(2, vec![]);
        caps.scheduling.promotion_max_members = 12;
        caps.extensions = serde_json::json!({"max_spec_tokens": 5});
        for _ in 0..3 {
            policy.on_verify_bucket(
                VerifyObservation {
                    scheduling: test_hints(),
                    width: 4,
                    members: 8,
                    survived: [8, 8, 8, 8, 0],
                    promotion_survival: Some(0.95),
                    ..Default::default()
                },
                8,
            );
        }
        assert_eq!(policy.effective_spec_width(&caps, 9), 5);
        for _ in 0..24 {
            policy.on_verify_bucket(
                VerifyObservation {
                    scheduling: test_hints(),
                    width: 5,
                    members: 9,
                    survived: [9, 9, 9, 9, 0],
                    ..Default::default()
                },
                10,
            );
        }
        assert_eq!(policy.effective_spec_width(&caps, 9), 4);
    }

    #[test]
    fn projection_distinguishes_missing_tp_buckets_and_fused_shapes() {
        use keel_engine_protocol::StepShape;
        use keel_scheduling::speculative::fused_bucket;
        let mut base = test_caps(
            2,
            vec![StepBucket {
                mode: ExecMode::Decode,
                rows: vec![48],
                contexts: vec![],
            }],
        );
        base.features
            .push(crate::planning::PADDED_STEP_BUCKETS_V1.into());
        base.extensions = serde_json::json!({"max_spec_tokens": 5});
        let shape = |mode, b, k: u16, rows| StepShape {
            mode,
            member_count: b,
            token_rows: rows,
            spec_width: k,
            context_class: 0,
            variant: 0,
        };
        let mut shapes = vec![shape(ExecMode::Decode, 8, 5, 48)];
        for b in [8, 12] {
            shapes.push(shape(ExecMode::SpecDraft, b, 5, b * 5));
            shapes.push(shape(ExecMode::SpecVerify, b, 5, b * 6));
        }
        let mut caps = base.clone();
        project_graph_buckets(&mut caps, &shapes);
        assert_eq!(promotion_limit(&caps), 8);
        assert!(!supports_promotion(&caps, 9));
        assert_eq!(fused_bucket(&caps, 5), 8);
        assert_eq!(graph_bucket(&caps, ExecMode::Decode, 5), 5);
        shapes.push(shape(ExecMode::Decode, 6, 0, 6));
        shapes.push(shape(ExecMode::SpecDraft, 10, 5, 50));
        shapes.push(shape(ExecMode::SpecVerify, 10, 5, 61));
        let mut caps = base.clone();
        project_graph_buckets(&mut caps, &shapes);
        assert_eq!(promotion_limit(&caps), 8);
        assert_eq!(graph_bucket(&caps, ExecMode::Decode, 5), 6);
        assert_eq!(fused_bucket(&caps, 5), 8);
        assert_eq!(graph_bucket(&caps, ExecMode::SpecVerify, 9), 10);
        shapes.push(shape(ExecMode::SpecVerify, 10, 5, 60));
        let mut caps = base.clone();
        caps.scheduling.promotion_max_members = 8;
        project_graph_buckets(&mut caps, &shapes);
        assert_eq!(promotion_limit(&caps), 8);
        project_graph_buckets(&mut base, &[]);
        assert_eq!(promotion_limit(&base), 0);
    }

    #[test]
    fn padded_row_limits_apply_to_fixed_and_static_adaptive_widths() {
        let mut caps = test_caps(
            2,
            vec![StepBucket {
                mode: ExecMode::SpecVerify,
                rows: vec![4, 8],
                contexts: vec![],
            }],
        );
        caps.max_batch_tokens = 30;
        caps.features
            .push(crate::planning::PADDED_STEP_BUCKETS_V1.into());
        let mut fixed = DefaultPolicy {
            spec_width: 4,
            ..Default::default()
        };
        let mut adaptive = DefaultPolicy {
            adaptive_spec_widths: vec![(16, 4)],
            dynamic_spec_width: false,
            ..Default::default()
        };
        let ready: Vec<_> = (0..6)
            .map(|i| running_seq(i.into(), i, 0, false, 1, &[4]))
            .collect();
        let view = SchedView {
            caps: &caps,
            ready: &ready,
            in_flight_steps: 0,
        };
        let plan = fixed.plan(&view).unwrap();
        assert_eq!(
            (plan.step.members.len(), plan.step.members[0].spec_width),
            (4, 4)
        );
        let plan = adaptive.plan(&view).unwrap();
        assert_eq!(
            (plan.step.members.len(), plan.step.members[0].spec_width),
            (6, 2)
        );
    }

    #[test]
    fn fast_path_limits_cannot_strand_an_existing_proposal() {
        let mut caps = test_caps(2, vec![]);
        caps.scheduling.promotion_max_members = 0;
        caps.extensions = serde_json::json!({"max_spec_tokens":6});
        let mut policy = DefaultPolicy {
            spec_width: 6,
            ..Default::default()
        };
        let mut ready = [running_seq(1, 0, 0, false, 1, &[4])];
        ready[0].max_new_tokens = 7;
        let plan = policy
            .plan(&SchedView {
                caps: &caps,
                ready: &ready,
                in_flight_steps: 0,
            })
            .unwrap();
        assert_eq!(plan.step.members[0].spec_width, 4);
        ready[0].drafted = true;
        ready[0].drafted_width = 5;
        let plan = policy
            .plan(&SchedView {
                caps: &caps,
                ready: &ready,
                in_flight_steps: 0,
            })
            .unwrap();
        assert_eq!(plan.step.mode, ExecMode::SpecVerify);
        assert_eq!(plan.step.members[0].spec_width, 5);
    }

    #[test]
    fn fast_k5_requires_profitable_observations_and_both_capture_ladders() {
        let mut caps = test_caps(2, vec![]);
        caps.features
            .push(crate::planning::PADDED_STEP_BUCKETS_V1.into());
        caps.extensions = serde_json::json!({"max_spec_tokens": 5});
        let mut policy = DefaultPolicy {
            adaptive_spec_widths: vec![(96, 4)],
            ..Default::default()
        };
        caps.scheduling.promotion_max_members = 12;
        let mut shapes = Vec::new();
        for mode in [ExecMode::SpecDraft, ExecMode::SpecVerify] {
            for b in [8, 10, 12, 14] {
                for k in [4u16, 5] {
                    shapes.push(keel_engine_protocol::StepShape {
                        mode,
                        member_count: b,
                        token_rows: b * (u32::from(k) + u32::from(mode == ExecMode::SpecVerify)),
                        context_class: 0,
                        spec_width: k,
                        variant: 0,
                    });
                }
            }
        }
        project_graph_buckets(&mut caps, &shapes);
        assert_eq!(policy.max_verify_batch_for_width(&caps, 5), 12);
        let obs = VerifyObservation {
            promotion_survival: Some(0.5),
            ..synth_verify_obs(4, 9, 0.85, 32_768, 0)
        };
        for round in 1..=3 {
            policy.on_verify_bucket(obs, 10);
            for n in 8..=12 {
                assert_eq!(
                    policy.effective_spec_width(&caps, n),
                    if round < 3 { 4 } else { 5 }
                );
            }
        }
        assert_eq!(policy.effective_spec_width(&caps, 13), 4);
        caps.max_batch_tokens = 71;
        assert_eq!(policy.effective_spec_width(&caps, 11), 4);
        assert_eq!(policy.max_verify_batch_for_width(&caps, 5), 10);
        caps.max_batch_tokens = 128;
        let mut marginal = policy.clone();
        marginal.spec_acceptance.pos_survival_ema = [0.75, 0.625, 0.5, 0.375, 0.175];
        marginal.spec_acceptance.promotion_ema = Some(0.175);
        marginal.spec_acceptance.mean_context_tokens = 0;
        assert_eq!(marginal.effective_spec_width(&caps, 9), 5);
        assert_eq!(marginal.effective_spec_width(&caps, 11), 4);
        shapes.retain(|s| {
            !(s.mode == ExecMode::SpecVerify && s.member_count == 10 && s.spec_width == 5)
        });
        project_graph_buckets(&mut caps, &shapes);
        assert_eq!(policy.max_verify_batch_for_width(&caps, 5), 8);
        assert_eq!(policy.effective_spec_width(&caps, 9), 4);
        assert_eq!(policy.effective_spec_width(&caps, 8), 5);
        for _ in 0..12 {
            policy.on_verify_bucket(
                VerifyObservation {
                    promotion_survival: Some(0.01),
                    ..obs
                },
                8,
            );
        }
        assert_eq!(policy.effective_spec_width(&caps, 8), 4);
        assert!(!policy.spec_acceptance.promotion_active);
    }

    #[test]
    fn context_cost_grows_through_one_million_tokens() {
        for estimate in [
            verify_cycle_model_ms as fn(usize, u16, u64) -> f32,
            |b, k, l| marginal_spec_cost_ratio(k, b, l),
        ] {
            let cost = |l| estimate(64, 4, l);
            assert!(cost(262_144) < cost(524_288));
            assert!(cost(524_288) < cost(1_048_576));
            assert_eq!(cost(1_048_576), cost(u64::MAX));
            assert!(cost(u64::MAX).is_finite());
        }
    }

    #[test]
    fn adaptive_draft_and_verify_follow_configured_tiers() {
        let mut caps = test_caps(2, vec![]);
        caps.max_seqs = 512;
        caps.max_batch_tokens = 2048;
        caps.modes = vec![ExecMode::Decode, ExecMode::SpecDraft, ExecMode::SpecVerify];
        caps.extensions["max_spec_tokens"] = serde_json::json!(4);
        caps.features
            .push(keel_engine_protocol::ADAPTIVE_VERIFY_VW_FEATURE.into());
        let mut policy = DefaultPolicy {
            adaptive_spec_widths: vec![(96, 4), (384, 3), (512, 2)],
            ..Default::default()
        };
        assert_eq!(policy.max_verify_batch_for_width(&caps, 4), 96);
        for (batch, k) in [(64, 4), (96, 4), (97, 3), (384, 3), (385, 2), (512, 2)] {
            let prompt = [1, 2, 3, 4];
            let mut ready: Vec<_> = (0..batch)
                .map(|i| running_seq(i as u64 + 1, i as u32, 0, false, 1, &prompt))
                .collect();
            for mode in [ExecMode::SpecDraft, ExecMode::SpecVerify] {
                let plan = policy
                    .plan(&SchedView {
                        caps: &caps,
                        ready: &ready,
                        in_flight_steps: 0,
                    })
                    .unwrap();
                assert_eq!(plan.step.mode, mode);
                assert_eq!(plan.step.members.len(), batch);
                assert!(plan.step.members.iter().all(|m| m.spec_width == k));
                for seq in &mut ready {
                    seq.drafted = true;
                    seq.drafted_width = k;
                }
            }
        }
    }

    #[test]
    fn closed_loop_target_vw_decouples_draft_and_avoids_censoring_bias() {
        let mut caps = test_caps(2, vec![]);
        caps.max_seqs = 128;
        caps.max_batch_tokens = 1024;
        caps.modes = vec![ExecMode::Decode, ExecMode::SpecDraft, ExecMode::SpecVerify];
        caps.extensions["max_spec_tokens"] = serde_json::json!(5);
        caps.features
            .push(keel_engine_protocol::ADAPTIVE_VERIFY_VW_FEATURE.into());

        let mut pol = DefaultPolicy {
            adaptive_spec_widths: vec![(64, 4), (256, 3), (512, 2)],
            ..Default::default()
        };

        // Cold start starts safely at full target_vw = K_draft + 1 = 5.
        assert_eq!(pol.effective_spec_width(&caps, 64), 4);
        assert_eq!(pol.effective_verify_width(&caps, 64, 4), Some(5));

        // 1. High-entropy counterfactual mass: vw=3 retains almost all survival mass -> switches to 3 after 3 steps.
        let high_mass = std::collections::BTreeMap::from([(3, 0.84), (4, 0.87), (5, 0.88)]);
        let high_ent = VerifyObservation {
            scheduling: test_hints(),
            width: 4,
            members: 64,
            survived: [34, 14, 2, 0, 0],
            tested: [64, 40, 12, 4, 0],
            accepted_drafts: 50,
            cycle_us: 17_000,
            mean_context_tokens: 131_072,
            max_context_tokens: 131_072,
            expected_drafts: Some(&high_mass),
            promotion_survival: Some(0.015),
            adaptive_vw_used: 3,
        };
        pol.on_verify_result(high_ent);
        pol.on_verify_result(high_ent);
        assert_eq!(pol.effective_verify_width(&caps, 64, 4), Some(5)); // hysteresis holds
        pol.on_verify_result(high_ent);
        assert_eq!(pol.effective_verify_width(&caps, 64, 4), Some(3));
        // Draft width remains decoupled at full tier ceiling K_draft = 4!
        assert_eq!(pol.effective_spec_width(&caps, 64), 4);

        // 2. Ultra-low-entropy repetitive code: M(3)=1.92, M(4)=2.78, M(5)=3.60 -> recovers cleanly to vw=5 (0% regression!).
        let low_mass = std::collections::BTreeMap::from([(3, 1.92), (4, 2.78), (5, 3.60)]);
        let ultra_low = VerifyObservation {
            scheduling: test_hints(),
            width: 4,
            members: 64,
            survived: [60, 58, 30, 10, 0],
            // Only 32 members tested pos 2 and 12 tested pos 3 (adaptive censoring):
            // censoring-free survival must reflect ~0.94 / ~0.83, NOT 30/64 / 10/64!
            tested: [64, 64, 32, 12, 0],
            accepted_drafts: 158,
            cycle_us: 20_500,
            mean_context_tokens: 131_072,
            max_context_tokens: 131_072,
            expected_drafts: Some(&low_mass),
            promotion_survival: Some(0.75),
            adaptive_vw_used: 4,
        };
        let mut uncensored = DefaultPolicy {
            adaptive_spec_widths: vec![(64, 4), (256, 3), (512, 2)],
            ..Default::default()
        };
        for _ in 0..8 {
            uncensored.on_verify_result(ultra_low);
        }
        assert!(uncensored.spec_acceptance.pos_survival_ema[2] > 0.85);
        assert!(uncensored.spec_acceptance.pos_survival_ema[3] > 0.78);
        assert_eq!(uncensored.effective_verify_width(&caps, 64, 4), Some(5));

        let prior_weight = uncensored.spec_acceptance.measurement_weight[3];
        uncensored.on_verify_result(VerifyObservation {
            tested: [64, 64, 32, 0, 0],
            survived: [60, 58, 30, 0, 0],
            accepted_drafts: 148,
            ..ultra_low
        });
        assert_eq!(
            uncensored.spec_acceptance.measurement_weight[3],
            prior_weight * (1.0 - DYNAMIC_SPEC_EMA_ALPHA)
        );

        // Weak fifth-position survival keeps the gated batch at four proposals.
        let mut f1 = DefaultPolicy {
            adaptive_spec_widths: vec![(64, 4), (256, 3), (512, 2)],
            ..Default::default()
        };
        for _ in 0..5 {
            f1.on_verify_result(VerifyObservation {
                scheduling: test_hints(),
                width: 4,
                members: 8,
                survived: [6, 5, 4, 3, 0],
                accepted_drafts: 18,
                mean_context_tokens: 131_072,
                max_context_tokens: 131_072,
                promotion_survival: Some(0.08),
                ..Default::default()
            });
        }
        assert_eq!(f1.effective_spec_width(&caps, 1), 5);
        assert_eq!(f1.effective_spec_width(&caps, 4), 5);
        assert_eq!(f1.effective_spec_width(&caps, 8), 4);

        // Sustained survival above marginal cost unlocks the promoted width.
        for _ in 0..10 {
            f1.on_verify_result(VerifyObservation {
                scheduling: test_hints(),
                width: 4,
                members: 8,
                survived: [6, 5, 4, 3, 0],
                accepted_drafts: 18,
                mean_context_tokens: 131_072,
                max_context_tokens: 131_072,
                promotion_survival: Some(0.27),
                ..Default::default()
            });
        }
        assert_eq!(f1.effective_spec_width(&caps, 8), 5);
        assert_eq!(f1.effective_spec_width(&caps, 9), 4);
    }

    #[test]
    fn fused_spec_fast_plans_decode_with_spec_width_for_b1_to_8_and_split_above() {
        let mut caps = test_caps(2, vec![]);
        caps.max_seqs = 32;
        caps.max_batch_tokens = 256;
        caps.modes = vec![
            ExecMode::Prefill,
            ExecMode::Decode,
            ExecMode::SpecDraft,
            ExecMode::SpecVerify,
        ];
        caps.extensions["max_spec_tokens"] = serde_json::json!(5);
        caps.features.push(SPEC_BUDGET_TRUNCATION.into());
        caps.features.push(FUSED_SPEC_FAST.into());

        let mut pol = DefaultPolicy {
            adaptive_spec_widths: vec![(64, 4), (256, 3)],
            ..Default::default()
        };

        let tokens = vec![1u32; 16];
        let make_running =
            |id: u64, slot: u32, in_flight: u32, can_chain: bool, host_cur: bool| SeqView {
                id,
                slot,
                phase: Phase::Running,
                committed: 16,
                upper: 16 + u64::from(in_flight) * 6,
                in_flight,
                can_chain_draft: can_chain,
                drafted: false,
                drafted_width: if in_flight > 0 { 5 } else { 0 },
                has_sampled: true,
                generated: 1,
                max_new_tokens: 64,
                tokens: &tokens,
                media: &[],
                prompt_len: 16,
                priority: 0,
                prefill_only: false,
                wait_ms: 0,
                service_age: keel_scheduling::turns::ServiceAge::default(),
                prefill_directive: PrefillRequestDirective::default(),
                constraint_pending: false,
                constraint_host_cursor: host_cur,
                constraint_in_self_loop: false,
            };

        // B=1..8 emits single-step fused Decode with spec_width > 0 and SAMPLE flag.
        for b in [1usize, 4, 8] {
            let ready: Vec<_> = (0..b)
                .map(|i| make_running(i as u64 + 1, i as u32, 0, false, false))
                .collect();
            let view = SchedView {
                caps: &caps,
                ready: &ready,
                in_flight_steps: 0,
            };
            let plan = pol.plan(&view).expect("expected fused spec plan");
            let expected_k = if b <= 4 { 5 } else { 4 };
            assert_eq!(plan.step.mode, ExecMode::Decode);
            assert_eq!(plan.step.members.len(), b);
            assert!(plan.step.members.iter().all(|m| {
                m.spec_width == expected_k
                    && m.input_source == InputSource::UseLastSampled
                    && (m.flags & member_flags::SAMPLE) != 0
            }));
            assert!(plan.members.iter().all(|mp| {
                mp.advance
                    == Advance::Decode {
                        max_rows: u32::from(expected_k) + 1,
                    }
            }));
        }

        // Depth-2 chained FusedSpec behind in-flight FusedSpec sets DEPENDENT_POS.
        let chained_ready = vec![make_running(1, 0, 1, true, false)];
        let chained_view = SchedView {
            caps: &caps,
            ready: &chained_ready,
            in_flight_steps: 1,
        };
        let chained_plan = pol
            .plan(&chained_view)
            .expect("expected depth-2 fused spec plan");
        assert_eq!(chained_plan.step.mode, ExecMode::Decode);
        assert_eq!(chained_plan.step.members[0].spec_width, 5);
        assert_ne!(
            chained_plan.step.members[0].flags
                & keel_engine_protocol::schema_constants::member_flags_wire::DEPENDENT_POS,
            0
        );

        // B=9 exceeds fast tier ceiling (8) and stays on split SpecDraft.
        let b9: Vec<_> = (0..9)
            .map(|i| make_running(i as u64 + 1, i as u32, 0, false, false))
            .collect();
        let b9_plan = pol
            .plan(&SchedView {
                caps: &caps,
                ready: &b9,
                in_flight_steps: 0,
            })
            .expect("expected split draft plan for B=9");
        assert_eq!(b9_plan.step.mode, ExecMode::SpecDraft);

        // Host-cursor self-loop member disqualifies fused mode and uses split SpecDraft.
        let mut self_loop = make_running(1, 0, 0, false, true);
        self_loop.constraint_in_self_loop = true;
        let sl_plan = pol
            .plan(&SchedView {
                caps: &caps,
                ready: &[self_loop],
                in_flight_steps: 0,
            })
            .expect("expected split draft for host-cursor self-loop");
        assert_eq!(sl_plan.step.mode, ExecMode::SpecDraft);
    }

    #[test]
    fn chain_wave_ignores_prefill_only_and_fully_inflight_prefill_entries() {
        let prompt = [1u32, 2, 3, 4];
        let mut caps = test_caps(2, Vec::new());
        caps.features.push(SPEC_DEPTH2_DRAFT.into());
        let mut pol = DefaultPolicy {
            spec_width: 3,
            lookahead: true,
            ..Default::default()
        };

        let mut active_verify = running_seq(1, 0, 1, false, 1, &prompt);
        active_verify.can_chain_draft = true;
        active_verify.drafted_width = 3;

        let mut handoff_waiting = running_seq(2, 1, 0, false, 0, &prompt);
        handoff_waiting.prefill_only = true;

        let mut fully_inflight_prefill = prefill_seq(3, 2, &prompt, 0, Default::default());
        fully_inflight_prefill.upper = prompt.len() as u64;
        fully_inflight_prefill.in_flight = 1;

        let ready = [active_verify, handoff_waiting, fully_inflight_prefill];
        let plan = pol
            .plan(&SchedView {
                caps: &caps,
                ready: &ready,
                in_flight_steps: 1,
            })
            .expect("non-decode entries must not break depth-2 chaining");
        assert_eq!(plan.step.mode, ExecMode::SpecDraft);
        assert_eq!(plan.step.members.len(), 1);
        assert_eq!(plan.step.members[0].slot, 0);
        assert_ne!(
            plan.step.members[0].flags
                & keel_engine_protocol::schema_constants::member_flags_wire::DEPENDENT_POS,
            0
        );
    }

    #[test]
    fn fused_spec_suffix_rewrite_updates_draft_progress_for_verify_and_tails() {
        let prompt = [1u32, 2, 3, 4];
        let mut caps = test_caps(2, Vec::new());
        caps.features.push(FUSED_SPEC_FAST.into());
        let mut pol = DefaultPolicy {
            spec_width: 3,
            lookahead: true,
            dynamic_spec_width: false,
            ..Default::default()
        };

        // Case 1: Mixed suffix rewrite turns FusedSpec (Decode) into SpecDraft.
        // Calling on_draft_turn_rewritten keeps last_verify=false so the paired
        // SpecVerify still runs before a newly arrived Prefill.
        let s1 = running_seq(1, 0, 0, false, 1, &prompt);
        let s2 = running_seq(2, 1, 0, false, 1, &prompt);
        let plan = pol
            .plan(&SchedView {
                caps: &caps,
                ready: &[s1, s2],
                in_flight_steps: 0,
            })
            .expect("fused spec");
        assert_eq!(plan.step.mode, ExecMode::Decode);
        pol.on_draft_turn_rewritten();
        pol.on_submitted(&crate::SubmittedStep {
            ticket: crate::planning::Ticket(1),
            members: &[crate::MemberView {
                slot: 1,
                req: 2,
                position: 5,
                tokens_offset: 0,
                tokens_len: 0,
                input_source: InputSource::UseLastSampled,
                spec_width: 3,
            }],
        });
        let mut d1 = running_seq(1, 0, 0, true, 1, &prompt);
        d1.drafted_width = 3;
        let mut d2 = running_seq(2, 1, 1, true, 1, &prompt);
        d2.drafted_width = 3;
        let p3 = prefill_seq(3, 2, &prompt, 0, Default::default());
        let next = pol
            .plan(&SchedView {
                caps: &caps,
                ready: &[d1, d2, p3],
                in_flight_steps: 1,
            })
            .expect("paired verify must run before prefill");
        assert_eq!(next.step.mode, ExecMode::SpecVerify);
        assert_eq!(next.step.members.len(), 2);

        // A direct Verify must earn the same host service credit as a fused wave.
        let mut pol2 = DefaultPolicy {
            spec_width: 3,
            lookahead: true,
            dynamic_spec_width: false,
            ..Default::default()
        };
        let plain = running_seq(1, 0, 0, false, 1, &prompt);
        let mut host_cursor = running_seq(2, 1, 0, false, 1, &prompt);
        host_cursor.constraint_host_cursor = true;
        pol2.progress.waves_since_host = 3;
        let p_fused = pol2
            .plan(&SchedView {
                caps: &caps,
                ready: &[plain, host_cursor],
                in_flight_steps: 0,
            })
            .expect("fused spec with pending split");
        assert_eq!(p_fused.step.mode, ExecMode::Decode);
        pol2.on_draft_turn_rewritten();
        pol2.on_submitted(&crate::SubmittedStep {
            ticket: crate::planning::Ticket(2),
            members: &[crate::MemberView {
                slot: 0,
                req: 1,
                position: 5,
                tokens_offset: 0,
                tokens_len: 0,
                input_source: InputSource::UseDraftBuffer,
                spec_width: 3,
            }],
        });
        let plain_next = running_seq(1, 0, 0, false, 4, &prompt);
        let mut host_cursor_next = running_seq(2, 1, 0, false, 1, &prompt);
        host_cursor_next.constraint_host_cursor = true;
        let tail_turn = pol2
            .plan(&SchedView {
                caps: &caps,
                ready: &[plain_next, host_cursor_next],
                in_flight_steps: 0,
            })
            .expect("waiting host-cursor peer must receive its decode turn");
        assert_eq!(tail_turn.step.mode, ExecMode::Decode);
        assert_eq!(tail_turn.step.members.len(), 1);
        assert_eq!(tail_turn.step.members[0].slot, 1);
        assert_eq!(tail_turn.step.members[0].spec_width, 0);
    }
}
