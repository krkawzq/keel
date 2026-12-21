//! Placement cost model. Times are relative service estimates in microseconds.
//! A live slowdown can raise the configured Decode floor.

use keel_engine_protocol::{Coverage, ExecMode};
use keel_router::{NodeId, PreprocessedJob, ReplicaId, ReplicaRole, ReplicaState};
use keel_scheduling::speculative::{fused_bucket, graph_bucket, supports_promotion};
use serde::{Deserialize, Serialize};
use std::{collections::HashSet, fmt::Debug, sync::Arc};

/// Model-specific input geometry. Identity, accounting keys and prompt
/// payloads are deliberately outside the estimator interface.
#[derive(Debug, Clone, Copy)]
pub struct MediaWork<'a> {
    pub model: &'a str,
    pub spans: &'a [keel_router::MediaSpanInput],
    pub blobs: &'a [keel_router::MediaBlobRef],
}

impl<'a> From<&'a PreprocessedJob> for MediaWork<'a> {
    fn from(job: &'a PreprocessedJob) -> Self {
        Self {
            model: &job.model_id,
            spans: &job.media_spans,
            blobs: &job.media_blobs,
        }
    }
}

pub type MediaUnits = fn(MediaWork<'_>) -> u64;

pub(crate) fn media_tokens(input: MediaWork<'_>) -> u64 {
    input
        .spans
        .iter()
        .map(|span| u64::from(span.end_token.saturating_sub(span.start_token)))
        .sum()
}

/// Row-rate transition for a physical prompt launch. The upper endpoint
/// uses the worker's measured full-step rate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrefillSteps {
    pub small_rows: u32,
    pub large_rows: u32,
    pub small_ns_per_token: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ComputeProfile {
    pub prefill_ns_per_token: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_steps: Option<PrefillSteps>,
    /// Extra cost per row at 128 Ki tokens of prior context, linearly interpolated.
    pub context_ns_per_128k: u64,
    pub prefill_setup_us: u32,
    pub context_setup_ns_per_token: u32,
    pub late_ns_per_token: u64,
    pub draft_ns_per_token: u64,
    pub media_ns_per_unit: u64,
    pub decode_step_us: u64,
    pub decode_member_us: u64,
    pub kv_ns_per_token: u64,
}

/// Fixed-point service rate in units of reference work per unit time.
/// A u64 backlog multiplied by one rate fits in u128.
pub(crate) fn service_rate(time: u64) -> u128 {
    (1u128 << 48).div_ceil(u128::from(time.max(1)))
}

impl Default for ComputeProfile {
    fn default() -> Self {
        Self {
            prefill_ns_per_token: 15_000,
            prefill_steps: None,
            context_ns_per_128k: 0,
            prefill_setup_us: 0,
            context_setup_ns_per_token: 0,
            late_ns_per_token: 0,
            draft_ns_per_token: 0,
            media_ns_per_unit: 2_000,
            decode_step_us: 5_000,
            decode_member_us: 100,
            kv_ns_per_token: 1,
        }
    }
}

impl ComputeProfile {
    fn extra_launch_us(self, rows: u64, batch: u32) -> u64 {
        let extra = rows.div_ceil(u64::from(batch.max(1))).saturating_sub(1);
        extra.saturating_mul(u64::from(self.prefill_setup_us))
    }

    pub(crate) fn step_curve(
        self,
        timing: keel_scheduling::turns::StepTiming,
        rows: u32,
    ) -> keel_scheduling::PrefillCost {
        let mut curve = self.calibrated(timing);
        let Some(steps) = self.prefill_steps else {
            return curve;
        };
        // Only large launches train the row multiplier. Keep the context
        // slope independent of that signal and interpolate without a cliff.
        let width = steps.large_rows.saturating_sub(steps.small_rows).max(1);
        let offset = rows.saturating_sub(steps.small_rows).min(width);
        let delta = curve.base_ns.saturating_sub(steps.small_ns_per_token);
        curve.base_ns = steps.small_ns_per_token
            + (u128::from(delta) * u128::from(offset) / u128::from(width)) as u64;
        curve.context_ns_per_128k = self.context_ns_per_128k;
        curve
    }

    /// Sum complete launches and a possible short tail in constant time.
    /// Only the position-dependent integral carries across the boundary.
    pub(crate) fn span_ns(self, r: &ReplicaState, start: u64, rows: u32) -> u64 {
        let timing = r.load.sched.prefill_timing;
        if self.prefill_steps.is_none() {
            return self.calibrated(timing).work_ns(start, rows);
        }
        let step = r.capabilities.max_batch_tokens.max(1);
        let tail = rows % step;
        let full = rows - tail;
        self.step_curve(timing, step)
            .work_ns(start, full)
            .saturating_add(
                self.step_curve(timing, tail)
                    .work_ns(start.saturating_add(u64::from(full)), tail),
            )
    }

    pub fn curve(&self) -> keel_scheduling::PrefillCost {
        keel_scheduling::PrefillCost {
            base_ns: self.prefill_ns_per_token.max(1),
            context_ns_per_128k: self.context_ns_per_128k,
        }
    }

    pub fn calibrated(
        &self,
        timing: keel_scheduling::turns::StepTiming,
    ) -> keel_scheduling::PrefillCost {
        keel_scheduling::PrefillCost {
            base_ns: timing.cost(self.prefill_ns_per_token).max(1),
            context_ns_per_128k: timing.cost(self.context_ns_per_128k),
        }
    }

    fn active_decode_us(
        self,
        members: u32,
        tokens: u64,
        spec_width: u16,
        accept_rate_permille: u16,
    ) -> u64 {
        self.decode_step_us
            .saturating_add(u64::from(members).saturating_mul(self.decode_member_us))
            .saturating_add(kv_cost_us(
                tokens,
                self.kv_ns_per_token,
                spec_width,
                accept_rate_permille,
            ))
    }
}

/// Scale KV attention cost by verification rows `K + 1`, normalized by expected
/// committed tokens per cycle when a live acceptance rate is reported.
fn kv_cost_us(
    tokens: u64,
    kv_ns_per_token: u64,
    spec_width: u16,
    accept_rate_permille: u16,
) -> u64 {
    if tokens == 0 || kv_ns_per_token == 0 {
        return 0;
    }
    let rows = u128::from(spec_width) + 1;
    let base_ns = u128::from(tokens).saturating_mul(u128::from(kv_ns_per_token));
    if spec_width > 0 && accept_rate_permille > 0 {
        let expected_milli = 1_000u128
            + u128::from(spec_width).saturating_mul(u128::from(accept_rate_permille.min(1_000)));
        let scaled_ns = base_ns
            .saturating_mul(rows)
            .saturating_mul(1_000)
            .div_ceil(expected_milli);
        u64::try_from(scaled_ns.div_ceil(1_000)).unwrap_or(u64::MAX)
    } else {
        u64::try_from(base_ns.saturating_mul(rows).div_ceil(1_000)).unwrap_or(u64::MAX)
    }
}

/// Match worker identity and hardware independently of the request tier.
#[derive(Clone, Copy, Debug)]
pub struct ProfileKey<'a> {
    pub model: &'a str,
    pub parallelism: &'a keel_router::Parallelism,
    pub device: Option<&'a str>,
    pub engine: &'a str,
    pub role: ReplicaRole,
}

impl<'a> From<&'a ReplicaState> for ProfileKey<'a> {
    fn from(rep: &'a ReplicaState) -> Self {
        let caps = &rep.capabilities;
        Self {
            parallelism: &rep.parallelism,
            model: rep.model_id(),
            device: rep.device.as_deref(),
            engine: &caps.engine_name,
            role: rep.role,
        }
    }
}

/// Unspecified selectors are wildcards. The most specific match wins,
/// with declaration order as the stable tie breaker.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProfileRule {
    pub model: Option<String>,
    pub tp: Option<u32>,
    pub pp: Option<u32>,
    pub dcp: Option<u32>,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub axes: std::collections::BTreeMap<String, u32>,
    pub device: Option<String>,
    pub engine: Option<String>,
    pub role: Option<ReplicaRole>,
    pub profile: ComputeProfile,
}

/// Shared static selector for queue capacity and compute estimates.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) struct Selector<'a> {
    pub tp: Option<u32>,
    pub pp: Option<u32>,
    pub dcp: Option<u32>,
    pub axes: &'a std::collections::BTreeMap<String, u32>,
    pub device: Option<&'a str>,
    pub engine: Option<&'a str>,
}

impl Selector<'_> {
    pub fn valid(self) -> bool {
        ![self.tp, self.pp, self.dcp].contains(&Some(0))
            && [self.device, self.engine]
                .into_iter()
                .flatten()
                .all(|s| !s.is_empty() && s.trim() == s)
            && self.axes.iter().all(|(name, &width)| {
                width > 0
                    && !name.is_empty()
                    && name.trim() == name
                    && !matches!(name.as_str(), "tp" | "pp" | "dcp")
            })
    }
    pub fn specificity(self) -> usize {
        self.axes.len()
            + usize::from(self.tp.is_some())
            + usize::from(self.pp.is_some())
            + usize::from(self.dcp.is_some())
            + usize::from(self.device.is_some())
            + usize::from(self.engine.is_some())
    }
    pub fn matches(self, key: ProfileKey<'_>) -> bool {
        let p = key.parallelism;
        self.tp.is_none_or(|n| n == p.tp)
            && self.pp.is_none_or(|n| n == p.pp)
            && self.dcp.is_none_or(|n| n == p.dcp)
            && self.device.is_none_or(|s| Some(s) == key.device)
            && self.engine.is_none_or(|s| s == key.engine)
            && self
                .axes
                .iter()
                .all(|(name, width)| p.axes.get(name) == Some(width))
    }
}

impl ProfileRule {
    pub(crate) fn selector(&self) -> crate::cost::Selector<'_> {
        crate::cost::Selector {
            tp: self.tp,
            pp: self.pp,
            dcp: self.dcp,
            axes: &self.axes,
            device: self.device.as_deref(),
            engine: self.engine.as_deref(),
        }
    }

    fn specificity(&self, key: ProfileKey<'_>) -> usize {
        if self.model.as_deref().is_some_and(|v| v != key.model)
            || self.role.is_some_and(|role| role != key.role)
            || !self.selector().matches(key)
        {
            return 0;
        }
        self.selector().specificity()
            + usize::from(self.model.is_some())
            + usize::from(self.role.is_some())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CostConfig {
    pub default: ComputeProfile,
    pub profiles: Vec<ProfileRule>,
    /// Effective bandwidth in logical payload bytes per microsecond.
    pub remote_bytes_per_us: u64,
    /// Effective end-to-end load rates. Zero inherits the corresponding transport rate.
    pub gather_bytes_per_us: u64,
    pub local_gather_bytes_per_us: u64,
    pub gather_setup_us: u64,
    pub local_bytes_per_us: u64,
    pub handoff_us: u64,
    pub output_horizon: u32,
    pub interference_permille: u32,
}

impl Default for CostConfig {
    fn default() -> Self {
        Self {
            default: ComputeProfile::default(),
            profiles: Vec::new(),
            remote_bytes_per_us: 25_000,
            gather_bytes_per_us: 0,
            local_gather_bytes_per_us: 0,
            gather_setup_us: 0,
            local_bytes_per_us: 100_000,
            handoff_us: 30,
            output_horizon: 16,
            interference_permille: 250,
        }
    }
}

impl CostConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.remote_bytes_per_us == 0 || self.local_bytes_per_us == 0 || self.output_horizon == 0
        {
            return Err("router.cost requires positive transfer rates and output_horizon".into());
        }
        let mut seen = HashSet::new();
        for rule in &self.profiles {
            let selector = rule.selector();
            let key = (selector, rule.role, rule.model.as_deref());
            if (selector.specificity() == 0 && rule.model.is_none() && rule.role.is_none())
                || !selector.valid()
                || rule
                    .model
                    .as_deref()
                    .is_some_and(|s| s.is_empty() || s.trim() != s)
                || !seen.insert(key)
            {
                return Err(format!("invalid or duplicate cost selector {key:?}"));
            }
        }
        for profile in
            std::iter::once(&self.default).chain(self.profiles.iter().map(|rule| &rule.profile))
        {
            if profile.prefill_ns_per_token == 0 || profile.decode_step_us == 0 {
                return Err(
                    "router.cost requires positive prefill and decode service times".into(),
                );
            }
            if let Some(s) = profile.prefill_steps
                && (s.small_rows == 0
                    || s.large_rows <= s.small_rows
                    || s.small_ns_per_token == 0
                    || s.small_ns_per_token > profile.prefill_ns_per_token)
            {
                return Err("prefill_steps requires 0 < small_rows < large_rows and a positive small rate no higher than prefill_ns_per_token".into());
            }
        }
        Ok(())
    }

    #[inline]
    pub fn profile(&self, r: &ReplicaState) -> ComputeProfile {
        if self.profiles.is_empty() {
            return self.default;
        }
        self.resolve(r.into())
    }

    #[inline]
    pub fn resolve(&self, key: ProfileKey<'_>) -> ComputeProfile {
        let mut selected = self.default;
        let mut best = 0;
        for rule in &self.profiles {
            let rank = rule.specificity(key);
            if rank > best {
                best = rank;
                selected = rule.profile;
            }
        }
        selected
    }

    pub fn estimator<'a>(&'a self, model: Option<&'a dyn CostModel>) -> Estimator<'a> {
        Estimator {
            config: self,
            model,
        }
    }

    pub fn transfer_bytes(&self, r: &ReplicaState, pages: u32, handoff: bool) -> u64 {
        let mut bytes = 0u64;
        for kind in &r.capabilities.kv_kinds {
            let copies = match kind.coverage {
                Coverage::EveryPage => u64::from(pages),
                Coverage::Handoff if handoff => 1,
                _ => continue,
            };
            let groups = kind.schema.rank_groups.len().max(1);
            if groups > 1 {
                // Registration guarantees equal part lengths at corresponding
                // positions. A logical page occupies exactly one rank group.
                let all = kind
                    .ranks
                    .iter()
                    .flat_map(|rank| &rank.parts)
                    .fold(0u128, |n, part| n + u128::from(part.len));
                let payload = u64::try_from(all / groups as u128).unwrap_or(u64::MAX);
                bytes = bytes.saturating_add(payload.saturating_mul(copies));
                continue;
            }
            let span = r.capabilities.span_spec(kind.id);
            let ranks = if kind.is_replicated() {
                // A persistent copy or parallel identical P/D rails cost one logical payload.
                &kind.ranks[..kind.ranks.len().min(1)]
            } else {
                &kind.ranks[..]
            };
            for rank in ranks {
                let upper = span.map_or(rank.slot_bytes, |(_, bytes)| bytes);
                bytes = bytes.saturating_add(upper.saturating_mul(copies));
            }
        }
        bytes
    }
}

/// Share a model between scheduling and resource planning. Keep updates
/// off the router event loop and make estimates nonblocking.
pub type SharedCostModel = Arc<dyn CostModel>;

/// Inputs use measured work and physical geometry. Each hook receives the
/// baseline in microseconds and may delegate unaffected cases to it.
pub trait CostModel: Send + Sync + Debug {
    fn prefill_us(&self, _work: PrefillWork<'_>, baseline: u64) -> u64 {
        baseline
    }
    fn decode_step_us(&self, _work: DecodeWork<'_>, baseline: u64) -> u64 {
        baseline
    }
    /// Extra cost of one more sequence in the same Decode step.
    fn decode_member_us(&self, _target: Target<'_>, _prompt_tokens: u32, baseline: u64) -> u64 {
        baseline
    }
    fn transfer_us(&self, _work: TransferWork<'_>, baseline: u64) -> u64 {
        baseline
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Target<'a> {
    pub replica: ReplicaId,
    pub key: ProfileKey<'a>,
}

impl<'a> From<&'a ReplicaState> for Target<'a> {
    fn from(r: &'a ReplicaState) -> Self {
        Self {
            replica: r.id,
            key: r.into(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PrefillWork<'a> {
    pub target: Target<'a>,
    pub tokens: u64,
    pub media_units: u64,
    pub sharing_streams: u32,
    pub context_tokens: u64,
    pub late_rows: u64,
    pub draft_rows: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DecodeLoad {
    pub active: u32,
    pub kv_tokens: u64,
    pub tpot_us: u32,
    pub reserved: u32,
    pub reserved_kv_tokens: u64,
    /// Live effective speculative draft width (`0` = plain decode or unobserved).
    pub effective_spec_width: u16,
    /// Live smoothed draft acceptance rate in permille (`0..=1000`, `0` = unobserved).
    pub accept_rate_permille: u16,
}

#[derive(Clone, Copy, Debug)]
pub struct DecodeWork<'a> {
    pub target: Target<'a>,
    pub load: DecodeLoad,
    pub prompt_tokens: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct HandoffSource<'a> {
    pub node: NodeId,
    pub replica: Option<&'a ReplicaState>,
    pub location: keel_router::HandoffLocation,
}

#[derive(Clone, Copy, Debug)]
pub enum Transfer<'a> {
    Gather,
    LocalGather,
    Handoff(HandoffSource<'a>),
}

#[derive(Clone, Copy, Debug)]
pub struct TransferWork<'a> {
    pub target: Target<'a>,
    pub destination: NodeId,
    pub kind: Transfer<'a>,
    pub destination_kinds: &'a [keel_engine_protocol::KvKindSpec],
    pub pages: u32,
    pub bytes: u64,
}

/// Borrow the calibration and optional model without allocation in a routing pass.
#[derive(Clone, Copy)]
pub struct Estimator<'a> {
    config: &'a CostConfig,
    model: Option<&'a dyn CostModel>,
}

impl Estimator<'_> {
    #[inline]
    pub fn prefill_us(self, r: &ReplicaState, tokens: u64, media_units: u64) -> u64 {
        let sharing = if r.role == ReplicaRole::Hybrid {
            r.effective_seqs()
        } else {
            0
        };
        self.prefill_work_us(PrefillWork {
            target: r.into(),
            tokens,
            media_units,
            sharing_streams: sharing,
            context_tokens: 0,
            late_rows: 0,
            draft_rows: 0,
        })
        .saturating_add(
            self.config
                .profile(r)
                .extra_launch_us(tokens, r.capabilities.max_batch_tokens),
        )
    }

    #[inline]
    fn baseline_prefill(self, profile: ComputeProfile, ns: u64, media: u64, sharing: u32) -> u64 {
        let work = ns
            .saturating_add(media.saturating_mul(profile.media_ns_per_unit))
            .div_ceil(1_000);
        if sharing == 0 {
            return work;
        }
        let interference =
            u128::from(work) * u128::from(sharing) * u128::from(self.config.interference_permille)
                / 1_000;
        work.saturating_add(u64::try_from(interference).unwrap_or(u64::MAX))
    }

    /// Cost of a contiguous span of one prompt, including partial, already issued steps.
    pub(crate) fn span_us(
        self,
        r: &ReplicaState,
        prompt: u32,
        remaining: u32,
        rows: u32,
        media_units: u64,
    ) -> u64 {
        let context_tokens = u64::from(prompt.saturating_sub(remaining));
        let late_rows = keel_scheduling::kv::prefill_late_rows(
            context_tokens,
            rows as usize,
            u64::from(prompt),
            keel_scheduling::kv::effective_late_tail(&r.capabilities),
        ) as u64;
        let draft_rows = if late_rows > 0
            && (r
                .capabilities
                .supports_mode(keel_engine_protocol::ExecMode::SpecDraft)
                || r.capabilities
                    .supports_mode(keel_engine_protocol::ExecMode::SpecVerify))
        {
            late_rows
        } else {
            0
        };
        let input = PrefillWork {
            target: r.into(),
            tokens: u64::from(rows),
            context_tokens,
            late_rows,
            draft_rows,
            media_units,
            sharing_streams: if r.role == ReplicaRole::Hybrid {
                r.effective_seqs()
            } else {
                0
            },
        };
        let profile = self.config.profile(r);
        let body = if self.model.is_some() {
            self.prefill_work_us(input)
        } else {
            self.prompt_us(profile, input, profile.span_ns(r, context_tokens, rows))
        };
        // The caller prices the first launch. Only launch setup repeats
        // across chunks, independent of the shape of the row cost curve.
        body.saturating_add(
            profile.extra_launch_us(u64::from(rows), r.capabilities.max_batch_tokens),
        )
    }

    pub fn prefill_work_us(self, input: PrefillWork<'_>) -> u64 {
        if input.tokens == 0 && input.media_units == 0 {
            return 0;
        }
        let profile = self.config.resolve(input.target.key);
        let rows = input.tokens.min(u64::from(u32::MAX)) as u32;
        let ns = profile
            .step_curve(Default::default(), rows)
            .span_ns(input.context_tokens, input.tokens);
        let baseline = self.prompt_us(profile, input, ns);
        self.model
            .map_or(baseline, |model| model.prefill_us(input, baseline))
    }

    fn prompt_us(self, profile: ComputeProfile, input: PrefillWork<'_>, ns: u64) -> u64 {
        let incremental_ns = u64::from(profile.context_setup_ns_per_token)
            .saturating_mul(input.context_tokens)
            .saturating_add(profile.late_ns_per_token.saturating_mul(input.late_rows))
            .saturating_add(profile.draft_ns_per_token.saturating_mul(input.draft_rows));
        self.baseline_prefill(profile, ns, input.media_units, input.sharing_streams)
            .saturating_add(incremental_ns.div_ceil(1_000))
    }

    pub fn decode_step_us(self, input: DecodeWork<'_>) -> u64 {
        let p = self.config.resolve(input.target.key);
        let load = input.load;
        // The live sample already includes the active batch.
        let kv = |tokens: u64| {
            kv_cost_us(
                tokens,
                p.kv_ns_per_token,
                load.effective_spec_width,
                load.accept_rate_permille,
            )
        };
        let live = p
            .active_decode_us(
                load.active,
                load.kv_tokens,
                load.effective_spec_width,
                load.accept_rate_permille,
            )
            .max(u64::from(load.tpot_us));
        let baseline = live
            .saturating_add(u64::from(load.reserved).saturating_mul(p.decode_member_us))
            .saturating_add(kv(load
                .reserved_kv_tokens
                .saturating_add(u64::from(input.prompt_tokens))));
        self.model
            .map_or(baseline, |model| model.decode_step_us(input, baseline))
    }

    pub fn decode_member_us(self, r: &ReplicaState, prompt_tokens: u32) -> u64 {
        let p = self.config.profile(r);
        let baseline = p.decode_member_us.saturating_add(kv_cost_us(
            u64::from(prompt_tokens),
            p.kv_ns_per_token,
            r.load.effective_spec_width,
            r.load.accept_rate_permille,
        ));
        self.model.map_or(baseline, |model| {
            model.decode_member_us(r.into(), prompt_tokens, baseline)
        })
    }

    /// Charge only padding and lost proposal capacity above the live TPOT floor.
    pub(crate) fn width_penalty_us(self, r: &ReplicaState, batch: u32) -> u64 {
        let caps = &r.capabilities;
        let bucket = verify_bucket(caps, batch);
        let (mut wide, mut current) = adaptive_widths(caps, batch, bucket).unwrap_or((0, 0));
        let promoted = caps.scheduling.promoted_width;
        if promoted > 1
            && wide == promoted - 1
            && r.load.effective_spec_width == promoted
            && caps.max_spec_tokens().is_some_and(|k| k >= promoted)
        {
            if current == wide && supports_promotion(caps, batch as usize) {
                current = promoted;
            }
            wide = promoted;
        }
        let physical = if current == 0 {
            graph_bucket(caps, ExecMode::Decode, batch as usize) as u32
        } else if keel_scheduling::speculative::supports_fused(caps, batch as usize) {
            fused_bucket(caps, batch as usize) as u32
        } else {
            bucket
        };
        let padding = physical.saturating_sub(batch);
        if current >= wide && padding == 0 {
            return 0;
        }
        let p = self.config.profile(r);
        let loss = (u128::from(p.decode_step_us) * u128::from(wide.saturating_sub(current)))
            .div_ceil(u128::from(current) + 1)
            + u128::from(padding) * u128::from(p.decode_member_us);
        let floor = p.active_decode_us(
            r.load.active_seqs,
            r.load.active_kv_tokens,
            r.load.effective_spec_width,
            r.load.accept_rate_permille,
        );
        let observed_extra = u64::from(r.load.tpot_us).saturating_sub(floor);
        u64::try_from(loss)
            .unwrap_or(u64::MAX)
            .saturating_sub(observed_extra)
    }

    /// Additional width loss for seats already claimed in this routing pass.
    pub(crate) fn projected_width_us(self, r: &ReplicaState, streams: u32) -> u64 {
        let base = r.effective_seqs();
        if streams <= base {
            return 0;
        }
        self.width_penalty_us(r, streams.saturating_add(1))
            .saturating_sub(self.width_penalty_us(r, base.saturating_add(1)))
    }

    /// Only charge exceptional lack of progress. Completed-stream TPOT
    /// cannot describe a stuck first step, and pending work blocks a new
    /// handoff once, independent of the output horizon.
    pub(crate) fn decode_overrun_us(self, r: &ReplicaState) -> u64 {
        let age = u64::from(r.load.sched.decode_head_elapsed_us);
        if age == 0 {
            return 0;
        }
        let expected = self.config.profile(r).active_decode_us(
            r.load.active_seqs,
            r.load.active_kv_tokens,
            r.load.effective_spec_width,
            r.load.accept_rate_permille,
        );
        age.saturating_sub(expected.saturating_mul(8).max(100_000))
    }

    pub fn decode_us(self, r: &ReplicaState, prompt_tokens: u32, max_new_tokens: u32) -> u64 {
        let step = self.decode_step_us(DecodeWork {
            target: r.into(),
            load: DecodeLoad {
                active: r.load.active_seqs,
                kv_tokens: r.load.active_kv_tokens,
                tpot_us: r.load.tpot_us,
                reserved: r.reserved_seqs,
                reserved_kv_tokens: r.reserved_kv_tokens,
                effective_spec_width: r.load.effective_spec_width,
                accept_rate_permille: r.load.accept_rate_permille,
            },
            prompt_tokens,
        });
        let step =
            step.saturating_add(self.width_penalty_us(r, r.effective_seqs().saturating_add(1)));
        step.saturating_mul(u64::from(
            max_new_tokens
                .saturating_sub(1)
                .min(self.config.output_horizon),
        ))
        .saturating_add(self.decode_overrun_us(r))
    }

    fn transfer_us(self, r: &ReplicaState, pages: u32, kind: Transfer<'_>) -> u64 {
        let local = matches!(kind, Transfer::LocalGather)
            || matches!(kind, Transfer::Handoff(source) if source.node == r.node_id);
        let handoff = matches!(kind, Transfer::Handoff(_));
        let bytes = self.config.transfer_bytes(r, pages, handoff);
        let bandwidth = match kind {
            Transfer::LocalGather if self.config.local_gather_bytes_per_us > 0 => {
                self.config.local_gather_bytes_per_us
            }
            Transfer::Gather if self.config.gather_bytes_per_us > 0 => {
                self.config.gather_bytes_per_us
            }
            _ if local => self.config.local_bytes_per_us,
            _ => self.config.remote_bytes_per_us,
        };
        let setup = if handoff {
            self.config.handoff_us
        } else if pages > 0 {
            self.config.gather_setup_us
        } else {
            0
        };
        let baseline = bytes.div_ceil(bandwidth.max(1)).saturating_add(setup);
        self.model.map_or(baseline, |model| {
            model.transfer_us(
                TransferWork {
                    target: r.into(),
                    destination: r.node_id,
                    destination_kinds: &r.capabilities.kv_kinds,
                    kind,
                    pages,
                    bytes,
                },
                baseline,
            )
        })
    }

    pub(crate) fn local_gather_us(self, r: &ReplicaState, pages: u32) -> u64 {
        self.transfer_us(r, pages, Transfer::LocalGather)
    }

    pub fn gather_us(self, r: &ReplicaState, pages: u32) -> u64 {
        self.transfer_us(r, pages, Transfer::Gather)
    }

    pub fn remote_decode_us(
        self,
        r: &ReplicaState,
        prefill: HandoffSource<'_>,
        prompt_tokens: u32,
        max_new_tokens: u32,
        local_pages: u32,
    ) -> u64 {
        let missing = prompt_tokens
            .div_ceil(r.domain.page_tokens.max(1))
            .saturating_sub(local_pages);
        self.transfer_us(r, missing, Transfer::Handoff(prefill))
            .saturating_add(self.decode_us(r, prompt_tokens, max_new_tokens))
            .saturating_add(self.prefill_us(r, r.effective_queued_tokens(), 0))
    }

    /// Bounded multi-turn KV prefix affinity credit accounting for the transfer
    /// and cache-duplication opportunity cost of cold placement when at least
    /// half of the prompt's pages are already resident on `r`.
    pub fn prefix_affinity_discount_us(
        self,
        r: &ReplicaState,
        prefill: HandoffSource<'_>,
        prompt_tokens: u32,
        max_new_tokens: u32,
        local_pages: u32,
    ) -> u64 {
        const AFFINITY_SEQ_CUSHION: u64 = 4;
        let prompt_pages = prompt_tokens.div_ceil(r.domain.page_tokens.max(1));
        if prompt_pages == 0 || local_pages == 0 || local_pages.saturating_mul(2) < prompt_pages {
            return 0;
        }
        let hit = local_pages.min(prompt_pages);
        let saved_transfer = self.transfer_us(r, hit, Transfer::Handoff(prefill));
        let horizon = u64::from(
            max_new_tokens
                .saturating_sub(1)
                .min(self.config.output_horizon),
        );
        let marginal = self.decode_member_us(r, prompt_tokens);
        let duplication_cushion = marginal
            .saturating_mul(horizon)
            .saturating_mul(AFFINITY_SEQ_CUSHION)
            .saturating_mul(u64::from(hit))
            / u64::from(prompt_pages);
        saved_transfer.saturating_add(duplication_cushion)
    }
}

fn verify_bucket(caps: &keel_engine_protocol::Capabilities, batch: u32) -> u32 {
    graph_bucket(caps, ExecMode::SpecVerify, batch as usize).min(u32::MAX as usize) as u32
}

/// Tier selection uses logical members. The physical row limit includes padding.
fn adaptive_widths(
    caps: &keel_engine_protocol::Capabilities,
    batch: u32,
    bucket: u32,
) -> Option<(u16, u16)> {
    let Some(tiers) = caps.extensions.get("adaptive_spec_widths") else {
        let fixed = u16::try_from(caps.extensions["spec_width"].as_u64()?).ok()?;
        let width = fixed.min(caps.max_spec_tokens().unwrap_or(u16::MAX));
        return Some((width, width));
    };
    let tiers = tiers.as_array()?;
    let mut previous = 0;
    let mut first = 0;
    let mut selected = 0;
    for tier in tiers {
        let [bound, width] = tier.as_array()?.as_slice() else {
            return None;
        };
        let bound = bound.as_u64()?;
        let width = u16::try_from(width.as_u64()?).ok()?;
        if bound <= previous || u32::from(width) >= caps.max_batch_tokens {
            return None;
        }
        if previous == 0 {
            first = width;
        }
        if previous < u64::from(batch) && u64::from(batch) <= bound {
            selected = width;
        }
        previous = bound;
    }
    let effective = |n: u32, width| {
        keel_scheduling::SpecSchedule {
            fixed: 0,
            adaptive: &[(usize::MAX, width)],
        }
        .effective_width(n as usize, caps.max_batch_tokens, caps.max_spec_tokens())
    };
    Some((effective(1, first), effective(bucket, selected)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interference_scales_before_saturating_the_result() {
        let cfg = CostConfig {
            interference_permille: 500,
            ..Default::default()
        };
        let estimate = cfg.estimator(None);
        let work = u64::MAX / 1000;
        assert_eq!(
            estimate.baseline_prefill(Default::default(), work * 1000, 0, 4),
            work * 3
        );
        assert_eq!(
            estimate.baseline_prefill(Default::default(), u64::MAX, 0, u32::MAX),
            u64::MAX
        );
    }

    #[test]
    fn flat_rate_charges_setup_for_every_launch_after_the_first() {
        let profile = ComputeProfile {
            prefill_setup_us: 22_600,
            ..Default::default()
        };
        for (rows, extra) in [(0, 0), (16384, 0), (16385, 1), (32768, 1), (200_000, 12)] {
            assert_eq!(profile.extra_launch_us(rows, 16384), extra * 22_600);
        }
    }

    #[test]
    fn verify_cost_uses_member_buckets_and_padded_row_limits() {
        let mut caps = keel_engine_mock::MockConfig::default().capabilities();
        caps.features.push("masked_padding".into());
        caps.features
            .push(keel_engine_protocol::ADAPTIVE_VERIFY_VW_FEATURE.into());
        caps.extensions =
            serde_json::json!({"adaptive_spec_widths": [[96, 4]], "max_spec_tokens": 5});
        caps.max_batch_tokens = 165;
        assert_eq!(verify_bucket(&caps, 9), 9);
        caps.buckets.push(keel_engine_protocol::StepBucket {
            mode: ExecMode::SpecVerify,
            rows: vec![8, 10, 32, 34, 38, 42, 46, 48, 52],
            contexts: vec![],
        });
        for (batch, bucket) in [
            (8, 8),
            (9, 10),
            (31, 32),
            (33, 34),
            (37, 38),
            (41, 42),
            (45, 46),
            (47, 48),
            (48, 48),
            (49, 52),
        ] {
            assert_eq!(verify_bucket(&caps, batch), bucket);
        }
        assert_eq!(
            adaptive_widths(&caps, 33, verify_bucket(&caps, 33)),
            Some((4, 3))
        );
        caps.buckets.clear();
        caps.buckets.push(keel_engine_protocol::StepBucket {
            mode: keel_engine_protocol::ExecMode::SpecVerify,
            rows: vec![32, 36, 40],
            contexts: vec![],
        });
        assert_eq!(verify_bucket(&caps, 33), 36);
        caps.features.clear();
        assert_eq!(verify_bucket(&caps, 33), 33);
    }

    #[test]
    fn profile_selection_uses_the_most_specific_rule_and_stable_ties() {
        let config: CostConfig = toml::from_str(
            r#"
            [[profiles]]
            tp=16
            profile={ decode_step_us=3100 }
            [[profiles]]
            device="A"
            profile={ decode_step_us=4200 }
            [[profiles]]
            tp=16
            device="A"
            role="Decode"
            profile={ decode_step_us=2300 }
            [[profiles]]
            tp=16
            device="A"
            role="Decode"
            engine="X"
            profile={ decode_step_us=1900 }
            [[profiles]]
            model="other"
            tp=16
            device="A"
            role="Decode"
            engine="X"
            profile={ decode_step_us=1600 }
        "#,
        )
        .unwrap();
        config.validate().unwrap();
        let mut worker = crate::Worker::new(ReplicaId(12), ReplicaRole::Decode, None, 1024);
        worker.parallelism.tp = 16;
        assert_eq!(worker.profile(&config).decode_step_us, 3100);
        worker.device = Some("A".into());
        assert_eq!(worker.profile(&config).decode_step_us, 2300);
        worker.engine = "X".into();
        assert_eq!(worker.profile(&config).decode_step_us, 1900);
        worker.model_id = "other".into();
        assert_eq!(worker.profile(&config).decode_step_us, 1600);
        worker.role = ReplicaRole::Prefill;
        assert_eq!(worker.decode_profile(&config).decode_step_us, 1600);
        assert_eq!(worker.profile(&config).decode_step_us, 3100);
        worker.parallelism.tp = 2;
        assert_eq!(worker.profile(&config).decode_step_us, 4200);
        worker.device = None;
        assert_eq!(worker.profile(&config), config.default);
        assert_eq!(
            toml::from_str::<CostConfig>(&toml::to_string(&config).unwrap()).unwrap(),
            config
        );
    }

    #[test]
    fn reject_ambiguous_or_unusable_cost_rules() {
        for bad in [
            "profiles=[{ profile={} }]",
            "profiles=[{ tp=0, profile={} }]",
            "profiles=[{ device=' ', profile={} }]",
            "profiles=[{ tp=4, profile={prefill_ns_per_token=0} }]",
            "profiles=[{ tp=2, profile={} }, { tp=2, profile={} }]",
        ] {
            assert!(
                toml::from_str::<CostConfig>(bad)
                    .unwrap()
                    .validate()
                    .is_err(),
                "{bad}"
            );
        }
    }
}
