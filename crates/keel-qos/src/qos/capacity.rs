//! Built-in capacity estimates calibrated by context length and speculative width.
use super::{Capacity, CapacityModel, GroupConfig, Worker};
use crate::cost::{ComputeProfile, CostConfig};
use keel_scheduling::SpecSchedule;

#[derive(Default, Clone, Copy, Debug)]
pub struct CalibratedCapacity;

impl CalibratedCapacity {
    pub(super) fn read_schedule(w: &mut Worker, caps: &keel_engine_protocol::Capabilities) {
        w.spec_width = caps
            .extensions
            .get("spec_width")
            .and_then(|v| u16::try_from(v.as_u64()?).ok())
            .unwrap_or(0);
        if let Some(raw) = caps.extensions.get("adaptive_spec_widths") {
            // A malformed schedule cannot safely inherit the maximum K's profile.
            match <Vec<(usize, u16)> as serde::Deserialize>::deserialize(raw) {
                Ok(widths)
                    if !widths.is_empty()
                        && (SpecSchedule {
                            fixed: 0,
                            adaptive: &widths,
                        })
                        .validate(caps.max_batch_tokens)
                        .is_ok()
                        && widths.iter().map(|&(_, k)| k).max() == Some(w.spec_width) =>
                {
                    w.adaptive_spec_widths = widths;
                }
                _ => {
                    w.max_seqs = w.max_seqs.min(1);
                    w.locked = true;
                }
            }
        }
    }
}

impl CapacityModel for CalibratedCapacity {
    fn uses_spec_schedule(&self) -> bool {
        true
    }

    fn estimate(&self, worker: &Worker, group: &GroupConfig, profile: ComputeProfile) -> Capacity {
        group.calibrated(worker, profile)
    }
}

/// Minimum active decode concurrency required before live TPOT headroom can
/// expand granted capacity above a static empirical curve.
const LIVE_HEADROOM_MIN_ACTIVE: u32 = 16;
/// Live TPOT below this percentage of target TPOT enables bounded up-scaling.
const LIVE_HEADROOM_EXPAND_PCT: u64 = 85;
/// Live TPOT at or above this percentage of target TPOT immediately halts expansion.
const LIVE_HEADROOM_HALT_PCT: u64 = 95;
/// Maximum additional decode slots granted in a single expansion step.
const LIVE_HEADROOM_MAX_STEP: u32 = 8;
/// Inverse EMA damping factor (`alpha = 1 / 4`) applied to projected headroom.
const LIVE_HEADROOM_EMA_DIV: u32 = 4;

/// Interpolate between observed points. Never extrapolate beyond the sampled concurrency range.
fn measured_limit(points: &[[u32; 2]], target: u32) -> Option<u32> {
    let [mut n, mut rate] = *points.first()?;
    if rate < target {
        return Some(1);
    }
    for &[next, slower] in &points[1..] {
        if slower < target {
            let extra = u64::from(next.checked_sub(n)?) * u64::from(rate - target)
                / u64::from(rate - slower);
            return n.checked_add(u32::try_from(extra).ok()?);
        }
        (n, rate) = (next, slower);
    }
    Some(n)
}

impl GroupConfig {
    /// Evaluate the built-in calibrated model independently of a live planner.
    pub fn capacity(&self, worker: &Worker, cost: &CostConfig) -> Capacity {
        self.calibrated(worker, worker.decode_profile(cost))
    }

    /// Intersect calibrated concurrency with hardware and the current service-time envelope.
    /// A slow worker can still accept one request so the queue can make progress.
    fn calibrated(&self, worker: &Worker, profile: ComputeProfile) -> Capacity {
        let schedule = SpecSchedule {
            fixed: if worker.adaptive_spec_widths.is_empty() {
                worker.spec_width
            } else {
                0
            },
            adaptive: &worker.adaptive_spec_widths,
        };
        // Every concurrency up to the granted ceiling must be serviceable.
        // A wide low-load tier must not admit through a narrower next tier.
        let mut safe = Capacity::default();
        let mut lower = 0;
        let active = worker.active_decodes.unwrap_or(worker.active);
        for (upper, k) in schedule.intervals(
            worker.max_seqs,
            worker.max_batch_tokens,
            worker.max_spec_tokens,
        ) {
            let cap = self.width_capacity(worker, profile, k, lower < active && active <= upper);
            if safe.normal == lower {
                safe.normal = lower.max(cap.normal.min(upper));
            }
            safe.peak = lower.max(cap.peak.min(upper));
            if safe.peak < upper || upper == worker.max_seqs {
                break;
            }
            lower = upper;
        }
        safe
    }

    fn width_capacity(
        &self,
        worker: &Worker,
        profile: ComputeProfile,
        width: u16,
        observe: bool,
    ) -> Capacity {
        let context = worker.mean_context();
        // A longer context cannot safely inherit an optimistic short-context default.
        let key = worker.target(keel_router::ReplicaRole::Decode).key;
        // The observation belongs only to the interval containing the current batch.
        let live_width = if observe && worker.effective_spec_width > 0 {
            worker.effective_spec_width
        } else {
            width
        };
        let pick_profile = |target_width: u16| {
            self.decode
                .profiles
                .iter()
                .filter(|p| p.spec_width == target_width && p.selector().matches(key))
                .min_by_key(|p| {
                    (
                        std::cmp::Reverse(p.selector().specificity()),
                        p.max_context_tokens < context,
                        p.max_context_tokens.abs_diff(context),
                    )
                })
        };
        let measured = pick_profile(live_width)
            .or_else(|| (live_width != width).then(|| pick_profile(width)).flatten());
        let (normal, peak) = measured
            .map_or((self.decode.preempt_batch, self.decode.queue_batch), |p| {
                (p.preempt_batch, p.queue_batch)
            });
        let ratio_milli = spec_marginal_ratio_milli(
            width,
            if observe {
                worker.effective_spec_width
            } else {
                0
            },
            worker.accept_rate_permille,
        );
        let kv_us = (u128::from(context) * u128::from(profile.kv_ns_per_token)).div_ceil(1_000);
        let marginal = (u128::from(profile.decode_member_us) + kv_us)
            .saturating_mul(u128::from(ratio_milli))
            .div_ceil(1_000)
            .clamp(1, u128::from(u64::MAX)) as u64;
        // Observed TPOT already includes this batch's work. Subtract it before
        // projecting other batch sizes; never extrapolate a cheaper fixed cost.
        let active = worker.active_decodes.unwrap_or(worker.active);
        let measured_base = u64::from(if observe { worker.tpot_us } else { 0 })
            .saturating_sub(marginal.saturating_mul(u64::from(active)));
        let intercept = profile.decode_step_us.max(measured_base);
        let limit = |cap: u32, tps: Option<u32>| {
            let physical = cap.min(worker.physical_limit());
            let Some(rate) = tps else { return physical };
            let target = 1_000_000_u64 / u64::from(rate.max(1));
            if let Some(n) = measured.and_then(|p| measured_limit(&p.curve, rate)) {
                let base_n = physical.min(n);
                let tpot = u64::from(worker.tpot_us);
                // A slow previous burst must not poison an idle worker. Only a live
                // observation can tighten or adaptively expand an empirical envelope.
                if observe && tpot > target {
                    let allowed = target.saturating_sub(measured_base) / marginal;
                    return base_n.min(allowed.clamp(1, u64::from(u32::MAX)) as u32);
                }
                if observe && active >= LIVE_HEADROOM_MIN_ACTIVE && tpot > 0 {
                    let expand_below = target * LIVE_HEADROOM_EXPAND_PCT / 100;
                    let halt_at = target * LIVE_HEADROOM_HALT_PCT / 100;
                    let prev = worker.limits.decode.unwrap_or(0).min(physical);
                    let current = base_n.max(prev);
                    if tpot < halt_at {
                        let headroom_slots = (halt_at.saturating_sub(tpot) / marginal)
                            .min(u64::from(u32::MAX))
                            as u32;
                        let projected = active.saturating_add(headroom_slots).min(physical);
                        if tpot < expand_below {
                            if projected > current {
                                let gap = projected - current;
                                let step = gap
                                    .div_ceil(LIVE_HEADROOM_EMA_DIV)
                                    .clamp(1, LIVE_HEADROOM_MAX_STEP);
                                return current.saturating_add(step).min(projected).min(physical);
                            }
                            return projected.max(base_n);
                        }
                        // Deadband [85%, 95%): hold previously expanded capacity without
                        // oscillating, while trimming stale limits that exceed live headroom.
                        return current.min(projected.max(base_n));
                    }
                    // At [95%, 100%]: halt expansion immediately without dropping below static curve.
                    return current.min(active.max(base_n));
                }
                return base_n;
            }
            let allowed = (target.saturating_sub(intercept) / marginal).max(1);
            physical.min(allowed.min(u64::from(u32::MAX)) as u32)
        };
        let normal = limit(normal, self.decode.target_tps);
        let peak = peak.map_or(normal, |n| limit(n, self.decode.min_tps).max(normal));
        Capacity { normal, peak }
    }
}

/// The reported rate is accepted drafts divided by total drafts, so expected
/// progress is one target token plus K times the rate, including partial accepts.
fn spec_marginal_ratio_milli(
    configured_width: u16,
    live_width: u16,
    accept_rate_permille: u16,
) -> u64 {
    if configured_width == 0 || live_width == 0 {
        return 1_000;
    }
    let k = u64::from(live_width);
    let nominal = u64::from(configured_width);
    let accepted = u64::from(accept_rate_permille.min(1_000));
    let numerator = (k + 1) * (1_000 + nominal * 600);
    let denominator = (nominal + 1) * (1_000 + k * accepted);
    (numerator * 1_000).div_ceil(denominator)
}

#[test]
fn interpolation_rejects_reversed_concurrency_bounds() {
    assert_eq!(measured_limit(&[[32, 100], [16, 80]], 90), None);
    assert_eq!(measured_limit(&[[16, 100], [32, 80]], 90), Some(24));
}

#[test]
fn verify_cost_uses_aggregate_acceptance_and_actual_rows() {
    assert_eq!(spec_marginal_ratio_milli(4, 0, 0), 1000);
    assert_eq!(spec_marginal_ratio_milli(4, 4, 600), 1000);
    assert_eq!(spec_marginal_ratio_milli(4, 4, 0), 3400);
    assert_eq!(spec_marginal_ratio_milli(4, 5, 0), 4080);
    assert_eq!(spec_marginal_ratio_milli(4, 2, 500), 1020);
    assert_eq!(spec_marginal_ratio_milli(u16::MAX, u16::MAX, 600), 1000);
}

#[test]
fn live_headroom_expands_boundedly_with_hysteresis_and_slo_clamp() {
    use super::CapacityProfile;
    use keel_router::{ReplicaId, ReplicaRole};

    let mut cost = CostConfig::default();
    cost.default.decode_step_us = 2_000;
    cost.default.decode_member_us = 100;
    cost.default.kv_ns_per_token = 0;

    let mut group = GroupConfig {
        tier: "standard".into(),
        ..Default::default()
    };
    group.decode.target_tps = Some(100); // target = 10_000 us
    group.decode.min_tps = Some(80);
    group.decode.profiles.push(CapacityProfile {
        tp: 4,
        spec_width: 4,
        max_context_tokens: 131_072,
        preempt_batch: 96,
        queue_batch: Some(128),
        // Static curve crosses 100 TPS at concurrency 48.
        curve: vec![[1, 200], [32, 120], [48, 100], [64, 80]],
        ..Default::default()
    });

    let mut w = Worker::new(ReplicaId(1), ReplicaRole::Decode, None, 128);
    w.parallelism.tp = 4;
    w.spec_width = 4;
    w.adaptive_spec_widths = vec![(96, 4), (128, 3)];

    // 1. Below active=16 threshold: never expands above static curve (48).
    w.active = 12;
    w.active_decodes = Some(12);
    w.tpot_us = 5_000;
    assert_eq!(group.capacity(&w, &cost).normal, 48);

    // 2. active >= 16 and tpot < 85% target (6000 < 8500): EMA-damped bounded step (<= +8).
    w.active = 48;
    w.active_decodes = Some(48);
    w.tpot_us = 6_000;
    let step1 = group.capacity(&w, &cost).normal;
    assert!(
        step1 > 48 && step1 <= 56,
        "expected +1..8 step, got {step1}"
    );

    // 3. Subsequent step continues smoothly from previously granted limit.
    w.limits.decode = Some(step1);
    w.active = step1;
    w.active_decodes = Some(step1);
    w.tpot_us = 7_000;
    let step2 = group.capacity(&w, &cost).normal;
    assert!(
        step2 > step1 && step2 <= step1 + 8,
        "expected bounded step from {step1}, got {step2}"
    );

    // 4. Hysteresis deadband [85%, 95%): holds expanded limit with zero oscillation.
    w.limits.decode = Some(step2);
    w.active = step2;
    w.active_decodes = Some(step2);
    w.tpot_us = 8_800;
    assert_eq!(group.capacity(&w, &cost).normal, step2);

    // 5. At [95%, 100%]: halts expansion immediately and never exceeds active/static floor.
    w.tpot_us = 9_600;
    w.active = step2 - 2;
    w.active_decodes = Some(step2 - 2);
    assert_eq!(group.capacity(&w, &cost).normal, step2 - 2);

    // 6. Above 100% target: SLO clamp immediately tightens below static curve.
    w.active = step2;
    w.active_decodes = Some(step2);
    w.tpot_us = 12_500;
    let clamped = group.capacity(&w, &cost).normal;
    assert!(clamped <= 48, "SLO violation must tighten, got {clamped}");

    // 7. Stale expanded limit above live projected headroom trims cleanly to projected/base floor.
    w.limits.decode = Some(96);
    w.active = 40;
    w.active_decodes = Some(40);
    w.tpot_us = 8_000; // projected = 40 + (9500 - 8000)/100 = 55 < 96
    assert_eq!(group.capacity(&w, &cost).normal, 55);
    w.tpot_us = 8_800; // deadband: projected = 40 + (9500 - 8800)/100 = 47 -> clamped to base_n (48)
    assert_eq!(group.capacity(&w, &cost).normal, 48);

    // 8. Strictly capped by physical_limit.
    w.max_seqs = 52;
    w.limits.decode = Some(48);
    w.active = 48;
    w.active_decodes = Some(48);
    w.tpot_us = 5_000;
    assert!(group.capacity(&w, &cost).normal <= 52);
}
