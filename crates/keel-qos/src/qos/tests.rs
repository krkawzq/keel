use super::*;
use crate::cost::CostConfig;
use keel_router::{
    ReplicaId, ReplicaRole, TierId,
    resource::{AdmissionLimits, ResourceAction, ResourcePlan},
    wire::AdminReplicaRoleReq,
};
use std::time::{Duration, Instant};

fn group(tier: &str, priority: i32) -> GroupConfig {
    GroupConfig {
        tier: tier.into(),
        priority,
        decode: crate::DecodeConfig {
            preempt_batch: 4,
            queue_batch: Some(8),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn config() -> QosConfig {
    QosConfig {
        groups: vec![group("slow", 1), group("fast", 3), group("medium", 2)],
        max_active_prefills: Some(6),
        max_admitted_kv_pages: Some(512),
        rebalance: crate::RebalanceConfig {
            sustain_ms: 0,
            cooldown_ms: 0,
            enabled: true,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn planner(config: QosConfig) -> QosPlanner {
    QosPlanner::new("ds".into(), config, CostConfig::default())
}

fn prefill(id: u32) -> Worker {
    Worker::new(ReplicaId(id), ReplicaRole::Prefill, None, 32)
}

fn decode(id: u32, tier: &str, active: u32) -> Worker {
    let mut w = Worker::new(
        ReplicaId(id),
        ReplicaRole::Decode,
        Some(TierId::new(tier)),
        32,
    );
    w.active = active;
    w
}

fn queue(tier: &str, n: u32) -> Demand {
    Demand {
        tier: TierId::new(tier),
        decode: n,
        ..Default::default()
    }
}

fn limits(plan: &ResourcePlan, id: u32) -> AdmissionLimits {
    plan.actions
        .iter()
        .find_map(|a| match a {
            ResourceAction::SetLimits {
                replica_id, limits, ..
            } if replica_id.0 == id => Some(*limits),
            _ => None,
        })
        .expect("admission budget")
}

fn change(plan: &ResourcePlan) -> Option<AdminReplicaRoleReq> {
    plan.actions.iter().find_map(|a| match a {
        ResourceAction::ChangeRole(cmd) => Some(cmd.clone()),
        _ => None,
    })
}

#[test]
fn reject_ambiguous_groups_invalid_rates_and_profile_keys() {
    let mut cfg = config();
    assert!(cfg.validate().is_ok());
    assert_eq!(cfg.budget("slow").unwrap().id, 1);
    assert_eq!(cfg.budget("fast").unwrap().id, 2);
    assert!(cfg.group("unknown").is_none());
    cfg.groups[0].tier = "fast".into();
    assert!(cfg.validate().is_err());
    cfg.groups[0].tier = "slow".into();
    let mut g = group("slow", 1);
    g.decode.target_tps = Some(30);
    g.decode.min_tps = Some(40);
    cfg.groups[0] = g;
    assert!(cfg.validate().is_err());
    cfg.groups[0].decode.min_tps = Some(20);
    let profile = CapacityProfile {
        curve: vec![],
        tp: 4,
        spec_width: 3,
        max_context_tokens: 512,
        preempt_batch: 3,
        queue_batch: Some(8),
        ..Default::default()
    };
    cfg.groups[0].decode.profiles = vec![profile.clone(), profile];
    assert!(cfg.validate().is_err());
    cfg.groups[0].decode.profiles.pop();
    assert!(cfg.validate().is_ok());
    let encoded = toml::to_string(&cfg).unwrap();
    assert_eq!(toml::from_str::<QosConfig>(&encoded).unwrap(), cfg);
}

#[test]
fn adaptive_capacity_respects_every_interval_including_plain_decode() {
    let mut g = group("slow", 1);
    let profile = |spec_width, preempt_batch, queue_batch| CapacityProfile {
        tp: 4,
        spec_width,
        max_context_tokens: 1024,
        preempt_batch,
        queue_batch: Some(queue_batch),
        curve: vec![],
        ..Default::default()
    };
    g.decode.profiles = vec![profile(4, 12, 16), profile(2, 7, 10), profile(0, 10, 14)];
    let mut w = decode(0, "slow", 0);
    let cost = CostConfig::default();
    w.parallelism.tp = 4;
    w.spec_width = 4;
    w.adaptive_spec_widths = vec![(4, 4), (8, 2)];
    // K=2 cannot admit eight at the normal target. At peak, K=0 is reachable.
    for n in [0, 4, 5, 8, 9] {
        w.active = n;
        assert_eq!(
            g.capacity(&w, &cost),
            Capacity {
                normal: 7,
                peak: 14
            }
        );
    }
    g.decode.profiles[1].preempt_batch = 8;
    assert_eq!(
        g.capacity(&w, &cost),
        Capacity {
            normal: 10,
            peak: 14
        }
    );
    // Neither ceiling can jump over an unserviceable intermediate concurrency.
    g.decode.profiles[1] = profile(2, 2, 3);
    assert_eq!(g.capacity(&w, &cost), Capacity { normal: 4, peak: 4 });
    w.max_seqs = 10;
    w.active_decodes = Some(1);
    assert_eq!(g.capacity(&w, &cost), Capacity { normal: 2, peak: 2 });
}

#[test]
fn tightest_matching_profile_respects_context_speculation_and_tp() {
    let mut g = group("slow", 1);
    let small = CapacityProfile {
        curve: vec![],
        tp: 4,
        spec_width: 3,
        max_context_tokens: 512,
        preempt_batch: 12,
        queue_batch: Some(17),
        ..Default::default()
    };
    let large = CapacityProfile {
        max_context_tokens: 4096,
        preempt_batch: 7,
        ..small.clone()
    };
    g.decode.profiles = vec![large, small];
    let cost = CostConfig::default();
    let mut w = decode(0, "slow", 2);
    w.parallelism.tp = 4;
    w.spec_width = 3;
    w.context_tokens = 1024;
    w.max_seqs = 16;
    assert_eq!(
        g.capacity(&w, &cost),
        Capacity {
            normal: 12,
            peak: 16
        }
    );
    w.context_tokens += 1;
    assert_eq!(g.capacity(&w, &cost).normal, 7);
    w.parallelism.tp = 8;
    assert_eq!(g.capacity(&w, &cost).normal, 4);
    w.parallelism.tp = 4;
    w.spec_width = 2;
    assert_eq!(g.capacity(&w, &cost).normal, 4);
    g.decode.target_tps = Some(100);
    g.decode.min_tps = Some(50);
    w.tpot_us = 10_000;
    assert_eq!(g.capacity(&w, &cost), Capacity { normal: 2, peak: 8 });
    w.tpot_us = 60_000;
    assert_eq!(g.capacity(&w, &cost), Capacity { normal: 1, peak: 1 });
}

#[test]
fn static_limits_apply_even_to_locked_workers_and_shed_only_on_demand() {
    let mut cfg = config();
    cfg.rebalance.enabled = false;
    cfg.groups[1].decode.queue_batch = None;
    let mut fast = decode(0, "fast", 4);
    fast.locked = true;
    let mut hybrid = decode(1, "slow", 6);
    hybrid.max_seqs = 8;
    hybrid.role = ReplicaRole::Hybrid;
    hybrid.active_decodes = Some(4);
    let mut p = planner(cfg);
    let workers = [fast, hybrid, prefill(2)];
    let burst = p.project(
        Instant::now(),
        &workers,
        &[queue("slow", 20), queue("fast", 3)],
    );
    assert!(change(&burst).is_none());
    assert_eq!(limits(&burst, 0).decode, Some(4));
    assert_eq!(
        limits(&burst, 1),
        AdmissionLimits {
            prefill: Some(6),
            prefill_pages: Some(512),
            decode: Some(6)
        }
    );
    assert_eq!(
        limits(&burst, 2),
        AdmissionLimits {
            prefill: Some(6),
            prefill_pages: Some(512),
            decode: None
        }
    );
    let quiet = p.project(Instant::now(), &workers, &[]);
    assert_eq!(limits(&quiet, 1).decode, Some(4));
    assert!(
        planner(QosConfig::default())
            .project(Instant::now(), &workers, &[])
            .actions
            .is_empty()
    );
}

#[test]
fn idle_loan_goes_to_highest_priority_and_prefers_resident_kv() {
    let mut p = planner(config());
    let mut donor = decode(4, "slow", 0);
    donor.affinity_us.insert(TierId::new("fast"), 500);
    donor.generation = 9;
    let workers = [
        prefill(0),
        decode(1, "medium", 4),
        decode(2, "fast", 4),
        decode(3, "slow", 0),
        donor,
    ];
    let peak = p.project(
        Instant::now(),
        &workers,
        &[queue("medium", 5), queue("fast", 1)],
    );
    let loan = change(&peak).unwrap();
    assert_eq!(loan.replica_id, ReplicaId(4));
    assert_eq!(loan.expected_generation, 9);
    assert_eq!(loan.tier, Some(TierId::new("fast")));
    assert!(!loan.restart);
    assert_eq!(limits(&peak, 1).decode, Some(8));
    assert_eq!(
        limits(&peak, 2).decode,
        Some(4),
        "fast holds preempt_batch while preempting a donor replica"
    );
}

#[test]
fn hard_preemption_takes_busy_lower_priority_replica_and_returns_when_load_subsides() {
    let mut p = planner(config());
    let workers = [
        prefill(0),
        decode(1, "fast", 4),
        decode(2, "slow", 3),
        decode(3, "slow", 4),
    ];
    let pressure = p.project(Instant::now(), &workers, &[queue("fast", 4)]);
    let loan = change(&pressure).unwrap();
    assert_eq!(loan.replica_id, ReplicaId(2));
    assert_eq!(loan.tier, Some(TierId::new("fast")));
    // Hard preemption succeeds even when the lower-priority donor tier is itself saturated,
    // while leaving `slow` with its `min_replicas` floor (1 replica) which expands to peak.
    let saturated = p.project(
        Instant::now(),
        &workers,
        &[queue("fast", 4), queue("slow", 2)],
    );
    let preempt = change(&saturated).unwrap();
    assert_eq!(preempt.replica_id, ReplicaId(2));
    assert_eq!(preempt.tier, Some(TierId::new("fast")));

    let mut moved = workers.clone();
    moved[2].tier = loan.tier;
    moved[2].generation += 1;
    moved[2].active = 4;
    moved[3].active = 7;
    let settled = p.project(Instant::now(), &moved, &[]);
    assert_eq!(limits(&settled, 3).decode, Some(7));
    assert!(change(&settled).is_none());
    moved[2].active = 0;
    let returned = change(&p.project(Instant::now(), &moved, &[])).unwrap();
    assert_eq!(returned.replica_id, ReplicaId(2));
    assert_eq!(returned.tier, Some(TierId::new("slow")));

    let inverse = [
        prefill(0),
        decode(1, "slow", 4),
        decode(2, "fast", 3),
        decode(3, "fast", 4),
    ];
    assert!(change(&p.project(Instant::now(), &inverse, &[queue("slow", 1)])).is_none());
}

#[test]
fn last_home_worker_is_recalled_by_waiting_prefill_even_under_pressure() {
    let mut cfg = config();
    cfg.groups[0].borrowing.min_replicas = 0;
    let mut p = planner(cfg);
    let mut workers = [prefill(0), decode(1, "fast", 4), decode(2, "slow", 0)];
    let loan = change(&p.project(Instant::now(), &workers, &[queue("fast", 3)])).unwrap();
    workers[2].tier = loan.tier;
    workers[2].active = 4;
    workers[2].generation += 1;
    let demand = Demand {
        tier: TierId::new("slow"),
        prefill: 1,
        prefill_us: 10_000,
        ..Default::default()
    };
    let recall = change(&p.project(Instant::now(), &workers, &[queue("fast", 1), demand])).unwrap();
    assert_eq!(recall.tier, Some(TierId::new("slow")));
    assert_eq!(recall.replica_id, ReplicaId(2));
}

#[test]
fn avoid_downstream_congestion_preserve_vision_and_capabilities() {
    let mut p = planner(config());
    let incoming = Demand {
        tier: TierId::new("fast"),
        prefill: 8,
        prefill_us: 1_000_000,
        vision: 8,
        ..Default::default()
    };
    let mut workers = [prefill(0), decode(1, "fast", 1), decode(2, "fast", 0)];
    let report = |p: &mut QosPlanner, workers: &[Worker]| {
        p.project(Instant::now(), workers, std::slice::from_ref(&incoming))
    };
    assert!(change(&report(&mut p, &workers)).is_none());
    workers[2].vision = true;
    let add = change(&report(&mut p, &workers)).unwrap();
    assert_eq!(add.role, ReplicaRole::Prefill);
    assert_eq!(add.replica_id, ReplicaId(2));
    workers[2].locked = true;
    assert!(change(&report(&mut p, &workers)).is_none());
    workers[2].locked = false;
    let over = p.project(Instant::now(), &workers, &[incoming, queue("fast", 20)]);
    assert!(change(&over).is_none());
    workers[2].role = ReplicaRole::Prefill;
    workers[2].tier = None;
    let more_d = change(&p.project(Instant::now(), &workers, &[queue("fast", 20)])).unwrap();
    assert_eq!(more_d.replica_id, ReplicaId(0));
    assert_eq!(more_d.role, ReplicaRole::Decode);
    workers[0].can_decode = false;
    assert!(change(&p.project(Instant::now(), &workers, &[queue("fast", 20)])).is_none());
}

#[test]
fn cold_switch_requires_safe_restart_and_stable_pressure() {
    let mut cfg = config();
    cfg.rebalance.sustain_ms = 100;
    cfg.rebalance.cooldown_ms = 200;
    cfg.rebalance.restart_on_pd_change = true;
    let mut workers = [prefill(0), prefill(1), decode(2, "fast", 4)];
    let mut p = planner(cfg);
    let start = Instant::now();
    let at = |ms| start + Duration::from_millis(ms);
    let demand = [queue("fast", 5)];
    assert!(change(&p.project(start, &workers, &demand)).is_none());
    workers[1].can_restart = true;
    assert!(change(&p.project(at(120), &workers, &demand)).is_none());
    assert!(change(&p.project(at(175), &workers, &[])).is_none());
    assert!(change(&p.project(at(200), &workers, &demand)).is_none());
    let swap = change(&p.project(at(300), &workers, &demand)).unwrap();
    assert!(swap.restart);
    assert_eq!(swap.replica_id, ReplicaId(1));
    assert!(change(&p.project(at(350), &workers, &demand)).is_none());
    assert!(change(&p.project(at(490), &workers, &demand)).is_none());
}
#[test]
fn manual_workers_are_never_modified_or_preempted_while_eligible_peers_remain_preemptible() {
    let mut workers = [
        prefill(0),
        decode(1, "fast", 4),
        decode(2, "slow", 2),
        decode(3, "slow", 0),
    ];
    workers[3].manual = true;
    workers[3].limits.decode = Some(0);
    let mut p = planner(config());
    let demand = [queue("fast", 5)];
    // Paused manual worker (limit=0) cannot satisfy slow's min_replicas=1 floor.
    let plan = p.project(Instant::now(), &workers, &demand);
    assert!(change(&plan).is_none());
    assert!(plan.actions.iter().all(|a| !matches!(
        a,
        ResourceAction::SetLimits {
            replica_id: ReplicaId(3),
            ..
        }
    )));
    workers[3].limits.decode = Some(2);
    let loan = change(&p.project(Instant::now(), &workers, &demand)).unwrap();
    assert_eq!(loan.replica_id, ReplicaId(2));
}

#[test]
fn no_moves_for_unrequested_missing_tiers_or_marginal_prefill_pressure() {
    let mut p = planner(config());
    let mut workers = [prefill(0), decode(1, "slow", 0), decode(2, "slow", 0)];
    assert!(
        change(&p.project(
            Instant::now(),
            &workers,
            &[queue("fast", 0), queue("medium", 0)]
        ))
        .is_none()
    );

    let mut cfg = config();
    cfg.rebalance.switch_cost_us = 30_000;
    let mut p = planner(cfg);
    let mut demand = [Demand {
        tier: TierId::new("slow"),
        prefill: 1,
        prefill_us: 120_000,
        ..Default::default()
    }];
    let add = change(&p.project(Instant::now(), &workers, &demand)).unwrap();
    assert_eq!(add.role, ReplicaRole::Prefill);
    workers[1].role = ReplicaRole::Prefill;
    workers[1].tier = None;
    workers[1].generation += 1;
    assert!(change(&p.project(Instant::now(), &workers, &demand)).is_none());
    demand[0].prefill_us = 10_000;
    let returned = change(&p.project(Instant::now(), &workers, &demand)).unwrap();
    assert_eq!(returned.replica_id, ReplicaId(1));
    assert_eq!(returned.tier, Some(TierId::new("slow")));
}

#[test]
fn measured_capacity_interpolates_conservatively_and_discounts_idle_history() {
    let mut cfg = config();
    let fast = &mut cfg.groups[1];
    fast.decode.target_tps = Some(130);
    fast.decode.min_tps = Some(75);
    fast.decode.profiles.push(CapacityProfile {
        tp: 4,
        spec_width: 2,
        max_context_tokens: 8192,
        preempt_batch: 12,
        queue_batch: Some(32),
        curve: vec![[1, 165], [4, 145], [8, 115], [16, 90]],
        ..Default::default()
    });
    let mut w = decode(1, "fast", 0);
    w.tpot_us = 200_000;
    w.parallelism.tp = 4;
    w.spec_width = 2;
    let cap = fast.capacity(&w, &CostConfig::default());
    assert_eq!(
        cap,
        Capacity {
            normal: 6,
            peak: 16
        }
    );
    w.active = 1;
    w.context_tokens = 1_000_000;
    w.tpot_us = 0;
    assert_eq!(fast.capacity(&w, &CostConfig::default()), cap);
    assert!(cfg.validate().is_ok());
    cfg.groups[1].decode.profiles[0].curve.push([24, 93]);
    assert!(cfg.validate().is_err());
}

#[test]
fn proactive_loan_uses_idle_overflow_only_and_requires_sustained_low_water_to_return() {
    let mut cfg = config();
    let fast = &mut cfg.groups[1];
    fast.borrowing.borrow_at_percent = 75;
    fast.borrowing.return_below_percent = 25;
    fast.borrowing.return_hold_ms = 500;
    fast.borrowing.overflow_nodes = vec!["shared".into()];
    fast.borrowing.borrow_from = vec!["slow".into()];
    cfg.validate().unwrap();
    let mut p = planner(cfg);
    let mut workers = [
        prefill(0),
        decode(1, "fast", 3),
        decode(2, "slow", 0),
        decode(3, "slow", 1),
    ];
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    assert!(change(&p.project(t, &workers, &[])).is_none());
    workers[3].node = "shared".into();
    assert!(change(&p.project(t, &workers, &[])).is_none());
    workers[3].active = 0;
    let loan = change(&p.project(t, &workers, &[])).unwrap();
    assert_eq!(loan.replica_id, ReplicaId(3));
    workers[3].tier = loan.tier;
    workers[3].generation += 1;
    workers[1].active = 1;
    assert!(change(&p.project(at(1), &workers, &[])).is_none());
    workers[1].active = 2;
    assert!(change(&p.project(at(600), &workers, &[])).is_none());
    workers[1].active = 1;
    assert!(change(&p.project(at(800), &workers, &[])).is_none());
    assert!(change(&p.project(at(1299), &workers, &[])).is_none());
    let back = change(&p.project(at(1300), &workers, &[])).unwrap();
    assert_eq!(back.tier, Some(TierId::new("slow")));
}

#[test]
fn changing_decode_load_keeps_an_eligible_return_but_a_burst_restarts_the_hold() {
    let mut cfg = config();
    let fast = &mut cfg.groups[1];
    fast.borrowing.borrow_from = vec!["slow".into()];
    fast.borrowing.return_below_percent = 50;
    fast.borrowing.return_hold_ms = 500;
    let mut p = planner(cfg);
    let mut workers = [
        prefill(0),
        decode(1, "fast", 2),
        decode(2, "slow", 1),
        decode(3, "slow", 2),
        decode(4, "slow", 0),
    ];
    for loan in &mut workers[2..=3] {
        loan.tier = Some(TierId::new("fast"));
    }
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    // Removing one leaves eight seats, so five requests keep both loans.
    let busy = p.project(t, &workers, &[]);
    for id in [2, 3] {
        assert_eq!(limits(&busy, id).decode, Some(4));
    }
    workers[1].active = 1;
    assert!(change(&p.project(at(10), &workers, &[])).is_none());
    assert!(change(&p.project(at(500), &workers, &[queue("fast", 1)])).is_none());
    assert!(change(&p.project(at(510), &workers, &[])).is_none());
    workers[2].active = 2;
    workers[3].active = 1;
    let held = p.project(at(1009), &workers, &[]);
    assert!(change(&held).is_none());
    assert_eq!(limits(&held, 2).decode, Some(4));
    let back = change(&p.project(at(1010), &workers, &[])).unwrap();
    assert_eq!(back.replica_id, ReplicaId(2));
    assert_eq!(back.tier, Some(TierId::new("slow")));
    assert!(!back.restart);
    workers[2].tier = back.tier;
    workers[2].generation += 1;
    workers[2].draining_other_tier_decodes = 2;
    p.acknowledge_move(Some(at(1010)));
    assert!(change(&p.project(at(1011), &workers, &[])).is_none());
}

#[test]
fn explicit_return_batch_cannot_trigger_an_immediate_prewarm() {
    let mut cfg = config();
    let fast = &mut cfg.groups[1];
    fast.borrowing.borrow_at_percent = 75;
    fast.borrowing.return_below_percent = 50;
    fast.decode.return_batch = Some(4);
    cfg.validate().unwrap();
    let mut p = planner(cfg);
    let mut workers = [
        prefill(0),
        decode(1, "fast", 3),
        decode(2, "slow", 0),
        decode(3, "slow", 0),
    ];
    let t = Instant::now();
    let take = change(&p.project(t, &workers, &[])).unwrap();
    assert_eq!(take.replica_id, ReplicaId(2));
    workers[2].tier = take.tier;
    workers[2].generation += 1;
    p.acknowledge_move(Some(t));
    assert!(change(&p.project(t, &workers, &[])).is_none());
    workers[1].active = 2;
    let back = change(&p.project(t, &workers, &[])).unwrap();
    workers[2].tier = back.tier;
    workers[2].generation += 1;
    p.acknowledge_move(Some(t));
    assert!(change(&p.project(t, &workers, &[])).is_none());
}

#[test]
fn ordinary_prefill_return_closes_admission_only_while_spare_and_holds_after_drain() {
    let mut cfg = config();
    cfg.groups[1].borrowing.return_below_percent = 50;
    cfg.groups[1].borrowing.return_hold_ms = 500;
    let mut p = planner(cfg);
    let mut workers = [prefill(0), decode(1, "fast", 2), prefill(2)];
    workers[2].role = ReplicaRole::Decode;
    workers[2].tier = Some(TierId::new("fast"));
    workers[2].active = 1;
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    assert_eq!(limits(&p.project(t, &workers, &[]), 2).decode, Some(4));
    workers[1].active = 1;
    let drain = p.project(at(10), &workers, &[]);
    assert!(change(&drain).is_none());
    assert_eq!(limits(&drain, 1).decode, Some(4));
    assert_eq!(limits(&drain, 2).decode, Some(0));
    workers[2].limits = limits(&drain, 2);
    workers[2].active = 0;
    workers[2].active_decodes = Some(1);
    assert!(change(&p.project(at(510), &workers, &[])).is_none());
    assert!(change(&p.project(at(1010), &workers, &[])).is_none());
    workers[2].active_decodes = Some(0);
    assert!(change(&p.project(at(1020), &workers, &[])).is_none());
    let rebound = p.project(at(1400), &workers, &[queue("fast", 2)]);
    assert!(change(&rebound).is_none());
    assert_eq!(limits(&rebound, 2).decode, Some(4));
    workers[2].limits = limits(&rebound, 2);
    let held = p.project(at(1410), &workers, &[]);
    assert_eq!(limits(&held, 2).decode, Some(0));
    assert!(change(&p.project(at(1909), &workers, &[])).is_none());
    let back = change(&p.project(at(1910), &workers, &[])).unwrap();
    assert_eq!(back.replica_id, ReplicaId(2));
    assert_eq!(back.role, ReplicaRole::Prefill);
}

#[test]
fn busy_prefill_loan_does_not_block_an_in_place_tier_return() {
    let mut cfg = config();
    cfg.groups[1].borrowing.return_hold_ms = 500;
    let mut p = planner(cfg);
    let mut workers = [
        prefill(0),
        decode(1, "fast", 1),
        prefill(2),
        decode(3, "slow", 1),
        decode(4, "slow", 0),
    ];
    workers[2].role = ReplicaRole::Decode;
    workers[2].tier = Some(TierId::new("fast"));
    workers[2].active = 1;
    workers[3].tier = Some(TierId::new("fast"));
    let t = Instant::now();
    let start = p.project(t, &workers, &[]);
    assert!(change(&start).is_none());
    assert_eq!(limits(&start, 2).decode, Some(4));
    let back = change(&p.project(t + Duration::from_millis(500), &workers, &[])).unwrap();
    assert_eq!(back.replica_id, ReplicaId(3));
    assert_eq!(back.tier, Some(TierId::new("slow")));
}

#[test]
fn guard_only_relaxes_the_configured_concurrency_after_waiting() {
    let mut cfg = config();
    cfg.rebalance.sustain_ms = 5000;
    cfg.groups[1].decode.degrade_after_ms = 1500;
    let mut p = planner(cfg);
    let workers = [
        prefill(0),
        decode(1, "fast", 4),
        decode(2, "slow", 0),
        decode(3, "slow", 0),
    ];
    let start = Instant::now();
    let report = |p: &mut QosPlanner, age| {
        p.project(
            start + Duration::from_millis(age),
            &workers,
            &[Demand {
                oldest_wait_ms: age,
                ..queue("fast", 20)
            }],
        )
    };
    assert_eq!(limits(&report(&mut p, 1499), 1).decode, Some(4));
    let peak = report(&mut p, 1500);
    assert!(change(&peak).is_none());
    assert_eq!(limits(&peak, 1).decode, Some(8));
}

#[test]
fn recall_of_only_home_decoder_bypasses_regular_cooldown() {
    let mut cfg = config();
    cfg.rebalance.cooldown_ms = 30000;
    cfg.groups[0].borrowing.min_replicas = 0;
    let mut p = planner(cfg);
    let mut workers = [prefill(0), decode(1, "fast", 4), decode(2, "slow", 0)];
    let t = Instant::now();
    let loan = change(&p.project(t, &workers, &[queue("fast", 4)])).unwrap();
    workers[2].tier = loan.tier;
    workers[2].generation += 1;
    let recall = change(&p.project(
        t + Duration::from_millis(200),
        &workers,
        &[queue("slow", 1)],
    ))
    .unwrap();
    assert_eq!(recall.tier, Some(TierId::new("slow")));
}

#[test]
fn invalid_curve_guard_and_overflow_mapping_are_rejected() {
    let mut cfg = config();
    cfg.groups[1].borrowing.borrow_from = vec!["no-pool".into()];
    assert!(cfg.validate().is_err());
    cfg.groups[1].borrowing.borrow_from = vec!["fast".into()];
    assert!(cfg.validate().is_err());
    cfg.groups[1].borrowing.borrow_from = vec!["slow".into()];
    cfg.groups[1].borrowing.borrow_at_percent = 80;
    assert!(cfg.validate().is_err());
    cfg.groups[1].borrowing.return_below_percent = 50;
    cfg.groups[1].max_queue_wait_ms = Some(1000);
    cfg.groups[1].decode.degrade_after_ms = 1000;
    assert!(cfg.validate().is_err());
    cfg.groups[1].decode.degrade_after_ms = 500;
    assert!(cfg.validate().is_ok());
}

#[test]
fn one_waiter_can_open_only_one_extra_slot_across_the_pool() {
    let mut p = planner(config());
    let mut workers = [
        decode(3, "fast", 4),
        decode(1, "fast", 4),
        decode(2, "fast", 4),
    ];
    let now = Instant::now();
    for n in 0..=14 {
        let plan = p.project(now, &workers, &[queue("fast", n)]);
        let grants = [1, 2, 3].map(|id| limits(&plan, id).decode.unwrap());
        assert_eq!(grants.iter().sum::<u32>(), 12 + n.min(12));
        assert!(grants.iter().all(|x| x.abs_diff(grants[0]) <= 1));
        workers.reverse();
        let other = p.project(now, &workers, &[queue("fast", n)]);
        assert_eq!(
            grants,
            [1, 2, 3].map(|id| limits(&other, id).decode.unwrap())
        );
    }
}

#[test]
fn excess_on_one_worker_does_not_reopen_slots_elsewhere_during_grace() {
    let mut cfg = config();
    cfg.groups[1].decode.degrade_after_ms = 1000;
    let mut p = planner(cfg);
    let workers = [decode(1, "fast", 7), decode(2, "fast", 4)];
    let plan = p.project(Instant::now(), &workers, &[queue("fast", 20)]);
    assert_eq!(limits(&plan, 1).decode, Some(7));
    assert_eq!(limits(&plan, 2).decode, Some(4));
}

#[test]
fn higher_priority_preemption_is_not_blocked_by_lower_tier_degrade_grace() {
    let mut cfg = config();
    cfg.groups[0].decode.degrade_after_ms = 500;
    let mut p = planner(cfg);
    let workers = [
        decode(1, "fast", 4),
        decode(2, "slow", 4),
        decode(3, "slow", 0),
    ];
    let now = Instant::now();
    let pressure = [queue("fast", 10), queue("slow", 2)];
    let loan = change(&p.project(now, &workers, &pressure)).unwrap();
    assert_eq!(loan.replica_id, ReplicaId(3));
    assert_eq!(loan.tier, Some(TierId::new("fast")));
}

#[test]
fn decoder_in_use_by_remote_prefill_is_not_spare_even_without_a_waiter() {
    let mut cfg = config();
    cfg.groups[0].borrowing.min_replicas = 0;
    let mut p = planner(cfg);
    let workers = [prefill(0), decode(1, "fast", 4), decode(2, "slow", 0)];
    let incoming = Demand {
        tier: TierId::new("slow"),
        unbound_prefills: 1,
        ..Default::default()
    };
    assert!(change(&p.project(Instant::now(), &workers, &[queue("fast", 3), incoming])).is_none());
}

#[test]
fn only_work_with_downstream_capacity_triggers_prefill_expansion() {
    let mut cfg = config();
    cfg.groups[1].borrowing.allow_borrow = false;
    let mut p = planner(cfg);
    let workers = [
        prefill(0),
        decode(1, "fast", 4),
        decode(2, "slow", 1),
        decode(3, "slow", 0),
    ];
    let mut requests = [
        Demand {
            prefill: 30,
            prefill_us: 2_000_000,
            ..queue("fast", 20)
        },
        Demand {
            prefill: 1,
            prefill_us: 500,
            ..queue("slow", 0)
        },
    ];
    assert!(change(&p.project(Instant::now(), &workers, &requests)).is_none());
    requests[1].prefill_us = 200_000;
    let cmd = change(&p.project(Instant::now(), &workers, &requests)).unwrap();
    assert_eq!(
        (cmd.replica_id, cmd.role),
        (ReplicaId(3), ReplicaRole::Prefill)
    );
}

#[test]
fn paused_replicas_cannot_satisfy_the_prefill_or_decode_minimum() {
    let mut p = planner(config());
    let mut workers = [
        prefill(0),
        prefill(1),
        decode(2, "fast", 4),
        decode(3, "slow", 0),
        decode(4, "slow", 0),
    ];
    workers[1].manual = true;
    workers[1].limits.prefill = Some(0);
    workers[4].manual = true;
    workers[4].limits.decode = Some(0);
    let demand = [queue("fast", 5)];
    assert!(change(&p.project(Instant::now(), &workers, &demand)).is_none());
    workers[4].limits.decode = Some(1);
    assert_eq!(
        change(&p.project(Instant::now(), &workers, &demand))
            .unwrap()
            .replica_id,
        ReplicaId(3)
    );
}

#[test]
fn blocked_upstream_work_can_use_degraded_slots_after_the_grace_period() {
    let mut cfg = config();
    cfg.groups[1].decode.degrade_after_ms = 200;
    let mut p = planner(cfg);
    let workers = [decode(0, "fast", 4), decode(1, "fast", 4)];
    let mut demand = [Demand {
        prefill: 3,
        oldest_wait_ms: 199,
        ..queue("fast", 0)
    }];
    for expected in [8, 11] {
        let plan = p.project(Instant::now(), &workers, &demand);
        assert_eq!(
            limits(&plan, 0).decode.unwrap() + limits(&plan, 1).decode.unwrap(),
            expected
        );
        demand[0].oldest_wait_ms += 1;
    }
}

#[test]
fn flexible_high_priority_claim_leaves_the_only_local_donor_for_another_tier() {
    let mut cfg = config();
    cfg.groups[2].borrowing.overflow_nodes = vec!["special".into()];
    let mut p = planner(cfg);
    let mut workers = [
        prefill(0),
        decode(1, "fast", 4),
        decode(2, "medium", 4),
        decode(3, "slow", 0),
        decode(4, "slow", 0),
        decode(5, "slow", 0),
    ];
    workers[3].node = "special".into();
    workers[5].locked = true;
    let demand = [queue("fast", 1), queue("medium", 1)];
    let first = change(&p.project(Instant::now(), &workers, &demand)).unwrap();
    assert_eq!(
        (first.replica_id, first.tier.clone()),
        (ReplicaId(4), Some(TierId::new("fast")))
    );
    workers[4].tier = first.tier;
    workers[4].generation += 1;
    let second = change(&p.project(Instant::now(), &workers, &demand)).unwrap();
    assert_eq!(
        (second.replica_id, second.tier),
        (ReplicaId(3), Some(TierId::new("medium")))
    );
}

#[test]
fn loan_ceiling_allows_recall_but_limits_repeated_borrowing() {
    let mut cfg = config();
    cfg.groups[1].borrowing.max_borrowed_replicas = Some(1);
    let mut p = planner(cfg);
    let mut workers = [
        prefill(0),
        decode(1, "fast", 4),
        decode(2, "slow", 0),
        decode(3, "slow", 0),
        decode(4, "slow", 0),
    ];
    let demand = [queue("fast", 15)];
    let first = change(&p.project(Instant::now(), &workers, &demand)).unwrap();
    workers[2].tier = first.tier;
    assert!(change(&p.project(Instant::now(), &workers, &demand)).is_none());
    workers[3].home_tier = Some(TierId::new("fast"));
    let recall = change(&p.project(Instant::now(), &workers, &demand)).unwrap();
    assert_eq!(recall.replica_id, ReplicaId(3));
}

#[test]
fn capacity_observes_effective_verification_rows_and_backend_width() {
    let mut g = group("fast", 0);
    let profile = |spec_width, preempt_batch| CapacityProfile {
        tp: 1,
        spec_width,
        max_context_tokens: 4096,
        preempt_batch,
        queue_batch: None,
        curve: Vec::new(),
        ..Default::default()
    };
    g.decode.profiles = vec![profile(4, 256), profile(3, 192), profile(2, 16)];
    let mut w = Worker::new(ReplicaId(0), ReplicaRole::Decode, None, 256);
    w.spec_width = 4;
    w.adaptive_spec_widths = vec![(256, 4)];
    w.max_batch_tokens = 1024;
    let cost = CostConfig::default();
    // Five verification rows no longer fit at 205. The K=3 profile
    // cannot cover that interval, so the largest contiguous grant is 204.
    assert_eq!(g.capacity(&w, &cost).normal, 204);
    w.max_spec_tokens = Some(3);
    assert_eq!(g.capacity(&w, &cost).normal, 192);
    w.max_spec_tokens = Some(2);
    assert_eq!(g.capacity(&w, &cost).normal, 16);
    w.adaptive_spec_widths.clear();
    assert_eq!(g.capacity(&w, &cost).normal, 16);
}

#[test]
fn switch_gain_pays_for_drain_restart_and_lost_locality_but_never_blocks_recovery() {
    let mut cfg = config();
    cfg.rebalance.restart_on_pd_change = true;
    let mut p = planner(cfg);
    let t = Instant::now();
    let demand = [queue("fast", 1)];
    let mut workers = [prefill(0), prefill(1), decode(2, "fast", 4)];
    workers[1].can_restart = true;
    workers[1].restart_cost_us = 100_000;
    assert!(change(&p.project(t, &workers, &demand)).is_none());
    workers[1].restart_cost_us = 0;
    workers[1].queued_tokens = 8192;
    assert!(change(&p.project(t, &workers, &demand)).is_none());
    workers[1].queued_tokens = 0;
    assert_eq!(
        change(&p.project(t, &workers, &demand)).unwrap().replica_id,
        ReplicaId(1)
    );
    workers[1].restart_cost_us = u64::MAX;
    assert_eq!(
        change(&p.project(t, &workers[..2], &demand))
            .unwrap()
            .replica_id,
        ReplicaId(1)
    );
    let mut workers = [
        prefill(0),
        decode(1, "fast", 4),
        decode(2, "slow", 0),
        decode(3, "slow", 0),
    ];
    // For in-place Decode -> Decode preemption, lower-priority prefix locality
    // breaks ties rather than vetoing higher-priority preemption.
    workers[2].affinity_us.insert(TierId::new("slow"), 90_000);
    assert_eq!(
        change(&p.project(t, &workers, &demand)).unwrap().replica_id,
        ReplicaId(3)
    );
    workers[3].locked = true;
    assert_eq!(
        change(&p.project(t, &workers, &demand)).unwrap().replica_id,
        ReplicaId(2)
    );
}

#[test]
fn custom_capacity_obeys_physical_hybrid_limits_and_manual_overrides() {
    use crate::cost::ComputeProfile;
    let p =
        planner(config()).with_capacity_model(|_: &Worker, _: &GroupConfig, _: ComputeProfile| {
            Capacity {
                normal: 12,
                peak: 0,
            }
        });
    let mut worker = decode(1, "fast", 6);
    worker.role = ReplicaRole::Hybrid;
    worker.active_decodes = Some(2);
    worker.max_seqs = 10;
    let fast = group("fast", 1);
    assert_eq!(p.capacity(&worker, &fast), Capacity { normal: 6, peak: 6 });
    worker.manual = true;
    worker.limits.decode = Some(3);
    assert_eq!(p.capacity(&worker, &fast), Capacity { normal: 3, peak: 3 });
    worker.can_decode = false;
    assert_eq!(p.capacity(&worker, &fast), Capacity::default());
}

#[test]
fn move_priority_can_select_or_refuse_only_eligible_donors() {
    let mut workers = [
        prefill(0),
        decode(1, "fast", 4),
        decode(2, "slow", 0),
        decode(3, "slow", 0),
    ];
    let demand = [queue("fast", 2)];
    let mut p =
        planner(config()).with_rebalance_policy(|c: MoveCandidate<'_>| Some(c.worker.id.0 as i32));
    let at = Instant::now();
    assert_eq!(
        change(&p.project(at, &workers, &demand))
            .unwrap()
            .replica_id,
        ReplicaId(3)
    );
    workers[3].locked = true;
    assert_eq!(
        change(&p.project(at, &workers, &demand))
            .unwrap()
            .replica_id,
        ReplicaId(2)
    );
    let mut veto = planner(config()).with_rebalance_policy(|_: MoveCandidate<'_>| None);
    assert!(change(&veto.project(at, &workers, &demand)).is_none());
}

#[test]
fn independent_settings_drive_queue_worker_and_planner() {
    use crate::QosPolicy;
    let cfg: QosConfig = toml::from_str(
        r#"
        selection.decode_window = 2
        rebalance.enabled = true
        [[groups]]
        tier = "text"
        priority = 2
        prefill.share = 5
        decode.preempt_batch = 7
        borrowing.allow_lend = false
        [[groups]]
        tier = "other"
        priority = 1
    "#,
    )
    .unwrap();
    cfg.validate().unwrap();
    let first = &cfg.groups[0];
    let second = &cfg.groups[1];
    let old = Duration::from_millis(40);
    let new = Duration::from_millis(10);
    assert!(first.prefill_rank(4096, old, 25_000_000) < first.prefill_rank(8, new, 25_000_000));
    assert!(
        second.prefill_rank(40_000_000, old, 25_000_000) > second.prefill_rank(8, new, 25_000_000)
    );
    assert_eq!(cfg.budget("text").unwrap().share, 5);
    assert_eq!(cfg.budget("other").unwrap().share, 1);
    assert_eq!(
        first
            .capacity(&decode(1, "text", 0), &CostConfig::default())
            .normal,
        7
    );
    assert!(second.borrowing.allow_lend);
    assert!(!first.borrowing.allow_lend);
    assert_eq!(
        toml::from_str::<QosConfig>(&toml::to_string(&cfg).unwrap()).unwrap(),
        cfg
    );
    let mut invalid = cfg;
    invalid.selection.decode_window = 0;
    assert!(QosPolicy::default().with_qos(invalid).is_err());
}

#[test]
fn strict_priority_order_batch_thresholds_and_preempt_order_validation() {
    let cfg = QosConfig {
        groups: vec![
            GroupConfig {
                tier: "priority".into(),
                priority: 30,
                decode: crate::DecodeConfig {
                    preempt_batch: 32,
                    queue_batch: Some(64),
                    return_batch: Some(24),
                    ..Default::default()
                },
                borrowing: crate::BorrowingConfig {
                    preempt_order: vec![
                        "standard:1".into(),
                        "node-w1:1".into(),
                        "node-w2:d1".into(),
                        "replica:7".into(),
                        "fast".into(),
                    ],
                    ..Default::default()
                },
                ..Default::default()
            },
            GroupConfig {
                tier: "fast".into(),
                priority: 20,
                decode: crate::DecodeConfig {
                    preempt_batch: 64,
                    queue_batch: Some(128),
                    ..Default::default()
                },
                borrowing: crate::BorrowingConfig {
                    preempt_order: vec!["standard".into()],
                    return_below_percent: 75,
                    ..Default::default()
                },
                ..Default::default()
            },
            GroupConfig {
                tier: "standard".into(),
                priority: 10,
                decode: crate::DecodeConfig {
                    preempt_batch: 128,
                    queue_batch: Some(512),
                    ..Default::default()
                },
                ..Default::default()
            },
        ],
        rebalance: crate::RebalanceConfig {
            enabled: true,
            ..Default::default()
        },
        ..Default::default()
    };
    cfg.validate().unwrap();
    let roundtrip: QosConfig = toml::from_str(&toml::to_string(&cfg).unwrap()).unwrap();
    assert_eq!(roundtrip, cfg);

    // Duplicate priority must be rejected (strict total order).
    let mut dup_prio = cfg.clone();
    dup_prio.groups[1].priority = 30;
    assert!(dup_prio.validate().is_err());

    // Invalid batch thresholds: zero or queue_batch < preempt_batch or return_batch > preempt_batch.
    let mut bad_batch = cfg.clone();
    bad_batch.groups[1].decode.queue_batch = Some(32);
    assert!(bad_batch.validate().is_err());
    bad_batch.groups[1].decode.queue_batch = Some(128);
    bad_batch.groups[1].decode.preempt_batch = 0;
    assert!(bad_batch.validate().is_err());
    bad_batch.groups[1].decode.preempt_batch = 64;
    bad_batch.groups[1].decode.return_batch = Some(65);
    assert!(bad_batch.validate().is_err());

    // preempt_order cannot target self, unknown tier, or equal/higher priority tier.
    let mut bad_order = cfg.clone();
    bad_order.groups[1].borrowing.preempt_order = vec!["fast".into()];
    assert!(bad_order.validate().is_err());
    bad_order.groups[1].borrowing.preempt_order = vec!["priority".into()];
    assert!(bad_order.validate().is_err());
    bad_order.groups[1].borrowing.preempt_order = vec!["priority:0".into()];
    assert!(bad_order.validate().is_err());
    bad_order.groups[1].borrowing.preempt_order = vec!["ghost".into()];
    assert!(bad_order.validate().is_err());
    bad_order.groups[1].borrowing.preempt_order = vec!["standard".into(), "standard".into()];
    assert!(bad_order.validate().is_err());
}

#[test]
fn three_tier_hard_and_cascading_preemption_expansion_and_reverse_return() {
    let cfg = QosConfig {
        groups: vec![
            GroupConfig {
                tier: "priority".into(),
                priority: 30,
                decode: crate::DecodeConfig {
                    preempt_batch: 32,
                    queue_batch: Some(64),
                    ..Default::default()
                },
                borrowing: crate::BorrowingConfig {
                    min_replicas: 1,
                    preempt_order: vec!["standard:1".into(), "standard:2".into(), "fast:1".into()],
                    return_below_percent: 75,
                    return_hold_ms: 500,
                    ..Default::default()
                },
                ..Default::default()
            },
            GroupConfig {
                tier: "fast".into(),
                priority: 20,
                decode: crate::DecodeConfig {
                    preempt_batch: 64,
                    queue_batch: Some(128),
                    ..Default::default()
                },
                borrowing: crate::BorrowingConfig {
                    min_replicas: 1,
                    preempt_order: vec!["standard:1".into(), "standard:2".into()],
                    return_below_percent: 75,
                    return_hold_ms: 500,
                    ..Default::default()
                },
                ..Default::default()
            },
            GroupConfig {
                tier: "standard".into(),
                priority: 10,
                decode: crate::DecodeConfig {
                    preempt_batch: 128,
                    queue_batch: Some(512),
                    ..Default::default()
                },
                borrowing: crate::BorrowingConfig {
                    min_replicas: 1,
                    ..Default::default()
                },
                ..Default::default()
            },
        ],
        rebalance: crate::RebalanceConfig {
            enabled: true,
            pd_balance: false,
            sustain_ms: 0,
            cooldown_ms: 0,
            ..Default::default()
        },
        ..Default::default()
    };
    cfg.validate().unwrap();
    let mut p = planner(cfg);
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let make = |id: u32, tier: &str, active: u32| {
        let mut w = Worker::new(
            ReplicaId(id),
            ReplicaRole::Decode,
            Some(TierId::new(tier)),
            512,
        );
        w.active = active;
        w
    };
    // Topology: 1 priority (id 1), 2 fast (ids 2, 3), 3 standard (ids 4, 5, 6 -> slots 0, 1, 2).
    let mut workers = vec![
        make(1, "priority", 0),
        make(2, "fast", 64),
        make(3, "fast", 64),
        make(4, "standard", 200),
        make(5, "standard", 200),
        make(6, "standard", 200),
    ];

    // 1. fast exceeds 2 * 64 = 128 -> hard-preempts saturated standard:1 (ReplicaId 5) first!
    let plan1 = p.project(t, &workers, &[queue("fast", 20), queue("standard", 300)]);
    let m1 = change(&plan1).expect("fast preempts saturated standard:1");
    assert_eq!(m1.replica_id, ReplicaId(5));
    assert_eq!(m1.tier, Some(TierId::new("fast")));
    assert!(!m1.restart);
    // While fast can still preempt, fast holds preempt_batch (64), while standard expands toward 512.
    assert_eq!(limits(&plan1, 2).decode, Some(64));
    assert_eq!(limits(&plan1, 3).decode, Some(64));
    workers[4].tier = Some(TierId::new("fast"));
    workers[4].generation += 1;
    workers[4].active = 64;

    // 2. Above 32 requests, the priority tier (30) can preempt standard:1
    //    even while the fast tier (20) holds that replica.
    workers[0].active = 32;
    let plan2 = p.project(
        at(10),
        &workers,
        &[queue("priority", 10), queue("fast", 10)],
    );
    let m2 = change(&plan2).expect("priority cascades preemption onto fast-borrowed standard:1");
    assert_eq!(m2.replica_id, ReplicaId(5));
    assert_eq!(m2.tier, Some(TierId::new("priority")));
    workers[4].tier = Some(TierId::new("priority"));
    workers[4].generation += 1;
    workers[4].active = 32;

    // 3. fast now preempts its next candidate standard:2 (ReplicaId 6).
    let plan3 = p.project(
        at(20),
        &workers,
        &[queue("fast", 10), queue("standard", 400)],
    );
    let m3 = change(&plan3).expect("fast preempts standard:2");
    assert_eq!(m3.replica_id, ReplicaId(6));
    assert_eq!(m3.tier, Some(TierId::new("fast")));
    workers[5].tier = Some(TierId::new("fast"));
    workers[5].generation += 1;
    workers[5].active = 64;

    // 4. fast hits its preemption ceiling (standard:1 is owned by priority > fast, standard:2 is owned
    //    by fast, standard:0 is protected by omission) -> uniformly expands all 3 fast replicas
    //    from preempt_batch (64) toward queue_batch (128), and standard:0 expands up to 512!
    let plan4 = p.project(
        at(30),
        &workers,
        &[queue("fast", 90), queue("standard", 600)],
    );
    assert!(
        change(&plan4).is_none(),
        "no more preemptible replicas for fast"
    );
    // 3 fast replicas at 64 + 90 waiting => uniform +30 each => 94 each!
    assert_eq!(limits(&plan4, 2).decode, Some(94));
    assert_eq!(limits(&plan4, 3).decode, Some(94));
    assert_eq!(limits(&plan4, 6).decode, Some(94));
    // standard:0 expands to queue_batch = 512 (never exceeds 512; excess queues).
    assert_eq!(limits(&plan4, 4).decode, Some(512));

    // Beyond N * queue_batch (3 * 128 = 384), fast caps at 128 and queues excess!
    let plan4_cap = p.project(at(35), &workers, &[queue("fast", 500)]);
    assert_eq!(limits(&plan4_cap, 2).decode, Some(128));
    assert_eq!(limits(&plan4_cap, 3).decode, Some(128));
    assert_eq!(limits(&plan4_cap, 6).decode, Some(128));

    // 5. priority load subsides below (2 - 1) * (75% of 32) = 24 while fast STILL needs capacity:
    //    after return_hold_ms (500ms), priority hands standard:1 DIRECTLY to fast (no ping-pong)!
    workers[0].active = 10;
    workers[4].active = 10; // total priority = 20 <= 24 (even while standard:1 still has active=10!)
    assert!(change(&p.project(at(100), &workers, &[queue("fast", 50)])).is_none());
    assert!(change(&p.project(at(599), &workers, &[queue("fast", 50)])).is_none());
    let handover = change(&p.project(at(600), &workers, &[queue("fast", 50)]))
        .expect("priority hands standard:1 directly to needy fast");
    assert_eq!(handover.replica_id, ReplicaId(5));
    assert_eq!(handover.tier, Some(TierId::new("fast")));
    workers[4].tier = Some(TierId::new("fast"));
    workers[4].generation += 1;

    // 6. fast now holds BOTH standard:1 (rank 0) and standard:2 (rank 1) (total N=4 replicas).
    //    Load drops to 120 <= (4 - 1) * 48 = 144 -> must return in REVERSE preempt_order:
    //    standard:2 (ReplicaId 6, rank 1) FIRST, even while active > 0!
    workers[1].active = 30;
    workers[2].active = 30;
    workers[4].active = 30;
    workers[5].active = 30;
    assert!(change(&p.project(at(1_000), &workers, &[])).is_none());
    assert!(change(&p.project(at(1_499), &workers, &[])).is_none());
    let ret1 = change(&p.project(at(1_500), &workers, &[]))
        .expect("fast returns standard:2 first in reverse preempt_order");
    assert_eq!(ret1.replica_id, ReplicaId(6));
    assert_eq!(ret1.tier, Some(TierId::new("standard")));
    workers[5].tier = Some(TierId::new("standard"));
    workers[5].generation += 1;

    // Load drops further to 90 <= (3 - 1) * 48 = 96 -> now returns standard:1 (ReplicaId 5)!
    workers[1].active = 30;
    workers[2].active = 30;
    workers[4].active = 30;
    assert!(change(&p.project(at(2_000), &workers, &[])).is_none());
    let ret2 = change(&p.project(at(2_500), &workers, &[]))
        .expect("fast returns standard:1 after standard:2");
    assert_eq!(ret2.replica_id, ReplicaId(5));
    assert_eq!(ret2.tier, Some(TierId::new("standard")));
}

#[test]
fn explicit_slot_preempt_order_protects_omitted_replicas_and_matches_node_slots() {
    let cfg = QosConfig {
        groups: vec![
            GroupConfig {
                tier: "fast".into(),
                priority: 20,
                decode: crate::DecodeConfig {
                    preempt_batch: 4,
                    queue_batch: Some(8),
                    ..Default::default()
                },
                borrowing: crate::BorrowingConfig {
                    preempt_order: vec!["node-w1:1".into()],
                    ..Default::default()
                },
                ..Default::default()
            },
            GroupConfig {
                tier: "standard".into(),
                priority: 10,
                decode: crate::DecodeConfig {
                    preempt_batch: 8,
                    queue_batch: Some(16),
                    ..Default::default()
                },
                borrowing: crate::BorrowingConfig {
                    min_replicas: 2,
                    ..Default::default()
                },
                ..Default::default()
            },
        ],
        rebalance: crate::RebalanceConfig {
            enabled: true,
            pd_balance: false,
            sustain_ms: 0,
            cooldown_ms: 0,
            ..Default::default()
        },
        ..Default::default()
    };
    cfg.validate().unwrap();
    let mut w_fast = decode(1, "fast", 4);
    w_fast.node = "node-w0".into();
    w_fast.ep_name = "d0".into();
    let mut w_std0 = decode(2, "standard", 0);
    w_std0.node = "node-w1".into();
    w_std0.ep_name = "d0".into();
    let mut w_std1 = decode(3, "standard", 6);
    w_std1.node = "node-w1".into();
    w_std1.ep_name = "d1".into();
    let mut workers = [w_fast, w_std0, w_std1];

    let blocked = planner(cfg.clone()).project(Instant::now(), &workers, &[queue("fast", 2)]);
    assert!(change(&blocked).is_none());
    assert_eq!(limits(&blocked, 1).decode, Some(6));
    let mut cfg = cfg;
    cfg.groups[1].borrowing.min_replicas = 1;
    let mut p = planner(cfg);
    // Even though d0 is idle and d1 has active=6, node-w1:1 explicitly selects d1 (ReplicaId 3)
    // and omits d0 (ReplicaId 2).
    let plan = p.project(Instant::now(), &workers, &[queue("fast", 2)]);
    let m = change(&plan).expect("explicit node-w1:1 slot preempted");
    assert_eq!(m.replica_id, ReplicaId(3));
    assert_eq!(m.tier, Some(TierId::new("fast")));

    // After taking node-w1:1, node-w1:0 is omitted from preempt_order and remains protected.
    workers[2].tier = Some(TierId::new("fast"));
    workers[2].generation += 1;
    workers[2].active = 4;
    let plan2 = p.project(Instant::now(), &workers, &[queue("fast", 6)]);
    assert!(
        change(&plan2).is_none(),
        "omitted replica must stay protected"
    );
    assert_eq!(limits(&plan2, 1).decode, Some(7));
    assert_eq!(limits(&plan2, 3).decode, Some(7));
}

#[test]
fn draining_other_tier_sequences_hold_target_preempt_batch_without_cascading_preemption() {
    let cfg = QosConfig {
        groups: vec![
            GroupConfig {
                tier: "fast".into(),
                priority: 20,
                decode: crate::DecodeConfig {
                    preempt_batch: 64,
                    queue_batch: Some(128),
                    ..Default::default()
                },
                ..Default::default()
            },
            GroupConfig {
                tier: "standard".into(),
                priority: 10,
                decode: crate::DecodeConfig {
                    preempt_batch: 128,
                    queue_batch: Some(512),
                    ..Default::default()
                },
                ..Default::default()
            },
        ],
        rebalance: crate::RebalanceConfig {
            enabled: true,
            pd_balance: false,
            sustain_ms: 0,
            cooldown_ms: 0,
            ..Default::default()
        },
        ..Default::default()
    };
    cfg.validate().unwrap();
    let mut p = planner(cfg);
    let make = |id, tier, home, active, draining| {
        let mut w = Worker::new(
            ReplicaId(id),
            ReplicaRole::Decode,
            Some(TierId::new(tier)),
            512,
        );
        w.home_tier = Some(TierId::new(home));
        w.active = active;
        w.active_decodes = Some(active);
        w.draining_other_tier_decodes = draining;
        w
    };
    // d2 was just preempted from standard to fast while 200 standard sequences are still finishing.
    // fast has only 64 own active + 10 waiting = 74 <= 2 * 64 = 128.
    let workers = [
        make(1, "fast", "fast", 64, 0),
        make(2, "fast", "standard", 200, 200),
        make(3, "standard", "standard", 100, 0),
        make(4, "standard", "standard", 100, 0),
    ];
    let plan = p.project(Instant::now(), &workers, &[queue("fast", 10)]);
    // Must NOT cascade into preempting another standard replica because fast's own load is 74 <= 128!
    assert!(change(&plan).is_none());
    // Must set d2's decode limit to preempt_batch (64), NOT 128, so fast waits until active_seqs < 64!
    assert_eq!(limits(&plan, 1).decode, Some(64));
    assert_eq!(limits(&plan, 2).decode, Some(64));
}

#[test]
fn tier_cooldown_allows_overflow_and_does_not_block_role_changes() {
    let mut cfg = config();
    cfg.rebalance.tier_cooldown_ms = Some(1_500);
    cfg.rebalance.tier_sustain_ms = Some(200);
    cfg.rebalance.cooldown_ms = 30_000;
    let mut p = planner(cfg);
    let t = Instant::now();
    let mut workers = [
        prefill(0),
        decode(1, "fast", 4),
        decode(2, "slow", 0),
        decode(3, "slow", 0),
        decode(4, "slow", 0),
    ];
    let fast = [queue("fast", 12)];
    assert!(change(&p.project(t, &workers, &fast)).is_none());
    let take = change(&p.project(t + Duration::from_millis(200), &workers, &fast)).unwrap();
    assert_eq!(take.replica_id, ReplicaId(2));
    workers[2].tier = take.tier;
    workers[2].generation += 1;
    p.acknowledge_move(Some(t + Duration::from_millis(500)));
    let blocked = p.project(t + Duration::from_millis(1900), &workers, &fast);
    assert!(change(&blocked).is_none());
    assert_eq!(limits(&blocked, 1).decode, Some(8));
    assert_eq!(limits(&blocked, 2).decode, Some(8));
    let need_p = Demand {
        tier: TierId::new("slow"),
        prefill: 10,
        prefill_us: 1_000_000,
        ..Default::default()
    };
    let pd = change(&p.project(t + Duration::from_millis(1950), &workers, &[need_p])).unwrap();
    assert_eq!(pd.role, ReplicaRole::Prefill);
    p.acknowledge_move(Some(t + Duration::from_millis(1960)));
    let worker = &mut workers[pd.replica_id.0 as usize];
    worker.role = pd.role;
    worker.tier = None;
    worker.generation += 1;
    workers[2].tier = Some(TierId::new("slow"));
    workers[2].generation += 1;
    assert!(change(&p.project(t + Duration::from_millis(2000), &workers, &fast)).is_none());
    let again = change(&p.project(t + Duration::from_millis(2200), &workers, &fast)).unwrap();
    assert_eq!(again.role, ReplicaRole::Decode);
    assert_ne!(again.replica_id, pd.replica_id);
}

#[test]
fn explicit_selectors_respect_locks_and_stable_slot_holes() {
    let mut cfg = config();
    cfg.rebalance.pd_balance = false;
    cfg.groups[1].borrowing.preempt_order = vec!["slow:1".into()];
    let mut workers = [
        prefill(0),
        decode(1, "fast", 4),
        decode(2, "slow", 0),
        decode(3, "slow", 0),
    ];
    workers[2].tier_slot = Some(0);
    workers[3].tier_slot = Some(2);
    let mut planner = planner(cfg);
    let mut run = |ws: &[Worker]| change(&planner.project(Instant::now(), ws, &[queue("fast", 3)]));
    assert!(run(&workers).is_none());
    workers[3].tier_slot = Some(1);
    workers[3].role_locked = true;
    assert_eq!(run(&workers).unwrap().replica_id, ReplicaId(3));
    workers[3].tier_locked = true;
    assert!(run(&workers).is_none());
    workers[3].tier_locked = false;
    workers[3].preemptible = false;
    assert!(run(&workers).is_none());
}

#[test]
fn sustained_decode_pressure_preserves_the_donor_floor_and_an_isolated_tier() {
    let mut cfg = config();
    cfg.rebalance.pd_balance = false;
    cfg.groups[0].borrowing.min_replicas = 1;
    cfg.groups[0].borrowing.allow_borrow = false;
    cfg.groups[1].borrowing.min_replicas = 2;
    cfg.groups[1].borrowing.max_borrowed_replicas = Some(4);
    cfg.groups[1].borrowing.preempt_order = vec!["slow".into()];
    cfg.groups[2].borrowing.allow_borrow = false;
    cfg.groups[2].borrowing.allow_lend = false;
    cfg.groups[2].borrowing.min_replicas = 1;
    let mut p = planner(cfg);
    let mut workers = (0..4).map(prefill).collect::<Vec<_>>();
    workers.extend((4..6).map(|id| decode(id, "fast", 4)));
    workers.extend((6..11).map(|id| decode(id, "slow", 0)));
    workers.push(decode(11, "medium", 0));
    for count in 0..=4 {
        let decision = change(&p.project(Instant::now(), &workers, &[queue("fast", 100)]));
        if count == 4 {
            assert!(decision.is_none());
            break;
        }
        let loan = decision.expect("demand exceeds the current fast capacity");
        assert_eq!(loan.tier, Some(TierId::new("fast")));
        let donor = &mut workers[loan.replica_id.0 as usize];
        assert_eq!(donor.tier, Some(TierId::new("slow")));
        donor.tier = loan.tier;
    }
    assert_eq!(workers[11].tier, Some(TierId::new("medium")));
    assert_eq!(
        workers
            .iter()
            .filter(|w| w.tier == Some(TierId::new("slow")))
            .count(),
        1
    );
}

#[test]
fn topology_profiles_are_specific_to_the_declared_execution_and_device() {
    let mut worker = decode(1, "fast", 1);
    worker.parallelism.tp = 8;
    worker.parallelism.pp = 2;
    worker.parallelism.dcp = 4;
    worker.parallelism.axes.insert("experts".into(), 16);
    worker.engine = "custom".into();
    worker.device = Some("accelerator".into());
    let cost: CostConfig = toml::from_str(
        r#"
        [[profiles]]
        tp = 8
        profile.decode_step_us = 3000
        [[profiles]]
        tp = 8
        pp = 2
        dcp = 4
        axes.experts = 16
        device = "accelerator"
        engine = "custom"
        profile.decode_step_us = 2100
    "#,
    )
    .unwrap();
    cost.validate().unwrap();
    let mut cfg: QosConfig = toml::from_str(
        r#"
        [[groups]]
        tier = "fast"
        [[groups.decode.profiles]]
        tp = 8
        spec_width = 0
        max_context_tokens = 1024
        preempt_batch = 3
        [[groups.decode.profiles]]
        tp = 8
        pp = 2
        dcp = 4
        axes.experts = 16
        device = "accelerator"
        engine = "custom"
        spec_width = 0
        max_context_tokens = 1024
        preempt_batch = 6
        queue_batch = 9
    "#,
    )
    .unwrap();
    cfg.validate().unwrap();
    let estimate = |w: &Worker| {
        (
            w.profile(&cost).decode_step_us,
            cfg.groups[0].capacity(w, &cost),
        )
    };
    assert_eq!(estimate(&worker), (2100, Capacity { normal: 6, peak: 9 }));
    for field in 0..5 {
        let mut alternate = worker.clone();
        match field {
            0 => alternate.parallelism.pp = 1,
            1 => alternate.parallelism.dcp = 2,
            2 => alternate.parallelism.axes.clear(),
            3 => alternate.device = None,
            _ => alternate.engine.clear(),
        }
        assert_eq!(
            estimate(&alternate),
            (3000, Capacity { normal: 3, peak: 3 })
        );
    }
    cfg.groups[0].decode.profiles[1].queue_batch = None;
    cfg.groups[0].decode.target_tps = Some(1000);
    let capacity = cfg.groups[0].capacity(&worker, &cost);
    assert_eq!(capacity, Capacity { normal: 1, peak: 1 });
    cfg.groups[0].decode.profiles[1].axes.insert("tp".into(), 4);
    assert!(cfg.validate().is_err());
}

#[test]
fn changing_role_requires_a_material_calibrated_rate_gain() {
    let mut cfg = config();
    cfg.rebalance.backlog_us = 1;
    cfg.rebalance.switch_cost_us = 10_000;
    let cost: CostConfig = toml::from_str(
        r#"
        [[profiles]]
        dcp=4
        profile.prefill_ns_per_token=1000000
    "#,
    )
    .unwrap();
    let mut planner = QosPlanner::new("ds".into(), cfg, cost);
    let mut workers = [prefill(0), decode(1, "fast", 0), decode(2, "fast", 0)];
    workers[1].parallelism.dcp = 4;
    workers[2].locked = true;
    let demand = [Demand {
        tier: TierId::new("fast"),
        prefill: 10,
        prefill_us: 200_000,
        ..Default::default()
    }];
    assert!(change(&planner.project(Instant::now(), &workers, &demand)).is_none());
    workers[2].locked = false;
    let movement = change(&planner.project(Instant::now(), &workers, &demand)).unwrap();
    assert_eq!(movement.replica_id, ReplicaId(2));
    assert_eq!(movement.role, ReplicaRole::Prefill);
}

#[test]
fn zero_share_is_rejected_and_positive_share_reaches_worker() {
    let mut cfg = config();
    cfg.groups[0].prefill.share = 0;
    assert!(cfg.validate().is_err());
    cfg.groups[0].prefill.share = 7;
    cfg.validate().unwrap();
    assert_eq!(cfg.budget("slow").unwrap().share, 7);
}

#[test]
fn prefill_share_barrier_defaults_on_and_requires_groups_when_disabled() {
    let mut empty = QosConfig::default();
    assert!(empty.prefill_share_barrier);
    empty.prefill_share_barrier = false;
    assert!(empty.validate().is_err());

    let mut cfg = config();
    cfg.prefill_share_barrier = false;
    cfg.validate().unwrap();
    let encoded = toml::to_string(&cfg).unwrap();
    assert_eq!(toml::from_str::<QosConfig>(&encoded).unwrap(), cfg);
}

#[test]
fn migration_rebases_held_proposal_and_rejects_issued_commands() {
    use keel_router::resource::ResourcePolicy;
    let mut cfg = config();
    cfg.rebalance.sustain_ms = 100;
    cfg.rebalance.restart_on_pd_change = true;
    let mut workers = [prefill(0), prefill(1), decode(2, "fast", 4)];
    workers[1].can_restart = true;
    let mut source = planner(cfg.clone());
    let start = Instant::now();
    let demand = [queue("fast", 5)];
    assert!(change(&source.project(start, &workers, &demand)).is_none());
    let bytes = source
        .migration_export(start + Duration::from_millis(60))
        .unwrap();
    let mut target = planner(cfg);
    let now = start + Duration::from_secs(30);
    target.migration_import(&bytes, now).unwrap();
    let due = now + Duration::from_millis(40);
    assert_eq!(target.next_wakeup(), Some(due));
    assert!(change(&target.project(due - Duration::from_nanos(1), &workers, &demand)).is_none());
    assert_eq!(
        change(&target.project(due, &workers, &demand))
            .unwrap()
            .replica_id,
        ReplicaId(1)
    );
    assert!(target.migration_export(now).is_err());
    target.acknowledge_move(Some(due));
    target.migration_export(now).unwrap();
}

mod elastic {
    use super::*;
    use keel_router::resource::ResourcePolicy;

    fn setup() -> (QosConfig, Vec<Worker>) {
        let mut cfg = config();
        cfg.groups = vec![
            group("fast", 3),
            group("standard", 2),
            group("low_priority", 1),
        ];
        for (g, (normal, threshold, floor)) in
            cfg.groups
                .iter_mut()
                .zip([(48, Some(24), 3), (128, Some(64), 1), (128, None, 1)])
        {
            g.decode.preempt_batch = normal;
            g.decode.queue_batch = Some(normal * 2);
            g.decode.pd_lend_below_batch = threshold;
            g.borrowing.min_replicas = floor;
            g.borrowing.allow_lend = threshold.is_some();
            g.borrowing.allow_borrow = false;
            g.borrowing.accept_idle_prefill = threshold.is_some();
        }
        cfg.rebalance.min_prefill_replicas = 3;
        cfg.rebalance.elastic = ElasticPdConfig {
            enabled: true,
            mode: ElasticMode::Enforce,
            idle_decode_order: vec!["fast".into(), "standard".into(), "fast".into()],
            protect_order: vec!["standard".into(), "fast".into()],
            idle_hold_ms: 0,
            min_loan_ms: 0,
            return_cooldown_ms: 0,
            ..Default::default()
        };
        cfg.validate().unwrap();
        let mut workers: Vec<_> = (1..=5)
            .map(prefill)
            .chain((6..=9).map(|id| decode(id, "fast", 8)))
            .chain((10..=15).map(|id| decode(id, "standard", 30)))
            .chain([decode(16, "low_priority", 0)])
            .collect();
        for w in &mut workers {
            w.max_seqs = 512;
        }
        (cfg, workers)
    }

    fn pressure() -> Demand {
        Demand {
            tier: TierId::new("standard"),
            prefill: 1,
            prefill_us: 500_000,
            ..Default::default()
        }
    }

    fn apply(p: &mut QosPlanner, workers: &mut [Worker], now: Instant, jobs: &[Demand]) -> u32 {
        let cmd = change(&p.project(now, workers, jobs)).expect("expected P/D action");
        assert!(!cmd.restart);
        let w = workers.iter_mut().find(|w| w.id == cmd.replica_id).unwrap();
        assert_ne!(cmd.role, w.role);
        assert_eq!(cmd.expected_generation, w.generation);
        w.role = cmd.role;
        w.tier = cmd.tier;
        w.generation += 1;
        w.active = 0;
        p.acknowledge_move(Some(now));
        w.id.0
    }

    #[test]
    fn migration_retains_loan_slot_and_residence_until_recall() {
        let (mut cfg, mut w) = setup();
        cfg.rebalance.elastic.min_loan_ms = 250;
        let mut p = planner(cfg.clone());
        let start = Instant::now();
        assert_eq!(apply(&mut p, &mut w, start, &[]), 1);
        assert!(p.migration_export(start).is_err());
        let s = start + Duration::from_millis(100);
        assert!(change(&p.project(s, &w, &[pressure()])).is_none());
        let bytes = p.migration_export(s).unwrap();
        let mut q = planner(cfg);
        let base = s + Duration::from_secs(50);
        q.migration_import(&bytes, base).unwrap();
        assert_eq!(q.migration_export(base).unwrap(), bytes);
        assert_eq!(
            q.replay_elastic_status().unwrap().occupied_slots.get(&0),
            Some(&ReplicaId(1))
        );
        assert!(change(&q.project(base + Duration::from_millis(149), &w, &[pressure()])).is_none());
        assert_eq!(
            apply(
                &mut q,
                &mut w,
                base + Duration::from_millis(150),
                &[pressure()]
            ),
            1
        );
    }

    fn placement(workers: &[Worker], expected: [usize; 4]) {
        let counts = |home: bool| {
            let mut n = [0; 4];
            for w in workers {
                let t = if home { &w.home_tier } else { &w.tier };
                let role = if home { w.home_role } else { w.role };
                let index = match (role, t.as_ref().map(TierId::as_str)) {
                    (ReplicaRole::Prefill, None) => 0,
                    (ReplicaRole::Decode, Some("fast")) => 1,
                    (ReplicaRole::Decode, Some("standard")) => 2,
                    (ReplicaRole::Decode, Some("low_priority")) => 3,
                    _ => panic!("invalid placement"),
                };
                n[index] += 1;
            }
            n
        };
        assert_eq!(counts(false), expected);
        assert_eq!(counts(true), [5, 4, 6, 1]);
    }

    fn admitted(w: &mut Worker, count: u32, us: u64) {
        w.active = count;
        w.prefill_backlog = PrefillBacklog::default();
        for _ in 0..count {
            w.prefill_backlog.record(us, PrefillEligibility::Text);
        }
    }

    #[test]
    fn inflight_prefill_backlog_recalls_lent_prefill_even_when_router_queue_is_empty() {
        let (mut cfg, mut w) = setup();
        cfg.max_active_prefills = Some(128);
        cfg.rebalance.sustain_ms = 2_000;
        cfg.rebalance.elastic.idle_hold_ms = 60_000;
        cfg.rebalance.cooldown_ms = 100;
        w.extend((17..=20).map(|id| decode(id, "fast", 8)));
        let mut p = planner(cfg);
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        assert!(change(&p.project(start, &w, &[])).is_none());
        assert_eq!(apply(&mut p, &mut w, at(60_000), &[]), 1);
        assert_eq!(apply(&mut p, &mut w, at(60_100), &[]), 2);
        for (worker, count) in w[2..5].iter_mut().zip([23, 23, 22]) {
            admitted(worker, count, 500_000);
        }
        let jobs = [Demand {
            tier: TierId::new("fast"),
            unbound_prefills: 68,
            ..Default::default()
        }];
        for ms in [61_000, 62_999] {
            assert!(change(&p.project(at(ms), &w, &jobs)).is_none());
            assert_eq!(p.next_wakeup(), Some(at(63_000)));
        }
        assert_eq!(apply(&mut p, &mut w, at(63_000), &jobs), 2);
        assert_eq!(
            p.replay_elastic_status().unwrap().last_elastic_decision,
            "pressure_recall"
        );
        assert!(change(&p.project(at(63_099), &w, &jobs)).is_none());
        assert_eq!(apply(&mut p, &mut w, at(63_100), &jobs), 1);
        assert_eq!(
            p.replay_elastic_status().unwrap().last_elastic_decision,
            "pressure_recall"
        );
        assert_eq!(
            w.iter().filter(|r| r.role == ReplicaRole::Prefill).count(),
            5
        );
    }

    #[test]
    fn single_long_inflight_prefill_does_not_falsely_scale_up_p() {
        for lent in [false, true] {
            let (cfg, mut w) = setup();
            let mut p = planner(cfg);
            let now = Instant::now();
            if lent {
                assert_eq!(apply(&mut p, &mut w, now, &[]), 1);
            }
            for worker in w.iter_mut().filter(|w| w.role == ReplicaRole::Prefill) {
                admitted(worker, 1, 2_500_000);
            }
            for ms in [0, 60_000] {
                assert!(change(&p.project(now + Duration::from_millis(ms), &w, &[])).is_none());
                assert_eq!(
                    p.replay_elastic_status().unwrap().last_elastic_decision,
                    "hold"
                );
            }
        }
    }

    #[test]
    fn inflight_prefill_blocks_idle_lend_even_when_queue_empty() {
        let (mut cfg, mut w) = setup();
        cfg.rebalance.elastic.idle_hold_ms = 60_000;
        let mut p = planner(cfg);
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        assert!(change(&p.project(start, &w, &[])).is_none());
        admitted(&mut w[0], 1, 25_000);
        admitted(&mut w[1], 1, 25_001);
        for ms in [59_999, 120_000] {
            assert!(change(&p.project(at(ms), &w, &[])).is_none());
        }
        admitted(&mut w[1], 1, 25_000);
        for ms in [120_001, 180_000] {
            assert!(change(&p.project(at(ms), &w, &[])).is_none());
        }
        assert_eq!(apply(&mut p, &mut w, at(180_001), &[]), 3);
    }

    #[test]
    fn finishing_the_last_prompt_arms_the_idle_deadline_without_queue_traffic() {
        let (mut cfg, mut w) = setup();
        cfg.rebalance.elastic.idle_hold_ms = 100;
        let mut p = planner(cfg);
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        admitted(&mut w[0], 1, 50_001);
        assert!(change(&p.project(start, &w, &[])).is_none());
        assert_eq!(p.next_wakeup(), None);
        admitted(&mut w[0], 0, 0);
        assert!(change(&p.project(at(10), &w, &[])).is_none());
        assert_eq!(p.next_wakeup(), Some(at(110)));
        assert_eq!(apply(&mut p, &mut w, at(110), &[]), 1);
    }

    #[test]
    fn idle_return_waits_for_inflight_work_on_other_producers() {
        let (cfg, mut w) = setup();
        let mut p = planner(cfg);
        let now = Instant::now();
        assert_eq!(apply(&mut p, &mut w, now, &[pressure()]), 6);
        admitted(&mut w[0], 1, 1_000_000);
        assert!(change(&p.project(now, &w, &[])).is_none());
        admitted(&mut w[0], 0, 0);
        assert_eq!(apply(&mut p, &mut w, now, &[]), 6);
        assert_eq!(
            p.replay_elastic_status().unwrap().last_elastic_decision,
            "idle_return"
        );
    }

    #[test]
    fn admission_preserves_sustain_but_blocked_work_resets_it_and_prevents_idle() {
        let (mut cfg, mut w) = setup();
        cfg.rebalance.sustain_ms = 100;
        let mut p = planner(cfg);
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        admitted(&mut w[0], 2, 500_000);
        assert!(change(&p.project(start, &w, &[])).is_none());
        admitted(&mut w[0], 0, 0);
        for _ in 0..2 {
            w[0].prefill_backlog
                .record(500_000, PrefillEligibility::Blocked);
        }
        w[0].active = 2;
        assert!(change(&p.project(at(99), &w, &[])).is_none());
        admitted(&mut w[0], 1, 500_000);
        assert!(change(&p.project(at(100), &w, &[pressure()])).is_none());
        admitted(&mut w[0], 2, 500_000);
        assert!(change(&p.project(at(199), &w, &[])).is_none());
        assert_eq!(apply(&mut p, &mut w, at(200), &[]), 6);
    }

    #[test]
    fn queued_and_excess_work_share_the_high_watermark() {
        let (cfg, mut w) = setup();
        let mut p = planner(cfg);
        let now = Instant::now();
        admitted(&mut w[0], 1, 10_000_000);
        w[0].prefill_backlog
            .record(100_000, PrefillEligibility::Text);
        w[0].active += 1;
        let queue = |us| Demand {
            prefill_us: us,
            ..pressure()
        };
        assert!(change(&p.project(now, &w, &[])).is_none());
        assert!(change(&p.project(now, &w, &[queue(399_999)])).is_none());
        assert_eq!(apply(&mut p, &mut w, now, &[queue(400_000)]), 6);
        assert_eq!(
            p.replay_elastic_status().unwrap().last_elastic_decision,
            "pressure_borrow"
        );
    }

    #[test]
    fn two_vision_prompts_recall_a_vision_producer_even_at_saturated_cost() {
        let (mut cfg, mut w) = setup();
        cfg.rebalance.elastic.min_prefill_backlog_ms = u64::MAX / 1000;
        let mut p = planner(cfg);
        let now = Instant::now();
        assert_eq!(apply(&mut p, &mut w, now, &[]), 1);
        assert_eq!(apply(&mut p, &mut w, now, &[]), 2);
        w[0].vision = true;
        w[2].vision = true;
        w[2].active = 2;
        for _ in 0..2 {
            w[2].prefill_backlog
                .record(u64::MAX, PrefillEligibility::Vision);
        }
        assert_eq!(apply(&mut p, &mut w, now, &[]), 1);
        assert_eq!(
            p.replay_elastic_status().unwrap().last_elastic_decision,
            "pressure_recall"
        );
    }

    #[test]
    fn vision_excess_requires_a_capable_donor_in_either_arrival_order() {
        for reverse in [false, true] {
            let (cfg, mut w) = setup();
            let mut p = planner(cfg);
            let now = Instant::now();
            w[0].vision = true;
            w[0].active = 2;
            let mut jobs = [
                (1_000_000, PrefillEligibility::Text),
                (500_000, PrefillEligibility::Vision),
            ];
            if reverse {
                jobs.reverse();
            }
            for (us, eligibility) in jobs {
                w[0].prefill_backlog.record(us, eligibility);
            }
            assert!(change(&p.project(now, &w, &[])).is_none());
            w[6].vision = true;
            assert_eq!(apply(&mut p, &mut w, now, &[]), 7);
        }
    }

    #[test]
    fn zero_tier_floor_cannot_remove_the_only_consumer() {
        let (mut cfg, mut w) = setup();
        cfg.groups[0].borrowing.min_replicas = 0;
        w.truncate(6);
        w[5].active = 0;
        let jobs = [Demand {
            downstream_prefills: Some(0),
            ..pressure()
        }];
        let mut p = planner(cfg);
        let now = Instant::now();
        assert!(change(&p.project(now, &w, &jobs)).is_none());
        w[5].home_role = ReplicaRole::Prefill;
        w[5].home_tier = None;
        assert!(change(&p.project(now, &w, &jobs)).is_none());
        w.push(decode(7, "standard", 0));
        assert_eq!(apply(&mut p, &mut w, now, &jobs), 6);
    }

    #[test]
    fn bursts_restart_sustain_and_return_cooldown_blocks_relending() {
        let (mut cfg, mut w) = setup();
        cfg.rebalance.sustain_ms = 20;
        cfg.rebalance.elastic.min_loan_ms = 60;
        cfg.rebalance.elastic.idle_hold_ms = 10;
        cfg.rebalance.elastic.return_cooldown_ms = 100;
        let mut p = planner(cfg);
        let start = Instant::now();
        let t = |ms| start + Duration::from_millis(ms);
        for ms in 0..20 {
            let demand = if ms % 2 == 0 {
                vec![pressure()]
            } else {
                vec![]
            };
            assert!(change(&p.project(t(ms), &w, &demand)).is_none());
        }
        assert!(change(&p.project(t(20), &w, &[pressure()])).is_none());
        assert_eq!(apply(&mut p, &mut w, t(40), &[pressure()]), 6);
        for ms in [41, 51, 99] {
            assert!(change(&p.project(t(ms), &w, &[])).is_none());
        }
        assert_eq!(apply(&mut p, &mut w, t(100), &[]), 6);
        for ms in [101, 121, 199] {
            assert!(change(&p.project(t(ms), &w, &[pressure()])).is_none());
        }
        assert_eq!(apply(&mut p, &mut w, t(200), &[pressure()]), 6);
    }

    #[test]
    fn idle_lend_keeps_normal_seats_until_live_recall_with_active_decodes() {
        let (mut cfg, mut w) = setup();
        cfg.groups[0].borrowing.return_hold_ms = 10_000;
        cfg.rebalance.elastic.idle_decode_order = vec!["fast".into()];
        let mut p = planner(cfg);
        let now = Instant::now();
        assert_eq!(apply(&mut p, &mut w, now, &[]), 1);
        w[0].active = 4;
        let low = p.project(now + Duration::from_secs(11), &w, &[]);
        assert!(change(&low).is_none());
        assert_eq!(limits(&low, 1).decode, Some(48));
        assert_eq!(
            apply(&mut p, &mut w, now + Duration::from_secs(12), &[pressure()]),
            1
        );
        assert_eq!(w[0].role, ReplicaRole::Prefill);
        assert_eq!(
            p.replay_elastic_status().unwrap().last_elastic_decision,
            "pressure_recall"
        );
    }

    #[test]
    fn worked_placement_trace() {
        let (cfg, mut w) = setup();
        let mut p = planner(cfg.clone());
        let now = Instant::now();
        let high = [pressure()];
        assert_eq!(apply(&mut p, &mut w, now, &high), 6);
        placement(&w, [6, 3, 6, 1]);
        assert_eq!(apply(&mut p, &mut w, now, &[]), 6);
        placement(&w, [5, 4, 6, 1]);
        assert_eq!(apply(&mut p, &mut w, now, &[]), 1);
        assert_eq!(apply(&mut p, &mut w, now, &[]), 2);
        placement(&w, [3, 5, 7, 1]);
        assert!(change(&p.project(now, &w, &[])).is_none());
        let slots = &p.replay_elastic_status().unwrap().occupied_slots;
        assert_eq!((slots[&0], slots[&1]), (ReplicaId(1), ReplicaId(2)));
        assert_eq!(apply(&mut p, &mut w, now, &high), 2);
        placement(&w, [4, 5, 6, 1]);
        assert_eq!(apply(&mut p, &mut w, now, &high), 1);
        placement(&w, [5, 4, 6, 1]);
        for d in &mut w[5..9] {
            d.active = 24;
        }
        let mut equal = w.clone();
        assert_eq!(apply(&mut p, &mut w, now, &high), 10);
        placement(&w, [6, 4, 5, 1]);
        for d in &mut equal[9..15] {
            d.active = 64;
        }
        let mut negative = planner(cfg);
        assert!(change(&negative.project(now, &equal, &high)).is_none());
        placement(&equal, [5, 4, 6, 1]);
        let status = negative.tier_policy().unwrap().elastic;
        assert_eq!(
            status.pools[0].veto_reasons,
            ["fast:mean_threshold", "standard:mean_threshold"]
        );
    }

    #[test]
    fn skewed_decoder_load_requires_both_sustained_mean_and_spare_seats() {
        let (mut cfg, mut w) = setup();
        cfg.rebalance.sustain_ms = 100;
        cfg.rebalance.elastic.protect_order = vec!["fast".into()];
        let mut p = planner(cfg);
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let demand = |n| {
            [
                pressure(),
                Demand {
                    tier: TierId::new("fast"),
                    unbound_prefills: n,
                    ..Default::default()
                },
            ]
        };
        // One busy locked decoder and three idle ones. The 96th reserved
        // seat puts the mean exactly at the threshold and breaks continuity.
        for worker in &mut w[5..9] {
            worker.active = 0;
        }
        w[5].locked = true;
        w[5].active = 95;
        w[5].draining_other_tier_decodes = 64;
        for (ms, reserved) in [(0, 95), (99, 96), (100, 95), (199, 95)] {
            w[5].active_decodes = Some(reserved);
            assert!(change(&p.project(at(ms), &w, &demand(49))).is_none());
        }
        // Three remaining decoders offer 144 ordinary seats. Other-tier
        // incumbents still occupy their seats even after the mean recovers.
        assert!(change(&p.project(at(200), &w, &demand(50))).is_none());
        assert_eq!(apply(&mut p, &mut w, at(201), &demand(49)), 7);
    }

    #[test]
    fn per_producer_excess_keeps_vision_on_ties_even_with_saturated_blocked_work() {
        use PrefillEligibility::{Blocked, Text, Vision};

        let (cfg, mut w) = setup();
        let now = Instant::now();
        for order in [
            [Blocked, Text, Vision],
            [Blocked, Vision, Text],
            [Text, Blocked, Vision],
            [Vision, Blocked, Text],
            [Vision, Text, Blocked],
            [Text, Vision, Blocked],
        ] {
            let mut p = planner(cfg.clone());
            for producer in &mut w[..2] {
                producer.vision = true;
                producer.active = 3;
                producer.prefill_backlog = PrefillBacklog::default();
                for kind in order {
                    let us = if kind == Blocked { u64::MAX } else { 250_000 };
                    producer.prefill_backlog.record(us, kind);
                }
            }
            // Removing either text prompt takes excess below 500 ms.
            // The huge blocked job cannot replace a runnable maximum.
            let mut less = w.clone();
            less[1].active = 2;
            less[1].prefill_backlog = PrefillBacklog::default();
            less[1].prefill_backlog.record(u64::MAX, Blocked);
            less[1].prefill_backlog.record(250_000, Vision);
            assert!(change(&p.project(now, &less, &[])).is_none());

            // Both producers retain Vision and the text-only donor can help.
            assert_eq!(
                change(&p.project(now, &w, &[])).unwrap().replica_id,
                ReplicaId(6)
            );
        }
    }

    #[test]
    fn integer_mean_includes_locked_capacity_and_reserved_seats_once() {
        let (cfg, mut w) = setup();
        for d in &mut w[5..9] {
            d.active = 24;
        }
        w[5].locked = true;
        w[6].active_decodes = Some(24);
        for (active, id) in [(23, 7), (24, 10), (25, 10)] {
            w[5].active = active;
            let plan = planner(cfg.clone()).project(Instant::now(), &w, &[pressure()]);
            assert_eq!(change(&plan).unwrap().replica_id, ReplicaId(id));
        }
        w[5].active = 23;
        w[5].active_decodes = Some(24);
        let plan = planner(cfg).project(Instant::now(), &w, &[pressure()]);
        assert_eq!(change(&plan).unwrap().replica_id, ReplicaId(10));
    }

    #[test]
    fn observe_projects_slots_without_legacy_pd_or_fake_ack() {
        let (mut cfg, w) = setup();
        cfg.rebalance.elastic.mode = ElasticMode::Observe;
        let now = Instant::now();
        let mut p = planner(cfg);
        assert!(change(&p.project(now, &w, &[])).is_none());
        let s = p.replay_elastic_status().unwrap();
        assert_eq!(s.projected_slot, Some(0));
        assert!(s.loans.is_empty() && s.occupied_slots.is_empty() && s.pending.is_none());
        assert!(change(&p.project(now, &w, &[pressure()])).is_none());
        assert_eq!(
            p.replay_elastic_status().unwrap().candidate,
            Some(ReplicaId(6))
        );
        assert_eq!(p.tier_policy().unwrap().elastic.mode, "observe");
    }

    #[test]
    fn replay_needs_a_matching_ack_and_measures_residence_from_the_exact_instant() {
        let (mut cfg, mut w) = setup();
        cfg.rebalance.elastic.min_loan_ms = 1;
        let mut p = planner(cfg);
        let base = Instant::now();
        let at = |us| base + Duration::from_micros(us);
        let cmd = change(&p.project(base, &w, &[])).unwrap();
        w[0].role = cmd.role;
        w[0].tier = cmd.tier;
        p.acknowledge_move(Some(at(100)));
        assert!(change(&p.project(at(200), &w, &[pressure()])).is_none());
        w[0].generation += 1;
        assert!(change(&p.project(at(300), &w, &[pressure()])).is_none());
        let status = p.replay_elastic_status().unwrap();
        assert_eq!(status.pending, Some(w[0].id));
        assert!(status.loans.is_empty() && status.last_loan_ack_ms.is_none());
        p.acknowledge_move(Some(at(900)));
        assert!(change(&p.project(at(1899), &w, &[pressure()])).is_none());
        assert_eq!(apply(&mut p, &mut w, at(1900), &[pressure()]), 1);
    }

    #[test]
    fn manual_expansion_and_old_tier_seats_cannot_fund_a_loan_or_recall() {
        let (mut cfg, mut w) = setup();
        cfg.rebalance.elastic.protect_order = vec!["fast".into()];
        w[5].manual = true;
        w[5].limits.decode = Some(96);
        let mut p = planner(cfg);
        let now = Instant::now();
        let arrivals = Demand {
            tier: TierId::new("fast"),
            unbound_prefills: 113,
            ..Default::default()
        };
        assert!(change(&p.project(now, &w, &[pressure(), arrivals])).is_none());
        assert_eq!(apply(&mut p, &mut w, now, &[]), 1);
        w[5].draining_other_tier_decodes = 8;
        let arrivals = |n| Demand {
            tier: TierId::new("fast"),
            unbound_prefills: n,
            ..Default::default()
        };
        assert!(change(&p.project(now, &w, &[pressure(), arrivals(161)])).is_none());
        assert_eq!(apply(&mut p, &mut w, now, &[pressure(), arrivals(160)]), 1);
    }

    #[test]
    fn observed_external_placements_do_not_spend_live_cooldown() {
        let (mut cfg, mut w) = setup();
        cfg.rebalance.elastic.mode = ElasticMode::Observe;
        cfg.rebalance.elastic.return_cooldown_ms = 60_000;
        let mut p = planner(cfg);
        let now = Instant::now();
        w[0].role = ReplicaRole::Decode;
        w[0].tier = Some(TierId::new("fast"));
        w[0].generation += 1;
        assert!(change(&p.project(now, &w, &[pressure()])).is_none());
        w[0].role = ReplicaRole::Prefill;
        w[0].tier = None;
        w[0].generation += 1;
        assert!(change(&p.project(now, &w, &[])).is_none());
        let status = p.replay_elastic_status().unwrap();
        assert!(status.last_return_ms.is_none() && status.last_loan_ack_ms.is_none());
        assert_eq!(status.projected_slot, Some(0));
        assert!(status.pending.is_none());
    }

    #[test]
    fn holds_are_continuous_and_pending_and_residence_follow_ack() {
        let (mut cfg, mut w) = setup();
        cfg.rebalance.sustain_ms = 100;
        cfg.rebalance.elastic.protect_order = vec!["fast".into()];
        cfg.rebalance.elastic.min_loan_ms = 200;
        cfg.rebalance.elastic.idle_hold_ms = 50;
        cfg.rebalance.elastic.return_cooldown_ms = 300;
        let mut p = planner(cfg);
        let base = Instant::now();
        let t = |ms| base + Duration::from_millis(ms);
        let high = [pressure()];
        assert!(change(&p.project(t(0), &w, &high)).is_none());
        w[5].active = 72;
        assert!(change(&p.project(t(90), &w, &high)).is_none());
        w[5].active = 0;
        assert!(change(&p.project(t(100), &w, &high)).is_none());
        assert!(change(&p.project(t(199), &w, &high)).is_none());
        let cmd = change(&p.project(t(200), &w, &high)).unwrap();
        assert_eq!(cmd.replica_id, w[5].id);
        assert!(change(&p.project(t(500), &w, &[])).is_none());
        w[5].role = ReplicaRole::Prefill;
        w[5].tier = None;
        w[5].generation += 1;
        p.acknowledge_move(Some(t(600)));
        assert!(change(&p.project(t(799), &w, &[])).is_none());
        assert_eq!(apply(&mut p, &mut w, t(800), &[]), 6);
        assert!(change(&p.project(t(1099), &w, &[])).is_none());
        assert_eq!(apply(&mut p, &mut w, t(1100), &[]), 1);
    }

    #[test]
    fn pressure_and_floor_recall_prefer_unoccupied_loan_over_slot_order() {
        for recovery in [false, true] {
            let (cfg, mut w) = setup();
            let mut p = planner(cfg);
            let now = Instant::now();
            for id in 1..=2 {
                assert_eq!(apply(&mut p, &mut w, now, &[]), id);
            }
            // A binding holds the second loan even before the first Decode step.
            w[1].active_decodes = Some(12);
            if recovery {
                w[2].manual = true;
                w[2].limits.prefill = Some(0);
            }
            let demand = if recovery { vec![] } else { vec![pressure()] };
            let cmd = change(&p.project(now, &w, &demand)).unwrap();
            assert_eq!(cmd.replica_id, ReplicaId(1));
            let slots = p.replay_elastic_status().unwrap().occupied_slots.clone();
            assert_eq!(slots.len(), 2);
            p.acknowledge_move(None);
            assert_eq!(p.replay_elastic_status().unwrap().occupied_slots, slots);
            w[0].active = 15;
            assert_eq!(apply(&mut p, &mut w, now, &demand), 2);
        }
    }

    #[test]
    fn repeated_slots_stop_at_the_end_and_failed_recall_keeps_ownership() {
        let (cfg, mut w) = setup();
        w.extend([prefill(17), prefill(18)]);
        let mut p = planner(cfg);
        let now = Instant::now();
        for id in 1..=3 {
            assert_eq!(apply(&mut p, &mut w, now, &[]), id);
        }
        assert!(change(&p.project(now, &w, &[])).is_none());
        let slots = p.replay_elastic_status().unwrap().occupied_slots.clone();
        assert_eq!(slots[&2], ReplicaId(3));
        let recall = change(&p.project(now, &w, &[pressure()])).unwrap();
        assert_eq!(recall.replica_id, ReplicaId(3));
        p.acknowledge_move(None);
        assert_eq!(p.replay_elastic_status().unwrap().occupied_slots, slots);
        assert_eq!(apply(&mut p, &mut w, now, &[pressure()]), 3);
    }

    #[test]
    fn aborted_emergency_does_not_clear_the_previous_ack_cooldown() {
        let (mut cfg, mut w) = setup();
        cfg.rebalance.cooldown_ms = 100;
        let mut p = planner(cfg);
        let now = Instant::now();
        assert_eq!(apply(&mut p, &mut w, now, &[]), 1);
        w[0].vision = true;
        let image = Demand {
            vision: 1,
            ..pressure()
        };
        let recall = change(&p.project(now, &w, &[image])).unwrap();
        assert_eq!(recall.replica_id, ReplicaId(1));
        p.acknowledge_move(None);
        assert!(change(&p.project(now, &w, &[])).is_none());
        assert_eq!(
            apply(&mut p, &mut w, now + Duration::from_millis(100), &[]),
            2
        );
    }

    #[test]
    fn slot_holes_survive_reconciliation_and_departure() {
        let (mut cfg, mut w) = setup();
        cfg.groups[0].borrowing.max_borrowed_replicas = Some(0);
        let mut p = planner(cfg);
        let now = Instant::now();
        assert_eq!(apply(&mut p, &mut w, now, &[]), 1);
        assert_eq!(w[0].tier, Some(TierId::new("standard")));
        p.config.groups[0].borrowing.max_borrowed_replicas = Some(2);
        assert_eq!(apply(&mut p, &mut w, now, &[]), 2);
        assert!(change(&p.project(now, &w, &[])).is_none());
        assert_eq!(
            p.replay_elastic_status().unwrap().occupied_slots[&1],
            ReplicaId(1)
        );
        w.remove(1);
        assert!(change(&p.project(now, &w, &[])).is_none());
        let slots = &p.replay_elastic_status().unwrap().occupied_slots;
        assert_eq!(slots.len(), 1);
        assert!(!slots.contains_key(&0));
        w.push(prefill(17));
        assert_eq!(apply(&mut p, &mut w, now, &[]), 3);
        assert_eq!(apply(&mut p, &mut w, now, &[pressure()]), 1);
    }

    #[test]
    fn missing_vision_can_use_a_safe_decoder_when_the_loan_is_text_only() {
        let (cfg, mut w) = setup();
        w[1].vision = true;
        w[5].vision = true;
        let mut p = planner(cfg);
        let now = Instant::now();
        assert_eq!(apply(&mut p, &mut w, now, &[]), 1);
        w[1].manual = true;
        w[1].limits.prefill = Some(0);
        let image = Demand {
            vision: 1,
            ..pressure()
        };
        w[5].locked = true;
        assert!(change(&p.project(now, &w, std::slice::from_ref(&image))).is_none());
        w[5].locked = false;
        assert_eq!(apply(&mut p, &mut w, now, &[image]), 6);
        assert_eq!(w[5].role, ReplicaRole::Prefill);
        assert_eq!(w[0].role, ReplicaRole::Decode);
    }

    #[test]
    fn missing_vision_recalls_a_young_loan_and_idle_preserves_last_vision() {
        let (mut cfg, mut w) = setup();
        cfg.rebalance.elastic.min_loan_ms = 1000;
        w[0].vision = true;
        let mut p = planner(cfg);
        let now = Instant::now();
        assert_eq!(apply(&mut p, &mut w, now, &[]), 2);
        w[1].vision = true;
        w[0].vision = false;
        let image = Demand {
            vision: 1,
            ..pressure()
        };
        assert_eq!(apply(&mut p, &mut w, now, &[image]), 2);
    }

    #[test]
    fn donor_pressure_recovers_home_without_waiting_for_idle_or_residence() {
        let (mut cfg, mut w) = setup();
        cfg.rebalance.elastic.min_loan_ms = 1000;
        cfg.groups[0].borrowing.allow_lend = false;
        let mut p = planner(cfg);
        let now = Instant::now();
        w[12].active = 0;
        assert_eq!(apply(&mut p, &mut w, now, &[pressure()]), 13);
        assert_eq!(apply(&mut p, &mut w, now, &[queue("standard", 700)]), 13);
        assert_eq!(w[12].tier, w[12].home_tier);
    }

    #[test]
    fn decode_claims_cannot_chain_a_prefill_loan() {
        let (mut cfg, mut w) = setup();
        cfg.groups[0].borrowing.allow_borrow = true;
        cfg.groups[0].borrowing.preempt_order = vec!["replica:1".into(), "standard".into()];
        cfg.rebalance.elastic.idle_decode_order = vec!["standard".into()];
        let mut p = planner(cfg);
        let now = Instant::now();
        apply(&mut p, &mut w, now, &[]);
        let cmd = change(&p.project(now, &w, &[queue("fast", 300)])).unwrap();
        assert_eq!(cmd.replica_id, ReplicaId(10));
        assert_eq!(cmd.tier, Some(TierId::new("fast")));
    }

    #[test]
    fn idle_hold_restarts_on_capacity_wait_and_abort_releases_the_slot() {
        let (mut cfg, w) = setup();
        cfg.rebalance.elastic.idle_hold_ms = 50;
        let mut p = planner(cfg);
        let base = Instant::now();
        let t = |ms| base + Duration::from_millis(ms);
        let waiting = Demand {
            prefill_us: 1,
            ..pressure()
        };
        assert!(change(&p.project(t(0), &w, &[])).is_none());
        assert!(change(&p.project(t(49), &w, &[waiting])).is_none());
        assert!(change(&p.project(t(50), &w, &[])).is_none());
        assert!(change(&p.project(t(99), &w, &[])).is_none());
        let cmd = change(&p.project(t(100), &w, &[])).unwrap();
        assert!(change(&p.project(t(101), &w, &[])).is_none());
        p.acknowledge_move(None);
        let s = p.replay_elastic_status().unwrap();
        assert!(s.pending.is_none() && s.loans.is_empty() && s.occupied_slots.is_empty());
        assert_eq!(change(&p.project(t(102), &w, &[])), Some(cmd));
    }

    #[test]
    fn floor_recovery_bypasses_return_cooldown_but_preserves_donor_safety() {
        let (mut cfg, mut w) = setup();
        cfg.rebalance.elastic.return_cooldown_ms = 1000;
        let mut p = planner(cfg);
        let t = Instant::now();
        apply(&mut p, &mut w, t, &[pressure()]);
        apply(&mut p, &mut w, t, &[]);
        w.drain(..3);
        assert_eq!(apply(&mut p, &mut w, t, &[]), 6);
        assert!(change(&p.project(t, &w, &[pressure()])).is_none());
        assert!(
            p.replay_elastic_status()
                .unwrap()
                .veto_reasons
                .iter()
                .any(|v| v == "max_decode_to_prefill")
        );
    }

    #[test]
    fn post_removal_headroom_uses_normal_seats_and_unbound_arrivals() {
        let (mut cfg, mut w) = setup();
        cfg.rebalance.elastic.protect_order = vec!["fast".into()];
        let mut p = planner(cfg);
        let t = Instant::now();
        let arrivals = |n| Demand {
            tier: TierId::new("fast"),
            unbound_prefills: n,
            ..Default::default()
        };
        assert!(change(&p.project(t, &w, &[pressure(), arrivals(113)])).is_none());
        w[5].tier_locked = true;
        assert_eq!(apply(&mut p, &mut w, t, &[pressure(), arrivals(112)]), 7);
    }

    #[test]
    fn transfer_budget_bounds_are_checked_before_a_loan() {
        let (base, _) = setup();
        for (pause, requests, bytes, progress) in [
            (0, 1, 1, 1),
            (30_001, 1, 1, 1),
            (1, 0, 1, 1),
            (1, 4097, 1, 1),
            (1, 1, 0, 1),
            (1, 1, u64::MAX, 1),
            (1, 1, 1, 0),
        ] {
            let mut cfg = base.clone();
            let elastic = &mut cfg.rebalance.elastic;
            elastic.max_pause_ms = pause;
            elastic.max_parked_requests = requests;
            elastic.max_parked_bytes = bytes;
            elastic.min_progress_between_moves = progress;
            assert!(cfg.validate().is_err());
        }
    }

    #[test]
    fn elastic_config_validates_both_directions() {
        let (mut cfg, _) = setup();
        let disabled = RebalanceConfig::default();
        assert_eq!(disabled.elastic_mode(), ElasticMode::Off);
        let opts: ElasticPdConfig = toml::from_str("enabled = true").unwrap();
        assert_eq!(opts.mode, ElasticMode::Observe);
        assert_eq!(opts.idle_hold_ms, 60_000);
        for n in [0, 49] {
            cfg.groups[0].decode.pd_lend_below_batch = Some(n);
            assert!(cfg.validate().is_err());
        }
        cfg.groups[0].decode.pd_lend_below_batch = Some(48);
        cfg.validate().unwrap();
        cfg.rebalance.restart_on_pd_change = true;
        assert!(cfg.validate().is_err());
        cfg.rebalance.restart_on_pd_change = false;
        for (idle, protected) in [
            (vec!["ghost".into()], vec![]),
            (vec![], vec!["ghost".into()]),
            (vec![], vec!["fast".into(), "fast".into()]),
        ] {
            cfg.rebalance.elastic.idle_decode_order = idle;
            cfg.rebalance.elastic.protect_order = protected;
            assert!(cfg.validate().is_err());
        }
        cfg.rebalance.elastic = opts;
        cfg.rebalance.elastic.idle_backlog_ms = 500;
        assert!(cfg.validate().is_err());
        cfg.rebalance.elastic.min_prefill_backlog_ms = u64::MAX;
        assert!(cfg.validate().is_err());
    }
}
