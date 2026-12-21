#![cfg(feature = "simulation")]
use keel_sim::Scenario;
#[test]
fn simulation_prices_prefill_and_decode_with_independent_role_profiles() {
    let scenario: Scenario = toml::from_str(
        r#"
            duration_us=500000
            page_tokens=64
            batch_tokens=512
            max_seqs=8
            prefill_replicas=1
            decode_tiers=["text"]
            tp=2
            engine="cpu"
            model="plain"
            device="lab"

            [[qos.groups]]
            tier="text"

            [[cost.profiles]]
            model="plain"
            engine="cpu"
            tp=2
            device="lab"
            role="Prefill"
            profile={prefill_ns_per_token=1000}

            [[cost.profiles]]
            role="Decode"
            profile={decode_step_us=2000,decode_member_us=0,kv_ns_per_token=0}

            [[streams]]
            tier="text"
            count=1
            prompt=64
            output=2
        "#,
    )
    .unwrap();
    let report = scenario.run().unwrap();
    assert_eq!(report.groups["text"].metrics.ttft_us_p50, Some(64));
    assert_eq!(report.groups["text"].metrics.tpot_us_p50, Some(2000));
}

#[test]
fn cross_tier_burst_drains_and_counts_uncached_work() {
    let burst = || toml::from_str::<Scenario>(include_str!("../examples/burst.toml")).unwrap();
    let run = burst().run().unwrap();
    assert_eq!(run, burst().run().unwrap());
    assert_eq!(run.finished, 84);
    assert_eq!(run.groups["interactive"].metrics.output_tokens, 6000);
    assert_eq!(run.groups["interactive"].metrics.prefill_tokens, 60 * 512);
    assert_eq!(run.groups["batch"].metrics.output_tokens, 1200);
    assert_eq!(run.groups["batch"].metrics.prefill_tokens, 24 * 1984);
    assert!(run.role_changes.iter().any(|change| {
        change
            .tier
            .as_ref()
            .is_some_and(|t| t.as_str() == "interactive")
    }));
    let mut fixed = burst();
    fixed.qos.rebalance.enabled = false;
    let fixed = fixed.run().unwrap();
    assert_eq!(fixed.finished, 84);
    assert!(fixed.role_changes.is_empty());
}

#[test]
fn shared_bursts_use_only_the_overflow_worker_and_preserve_other_streams() {
    let scenario: Scenario = toml::from_str(include_str!("../examples/shared-pool.toml")).unwrap();
    let run = scenario.run().unwrap();
    assert_eq!(run.finished, 380);
    assert_eq!(run.expired, 0);
    assert_eq!(run.groups["batch"].metrics.prefill_tokens, 170 * 2048);
    assert_eq!(run.groups["bulk"].metrics.output_tokens, 140 * 200);
    let changes = &run.role_changes;
    assert!(changes.iter().all(|c| c.replica == 5));
    assert_eq!(
        changes.first().unwrap().tier.as_ref().unwrap().as_str(),
        "interactive"
    );
    assert_eq!(
        changes.last().unwrap().tier.as_ref().unwrap().as_str(),
        "batch"
    );
}

#[test]
fn bounded_handoffs_prevent_parking_an_entire_burst_behind_busy_decoders() {
    let mut scenario: Scenario =
        toml::from_str(include_str!("../examples/shared-pool.toml")).unwrap();
    scenario.qos.rebalance.enabled = false;
    scenario.qos.groups[0].borrowing.queue_on_failover = false;
    let mut burst = scenario
        .streams
        .iter()
        .find(|s| s.tier == "interactive")
        .unwrap()
        .clone();
    burst.at_us = 0;
    burst.interval_us = 0;
    scenario.streams = vec![burst];
    let run = scenario.run().unwrap();
    assert_eq!(run.finished, 42);
    let parked = run.groups["interactive"].parked_handoff_peak;
    assert!(parked <= 2);
}

#[test]
fn queue_budget_excludes_compute_and_reports_expired_requests() {
    let mut scenario: Scenario = toml::from_str(include_str!("../examples/burst.toml")).unwrap();
    scenario.qos.rebalance.enabled = false;
    scenario.qos.groups[0].max_queue_wait_ms = Some(1);
    let run = scenario.run().unwrap();
    let expired = run.queue_timeouts["interactive"];
    assert!(expired > 0 && expired < 60);
    assert_eq!(run.groups["batch"].metrics.finished, 24);
    assert_eq!(run.finished + expired, 84);
    assert_eq!(run.unfinished, 0);
}
