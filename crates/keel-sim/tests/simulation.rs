#![cfg(feature = "simulation")]
use keel_qos::{
    Capacity, GroupConfig, Worker,
    cost::{ComputeProfile, CostModel, DecodeWork, PrefillWork},
};
use keel_sim::{Scenario, WorkerProfile};
use std::sync::Arc;

fn scenario() -> Scenario {
    toml::from_str(
        r#"
duration_us = 50000
page_tokens = 4
batch_tokens = 64
max_seqs = 1
prefill_replicas = 1
decode_tiers = ["text"]
[cost.default]
prefill_ns_per_token = 1000
decode_step_us = 5000
decode_member_us = 0
kv_ns_per_token = 0
[[qos.groups]]
tier = "text"
decode.handoff_backlog_per_replica = 0
[[streams]]
tier = "text"
count = 2
prompt = 16
output = 1
"#,
    )
    .unwrap()
}

#[test]
fn one_token_jobs_release_the_window_immediately_and_the_horizon_is_inclusive() {
    let mut s = scenario();
    s.duration_us = 32;
    let result = s.run().unwrap();
    assert_eq!((result.finished, result.elapsed_us), (2, 32));
    let metrics = &result.groups["text"].metrics;
    assert_eq!(
        (metrics.ttft_us_p50, metrics.ttft_us_p99),
        (Some(16), Some(32))
    );
    assert_eq!((metrics.tpot_us_p99, metrics.tpot_samples), (None, 0));
    assert_eq!(metrics.queue_wait_us_p99, Some(16));
    s.duration_us = 31;
    let result = s.run().unwrap();
    assert_eq!((result.finished, result.unfinished), (1, 1));
    assert_eq!(result.groups["text"].metrics.prefill_tokens, 16);
}

#[test]
fn queue_deadline_excludes_compute_and_precedes_same_tick_admission() {
    let mut s = scenario();
    s.qos.groups[0].max_queue_wait_ms = Some(1);
    s.cost.default.prefill_ns_per_token = 62_500;
    let result = s.run().unwrap();
    assert_eq!(
        (result.finished, result.expired, result.unfinished),
        (1, 1, 0)
    );
    assert_eq!(result.groups["text"].expired_prefill, 1);
    assert_eq!(result.groups["text"].metrics.queue_wait_us_p99, Some(0));
    s.streams[0].output = 2;
    s.qos.groups[0].decode.handoff_backlog_per_replica = 1;
    s.qos.groups[0].max_queue_wait_ms = Some(2);
    let result = s.run().unwrap();
    assert_eq!(result.groups["text"].expired_decode, 1);
    assert_eq!(result.groups["text"].metrics.output_tokens, 2);
    assert_eq!(result.groups["text"].metrics.latency_us_p99, Some(6000));
}

#[test]
fn sparse_and_burst_workloads_use_bounded_queue_capacity() {
    let mut s = scenario();
    s.streams[0].count = u32::MAX;
    s.max_prefill_queue_bytes = Some(2 * (16 * 4 + 4 * 16));
    let result = s.run().unwrap();
    assert_eq!(result.rejected, u32::MAX as usize - 2);
    assert_eq!(result.finished, 2);
    assert_eq!(result.groups["text"].metrics.queue_peak, 2);
    s.streams[0].count = 2;
    s.streams[0].interval_us = 1_000_000_000_000;
    s.duration_us = s.streams[0].interval_us + 16;
    let r = s.run().unwrap();
    assert_eq!(r.finished, 2);
    assert_eq!(r.groups["text"].metrics.ttft_us_p99, Some(16));
}

#[test]
fn other_tiers_keep_their_reserved_count_and_bytes() {
    let mut s = scenario();
    s.qos.groups.push(GroupConfig {
        tier: "second".into(),
        priority: 1,
        ..Default::default()
    });
    s.decode_tiers.push("second".into());
    s.qos.groups[1].queue.reserve_requests = 1;
    s.qos.groups[1].queue.reserve_bytes = 128;
    s.max_prefill_queue_bytes = Some(256);
    s.max_prefill_queue_requests = Some(2);
    let mut r = s.streams[0].clone();
    r.tier = "second".into();
    r.count = 1;
    s.streams.push(r);
    let result = s.run().unwrap();
    assert_eq!(result.groups["text"].rejected, 1);
    assert_eq!(result.groups["second"].rejected, 0);
    assert_eq!((result.finished, result.requests), (2, 3));
    s.max_prefill_queue_bytes = Some(127);
    assert!(s.run().is_err());
}

#[test]
fn heterogeneous_workers_and_stateful_models_apply_per_run() {
    let mut s = scenario();
    s.prefill_replicas = 2;
    s.decode_tiers.push("text".into());
    s.worker_profiles.push(WorkerProfile {
        replica: 1,
        tp: Some(2),
        pp: Some(2),
        dcp: Some(2),
        axes: [("experts".to_owned(), 4)].into(),
        device: Some("cpu".into()),
        ..Default::default()
    });
    s.cost.profiles.push(keel_qos::cost::ProfileRule {
        tp: Some(2),
        pp: Some(2),
        dcp: Some(2),
        axes: [("experts".to_owned(), 4)].into(),
        device: Some("cpu".into()),
        profile: ComputeProfile {
            prefill_ns_per_token: 2000,
            ..Default::default()
        },
        ..Default::default()
    });
    s.streams[0].output = 2;
    let plain = s.run().unwrap();
    let m = &plain.groups["text"].metrics;
    assert_eq!((m.ttft_us_p50, m.ttft_us_p99), (Some(16), Some(32)));
    #[derive(Debug)]
    struct Model;
    impl CostModel for Model {
        fn prefill_us(&self, _: PrefillWork<'_>, base: u64) -> u64 {
            base * 3
        }
        fn decode_step_us(&self, _: DecodeWork<'_>, _: u64) -> u64 {
            40
        }
    }
    let run = s
        .simulation()
        .unwrap()
        .with_cost_model(Arc::new(Model))
        .with_capacity_model(|_: &Worker, _: &GroupConfig, _: ComputeProfile| Capacity {
            normal: 1,
            peak: 1,
        })
        .run()
        .unwrap();
    let metrics = &run.groups["text"].metrics;
    assert_eq!(
        (metrics.ttft_us_p50, metrics.ttft_us_p99),
        (Some(48), Some(96))
    );
    assert_eq!(metrics.tpot_us_p50, Some(40));
    assert_eq!(plain, s.run().unwrap());
    s.worker_profiles.push(s.worker_profiles[0].clone());
    assert!(s.run().is_err());
}

#[test]
fn decode_deadline_starts_at_handoff_and_excludes_prefill_work() {
    let mut s = scenario();
    s.streams[0].output = 3;
    s.streams[0].interval_us = 1600;
    s.qos.groups[0].decode.handoff_backlog_per_replica = 1;
    s.cost.default.prefill_ns_per_token = 100_000;
    s.queue_timeout_us = 1000;
    let run = s.run().unwrap();
    let text = &run.groups["text"];
    assert_eq!(
        (
            text.expired_prefill,
            text.expired_decode,
            text.metrics.finished
        ),
        (0, 1, 1)
    );
    assert_eq!(text.metrics.ttft_us_p50, Some(1600));
    s.queue_timeout_us = 0;
    assert_eq!(s.run().unwrap().finished, 2);
}
