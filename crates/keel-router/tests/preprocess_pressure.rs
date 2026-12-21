//! Cross-worker selection is advisory. Only the selected worker admits work.
#[allow(dead_code)]
mod fixtures;

use fixtures::register_req;
use keel_router::{
    HeartbeatOutcome, NodeId, Router, RouterConfig,
    defaults::{DefaultRouterPolicy, default_policy},
    wire::{
        LocatePreprocessReq, NodeHeartbeatMsg, PreprocessLoadReport, PreprocessPressure,
        PreprocessWorkerInfo,
    },
};
use std::collections::HashMap;

type Service = Router<DefaultRouterPolicy>;

fn fleet(widths: &[u32]) -> (Service, Vec<NodeId>) {
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let ids = widths
        .iter()
        .enumerate()
        .map(|(i, &cpu_cores)| {
            let worker = PreprocessWorkerInfo {
                ep_name: "preprocess".into(),
                models: vec!["a".into()],
                cpu_cores,
                stash_capacity_bytes: 1 << 28,
            };
            router
                .register_node(
                    register_req(&format!("worker-{i}"), Some(worker), vec![], vec![]),
                    None,
                    None,
                )
                .unwrap()
                .node_id
        })
        .collect();
    (router, ids)
}

fn job() -> LocatePreprocessReq {
    LocatePreprocessReq {
        tier: Default::default(),
        model_id: Some("a".into()),
        body_bytes: 2048,
        has_media_hint: false,
        affinity_key: None,
        gateway_proc: "edge".into(),
    }
}

fn report(node_id: NodeId, pressure: PreprocessPressure) -> NodeHeartbeatMsg {
    NodeHeartbeatMsg {
        generation: 0,
        group_usage: vec![],
        node_id,
        preprocess: Some(PreprocessLoadReport {
            pressure,
            ..Default::default()
        }),
        replicas: vec![],
        incarnation: Default::default(),
        transfer_lanes: Default::default(),
    }
}

#[test]
fn unconfirmed_work_distributes_bursts_and_rotates_idle_ties() {
    for width in [16, 24, 32] {
        let (mut router, ids) = fleet(&[width; 10]);
        let mut count = HashMap::<NodeId, usize>::new();
        let job = job();
        for _ in 0..32 {
            for _ in 0..101 {
                let id = router.locate_preprocess(&job).unwrap().worker_node;
                *count.entry(id).or_default() += 1;
            }
            for &id in &ids {
                assert_eq!(
                    router.apply_heartbeat(&report(id, Default::default())),
                    HeartbeatOutcome::Accepted
                );
            }
        }
        assert_eq!(count.len(), 10);
        assert!(
            count.values().all(|&n| (322..=325).contains(&n)),
            "{count:?}"
        );
    }
}

#[test]
fn burst_shares_follow_width_and_debit_large_media() {
    let (mut router, ids) = fleet(&[8, 24]);
    let job = job();
    let wide = (0..128)
        .filter(|_| router.locate_preprocess(&job).unwrap().worker_node == ids[1])
        .count();
    assert!((95..=97).contains(&wide));
    let (mut router, ids) = fleet(&[16, 16]);
    let media = LocatePreprocessReq {
        body_bytes: u64::MAX,
        has_media_hint: true,
        ..job.clone()
    };
    let first = router.locate_preprocess(&media).unwrap().worker_node;
    for _ in 0..10 {
        assert_ne!(router.locate_preprocess(&job).unwrap().worker_node, first);
    }
    let mut old = report(first, Default::default());
    old.generation = 1;
    assert_eq!(
        router.apply_heartbeat(&old),
        HeartbeatOutcome::IgnoredGeneration
    );
    assert_ne!(router.locate_preprocess(&job).unwrap().worker_node, first);
    old.generation = 0;
    assert_eq!(router.apply_heartbeat(&old), HeartbeatOutcome::Accepted);
    assert_eq!(router.locate_preprocess(&job).unwrap().worker_node, first);
    assert!(ids.contains(&first));
}

#[test]
fn local_and_affinity_yield_to_recent_pressure_but_a_lone_worker_remains_eligible() {
    let (mut router, ids) = fleet(&[8, 8]);
    let job = LocatePreprocessReq {
        gateway_proc: "worker-0".into(),
        ..job()
    };
    for affinity_key in [None, Some(91)] {
        let job = LocatePreprocessReq {
            affinity_key,
            ..job.clone()
        };
        for pressure in [
            PreprocessPressure {
                cpu_busy_permille: 950,
                ..Default::default()
            },
            PreprocessPressure {
                queued_tasks: 8,
                ..Default::default()
            },
            PreprocessPressure {
                queue_wait_us: 5000,
                service_us: 7000,
                ..Default::default()
            },
            PreprocessPressure {
                compiler_workers: 4,
                compiler_running: 4,
                compiler_queued: 2,
                ..Default::default()
            },
            PreprocessPressure {
                compiler_workers: 4,
                compiler_recovering: 4,
                ..Default::default()
            },
            PreprocessPressure {
                compiler_workers: 1,
                compiler_running: u32::MAX,
                compiler_queued: u32::MAX,
                compiler_recovering: u32::MAX,
                queued_tasks: u32::MAX,
                queue_wait_us: u32::MAX,
                cpu_busy_permille: u32::MAX,
                service_us: u32::MAX,
            },
        ] {
            for &id in &ids {
                router.apply_heartbeat(&report(id, Default::default()));
            }
            let preferred = router.locate_preprocess(&job).unwrap().worker_node;
            assert_eq!(
                router.apply_heartbeat(&report(preferred, pressure)),
                HeartbeatOutcome::Accepted
            );
            let other = router.locate_preprocess(&job).unwrap().worker_node;
            assert_ne!(other, preferred);
            router
                .cluster_mut()
                .preprocess_worker_mut(other)
                .unwrap()
                .draining = true;
            assert_eq!(
                router.locate_preprocess(&job).unwrap().worker_node,
                preferred
            );
            router
                .cluster_mut()
                .preprocess_worker_mut(other)
                .unwrap()
                .draining = false;
            for &id in &ids {
                router.apply_heartbeat(&report(id, Default::default()));
            }
            assert_eq!(
                router.locate_preprocess(&job).unwrap().worker_node,
                preferred
            );
        }
    }
}

#[test]
fn avoidance_is_per_call_and_never_escapes_model_or_health_checks() {
    let (mut router, ids) = fleet(&[16, 16]);
    let job = LocatePreprocessReq {
        gateway_proc: "worker-0".into(),
        ..job()
    };
    assert_eq!(
        router
            .locate_preprocess_away(&job, Some("worker-0"))
            .unwrap()
            .worker_node,
        ids[1]
    );
    assert_eq!(router.locate_preprocess(&job).unwrap().worker_node, ids[0]);
    router
        .cluster_mut()
        .preprocess_worker_mut(ids[1])
        .unwrap()
        .healthy = false;
    assert_eq!(
        router
            .locate_preprocess_away(&job, Some("worker-0"))
            .unwrap()
            .worker_node,
        ids[0]
    );
    router
        .cluster_mut()
        .preprocess_worker_mut(ids[0])
        .unwrap()
        .draining = true;
    assert!(
        router
            .locate_preprocess_away(&job, Some("worker-0"))
            .is_none()
    );
}
