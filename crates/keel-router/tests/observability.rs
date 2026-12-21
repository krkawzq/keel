//! Exercise trace ownership, dispatch commitment and cancellation in one isolated collector.
mod fixtures;
use fixtures::{make_job, register_req, test_caps};
use keel_observability as obs;
use keel_router::{
    ReplicaRole, ReqId, Router, RouterAction, RouterConfig, defaults,
    wire::{FinishLeaseMsg, ManagedRegistration, ReplicaRegistration},
};

fn records(id: u128) -> Vec<obs::Record> {
    obs::query(obs::Query {
        view: obs::View::Detail,
        request_id: format!("{id:032x}"),
        ..Default::default()
    })
    .unwrap()
    .records
}

#[test]
fn trace_follows_the_live_owner_through_queue_dispatch_and_retirement() {
    let guard = obs::start(
        obs::Config {
            stderr: false,
            sample_ratio: 1.,
            ..Default::default()
        },
        "router-test",
        None,
    )
    .unwrap();
    let mut router = Router::new(defaults::default_policy(), RouterConfig::default());
    let mut job = make_job(1, "m", vec![1, 2], vec![]);
    job.trace_id = u128::MAX;
    job.tenant = b"private-tenant".to_vec();
    job.policy_meta = b"secret-payload".to_vec();
    assert!(router.submit_job(job.clone()).accepted);
    job.trace_id = 2;
    assert!(!router.submit_job(job.clone()).accepted);
    router.cancel_job(ReqId(1));
    guard.flush();
    let cancelled = records(u128::MAX);
    assert_eq!(
        cancelled.last().unwrap().fields["execution_outcome"],
        "cancelled"
    );
    assert_eq!(cancelled.last().unwrap().fields["attempts"], 0);
    assert!(cancelled.iter().any(|r| {
        r.fields
            .get("blocked_reason")
            .is_some_and(|reason| reason == "no_route")
    }));
    assert!(
        cancelled
            .iter()
            .any(|r| r.event == "router.cancel_requested")
    );
    let rejected = records(2);
    assert_eq!(rejected.len(), 1);
    assert_eq!(rejected[0].fields["error_code"], "duplicate_request_id");

    let registration = ReplicaRegistration::Managed(ManagedRegistration {
        base_slots_per_kind: vec![],
        active_slots_per_kind: vec![],
        receipt: None,
        role: ReplicaRole::Prefill,
        tier: None,
        ep_name: "p".into(),
        capabilities: test_caps("m", 2),
        slots_per_kind: vec![8],
        exports: vec![],
    });
    router
        .register_node(
            register_req("n", None, vec![], vec![registration.clone()]),
            None,
            None,
        )
        .unwrap();
    job.req_id = ReqId(3);
    job.trace_id = 3;
    assert!(router.submit_job(job).accepted);
    router.step();
    guard.flush();
    assert!(!records(3).iter().any(|r| r.event == "router.dispatched"));
    let cmd = router
        .take_actions()
        .into_iter()
        .find_map(|a| {
            if let RouterAction::RunPrefill { cmd, .. } = a {
                Some(cmd)
            } else {
                None
            }
        })
        .expect("transport accepted the request");
    router.cancel_job(cmd.job.req_id);
    guard.flush();
    assert!(!records(3).iter().any(|r| r.event == "router.lease_release"));
    let receipt = FinishLeaseMsg {
        req_id: cmd.job.req_id,
        lease: cmd.lease,
        outputs: 0,
        error: None,
        output_keys: vec![],
        physical_depth: 0,
        confirmed_tokens: 0,
    };
    router.on_finish_lease(receipt.clone());
    router.on_finish_lease(receipt);
    guard.flush();
    let events = records(3);
    for name in [
        "router.dispatched",
        "router.terminal",
        "router.lease_release",
        "router.fence_cleared",
    ] {
        assert_eq!(
            events.iter().filter(|r| r.event == name).count(),
            1,
            "{name}: {events:?}"
        );
    }
    assert!(events.iter().all(|r| r.req_id == "3"));
    let json = serde_json::to_string(&events).unwrap();
    assert!(!json.contains("private-tenant"));
    assert!(!json.contains("secret-payload"));

    // Loss of a producer after acceptance should expose both dispatches under
    // one trace. A late result for the withdrawn lease cannot settle its retry.
    router
        .register_node(
            register_req("replacement", None, vec![], vec![registration]),
            None,
            None,
        )
        .unwrap();
    let mut retry = make_job(4, "m", vec![3], vec![]);
    retry.trace_id = 4;
    assert!(router.submit_job(retry).accepted);
    let mut attempts = Vec::new();
    for i in 0..2 {
        router.step();
        let (node, cmd) = router
            .take_actions()
            .into_iter()
            .find_map(|a| {
                if let RouterAction::RunPrefill { node_id, cmd } = a {
                    Some((node_id, cmd))
                } else {
                    None
                }
            })
            .unwrap();
        attempts.push(cmd.lease);
        if i == 0 {
            router.on_node_down(node);
        }
    }
    assert_ne!(attempts[0], attempts[1]);
    router.on_finish_lease(FinishLeaseMsg {
        req_id: ReqId(4),
        lease: attempts[0],
        outputs: 0,
        error: Some("private diagnostic".into()),
        output_keys: vec![],
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    router.cancel_job(ReqId(4));
    guard.flush();
    let retry = records(4);
    assert_eq!(
        retry
            .iter()
            .filter(|r| r.event == "router.dispatched")
            .map(|r| r.fields["attempt"].as_u64().unwrap())
            .collect::<Vec<_>>(),
        vec![1, 2]
    );
    let end = retry
        .iter()
        .filter(|r| r.event == "router.terminal")
        .collect::<Vec<_>>();
    assert_eq!(end.len(), 1);
    assert_eq!(end[0].fields["execution_outcome"], "cancelled");
    assert_eq!(end[0].fields["attempts"], 2);
    assert_eq!(
        retry.iter().filter(|r| r.event == "router.retry").count(),
        1
    );
    let losses = obs::query(obs::Query {
        event: "router.retirement".into(),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(losses.records[0].fields["reason"], "peer_disconnected");
    assert_eq!(losses.records[0].fields["requests_retried"], 1);

    // Identical concurrent prompts keep one canonical writer. The losing
    // lease reports its first rejection once, including across replay.
    let mut r = Router::new(defaults::default_policy(), RouterConfig::default());
    let hybrid = ReplicaRegistration::Managed(ManagedRegistration {
        base_slots_per_kind: vec![],
        active_slots_per_kind: vec![],
        receipt: None,
        role: ReplicaRole::Hybrid,
        tier: Some(keel_router::TierId::new("fast")),
        ep_name: "h".into(),
        capabilities: test_caps("m", 4),
        slots_per_kind: vec![16],
        exports: vec![],
    });
    r.register_node(
        register_req("hybrid", None, vec![], vec![hybrid]),
        None,
        None,
    )
    .unwrap();
    for id in [10, 11] {
        let mut j = make_job(id, "m", vec![1; 32], vec![123, 124]);
        j.trace_id = u128::from(id);
        assert!(r.submit_job(j).accepted);
    }
    r.step();
    let cmds: Vec<_> = r
        .take_actions()
        .into_iter()
        .filter_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } => Some(cmd),
            _ => None,
        })
        .collect();
    assert_eq!(cmds.len(), 2);
    for cmd in &cmds {
        let seal = keel_router::wire::SealRangeMsg {
            req_id: cmd.job.req_id,
            lease: cmd.lease,
            epoch: 1,
            start_depth: 0,
            predecessor: None,
            predecessor_incarnation: None,
            pages: cmd.job.page_keys.iter().map(|&k| (k, vec![])).collect(),
            confirmed_tokens: 32,
            terminal: false,
        };
        r.on_seal_range(seal.clone());
        r.on_seal_range(seal);
        r.on_finish_lease(FinishLeaseMsg {
            req_id: cmd.job.req_id,
            lease: cmd.lease,
            outputs: 1,
            error: None,
            output_keys: vec![],
            physical_depth: 2,
            confirmed_tokens: 32,
        });
    }
    guard.flush();
    let win = records(cmds[0].job.trace_id);
    let lose = records(cmds[1].job.trace_id);
    let dispatch = win.iter().find(|r| r.event == "router.dispatched").unwrap();
    assert_eq!(dispatch.fields["directory_pages"], 0);
    assert_eq!(dispatch.fields["prefix_limit"], "none");
    assert_eq!(
        win.iter()
            .find(|r| r.event == "router.terminal")
            .unwrap()
            .fields["published_pages"],
        2
    );
    assert_eq!(
        lose.iter()
            .filter(|r| r.event == "router.seal_rejected")
            .count(),
        1
    );
    let terminal = lose.iter().find(|r| r.event == "router.terminal").unwrap();
    assert_eq!(terminal.fields["published_pages"], 0);
    assert_eq!(terminal.fields["first_rejected_page"], 0);
    assert_eq!(terminal.fields["seal_reject"], "CanonicalConflict");
}
