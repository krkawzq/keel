use super::*;
use keel_router::router::{
    RecoveryAction, RecoveryStage, RequestFailureView, RequestRecoveryPolicy,
};

struct Reject;
impl RequestRecoveryPolicy for Reject {
    fn decide(&mut self, view: &RequestFailureView<'_>) -> RecoveryAction {
        assert_eq!(view.stage, RecoveryStage::Prefill);
        assert_eq!(view.offered, RecoveryAction::RetryPrefill);
        assert_eq!(view.retries, 0);
        assert_eq!(view.job.req_id, ReqId(1));
        assert_eq!(view.cluster.prefill_replicas().count(), 1);
        RecoveryAction::Fail
    }
}

#[test]
fn policy_veto_fails_once_and_releases_accounting() {
    let mut r =
        Router::new(default_policy(), RouterConfig::default()).with_request_recovery(Reject);
    let a = register(&mut r, "a", ReplicaRole::Prefill);
    let lost = r.cluster().replica(a).unwrap().node_id;
    assert!(
        r.submit_job(make_job(1, "fast", vec![1; 4], vec![17]))
            .accepted
    );
    r.step();
    let actions = r.take_actions();
    let RouterAction::RunPrefill { cmd, .. } = &actions[0] else {
        panic!()
    };
    register(&mut r, "b", ReplicaRole::Prefill);
    r.on_node_down(lost);
    r.on_node_down(lost);
    r.on_finish_lease(FinishLeaseMsg {
        req_id: ReqId(1),
        lease: cmd.lease,
        outputs: 0,
        output_keys: vec![],
        error: None,
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    assert_eq!(
        r.take_actions()
            .iter()
            .filter(|a| matches!(a, RouterAction::JobFailed { .. }))
            .count(),
        1
    );
    let usage = &r.admin_cluster_status().cache_usage[0];
    assert_eq!(
        (usage.admitted, usage.failed, usage.retries, usage.inflight),
        (1, 1, 0, 0)
    );
    assert!(!r.contains_request(ReqId(1)));
}

#[test]
fn hybrid_can_only_retry_before_link_acceptance() {
    let mut r = Router::new(
        default_policy(),
        RouterConfig {
            max_prefill_retries: 3,
            ..Default::default()
        },
    );
    let a = register(&mut r, "a", ReplicaRole::Hybrid);
    let lost = r.cluster().replica(a).unwrap().node_id;
    assert!(
        r.submit_job(make_job(2, "fast", vec![1; 4], vec![17]))
            .accepted
    );
    r.step();
    let b = register(&mut r, "b", ReplicaRole::Hybrid);
    r.on_node_down(lost);
    r.step();
    let dispatches: Vec<_> = r
        .take_actions()
        .into_iter()
        .filter_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } => Some(cmd),
            _ => None,
        })
        .collect();
    assert_eq!(dispatches.len(), 1);
    assert_eq!(dispatches[0].replica_id, b);
    assert!(dispatches[0].local.is_some());
    register(&mut r, "c", ReplicaRole::Hybrid);
    r.on_node_down(r.cluster().replica(b).unwrap().node_id);
    assert_eq!(r.prefill_queue_len(), 0);
    assert!(
        r.take_actions()
            .iter()
            .any(|a| matches!(a, RouterAction::JobFailed { .. }))
    );
}

fn lost_producer() -> (Router<DefaultRouterPolicy>, NodeId, LeaseId) {
    let mut r = Router::new(default_policy(), RouterConfig::default());
    let p = register(&mut r, "p", ReplicaRole::Prefill);
    let d = register(&mut r, "d", ReplicaRole::Decode);
    assert!(
        r.submit_job(make_job(3, "fast", vec![1; 6], vec![17]))
            .accepted
    );
    let actions = dispatch_with_worker_lead(&mut r);
    let lease = actions
        .iter()
        .find_map(|a| match a {
            RouterAction::PrepareDecode { cmd, .. } => Some(cmd.lease),
            _ => None,
        })
        .unwrap();
    register(&mut r, "spare", ReplicaRole::Prefill);
    r.on_node_down(r.cluster().replica(p).unwrap().node_id);
    let decoder = r.cluster().replica(d).unwrap().node_id;
    assert_eq!(r.prefill_queue_len(), 1);
    r.on_preparation_cancelled(ReqId(3), LeaseId(lease.0 + 1));
    r.step();
    assert!(
        !r.take_actions()
            .iter()
            .any(|a| matches!(a, RouterAction::RunPrefill { .. }))
    );
    (r, decoder, lease)
}

#[test]
fn direct_decode_commit_racing_with_producer_loss_prevents_replay() {
    let (mut r, _, lease) = lost_producer();
    let finish = FinishLeaseMsg {
        req_id: ReqId(3),
        lease,
        outputs: 2,
        output_keys: vec![],
        error: None,
        physical_depth: 0,
        confirmed_tokens: 0,
    };
    r.on_finish_lease(finish.clone());
    r.on_finish_lease(finish);
    r.on_preparation_cancelled(ReqId(3), lease);
    r.step();
    assert!(!r.contains_request(ReqId(3)));
    assert!(!r.take_actions().iter().any(|a| matches!(
        a,
        RouterAction::RunPrefill { .. } | RouterAction::JobFailed { .. }
    )));
    let usage = &r.admin_cluster_status().cache_usage[0];
    assert_eq!(
        (usage.commits, usage.completed, usage.failed, usage.inflight),
        (1, 1, 0, 0)
    );
}

#[test]
fn lost_decoder_or_generic_error_cannot_certify_non_activation() {
    for lost in [false, true] {
        let (mut r, d, lease) = lost_producer();
        if lost {
            r.on_node_down(d);
        } else {
            r.on_finish_lease(FinishLeaseMsg {
                req_id: ReqId(3),
                lease,
                outputs: 0,
                output_keys: vec![],
                error: Some("cancelled".into()),
                physical_depth: 0,
                confirmed_tokens: 0,
            });
        }
        r.on_preparation_cancelled(ReqId(3), lease);
        r.step();
        assert!(!r.contains_request(ReqId(3)));
        let actions = r.take_actions();
        assert_eq!(
            actions
                .iter()
                .filter(|a| matches!(a, RouterAction::JobFailed { .. }))
                .count(),
            1
        );
        assert!(
            !actions
                .iter()
                .any(|a| matches!(a, RouterAction::RunPrefill { .. }))
        );
    }
}

#[test]
fn failed_remote_fill_releases_shared_waiters_and_replans_after_cancel() {
    let mut r = Router::new(
        default_policy(),
        RouterConfig {
            min_gather_tokens: 0,
            ..Default::default()
        },
    );
    let first = register(&mut r, "first", ReplicaRole::Prefill);
    let src = r.cluster().replica(first).unwrap().node_id;
    assert!(
        r.submit_job(make_job(1, "fast", vec![1; 4], vec![17]))
            .accepted
    );
    r.step();
    let RouterAction::RunPrefill { cmd, .. } = r.take_actions().remove(0) else {
        panic!()
    };
    r.cache_mut().seal(cmd.lease, PageKey(17), &[]).unwrap();
    r.cancel_job(ReqId(1));
    r.on_finish_lease(FinishLeaseMsg {
        req_id: ReqId(1),
        lease: cmd.lease,
        outputs: 0,
        output_keys: vec![],
        error: None,
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    r.submit_command(src, keel_router::NodeCommand::Cordon)
        .unwrap();
    register(&mut r, "other", ReplicaRole::Prefill);
    for id in 2..=3 {
        assert!(
            r.submit_job(make_job(id, "fast", vec![1; 4], vec![17]))
                .accepted
        );
    }
    r.step();
    let actions = r.take_actions();
    let (id, lease, ticket) = actions
        .iter()
        .find_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } => {
                Some((cmd.job.req_id, cmd.lease, cmd.load_ticket?))
            }
            _ => None,
        })
        .unwrap();
    r.on_node_down(src);
    r.step();
    let failed = r.take_actions();
    assert!(failed.iter().any(
        |a| matches!(a, RouterAction::SharedLoadDone {msg,..} if msg.ticket == ticket && !msg.ok)
    ));
    assert!(
        failed
            .iter()
            .any(|a| matches!(a, RouterAction::CancelOnNode {msg,..} if msg.req_id == id))
    );
    assert!(
        !failed
            .iter()
            .any(|a| matches!(a, RouterAction::RunPrefill { .. }))
    );
    r.on_finish_lease(FinishLeaseMsg {
        req_id: id,
        lease,
        outputs: 0,
        output_keys: vec![],
        error: Some("cancelled".into()),
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    r.step();
    assert!(r.take_actions().iter().any(|a| matches!(a,RouterAction::RunPrefill {cmd,..} if cmd.job.req_id == id && cmd.lease != lease && cmd.matched_pages == 0)));
}
