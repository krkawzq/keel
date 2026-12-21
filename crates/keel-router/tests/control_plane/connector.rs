//! Native P/D ownership is tested through the same report stream and
//! dispatch acceptance used by embedded applications.
use super::*;
use keel_engine_protocol::{
    AttemptId, CacheAuthority, Continuation, ExecutionRole, ExecutionSpec, MovementKind,
    RequestOutcome, RequestUsage, ResumeSupport, RetainedHistory, TransferOp, TransferResult,
    TransferStatus,
};
use keel_router::{
    ReplicaId,
    wire::{ReplicaReport, RuntimeReport, StartRequest},
};

const REQ: ReqId = ReqId(9);

fn leased(role: ReplicaRole) -> ReplicaRegistration {
    let ReplicaRegistration::Private(mut reg) = native() else {
        unreachable!()
    };
    reg.role = role;
    let r = &mut reg.receipt;
    r.identity.prefix_fingerprint = "c".repeat(32);
    r.identity.handoff_fingerprint = "d".repeat(32);
    r.roles = vec![ExecutionRole::Produce, ExecutionRole::Consume];
    r.cache.authority = CacheAuthority::Leased;
    r.cache.supports_handoff = true;
    r.generation.exact_resume = true;
    r.movement.live_handoff = true;
    r.movement.kind = MovementKind::NativeConnector {
        name: "test".into(),
    };
    let ExecutionSpec::Request(spec) = &mut r.execution else {
        unreachable!()
    };
    spec.resume = ResumeSupport::ExactContinuation;
    ReplicaRegistration::Leased(reg)
}

fn request(r: &mut TestRouter) -> StartRequest {
    let [RouterAction::StartRequest { cmd, .. }] = &r.take_actions()[..] else {
        panic!("expected dispatch")
    };
    cmd.clone()
}

fn report(r: &mut TestRouter, replica: ReplicaId, event: RuntimeReport) {
    r.on_replica_report(ReplicaReport { replica, event });
}

fn terminal(r: &mut TestRouter, cmd: &StartRequest, outcome: RequestOutcome) {
    report(
        r,
        cmd.replica,
        RuntimeReport::Terminal {
            req: REQ,
            permit: cmd.permit,
            outcome,
            usage: RequestUsage {
                prompt_tokens: 1,
                generated_tokens: 1,
                cached_tokens: None,
                replayed_tokens: None,
            },
        },
    );
}

fn retired(r: &mut TestRouter, cmd: &StartRequest) {
    report(
        r,
        cmd.replica,
        RuntimeReport::Retired {
            req: REQ,
            permit: cmd.permit,
        },
    );
}

fn receipt(r: &mut TestRouter, op: TransferOp, status: TransferStatus) {
    let [RouterAction::Transfer { cmd, .. }] = &r.take_actions()[..] else {
        panic!("expected {op:?}")
    };
    let c = &cmd.command;
    assert_eq!(op, c.op);
    report(
        r,
        cmd.replica,
        RuntimeReport::Transfer(TransferResult {
            ticket: c.ticket,
            transfer_id: c.transfer_id,
            op,
            status,
            grant_gen: 1,
            manifest_digest: c.manifest_digest,
            bytes_transferred: 0,
            opaque_handle: vec![],
            failure: None,
            ext: vec![],
        }),
    );
}

fn pair(config: RouterConfig) -> (TestRouter, NodeId, NodeId, ReplicaId, ReplicaId) {
    let mut r = Router::new(defaults::default_policy(), config);
    let mut register = |name: &str, role| {
        let reply = r
            .register_node(
                register_req(name, None, vec![], vec![leased(role)]),
                None,
                None,
            )
            .unwrap();
        (reply.node_id, reply.replicas[0].replica_id)
    };
    let (src, p) = register("producer", ReplicaRole::Prefill);
    let (dst, d) = register("consumer", ReplicaRole::Decode);
    r.take_actions();
    assert!(
        r.submit_job(make_job(REQ.0, "model", vec![1], vec![]))
            .accepted
    );
    (r, src, dst, p, d)
}

fn begin() -> (TestRouter, NodeId, NodeId, ReplicaId, ReplicaId) {
    begin_with(Default::default())
}

fn begin_with(config: RouterConfig) -> (TestRouter, NodeId, NodeId, ReplicaId, ReplicaId) {
    let (mut r, src, dst, p, d) = pair(config);
    let cmd = request(&mut r);
    assert_eq!(cmd.replica, p);
    report(
        &mut r,
        p,
        RuntimeReport::Cut {
            permit: cmd.permit,
            cut: Continuation {
                attempt: AttemptId {
                    request_id: REQ.0.into(),
                    replica_incarnation: p.0,
                    dispatch_gen: cmd.permit as _,
                    ..Default::default()
                },
                prompt_len: 1,
                generated_g: 1,
                cursor_c: 1,
                protected_r: 0,
                original_budget: 16,
                pending_token: Some(2),
                pending_logprob: None,
                seed: 1,
                rng_algo: "test".into(),
                rng_state: 1,
                policy_digest: [0; 32],
                lookback_includes_pending: false,
                snapshots: vec![],
                history: RetainedHistory::Inline(vec![2]),
                ext: vec![],
            },
        },
    );
    terminal(&mut r, &cmd, RequestOutcome::ProducedCut);
    retired(&mut r, &cmd);
    receipt(&mut r, TransferOp::ReserveRead, TransferStatus::Ok);
    (r, src, dst, p, d)
}

fn finish_import(r: &mut TestRouter) {
    use TransferOp::*;
    for op in [ReserveWrite, Execute, Import, Activate, Release] {
        receipt(r, op, TransferStatus::Ok);
    }
}

fn activate(r: &mut TestRouter) -> StartRequest {
    finish_import(r);
    request(r)
}

fn active(r: &TestRouter, node: NodeId) -> u32 {
    r.admin_cluster_status()
        .nodes
        .iter()
        .find(|n| n.node_id == node)
        .unwrap()
        .active_requests
}

#[test]
fn released_source_can_exit_while_target_generates() {
    for lost in [false, true] {
        let (mut r, src, dst, p, d) = begin();
        let cmd = activate(&mut r);
        assert_eq!(cmd.replica, d);
        assert_eq!((active(&r, src), active(&r, dst)), (0, 1));
        if lost {
            report(&mut r, p, RuntimeReport::Lost);
        } else {
            r.on_node_down(src);
        }
        assert_eq!(r.available_permits(d), Some(1));
        assert!(r.contains_request(REQ));
        assert!(
            !r.take_actions()
                .iter()
                .any(|a| matches!(a, RouterAction::JobFailed { .. }))
        );
        terminal(&mut r, &cmd, RequestOutcome::Length);
        receipt(&mut r, TransferOp::Release, TransferStatus::Ok);
        assert!(r.contains_request(REQ));
        retired(&mut r, &cmd);
        assert_eq!(r.available_permits(d), Some(2));
        assert!(!r.contains_request(REQ));
    }
}

#[test]
fn pending_destination_and_unreleased_write_block_drain() {
    let (mut r, src, dst, p, d) = begin();
    assert_eq!((active(&r, src), active(&r, dst)), (1, 1));
    let cmd = activate(&mut r);
    terminal(&mut r, &cmd, RequestOutcome::Length);
    retired(&mut r, &cmd);
    assert_eq!(active(&r, dst), 1);
    assert!(
        !r.submit_job(make_job(REQ.0, "model", vec![1], vec![]))
            .accepted
    );
    receipt(&mut r, TransferOp::Release, TransferStatus::Quarantined);
    assert_eq!(r.available_permits(p), Some(2));
    assert_eq!(r.available_permits(d), Some(0));
    assert!(!r.contains_request(REQ));
    assert!(r.take_actions().is_empty());
}

#[test]
fn aborting_destination_retains_permit_across_released_source_loss() {
    let (mut r, src, dst, _, d) = begin();
    r.cancel_job(REQ);
    receipt(&mut r, TransferOp::ReserveWrite, TransferStatus::Ok);
    receipt(&mut r, TransferOp::Abort, TransferStatus::Ok);
    assert_eq!((active(&r, src), active(&r, dst)), (0, 1));
    r.on_node_down(src);
    assert!(r.contains_request(REQ));
    receipt(&mut r, TransferOp::Abort, TransferStatus::Ok);
    assert_eq!(r.available_permits(d), Some(2));
    assert!(!r.contains_request(REQ));
    assert!(r.take_actions().is_empty());
}

#[test]
fn consumer_loss_after_release_before_retirement_keeps_source_healthy() {
    let (mut r, _, _, p, d) = begin();
    let cmd = activate(&mut r);
    terminal(&mut r, &cmd, RequestOutcome::Length);
    receipt(&mut r, TransferOp::Release, TransferStatus::Ok);
    report(&mut r, d, RuntimeReport::Lost);
    assert_eq!(r.available_permits(p), Some(2));
    assert!(!r.contains_request(REQ));
    retired(&mut r, &cmd);
    assert!(r.take_actions().is_empty());
}

#[test]
fn advertised_connector_seats_require_transfer_headroom_and_exact_resume() {
    let ReplicaRegistration::Leased(p) = leased(ReplicaRole::Prefill) else {
        unreachable!()
    };
    let ReplicaRegistration::Leased(d) = leased(ReplicaRole::Decode) else {
        unreachable!()
    };
    let (mut p, mut d) = (p.receipt, d.receipt);
    p.generation.exact_resume = false;
    d.generation.exact_resume = false;
    assert!(!keel_scheduling::placement::continuation(&p, &d));
    d.limits.max_transfer_grants = 1;
    assert_eq!(keel_scheduling::placement::capacity(&d), 1);
    d.limits.max_unretired_tickets = 0;
    assert_eq!(keel_scheduling::placement::capacity(&d), 0);
}

fn timed_config(queue_timeout: Duration) -> RouterConfig {
    RouterConfig {
        queue_timeout,
        reclaim_interval: Duration::ZERO,
        heartbeat_timeout: None,
        ..Default::default()
    }
}

#[test]
fn native_queue_time_stops_at_publication() {
    let (mut r, _, _, _, _) = pair(timed_config(Duration::from_secs(10)));
    assert!(r.next_deadline().is_some());
    let cmd = request(&mut r);
    assert_eq!(cmd.remaining_ms, 0);
    assert!(r.next_deadline().is_none());
    assert!(r.contains_request(REQ));
}

#[test]
fn expired_native_prefill_never_reaches_the_engine() {
    let (mut r, _, _, p, d) = pair(timed_config(Duration::from_nanos(1)));
    r.step();
    assert!(!r.contains_request(REQ));
    assert_eq!(r.available_permits(p), Some(2));
    assert_eq!(r.available_permits(d), Some(2));
    let actions = r.take_actions();
    assert!(
        matches!(&actions[..],[RouterAction::JobFailed{msg,..}] if msg.error.kind==keel_protocol::ErrorKind::Timeout)
    );
    assert!(r.next_deadline().is_none());
}

#[test]
fn blocked_consumer_dispatch_times_out_and_releases_its_committed_grant() {
    let (mut r, _, _, p, d) = begin_with(timed_config(Duration::from_millis(100)));
    finish_import(&mut r);
    let deadline = r.next_deadline().expect("waiting for consumer admission");
    assert!(
        deadline.saturating_duration_since(std::time::Instant::now()) <= Duration::from_millis(100)
    );
    std::thread::sleep(deadline.saturating_duration_since(std::time::Instant::now()));
    r.step();
    assert!(r.contains_request(REQ));
    assert_eq!(r.available_permits(p), Some(2));
    assert_eq!(r.available_permits(d), Some(1));
    let mut failed = 0;
    let mut release = None;
    for action in r.take_actions() {
        match action {
            RouterAction::JobFailed { msg, .. } => {
                assert_eq!(msg.error.kind, keel_protocol::ErrorKind::Timeout);
                failed += 1;
            }
            RouterAction::Transfer { cmd, .. } => {
                assert_eq!(cmd.replica, d);
                assert_eq!(cmd.command.op, TransferOp::Release);
                assert!(release.replace(cmd.command).is_none());
            }
            _ => panic!("expired consumer should never start"),
        }
    }
    assert_eq!(failed, 1);
    let c = release.unwrap();
    report(
        &mut r,
        d,
        RuntimeReport::Transfer(TransferResult {
            ticket: c.ticket,
            transfer_id: c.transfer_id,
            op: c.op,
            status: TransferStatus::Ok,
            grant_gen: 1,
            manifest_digest: c.manifest_digest,
            bytes_transferred: 0,
            opaque_handle: vec![],
            failure: None,
            ext: vec![],
        }),
    );
    assert!(!r.contains_request(REQ));
    assert_eq!(r.available_permits(d), Some(2));
    assert!(r.next_deadline().is_none());
    assert!(r.take_actions().is_empty());
}

#[test]
fn producer_terminal_does_not_retire_the_stream_or_allow_request_id_reuse() {
    for cancel in [false, true] {
        let (mut r, src, dst, p, d) = pair(Default::default());
        let cmd = request(&mut r);
        if cancel {
            r.cancel_job(REQ);
            assert!(matches!(
                &r.take_actions()[..],
                [RouterAction::CancelOnNode { .. }]
            ));
        }
        let outcome = if cancel {
            RequestOutcome::Cancelled
        } else {
            RequestOutcome::Error
        };
        terminal(&mut r, &cmd, outcome);
        terminal(&mut r, &cmd, outcome);
        assert!(r.contains_request(REQ));
        assert_eq!(r.available_permits(p), Some(1));
        assert_eq!(r.available_permits(d), Some(2));
        assert_eq!((active(&r, src), active(&r, dst)), (1, 0));
        assert!(
            !r.submit_job(make_job(REQ.0, "model", vec![1], vec![]))
                .accepted
        );
        assert_eq!(r.take_actions().len(), usize::from(!cancel));
        retired(&mut r, &cmd);
        assert_eq!(r.available_permits(p), Some(2));
        assert!(!r.contains_request(REQ));
        assert!(
            r.submit_job(make_job(REQ.0, "model", vec![1], vec![]))
                .accepted
        );
        retired(&mut r, &cmd);
        assert!(r.contains_request(REQ));
    }
}

#[test]
fn peer_loss_before_reservation_does_not_quarantine_an_uninvolved_endpoint() {
    for lose_producer in [true, false] {
        let (mut r, src, dst, p, d) = pair(Default::default());
        let cmd = request(&mut r);
        if lose_producer {
            r.on_node_down(src);
            assert_eq!(r.available_permits(d), Some(2));
            assert!(!r.contains_request(REQ));
        } else {
            r.on_node_down(dst);
            assert_eq!(r.available_permits(p), Some(1));
            assert!(r.contains_request(REQ));
            assert!(
                r.take_actions()
                    .iter()
                    .any(|a| matches!(a,RouterAction::CancelOnNode{msg,..} if msg.req_id==REQ))
            );
            terminal(&mut r, &cmd, RequestOutcome::Cancelled);
            assert!(r.contains_request(REQ));
            retired(&mut r, &cmd);
            assert_eq!(r.available_permits(p), Some(2));
            assert!(!r.contains_request(REQ));
        }
    }
}

#[test]
fn cancelled_dispatch_and_replayed_rejection_do_not_revoke_a_new_permit() {
    let (mut r, _, _, p, _) = pair(Default::default());
    r.cancel_job(REQ);
    assert!(!r.contains_request(REQ));
    assert!(
        r.submit_job(make_job(REQ.0, "model", vec![1], vec![]))
            .accepted
    );
    let cmd = request(&mut r);
    report(
        &mut r,
        p,
        RuntimeReport::Rejected {
            req: REQ,
            permit: cmd.permit - 1,
        },
    );
    assert_eq!(r.available_permits(p), Some(1));
    assert!(r.contains_request(REQ));
    assert!(r.take_actions().is_empty());
}

#[test]
fn late_rejection_cannot_cancel_an_inflight_read_grant() {
    let (mut r, _, _, p, d) = begin();
    report(
        &mut r,
        p,
        RuntimeReport::Rejected {
            req: REQ,
            permit: 1,
        },
    );
    let cmd = activate(&mut r);
    assert_eq!(cmd.replica, d);
    terminal(&mut r, &cmd, RequestOutcome::Length);
    report(
        &mut r,
        d,
        RuntimeReport::Rejected {
            req: REQ,
            permit: cmd.permit,
        },
    );
    receipt(&mut r, TransferOp::Release, TransferStatus::Ok);
    assert!(r.contains_request(REQ));
    retired(&mut r, &cmd);
    assert!(!r.contains_request(REQ));
}

#[test]
fn peer_loss_can_race_a_published_producers_admission_rejection() {
    let (mut r, _, dst, p, _) = pair(Default::default());
    let cmd = request(&mut r);
    r.on_node_down(dst);
    assert!(r.contains_request(REQ));
    report(
        &mut r,
        p,
        RuntimeReport::Rejected {
            req: REQ,
            permit: cmd.permit,
        },
    );
    assert!(!r.contains_request(REQ));
    assert_eq!(r.available_permits(p), Some(2));
    assert_eq!(
        r.take_actions()
            .iter()
            .filter(|a| matches!(a, RouterAction::JobFailed { .. }))
            .count(),
        1
    );
}
