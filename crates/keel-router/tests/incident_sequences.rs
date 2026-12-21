//! Deterministic service incidents driven through Router's embedded control API.
//! Receipts, heartbeats and new arrivals are independently ordered.
mod fixtures;

use fixtures::{make_job, register_req, test_caps};
use keel_router::{
    PreprocessedJob, ReplicaId, ReplicaRole, ReqId, Router, RouterAction, RouterConfig, TierId,
    defaults::{DefaultRouterPolicy, default_policy},
    wire::{
        AdminReplicaRoleReq, FinishLeaseMsg, GrowLeaseReq, ManagedRegistration, NodeHeartbeatMsg,
        PrefillHandoffSentMsg, PrefillLeadTriggerMsg, ReplicaLoadReport, ReplicaRegistration,
        RunPrefillCmd, SetReplicaRoleCmd,
    },
};

type Service = Router<DefaultRouterPolicy>;
const SLOTS: u32 = 512;

fn register(s: &mut Service, name: &str, role: ReplicaRole) -> ReplicaId {
    let mut capabilities = test_caps("test", 32);
    capabilities
        .modes
        .push(keel_engine_protocol::ExecMode::ChunkedPrefill);
    let rep = ReplicaRegistration::Managed(ManagedRegistration {
        base_slots_per_kind: vec![],
        active_slots_per_kind: vec![],
        receipt: None,
        role,
        tier: role.can_decode().then(|| TierId::new("fast")),
        ep_name: name.into(),
        capabilities,
        slots_per_kind: vec![SLOTS],
        exports: vec![],
    });
    s.register_node(register_req(name, None, vec![], vec![rep]), None, None)
        .unwrap()
        .replicas[0]
        .replica_id
}

fn cluster() -> (Service, ReplicaId, ReplicaId) {
    let mut s = Router::new(default_policy(), RouterConfig::default());
    let p = register(&mut s, "p", ReplicaRole::Prefill);
    let d = register(&mut s, "d", ReplicaRole::Decode);
    (s, p, d)
}

fn run(s: &mut Service, id: u64) -> RunPrefillCmd {
    submit(
        s,
        make_job(id, "test", vec![id as u32; 17], vec![id.into()]),
    )
}

fn submit(s: &mut Service, job: PreprocessedJob) -> RunPrefillCmd {
    let id = job.req_id;
    assert!(s.submit_job(job).accepted);
    s.step();
    let actions = s.take_actions();
    assert_eq!(actions.len(), 1);
    let RouterAction::RunPrefill { cmd, .. } = actions.into_iter().next().unwrap() else {
        panic!("expected prefill")
    };
    assert_eq!(cmd.job.req_id, id);
    cmd
}

fn bind(s: &mut Service, cmd: &RunPrefillCmd, d: ReplicaId) -> PrefillHandoffSentMsg {
    s.on_prefill_lead_trigger(PrefillLeadTriggerMsg {
        req_id: cmd.job.req_id,
        replica_id: cmd.replica_id,
        prefill_lease: cmd.lease,
        computed_tokens: 0,
        remaining_tokens: cmd.job.tokens.len() as u32,
        ready_full_pages: 0,
        remaining_steps_est: 1,
    });
    let actions = s.take_actions();
    let [
        RouterAction::PrepareDecode { cmd: prepare, .. },
        RouterAction::BindDecodeTarget { cmd: target, .. },
    ] = actions.as_slice()
    else {
        panic!("expected a single matched reservation and binding")
    };
    assert_eq!(prepare.replica_id, d);
    assert_eq!(prepare.lease, target.decode_lease);
    assert_eq!(target.prefill_lease, cmd.lease);
    PrefillHandoffSentMsg {
        manifest: [0; 32],
        req_id: cmd.job.req_id,
        prefill_lease: cmd.lease,
        decode_lease: prepare.lease,
        sealed: vec![],
        sealed_pages: 0,
        ok: true,
        error: None,
        relay_commit: None,
    }
}

fn finish(sent: &PrefillHandoffSentMsg) -> FinishLeaseMsg {
    FinishLeaseMsg {
        req_id: sent.req_id,
        lease: sent.decode_lease,
        outputs: 1,
        physical_depth: 0,
        confirmed_tokens: 0,
        output_keys: vec![],
        error: None,
    }
}

fn switch(s: &mut Service, id: ReplicaId, role: ReplicaRole) -> u64 {
    s.request_role_change(AdminReplicaRoleReq {
        restart: false,
        replica_id: id,
        expected_generation: s.cluster().replica(id).unwrap().role_generation,
        role,
        tier: role.can_decode().then(|| TierId::new("fast")),
    })
    .unwrap()
}

fn switch_command(s: &mut Service, id: ReplicaId) -> SetReplicaRoleCmd {
    s.step();
    let actions = s.take_actions();
    assert_eq!(actions.len(), 1);
    let RouterAction::SetReplicaRole(cmd) = actions.into_iter().next().unwrap() else {
        panic!("expected role dispatch")
    };
    assert_eq!(cmd.replica_id, id);
    cmd
}

fn idle_report(s: &mut Service, id: ReplicaId) {
    let node = s
        .cluster()
        .node(s.cluster().replica(id).unwrap().node_id)
        .unwrap();
    s.apply_heartbeat(&NodeHeartbeatMsg {
        node_id: node.id,
        generation: node.assignment_generation,
        incarnation: node.incarnation,
        group_usage: vec![],
        preprocess: None,
        replicas: vec![ReplicaLoadReport {
            replica_id: id,
            healthy: true,
            free_kv_slots: SLOTS,
            ..Default::default()
        }],
        transfer_lanes: Default::default(),
    });
}

fn assert_pending(s: &mut Service, d: ReplicaId) {
    s.step();
    assert!(s.take_actions().is_empty());
    let rep = s.cluster().replica(d).unwrap();
    assert_eq!(rep.role, ReplicaRole::Decode);
    assert_eq!(rep.pending_role, Some(ReplicaRole::Prefill));
    assert!(rep.is_draining());
}

#[test]
fn idle_heartbeat_does_not_clear_mixed_old_reservations_or_serialize_other_decoders() {
    // These workers have no capability to redirect a published binding.
    // One request finishes before its producer, another activates and a
    // third waits for cancellation receipts on the same decoder.
    let (mut s, producer, d) = cluster();
    let mut bound = Vec::new();
    for id in 1..=3 {
        let p = run(&mut s, id);
        bound.push(bind(&mut s, &p, d));
    }
    let sibling = register(&mut s, "sibling", ReplicaRole::Decode);
    idle_report(&mut s, d);
    let rep = s.cluster().replica(d).unwrap();
    assert_eq!((rep.load.active_seqs, rep.reserved_seqs), (0, 3));
    let generation = switch(&mut s, d, ReplicaRole::Prefill);
    s.on_finish_lease(finish(&bound[0]));
    s.on_prefill_handoff_sent(bound[1].clone());
    s.cancel_job(bound[2].req_id);
    let cancellations = s.take_actions();
    let cancelled_peers: Vec<_> = cancellations
        .iter()
        .filter_map(|a| match a {
            RouterAction::CancelOnNode { msg, .. } if msg.req_id == bound[2].req_id => {
                msg.replica_id
            }
            _ => None,
        })
        .collect();
    assert_eq!(cancelled_peers.len(), 2);
    assert!(cancelled_peers.contains(&producer) && cancelled_peers.contains(&d));
    s.on_preparation_cancelled(bound[2].req_id, bound[2].decode_lease);
    idle_report(&mut s, d);
    assert_pending(&mut s, d);

    let peer_job = run(&mut s, 4);
    let peer = bind(&mut s, &peer_job, sibling);
    s.on_prefill_handoff_sent(peer.clone());
    s.on_finish_lease(finish(&peer));
    assert!(!s.contains_request(peer.req_id));
    s.on_prefill_handoff_sent(bound[0].clone());
    s.on_finish_lease(finish(&bound[1]));
    assert_pending(&mut s, d);
    let mut cancelled = bound[2].clone();
    cancelled.ok = false;
    cancelled.error = Some("cancelled".into());
    s.on_prefill_handoff_sent(cancelled);
    let cmd = switch_command(&mut s, d);
    assert_eq!(cmd.generation, generation);
    s.on_replica_role_applied(&cmd);
    assert_eq!(s.cluster().replica(d).unwrap().role, ReplicaRole::Prefill);
    assert_eq!(s.cache().live_lease_count(), 0);
    assert_eq!(s.active_count(), 0);
}

#[test]
fn stale_incarnation_and_duplicate_role_acks_cannot_reopen_a_draining_replica() {
    let (mut s, _, d) = cluster();
    switch(&mut s, d, ReplicaRole::Prefill);
    let forward = switch_command(&mut s, d);
    let mut stale = forward.clone();
    stale.incarnation.0 += 1;
    s.on_replica_role_applied(&stale);
    idle_report(&mut s, d);
    let rep = s.cluster().replica(d).unwrap();
    assert!(rep.is_draining());
    assert_eq!(rep.role, ReplicaRole::Decode);
    s.on_replica_role_applied(&forward);
    let generation = switch(&mut s, d, ReplicaRole::Decode);
    let back = switch_command(&mut s, d);
    s.on_replica_role_applied(&forward);
    assert!(s.cluster().replica(d).unwrap().is_draining());
    s.on_replica_role_applied(&back);
    s.on_replica_role_applied(&forward);
    s.on_replica_role_applied(&back);
    let rep = s.cluster().replica(d).unwrap();
    assert_eq!(
        (rep.role_generation, rep.role, rep.pending_role),
        (generation, ReplicaRole::Decode, None)
    );
    assert_eq!(
        s.cluster()
            .decode_replicas_in_tier(&TierId::new("fast"))
            .count(),
        1
    );
    let p = run(&mut s, 1);
    let sent = bind(&mut s, &p, d);
    s.on_prefill_handoff_sent(sent.clone());
    s.on_finish_lease(finish(&sent));
    assert_eq!(s.cache().live_lease_count(), 0);
}

#[test]
fn long_tail_growth_during_drain_cannot_charge_the_replacement() {
    let (mut s, _, d) = cluster();
    let mut job = make_job(1, "test", vec![1; 17], vec![1]);
    job.max_new_tokens = 6144;
    let pages = (job.tokens.len() as u32 + job.max_new_tokens)
        .div_ceil(s.cluster().replica(d).unwrap().capabilities.page_tokens);
    let cmd = submit(&mut s, job);
    let tail = bind(&mut s, &cmd, d);
    s.on_prefill_handoff_sent(tail.clone());
    let pool = s.cluster().replica(d).unwrap().workspace_pool;
    let first_page = SLOTS - s.cache().pool_available_min(pool).unwrap();
    let growth = GrowLeaseReq {
        req_id: tail.req_id,
        lease: tail.decode_lease,
        first_page,
        additional_pages: pages - first_page,
    };
    // A draining decoder still needs KV to reach its last token.
    switch(&mut s, d, ReplicaRole::Prefill);
    let reply = s.on_grow_lease(growth.clone());
    assert!(!reply.exhausted);
    assert_eq!(reply.granted[0].1.len(), growth.additional_pages as usize);
    for _ in 0..4 {
        assert_pending(&mut s, d);
        assert_eq!(s.on_grow_lease(growth.clone()), reply);
        assert_eq!(s.cache().pool_available_min(pool), Some(SLOTS - pages));
    }
    s.on_finish_lease(FinishLeaseMsg {
        outputs: 6144,
        ..finish(&tail)
    });
    let applied = switch_command(&mut s, d);
    s.on_replica_role_applied(&applied);
    assert!(s.on_grow_lease(growth).exhausted);
    assert_eq!(s.cache().pool_available_min(pool), Some(SLOTS));
    assert_eq!(s.cache().live_lease_count(), 0);
}

#[test]
fn producer_loss_during_drain_retries_once_and_discards_old_attempt_events() {
    let (mut s, p, d) = cluster();
    let cmd = run(&mut s, 1);
    let old = bind(&mut s, &cmd, d);
    let replacement = register(&mut s, "replacement", ReplicaRole::Prefill);
    let alternate = register(&mut s, "alternate", ReplicaRole::Decode);
    switch(&mut s, d, ReplicaRole::Prefill);
    let producer = s.cluster().replica(p).unwrap().node_id;
    s.on_node_down(producer);
    s.on_node_down(producer);
    let actions = s.take_actions();
    assert!(
        actions.iter().any(
            |a| matches!(a, RouterAction::CancelOnNode { msg, .. } if msg.req_id == old.req_id)
        )
    );
    assert!(
        !actions
            .iter()
            .any(|a| matches!(a, RouterAction::JobFailed { .. }))
    );
    assert_eq!(s.prefill_queue_len(), 1);
    assert_pending(&mut s, d);
    s.on_preparation_cancelled(old.req_id, old.decode_lease);
    let target = s.fence_target(producer).unwrap();
    assert!(s.confirm_io_stopped(target));
    s.step();
    let mut retry = None;
    let mut change = None;
    for action in s.take_actions() {
        match action {
            RouterAction::RunPrefill { cmd, .. } => assert!(retry.replace(cmd).is_none()),
            RouterAction::SetReplicaRole(cmd) => assert!(change.replace(cmd).is_none()),
            other => panic!("unexpected action {other:?}"),
        }
    }
    let retry = retry.unwrap();
    assert_eq!(retry.replica_id, replacement);
    assert_eq!(retry.job.req_id, old.req_id);
    assert_ne!(retry.lease, old.prefill_lease);
    s.on_replica_role_applied(&change.unwrap());
    let current = bind(&mut s, &retry, alternate);
    for _ in 0..2 {
        s.on_finish_lease(finish(&old));
        s.on_preparation_cancelled(old.req_id, old.decode_lease);
        s.on_prefill_handoff_sent(old.clone());
        assert_eq!(s.cluster().replica(alternate).unwrap().reserved_seqs, 1);
        assert!(s.take_actions().is_empty());
    }
    s.on_prefill_handoff_sent(current.clone());
    s.on_finish_lease(finish(&current));
    assert_eq!(s.cache().live_lease_count(), 0);
    assert!(!s.contains_request(old.req_id));
    assert_eq!(s.prefill_queue_len(), 0);
}

#[test]
fn cancelled_queue_burst_under_workspace_pressure_reopens_after_the_owner_finishes() {
    let (mut s, p, d) = cluster();
    let job = make_job(1, "test", vec![1; 8192], (1000..1512).collect());
    let first = submit(&mut s, job);
    let pool = s.cluster().replica(p).unwrap().workspace_pool;
    let available = s.cache().pool_available_min(pool).unwrap();
    assert!(available > 0);
    assert_eq!(SLOTS - available, first.page_tables[0].1.len() as u32);
    let grow = GrowLeaseReq {
        req_id: first.job.req_id,
        lease: first.lease,
        first_page: SLOTS - available,
        additional_pages: available,
    };
    assert!(!s.on_grow_lease(grow.clone()).exhausted);
    assert_eq!(s.cache().pool_available_min(pool), Some(0));
    for id in 2..=129 {
        assert!(
            s.submit_job(make_job(id, "test", vec![id as u32; 17], vec![id.into()]))
                .accepted
        );
    }
    for cycle in 0..4 {
        s.step();
        assert!(s.take_actions().is_empty());
        for i in 0..32 {
            let id = 2 + cycle + 4 * i;
            if id != 65 {
                s.cancel_job(ReqId(id));
            }
        }
    }
    assert_eq!(s.prefill_queue_len(), 1);
    s.cancel_job(first.job.req_id);
    assert!(matches!(
        s.take_actions().as_slice(),
        [RouterAction::CancelOnNode { msg, .. }] if msg.req_id == first.job.req_id
    ));
    s.on_finish_lease(FinishLeaseMsg {
        req_id: first.job.req_id,
        lease: first.lease,
        outputs: 0,
        error: Some("cancelled".into()),
        physical_depth: 0,
        confirmed_tokens: 0,
        output_keys: vec![],
    });
    assert!(s.on_grow_lease(grow).exhausted);
    s.step();
    let actions = s.take_actions();
    let [RouterAction::RunPrefill { cmd, .. }] = actions.as_slice() else {
        panic!("surviving request not admitted after lease release")
    };
    assert_eq!(cmd.job.req_id, ReqId(65));
    let sent = bind(&mut s, cmd, d);
    s.on_prefill_handoff_sent(sent.clone());
    s.on_finish_lease(finish(&sent));
    assert_eq!(s.cache().live_lease_count(), 0);
    assert_eq!(s.prefill_queue_len(), 0);
    assert_eq!(s.active_count(), 0);
}

#[test]
fn late_role_ack_after_node_loss_cannot_mutate_a_same_name_replacement() {
    let (mut s, _, d) = cluster();
    switch(&mut s, d, ReplicaRole::Prefill);
    let old = switch_command(&mut s, d);
    s.on_node_down(old.node_id);
    assert!(
        s.take_actions()
            .iter()
            .all(|a| matches!(a, RouterAction::RegionFailed { .. }))
    );
    let replacement = register(&mut s, "d", ReplicaRole::Decode);
    assert_ne!(d, replacement);
    switch(&mut s, replacement, ReplicaRole::Prefill);
    let current = switch_command(&mut s, replacement);
    assert_eq!(old.generation, current.generation);
    s.on_replica_role_applied(&old);
    let live = s.cluster().replica(replacement).unwrap();
    assert_eq!(live.role, ReplicaRole::Decode);
    assert_eq!(live.pending_role, Some(ReplicaRole::Prefill));
    s.on_replica_role_applied(&current);
    s.on_replica_role_applied(&old);
    let live = s.cluster().replica(replacement).unwrap();
    assert_eq!(live.role, ReplicaRole::Prefill);
    assert_eq!(live.pending_role, None);
    assert_eq!(
        s.cluster()
            .decode_replicas_in_tier(&TierId::new("fast"))
            .count(),
        0
    );
}

#[test]
fn cancelled_reservations_require_both_receipts_in_every_order() {
    // Exercise every order of two independent pairs of terminal receipts.
    for a in 0..4 {
        for b in 0..4 {
            for c in 0..4 {
                if a == b || b == c || c == a {
                    continue;
                }
                check_cancellation_order([a, b, c, 6 - a - b - c]);
            }
        }
    }
}

fn check_cancellation_order(order: [usize; 4]) {
    let (mut s, _, d) = cluster();
    let mut pairs = Vec::new();
    for id in 1..=2 {
        let p = run(&mut s, id);
        let mut sent = bind(&mut s, &p, d);
        sent.ok = false;
        sent.error = Some("cancelled".into());
        pairs.push(sent);
    }
    switch(&mut s, d, ReplicaRole::Prefill);
    for pair in &pairs {
        s.cancel_job(pair.req_id);
    }
    let cancellations = s.take_actions();
    assert_eq!(cancellations.len(), 4);
    for (index, receipt) in order.into_iter().enumerate() {
        let pair = &pairs[receipt / 2];
        for _ in 0..2 {
            if receipt % 2 == 0 {
                s.on_prefill_handoff_sent(pair.clone());
            } else {
                s.on_preparation_cancelled(pair.req_id, pair.decode_lease);
            }
        }
        if index < 3 {
            assert_pending(&mut s, d);
        }
    }
    let command = switch_command(&mut s, d);
    s.on_replica_role_applied(&command);
    assert_eq!(s.cache().live_lease_count(), 0);
    assert_eq!(s.active_count(), 0);
    assert_eq!(s.cluster().replica(d).unwrap().effective_seqs(), 0);
}

#[test]
fn rejected_role_metadata_restores_dispatch_without_acknowledging_the_target() {
    let (mut s, _, d) = cluster();
    let prior = s.cluster().replica(d).unwrap().role_generation;
    switch(&mut s, d, ReplicaRole::Prefill);
    let command = switch_command(&mut s, d);
    // A projection without its matching registration is incomplete.
    let mut invalid = command.clone();
    invalid.capabilities = Some(test_caps("test", 32));
    s.on_replica_role_applied(&invalid);
    s.on_replica_role_applied(&command);
    let decoder = s.cluster().replica(d).unwrap();
    assert_eq!(decoder.role_generation, prior);
    assert_eq!(decoder.role, ReplicaRole::Decode);
    assert!(!decoder.is_draining());
    let p = run(&mut s, 1);
    let sent = bind(&mut s, &p, d);
    s.on_prefill_handoff_sent(sent.clone());
    s.on_finish_lease(finish(&sent));
    assert_eq!(s.cache().live_lease_count(), 0);
}

#[test]
fn recall_keeps_the_only_decoder_until_its_bound_job_finishes() {
    let (mut s, _, d) = cluster();
    let p = run(&mut s, 1);
    let binding = bind(&mut s, &p, d);
    switch(&mut s, d, ReplicaRole::Prefill);
    assert_pending(&mut s, d);
    s.on_prefill_handoff_sent(binding.clone());
    assert_pending(&mut s, d);
    s.on_finish_lease(finish(&binding));
    let applied = switch_command(&mut s, d);
    s.on_replica_role_applied(&applied);
    assert_eq!(s.cluster().replica(d).unwrap().role, ReplicaRole::Prefill);
    assert_eq!(s.cache().live_lease_count(), 0);
}

#[test]
fn strict_pool_admission_sheds_uncompiled_declarations_only() {
    use keel_engine_protocol::{
        ConstraintActivation, ConstraintFormat, StdConstraint, generation::GenerationOptions,
    };
    let (mut router, _, _) = cluster();
    router.set_require_compiled_constraints(true);
    let mut job = make_job(500, "test", vec![1; 32], vec![1]);
    let plain = job.clone();
    job.engine_extra = GenerationOptions {
        constraint: Some(StdConstraint {
            format: ConstraintFormat::JsonObject,
            activation: ConstraintActivation::Immediate,
            trigger_token_ids: Vec::new(),
            bound_token_id: None,
            payload: String::new(),
            digest: [0; 16],
            fallback: None,
        }),
        ..Default::default()
    }
    .encode()
    .unwrap()
    .into();
    let denied = router.submit_job(job);
    assert!(!denied.accepted);
    assert_eq!(
        denied.reject_error.unwrap().code,
        "constraint_program_required"
    );
    assert!(router.submit_job(plain).accepted);
}
