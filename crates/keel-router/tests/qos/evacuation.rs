//! Exercise the Router's complete ownership transfer while every request stays live.
//! A peer replies only to commands the embedded consumer has accepted for delivery.
use super::*;
use keel_engine_protocol::elastic::{CutPhase, CutSummary, PendingSample};
use keel_router::{
    LeaseId,
    wire::{
        AdminReplicaRoleReq, FreezeMoveDone, FreezeMoveReq, ImportMoveDone, MoveCommand,
        MoveReceipt, RunPrefillCmd,
    },
};
use std::collections::HashMap;
use std::time::Instant;

type Service = Router<DefaultRouterPolicy>;
type Leases = HashMap<ReqId, LeaseId>;

fn change(r: &mut Service, replica_id: ReplicaId, role: ReplicaRole) {
    r.request_role_change(AdminReplicaRoleReq {
        replica_id,
        expected_generation: r.cluster().replica(replica_id).unwrap().role_generation,
        restart: false,
        role,
        tier: role.can_decode().then(|| TierId::new("fast")),
    })
    .unwrap();
}

fn frozen(req: FreezeMoveReq) -> MoveReceipt {
    let phase = if req.prompt {
        CutPhase::Prompt
    } else {
        CutPhase::Generation
    };
    // Simulate one token of progress between consecutive owner changes.
    let cursor = if req.prompt { 2 } else { 5 } + (req.key.owner_epoch - 1);
    assert!(req.min_cursor <= cursor);
    MoveReceipt::Frozen(FreezeMoveDone {
        key: req.key,
        cut: CutSummary {
            prompt_len: 5,
            generated_count: if req.prompt {
                0
            } else {
                req.key.owner_epoch as u32
            },
            kv_cursor: cursor,
            protected_end: 0,
            pending_sample: (!req.prompt).then_some(PendingSample {
                token: 99,
                score: None,
            }),
            phase,
            state_digest: [7; 32],
        },
        directive: Default::default(),
        digest: [req.key.sequence as u8; 32],
        sealed_seq: (!req.prompt).then_some(req.key.owner_epoch),
        descriptor: vec![1],
        payload_digest: [2; 32],
        payload_bytes: 4,
        bytes: 4,
        direct: vec![],
    })
}

fn finish(r: &mut Service, req_id: ReqId, lease: LeaseId, outputs: u32) {
    r.on_finish_lease(FinishLeaseMsg {
        req_id,
        lease,
        outputs,
        physical_depth: 0,
        confirmed_tokens: 0,
        output_keys: vec![],
        error: None,
    });
}

// The incoming map covers running leases. Reservations belong to prompts
// that have not yet published a final handoff and stay on their producer.
fn evacuate(
    r: &mut Service,
    from: ReplicaId,
    to: ReplicaId,
    owners: &Leases,
    mut reserved: Leases,
    credits: u32,
) -> Leases {
    let live = r.active_count();
    let prompt = r.cluster().replica(from).unwrap().role == ReplicaRole::Prefill;
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut installed = Leases::new();
    let mut writers = HashSet::new();
    let mut retired = HashSet::new();
    let mut attempts = HashSet::new();
    let mut declined = None;
    let mut slow_retirement = None;
    loop {
        assert!(
            Instant::now() < deadline,
            "stalled at {} imports, {} unreleased, {} moves",
            installed.len(),
            reserved.len(),
            r.moving_requests()
        );
        assert_eq!(r.active_count(), live);
        assert!(r.moving_requests() <= credits as usize);
        let actions = r.take_actions();
        if actions.is_empty() {
            r.step();
            if installed.len() == owners.len()
                && reserved.is_empty()
                && let Some(id) = slow_retirement.take()
            {
                // Other owners must progress past a delayed source fence, but
                // the replica cannot switch until the final old lease retires.
                assert!(r.take_actions().is_empty());
                assert_eq!(r.cache().live_lease_count(), live + 1);
                finish(r, id, owners[&id], 0);
            } else {
                std::thread::sleep(Duration::from_millis(1));
            }
            continue;
        }
        for action in actions.into_iter().rev() {
            match action {
                RouterAction::Elastic(cmd) => match *cmd {
                    MoveCommand::Reserve(req) => {
                        assert!(req.direct);
                        assert_eq!(req.prompt, prompt);
                        assert_eq!(req.key.replica, from);
                        assert_eq!(req.key.lease, owners[&req.key.req]);
                        assert!(attempts.insert(req.key));
                        if let Some(previous) = declined {
                            r.on_move_receipt(MoveReceipt::Reserved(previous));
                            r.on_move_receipt(MoveReceipt::Reserved(req.key));
                        } else {
                            declined = Some(req.key);
                            r.on_move_receipt(MoveReceipt::Rejected(req.key));
                        }
                    }
                    MoveCommand::Freeze(req) => {
                        assert_ne!(Some(req.key), declined);
                        r.on_move_receipt(frozen(req));
                    }
                    MoveCommand::Import(req) => {
                        assert_eq!(req.key.replica, to);
                        assert_eq!(req.key.req, req.checkpoint.key.req);
                        assert_eq!(req.key.owner_epoch, req.checkpoint.key.owner_epoch + 1);
                        let receipt = MoveReceipt::Ready(ImportMoveDone {
                            key: req.key,
                            digest: req.checkpoint.digest,
                        });
                        r.on_move_receipt(receipt.clone());
                        r.on_move_receipt(receipt);
                    }
                    MoveCommand::Activate(cmd) => {
                        assert_eq!(cmd.key.replica, to);
                        assert!(installed.insert(cmd.key.req, cmd.key.lease).is_none());
                        r.on_move_receipt(MoveReceipt::Activated(cmd));
                        r.on_move_receipt(MoveReceipt::Activated(cmd));
                    }
                    MoveCommand::Retire(key) => {
                        assert!(attempts.contains(&key));
                        assert!(retired.insert(key));
                        r.on_move_receipt(MoveReceipt::Retired(key));
                    }
                    other => panic!("unexpected move {other:?}"),
                },
                RouterAction::GrantWriter { grant, .. } => {
                    assert!(!prompt);
                    assert_eq!(grant.key.replica, to);
                    assert_eq!(grant.accepted_seq + 1, grant.key.owner_epoch);
                    assert!(writers.insert(grant.key));
                }
                RouterAction::ReleaseDecodeTarget { cmd, .. } => {
                    assert_eq!(reserved[&cmd.req_id], cmd.decode_lease);
                    r.on_decode_target_released(cmd);
                    r.on_decode_target_released(cmd);
                }
                RouterAction::CancelOnNode { msg, .. } => {
                    assert_eq!(msg.replica_id, Some(from));
                    if let Some(lease) = reserved.remove(&msg.req_id) {
                        r.on_preparation_cancelled(msg.req_id, lease);
                    } else if slow_retirement.is_none() {
                        slow_retirement = Some(msg.req_id);
                    } else {
                        // Only the retiring physical lease is acknowledged. No
                        // prompt or generation completes on the new owner.
                        finish(r, msg.req_id, owners[&msg.req_id], 0);
                    }
                }
                RouterAction::SetReplicaRole(cmd) => {
                    assert_eq!(cmd.replica_id, from);
                    assert!(reserved.is_empty());
                    assert!(slow_retirement.is_none());
                    assert_eq!(installed.len(), owners.len());
                    assert_eq!(r.cache().live_lease_count(), live);
                    r.on_replica_role_applied(&cmd);
                    r.on_replica_role_applied(&cmd);
                    let rep = r.cluster().replica(from).unwrap();
                    assert_eq!(rep.role, cmd.role);
                    assert_eq!(rep.role_generation, cmd.generation);
                    assert!(!rep.is_draining());
                    assert_eq!(attempts.len(), owners.len() + 1);
                    assert_eq!(attempts, retired);
                    assert_eq!(writers.len(), if prompt { 0 } else { installed.len() });
                    for writer in writers {
                        assert_eq!(installed[&writer.req], writer.lease);
                    }
                    assert_eq!(r.active_count(), live);
                    assert_eq!(r.moving_requests(), 0);
                    assert_eq!(r.parked_requests(), 0);
                    return installed;
                }
                other => panic!("unexpected action {other:?}"),
            }
        }
    }
}

#[test]
fn prompt_population_larger_than_one_scan_moves_before_any_prompt_finishes() {
    let mut r = Router::new(default_policy(), RouterConfig::default());
    let link = Link::new(Default::default()).unwrap();
    const COUNT: u32 = 273;
    let p = register_with_capacity(&mut r, &link, "p", ReplicaRole::Prefill, COUNT);
    register_with_capacity(&mut r, &link, "d", ReplicaRole::Decode, COUNT);
    let mut leases = Leases::new();
    for i in 1..=COUNT {
        assert!(
            r.submit_job(make_job(i.into(), "fast", vec![i; 5], vec![i.into()]))
                .accepted
        );
        r.step();
        let [RouterAction::RunPrefill { cmd, .. }] = &r.take_actions()[..] else {
            panic!("missing prompt {i}")
        };
        assert!(leases.insert(cmd.job.req_id, cmd.lease).is_none());
    }
    let spare = register_with_capacity(&mut r, &link, "peer", ReplicaRole::Prefill, COUNT);
    change(&mut r, p, ReplicaRole::Decode);
    let installed = evacuate(
        &mut r,
        p,
        spare,
        &leases,
        Leases::new(),
        MoveLimits::default().requests,
    );
    for (id, lease) in installed {
        r.cancel_job(id);
        finish(&mut r, id, lease, 0);
    }
    assert_eq!(r.active_count(), 0);
    assert_eq!(r.cache().live_lease_count(), 0);
}

fn start_generation(r: &mut Service, cmd: &RunPrefillCmd, d: ReplicaId) -> LeaseId {
    let id = cmd.job.req_id;
    r.on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: id,
            prefill_node: r.cluster().replica(cmd.replica_id).unwrap().node_id,
            prefill_replica: cmd.replica_id,
            prefill_lease: cmd.lease,
            first_token: 99,
            first_token_logprob: None,
            sealed_pages: 1,
            tail_pages: vec![(KindId(0), cmd.page_tables[0].1[1])],
            state_slots: cmd.private_slots.clone(),
            prompt_usage: Default::default(),
        },
        sealed: vec![(cmd.job.page_keys[0], vec![])],
        error: None,
    });
    r.step();
    let actions = r.take_actions();
    let [RouterAction::StartDecode { cmd, .. }] = actions.as_slice() else {
        panic!("missing decoder {actions:?}");
    };
    assert_eq!(cmd.replica_id, d);
    r.on_kv_loaded(KvLoadedMsg {
        req_id: id,
        ticket: cmd.load_ticket,
        handoff: Some(keel_engine_protocol::TransferId(cmd.lease.0)),
        ok: true,
        error: None,
    });
    cmd.lease
}

#[test]
fn late_decoder_releases_mixed_reservations_across_repeated_role_reversals() {
    let mut r = Router::new(default_policy(), RouterConfig::default());
    let link = Link::new(Default::default()).unwrap();
    r.set_resource_policy(LimitedMoves);
    let (p, jobs) = busy_producer(&mut r, &link, 60);
    let d = r
        .cluster()
        .decode_replicas_in_tier(&TierId::new("fast"))
        .next()
        .unwrap()
        .id;
    let mut decoding = Leases::new();
    let mut reserved = Leases::new();
    let mut prompts = Leases::new();
    for job in jobs {
        let RouterAction::RunPrefill { cmd, .. } = job else {
            panic!("missing prompt")
        };
        let id = cmd.job.req_id;
        if id.0 % 3 != 0 {
            decoding.insert(id, start_generation(&mut r, &cmd, d));
        } else {
            r.on_prefill_lead_trigger(PrefillLeadTriggerMsg {
                req_id: id,
                replica_id: p,
                prefill_lease: cmd.lease,
                computed_tokens: 2,
                remaining_tokens: 3,
                ready_full_pages: 0,
                remaining_steps_est: 1,
            });
            let actions = r.take_actions();
            let [
                RouterAction::PrepareDecode { cmd: prepare, .. },
                RouterAction::BindDecodeTarget { cmd: bind, .. },
            ] = actions.as_slice()
            else {
                panic!("missing binding {actions:?}");
            };
            assert_eq!(prepare.replica_id, d);
            assert_eq!(prepare.lease, bind.decode_lease);
            reserved.insert(id, prepare.lease);
            prompts.insert(id, cmd.lease);
        }
    }
    assert_eq!((decoding.len(), reserved.len()), (40, 20));
    change(&mut r, d, ReplicaRole::Prefill);
    assert!(r.take_actions().is_empty());
    let spare = register_movable(&mut r, &link, "spare", ReplicaRole::Decode);
    let mut running = evacuate(&mut r, d, spare, &decoding, reserved, CREDITS);
    assert_eq!(running.len(), 40);
    // The same requests are still alive. Only the generation writers
    // moved. The released prompts can now follow the opposite direction.
    change(&mut r, p, ReplicaRole::Decode);
    let mut resumed = evacuate(&mut r, p, d, &prompts, Leases::new(), CREDITS);
    for (decoder, producer, idle) in [(spare, d, p), (p, spare, d)] {
        change(&mut r, decoder, ReplicaRole::Prefill);
        running = evacuate(&mut r, decoder, idle, &running, Leases::new(), CREDITS);
        change(&mut r, producer, ReplicaRole::Decode);
        resumed = evacuate(&mut r, producer, decoder, &resumed, Leases::new(), CREDITS);
    }
    for replica in [p, d, spare] {
        assert_eq!(r.cluster().replica(replica).unwrap().role_generation, 2);
    }
    for (id, lease) in running {
        finish(&mut r, id, lease, 4);
    }
    for (id, lease) in resumed {
        r.cancel_job(id);
        finish(&mut r, id, lease, 0);
    }
    assert_eq!(r.active_count(), 0);
    assert_eq!(r.cache().live_lease_count(), 0);
}

fn single_move(r: &mut Service) -> MoveCommand {
    let actions = r.take_actions();
    let [RouterAction::Elastic(cmd)] = actions.as_slice() else {
        panic!("expected one move, got {actions:?}")
    };
    *cmd.clone()
}

#[test]
fn decode_tier_change_preserves_the_activation_generation() {
    let mut r = Router::new(default_policy(), RouterConfig::default());
    let link = Link::new(Default::default()).unwrap();
    let (_, jobs) = busy_producer(&mut r, &link, 1);
    let donor = r
        .cluster()
        .decode_replicas_in_tier(&TierId::new("fast"))
        .next()
        .unwrap()
        .id;
    let [RouterAction::RunPrefill { cmd, .. }] = jobs.as_slice() else {
        panic!()
    };
    let source_lease = start_generation(&mut r, cmd, donor);
    let to = register_movable(&mut r, &link, "spare", ReplicaRole::Decode);
    change(&mut r, donor, ReplicaRole::Prefill);
    let MoveCommand::Reserve(req) = single_move(&mut r) else {
        panic!()
    };
    r.on_move_receipt(MoveReceipt::Reserved(req.key));
    let MoveCommand::Freeze(req) = single_move(&mut r) else {
        panic!()
    };
    r.on_move_receipt(frozen(req));
    let MoveCommand::Import(import) = single_move(&mut r) else {
        panic!()
    };
    let receipt = ImportMoveDone {
        key: import.key,
        digest: import.checkpoint.digest,
    };
    r.on_move_receipt(MoveReceipt::Ready(receipt));
    let actions = r.take_actions();
    assert!(actions.iter().any(|a| matches!(a, RouterAction::Elastic(cmd) if matches!(cmd.as_ref(), MoveCommand::Activate(_)))));
    let tier_switch = AdminReplicaRoleReq {
        replica_id: to,
        expected_generation: 0,
        restart: false,
        role: ReplicaRole::Decode,
        tier: Some(TierId::new("other")),
    };
    assert!(r.request_role_change(tier_switch.clone()).is_err());
    assert_eq!(r.cluster().replica(to).unwrap().pending_role, None);
    r.on_move_receipt(MoveReceipt::Activated(receipt));
    assert_eq!(r.request_role_change(tier_switch).unwrap(), 1);
    finish(&mut r, import.key.req, source_lease, 0);
    finish(&mut r, import.key.req, import.key.lease, 2);
    assert_eq!(r.cache().live_lease_count(), 0);
}

#[test]
fn disconnected_import_cannot_activate_after_fence_or_release_another_attempt() {
    for cancelled in [false, true] {
        let mut r = Router::new(default_policy(), RouterConfig::default());
        r.set_resource_policy(Narrow(1));
        let link = Link::new(Default::default()).unwrap();
        let (p, _) = busy_producer(&mut r, &link, 1);
        change_to_decode(&mut r, &link, p);
        let MoveCommand::Reserve(req) = single_move(&mut r) else {
            panic!()
        };
        let original = req.key;
        r.on_move_receipt(MoveReceipt::Reserved(original));
        let MoveCommand::Freeze(req) = single_move(&mut r) else {
            panic!()
        };
        r.on_move_receipt(frozen(req));
        let MoveCommand::Import(lost) = single_move(&mut r) else {
            panic!()
        };
        r.on_node_down(lost.key.node);
        if cancelled {
            r.cancel_job(original.req);
        }
        let spare = register_movable(&mut r, &link, "replacement", ReplicaRole::Prefill);
        let target = r.fence_target(lost.key.node).unwrap();
        assert!(r.unfenced_operations(lost.key.node) > 0);
        r.step();
        for action in r.take_actions() {
            match action {
                RouterAction::RegionFailed { msg, .. } => assert_eq!(msg.dead_node, lost.key.node),
                RouterAction::Elastic(cmd) if cancelled => {
                    assert!(matches!(*cmd, MoveCommand::Abort(k) if k == lost.key))
                }
                other => panic!("unsafe action while awaiting import fence {other:?}"),
            }
        }
        assert!(r.cache().lease_depth(original.lease).is_some());
        assert!(r.confirm_io_stopped(target));
        assert!(!r.confirm_io_stopped(target));
        assert_eq!(r.unfenced_operations(lost.key.node), 0);
        r.step();
        let stale = MoveReceipt::Ready(ImportMoveDone {
            key: lost.key,
            digest: lost.checkpoint.digest,
        });
        r.on_move_receipt(stale);
        r.on_move_receipt(MoveReceipt::Rejected(lost.key));
        if cancelled {
            assert_eq!(r.moving_requests(), 0);
            let actions = r.take_actions();
            assert_eq!(actions.len(), 2);
            assert!(actions.iter().any(
                |a| matches!(a, RouterAction::CancelOnNode{msg,..} if msg.replica_id == Some(p))
            ));
            assert!(actions.iter().any(|a| matches!(a, RouterAction::Elastic(cmd) if matches!(cmd.as_ref(), MoveCommand::Retire(k) if *k == original))));
        } else {
            let MoveCommand::Import(retry) = single_move(&mut r) else {
                panic!()
            };
            assert_eq!(retry.key.replica, spare);
            assert_ne!(retry.key.lease, lost.key.lease);
            assert_eq!(r.cache().live_lease_count(), 2);
            r.cancel_job(original.req);
            assert!(matches!(single_move(&mut r),MoveCommand::Abort(k) if k == retry.key));
            r.on_move_receipt(MoveReceipt::Aborted(retry.key));
        }
        finish(&mut r, original.req, original.lease, 0);
        assert_eq!(r.moving_requests(), 0);
        assert!(!r.contains_request(original.req));
        assert_eq!(r.cache().live_lease_count(), 0);
    }
}

// Admission must retain all other incumbents while credits
// cycle through three movers at a time.
const CREDITS: u32 = 3;
struct LimitedMoves;
impl ResourcePolicy for LimitedMoves {
    fn plan(&mut self, _: &ResourceView<'_>) -> ResourcePlan {
        ResourcePlan::default()
    }

    fn move_limits(&self) -> Option<MoveLimits> {
        Some(MoveLimits {
            requests: CREDITS,
            ..Default::default()
        })
    }
}
