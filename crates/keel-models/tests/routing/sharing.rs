use super::*;
use keel_qos::{QosConfig, QosPlanner};
use keel_router::{
    HandoffDesc,
    wire::{
        FinishLeaseMsg, KvLoadedMsg, PrefillDoneMsg, PrefillLeadTriggerMsg, RunPrefillCmd,
        StartDecodeCmd,
    },
};

fn config() -> QosConfig {
    toml::from_str(
        r#"
        [[groups]]
        tier = "guest"
        priority = 10
        decode.preempt_batch = 1
        decode.handoff_backlog_per_replica = 0
        borrowing.allow_borrow = false

        [[groups]]
        tier = "owner"
        priority = 1
        decode.preempt_batch = 4
        decode.handoff_backlog_per_replica = 0
        decode.share_slots = { tier = "guest", reserve = 2, max_slots = 2 }
        borrowing.allow_lend = false
    "#,
    )
    .unwrap()
}

fn setup() -> (TestRouter, ReplicaId, ReplicaId) {
    let mut router = QosPolicy::default()
        .with_qos(config())
        .unwrap()
        .into_router("m", RouterConfig::default())
        .unwrap();
    register(&mut router, "producer", ReplicaRole::Prefill, 128);
    let home = register_at(&mut router, "home", ReplicaRole::Decode, 128, "guest");
    let shared = register_at(&mut router, "shared", ReplicaRole::Decode, 128, "owner");
    (router, home, shared)
}

fn submit(r: &mut TestRouter, id: u64, tier: &str) {
    let mut j = job();
    j.req_id = ReqId(id);
    j.tier = TierId::new(tier);
    j.tokens = vec![id as u32; 64];
    j.page_keys = vec![PageKey(id.into())];
    assert!(r.submit_job(j).accepted);
}

fn prompts(r: &mut TestRouter) -> Vec<RunPrefillCmd> {
    r.step();
    r.take_actions()
        .into_iter()
        .filter_map(|action| match action {
            RouterAction::RunPrefill { cmd, .. } => Some(cmd),
            RouterAction::SetReplicaRole(_) => panic!("slot sharing changed a replica role"),
            _ => None,
        })
        .collect()
}

fn pull(r: &mut TestRouter) -> Vec<StartDecodeCmd> {
    for p in prompts(r) {
        r.on_prefill_done(PrefillDoneMsg {
            handoff: HandoffDesc {
                req_id: p.job.req_id,
                prefill_node: r.cluster().replica(p.replica_id).unwrap().node_id,
                prefill_replica: p.replica_id,
                prefill_lease: p.lease,
                first_token: 1,
                first_token_logprob: None,
                sealed_pages: 0,
                tail_pages: vec![],
                state_slots: vec![],
                prompt_usage: Default::default(),
            },
            sealed: vec![],
            error: None,
        });
    }
    r.step();
    let mut started = Vec::new();
    for a in r.take_actions() {
        if let RouterAction::StartDecode { cmd, .. } = a {
            r.on_kv_loaded(KvLoadedMsg {
                req_id: cmd.job.req_id,
                ticket: cmd.load_ticket,
                handoff: Some(keel_engine_protocol::TransferId(cmd.lease.0)),
                ok: true,
                error: None,
            });
            started.push(cmd);
        }
    }
    started
}

fn finish(r: &mut TestRouter, cmd: &StartDecodeCmd) {
    r.on_finish_lease(FinishLeaseMsg {
        req_id: cmd.job.req_id,
        lease: cmd.lease,
        outputs: 4,
        output_keys: vec![],
        error: None,
        physical_depth: 0,
        confirmed_tokens: 0,
    });
}

#[test]
fn guests_fill_idle_slots_without_displacing_new_owner_work() {
    let (mut r, home, shared) = setup();
    for id in 1..=5 {
        submit(&mut r, id, "guest");
    }
    let guests = pull(&mut r);
    assert_eq!(guests.len(), 3);
    assert_eq!(r.resources()[&home].active_decodes, 1);
    assert_eq!(
        r.resources()[&shared].active_decodes_by_tier[&TierId::new("guest")],
        2
    );
    for id in 6..=7 {
        submit(&mut r, id, "owner");
    }
    let owners = pull(&mut r);
    assert_eq!(owners.len(), 2);
    assert!(owners.iter().all(|cmd| cmd.replica_id == shared));
    let b = &r.resources()[&shared];
    assert_eq!(b.active_decodes, 4);
    assert_eq!(b.active_decodes_by_tier[&TierId::new("owner")], 2);
    assert_eq!(r.cluster().replica(shared).unwrap().role_generation, 0);
    let guest = guests.iter().find(|c| c.replica_id == shared).unwrap();
    finish(&mut r, guest);
    let replacement = pull(&mut r);
    assert_eq!(replacement.len(), 1);
    assert_eq!(replacement[0].replica_id, shared);
    let mut cfg = config();
    cfg.groups[1].decode.share_slots = None;
    r.tune_policy_with_resources(
        QosPolicy::default().with_qos(cfg.clone()).unwrap(),
        QosPlanner::new("m".into(), cfg, CostConfig::default()),
    )
    .unwrap();
    finish(&mut r, &replacement[0]);
    assert!(pull(&mut r).is_empty());
    assert_eq!(r.resources()[&shared].active_decodes, 3);
    submit(&mut r, 8, "owner");
    assert_eq!(pull(&mut r)[0].replica_id, shared);
    let snapshot = r.admin_cluster_status();
    let load = snapshot
        .group_load
        .iter()
        .find(|g| g.tier.as_str() == "guest")
        .unwrap();
    assert_eq!(load.generated_tokens, 8);
    assert_eq!(load.active_decodes, 2);
}

#[test]
fn early_reservations_consume_guest_quota_before_activation() {
    let (mut r, home, shared) = setup();
    r.policy_mut().handoff_lead = keel_router::LeadStepHandoffPolicy::new(1, 1);
    for id in 1..=4 {
        submit(&mut r, id, "guest");
    }
    let jobs = prompts(&mut r);
    assert_eq!(jobs.len(), 3);
    for p in jobs {
        r.on_prefill_lead_trigger(PrefillLeadTriggerMsg {
            req_id: p.job.req_id,
            replica_id: p.replica_id,
            prefill_lease: p.lease,
            computed_tokens: 0,
            remaining_tokens: 64,
            ready_full_pages: 0,
            remaining_steps_est: 1,
        });
    }
    assert_eq!(r.resources()[&home].active_decodes, 1);
    assert_eq!(r.resources()[&shared].active_decodes, 2);
    assert!(prompts(&mut r).is_empty());
    submit(&mut r, 5, "owner");
    assert_eq!(prompts(&mut r).len(), 1);
}

#[test]
fn invalid_sharing_never_authorizes_cross_tier_routes() {
    for (tier, reserve, max, lend) in [
        ("owner", 1, 1, false),
        ("unknown", 1, 1, false),
        ("guest", 0, 2, false),
        ("guest", 2, 0, false),
        ("guest", 2, 3, false),
        ("guest", 2, 2, true),
    ] {
        let mut cfg = config();
        cfg.groups[1].borrowing.allow_lend = lend;
        cfg.groups[1].decode.share_slots = Some(keel_qos::SlotSharing {
            tier: tier.into(),
            reserve,
            max_slots: max,
        });
        assert!(cfg.validate().is_err());
    }
}

#[test]
fn shared_seats_do_not_create_a_route_without_a_home_decoder() {
    let mut r = QosPolicy::default()
        .with_qos(config())
        .unwrap()
        .into_router(
            "m",
            RouterConfig {
                reject_when_no_healthy_replicas: true,
                ..Default::default()
            },
        )
        .unwrap();
    register(&mut r, "p", ReplicaRole::Prefill, 128);
    register_at(&mut r, "d", ReplicaRole::Decode, 128, "owner");
    r.step();
    let mut j = job();
    j.tier = TierId::new("guest");
    assert!(!r.submit_job(j).accepted);
}

#[test]
fn mixed_match_and_backfill_keep_the_same_guest_budget() {
    use keel_router::{
        DecodeDecision, DecodeJobView, DecodePolicy, DecodeSchedView, HandoffLocation, NodeId,
        QueuedDecodeView,
    };
    use std::time::Duration;
    let (mut r, _, shared) = setup();
    r.step();
    let replica = r.cluster().replica(shared).unwrap();
    let guest = TierId::new("guest");
    let owner = TierId::new("owner");
    let blocked = TierId::new("other");
    let request = |id, tier| QueuedDecodeView {
        job: DecodeJobView {
            req_id: ReqId(id),
            model_id: "m",
            tier,
            priority: 0,
            prompt_tokens: 64,
            max_new_tokens: 16,
            prefill_replica: None,
            prefill_node: NodeId(1),
            location: HandoffLocation::OnPrefillGpu,
            wait_time: Duration::ZERO,
            policy_meta: &[],
        },
        cumulative_wait: Duration::ZERO,
        remaining_wait: None,
        replicas: vec![replica],
        local_pages: vec![(shared, 0)],
    };
    let queued = [
        request(1, &guest),
        request(2, &guest),
        request(3, &guest),
        request(4, &blocked),
        request(5, &owner),
        request(6, &owner),
    ];
    let policy = r.policy().clone();
    for mut p in [
        policy.clone(),
        policy.with_decode_matcher(|_, rows| vec![None; rows.len()]),
    ] {
        let out = p.plan_decode(&DecodeSchedView {
            queued: &queued,
            resources: r.resources(),
        });
        let placed: Vec<_> = out
            .into_iter()
            .filter_map(|p| match p.decision {
                DecodeDecision::Dispatch { .. } => Some(p.req_id.0),
                _ => None,
            })
            .collect();
        assert_eq!(placed.iter().filter(|&&id| id <= 3).count(), 2);
        assert!(!placed.contains(&4));
        assert!(placed.contains(&5) && placed.contains(&6));
    }
}

#[test]
fn shrinking_normal_limit_and_fences_block_new_guests() {
    use keel_router::DecodePolicy;
    let (mut r, _, shared) = setup();
    r.step();
    let mut d = r.cluster().replica(shared).unwrap().clone();
    let mut b = r.resources()[&shared].clone();
    let s = &r.policy().decode_slot_sources(&TierId::new("guest"))[0];
    assert_eq!(s.available(&d, &b, Some(3)), 1);
    b.limits.decode = Some(8);
    b.normal_decode_limit = Some(3);
    assert_eq!(s.available(&d, &b, None), 1);
    b.active_decodes = 1;
    b.active_decodes_by_tier
        .insert(TierId::new("former-guest"), 1);
    assert_eq!(s.available(&d, &b, None), 0);
    b.normal_decode_limit = Some(4);
    assert_eq!(s.available(&d, &b, None), 1);
    d.free_handoff_slots = 2;
    assert_eq!(s.available(&d, &b, None), 0);
    d.free_handoff_slots = 8;
    d.draining = true;
    assert_eq!(s.available(&d, &b, None), 0);
    d.draining = false;
    b.manual = true;
    assert_eq!(s.available(&d, &b, None), 0);
    b.manual = false;
    b.base_tier = Some(TierId::new("other"));
    assert_eq!(s.available(&d, &b, None), 0);
}
