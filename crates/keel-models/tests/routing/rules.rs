use super::*;
use keel_qos::{GroupConfig, Phase, QosConfig, SelectionConfig};
use keel_router::DecodePolicy;

fn policy() -> QosPolicy {
    QosPolicy::default()
        .with_qos(QosConfig {
            groups: [("fast", 10), ("batch", 1)]
                .map(|(tier, priority)| GroupConfig {
                    tier: tier.into(),
                    priority,
                    ..Default::default()
                })
                .into(),
            selection: SelectionConfig {
                prefill_batch: 1,
                decode_window: 3,
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap()
}

#[test]
fn text_policy_combines_admission_group_order_and_worker_ranking() {
    let policy = policy()
        .with_admission(|entry| {
            if entry.prompt_tokens > 512 {
                return Err(keel_protocol::ApiError::bad_request(
                    "too_long",
                    "prompt over budget",
                ));
            }
            Ok(())
        })
        .with_tier_rank(|group| u64::from(group.tier != "batch"))
        .with_queue_rank(|entry| u64::from(u32::MAX - entry.remaining_tokens))
        .with_placement_score(|place| {
            assert_eq!(place.phase, Phase::Prefill);
            u64::from(u32::MAX - place.replica.0)
        });
    assert_eq!(policy.max_decode_batch(), 3);
    let mut router = policy.into_router("m", RouterConfig::default()).unwrap();
    register(&mut router, "p1", ReplicaRole::Prefill, 64);
    let p2 = register(&mut router, "p2", ReplicaRole::Prefill, 64);
    register(&mut router, "small", ReplicaRole::Prefill, 1);
    register(&mut router, "d1", ReplicaRole::Decode, 64);
    register_at(&mut router, "d2", ReplicaRole::Decode, 64, "batch");
    assert_eq!(
        router.submit_job(job()).reject_error.unwrap().code,
        "too_long"
    );
    assert_eq!(router.prefill_queue_len(), 0);
    for (id, tier, pages) in [(2, "fast", 2), (3, "batch", 2), (4, "batch", 8)] {
        let mut req = job();
        req.tier = TierId::new(tier);
        req.req_id = ReqId(id);
        req.page_keys.truncate(pages);
        req.tokens.truncate(pages * 64);
        assert!(router.submit_job(req).accepted);
    }
    router.step();
    let cmd = router
        .take_actions()
        .into_iter()
        .find_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } => Some(cmd),
            _ => None,
        })
        .unwrap();
    assert_eq!((cmd.job.req_id, cmd.replica_id), (ReqId(4), p2));
    assert_eq!(router.prefill_queue_len(), 2);
}

#[test]
fn placement_scores_cannot_bypass_compatibility_or_slots() {
    use keel_router::{DecodeDecision, DecodeJobView, DecodeTierView, HandoffLocation, NodeId};
    let policy = policy().with_placement_score(|place| {
        assert_eq!(place.phase, Phase::Decode);
        u64::from(u32::MAX - place.replica.0)
    });
    let mut router = policy
        .clone()
        .into_router("m", RouterConfig::default())
        .unwrap();
    let a = register(&mut router, "a", ReplicaRole::Decode, 64);
    let b = register(&mut router, "b", ReplicaRole::Decode, 64);
    let c = register(&mut router, "c", ReplicaRole::Decode, 64);
    router
        .cluster_mut()
        .replica_mut(c)
        .unwrap()
        .load
        .active_seqs = 8;
    let tier = TierId::new("fast");
    let mut p = policy;
    let view = DecodeTierView {
        tier: &tier,
        replicas: &[a, b, c].map(|id| router.cluster().replica(id).unwrap()),
        replica_local_prefix_pages: &[],
    };
    let req = DecodeJobView {
        req_id: ReqId(9),
        model_id: "m",
        tier: &tier,
        priority: 0,
        prompt_tokens: 128,
        max_new_tokens: 4,
        prefill_replica: None,
        prefill_node: NodeId(11),
        location: HandoffLocation::OnPrefillGpu,
        wait_time: std::time::Duration::ZERO,
        policy_meta: &[],
    };
    assert!(
        matches!(p.schedule_decode(&req,&view),DecodeDecision::Dispatch{replica_id,..} if replica_id==b)
    );
}
