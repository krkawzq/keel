//! Unit and randomized property tests for Stage 4 host Frontier Group directory,
//! state machine, anchor indexing, rolling prefix witnesses, and Directory integration.

use std::collections::{HashMap, HashSet};

use keel_pages::frontier::{
    CommitOutcome, CutWitness, FrontierAnchor, FrontierCommit, FrontierDirectory, FrontierError,
    FrontierGroupId, FrontierLookupQuery, FrontierMoveGrant, FrontierNodeId, FrontierPoint,
    FrontierPoolId, FrontierPoolSpec, FrontierReadGrant, FrontierReadPin, FrontierReservation,
    FrontierRouteTier, FrontierSlotAlloc, FrontierState, FrontierTier, FrontierTransferQueues,
    GroupIntervals, ReserveFrontierOutcome, ReserveFrontierReq, ResidualValidity, SkipReason,
    TpLayout, ValidInterval, build_witnesses,
};
use keel_pages::{
    Admit, Coverage, Directory, KindId, KindSet, PageKey, PoolClass, PoolId, PoolSpec, Reclaim,
};
use smallvec::smallvec;

const KIND_A: KindId = KindId(0);
const KIND_B: KindId = KindId(1);
const PAGE_TOKENS: u32 = 64;
const GROUP_BYTES: u64 = 4 << 20; // Synthetic 4-rank frontier fixture
const SCOPE_A: u128 = 0xAAAA_0001;
const SCOPE_B: u128 = 0xBBBB_0002;
const FORMAT_FIXTURE: u128 = 0x4001_0001;
const TP4: TpLayout = TpLayout {
    rank_count: 4,
    layout_tag: 0x4004,
};

fn setup_dir_with_host_frontiers(
    gpu_slots: u32,
    local_groups: u32,
    pool_groups: u32,
) -> (Directory, PoolId, FrontierPoolId, FrontierPoolId) {
    // Note: ZERO Coverage::Request GPU kinds — frontier groups live ONLY on host arenas!
    let mut dir = Directory::new(&[Coverage::EveryPage, Coverage::EveryPage]);
    let r_a = dir.add_region(KIND_A, gpu_slots).unwrap();
    let r_b = dir.add_region(KIND_B, gpu_slots).unwrap();
    let gpu = dir
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(r_a, gpu_slots), (r_b, gpu_slots)],
            next: None,
        })
        .unwrap();

    let host_local = dir
        .register_frontier_pool(FrontierPoolSpec {
            node: FrontierNodeId(1),
            tier: FrontierRouteTier::HostLocal,
            capacity_groups: local_groups,
            group_bytes: GROUP_BYTES,
            region_ids: smallvec![],
        })
        .unwrap();
    let host_pool = dir
        .register_frontier_pool(FrontierPoolSpec {
            node: FrontierNodeId(2),
            tier: FrontierRouteTier::HostPool,
            capacity_groups: pool_groups,
            group_bytes: GROUP_BYTES,
            region_ids: smallvec![],
        })
        .unwrap();
    (dir, gpu, host_local, host_pool)
}

fn seal_pages(dir: &mut Directory, gpu: PoolId, keys: &[PageKey]) {
    let lease = dir
        .admit(&Admit {
            keys: &[],
            use_pages: 0,
            workspace: gpu,
            need: KindSet::new(),
            new_pages: keys.len() as u32,
            private: &[],
            accounted: 0,
        })
        .unwrap();
    for &k in keys {
        dir.seal(lease, k, &[]).unwrap();
    }
    dir.release(lease).unwrap();
}

fn make_commit(
    _scope: u128,
    position: u64,
    primary_anchor: FrontierAnchor,
    indexed_anchors: Vec<FrontierAnchor>,
    witnesses: Vec<CutWitness>,
) -> FrontierCommit {
    let tail_len = (position % u64::from(PAGE_TOKENS)) as u32;
    let begin = position.saturating_sub(128);
    FrontierCommit {
        position,
        page_tokens: PAGE_TOKENS,
        tail_len,
        primary_anchor,
        indexed_anchors: indexed_anchors.into_iter().collect(),
        intervals: GroupIntervals::from([ValidInterval::new(begin, position); 3]),
        residual: ResidualValidity {
            valid_mask: 0b111,
            complete_at_cut: position % 2 == 1,
        },
        witnesses,
        expected_ranks: TP4.rank_count,
        completed_ranks: TP4.rank_count,
        component_receipts_complete: true,
        writer_fenced: true,
        payload_bytes: GROUP_BYTES,
    }
}

fn reserve_req(point: FrontierPoint, scope: u128, position: u64, epoch: u64) -> ReserveFrontierReq {
    ReserveFrontierReq {
        point,
        scope,
        format: FORMAT_FIXTURE,
        tp_layout: TP4,
        position,
        epoch,
        preferred_tier: FrontierRouteTier::HostLocal,
        preferred_node: Some(FrontierNodeId(1)),
        allow_host_pool_fallback: true,
    }
}

#[test]
fn storage_and_gpu_routes_and_inventory_export_are_explicitly_rejected() {
    let mut fd = FrontierDirectory::new();

    // Registration rejects Storage and GPU.
    assert_eq!(
        fd.register_host_pool(FrontierPoolSpec {
            node: FrontierNodeId(1),
            tier: FrontierRouteTier::Storage { priority: 0 },
            capacity_groups: 4,
            group_bytes: GROUP_BYTES,
            region_ids: smallvec![],
        }),
        Err(FrontierError::StorageTierRejected)
    );
    assert_eq!(
        fd.register_host_pool(FrontierPoolSpec {
            node: FrontierNodeId(1),
            tier: FrontierRouteTier::GpuWorkspace,
            capacity_groups: 4,
            group_bytes: GROUP_BYTES,
            region_ids: smallvec![],
        }),
        Err(FrontierError::GpuTierRejected)
    );

    // Zero group capacity is rejected (0 disables without registering).
    assert!(matches!(
        fd.register_host_pool(FrontierPoolSpec {
            node: FrontierNodeId(1),
            tier: FrontierRouteTier::HostLocal,
            capacity_groups: 0,
            group_bytes: GROUP_BYTES,
            region_ids: smallvec![],
        }),
        Err(FrontierError::InvalidPool(_))
    ));

    // Register valid HostLocal pool.
    let _p = fd
        .register_host_pool(FrontierPoolSpec {
            node: FrontierNodeId(1),
            tier: FrontierRouteTier::HostLocal,
            capacity_groups: 2,
            group_bytes: GROUP_BYTES,
            region_ids: smallvec![],
        })
        .unwrap();

    // Planning / reservation rejects Storage and GPU.
    assert_eq!(
        fd.validate_route_tier(FrontierRouteTier::Storage { priority: 1 }),
        Err(FrontierError::StorageTierRejected)
    );
    assert_eq!(
        fd.reserve_frontier(ReserveFrontierReq {
            preferred_tier: FrontierRouteTier::Storage { priority: 0 },
            ..reserve_req(FrontierPoint::Prompt, SCOPE_A, 16, 1)
        }),
        Err(FrontierError::StorageTierRejected)
    );
    assert_eq!(
        fd.reserve_frontier(ReserveFrontierReq {
            preferred_tier: FrontierRouteTier::GpuWorkspace,
            ..reserve_req(FrontierPoint::Prompt, SCOPE_A, 16, 1)
        }),
        Err(FrontierError::GpuTierRejected)
    );

    // Publish one root frontier, then verify migration rejects Storage and GPU.
    let ReserveFrontierOutcome::Reserved(res) = fd
        .reserve_frontier(reserve_req(FrontierPoint::Prompt, SCOPE_A, 16, 1))
        .unwrap()
    else {
        panic!("expected reservation");
    };
    fd.mark_writing(res).unwrap();
    let witnesses = build_witnesses(
        SCOPE_A,
        FORMAT_FIXTURE,
        None,
        0,
        &(1..=16).collect::<Vec<_>>(),
        |_| None,
    )
    .unwrap();
    let anchor = FrontierAnchor::Root { scope: SCOPE_A };
    let CommitOutcome::Published { id } = fd
        .commit_frontier(
            res,
            make_commit(SCOPE_A, 16, anchor, vec![anchor], witnesses),
            |_, _| true,
        )
        .unwrap()
    else {
        panic!("expected publish");
    };

    assert_eq!(
        fd.begin_move(id, FrontierRouteTier::Storage { priority: 0 }, None),
        Err(FrontierError::StorageTierRejected)
    );
    assert_eq!(
        fd.begin_move(id, FrontierRouteTier::GpuWorkspace, None),
        Err(FrontierError::GpuTierRejected)
    );

    // Inventory export rejects Storage and persistent export.
    assert_eq!(
        fd.export_inventory_to_tier(FrontierRouteTier::Storage { priority: 0 }),
        Err(FrontierError::StorageTierRejected)
    );
    assert_eq!(
        fd.export_inventory(),
        Err(FrontierError::InventoryExportRejected)
    );
    assert!(fd.metrics().storage_route_rejections >= 5);
    assert!(fd.metrics().gpu_route_rejections >= 3);
    assert_eq!(fd.metrics().inventory_export_rejections, 1);
    fd.check_invariants().unwrap();
}

#[test]
fn state_machine_fences_coalescing_and_prompt_output_separation_in_one_page() {
    let (mut dir, gpu, local, _) = setup_dir_with_host_frontiers(8, 3, 2);
    let p1 = PageKey(101);
    seal_pages(&mut dir, gpu, &[p1]);
    let inc1 = dir.page_incarnation(p1).unwrap();
    let a1 = FrontierAnchor::Page {
        key: p1,
        incarnation: inc1,
    };

    // Prompt cut at 74 (10 tokens into page 2) and Output cut at 80 (16 tokens into page 2)
    // live inside the SAME page and MUST be kept separately!
    let prompt_tokens: Vec<u32> = (1..=10).collect();
    let output_tokens: Vec<u32> = (1..=16).collect();
    let w_prompt = build_witnesses(
        SCOPE_A,
        FORMAT_FIXTURE,
        Some(p1),
        64,
        &prompt_tokens,
        |_| None,
    )
    .unwrap();
    let w_output = build_witnesses(
        SCOPE_A,
        FORMAT_FIXTURE,
        Some(p1),
        64,
        &output_tokens,
        |_| None,
    )
    .unwrap();

    let ReserveFrontierOutcome::Reserved(r_prompt) = dir
        .reserve_frontier(reserve_req(FrontierPoint::Prompt, SCOPE_A, 74, 1))
        .unwrap()
    else {
        panic!();
    };
    assert_eq!(
        dir.frontiers().get(r_prompt.group).unwrap().state,
        FrontierState::Reserved
    );
    // Cannot commit directly from Reserved without mark_writing.
    assert!(matches!(
        dir.commit_frontier(
            r_prompt,
            make_commit(SCOPE_A, 74, a1, vec![a1], w_prompt.clone())
        ),
        Err(FrontierError::InvalidState { .. })
    ));

    dir.mark_frontier_writing(r_prompt).unwrap();
    assert_eq!(
        dir.frontiers().get(r_prompt.group).unwrap().state,
        FrontierState::Writing
    );

    // Unfenced commit must NOT release writer fence or recycle the slot!
    let mut unfenced = make_commit(SCOPE_A, 74, a1, vec![a1], w_prompt.clone());
    unfenced.writer_fenced = false;
    assert_eq!(
        dir.commit_frontier(r_prompt, unfenced),
        Err(FrontierError::WriterFencePending)
    );
    assert_eq!(
        dir.frontiers()
            .slot_fences(r_prompt.alloc.pool, r_prompt.alloc.slot),
        Some((0, 1))
    );

    // Fenced commit succeeds -> Ready!
    let CommitOutcome::Published { id: prompt_id } = dir
        .commit_frontier(
            r_prompt,
            make_commit(SCOPE_A, 74, a1, vec![a1], w_prompt.clone()),
        )
        .unwrap()
    else {
        panic!();
    };
    assert_eq!(
        dir.frontiers().get(prompt_id).unwrap().state,
        FrontierState::Ready
    );

    // Output cut inside the same page is published separately.
    let ReserveFrontierOutcome::Reserved(r_out) = dir
        .reserve_frontier(reserve_req(FrontierPoint::Output, SCOPE_A, 80, 1))
        .unwrap()
    else {
        panic!();
    };
    dir.mark_frontier_writing(r_out).unwrap();
    let CommitOutcome::Published { id: output_id } = dir
        .commit_frontier(
            r_out,
            make_commit(SCOPE_A, 80, a1, vec![a1], w_output.clone()),
        )
        .unwrap()
    else {
        panic!();
    };
    assert_ne!(prompt_id, output_id);

    // Duplicate identical Prompt cut coalesces cleanly and recycles its duplicate slot!
    let ReserveFrontierOutcome::Reserved(r_dup) = dir
        .reserve_frontier(reserve_req(FrontierPoint::Prompt, SCOPE_A, 74, 2))
        .unwrap()
    else {
        panic!();
    };
    dir.mark_frontier_writing(r_dup).unwrap();
    let outcome = dir
        .commit_frontier(r_dup, make_commit(SCOPE_A, 74, a1, vec![a1], w_prompt))
        .unwrap();
    assert_eq!(
        outcome,
        CommitOutcome::Coalesced {
            existing: prompt_id
        }
    );
    assert_eq!(
        dir.frontiers()
            .slot_state(r_dup.alloc.pool, r_dup.alloc.slot)
            .unwrap()
            .0,
        FrontierState::Free
    );
    assert_eq!(dir.frontiers().metrics().optional_commits_coalesced, 1);

    // Idle frontiers do NOT consume GPU workspace slots!
    assert_eq!(dir.available(gpu, KIND_A), 8 - 1);
    assert_eq!(dir.available(gpu, KIND_B), 8 - 1);
    assert_eq!(dir.frontiers().pool_stats(local).unwrap().ready_groups, 2);
    dir.check_invariants().unwrap();
}

#[test]
fn lru_eviction_skips_pinned_and_falls_back_to_host_pool_then_skips_cleanly() {
    let mut fd = FrontierDirectory::new();
    let local = fd
        .register_host_pool(FrontierPoolSpec {
            node: FrontierNodeId(1),
            tier: FrontierRouteTier::HostLocal,
            capacity_groups: 2,
            group_bytes: GROUP_BYTES,
            region_ids: smallvec![],
        })
        .unwrap();
    let pool = fd
        .register_host_pool(FrontierPoolSpec {
            node: FrontierNodeId(2),
            tier: FrontierRouteTier::HostPool,
            capacity_groups: 1,
            group_bytes: GROUP_BYTES,
            region_ids: smallvec![],
        })
        .unwrap();

    let publish_root =
        |fd: &mut FrontierDirectory, tok: u32| -> (FrontierGroupId, FrontierSlotAlloc) {
            let ReserveFrontierOutcome::Reserved(res) = fd
                .reserve_frontier(reserve_req(
                    FrontierPoint::Prompt,
                    SCOPE_A,
                    1,
                    u64::from(tok),
                ))
                .unwrap()
            else {
                panic!("expected reservation");
            };
            fd.mark_writing(res).unwrap();
            let w = build_witnesses(SCOPE_A, FORMAT_FIXTURE, None, 0, &[tok], |_| None).unwrap();
            let anchor = FrontierAnchor::Root { scope: SCOPE_A };
            let CommitOutcome::Published { id } = fd
                .commit_frontier(
                    res,
                    make_commit(SCOPE_A, 1, anchor, vec![anchor], w),
                    |_, _| true,
                )
                .unwrap()
            else {
                panic!("expected publish");
            };
            (id, res.alloc)
        };

    let (g1, a1) = publish_root(&mut fd, 10);
    let (g2, a2) = publish_root(&mut fd, 20);
    assert_eq!(a1.tier, FrontierTier::HostLocal);
    assert_eq!(a2.tier, FrontierTier::HostLocal);

    // Pin both HostLocal entries so LRU eviction MUST skip them!
    let (pin1, _) = fd.pin_frontier_read(g1).unwrap();
    let (pin2, _) = fd.pin_frontier_read(g2).unwrap();

    // Third reservation cannot evict pinned HostLocal entries -> falls back directly to HostPool!
    let (g3, a3) = publish_root(&mut fd, 30);
    assert_eq!(a3.tier, FrontierTier::HostPool);
    assert_eq!(a3.pool, pool);
    assert!(fd.get(g1).is_some());
    assert!(fd.get(g2).is_some());

    // Pin g3 as well -> now BOTH HostLocal and HostPool are completely pinned.
    let (pin3, _) = fd.pin_frontier_read(g3).unwrap();
    let skipped = fd
        .reserve_frontier(reserve_req(FrontierPoint::Prompt, SCOPE_A, 1, 99))
        .unwrap();
    assert_eq!(
        skipped,
        ReserveFrontierOutcome::Skipped(SkipReason::CapacityExhausted)
    );
    assert_eq!(fd.metrics().optional_saves_skipped_full, 1);

    // Unpin g1 -> now HostLocal has an unpinned LRU victim and can accept g4!
    assert!(fd.unpin_frontier_read(pin1).unwrap());
    let (g4, a4) = publish_root(&mut fd, 40);
    assert_eq!(a4.tier, FrontierTier::HostLocal);
    assert_eq!(a4.pool, local);
    assert_eq!(a4.slot, a1.slot);
    assert!(a4.generation > a1.generation);
    assert!(fd.get(g1).is_none());
    assert!(fd.get(g2).is_some());

    assert!(fd.unpin_frontier_read(pin2).unwrap());
    assert!(fd.unpin_frontier_read(pin3).unwrap());
    assert!(fd.get(g4).is_some());
    fd.check_invariants().unwrap();
}

#[test]
fn atomic_tier_move_keeps_source_readable_until_swap_and_rolls_back_on_failure() {
    let mut fd = FrontierDirectory::new();
    let local = fd
        .register_host_pool(FrontierPoolSpec {
            node: FrontierNodeId(1),
            tier: FrontierRouteTier::HostLocal,
            capacity_groups: 2,
            group_bytes: GROUP_BYTES,
            region_ids: smallvec![],
        })
        .unwrap();
    let pool = fd
        .register_host_pool(FrontierPoolSpec {
            node: FrontierNodeId(2),
            tier: FrontierRouteTier::HostPool,
            capacity_groups: 2,
            group_bytes: GROUP_BYTES,
            region_ids: smallvec![],
        })
        .unwrap();

    let ReserveFrontierOutcome::Reserved(res) = fd
        .reserve_frontier(reserve_req(FrontierPoint::Output, SCOPE_A, 4, 1))
        .unwrap()
    else {
        panic!();
    };
    fd.mark_writing(res).unwrap();
    let w = build_witnesses(SCOPE_A, FORMAT_FIXTURE, None, 0, &[1, 2, 3, 4], |_| None).unwrap();
    let anchor = FrontierAnchor::Root { scope: SCOPE_A };
    let CommitOutcome::Published { id } = fd
        .commit_frontier(
            res,
            make_commit(SCOPE_A, 4, anchor, vec![anchor], w),
            |_, _| true,
        )
        .unwrap()
    else {
        panic!();
    };
    let orig_alloc = res.alloc;
    assert_eq!(orig_alloc.pool, local);

    // 1. Begin move HostLocal -> HostPool, then abort with delayed fences.
    let mv_abort = fd
        .begin_move(id, FrontierRouteTier::HostPool, None)
        .unwrap();
    assert_eq!(mv_abort.src, orig_alloc);
    assert_eq!(mv_abort.dst.pool, pool);
    assert_eq!(fd.get(id).unwrap().state, FrontierState::Moving);

    // Source remains readable while Moving!
    let (r_during_abort, grant_a) = fd.pin_frontier_read(id).unwrap();
    assert_eq!(grant_a.alloc, orig_alloc);

    // Abort with only dst fenced first; src still holds move read fence.
    fd.abort_move(mv_abort.move_id, false, true).unwrap();
    assert_eq!(
        fd.slot_state(mv_abort.dst.pool, mv_abort.dst.slot)
            .unwrap()
            .0,
        FrontierState::Free
    );
    fd.check_invariants().unwrap();
    // Complete remaining src fence -> healthy source returns to Ready!
    fd.finish_move_fences(mv_abort.move_id, true, true).unwrap();
    assert_eq!(fd.get(id).unwrap().state, FrontierState::Ready);
    assert_eq!(fd.get(id).unwrap().alloc, orig_alloc);
    assert!(fd.unpin_frontier_read(r_during_abort).unwrap());

    // 2. Successful atomic swap HostLocal -> HostPool with concurrent readers on old source!
    let (r_before, g_before) = fd.pin_frontier_read(id).unwrap();
    assert_eq!(g_before.alloc, orig_alloc);
    let mv_ok = fd
        .begin_move(id, FrontierRouteTier::HostPool, None)
        .unwrap();
    let (r_during, g_during) = fd.pin_frontier_read(id).unwrap();
    assert_eq!(g_during.alloc, orig_alloc);

    // Cannot commit before both fences complete.
    assert_eq!(
        fd.commit_move(mv_ok.move_id, true, false),
        Err(FrontierError::MoveFencePending)
    );
    fd.commit_move(mv_ok.move_id, true, true).unwrap();
    assert_eq!(fd.get(id).unwrap().state, FrontierState::Ready);
    assert_eq!(fd.get(id).unwrap().alloc, mv_ok.dst);

    // New reader pins the NEW destination slot!
    let (r_after, g_after) = fd.pin_frontier_read(id).unwrap();
    assert_eq!(g_after.alloc, mv_ok.dst);

    // Old source stays Retiring (NOT Free!) until BOTH old readers unpin!
    assert_eq!(
        fd.slot_state(orig_alloc.pool, orig_alloc.slot).unwrap().0,
        FrontierState::Retiring
    );
    assert!(fd.unpin_frontier_read(r_before).unwrap());
    assert_eq!(
        fd.slot_state(orig_alloc.pool, orig_alloc.slot).unwrap().0,
        FrontierState::Retiring
    );
    assert!(fd.unpin_frontier_read(r_during).unwrap());
    assert_eq!(
        fd.slot_state(orig_alloc.pool, orig_alloc.slot).unwrap().0,
        FrontierState::Free
    );
    assert!(fd.unpin_frontier_read(r_after).unwrap());

    // 3. Destination node failure during move preserves healthy source!
    let mv_fail = fd
        .begin_move(id, FrontierRouteTier::HostLocal, Some(FrontierNodeId(1)))
        .unwrap();
    fd.invalidate_node(FrontierNodeId(1), true);
    assert_eq!(
        fd.commit_move(mv_fail.move_id, true, true),
        Err(FrontierError::DestinationFailed)
    );
    // Group is STILL Ready on healthy HostPool node 2!
    assert_eq!(fd.get(id).unwrap().state, FrontierState::Ready);
    assert_eq!(fd.get(id).unwrap().alloc, mv_ok.dst);
    fd.check_invariants().unwrap();
}

#[test]
fn cascading_anchor_eviction_and_incarnation_rebuild_invalidate_dependents() {
    let (mut dir, gpu, local, _) = setup_dir_with_host_frontiers(2, 4, 2);
    let p1 = PageKey(1);
    let p2 = PageKey(2);
    seal_pages(&mut dir, gpu, &[p1, p2]);
    let inc1 = dir.page_incarnation(p1).unwrap();
    let inc2 = dir.page_incarnation(p2).unwrap();
    let a1 = FrontierAnchor::Page {
        key: p1,
        incarnation: inc1,
    };
    let a2 = FrontierAnchor::Page {
        key: p2,
        incarnation: inc2,
    };

    // Publish a frontier at F = 140 (2 full pages + 12-token tail), indexed at
    // both p1 (ending at 64) and p2 (ending at 128) covering the last 128 tokens.
    let tokens_after_p1: Vec<u32> = (65..=140).collect();
    let witnesses = build_witnesses(
        SCOPE_A,
        FORMAT_FIXTURE,
        Some(p1),
        64,
        &tokens_after_p1,
        |_| None,
    )
    .unwrap();

    let ReserveFrontierOutcome::Reserved(res) = dir
        .reserve_frontier(reserve_req(FrontierPoint::Output, SCOPE_A, 140, 1))
        .unwrap()
    else {
        panic!();
    };
    dir.mark_frontier_writing(res).unwrap();
    let CommitOutcome::Published { id } = dir
        .commit_frontier(
            res,
            make_commit(SCOPE_A, 140, a2, vec![a1, a2], witnesses.clone()),
        )
        .unwrap()
    else {
        panic!();
    };

    // Pin a reader on `id`, AND start a second in-flight write anchored on old incarnation `inc2`.
    let (rpin, _) = dir.pin_frontier_read(id).unwrap();
    let ReserveFrontierOutcome::Reserved(stale_res) = dir
        .reserve_frontier(reserve_req(FrontierPoint::Prompt, SCOPE_A, 140, 2))
        .unwrap()
    else {
        panic!();
    };
    dir.mark_frontier_writing(stale_res).unwrap();

    // Evict p2 from Directory (last copy lost!) -> immediately cascades invalidation to `id`!
    let mut moves = Vec::new();
    let reclaimed = dir.reclaim(
        &Reclaim {
            pool: gpu,
            kind: KIND_A,
            target_free: 1,
            max_nodes: 8,
        },
        &mut moves,
    );
    assert!(reclaimed.pages_removed >= 1);
    assert!(dir.page_incarnation(p2).is_none());

    // `id` is immediately unsearchable and Retiring (slot stays reserved until reader unpins!).
    let cands = dir.find_frontier_candidates(&FrontierLookupQuery {
        scope: SCOPE_A,
        format: FORMAT_FIXTURE,
        tp_layout: TP4,
        exact_key: None,
        anchors: &[a1, a2],
        max_candidates: 8,
    });
    assert!(cands.is_empty());
    assert_eq!(
        dir.frontiers().get(id).unwrap().state,
        FrontierState::Retiring
    );
    assert_eq!(
        dir.frontiers()
            .slot_state(res.alloc.pool, res.alloc.slot)
            .unwrap()
            .0,
        FrontierState::Retiring
    );

    // Unpinning returns Ok(false) (invalidated during read) and transitions slot Retiring -> Free!
    assert!(!dir.unpin_frontier_read(rpin).unwrap());
    assert_eq!(
        dir.frontiers()
            .slot_state(res.alloc.pool, res.alloc.slot)
            .unwrap()
            .0,
        FrontierState::Free
    );
    assert!(dir.frontiers().get(id).is_none());

    // Rebuild p1 & p2 -> Directory assigns strictly newer incarnations!
    seal_pages(&mut dir, gpu, &[p1, p2]);
    let new_inc2 = dir.page_incarnation(p2).unwrap();
    assert!(new_inc2 > inc2);

    // Stale in-flight write carrying old `inc2` MUST be rejected and its slot freed!
    let err = dir
        .commit_frontier(
            stale_res,
            make_commit(SCOPE_A, 140, a2, vec![a1, a2], witnesses),
        )
        .unwrap_err();
    assert_eq!(err, FrontierError::AnchorMissing);
    assert_eq!(dir.frontiers().pool_stats(local).unwrap().free_groups, 4);
    dir.check_invariants().unwrap();
}

#[test]
fn anchor_bucket_lookup_and_rolling_witnesses_prove_interior_cuts_and_media() {
    let mut fd = FrontierDirectory::new();
    let _local = fd
        .register_host_pool(FrontierPoolSpec {
            node: FrontierNodeId(1),
            tier: FrontierRouteTier::HostLocal,
            capacity_groups: 4,
            group_bytes: GROUP_BYTES,
            region_ids: smallvec![],
        })
        .unwrap();

    // Design doc example: F=8192 (aligned, tail=0), indexed at page 127 (8128) and page 128 (8192).
    // A new prompt matches through R=8128 and shares 22 tokens [8128, 8150) inside sealed page 128!
    let p127 = PageKey(127);
    let p128 = PageKey(128);
    let a127 = FrontierAnchor::Page {
        key: p127,
        incarnation: 1,
    };
    let a128 = FrontierAnchor::Page {
        key: p128,
        incarnation: 2,
    };

    let page128_tokens: Vec<u32> = (0..64).map(|i| 1000 + i).collect();
    let media_tag = [0xAB; 16];
    let witnesses = build_witnesses(
        SCOPE_A,
        FORMAT_FIXTURE,
        Some(p127),
        8128,
        &page128_tokens,
        |i| (i == 10).then_some(media_tag),
    )
    .unwrap();

    let ReserveFrontierOutcome::Reserved(res) = fd
        .reserve_frontier(reserve_req(FrontierPoint::Output, SCOPE_A, 8192, 1))
        .unwrap()
    else {
        panic!();
    };
    fd.mark_writing(res).unwrap();
    let CommitOutcome::Published { id } = fd
        .commit_frontier(
            res,
            make_commit(SCOPE_A, 8192, a128, vec![a127, a128], witnesses.clone()),
            |_, _| true,
        )
        .unwrap()
    else {
        panic!();
    };

    // New request has R=8128 (anchor a127), looks up bucket a127 -> finds F=8192!
    let cands = fd.find_candidates(&FrontierLookupQuery {
        scope: SCOPE_A,
        format: FORMAT_FIXTURE,
        tp_layout: TP4,
        exact_key: None,
        anchors: &[a127],
        max_candidates: 4,
    });
    assert_eq!(cands.len(), 1);
    assert_eq!(cands[0].id, id);
    assert!(!cands[0].exact);
    assert_eq!(cands[0].position, 8192);
    assert_eq!(cands[0].tail_len, 0);

    // Tenant isolation: SCOPE_B sees ZERO candidates for the same anchor!
    let other_scope = fd.find_candidates(&FrontierLookupQuery {
        scope: SCOPE_B,
        format: FORMAT_FIXTURE,
        tp_layout: TP4,
        exact_key: None,
        anchors: &[a127, a128],
        max_candidates: 4,
    });
    assert!(other_scope.is_empty());

    // Exact lookup puts exact candidate FIRST!
    let exact_key = fd.get(id).unwrap().exact_key().unwrap();
    let exact_cands = fd.find_candidates(&FrontierLookupQuery {
        scope: SCOPE_A,
        format: FORMAT_FIXTURE,
        tp_layout: TP4,
        exact_key: Some(exact_key),
        anchors: &[a127],
        max_candidates: 1,
    });
    assert_eq!(exact_cands.len(), 1);
    assert!(exact_cands[0].exact);
    assert_eq!(exact_cands[0].id, id);

    // Probe matching 22 tokens [8128, 8150) with matching media at index 10 -> proves cut at 8150!
    let mut new_tokens = page128_tokens[..22].to_vec();
    new_tokens.push(9999); // diverges at 8151
    let probe_match = build_witnesses(
        SCOPE_A,
        FORMAT_FIXTURE,
        Some(p127),
        8128,
        &new_tokens,
        |i| (i == 10).then_some(media_tag),
    )
    .unwrap();
    let rec = fd.get(id).unwrap();
    assert_eq!(rec.longest_matching_cut(&probe_match), Some(8150));

    // Same tokens but missing/different media digest at index 10 -> diverges at 8138 (before index 10)!
    let probe_bad_media = build_witnesses(
        SCOPE_A,
        FORMAT_FIXTURE,
        Some(p127),
        8128,
        &new_tokens,
        |_| None,
    )
    .unwrap();
    assert_eq!(rec.longest_matching_cut(&probe_bad_media), Some(8138));
}

#[test]
fn separate_transfer_queues_prevent_optional_frontiers_from_starving_mandatory_pd() {
    let mut q: FrontierTransferQueues<u32, u32> = FrontierTransferQueues::new(4, 2, 2, 2);

    // Flood optional frontier queue past capacity -> extra optional writes skip cleanly.
    assert!(q.try_enqueue_optional(100));
    assert!(q.try_enqueue_optional(101));
    assert!(!q.try_enqueue_optional(102));
    assert_eq!(q.counters().optional_skipped_backpressure, 1);

    // Mandatory P/D transfers still enqueue cleanly and strictly preempt optional dispatch!
    q.enqueue_mandatory(1).unwrap();
    q.enqueue_mandatory(2).unwrap();
    assert_eq!(q.pop_optional(), None); // mandatory waiting!
    assert_eq!(q.pop_mandatory(), Some(1));
    assert_eq!(q.pop_optional(), None); // mandatory still waiting!
    assert_eq!(q.pop_mandatory(), Some(2));
    // Now mandatory queue is empty -> optional writes can proceed on their own lane!
    assert_eq!(q.pop_optional(), Some(100));
    q.complete_mandatory();
    q.complete_mandatory();
    q.complete_optional();
    assert_eq!(q.counters().mandatory_completed, 2);
    assert_eq!(q.counters().optional_completed, 1);
    assert!(!q.try_start_direct_optional());
    assert_eq!(q.pop_optional(), Some(101));
    assert!(q.try_start_direct_optional());
    assert!(!q.try_start_direct_optional());
    q.complete_optional();
    q.complete_optional();
    assert_eq!(q.counters().optional_in_flight, 0);
}

// ---- Randomized property test interleaving every operation ----

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn range(&mut self, upper: usize) -> usize {
        if upper == 0 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }
}

#[derive(Default)]
struct ShadowSlotFence {
    active_gen: Option<u64>,
    read_fences: u32,
    write_fences: u32,
    quarantined: bool,
}

#[test]
fn randomized_property_test_enforces_fences_single_owner_and_no_gpu_or_storage_leaks() {
    for seed in [
        0x1234_5678_9ABC_DEF0u64,
        0xCAFE_BABE_DEAD_BEEFu64,
        42,
        20261214,
    ] {
        run_property_seed(seed, 1200);
    }
}

fn run_property_seed(seed: u64, steps: usize) {
    let mut rng = XorShift64(seed);
    let mut dir = Directory::new(&[Coverage::EveryPage, Coverage::EveryPage]);
    let gpu_slots = 12u32;
    let r_a = dir.add_region(KIND_A, gpu_slots).unwrap();
    let r_b = dir.add_region(KIND_B, gpu_slots).unwrap();
    let gpu = dir
        .add_pool(&PoolSpec {
            class: PoolClass::Workspace,
            quotas: &[(r_a, gpu_slots), (r_b, gpu_slots)],
            next: None,
        })
        .unwrap();

    // Register 2 HostLocal pools and 2 HostPool pools across 4 host nodes.
    let mut pools = Vec::new();
    for (node_id, tier, cap) in [
        (1u32, FrontierRouteTier::HostLocal, 3u32),
        (2, FrontierRouteTier::HostLocal, 2),
        (3, FrontierRouteTier::HostPool, 3),
        (4, FrontierRouteTier::HostPool, 3),
    ] {
        let pid = dir
            .register_frontier_pool(FrontierPoolSpec {
                node: FrontierNodeId(node_id),
                tier,
                capacity_groups: cap,
                group_bytes: GROUP_BYTES,
                region_ids: smallvec![],
            })
            .unwrap();
        pools.push((pid, FrontierNodeId(node_id), tier));
    }

    // Shadow oracle tracking active physical fences per (pool, slot).
    let mut shadow: HashMap<(FrontierPoolId, u32), ShadowSlotFence> = HashMap::new();
    let mut reserved: Vec<(FrontierReservation, u64, FrontierAnchor, Vec<CutWitness>)> = Vec::new();
    let mut writing: Vec<(FrontierReservation, u64, FrontierAnchor, Vec<CutWitness>)> = Vec::new();
    let mut unfenced_aborts: Vec<FrontierReservation> = Vec::new();
    let mut live_groups: Vec<FrontierGroupId> = Vec::new();
    let mut read_pins: Vec<(FrontierReadPin, FrontierReadGrant)> = Vec::new();
    let mut active_moves: Vec<(FrontierMoveGrant, bool, bool, bool)> = Vec::new(); // (grant, aborted, src_fenced, dst_fenced)
    let mut quarantined: Vec<FrontierSlotAlloc> = Vec::new();

    // 4 logical page keys forming a small chain.
    let page_keys = [PageKey(11), PageKey(22), PageKey(33), PageKey(44)];
    seal_pages(&mut dir, gpu, &page_keys[..2]);

    let mut epoch = 1u64;

    let check_shadow_reuse = |shadow: &HashMap<(FrontierPoolId, u32), ShadowSlotFence>,
                              alloc: FrontierSlotAlloc| {
        if let Some(st) = shadow.get(&(alloc.pool, alloc.slot)) {
            assert_eq!(
                st.read_fences, 0,
                "seed={seed}: slot {:?} reused while {} read fences active!",
                alloc, st.read_fences
            );
            assert_eq!(
                st.write_fences, 0,
                "seed={seed}: slot {:?} reused while {} write fences active!",
                alloc, st.write_fences
            );
            assert!(
                !st.quarantined,
                "seed={seed}: slot {:?} reused while quarantined!",
                alloc
            );
            if let Some(prev_gen) = st.active_gen {
                assert!(
                    alloc.generation > prev_gen,
                    "seed={seed}: slot {:?} generation did not strictly increase ({} <= {prev_gen})",
                    alloc,
                    alloc.generation
                );
            }
        }
    };

    for step in 0..steps {
        let op = rng.range(16);
        match op {
            // 0..=2: Reserve a new frontier group (HostLocal with HostPool fallback).
            0..=2 => {
                epoch += 1;
                let use_root = rng.range(3) == 0;
                let (pos, anchor, witnesses) = if use_root {
                    let pos = (rng.range(16) + 1) as u64;
                    let toks: Vec<u32> =
                        (0..pos as u32).map(|i| i + (rng.range(4) as u32)).collect();
                    let w =
                        build_witnesses(SCOPE_A, FORMAT_FIXTURE, None, 0, &toks, |_| None).unwrap();
                    (pos, FrontierAnchor::Root { scope: SCOPE_A }, w)
                } else {
                    let idx = rng.range(page_keys.len());
                    let key = page_keys[idx];
                    let inc = dir.page_incarnation(key).unwrap_or(999_999); // deliberately allow stale/missing
                    let tail = rng.range(12) as u64;
                    let base = ((idx + 1) as u64) * u64::from(PAGE_TOKENS);
                    let pos = base + tail;
                    let toks: Vec<u32> = (0..tail as u32)
                        .map(|i| 500 + i + (rng.range(3) as u32))
                        .collect();
                    let w =
                        build_witnesses(SCOPE_A, FORMAT_FIXTURE, Some(key), base, &toks, |_| None)
                            .unwrap();
                    (
                        pos,
                        FrontierAnchor::Page {
                            key,
                            incarnation: inc,
                        },
                        w,
                    )
                };
                let point = if rng.range(2) == 0 {
                    FrontierPoint::Prompt
                } else {
                    FrontierPoint::Output
                };
                let req = ReserveFrontierReq {
                    point,
                    scope: SCOPE_A,
                    format: FORMAT_FIXTURE,
                    tp_layout: TP4,
                    position: pos,
                    epoch,
                    preferred_tier: FrontierRouteTier::HostLocal,
                    preferred_node: Some(FrontierNodeId((rng.range(2) + 1) as u32)),
                    allow_host_pool_fallback: true,
                };
                if let Ok(ReserveFrontierOutcome::Reserved(res)) = dir.reserve_frontier(req) {
                    // NEVER GPU or Storage!
                    assert!(matches!(
                        res.alloc.tier,
                        FrontierTier::HostLocal | FrontierTier::HostPool
                    ));
                    check_shadow_reuse(&shadow, res.alloc);
                    let st = shadow.entry((res.alloc.pool, res.alloc.slot)).or_default();
                    st.active_gen = Some(res.alloc.generation);
                    st.write_fences += 1;
                    reserved.push((res, pos, anchor, witnesses));
                }
            }
            // 3..=4: Transition Reserved -> Writing (or abort Reserved).
            3..=4 => {
                if !reserved.is_empty() {
                    let i = rng.range(reserved.len());
                    let (res, pos, anchor, w) = reserved.swap_remove(i);
                    if rng.range(5) == 0 {
                        let fenced = rng.range(2) == 0;
                        let _ = dir.abort_frontier_write(res, fenced);
                        if fenced {
                            shadow
                                .get_mut(&(res.alloc.pool, res.alloc.slot))
                                .unwrap()
                                .write_fences -= 1;
                        } else {
                            unfenced_aborts.push(res);
                        }
                    } else {
                        match dir.mark_frontier_writing(res) {
                            Ok(()) => writing.push((res, pos, anchor, w)),
                            Err(FrontierError::Invalidated) => {
                                // Still holds writer fence until fenced!
                                unfenced_aborts.push(res);
                            }
                            Err(e) => panic!("unexpected mark_writing error: {e:?}"),
                        }
                    }
                }
            }
            // 5..=6: Commit Writing -> Ready (or reject/coalesce/abort).
            5..=6 => {
                if !writing.is_empty() {
                    let i = rng.range(writing.len());
                    let (res, pos, anchor, w) = writing.swap_remove(i);
                    let mut commit = make_commit(SCOPE_A, pos, anchor, vec![anchor], w);
                    if rng.range(8) == 0 {
                        // Incomplete rank receipt test
                        commit.completed_ranks = TP4.rank_count - 1;
                    }
                    match dir.commit_frontier(res, commit) {
                        Ok(CommitOutcome::Published { id }) => {
                            shadow
                                .get_mut(&(res.alloc.pool, res.alloc.slot))
                                .unwrap()
                                .write_fences -= 1;
                            live_groups.push(id);
                        }
                        Ok(CommitOutcome::Coalesced { .. })
                        | Err(FrontierError::AnchorMissing)
                        | Err(FrontierError::IncompleteReceipts)
                        | Err(FrontierError::Invalidated) => {
                            shadow
                                .get_mut(&(res.alloc.pool, res.alloc.slot))
                                .unwrap()
                                .write_fences -= 1;
                        }
                        Err(e) => panic!("unexpected commit error at step {step}: {e:?}"),
                    }
                }
            }
            // 7: Finish delayed writer fence for aborted/invalidated reservations.
            7 => {
                if !unfenced_aborts.is_empty() {
                    let i = rng.range(unfenced_aborts.len());
                    let res = unfenced_aborts.swap_remove(i);
                    if dir.finish_frontier_writer_fence(res).is_ok() {
                        shadow
                            .get_mut(&(res.alloc.pool, res.alloc.slot))
                            .unwrap()
                            .write_fences -= 1;
                    }
                }
            }
            // 8: Pin a fork read on a live group.
            8 => {
                if !live_groups.is_empty() {
                    let i = rng.range(live_groups.len());
                    let gid = live_groups[i];
                    match dir.pin_frontier_read(gid) {
                        Ok((pin, grant)) => {
                            shadow
                                .get_mut(&(grant.alloc.pool, grant.alloc.slot))
                                .unwrap()
                                .read_fences += 1;
                            read_pins.push((pin, grant));
                        }
                        Err(FrontierError::UnknownGroup(_)) | Err(FrontierError::Invalidated) => {
                            live_groups.swap_remove(i);
                        }
                        Err(e) => panic!("unexpected pin error: {e:?}"),
                    }
                }
            }
            // 9: Unpin a fork read.
            9 => {
                if !read_pins.is_empty() {
                    let i = rng.range(read_pins.len());
                    let (pin, grant) = read_pins.swap_remove(i);
                    let _valid = dir.unpin_frontier_read(pin).unwrap();
                    shadow
                        .get_mut(&(grant.alloc.pool, grant.alloc.slot))
                        .unwrap()
                        .read_fences -= 1;
                    // Duplicate unpin MUST fail.
                    assert_eq!(
                        dir.unpin_frontier_read(pin),
                        Err(FrontierError::UnknownReadPin)
                    );
                }
            }
            // 10: Begin atomic HostLocal <-> HostPool move.
            10 => {
                if !live_groups.is_empty() {
                    let i = rng.range(live_groups.len());
                    let gid = live_groups[i];
                    let dst_tier = if rng.range(2) == 0 {
                        FrontierRouteTier::HostPool
                    } else {
                        FrontierRouteTier::HostLocal
                    };
                    if let Ok(mv) = dir.begin_frontier_move(gid, dst_tier, None) {
                        check_shadow_reuse(&shadow, mv.dst);
                        shadow
                            .get_mut(&(mv.src.pool, mv.src.slot))
                            .unwrap()
                            .read_fences += 1;
                        let dst_st = shadow.entry((mv.dst.pool, mv.dst.slot)).or_default();
                        dst_st.active_gen = Some(mv.dst.generation);
                        dst_st.write_fences += 1;
                        active_moves.push((mv, false, false, false));
                    }
                }
            }
            // 11: Progress / commit / abort an active move.
            11 => {
                if !active_moves.is_empty() {
                    let i = rng.range(active_moves.len());
                    let (mv, aborted, src_fenced, dst_fenced) = active_moves[i];
                    if !aborted && rng.range(2) == 0 {
                        // Commit move
                        let _ = dir.commit_frontier_move(mv.move_id, true, true);
                        shadow
                            .get_mut(&(mv.src.pool, mv.src.slot))
                            .unwrap()
                            .read_fences -= 1;
                        shadow
                            .get_mut(&(mv.dst.pool, mv.dst.slot))
                            .unwrap()
                            .write_fences -= 1;
                        active_moves.swap_remove(i);
                    } else {
                        let new_src = src_fenced || rng.range(2) == 0;
                        let new_dst = dst_fenced || rng.range(2) == 0;
                        if !aborted {
                            dir.abort_frontier_move(mv.move_id, new_src, new_dst)
                                .unwrap();
                        } else {
                            dir.finish_frontier_move_fences(mv.move_id, new_src, new_dst)
                                .unwrap();
                        }
                        if new_src && !src_fenced {
                            shadow
                                .get_mut(&(mv.src.pool, mv.src.slot))
                                .unwrap()
                                .read_fences -= 1;
                        }
                        if new_dst && !dst_fenced {
                            shadow
                                .get_mut(&(mv.dst.pool, mv.dst.slot))
                                .unwrap()
                                .write_fences -= 1;
                        }
                        if new_src && new_dst {
                            active_moves.swap_remove(i);
                        } else {
                            active_moves[i] = (mv, true, new_src, new_dst);
                        }
                    }
                }
            }
            // 12: Directory page eviction or page seal/rebuild (cascading anchor invalidation!).
            12 => {
                if rng.range(2) == 0 {
                    let mut moves = Vec::new();
                    dir.reclaim(
                        &Reclaim {
                            pool: gpu,
                            kind: KIND_A,
                            target_free: gpu_slots,
                            max_nodes: 2,
                        },
                        &mut moves,
                    );
                } else {
                    // Seal missing prefix pages (rebuilding evicted pages with new incarnations!).
                    let mut existing = 0;
                    for &k in &page_keys {
                        if dir.page_incarnation(k).is_some() {
                            existing += 1;
                        } else {
                            break;
                        }
                    }
                    if existing < page_keys.len() {
                        let target = existing + 1;
                        let lease = dir
                            .admit(&Admit {
                                keys: &page_keys[..existing],
                                use_pages: existing as u32,
                                workspace: gpu,
                                need: KindSet::new(),
                                new_pages: (target - existing) as u32,
                                private: &[],
                                accounted: 0,
                            })
                            .unwrap();
                        for &k in &page_keys[existing..target] {
                            dir.seal(lease, k, &[]).unwrap();
                        }
                        dir.release(lease).unwrap();
                    }
                }
            }
            // 13: Explicit group invalidation with optional quarantine + release.
            13 => {
                if !quarantined.is_empty() && rng.range(2) == 0 {
                    let i = rng.range(quarantined.len());
                    let alloc = quarantined.swap_remove(i);
                    if dir.release_quarantined_frontier_slot(alloc).is_ok() {
                        shadow
                            .get_mut(&(alloc.pool, alloc.slot))
                            .unwrap()
                            .quarantined = false;
                    }
                } else if !live_groups.is_empty() {
                    let i = rng.range(live_groups.len());
                    let gid = live_groups.swap_remove(i);
                    if let Some(rec) = dir.frontiers().get(gid).cloned() {
                        let q = rng.range(2) == 0;
                        if dir.invalidate_frontier_group(gid, q).is_ok() && q {
                            shadow
                                .get_mut(&(rec.alloc.pool, rec.alloc.slot))
                                .unwrap()
                                .quarantined = true;
                            quarantined.push(rec.alloc);
                        }
                    }
                }
            }
            // 14: Verify Storage/GPU rejections stay rejected at every step.
            14 => {
                assert_eq!(
                    dir.reserve_frontier(ReserveFrontierReq {
                        preferred_tier: FrontierRouteTier::Storage { priority: 0 },
                        ..reserve_req(FrontierPoint::Prompt, SCOPE_A, 1, epoch)
                    }),
                    Err(FrontierError::StorageTierRejected)
                );
                assert_eq!(
                    dir.export_frontier_inventory(),
                    Err(FrontierError::InventoryExportRejected)
                );
            }
            // 15: Periodically fail one pool's node once near the end of the run to test node loss.
            15 => {
                if step == steps * 3 / 4 {
                    let (_, node, _) = pools[1];
                    dir.invalidate_frontier_node(node, false);
                }
            }
            _ => unreachable!(),
        }

        // Assert ALL invariants after EVERY single step!
        dir.check_invariants().unwrap_or_else(|e| {
            panic!("seed={seed} step={step} op={op}: invariant violation: {e}")
        });

        // Assert zero idle GPU checkpoints!
        assert_eq!(dir.checkpoint_count(gpu), 0);

        // Assert shadow fence oracle agrees with Directory's physical slots.
        for (&(pid, sidx), st) in &shadow {
            let (actual_r, actual_w) = dir.frontiers().slot_fences(pid, sidx).unwrap();
            assert_eq!(
                (actual_r, actual_w),
                (st.read_fences, st.write_fences),
                "seed={seed} step={step}: fence drift on ({pid:?}, {sidx})"
            );
            let (state, _) = dir.frontiers().slot_state(pid, sidx).unwrap();
            if st.read_fences > 0 || st.write_fences > 0 || st.quarantined {
                assert_ne!(
                    state,
                    FrontierState::Free,
                    "seed={seed} step={step}: fenced/quarantined slot ({pid:?}, {sidx}) became Free!"
                );
            }
        }
    }

    // Drain all outstanding fences and confirm every live slot returns cleanly!
    for (res, _, _, _) in reserved.drain(..) {
        let _ = dir.abort_frontier_write(res, true);
    }
    for (res, _, _, _) in writing.drain(..) {
        let _ = dir.abort_frontier_write(res, true);
    }
    for res in unfenced_aborts.drain(..) {
        let _ = dir.finish_frontier_writer_fence(res);
    }
    for (pin, _) in read_pins.drain(..) {
        let _ = dir.unpin_frontier_read(pin);
    }
    for (mv, aborted, _, _) in active_moves.drain(..) {
        if aborted {
            let _ = dir.finish_frontier_move_fences(mv.move_id, true, true);
        } else {
            let _ = dir.abort_frontier_move(mv.move_id, true, true);
        }
    }
    for alloc in quarantined.drain(..) {
        let _ = dir.release_quarantined_frontier_slot(alloc);
    }

    dir.check_invariants().unwrap();
    assert!(dir.frontiers().is_quiescent());

    // Ensure no two live searchable records share the same physical slot.
    let mut seen_slots = HashSet::new();
    for rec in dir.frontiers().searchable_records() {
        assert!(
            seen_slots.insert((rec.alloc.pool, rec.alloc.slot)),
            "duplicate physical slot owner among searchable records"
        );
    }
}

#[test]
fn component_drains_exclude_frontier_writes_and_wait_for_pinned_move_sources() {
    let mut dir = Directory::new(&[Coverage::EveryPage, Coverage::EveryPage]);
    let a = dir.add_region(KIND_A, 1).unwrap();
    let b = dir.add_region(KIND_B, 1).unwrap();
    let c = dir.add_region(KIND_A, 1).unwrap();
    dir.set_region_read_only(b).unwrap();
    let local = dir
        .register_frontier_pool(FrontierPoolSpec {
            node: FrontierNodeId(1),
            tier: FrontierRouteTier::HostLocal,
            capacity_groups: 1,
            group_bytes: GROUP_BYTES,
            region_ids: smallvec![a, b],
        })
        .unwrap();
    let req = reserve_req(FrontierPoint::Prompt, SCOPE_A, 4, 1);
    assert!(matches!(
        dir.reserve_frontier(req),
        Ok(ReserveFrontierOutcome::Skipped(_))
    ));
    dir.set_region_draining(a, true).unwrap();
    dir.set_region_draining(b, false).unwrap();
    assert!(dir.frontiers().pool_stats(local).unwrap().draining);
    dir.set_region_draining(a, false).unwrap();
    let ReserveFrontierOutcome::Reserved(res) = dir.reserve_frontier(req).unwrap() else {
        panic!("all components writable")
    };
    dir.mark_frontier_writing(res).unwrap();
    assert!(dir.region_in_use(a) && dir.region_in_use(b));
    let w = build_witnesses(SCOPE_A, FORMAT_FIXTURE, None, 0, &[1, 2, 3, 4], |_| None).unwrap();
    let anchor = FrontierAnchor::Root { scope: SCOPE_A };
    dir.commit_frontier(res, make_commit(SCOPE_A, 4, anchor, vec![anchor], w))
        .unwrap();
    assert!(!dir.region_in_use(a));
    dir.register_frontier_pool(FrontierPoolSpec {
        node: FrontierNodeId(2),
        tier: FrontierRouteTier::HostPool,
        capacity_groups: 1,
        group_bytes: GROUP_BYTES,
        region_ids: smallvec![c],
    })
    .unwrap();
    let (pin, _) = dir.pin_frontier_read(res.group).unwrap();
    let mv = dir
        .begin_frontier_move(res.group, FrontierRouteTier::HostPool, None)
        .unwrap();
    assert!(dir.region_in_use(c));
    dir.commit_frontier_move(mv.move_id, true, true).unwrap();
    assert!(!dir.region_in_use(c));
    assert!(dir.region_in_use(a) && dir.region_in_use(b));
    dir.unpin_frontier_read(pin).unwrap();
    assert!(!dir.region_in_use(a) && !dir.region_in_use(b));
    dir.check_invariants().unwrap();
}

#[test]
fn frontier_move_invalidates_readers_on_detached_source() {
    let (mut dir, _, _, _) = setup_dir_with_host_frontiers(4, 1, 1);
    let fd = dir.frontiers_mut();
    let ReserveFrontierOutcome::Reserved(res) = fd
        .reserve_frontier(reserve_req(FrontierPoint::Output, SCOPE_A, 4, 1))
        .unwrap()
    else {
        panic!()
    };
    fd.mark_writing(res).unwrap();
    let w = build_witnesses(SCOPE_A, FORMAT_FIXTURE, None, 0, &[1, 2, 3, 4], |_| None).unwrap();
    let anchor = FrontierAnchor::Root { scope: SCOPE_A };
    fd.commit_frontier(
        res,
        make_commit(SCOPE_A, 4, anchor, vec![anchor], w),
        |_, _| true,
    )
    .unwrap();
    let (pin, _) = fd.pin_frontier_read(res.group).unwrap();
    let mv = fd
        .begin_move(res.group, FrontierRouteTier::HostPool, None)
        .unwrap();
    fd.commit_move(mv.move_id, true, true).unwrap();
    fd.invalidate_group(res.group, false).unwrap();
    assert!(!fd.unpin_frontier_read(pin).unwrap());
    assert!(fd.is_quiescent());
    fd.check_invariants().unwrap();
}

#[test]
fn frontier_reservation_rejects_wrong_epoch_and_oversize_payload() {
    let (mut dir, _, _, _) = setup_dir_with_host_frontiers(4, 1, 1);
    let fd = dir.frontiers_mut();
    let ReserveFrontierOutcome::Reserved(res) = fd
        .reserve_frontier(reserve_req(FrontierPoint::Output, SCOPE_A, 4, 1))
        .unwrap()
    else {
        panic!()
    };
    let stale = FrontierReservation {
        epoch: res.epoch + 1,
        ..res
    };
    assert_eq!(fd.mark_writing(stale), Err(FrontierError::StaleGeneration));
    fd.mark_writing(res).unwrap();
    assert_eq!(
        fd.abort_frontier_write(stale, true),
        Err(FrontierError::StaleGeneration)
    );
    let w = build_witnesses(SCOPE_A, FORMAT_FIXTURE, None, 0, &[1, 2, 3, 4], |_| None).unwrap();
    let anchor = FrontierAnchor::Root { scope: SCOPE_A };
    let mut commit = make_commit(SCOPE_A, 4, anchor, vec![anchor], w);
    commit.payload_bytes = GROUP_BYTES + 1;
    assert!(matches!(
        fd.commit_frontier(res, commit, |_, _| true),
        Err(FrontierError::InvalidCommit(_))
    ));
    assert!(fd.is_quiescent());
    fd.check_invariants().unwrap();
}

#[test]
fn frontier_abort_source_first_keeps_group_generation_until_destination_fences() {
    let (mut dir, _, _, _) = setup_dir_with_host_frontiers(4, 1, 1);
    let fd = dir.frontiers_mut();
    let ReserveFrontierOutcome::Reserved(res) = fd
        .reserve_frontier(reserve_req(FrontierPoint::Output, SCOPE_A, 4, 1))
        .unwrap()
    else {
        panic!()
    };
    fd.mark_writing(res).unwrap();
    let w = build_witnesses(SCOPE_A, FORMAT_FIXTURE, None, 0, &[1, 2, 3, 4], |_| None).unwrap();
    let anchor = FrontierAnchor::Root { scope: SCOPE_A };
    fd.commit_frontier(
        res,
        make_commit(SCOPE_A, 4, anchor, vec![anchor], w),
        |_, _| true,
    )
    .unwrap();
    let mv = fd
        .begin_move(res.group, FrontierRouteTier::HostPool, None)
        .unwrap();
    fd.abort_move(mv.move_id, true, false).unwrap();
    fd.invalidate_group(res.group, false).unwrap();
    let replacement = fd
        .reserve_frontier(reserve_req(FrontierPoint::Output, SCOPE_A, 4, 2))
        .unwrap();
    fd.check_invariants().unwrap();
    fd.finish_move_fences(mv.move_id, false, true).unwrap();
    if let ReserveFrontierOutcome::Reserved(next) = replacement {
        fd.abort_frontier_write(next, true).unwrap();
    }
    assert!(fd.is_quiescent());
    fd.check_invariants().unwrap();
}

#[test]
fn direct_handoffs_preempt_optional_admission_under_load() {
    let mut q: FrontierTransferQueues<(), u8> = FrontierTransferQueues::new(2, 4, 1, 2);
    q.start_direct_mandatory();
    assert!(!q.try_enqueue_optional(1));
    assert!(!q.try_start_direct_optional());
    q.complete_mandatory();
    assert!(q.try_start_direct_optional());
    assert!(q.try_enqueue_optional(2));
    assert_eq!(q.pop_optional(), Some(2));
    assert!(!q.try_enqueue_optional(3));
    q.start_direct_mandatory();
    assert_eq!(q.counters().mandatory_in_flight, 1);
    assert_eq!(q.counters().optional_in_flight, 2);
}

fn publish_cut(
    fd: &mut FrontierDirectory,
    tok: u32,
    point: FrontierPoint,
    node: u32,
) -> FrontierGroupId {
    let mut req = reserve_req(point, SCOPE_A, 1, tok.into());
    req.preferred_node = Some(FrontierNodeId(node));
    let ReserveFrontierOutcome::Reserved(res) = fd.reserve_frontier(req).unwrap() else {
        panic!("no writable group");
    };
    fd.mark_writing(res).unwrap();
    let w = build_witnesses(SCOPE_A, FORMAT_FIXTURE, None, 0, &[tok], |_| None).unwrap();
    let anchor = FrontierAnchor::Root { scope: SCOPE_A };
    let CommitOutcome::Published { id } = fd
        .commit_frontier(
            res,
            make_commit(SCOPE_A, 1, anchor, vec![anchor], w),
            |_, _| true,
        )
        .unwrap()
    else {
        panic!("expected distinct cut");
    };
    id
}

#[test]
fn full_arenas_rotate_across_tiers_and_ignore_writer_locality_for_eviction() {
    let mut fd = FrontierDirectory::new();
    for (node, tier) in [
        (1, FrontierRouteTier::HostLocal),
        (2, FrontierRouteTier::HostPool),
        (3, FrontierRouteTier::HostPool),
    ] {
        fd.register_host_pool(FrontierPoolSpec {
            node: FrontierNodeId(node),
            tier,
            capacity_groups: 1,
            group_bytes: GROUP_BYTES,
            region_ids: smallvec![],
        })
        .unwrap();
    }
    let local = publish_cut(&mut fd, 1, FrontierPoint::Prompt, 1);
    let remote = publish_cut(&mut fd, 2, FrontierPoint::Prompt, 2);
    let near = publish_cut(&mut fd, 3, FrontierPoint::Prompt, 3);
    publish_cut(&mut fd, 4, FrontierPoint::Prompt, 3);
    assert!(fd.get(local).is_none());
    publish_cut(&mut fd, 5, FrontierPoint::Prompt, 3);
    assert!(fd.get(remote).is_none());
    assert!(fd.get(near).is_some());
    assert_eq!(fd.metrics().evictions_host_local, 1);
    assert_eq!(fd.metrics().evictions_host_pool, 1);
    assert_eq!(fd.metrics().evictions_without_restore, 2);
    let (pin, _) = fd.pin_frontier_read(near).unwrap();
    fd.note_restore(pin);
    fd.note_restore(pin);
    fd.unpin_frontier_read(pin).unwrap();
    assert_eq!(fd.metrics().restored_groups, 1);
    let anchor = FrontierAnchor::Root { scope: SCOPE_A };
    assert_eq!(
        fd.anchor_status(SCOPE_A, FORMAT_FIXTURE, TP4, anchor),
        (3, true)
    );
    assert_eq!(
        fd.anchor_status(SCOPE_B, FORMAT_FIXTURE, TP4, anchor),
        (0, false)
    );
    fd.check_invariants().unwrap();
}

#[test]
fn hot_and_output_cuts_outlast_one_use_prompts_but_age_out() {
    let mut fd = FrontierDirectory::new();
    fd.register_host_pool(FrontierPoolSpec {
        node: FrontierNodeId(1),
        tier: FrontierRouteTier::HostLocal,
        capacity_groups: 64,
        group_bytes: GROUP_BYTES,
        region_ids: smallvec![],
    })
    .unwrap();
    let hot = publish_cut(&mut fd, 1, FrontierPoint::Prompt, 1);
    for i in 2..=62 {
        publish_cut(&mut fd, i, FrontierPoint::Prompt, 1);
    }
    let out = publish_cut(&mut fd, 63, FrontierPoint::Output, 1);
    let cold = publish_cut(&mut fd, 64, FrontierPoint::Prompt, 1);
    for _ in 0..2 {
        let (pin, _) = fd.pin_frontier_read(hot).unwrap();
        fd.unpin_frontier_read(pin).unwrap();
    }
    for i in 65..=126 {
        publish_cut(&mut fd, i, FrontierPoint::Prompt, 1);
    }
    assert!(fd.get(cold).is_none());
    assert!(fd.get(out).is_some());
    assert!(fd.get(hot).is_some());
    for i in 127..=228 {
        publish_cut(&mut fd, i, FrontierPoint::Prompt, 1);
    }
    assert!(fd.get(hot).is_none() && fd.get(out).is_none());
    fd.check_invariants().unwrap();
}

#[test]
fn saturated_frontiers_do_not_block_kv_growth_or_reuse_pinned_groups() {
    let (mut dir, gpu, local, shared) = setup_dir_with_host_frontiers(2, 1, 2);
    let key = PageKey(47);
    seal_pages(&mut dir, gpu, &[key]);
    let anchor = FrontierAnchor::Page {
        key,
        incarnation: dir.page_incarnation(key).unwrap(),
    };
    let reserve = |dir: &mut Directory, epoch| {
        dir.reserve_frontier(reserve_req(FrontierPoint::Prompt, SCOPE_A, 65, epoch))
            .unwrap()
    };
    let ReserveFrontierOutcome::Reserved(first) = reserve(&mut dir, 1) else {
        panic!();
    };
    dir.mark_frontier_writing(first).unwrap();
    let witnesses =
        build_witnesses(SCOPE_A, FORMAT_FIXTURE, Some(key), 64, &[7], |_| None).unwrap();
    let commit = make_commit(SCOPE_A, 65, anchor, vec![anchor], witnesses);
    let CommitOutcome::Published { id } = dir.commit_frontier(first, commit.clone()).unwrap()
    else {
        panic!();
    };
    let (a, _) = dir.pin_frontier_read(id).unwrap();
    let (b, _) = dir.pin_frontier_read(id).unwrap();
    let ReserveFrontierOutcome::Reserved(cancelled) = reserve(&mut dir, 2) else {
        panic!();
    };
    let ReserveFrontierOutcome::Reserved(late) = reserve(&mut dir, 3) else {
        panic!();
    };
    for writer in [cancelled, late] {
        assert_eq!(writer.alloc.pool, shared);
        dir.mark_frontier_writing(writer).unwrap();
    }
    dir.abort_frontier_write(cancelled, false).unwrap();
    let full = ReserveFrontierOutcome::Skipped(SkipReason::CapacityExhausted);
    assert_eq!(reserve(&mut dir, 4), full);

    // A logical prefix pin protects KV. Frontier readers only retain host slots.
    let pin = dir.pin_prefix(&[key], 1).unwrap();
    let lease = dir
        .admit(&Admit {
            keys: &[],
            use_pages: 0,
            workspace: gpu,
            need: KindSet::new(),
            new_pages: 1,
            private: &[],
            accounted: 0,
        })
        .unwrap();
    assert!(matches!(
        dir.grow(lease, 1),
        Err(keel_pages::Error::Exhausted { .. })
    ));
    dir.unpin_prefix(pin).unwrap();
    dir.grow(lease, 1).unwrap();
    assert_eq!(dir.page_incarnation(key), None);
    assert_eq!(
        dir.frontiers().pool_stats(local).unwrap().retiring_groups,
        1
    );
    assert_eq!(
        dir.frontiers().pool_stats(shared).unwrap().retiring_groups,
        1
    );
    assert!(!dir.unpin_frontier_read(b).unwrap());
    assert_eq!(reserve(&mut dir, 5), full);
    dir.release(lease).unwrap();
    assert_eq!(
        (dir.available(gpu, KIND_A), dir.available(gpu, KIND_B)),
        (2, 2)
    );
    dir.check_invariants().unwrap();

    seal_pages(&mut dir, gpu, &[key]);
    assert!(!dir.unpin_frontier_read(a).unwrap());
    let ReserveFrontierOutcome::Reserved(next) = reserve(&mut dir, 6) else {
        panic!();
    };
    assert_eq!(next.alloc.pool, local);
    assert_ne!(next.alloc.generation, first.alloc.generation);
    assert_eq!(
        dir.commit_frontier(late, commit),
        Err(FrontierError::AnchorMissing)
    );
    dir.finish_frontier_writer_fence(cancelled).unwrap();
    dir.abort_frontier_write(next, true).unwrap();
    assert_eq!(dir.frontiers().pool_stats(local).unwrap().free_groups, 1);
    assert_eq!(dir.frontiers().pool_stats(shared).unwrap().free_groups, 2);
    assert_eq!(dir.frontiers().metrics().optional_in_flight_writes, 0);
    assert_eq!(dir.frontiers().metrics().reads_active, 0);
    dir.check_invariants().unwrap();
}

#[test]
fn retiring_a_busy_pool_keeps_other_pools_readable() {
    const GROUPS: u32 = 8192;
    let (mut dir, _, local, shared) = setup_dir_with_host_frontiers(1, GROUPS, 1);
    let fd = dir.frontiers_mut();
    let mut readers = Vec::new();
    for tok in 1..=GROUPS {
        let id = publish_cut(fd, tok, FrontierPoint::Prompt, 1);
        readers.push(fd.pin_frontier_read(id).unwrap().0);
    }
    let survivor = publish_cut(fd, 0, FrontierPoint::Output, 2);
    let (valid, _) = fd.pin_frontier_read(survivor).unwrap();
    assert_eq!(
        fd.invalidate_node(FrontierNodeId(1), false),
        GROUPS as usize
    );
    assert_eq!(fd.pool_stats(local).unwrap().retiring_groups, GROUPS);
    assert_eq!(fd.pool_stats(shared).unwrap().ready_groups, 1);
    for pin in readers.into_iter().rev() {
        fd.note_restore(pin);
        assert!(!fd.unpin_frontier_read(pin).unwrap());
    }
    assert_eq!(fd.metrics().restored_groups, 0);
    fd.note_restore(valid);
    assert!(fd.unpin_frontier_read(valid).unwrap());
    assert_eq!(fd.metrics().restored_groups, 1);
    assert!(fd.is_quiescent());
    fd.check_invariants().unwrap();
}

#[test]
fn a_detached_reader_checks_its_original_pool_and_its_group_generation() {
    for lose_source in [true, false] {
        let (mut dir, _, _, _) = setup_dir_with_host_frontiers(1, 1, 1);
        let fd = dir.frontiers_mut();
        let id = publish_cut(fd, 23, FrontierPoint::Prompt, 1);
        let (old, _) = fd.pin_frontier_read(id).unwrap();
        let mv = fd
            .begin_move(id, FrontierRouteTier::HostPool, None)
            .unwrap();
        fd.commit_move(mv.move_id, true, true).unwrap();
        let live = if lose_source {
            fd.invalidate_node(FrontierNodeId(1), false);
            id
        } else {
            fd.invalidate_group(id, false).unwrap();
            let fresh = publish_cut(fd, 24, FrontierPoint::Output, 2);
            assert_eq!(fresh.index(), id.index());
            assert_ne!(fresh.generation(), id.generation());
            fresh
        };
        let (new, _) = fd.pin_frontier_read(live).unwrap();
        fd.note_restore(old);
        assert_eq!(fd.metrics().restored_groups, 0);
        assert!(!fd.unpin_frontier_read(old).unwrap());
        fd.note_restore(new);
        assert!(fd.unpin_frontier_read(new).unwrap());
        assert_eq!(fd.metrics().restored_groups, 1);
        assert!(fd.is_quiescent());
        fd.check_invariants().unwrap();
    }
}

#[cfg(feature = "serde")]
#[test]
fn migration_rebuilds_frontier_indexes_with_active_move_reader_and_writer() {
    let (mut dir, _, _, _) = setup_dir_with_host_frontiers(4, 2, 1);
    let req = reserve_req(FrontierPoint::Prompt, SCOPE_A, 4, 1);
    let ReserveFrontierOutcome::Reserved(res) = dir.reserve_frontier(req).unwrap() else {
        panic!()
    };
    dir.mark_frontier_writing(res).unwrap();
    let w = build_witnesses(SCOPE_A, FORMAT_FIXTURE, None, 0, &[1, 2, 3, 4], |_| None).unwrap();
    let anchor = FrontierAnchor::Root { scope: SCOPE_A };
    dir.commit_frontier(res, make_commit(SCOPE_A, 4, anchor, vec![anchor], w))
        .unwrap();
    let (pin, _) = dir.pin_frontier_read(res.group).unwrap();
    let mv = dir
        .begin_frontier_move(res.group, FrontierRouteTier::HostPool, None)
        .unwrap();
    let req = reserve_req(FrontierPoint::Prompt, SCOPE_B, 4, 2);
    let ReserveFrontierOutcome::Reserved(writer) = dir.reserve_frontier(req).unwrap() else {
        panic!()
    };
    dir.mark_frontier_writing(writer).unwrap();
    let now = std::time::Instant::now();
    let image = dir.migration_export(now).unwrap();
    let mut target = Directory::new(&[Coverage::EveryPage, Coverage::EveryPage]);
    target.migration_import(&image, now).unwrap();
    assert_eq!(target.migration_export(now).unwrap(), image);
    target.abort_frontier_write(writer, true).unwrap();
    target.commit_frontier_move(mv.move_id, true, true).unwrap();
    assert!(target.unpin_frontier_read(pin).unwrap());
    target.check_invariants().unwrap();
}
