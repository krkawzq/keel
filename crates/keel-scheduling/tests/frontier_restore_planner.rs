//! Comprehensive Stage 2 pure Restore Planner verification sweep.
//!
//! Covers:
//! - Tail lengths 0..=63, both C2 parities (even & odd, with/without exact pending C2)
//! - Offsets {0, 1, 63, 64, 127, 128, 129} before F
//! - N in {1, 32, 128, 139, 140, 141, 180, 255, 256, 257}
//! - Fixed L = max(C, P - 140) across every chunk boundary
//! - The B = 64 frontier edge cases
//! - Multimodal cut legality + C2 parity recheck
//! - No gap bridging, stale incarnation rejection, selection tie-breaking
//! - Same-request P/D handoff preservation & corruption rejection
//! - Fork inside a sealed full page vs overlapping private tail

use keel_pages::PageKey;
use keel_scheduling::kv::{
    FrontierCandidate, GroupRange, GroupRanges, GroupRule, HandoffRestoreError, RestorePolicy,
    TailCopyDescriptor, TailCopySource, plan_handoff_restore, plan_restore, validate_restore_plan,
};

const ALL_SOURCES: u32 = 0b111;

fn window_policy(group_count: usize) -> RestorePolicy {
    RestorePolicy {
        page_tokens: 64,
        page_independent: false,
        alignment: 2,
        residual_mask: ALL_SOURCES,
        replay_tokens: 0,
        groups: (0..group_count)
            .map(|index| GroupRule {
                window: 128,
                restart_tail: if index == 0 { 0 } else { 140 },
            })
            .collect(),
    }
}

fn full_saved_groups(f: u64) -> GroupRanges {
    let g = GroupRange::new(f.saturating_sub(128), f);
    GroupRanges::from([g; 3])
}

#[test]
fn important_cases_at_b64() {
    let policy = window_policy(3);

    // Case 1: F=8255, R=8192, P=8287 with an identical 63-token tail and exact pending C2 at 8254.
    let cand1 = FrontierCandidate {
        generation: 11,
        source_position: 8255,
        common_prefix_end: 8255,
        anchor_incarnation_matches: true,
        fragment: Some(TailCopyDescriptor {
            page_index: 8192 / 64,
            valid_tokens: 63,
            source: TailCopySource::FrontierPrivateTail {
                frontier_generation: 11,
                source_tail_tokens: 63,
            },
        }),
        saved_groups: full_saved_groups(8255),
        residual_mask_at_f: ALL_SOURCES,
        residual_complete_at_f: true,
        transfer_cost: 100,
    };
    let p1 = plan_restore(&policy, 8287, 8192, &[], std::slice::from_ref(&cand1));
    assert_eq!(p1.protected_end, 8192);
    assert_eq!(p1.available_kv_end, 8255);
    assert_eq!(p1.cursor, 8255);
    assert_eq!(p1.prefill_work, 32);
    assert_eq!(p1.anchor(1), 8255);
    assert_eq!(p1.anchor(1), p1.cursor);
    assert_eq!(p1.tail_copies.len(), 1);
    assert_eq!(p1.tail_copies[0].valid_tokens, 63);
    assert_eq!(p1.tail_copies[0].valid_tokens / 2, 31); // 63 C1, 31 C2 rows
    assert!(p1.frontier.unwrap().has_exact_residual);
    assert_eq!(p1.frontier.unwrap().residual_mask, ALL_SOURCES);
    assert_eq!(p1.groups[0], GroupRange::new(8127, 8255));
    assert_eq!(p1.groups[1], GroupRange::new(8127, 8255));
    assert_eq!(p1.groups[2], GroupRange::new(8127, 8255));
    validate_restore_plan(&p1, &policy, &[], 8192, 130).unwrap();

    // Case 2: Same F=8255, common tail ends at 8221, P=8300 -> no C2 pending at 8221 -> C=8220, N=80.
    let mut cand2 = cand1;
    cand2.common_prefix_end = 8221;
    let p2 = plan_restore(&policy, 8300, 8192, &[], &[cand2]);
    assert_eq!(p2.available_kv_end, 8221);
    assert_eq!(p2.cursor, 8220);
    assert_eq!(p2.prefill_work, 80);
    assert_eq!(p2.anchor(1), 8220);
    assert!(!p2.frontier.unwrap().has_exact_residual);
    assert_eq!(p2.frontier.unwrap().residual_mask, 0);
    assert_eq!(p2.tail_copies.len(), 1);
    assert_eq!(p2.tail_copies[0].valid_tokens, 28); // 8220 - 8192, never exposes row 8220/8221!
    assert_eq!(p2.groups[0], GroupRange::new(8127, 8220));
    assert_eq!(p2.groups[1], GroupRange::new(8127, 8220));
    assert_eq!(p2.groups[2], GroupRange::new(8127, 8220));
    validate_restore_plan(&p2, &policy, &[], 8192, 130).unwrap();

    // Case 3: F=8192, R=8128, common prefix through 8150, P=8200.
    // With SealedPageClone: C=8150, recover [8064, 8150) (86 rows), clone 22 tokens.
    let cand3_clone = FrontierCandidate {
        generation: 22,
        source_position: 8192,
        common_prefix_end: 8150,
        anchor_incarnation_matches: true,
        fragment: Some(TailCopyDescriptor {
            page_index: 8128 / 64,
            valid_tokens: 22,
            source: TailCopySource::SealedPageClone {
                source_page_key: PageKey(0xDEAD_BEEF),
                source_incarnation: 7,
            },
        }),
        saved_groups: full_saved_groups(8192),
        residual_mask_at_f: 0,
        residual_complete_at_f: false,
        transfer_cost: 200,
    };
    let p3 = plan_restore(&policy, 8200, 8128, &[], std::slice::from_ref(&cand3_clone));
    assert_eq!(p3.cursor, 8150);
    assert_eq!(p3.prefill_work, 50);
    assert_eq!(p3.groups[0], GroupRange::new(8064, 8150));
    assert_eq!(p3.groups[0].len(), 86);
    assert_eq!(p3.tail_copies.len(), 1);
    assert!(matches!(
        p3.tail_copies[0].source,
        TailCopySource::SealedPageClone {
            source_page_key: PageKey(0xDEAD_BEEF),
            source_incarnation: 7
        }
    ));
    assert_eq!(p3.tail_copies[0].valid_tokens, 22);
    validate_restore_plan(&p3, &policy, &[], 8128, 129).unwrap();

    // Without the clone: C=8128 and at most 64 rows [8064, 8128).
    let mut cand3_no_clone = cand3_clone;
    cand3_no_clone.fragment = None;
    let p3b = plan_restore(&policy, 8200, 8128, &[], &[cand3_no_clone]);
    assert_eq!(p3b.cursor, 8128);
    assert_eq!(p3b.groups[0], GroupRange::new(8064, 8128));
    assert_eq!(p3b.groups[0].len(), 64);
    assert!(p3b.tail_copies.is_empty());

    // Case 4: R=8192, P=8224, no frontier -> C=8096, N=128, all groups empty.
    let p4 = plan_restore(&policy, 8224, 8192, &[], &[]);
    assert_eq!(p4.protected_end, 8192);
    assert_eq!(p4.cursor, 8096);
    assert_eq!(p4.prefill_work, 128);
    assert_eq!(p4.anchor(1), 8096);
    assert!(p4.frontier.is_none());
    assert_eq!(
        p4.groups,
        GroupRanges::from([GroupRange::empty_at(8096); 3])
    );
    assert_eq!(p4.selected_groups_mask, 0);
    validate_restore_plan(&p4, &policy, &[], 8192, 129).unwrap();

    // Case 5: F=C=8192, P=8332 (N=140 -> all groups) vs P=8333 (N=141 -> Early only, Late/Draft empty at 8193).
    let cand5 = FrontierCandidate {
        generation: 33,
        source_position: 8192,
        common_prefix_end: 8192,
        anchor_incarnation_matches: true,
        fragment: None,
        saved_groups: full_saved_groups(8192),
        residual_mask_at_f: 0,
        residual_complete_at_f: false,
        transfer_cost: 50,
    };
    let p5_140 = plan_restore(&policy, 8332, 8192, &[], std::slice::from_ref(&cand5));
    assert_eq!(p5_140.cursor, 8192);
    assert_eq!(p5_140.prefill_work, 140);
    assert_eq!(p5_140.anchor(1), 8192);
    assert_eq!(p5_140.anchor(1), p5_140.cursor);
    assert_eq!(p5_140.selected_groups_mask, 0b111);
    assert_eq!(p5_140.groups[0], GroupRange::new(8064, 8192));
    assert_eq!(p5_140.groups[1], GroupRange::new(8064, 8192));
    assert_eq!(p5_140.groups[2], GroupRange::new(8064, 8192));

    let p5_141 = plan_restore(&policy, 8333, 8192, &[], &[cand5]);
    assert_eq!(p5_141.cursor, 8192);
    assert_eq!(p5_141.prefill_work, 141);
    assert_eq!(p5_141.anchor(1), 8193);
    assert!(p5_141.anchor(1) > p5_141.cursor);
    assert_eq!(p5_141.selected_groups_mask, 0b001);
    assert_eq!(p5_141.groups[0], GroupRange::new(8064, 8192));
    assert_eq!(p5_141.groups[1], GroupRange::empty_at(8193));
    assert_eq!(p5_141.groups[2], GroupRange::empty_at(8193));
    validate_restore_plan(&p5_141, &policy, &[], 8192, 131).unwrap();

    // Case 6: R=P=8192, no exact odd pending -> C=8064, R=8192 unchanged, one read-only window.
    let p6 = plan_restore(&policy, 8192, 8192, &[], &[]);
    assert_eq!(p6.protected_end, 8192);
    assert_eq!(p6.cursor, 8064);
    assert_eq!(p6.prefill_work, 128);
    assert_eq!(p6.anchor(1), 8064);
    assert!(p6.tail_copies.is_empty());
    validate_restore_plan(&p6, &policy, &[], 8192, 128).unwrap();

    // Case 7: P=63 followed by 3 sampled with 2 consumed -> F=65 (1 mixed sealed page R=64,
    // 1 private token tail + pending C2 at 64). Next turn P=80 resumes at C=65, N=15!
    let cand7 = FrontierCandidate {
        generation: 44,
        source_position: 65,
        common_prefix_end: 65,
        anchor_incarnation_matches: true,
        fragment: Some(TailCopyDescriptor {
            page_index: 1,
            valid_tokens: 1,
            source: TailCopySource::FrontierPrivateTail {
                frontier_generation: 44,
                source_tail_tokens: 1,
            },
        }),
        saved_groups: full_saved_groups(65),
        residual_mask_at_f: ALL_SOURCES,
        residual_complete_at_f: true,
        transfer_cost: 10,
    };
    let p7 = plan_restore(&policy, 80, 64, &[], &[cand7]);
    assert_eq!(p7.protected_end, 64);
    assert_eq!(p7.cursor, 65);
    assert_eq!(p7.prefill_work, 15);
    assert!(p7.frontier.unwrap().has_exact_residual);
    assert_eq!(p7.tail_copies[0].valid_tokens, 1);
    assert_eq!(p7.groups[0], GroupRange::new(0, 65));
    validate_restore_plan(&p7, &policy, &[], 64, 2).unwrap();
}

#[test]
fn sweep_tail_lengths_and_c2_parities() {
    let policy = window_policy(3);
    let r = 8192u64;
    for tail in 0u32..64 {
        let f = r + u64::from(tail);
        let p = f + 32;
        for complete_c2 in [false, true] {
            let cand = FrontierCandidate {
                generation: 1,
                source_position: f,
                common_prefix_end: f,
                anchor_incarnation_matches: true,
                fragment: (tail > 0).then_some(TailCopyDescriptor {
                    page_index: (r / 64) as u32,
                    valid_tokens: tail,
                    source: TailCopySource::FrontierPrivateTail {
                        frontier_generation: 1,
                        source_tail_tokens: tail,
                    },
                }),
                saved_groups: full_saved_groups(f),
                residual_mask_at_f: if complete_c2 && (f % 2 == 1) {
                    ALL_SOURCES
                } else {
                    0
                },
                residual_complete_at_f: complete_c2 && (f % 2 == 1),
                transfer_cost: 1,
            };
            let plan = plan_restore(&policy, p, r, &[], &[cand]);
            let expected_c = if f % 2 == 1 && !complete_c2 { f - 1 } else { f };
            assert_eq!(
                plan.cursor, expected_c,
                "tail={tail}, complete_c2={complete_c2}"
            );
            assert_eq!(plan.protected_end, r);
            assert_eq!(plan.prefill_work, p - expected_c);
            assert_eq!(
                plan.frontier.unwrap().has_exact_residual,
                expected_c % 2 == 1
            );
            if expected_c > r {
                assert_eq!(plan.tail_copies.len(), 1);
                assert_eq!(plan.tail_copies[0].valid_tokens as u64, expected_c - r);
            } else {
                assert!(plan.tail_copies.is_empty());
            }
            validate_restore_plan(&plan, &policy, &[], r, p.div_ceil(64)).unwrap();
        }
    }
}

#[test]
fn sweep_offsets_before_f_and_n_values_and_chunk_boundaries() {
    let policy = window_policy(3);
    let f = 8192u64;
    let saved = full_saved_groups(f); // [8064, 8192)

    // Sweep offsets {0, 1, 63, 64, 127, 128, 129} before F.
    for offset in [0u64, 1, 63, 64, 127, 128, 129] {
        let common = f - offset;
        let r = (common / 64) * 64;
        let tail = (common - r) as u32;
        let fragment = (tail > 0).then_some(TailCopyDescriptor {
            page_index: (r / 64) as u32,
            valid_tokens: tail,
            source: TailCopySource::SealedPageClone {
                source_page_key: PageKey(100 + offset as u128),
                source_incarnation: 3,
            },
        });
        let cand = FrontierCandidate {
            generation: 5,
            source_position: f,
            common_prefix_end: common,
            anchor_incarnation_matches: true,
            fragment,
            saved_groups: saved.clone(),
            residual_mask_at_f: 0,
            residual_complete_at_f: false,
            transfer_cost: 10,
        };
        let expected_c = if common % 2 == 1 { common - 1 } else { common };
        for n_target in [1u64, 32, 128, 139, 140, 141, 180, 255, 256, 257] {
            let p = expected_c + n_target;
            let plan = plan_restore(&policy, p, r, &[], std::slice::from_ref(&cand));
            let usable = expected_c.saturating_sub(8064) + n_target >= 128
                && (expected_c > r || expected_c > 8064);
            let expected_c = if usable {
                expected_c
            } else {
                assert!(plan.frontier.is_none());
                assert!(plan.tail_copies.is_empty());
                r.min(p.saturating_sub(128)) & !1
            };
            let n_target = p - expected_c;
            assert_eq!(plan.cursor, expected_c);
            assert_eq!(plan.prefill_work, n_target);
            let expected_l = expected_c.max(p.saturating_sub(140));
            assert_eq!(plan.anchor(1), expected_l);
            assert_eq!(plan.anchor(1) > plan.cursor, n_target > 140);

            if expected_c > 8064 {
                assert_eq!(plan.groups[0], GroupRange::new(8064, expected_c));
            } else {
                // offset 128 -> C=8064 -> 8064 < 8064 is FALSE -> 0 rows (never wraps!).
                // offset 129 -> C=8062 -> 8064 < 8062 is FALSE -> 0 rows.
                assert!(plan.groups[0].is_empty());
                assert_eq!(plan.groups[0], GroupRange::empty_at(expected_c));
            }
            if n_target <= 140 && expected_c > 8064 {
                assert_eq!(plan.groups[1], GroupRange::new(8064, expected_c));
                assert_eq!(plan.groups[2], GroupRange::new(8064, expected_c));
            } else {
                assert!(plan.groups[1].is_empty());
                assert_eq!(plan.groups[1], GroupRange::empty_at(expected_l));
                assert!(plan.groups[2].is_empty());
                assert_eq!(plan.groups[2], GroupRange::empty_at(expected_l));
            }

            // Perturb chunk boundaries across L (including final chunk < 140):
            // verify the intersection [s, e) ∩ [L, P) sums to min(N, 140) rows and L stays fixed.
            for chunk_size in [1u64, 7, 12, 64, 128, 139, 140, 141, 256] {
                let mut pos = plan.cursor;
                let mut late_rows = 0u64;
                while pos < p {
                    let end = (pos + chunk_size).min(p);
                    let ls = pos.max(plan.anchor(1));
                    if ls < end {
                        late_rows += end - ls;
                    }
                    pos = end;
                }
                assert_eq!(
                    late_rows,
                    n_target.min(140),
                    "offset={offset}, n={n_target}, chunk={chunk_size}"
                );
            }
            validate_restore_plan(&plan, &policy, &[], r, p.div_ceil(64)).unwrap();
        }
    }
}

#[test]
fn multimodal_cut_legality_rechecks_c2_parity() {
    let policy = window_policy(3);
    // Image span [129, 160): starting at odd 129.
    // Matched R=128, tail up to 150 -> legal multimodal cut moves 150 -> 129 (odd, no pending) -> 128 (even).
    let cand = FrontierCandidate {
        generation: 9,
        source_position: 160,
        common_prefix_end: 150,
        anchor_incarnation_matches: true,
        fragment: Some(TailCopyDescriptor {
            page_index: 2,
            valid_tokens: 22,
            source: TailCopySource::SealedPageClone {
                source_page_key: PageKey(9),
                source_incarnation: 1,
            },
        }),
        saved_groups: full_saved_groups(160),
        residual_mask_at_f: 0,
        residual_complete_at_f: false,
        transfer_cost: 10,
    };
    let plan = plan_restore(&policy, 200, 128, &[(129, 160)], &[cand]);
    assert_eq!(plan.cursor, 128);
    assert!(plan.tail_copies.is_empty());
    assert_eq!(plan.groups[0], GroupRange::new(32, 128));
    validate_restore_plan(&plan, &policy, &[(129, 160)], 128, 4).unwrap();

    // Adjacent spans [100, 129) and [129, 160) with R=128:
    // The 128-row replay starts before either image.
    let plan2 = plan_restore(&policy, 200, 128, &[(100, 129), (129, 160)], &[]);
    assert_eq!(plan2.cursor, 72);
    assert_eq!(plan2.protected_end, 128); // R stays 128 (read-only replay below R)
    validate_restore_plan(&plan2, &policy, &[(100, 129), (129, 160)], 128, 4).unwrap();
}

#[test]
fn rejects_gaps_stale_incarnations_and_breaks_ties_properly() {
    let policy = window_policy(3);
    // An older checkpoint cannot bridge the gap to R.
    let gap_cand = FrontierCandidate {
        generation: 1,
        source_position: 128,
        common_prefix_end: 128,
        anchor_incarnation_matches: true,
        fragment: None,
        saved_groups: full_saved_groups(128),
        residual_mask_at_f: 0,
        residual_complete_at_f: false,
        transfer_cost: 1,
    };
    // Stale incarnation at F=256 -> disqualified!
    let stale_cand = FrontierCandidate {
        generation: 2,
        source_position: 256,
        common_prefix_end: 256,
        anchor_incarnation_matches: false,
        fragment: None,
        saved_groups: full_saved_groups(256),
        residual_mask_at_f: 0,
        residual_complete_at_f: false,
        transfer_cost: 1,
    };
    let p_none = plan_restore(&policy, 300, 256, &[], &[gap_cand, stale_cand]);
    assert_eq!(p_none.cursor, 172);
    assert!(p_none.frontier.is_none());

    // Selection preference: greatest safe C, then most complete contiguous history, then cheaper transfer.
    let short_history = FrontierCandidate {
        generation: 10,
        source_position: 256,
        common_prefix_end: 256,
        anchor_incarnation_matches: true,
        fragment: None,
        saved_groups: GroupRanges::from([
            GroupRange::new(200, 256),
            GroupRange::new(200, 256),
            GroupRange::empty_at(256),
        ]),
        residual_mask_at_f: 0,
        residual_complete_at_f: false,
        transfer_cost: 10,
    };
    let full_expensive = FrontierCandidate {
        generation: 11,
        source_position: 256,
        common_prefix_end: 256,
        anchor_incarnation_matches: true,
        fragment: None,
        saved_groups: full_saved_groups(256),
        residual_mask_at_f: 0,
        residual_complete_at_f: false,
        transfer_cost: 500,
    };
    let full_cheap = FrontierCandidate {
        generation: 12,
        transfer_cost: 50,
        ..full_expensive.clone()
    };
    let chosen = plan_restore(
        &policy,
        300,
        256,
        &[],
        &[short_history, full_expensive, full_cheap],
    );
    assert_eq!(chosen.frontier.unwrap().generation, 12);
}

#[test]
fn same_request_handoff_preserves_exact_cut_and_accepts_short_or_empty_ranges() {
    let policy = window_policy(3);
    // Short genuine interval [8192, 8224) (only 32 rows, NOT 128!) after a frontier-less prefix hit.
    let short = GroupRange::new(8192, 8224);
    let plan = plan_handoff_restore(
        &policy,
        8224,
        8224,
        8192,
        77,
        GroupRanges::from([short, short, GroupRange::empty_at(8224)]),
        0,
        false,
    )
    .expect("short & empty intervals valid on handoff");
    assert!(plan.is_handoff);
    assert_eq!(plan.cursor, 8224); // never runs P-1!
    assert_eq!(plan.prefill_work, 0);
    assert_eq!(plan.anchor(1), plan.cursor);
    assert_eq!(plan.groups[0], short);
    assert_eq!(plan.groups[1], short);
    assert_eq!(plan.groups[2], GroupRange::empty_at(8224));
    assert_eq!(plan.selected_groups_mask, 0b011);
    validate_restore_plan(&plan, &policy, &[], 8192, 129).unwrap();

    // Corrupt interval (non-empty interval not ending at F=8224) MUST be rejected!
    let err = plan_handoff_restore(
        &policy,
        8224,
        8224,
        8192,
        77,
        GroupRanges::from([GroupRange::new(8100, 8220), short, short]),
        0,
        false,
    )
    .unwrap_err();
    assert_eq!(err, HandoffRestoreError::InvalidGroupInterval);

    // Odd handoff cut missing complete pending C2 MUST be rejected!
    let err_c2 = plan_handoff_restore(
        &policy,
        8225,
        8225,
        8192,
        78,
        full_saved_groups(8225),
        0b011, // missing 3rd C2 layer
        false,
    )
    .unwrap_err();
    assert_eq!(err_c2, HandoffRestoreError::MissingResidual);

    // Odd handoff cut WITH complete pending C2 succeeds!
    let ok_odd = plan_handoff_restore(
        &policy,
        8225,
        8225,
        8192,
        78,
        full_saved_groups(8225),
        ALL_SOURCES,
        true,
    )
    .unwrap();
    assert_eq!(ok_odd.cursor, 8225);
    assert!(ok_odd.frontier.unwrap().has_exact_residual);
}

#[test]
fn frontier_witness_respects_media_boundaries_and_bounded_partial_pages() {
    use keel_scheduling::kv::build_frontier_anchors_and_witnesses;
    use keel_scheduling::prefix::MediaInput;
    let tokens = [3; 512];
    let build = |cut, media: &[MediaInput]| {
        build_frontier_anchors_and_witnesses(
            |_| Some(1),
            42,
            13,
            512,
            128,
            &tokens,
            &[PageKey(21)],
            media,
            cut,
        )
    };
    let span = |start, end| MediaInput {
        span: (start, end),
        digest: [9; 16],
    };
    let (_, _, single) = build(8, &[span(2, 6)]).unwrap();
    let (_, _, pair) = build(8, &[span(2, 4), span(4, 6)]).unwrap();
    assert_eq!(single[..2], pair[..2]);
    assert_ne!(single.last(), pair.last());
    assert_eq!(build(256, &[]).unwrap().2.len(), 256);
    assert!(build(257, &[]).is_none());
    assert!(build(512, &[]).is_some());
}

#[test]
fn frontier_proof_bounds_tail_range_masks_and_handoff() {
    let policy = window_policy(3);
    let tail = |source_tail_tokens| TailCopyDescriptor {
        page_index: 1,
        valid_tokens: 5,
        source: TailCopySource::FrontierPrivateTail {
            frontier_generation: 7,
            source_tail_tokens,
        },
    };
    let mut candidate = FrontierCandidate {
        generation: 7,
        source_position: 69,
        common_prefix_end: 69,
        anchor_incarnation_matches: true,
        fragment: Some(tail(4)),
        saved_groups: full_saved_groups(69),
        residual_mask_at_f: ALL_SOURCES,
        residual_complete_at_f: true,
        transfer_cost: 1,
    };
    let partial = plan_restore(&policy, 80, 64, &[], std::slice::from_ref(&candidate));
    assert_eq!(partial.cursor, 64);
    assert!(partial.tail_copies.is_empty());
    candidate.fragment = Some(tail(5));
    let plan = plan_restore(&policy, 80, 64, &[], &[candidate]);
    assert_eq!(plan.cursor, 69);
    let validate =
        |plan: &keel_scheduling::kv::RestorePlan| validate_restore_plan(plan, &policy, &[], 64, 2);
    validate(&plan).unwrap();
    let mut bad = plan.clone();
    bad.available_kv_end = 68;
    assert!(validate(&bad).is_err());
    let mut bad = plan.clone();
    bad.tail_copies[0] = tail(4);
    assert!(validate(&bad).is_err());
    let mut bad = plan.clone();
    bad.frontier.as_mut().unwrap().residual_mask = 0b011;
    assert!(validate(&bad).is_err());
    let mut bad = plan.clone();
    bad.groups[0].end = 70;
    assert!(validate(&bad).is_err());
    let mut bad = plan;
    bad.selected_groups_mask = 0b001;
    assert!(validate(&bad).is_err());

    let mut handoff = plan_handoff_restore(
        &policy,
        69,
        69,
        64,
        7,
        full_saved_groups(69),
        ALL_SOURCES,
        true,
    )
    .unwrap();
    validate(&handoff).unwrap();
    handoff.groups[1].end = 68;
    assert!(validate(&handoff).is_err());
}

#[test]
fn partial_window_replays_only_when_the_suffix_cannot_cover_the_gap() {
    use keel_scheduling::metrics::FrontierObservabilityMetrics;
    let policy = window_policy(3);
    let mut candidate = FrontierCandidate {
        generation: 1,
        source_position: 512,
        common_prefix_end: 512,
        anchor_incarnation_matches: true,
        fragment: None,
        saved_groups: full_saved_groups(512),
        residual_mask_at_f: 0,
        residual_complete_at_f: false,
        transfer_cost: 1,
    };
    candidate.saved_groups[2] = GroupRange::new(417, 512);
    let short = plan_restore(&policy, 544, 512, &[], &[candidate.clone()]);
    assert!(short.frontier.is_none());
    assert_eq!(
        (short.cursor, short.protected_end, short.prefill_work),
        (416, 512, 128)
    );
    let mut stats = FrontierObservabilityMetrics::default();
    stats.record_executed_restore(&short, 8, None);
    assert_eq!(stats.replay_rows_prefix, 96);
    assert_eq!(stats.replay_rows_alignment, 0);
    assert_eq!(stats.replay_rows_tail, 32);
    let enough = plan_restore(&policy, 545, 512, &[], &[candidate]);
    assert!(enough.frontier.is_some());
    assert_eq!(enough.cursor, 512);
    let image = plan_restore(&policy, 544, 512, &[(391, 449)], &[]);
    assert_eq!(image.cursor, 390);
    assert_eq!(image.protected_end, 512);
    validate_restore_plan(&image, &policy, &[(391, 449)], 512, 9).unwrap();
}

#[test]
fn frontier_threshold_uses_page_and_prompt_upper_bounds() {
    let mut policy = window_policy(2);
    assert!(!policy.can_reach_frontier(0, 1024, 64));
    assert!(!policy.can_reach_frontier(7, 1024, 512));
    assert!(policy.can_reach_frontier(7, 1024, 511));
    assert!(!policy.can_reach_frontier(8, 512, 512));
    assert!(policy.can_reach_frontier(8, 513, 512));
    assert!(policy.can_reach_frontier(0, 3, 0));
    policy.page_independent = true;
    assert!(policy.can_reach_frontier(0, 513, 512));
    assert!(!policy.can_reach_frontier(0, 512, 512));
}

#[test]
fn heterogeneous_groups_restart_independently_and_preserve_long_residual_masks() {
    let mut policy = window_policy(0);
    policy.alignment = 5;
    policy.residual_mask = (1 << 30) | 0b101;
    policy.groups = [(13, 0), (8, 8), (1, 1), (32, 40), (7, 13)]
        .into_iter()
        .map(|(window, restart_tail)| GroupRule {
            window,
            restart_tail,
        })
        .collect();
    policy.validate().unwrap();
    let (saved_groups, residual) = policy.full_state(64);
    let mut candidate = FrontierCandidate {
        generation: 8,
        source_position: 64,
        common_prefix_end: 64,
        anchor_incarnation_matches: true,
        fragment: None,
        saved_groups,
        residual_mask_at_f: residual.valid_mask,
        residual_complete_at_f: residual.complete_at_cut,
        transfer_cost: 7,
    };
    let plan = plan_restore(&policy, 77, 64, &[], std::slice::from_ref(&candidate));
    assert_eq!(plan.cursor, 64);
    assert_eq!(plan.selected_groups_mask, 0b11001);
    assert_eq!(plan.groups[0], GroupRange::new(51, 64));
    assert_eq!(plan.groups[1], GroupRange::empty_at(69));
    assert_eq!(plan.groups[2], GroupRange::empty_at(76));
    assert_eq!(plan.groups[3], GroupRange::new(32, 64));
    assert_eq!(plan.groups[4], GroupRange::new(57, 64));
    assert_eq!(plan.frontier.unwrap().residual_mask, policy.residual_mask);
    validate_restore_plan(&plan, &policy, &[], 64, 2).unwrap();

    let mut inconsistent = plan.clone();
    inconsistent.groups[1] = GroupRange::empty_at(76);
    assert!(validate_restore_plan(&inconsistent, &policy, &[], 64, 2).is_err());
    candidate.residual_mask_at_f = 0b101;
    let rounded = plan_restore(&policy, 77, 64, &[], &[candidate]);
    assert_eq!(rounded.cursor, 60);
    assert_eq!(rounded.alignment_replay, 4);
    assert_eq!(rounded.anchor(1), 69);
    validate_restore_plan(&rounded, &policy, &[], 64, 2).unwrap();

    let (saved, proof) = policy.full_state(64);
    let handoff =
        plan_handoff_restore(&policy, 64, 64, 64, 8, saved, proof.valid_mask, true).unwrap();
    assert_eq!(handoff.selected_groups_mask, 0b11111);
    assert_eq!(handoff.anchor(2), 64);
    validate_restore_plan(&handoff, &policy, &[], 64, 1).unwrap();
}

#[test]
fn alignment_and_fixed_replay_without_groups_respect_each_media_cut() {
    let mut policy = window_policy(0);
    policy.alignment = 5;
    policy.residual_mask = 0;
    policy.replay_tokens = 19;
    let spans = [(48, 51), (53, 56)];
    let plan = plan_restore(&policy, 77, 64, &spans, &[]);
    assert_eq!(plan.cursor, 45);
    assert_eq!(plan.alignment_replay, 9);
    assert!(plan.groups.is_empty());
    validate_restore_plan(&plan, &policy, &spans, 64, 1).unwrap();
    assert_eq!(
        plan_handoff_restore(
            &policy,
            64,
            64,
            64,
            99,
            GroupRanges::default(),
            u32::MAX,
            true
        ),
        Err(HandoffRestoreError::MissingResidual)
    );
    policy.alignment = 0;
    assert!(policy.validate().is_err());
    policy.alignment = 1;
    policy.groups.push(GroupRule {
        window: 64,
        restart_tail: 32,
    });
    assert!(policy.validate().is_err());
    assert!(window_policy(33).validate().is_err());
}

#[test]
fn prefix_only_restore_must_rebuild_all_required_history() {
    let mut policy = window_policy(2);
    let unsafe_plan = policy.prefix_only(272, 256, 256);
    assert!(validate_restore_plan(&unsafe_plan, &policy, &[], 256, 4).is_err());
    let legal = plan_restore(&policy, 272, 256, &[], &[]);
    validate_restore_plan(&legal, &policy, &[], 256, 4).unwrap();
    policy.groups.clear();
    policy.replay_tokens = 32;
    assert!(
        validate_restore_plan(&policy.prefix_only(272, 256, 256), &policy, &[], 256, 4).is_err()
    );
}

#[test]
fn exact_checkpoint_at_protected_end_keeps_its_state_source() {
    use keel_scheduling::kv::plan_checkpoint;
    let mut policy = window_policy(0);
    let plan = plan_checkpoint(&policy, 64, 64, 80, &[]).unwrap();
    assert_eq!(plan.frontier.unwrap().source_position, 64);
    validate_restore_plan(&plan, &policy, &[], 64, 1).unwrap();
    assert!(plan_checkpoint(&policy, 64, 128, 136, &[]).is_none());
    policy.alignment = 3;
    policy.residual_mask = 0;
    assert!(plan_checkpoint(&policy, 64, 64, 80, &[]).is_none());
}
