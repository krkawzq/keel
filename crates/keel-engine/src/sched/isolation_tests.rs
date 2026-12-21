use super::tests::{accept, running_seq, test_caps};
use super::*;
use keel_engine_protocol::schema_constants::member_flags_wire::DEPENDENT_POS;

#[test]
fn masked_peers_sustain_depth_two_and_bound_ready_waits() {
    for (peers, hosts, prepare_us) in [
        (15, 1, 5_000),
        (15, 1, 20_000),
        (15, 1, 50_000),
        (31, 1, 5_000),
        (31, 1, 20_000),
        (31, 1, 50_000),
        (32, 2, 100_000),
    ] {
        let mut caps = test_caps(2, vec![]);
        caps.max_seqs = 64;
        caps.max_batch_tokens = 1024;
        caps.features.push(SPEC_DEPTH2_DRAFT.into());
        caps.extensions = serde_json::json!({"max_spec_tokens": 4});
        let mut policy = DefaultPolicy {
            spec_width: 4,
            lookahead: true,
            ..Default::default()
        };
        let mut ready: Vec<_> = (0..peers + hosts)
            .map(|i| running_seq(i as u64, i as u32, 0, false, 1, &[1]))
            .collect();
        let mut due = vec![prepare_us; hosts];
        let mut served = vec![0; hosts];
        let mut time = 0u64;
        let mut waits = 0;
        let mut chains = 0;
        let mut waves = 0;
        // Charge physical waves once, independent of simulated mask latency.
        while waves < 1000 {
            let draft = !ready[0].drafted;
            for (i, s) in ready[peers..].iter_mut().enumerate() {
                s.constraint_host_cursor = true;
                s.constraint_pending = time < due[i];
                s.constraint_in_self_loop = !s.constraint_pending && served[i] % 2 == 1;
            }
            let plan = policy
                .plan(&SchedView {
                    caps: &caps,
                    ready: &ready,
                    in_flight_steps: usize::from(time > 0),
                })
                .expect("peer chain must not drain");
            accept(&mut policy, &plan);
            let mode = if draft {
                ExecMode::SpecDraft
            } else {
                ExecMode::SpecVerify
            };
            assert_eq!(plan.step.mode, mode);
            let members = &plan.step.members;
            assert_eq!(
                members.iter().filter(|m| (m.slot as usize) < peers).count(),
                peers
            );
            assert!(members.iter().all(|m| m.spec_width == 4));
            for (i, s) in ready[peers..].iter_mut().enumerate() {
                let selected = members.iter().find(|m| m.slot == s.slot);
                if draft {
                    assert_eq!(selected.is_some(), time >= due[i]);
                    if let Some(m) = selected {
                        assert_eq!(m.flags & DEPENDENT_POS, 0);
                        waits = waits.max(time - due[i]);
                    }
                } else {
                    assert_eq!(selected.is_some(), s.drafted);
                    if selected.is_some() {
                        served[i] += 1;
                        due[i] = time + 1_200 + prepare_us;
                    }
                }
                s.drafted = draft && selected.is_some();
                s.drafted_width = if s.drafted { 4 } else { 0 };
                s.in_flight = u32::from(s.drafted);
            }
            if draft {
                chains += usize::from(
                    members
                        .iter()
                        .filter(|m| (m.slot as usize) < peers)
                        .all(|m| m.flags & DEPENDENT_POS != 0),
                );
                time += 800;
            } else {
                waves += 1;
                time += 1_200;
            }
            for s in &mut ready[..peers] {
                s.in_flight = 1;
                s.drafted = draft;
                s.drafted_width = 4;
                s.can_chain_draft = !draft;
            }
        }
        println!(
            "peer_sim peers={peers} hosts={hosts} prepare_us={prepare_us} waves={waves} chains={chains} served={served:?} wait_us={waits} elapsed_us={time}"
        );
        assert_eq!(time, 2_000_000);
        assert_eq!(chains, 999);
        assert!(waits < 2_000);
        assert!(
            served
                .iter()
                .all(|&n| n >= 2_000_000 / (prepare_us + 4_000))
        );
    }
}

#[test]
fn ready_host_turn_survives_backpressure_and_rotates_by_slot() {
    let mut caps = test_caps(2, vec![]);
    caps.features.push(SPEC_DEPTH2_DRAFT.into());
    caps.extensions = serde_json::json!({"max_spec_tokens": 4});
    let mut policy = DefaultPolicy {
        spec_width: 4,
        max_batch_members: 1,
        ..Default::default()
    };
    let mut ready: Vec<_> = (0..4)
        .map(|i| running_seq(i.into(), i, 0, false, 1, &[1]))
        .collect();
    for host in &mut ready[1..] {
        host.constraint_host_cursor = true;
        host.priority = -(host.slot as i32);
    }
    let view = SchedView {
        caps: &caps,
        ready: &ready,
        in_flight_steps: 0,
    };
    let mut slots = Vec::new();
    for _ in 0..30 {
        let retry = policy.plan(&view).unwrap();
        policy.on_not_submitted();
        let plan = policy.plan(&view).unwrap();
        assert_eq!(plan.members[0].slot, retry.members[0].slot);
        if plan.step.mode == ExecMode::Decode {
            slots.push(plan.members[0].slot);
        }
        accept(&mut policy, &plan);
    }
    assert_eq!(slots, [1, 2, 3, 1, 2, 3]);
}

#[test]
fn split_width_survives_ragged_context_and_last_output_token() {
    for batch in [16, 32] {
        let mut caps = test_caps(2, vec![]);
        caps.max_seqs = 64;
        caps.max_batch_tokens = 1024;
        caps.features
            .extend([SPEC_DEPTH2_DRAFT.into(), SPEC_BUDGET_TRUNCATION.into()]);
        caps.extensions = serde_json::json!({"max_spec_tokens":4,"max_context_tokens":262144});
        let mut ready: Vec<_> = (0..batch)
            .map(|i| running_seq(i as u64, i, 0, false, 1, &[1]))
            .collect();
        for s in &mut ready {
            s.upper = 1024;
            s.committed = s.upper;
        }
        ready[0].committed = 131_072;
        ready[0].upper = 131_072;
        ready[1].max_new_tokens = 2;
        let mut policy = DefaultPolicy {
            adaptive_spec_widths: vec![(32, 4), (64, 3)],
            draft_block_rows: 5,
            lookahead: true,
            ..Default::default()
        };
        for mode in [
            ExecMode::SpecDraft,
            ExecMode::SpecVerify,
            ExecMode::SpecDraft,
        ] {
            let plan = policy
                .plan(&SchedView {
                    caps: &caps,
                    ready: &ready,
                    in_flight_steps: usize::from(ready[0].in_flight > 0),
                })
                .unwrap();
            assert_eq!(plan.step.mode, mode);
            assert!(plan.step.members.iter().all(|m| m.spec_width == 4));
            let dependent = ready[0].can_chain_draft;
            assert_eq!(
                plan.step.members.len(),
                batch as usize - usize::from(dependent)
            );
            if dependent {
                assert!(
                    plan.step
                        .members
                        .iter()
                        .all(|m| m.flags & DEPENDENT_POS != 0 && m.slot != 1)
                );
            }
            accept(&mut policy, &plan);
            for s in &mut ready {
                s.in_flight = 1;
                s.drafted = mode == ExecMode::SpecDraft;
                s.drafted_width = 4;
                s.can_chain_draft = !s.drafted && s.slot != 1;
            }
        }
    }
}
