use super::*;
use crate::SubmittedStep;
use keel_engine_mock::MockConfig;
use keel_scheduling::GroupBudget;

fn directive(id: u32, share: u32) -> PrefillRequestDirective {
    PrefillRequestDirective {
        group: Some(GroupBudget { id, share }),
        min_chunk_tokens: Some(1),
        ..Default::default()
    }
}

fn seq(id: u32, prompt: &[u32]) -> SeqView<'_> {
    SeqView {
        id: u64::from(id),
        slot: id,
        phase: Phase::Prefill { next: 0 },
        committed: 0,
        upper: 0,
        in_flight: 0,
        drafted: false,
        can_chain_draft: false,
        drafted_width: 0,
        has_sampled: false,
        generated: 0,
        max_new_tokens: 8,
        tokens: prompt,
        media: &[],
        prompt_len: prompt.len() as u64,
        priority: 0,
        prefill_only: false,
        wait_ms: 0,
        service_age: Default::default(),
        prefill_directive: directive(id, 1),
        constraint_pending: false,
        constraint_host_cursor: false,
        constraint_in_self_loop: false,
    }
}

#[test]
fn a_pruned_mixed_submission_gives_decode_the_next_exclusive_turn() {
    let mut caps = MockConfig::default().capabilities();
    let prompt = [5; 64];
    let mut ready = [seq(0, &prompt), seq(1, &prompt)];
    ready[1].phase = Phase::Running;
    ready[1].has_sampled = true;
    let mut policy = DefaultPolicy::default();
    let mixed = policy
        .plan(&SchedView {
            caps: &caps,
            ready: &ready,
            in_flight_steps: 0,
        })
        .unwrap();
    assert_eq!(mixed.step.mode, ExecMode::Mixed);
    let p = &mixed.step.members[0];
    policy.on_submitted(&SubmittedStep {
        ticket: crate::planning::Ticket(1),
        members: &[crate::MemberView {
            req: 0,
            slot: p.slot,
            input_source: p.input_source,
            spec_width: p.spec_width,
            position: p.position,
            tokens_offset: p.tokens_offset,
            tokens_len: p.tokens_len,
        }],
    });
    caps.modes.retain(|m| *m != ExecMode::Mixed);
    let view = SchedView {
        caps: &caps,
        ready: &ready,
        in_flight_steps: 0,
    };
    assert_eq!(policy.plan(&view).unwrap().step.mode, ExecMode::Decode);
    policy.on_not_submitted();
    assert_eq!(policy.plan(&view).unwrap().step.mode, ExecMode::Decode);
}

#[test]
fn grouped_lookahead_preserves_mixed_reservation_and_member_positions() {
    let caps = MockConfig {
        page_tokens: 4,
        max_batch_tokens: 65,
        ..Default::default()
    }
    .capabilities();
    let prompt: Vec<u32> = (0..256).collect();
    let mut ready = [seq(0, &prompt), seq(1, &prompt), seq(2, &prompt)];
    ready[0].upper = 16;
    ready[0].in_flight = 1;
    ready[0].prefill_directive = directive(0, 3);
    ready[2].phase = Phase::Running;
    ready[2].upper = 256;
    ready[2].has_sampled = true;
    let view = SchedView {
        caps: &caps,
        ready: &ready,
        in_flight_steps: 1,
    };
    let mut policy = DefaultPolicy::default();
    let first = policy.plan(&view).unwrap();
    assert_eq!(first.step.mode, ExecMode::Mixed);
    assert_eq!(first.step.members.len(), 3);
    assert_eq!(first.step.tokens[..48], prompt[16..64]);
    assert_eq!(first.step.tokens[48..], prompt[..16]);
    assert_eq!(
        first.step.members[2].input_source,
        InputSource::UseLastSampled
    );
    policy.on_not_submitted();
    let retry = policy.plan(&view).unwrap();
    assert_eq!(first.step.tokens, retry.step.tokens);
}

#[test]
fn grouped_finishers_share_one_tail_budget_with_early_work() {
    let mut caps = MockConfig {
        page_tokens: 64,
        max_batch_tokens: 8192,
        max_seqs: 64,
        ..Default::default()
    }
    .capabilities();
    caps.replay = Some(keel_engine_protocol::ReplayRequirements {
        groups: vec![keel_engine_protocol::GroupRule {
            window: 0,
            restart_tail: 140,
        }],
        ..Default::default()
    });
    let prompt = vec![5; 192];
    let long = vec![6; 16000];
    let mut ready: Vec<_> = (0..24).map(|id| seq(id, &prompt)).collect();
    ready.push(seq(24, &long));
    for s in &mut ready {
        s.prefill_directive = directive(1, 1);
        s.prefill_directive.min_chunk_tokens = Some(128);
    }
    let mut policy = DefaultPolicy::default();
    let plan = policy
        .plan(&SchedView {
            caps: &caps,
            ready: &ready,
            in_flight_steps: 0,
        })
        .unwrap();
    let mut late = 0;
    for m in &plan.step.members {
        late += prefill_late_rows(
            m.position,
            m.tokens_len as usize,
            ready[m.slot as usize].prompt_len,
            140,
        );
    }
    assert!(late > 0 && late <= 1024);
    assert!(plan.step.members.iter().any(|m| m.slot == 24));
    assert_eq!(plan.step.tokens.len(), 8192);
}

#[test]
fn deep_producer_shares_arrivals_without_losing_its_cursor() {
    let caps = MockConfig {
        max_seqs: 8,
        max_batch_tokens: 8192,
        page_tokens: 64,
        ..Default::default()
    }
    .capabilities();
    let tokens = vec![1; 615083];
    let mut ready = Vec::new();
    for (id, (prompt, position, priority, group)) in [
        (615083, 320000, 20, 1),
        (582, 0, 0, 3),
        (4467, 4466, 10, 2),
        (1110, 896, 10, 2),
        (1189, 256, 10, 2),
    ]
    .into_iter()
    .enumerate()
    {
        let mut s = seq(id as u32, &tokens[..prompt]);
        s.phase = Phase::Prefill { next: position };
        s.committed = position;
        s.upper = position;
        s.priority = priority;
        s.prefill_only = true;
        s.prefill_directive = directive(group, if group == 3 { 1 } else { 4 });
        s.prefill_directive.min_chunk_tokens = Some(128);
        s.prefill_directive.cost = keel_scheduling::PrefillCost {
            base_ns: 15000,
            context_ns_per_128k: 600,
        };
        ready.push(s);
    }
    let mut policy = DefaultPolicy::default();
    for step in 0..16 {
        let demand = if step == 0 { &ready[..1] } else { &ready };
        let view = SchedView {
            caps: &caps,
            ready: demand,
            in_flight_steps: 0,
        };
        let plan = policy.plan(&view).unwrap();
        let signature = |p: &StepPlan| {
            p.step
                .members
                .iter()
                .map(|m| (m.slot, m.position, m.tokens_len))
                .collect::<Vec<_>>()
        };
        // A deferred submission must not consume any credit.
        policy.on_not_submitted();
        let retry = policy.plan(&view).unwrap();
        assert_eq!(signature(&plan), signature(&retry));
        assert!(plan.step.members.iter().any(|m| m.slot == 0));
        if step == 1 {
            assert!(plan.step.members.len() > 1);
        }
        assert!(plan.step.tokens.len() > 8192 - 64);
        super::tests::accept(&mut policy, &retry);
        for m in &plan.step.members {
            let s = ready.iter_mut().find(|s| s.slot == m.slot).unwrap();
            assert_eq!(s.upper, m.position);
            s.upper += u64::from(m.tokens_len);
            s.phase = Phase::Prefill { next: s.upper };
            s.committed = s.upper;
            assert_eq!(m.flags & member_flags::SAMPLE != 0, s.upper == s.prompt_len);
        }
        ready.retain(|s| s.upper < s.prompt_len);
    }
    assert_eq!(ready.len(), 1);
    assert_eq!(ready[0].slot, 0);
    assert!(ready[0].upper > 320000 + 8192);
}

#[test]
fn equal_cost_shares_at_different_cursors_work_with_and_without_tiers() {
    let caps = MockConfig {
        max_batch_tokens: 1024,
        page_tokens: 16,
        ..Default::default()
    }
    .capabilities();
    let tokens = vec![1; 200000];
    for grouped in [false, true] {
        let mut policy = DefaultPolicy::default();
        policy.prefill_assembly.cost_exponent = 0.;
        let mut ready = [seq(0, &tokens[..65536]), seq(1, &tokens[..196608])];
        let cost = keel_scheduling::PrefillCost {
            base_ns: 1024,
            context_ns_per_128k: 1024,
        };
        for (i, s) in ready.iter_mut().enumerate() {
            s.prefill_directive = if grouped {
                directive(1, 4)
            } else {
                Default::default()
            };
            s.prefill_directive.cost = cost;
            s.upper = i as u64 * 100000;
            s.phase = Phase::Prefill { next: s.upper };
            s.priority = if i == 1 { 20 } else { 0 };
        }
        let mut work = [0u64; 2];
        for _ in 0..24 {
            let plan = policy
                .plan(&SchedView {
                    caps: &caps,
                    ready: &ready,
                    in_flight_steps: 0,
                })
                .unwrap();
            super::tests::accept(&mut policy, &plan);
            for m in &plan.step.members {
                work[m.slot as usize] += cost.work_ns(m.position, m.tokens_len);
                let s = &mut ready[m.slot as usize];
                assert_eq!(s.upper, m.position);
                s.upper += u64::from(m.tokens_len);
                s.phase = Phase::Prefill { next: s.upper };
                s.committed = s.upper;
            }
            assert_eq!(plan.step.tokens.len(), 1024);
        }
        assert!(ready[0].upper > ready[1].upper - 100000);
        // At most one launch of accumulated work separates the two flows.
        assert!(
            work[0].abs_diff(work[1]) < cost.work_ns(131072, caps.max_batch_tokens),
            "{work:?}"
        );
    }
}

#[test]
fn runtime_prefill_share_barrier_toggle_merges_and_restores_group_shares() {
    let caps = MockConfig {
        max_batch_tokens: 1024,
        page_tokens: 16,
        ..Default::default()
    }
    .capabilities();
    let tokens = vec![1; 100_000];
    let mut policy = DefaultPolicy::default();
    let mut ready = [seq(0, &tokens), seq(1, &tokens)];
    ready[0].prefill_directive = directive(1, 9);
    ready[1].prefill_directive = directive(2, 1);

    let run_phase = |policy: &mut DefaultPolicy, ready: &mut [SeqView<'_>], steps: usize| {
        let mut rows = [0u64; 2];
        for _ in 0..steps {
            let plan = policy
                .plan(&SchedView {
                    caps: &caps,
                    ready,
                    in_flight_steps: 0,
                })
                .unwrap();
            super::tests::accept(policy, &plan);
            for m in &plan.step.members {
                rows[m.slot as usize] += u64::from(m.tokens_len);
                let s = &mut ready[m.slot as usize];
                s.upper += u64::from(m.tokens_len);
                s.phase = Phase::Prefill { next: s.upper };
                s.committed = s.upper;
            }
        }
        rows
    };

    // With barrier enabled, group 1 (share 9) gets ~9x the tokens of group 2 (share 1).
    let on_before = run_phase(&mut policy, &mut ready, 10);
    assert!(on_before[0] > on_before[1] * 6, "{on_before:?}");

    // Turning the barrier off at runtime merges all tiers into one shared pool.
    policy.set_prefill_share_barrier(false);
    let off_rows = run_phase(&mut policy, &mut ready, 10);
    assert!(
        off_rows[0].abs_diff(off_rows[1]) <= 1024,
        "barrier off should split equal prompts evenly: {off_rows:?}"
    );

    // Turning the barrier back on cleanly restores the 9:1 share ratio.
    policy.set_prefill_share_barrier(true);
    let on_after = run_phase(&mut policy, &mut ready, 10);
    assert!(on_after[0] > on_after[1] * 6, "{on_after:?}");
}
