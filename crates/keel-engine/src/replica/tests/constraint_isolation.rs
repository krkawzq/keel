use super::*;

#[test]
fn fused_peers_keep_two_tickets_across_independent_host_turns() {
    let mut r = depth2_replica(
        true,
        vec![
            crate::sched::spec_depth2_marker(),
            crate::sched::fused_spec_fast_marker(),
            crate::sched::spec_budget_marker(),
        ],
    );
    for id in 1..=3 {
        let mut req = kv_request(id, 3, id);
        req.max_new_tokens = 36;
        r.submit(req).unwrap();
    }
    r.poll();
    retire_one(&mut r);
    let host = r.active.get_mut(&3).unwrap();
    host.constraint_host_cursor = true;
    host.constraint_in_self_loop = true;
    let mut turns = 0;
    for _ in 0..10 {
        r.drive_steps();
        assert_eq!(r.in_flight.len(), 2);
        let step = &r.in_flight[0];
        assert_eq!(step.mode, Some(ExecMode::Decode));
        if step.members[0].req_id == 3 {
            assert_eq!(step.members.len(), 1);
            assert!(matches!(
                step.members[0].advance,
                Advance::Decode { max_rows: 1 }
            ));
            turns += 1;
        } else {
            assert_eq!(step.members.len(), 2);
            assert!(
                step.members
                    .iter()
                    .all(|m| m.req_id < 3 && matches!(m.advance, Advance::Decode { max_rows: 4 }))
            );
        }
        retire_one(&mut r);
    }
    assert_eq!(turns, 2);
    r.shutdown(false);
}

#[test]
fn slow_host_loop_rejoins_speculation_without_competition() {
    let mut r = depth2_replica(true, vec![crate::sched::spec_depth2_marker()]);
    for id in 1..=2 {
        let mut req = kv_request(id, 3, id);
        req.max_new_tokens = 18;
        r.submit(req).unwrap();
    }
    r.poll();
    retire_one(&mut r);
    for id in 1..=2 {
        let s = r.active.get_mut(&id).unwrap();
        s.constraint_host_cursor = true;
        s.constraint_in_self_loop = true;
        s.slow_constraint = id == 2;
    }
    r.drive_steps();
    assert_eq!(r.in_flight[0].mode, Some(ExecMode::SpecDraft));
    assert_eq!(r.in_flight[0].members.len(), 1);
    assert_eq!(r.in_flight[0].members[0].req_id, 1);
    assert!(r.active[&2].constraint_in_self_loop);
    r.cancel(1);
    while !r.in_flight.is_empty() {
        retire_one(&mut r);
    }
    r.drive_steps();
    assert_eq!(r.in_flight[0].mode, Some(ExecMode::SpecDraft));
    assert_eq!(r.in_flight[0].members[0].req_id, 2);
    r.shutdown(false);
}
