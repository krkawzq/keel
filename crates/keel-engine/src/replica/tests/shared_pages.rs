use super::*;
use keel_engine_protocol::{PageMapEntries, SlotOp as WireOp};

fn admit(r: &mut Replica, id: u64, matched: u32, physical: &[u32]) {
    let region = r.kv_pool.workspace().regions[0];
    let pages = physical
        .iter()
        .map(|&index| crate::SlotRef {
            region,
            index,
            span: None,
        })
        .collect();
    r.submit_admitted(
        kv_request(id, 23, 17),
        true,
        crate::ExternalAdmit {
            restore_pos: None,
            restore_plan: None,
            lease: LeaseId(id),
            matched_pages: matched,
            page_tables: vec![(crate::KindId(0), pages)],
            boundary_slots: vec![],
            private_slots: vec![],
            loads: vec![],
            handoff_loads: vec![],
            load_ticket: None,
            shared_tickets: vec![],
            first_token: None,
            first_token_logprob: None,
            snapshots: None,
        },
    )
    .unwrap();
}

// Each fixed physical page admits multiple readers or one exclusive writer.
// Replacing a logical mapping surrenders its previous claim first.
#[derive(Default)]
struct Claims(HashMap<(u32, u32), (u32, bool)>);

impl Claims {
    fn apply(&mut self, r: &Replica) {
        for op in &r.client.as_ref().unwrap().journal.last_ops {
            match op {
                WireOp::Release { slot_ref, .. } => {
                    self.0.retain(|&(slot, _), _| slot != slot_ref.slot);
                }
                WireOp::MapPages {
                    slot_ref,
                    first_page,
                    access,
                    entries: PageMapEntries::FixedPages(pages),
                    ..
                } => {
                    for (i, &page) in pages.iter().enumerate() {
                        let key = (slot_ref.slot, *first_page + i as u32);
                        self.0.remove(&key);
                        assert!(
                            !self
                                .0
                                .values()
                                .any(|&(p, write)| p == page && (write || access.write)),
                            "page already owned by another mapping: page={page} slot={} claims={:?}",
                            slot_ref.slot,
                            self.0,
                        );
                        assert!(access.read);
                        self.0.insert(key, (page, access.write));
                    }
                }
                _ => {}
            }
        }
    }
}

#[test]
fn concurrent_prefix_readers_map_private_tails() {
    let mut r = prompt_replica();
    r.set_prefill_coalesce_window(Duration::ZERO);
    admit(&mut r, 180, 1, &[0, 1, 2, 3, 4, 5]);
    admit(&mut r, 188, 1, &[0, 6, 7, 8, 9, 10]);
    r.drive_steps();
    let mut claims = Claims::default();
    claims.apply(&r);
    for id in [180, 188] {
        let slot = r.active[&id].slot;
        assert_eq!(claims.0[&(slot, 0)], (0, false));
        assert!(claims.0[&(slot, 1)].1);
    }
}

#[test]
fn live_producer_shares_sealed_prefix_before_handoff() {
    let mut r = prompt_replica();
    r.set_prefill_coalesce_window(Duration::ZERO);
    admit(&mut r, 1, 0, &[0, 1, 2, 3, 4, 5]);
    r.drive_steps();
    let mut claims = Claims::default();
    claims.apply(&r);
    let writer = r.active[&1].slot;
    assert!(claims.0[&(writer, 0)].1);
    let deadline = Instant::now() + Duration::from_secs(5);
    while !r.in_flight.is_empty() {
        assert!(Instant::now() < deadline);
        r.poll_engine(16);
    }
    assert_eq!(r.active[&1].sealed_pages, 2);
    admit(&mut r, 324, 2, &[0, 1, 6, 7, 8, 9]);
    r.client.as_mut().unwrap().journal.full_before_publish = true;
    r.drive_steps();
    assert!(r.in_flight.is_empty());
    r.drive_steps();
    claims.apply(&r);
    assert!(!claims.0[&(writer, 1)].1);
    assert!(claims.0[&(writer, 2)].1);
    assert_eq!(claims.0[&(r.active[&324].slot, 1)], (1, false));
}

#[test]
fn frozen_writer_blocks_only_the_matching_reader() {
    let mut r = prompt_replica();
    r.set_prefill_coalesce_window(Duration::ZERO);
    admit(&mut r, 1, 0, &[0, 1, 2, 3, 4, 5]);
    r.drive_steps();
    let mut claims = Claims::default();
    claims.apply(&r);
    let deadline = Instant::now() + Duration::from_secs(5);
    while !r.in_flight.is_empty() {
        assert!(Instant::now() < deadline);
        r.poll_engine(16);
    }
    r.active.get_mut(&1).unwrap().motion = Some(Box::new(super::super::cuts::Motion::Freezing(
        Default::default(),
    )));
    admit(&mut r, 2, 1, &[0, 6, 7, 8, 9, 10]);
    admit(&mut r, 3, 1, &[11, 12, 13, 14, 15, 16]);
    r.drive_steps();
    claims.apply(&r);
    assert_eq!(r.in_flight[0].members.len(), 1);
    assert_eq!(r.in_flight[0].members[0].req_id, 3);
    assert_eq!(r.active[&1].read_only_pages, 0);
    r.active.get_mut(&1).unwrap().motion = None;
    while !r.in_flight.is_empty() {
        assert!(Instant::now() < deadline);
        r.poll_engine(16);
    }
    r.drive_steps();
    claims.apply(&r);
    assert_eq!(r.active[&1].read_only_pages, 1);
    assert_eq!(claims.0[&(r.active[&2].slot, 0)], (0, false));
}
