use super::*;

struct Example;
impl Protocol for Example {
    type Binding = u32;
    type Record = u16;
    const FAMILY: &'static str = "example";
    const VERSION: u32 = 1;
    fn sections() -> Vec<Section> {
        [Mode::Fixed, Mode::Local, Mode::Live, Mode::Live]
            .into_iter()
            .enumerate()
            .map(|(i, mode)| Section {
                id: i as u16 + 1,
                name: i.to_string(),
                mode,
                requires: if i == 0 { vec![] } else { vec![1] },
            })
            .collect()
    }
    fn validate_binding(b: &u32) -> bool {
        *b > 0
    }
    fn section(r: &u16, _: bool) -> Option<u16> {
        Some(*r)
    }
}

#[derive(Default)]
struct Store {
    records: Vec<u16>,
    fail_apply: bool,
}
impl Shadow<u16> for Store {
    fn stage(&mut self, _: u16, rs: &[u16], _: bool) -> Result<(), Error> {
        self.records.extend_from_slice(rs);
        Ok(())
    }
    fn apply(&mut self, _: u64, rs: &[u16]) -> Result<(), Error> {
        if self.fail_apply {
            return Err(Error::Storage);
        }
        self.records.extend_from_slice(rs);
        Ok(())
    }
    fn verify(&mut self, _: Transfer, s: &Seal) -> Result<(), Error> {
        if s.state_root != [7; 32] || s.lanes != [lane()] {
            return Err(Error::Verification);
        }
        Ok(())
    }
}
const TX: Transfer = Transfer {
    cluster: 1,
    attempt: 2,
    source_epoch: 3,
    target_epoch: 4,
    term: 5,
    base: 6,
};
type Rx = Receiver<Example, Store>;
fn receiver() -> Rx {
    Rx::new(TX, 1, &offer::<Example>(1).unwrap(), Store::default()).unwrap()
}
fn frame(body: Body<u16>) -> Frame<u16> {
    Frame { transfer: TX, body }
}
fn base(section: u16) -> Frame<u16> {
    frame(Body::Base {
        section,
        part: 0,
        last: true,
        rows: vec![section],
    })
}
fn batch(position: u64, changes: Vec<u16>) -> Frame<u16> {
    frame(Body::Batch { position, changes })
}
fn ready() -> Rx {
    let mut r = receiver();
    for section in [1, 3, 4] {
        r.accept(base(section)).unwrap()
    }
    r
}
fn lane() -> LaneCut {
    LaneCut {
        participant: 1,
        incarnation: 2,
        lane: 1,
        accepted_command: 5,
        applied_report: 8,
    }
}
fn seal(through: u64) -> Seal {
    Seal {
        through,
        state_root: [7; 32],
        lanes: vec![lane()],
    }
}

#[test]
fn handshake_requires_exact_compatibility_even_with_the_same_version() {
    let a = offer::<Example>(1).unwrap();
    for field in 0..5 {
        let mut b = a.clone();
        match field {
            0 => b.version += 1,
            1 => b.wire += 1,
            2 => b.family.push('x'),
            3 => b.binding += 1,
            _ => b.sections[2].mode = Mode::Local,
        }
        assert!(matches!(
            Rx::new(TX, 1, &b, Store::default()),
            Err(Error::Incompatible)
        ));
    }
}

#[test]
fn base_checks_transfer_identity_part_order_and_dependencies() {
    let mut r = receiver();
    let mut stale = base(1);
    stale.transfer.attempt += 1;
    assert_eq!(r.accept(stale), Err(Error::Transfer));
    assert_eq!(r.accept(base(3)), Err(Error::Order));
    r.accept(frame(Body::Base {
        section: 1,
        part: 0,
        last: false,
        rows: vec![1],
    }))
    .unwrap();
    assert_eq!(r.accept(base(1)), Err(Error::Order));
    assert_eq!(
        r.accept(frame(Body::Base {
            section: 1,
            part: 1,
            last: true,
            rows: vec![3]
        })),
        Err(Error::Record)
    );
    r.accept(frame(Body::Base {
        section: 1,
        part: 1,
        last: true,
        rows: vec![],
    }))
    .unwrap();
    assert_eq!(r.accept(base(2)), Err(Error::Order));
    r.accept(base(3)).unwrap();
    assert_eq!(r.applied(), None);
    assert_eq!(r.accept(batch(7, vec![3])), Err(Error::Order));
    assert_eq!(r.accept(frame(Body::Seal(seal(6)))), Err(Error::Order));
    r.accept(base(4)).unwrap();
    assert_eq!(r.applied(), Some(6));
}

#[test]
fn invalid_or_failed_batches_do_not_advance_or_apply_a_prefix() {
    let mut r = ready();
    for changes in [vec![3, 1], vec![3, 2], vec![4, 500], vec![]] {
        assert_eq!(r.accept(batch(7, changes)), Err(Error::Record));
    }
    assert_eq!(r.accept(batch(8, vec![4])), Err(Error::Order));
    r.shadow.fail_apply = true;
    assert_eq!(r.accept(batch(7, vec![3])), Err(Error::Storage));
    assert_eq!(r.applied(), Some(6));
    assert_eq!(r.shadow.records, vec![1, 3, 4]);
    r.shadow.fail_apply = false;
    let b = batch(7, vec![3, 4]);
    let bytes = postcard::to_stdvec(&b).unwrap();
    r.accept(postcard::from_bytes(&bytes).unwrap()).unwrap();
    assert_eq!(r.accept(b), Err(Error::Order));
    assert_eq!(r.shadow.records, vec![1, 3, 4, 3, 4]);
}

#[test]
fn seal_requires_an_exact_position_state_digest_and_complete_cut() {
    let mut r = ready();
    assert!(ready().into_prepared().is_err());
    assert_eq!(r.accept(frame(Body::Seal(seal(7)))), Err(Error::Order));
    let mut bad = seal(6);
    bad.state_root[0] = 0;
    assert_eq!(r.accept(frame(Body::Seal(bad))), Err(Error::Verification));
    for lanes in [vec![], vec![lane(), lane()]] {
        assert_eq!(
            r.accept(frame(Body::Seal(Seal { lanes, ..seal(6) }))),
            Err(Error::Verification)
        );
    }
    assert!(r.prepared().is_none());
    r.accept(frame(Body::Seal(seal(6)))).unwrap();
    assert_eq!(r.accept(batch(7, vec![3])), Err(Error::Sealed));
    assert_eq!(r.into_prepared().unwrap().1, seal(6));
}
