//! Two-phase operations (design §8): completions that arrive out of order,
//! twice, as failures, or after the pages, leases, slots or regions they refer
//! to have changed.

use std::collections::{BTreeMap, BTreeSet};

use keel_pages::{
    Admit, Coverage, Directory, Error, Event, Failed, KindId, KindSet, LeaseId, Move, PageKey,
    PoolClass, PoolId, PoolSpec, Reclaim, Reclaimed, RegionId, Salt, SlotId, SlotState, Ticket,
};

const KV: KindId = KindId(0);
const SWA: KindId = KindId(1);
const CAP: u32 = 16;

type State = (
    BTreeMap<PageKey, (Option<PageKey>, BTreeSet<SlotId>)>,
    Vec<(SlotId, SlotState)>,
);

/// A workspace evicting into a host pool, which evicts into a disk pool. Each
/// pool has its own KV region, so every move between them copies.
struct Env {
    d: Directory,
    w: PoolId,
    host: PoolId,
    disk: PoolId,
    wkv: RegionId,
    hkv: RegionId,
    regions: Vec<(RegionId, u32)>,
}

impl Env {
    fn new() -> Env {
        let mut d = Directory::new(&[Coverage::EveryPage, Coverage::Boundary]);
        let skv = d.add_region(KV, CAP).unwrap();
        let hkv = d.add_region(KV, CAP).unwrap();
        let hswa = d.add_region(SWA, 8).unwrap();
        let wkv = d.add_region(KV, CAP).unwrap();
        let wswa = d.add_region(SWA, 8).unwrap();
        let disk = d
            .add_pool(&PoolSpec {
                class: PoolClass::Persistent,
                quotas: &[(skv, CAP)],
                next: None,
            })
            .unwrap();
        let host = d
            .add_pool(&PoolSpec {
                class: PoolClass::Persistent,
                quotas: &[(hkv, CAP), (hswa, 8)],
                next: Some(disk),
            })
            .unwrap();
        let w = d
            .add_pool(&PoolSpec {
                class: PoolClass::Workspace,
                quotas: &[(wkv, CAP), (wswa, 8)],
                next: Some(host),
            })
            .unwrap();
        Env {
            d,
            w,
            host,
            disk,
            wkv,
            hkv,
            regions: vec![(skv, CAP), (hkv, CAP), (hswa, 8), (wkv, CAP), (wswa, 8)],
        }
    }

    fn check(&self) {
        if let Err(e) = self.d.check_invariants() {
            panic!("invariant: {e}");
        }
    }

    /// Every page with its previous key and copies, and every slot's state.
    fn state(&self) -> State {
        let pages = self
            .d
            .pages()
            .map(|p| (p.key, (p.prev, p.slots.collect())))
            .collect();
        let mut slots = Vec::new();
        for &(r, cap) in &self.regions {
            for i in 0..cap {
                let s = SlotId::new(r, i);
                slots.push((s, self.d.slot_state(s).unwrap()));
            }
        }
        (pages, slots)
    }

    fn slot(&self, s: SlotId) -> SlotState {
        self.d.slot_state(s).unwrap()
    }

    fn admit(&mut self, keys: &[PageKey], use_pages: u32, new_pages: u32) -> LeaseId {
        let l = self
            .d
            .admit(&Admit {
                keys,
                use_pages,
                need: KindSet::new(),
                workspace: self.w,
                new_pages,
                private: &[],
                accounted: 0,
            })
            .unwrap();
        self.check();
        l
    }

    /// Writes `keys` as a new request in the workspace and ends it, leaving
    /// the pages unpinned with one workspace copy each.
    fn write(&mut self, keys: &[PageKey]) {
        let l = self.admit(&[], 0, keys.len() as u32);
        for &k in keys {
            self.d.seal(l, k, &[]).unwrap();
        }
        self.d.release(l).unwrap();
        self.check();
    }

    fn reclaim(&mut self, pool: PoolId, max_nodes: u32) -> (Reclaimed, Vec<Move>) {
        let mut out = Vec::new();
        let r = self.d.reclaim(
            &Reclaim {
                pool,
                kind: KV,
                target_free: CAP,
                max_nodes,
            },
            &mut out,
        );
        self.check();
        assert_eq!(r.moves as usize, out.len());
        (r, out)
    }

    /// Reclaims the pool and completes every move.
    fn evict(&mut self, pool: PoolId) {
        let (_, moves) = self.reclaim(pool, 64);
        for t in tickets(&moves) {
            self.finish(t, true);
        }
    }

    fn finish(&mut self, t: Ticket, ok: bool) {
        self.d.finish(t, ok).unwrap();
        self.check();
    }

    /// A completion the directory no longer knows is refused and changes
    /// nothing.
    fn finish_unknown(&mut self, t: Ticket) {
        let before = self.state();
        for ok in [true, false] {
            assert_eq!(self.d.finish(t, ok), Err(Error::UnknownTicket));
        }
        assert!(
            self.state() == before,
            "a refused completion changed the state"
        );
        self.check();
    }

    /// The pools of the copies of `key` with whether each is moving, sorted.
    fn copies(&self, key: PageKey) -> Vec<(PoolId, bool)> {
        let mut v: Vec<(PoolId, bool)> = self
            .d
            .replicas(key)
            .unwrap_or_else(|| panic!("{key:?} not registered"))
            .map(|s| match self.slot(s) {
                SlotState::Holds { page, pool, moving } => {
                    assert_eq!(page, key);
                    (pool, moving)
                }
                other => panic!("{s:?} listed but {other:?}"),
            })
            .collect();
        v.sort_by_key(|&(p, m)| (p.0, m));
        v
    }

    /// The single workspace copy of `key`.
    fn workspace_copy(&self, key: PageKey) -> SlotId {
        let copies: Vec<SlotId> = self
            .d
            .replicas(key)
            .unwrap()
            .filter(|&s| matches!(self.slot(s), SlotState::Holds { pool, .. } if pool == self.w))
            .collect();
        assert_eq!(copies.len(), 1);
        copies[0]
    }

    /// Return the sole workspace copy after a round trip through disk.
    fn promoted_from_disk(&mut self, keys: &[PageKey]) -> SlotId {
        self.write(keys);
        self.evict(self.w);
        self.evict(self.host);
        assert_eq!(self.copies(keys[0]), [(self.disk, false)]);
        let l = self.admit(keys, 1, 0);
        let t = self.d.lease(l).unwrap().ticket().expect("a load");
        self.finish(t, true);
        self.d.release(l).unwrap();
        self.check();
        assert_eq!(self.copies(keys[0]), [(self.w, false)]);
        assert_eq!(self.d.pool_stats(self.disk).used, 0);
        self.workspace_copy(keys[0])
    }
}

fn keys(tag: u32, n: usize) -> Vec<PageKey> {
    let mut prev = PageKey::first(Salt(9), &[tag], None);
    let mut v = vec![prev];
    for i in 1..n {
        prev = prev.next(&[tag, i as u32], None);
        v.push(prev);
    }
    v
}

/// Distinct tickets in order of first appearance.
fn tickets(moves: &[Move]) -> Vec<Ticket> {
    let mut v = Vec::new();
    for m in moves {
        if !v.contains(&m.ticket) {
            v.push(m.ticket);
        }
    }
    v
}

fn srcs(moves: &[Move]) -> BTreeSet<SlotId> {
    moves.iter().map(|m| m.src).collect()
}

fn replica_set(e: &Env, keys: &[PageKey]) -> BTreeSet<SlotId> {
    keys.iter()
        .flat_map(|&k| e.d.replicas(k).unwrap())
        .collect()
}

#[test]
fn completions_out_of_order_and_repeated() {
    let mut e = Env::new();
    let (a, b) = (keys(1, 2), keys(2, 2));
    e.write(&a);
    e.write(&b);
    let (wa, wb) = (replica_set(&e, &a), replica_set(&e, &b));
    let (r, moves) = e.reclaim(e.w, 8);
    assert_eq!((r.tickets, r.moves), (2, 4));
    let ts = tickets(&moves);
    // The older node is evicted first: one ticket per node.
    let of = |t: Ticket| -> BTreeSet<SlotId> {
        moves
            .iter()
            .filter(|m| m.ticket == t)
            .map(|m| m.src)
            .collect()
    };
    assert_eq!(of(ts[0]), wa);
    assert_eq!(of(ts[1]), wb);
    for m in &moves {
        assert_eq!(e.slot(m.dst), SlotState::Writing { pool: e.host });
    }

    // The newer ticket completes first.
    e.finish(ts[1], true);
    for &k in &b {
        assert_eq!(e.copies(k), [(e.host, false)]);
    }
    for &k in &a {
        assert_eq!(e.copies(k), [(e.w, true)]);
    }
    e.finish(ts[0], true);
    for &k in a.iter().chain(&b) {
        assert_eq!(e.copies(k), [(e.host, false)]);
    }
    for s in wa.iter().chain(&wb) {
        assert_eq!(e.slot(*s), SlotState::Free);
    }
    let (ws, hs) = (e.d.pool_stats(e.w), e.d.pool_stats(e.host));
    assert_eq!((ws.used, ws.evacuating, hs.used), (0, 0, 4));

    // Repeats, either way, are refused and change nothing.
    e.finish_unknown(ts[0]);
    e.finish_unknown(ts[1]);
}

#[test]
fn failed_move_returns_the_source_to_its_pool() {
    let mut e = Env::new();
    let (a, b) = (keys(1, 2), keys(2, 2));
    e.write(&a);
    e.write(&b);
    let (wa, wb) = (replica_set(&e, &a), replica_set(&e, &b));

    // One node at a time from the tail: `a` is the older.
    let (_, moves) = e.reclaim(e.w, 1);
    assert_eq!(srcs(&moves), wa);
    assert_eq!(e.d.pool_stats(e.w).nodes, 1);
    let t = tickets(&moves)[0];
    e.finish(t, false);
    for m in &moves {
        assert_eq!(e.slot(m.dst), SlotState::Free);
    }
    for &k in &a {
        assert_eq!(e.copies(k), [(e.w, false)]);
    }
    let (ws, hs) = (e.d.pool_stats(e.w), e.d.pool_stats(e.host));
    assert_eq!((ws.used, ws.evacuating, ws.nodes, hs.used), (4, 0, 2, 0));
    e.finish_unknown(t);

    // Back at the head of the workspace chain: `b` is now the tail.
    let (_, moves_b) = e.reclaim(e.w, 1);
    assert_eq!(srcs(&moves_b), wb);
    let (_, moves_a) = e.reclaim(e.w, 1);
    assert_eq!(srcs(&moves_a), wa);
    for t in tickets(&moves_b).into_iter().chain(tickets(&moves_a)) {
        e.finish(t, true);
    }
    for &k in a.iter().chain(&b) {
        assert_eq!(e.copies(k), [(e.host, false)]);
    }
}

#[test]
fn demand_load_wins_over_a_delayed_downward_move() {
    let mut e = Env::new();
    let p = keys(3, 1);
    e.write(&p);
    e.evict(e.w);
    let (_, moves) = e.reclaim(e.host, 8);
    let [m] = moves.as_slice() else {
        panic!("one move")
    };
    let l = e.admit(&p, 1, 0);
    e.finish(e.d.lease(l).unwrap().ticket().unwrap(), true);
    assert_eq!(e.copies(p[0]), [(e.host, true), (e.w, false)]);
    e.d.release(l).unwrap();
    e.finish(m.ticket, true);
    assert_eq!(e.slot(m.dst), SlotState::Free);
    assert_eq!(e.slot(m.src), SlotState::Free);
    assert_eq!(e.copies(p[0]), [(e.w, false)]);
    e.finish_unknown(m.ticket);
}

#[test]
fn source_in_a_pinned_node_is_kept_as_a_copy() {
    let mut e = Env::new();
    let p = keys(4, 2);
    e.write(&p);
    let w_copies: Vec<SlotId> = p.iter().map(|&k| e.workspace_copy(k)).collect();
    let (_, moves) = e.reclaim(e.w, 8);
    assert_eq!(moves.len(), 2);

    // A request reuses the copies that are moving out: nothing to load.
    let l = e.admit(&p, 2, 0);
    let v = e.d.lease(l).unwrap();
    assert_eq!(v.table(KV).unwrap(), &w_copies[..]);
    assert!(v.loads().is_empty() && v.ticket().is_none());

    // Completing keeps the sources, which the request may be reading.
    e.finish(moves[0].ticket, true);
    for (i, &k) in p.iter().enumerate() {
        assert_eq!(e.copies(k), [(e.host, false), (e.w, false)]);
        assert_eq!(
            e.slot(w_copies[i]),
            SlotState::Holds {
                page: k,
                pool: e.w,
                moving: false
            }
        );
    }
    e.d.release(l).unwrap();
    e.check();

    // Physical readers retire at the release fence, without a reclaim pass.
    assert_eq!(e.d.pool_stats(e.w).used, 0);
    for &k in &p {
        assert_eq!(e.copies(k), [(e.host, false)]);
    }
}

#[test]
fn completed_move_keeps_one_persistent_copy() {
    // Unpinned: the host becomes sole owner after eviction.
    let mut e = Env::new();
    let p = keys(5, 1);
    e.promoted_from_disk(&p);
    let (_, moves) = e.reclaim(e.w, 8);
    assert_eq!(moves.len(), 1);
    e.finish(moves[0].ticket, true);
    assert_eq!(e.copies(p[0]), [(e.host, false)]);
    assert_eq!(e.d.pool_stats(e.disk).used, 0);

    // An active reader needs the source until its own release fence.
    let mut e = Env::new();
    e.promoted_from_disk(&p);
    let (_, moves) = e.reclaim(e.w, 8);
    let l = e.admit(&p, 1, 0);
    e.finish(moves[0].ticket, true);
    assert_eq!(e.copies(p[0]), [(e.host, false), (e.w, false)]);
    e.d.release(l).unwrap();
    assert_eq!(e.copies(p[0]), [(e.host, false)]);
    e.check();
}

#[test]
fn finished_ticket_does_not_touch_a_reissued_one() {
    let mut e = Env::new();
    let (a, b) = (keys(1, 1), keys(2, 1));
    e.write(&a);
    e.write(&b);
    let (_, ma) = e.reclaim(e.w, 1);
    let ta = ma[0].ticket;
    e.finish(ta, true);
    let (_, mb) = e.reclaim(e.w, 1);
    let tb = mb[0].ticket;
    assert_ne!(ta, tb);
    assert_eq!(e.slot(mb[0].dst), SlotState::Writing { pool: e.host });
    e.finish_unknown(ta);
    e.finish(tb, true);
    assert_eq!(e.copies(b[0]), [(e.host, false)]);
    e.finish_unknown(tb);
}

#[test]
fn load_completes_after_its_lease_is_released() {
    let mut e = Env::new();
    let p = keys(7, 1);
    e.write(&p);
    e.evict(e.w);
    let l = e.admit(&p, 1, 1);
    let v = e.d.lease(l).unwrap();
    let (t, loads) = (v.ticket().unwrap(), v.loads().to_vec());
    let fresh = v.table(KV).unwrap()[1];
    assert_eq!(loads.len(), 1);
    let dst = loads[0].dst;
    e.d.release(l).unwrap();
    e.check();
    // The lease's own entry is freed; the load target waits for its ticket.
    assert_eq!(e.slot(fresh), SlotState::Free);
    assert_eq!(e.slot(dst), SlotState::Writing { pool: e.w });

    e.finish(t, true);
    assert_eq!(e.copies(p[0]), [(e.w, false)]);
    assert_eq!(
        e.d.pool_stats(e.w).nodes,
        1,
        "the unpinned node sits on the workspace chain"
    );
    e.finish_unknown(t);
}

#[test]
fn load_completes_for_the_key_after_its_page_id_is_reused() {
    let mut e = Env::new();
    let original = keys(7, 1);
    let replacement = keys(8, 1);
    e.write(&original);
    e.evict(e.w);
    e.evict(e.host);

    let l = e.admit(&original, 1, 0);
    let v = e.d.lease(l).unwrap();
    let t = v.ticket().unwrap();
    let dst = v.loads()[0].dst;
    e.d.release(l).unwrap();
    let src = e.d.replicas(original[0]).unwrap().next().unwrap();
    let (step, moves) = e.reclaim(e.disk, 1);
    assert_eq!(step.progress, keel_pages::ReclaimProgress::Pending);
    assert_eq!((step.pages_removed, step.freed), (0, 0));
    assert!(moves.is_empty());
    assert_eq!(e.d.owner(original[0], KV), Some(src));
    assert_eq!(e.slot(dst), SlotState::Writing { pool: e.w });

    // The read completed before source loss, but its receipt is still in transit.
    assert_eq!(e.d.fail_region(src.region()).pages_removed, 1);
    e.check();

    // Register another page first so the original key gets a different ID.
    e.write(&replacement);
    e.write(&original);
    e.finish(t, true);
    assert_eq!(e.copies(replacement[0]), [(e.w, false)]);
    assert_eq!(e.copies(original[0]), [(e.w, false)]);
    assert_eq!(e.slot(src), SlotState::Dead);
    assert_eq!(
        e.slot(dst),
        SlotState::Holds {
            page: original[0],
            pool: e.w,
            moving: false,
        }
    );
}

#[test]
fn failed_load_of_a_released_lease_does_not_reach_its_successor() {
    let mut e = Env::new();
    let q = keys(8, 1);
    e.write(&q);
    e.evict(e.w);
    let l = e.admit(&q, 1, 0);
    let v = e.d.lease(l).unwrap();
    let (t, dst) = (v.ticket().unwrap(), v.loads()[0].dst);
    e.d.release(l).unwrap();

    // A new lease, likely in the released lease's place.
    let n =
        e.d.admit(&Admit {
            keys: &[],
            use_pages: 0,
            need: KindSet::new(),
            workspace: e.w,
            new_pages: 1,
            private: &[(SWA, 1)],
            accounted: 0,
        })
        .unwrap();
    assert!(e.d.lease(l).is_none());
    let (table, private) = {
        let v = e.d.lease(n).unwrap();
        (v.table(KV).unwrap().to_vec(), v.private().to_vec())
    };

    e.finish(t, false);
    assert_eq!(e.slot(dst), SlotState::Free);
    let v = e.d.lease(n).unwrap();
    assert_eq!(
        (v.table(KV).unwrap(), v.private()),
        (&table[..], &private[..])
    );
    assert_eq!(e.copies(q[0]), [(e.host, false)]);
    e.d.release(n).unwrap();
    e.check();
    assert_eq!(e.d.pool_stats(e.w).used, 0);
}

#[test]
fn failed_load_keeps_its_target_reserved_for_a_live_holder() {
    let mut e = Env::new();
    let p = keys(9, 1);
    e.write(&p);
    e.evict(e.w);
    let l = e.admit(&p, 1, 1);
    let v = e.d.lease(l).unwrap();
    let (t, dst) = (v.ticket().unwrap(), v.loads()[0].dst);
    e.finish(t, false);
    assert_eq!(e.copies(p[0]), [(e.host, false)]);
    assert_eq!(e.slot(dst), SlotState::Writing { pool: e.w });
    assert!(e.d.lease(l).unwrap().load_failed());
    assert_eq!(e.d.lease(l).unwrap().table(KV).unwrap()[0], dst);
    assert_eq!(e.d.pool_stats(e.w).used, 2);
    e.finish_unknown(t);
    e.d.release(l).unwrap();
    e.check();
    assert_eq!(e.slot(dst), SlotState::Free);
    assert_eq!(e.d.pool_stats(e.w).used, 0);
}

#[test]
fn shared_load_succeeds_with_either_release_order() {
    for release_first in [None, Some(0), Some(1)] {
        let mut e = Env::new();
        let p = keys(14, 1);
        e.write(&p);
        e.evict(e.w);
        let a = e.admit(&p, 1, 0);
        let b = e.admit(&p, 1, 0);
        let va = e.d.lease(a).unwrap();
        let vb = e.d.lease(b).unwrap();
        let t = va.ticket().unwrap();
        let [load] = va.loads() else {
            panic!("expected one load");
        };
        let dst = load.dst;
        assert_eq!(load.ticket, t);
        assert_eq!(vb.loads(), va.loads());
        assert_eq!(vb.ticket(), None);
        assert_eq!(vb.table(KV), va.table(KV));
        assert_eq!(e.d.pool_stats(e.w).used, 1);
        let mut holders = vec![a, b];
        if let Some(i) = release_first {
            e.d.release(holders.remove(i)).unwrap();
            assert_eq!(e.slot(dst), SlotState::Writing { pool: e.w });
        }
        e.finish(t, true);
        assert_eq!(e.workspace_copy(p[0]), dst);
        for l in holders {
            let v = e.d.lease(l).unwrap();
            assert_eq!(v.table(KV).unwrap(), [dst]);
            assert!(!v.load_failed());
            e.d.release(l).unwrap();
        }
        e.check();
    }
}

#[test]
fn cancelled_fill_detaches_waiters_but_pins_dma_until_late_receipt() {
    let mut e = Env::new();
    let p = keys(15, 2);
    e.write(&p);
    e.evict(e.w);
    let a = e.admit(&p, 2, 0);
    let b = e.admit(&p, 2, 0);
    let old = e.d.lease(a).unwrap().loads().to_vec();
    let ticket = old[0].ticket;
    e.d.invalidate_load(ticket).unwrap();
    e.d.invalidate_load(ticket).unwrap();
    e.check();
    for lease in [a, b] {
        assert!(e.d.lease(lease).unwrap().load_failed());
        e.d.release(lease).unwrap();
    }
    let retry = e.admit(&p, 2, 0);
    let next = e.d.lease(retry).unwrap().ticket().unwrap();
    assert_ne!(ticket, next);
    for load in &old {
        assert_eq!(e.slot(load.dst), SlotState::Writing { pool: e.w });
    }
    e.finish(next, true);
    assert!(e.d.region_in_use(e.hkv));
    assert!(e.d.region_in_use(e.wkv));
    assert!(!e.d.finish_checked(ticket, true).unwrap());
    assert_eq!(e.d.invalidate_load(ticket), Err(Error::UnknownTicket));
    assert!(!e.d.region_in_use(e.hkv));
    assert!(!e.d.region_in_use(e.wkv));
    for load in &old {
        assert_eq!(e.slot(load.dst), SlotState::Free);
    }
    assert!(!e.d.lease(retry).unwrap().load_failed());
    e.d.release(retry).unwrap();
    e.check();
}

#[test]
fn the_last_of_three_holders_releases_a_failed_target() {
    let mut e = Env::new();
    let p = keys(15, 1);
    e.write(&p);
    e.evict(e.w);
    let a = e.admit(&p, 1, 0);
    let b = e.admit(&p, 1, 0);
    let c = e.admit(&p, 1, 0);
    let load = e.d.lease(a).unwrap().loads()[0];
    let dst = load.dst;
    for l in [b, c] {
        let v = e.d.lease(l).unwrap();
        assert_eq!(v.loads(), &[load]);
        assert_eq!(v.ticket(), None);
    }
    assert_eq!(e.d.pool_stats(e.w).used, 1);
    e.finish(load.ticket, false);
    for l in [a, b, c] {
        assert!(e.d.lease(l).unwrap().load_failed());
    }
    let retry = e.admit(&p, 1, 0);
    let next = e.d.lease(retry).unwrap().loads()[0];
    assert_ne!(next.dst, dst);
    assert_ne!(next.ticket, load.ticket);
    e.finish(next.ticket, true);
    assert!(!e.d.lease(retry).unwrap().load_failed());
    for l in [b, a] {
        e.d.release(l).unwrap();
        assert_eq!(e.slot(dst), SlotState::Writing { pool: e.w });
        e.check();
    }
    e.d.release(c).unwrap();
    assert_eq!(e.slot(dst), SlotState::Free);
    e.d.release(retry).unwrap();
    e.check();
}

#[test]
fn shared_load_and_new_boundary_can_wait_on_different_tickets() {
    let mut e = Env::new();
    let p = keys(16, 2);
    let mut req = Admit {
        keys: &p,
        use_pages: 0,
        need: KindSet::new(),
        workspace: e.w,
        new_pages: 2,
        private: &[(SWA, 1)],
        accounted: 0,
    };
    let initial = e.d.admit(&req).unwrap();
    e.d.seal(initial, p[0], &[]).unwrap();
    let state = e.d.lease(initial).unwrap().private()[0];
    e.d.seal(initial, p[1], &[state]).unwrap();
    e.d.release(initial).unwrap();
    e.evict(e.w);

    let a = e.admit(&p, 1, 0);
    let shared = e.d.lease(a).unwrap().loads()[0];
    req.use_pages = 2;
    req.new_pages = 0;
    req.need = [SWA].into_iter().collect();
    req.private = &[];
    let b = e.d.admit(&req).unwrap();
    let c = e.d.admit(&req).unwrap();
    let vb = e.d.lease(b).unwrap();
    let vc = e.d.lease(c).unwrap();
    let tb = vb.ticket().unwrap();
    assert_eq!(vb.loads(), vc.loads());
    assert_eq!(vc.ticket(), None);
    assert_eq!(vb.loads()[0], shared);
    assert_eq!(vb.loads().iter().filter(|l| l.ticket == tb).count(), 2);
    assert_eq!(vb.boundary(), vc.boundary());
    e.finish(tb, true);
    assert_eq!(e.slot(shared.dst), SlotState::Writing { pool: e.w });
    e.finish(shared.ticket, true);
    for l in [a, b, c] {
        assert!(!e.d.lease(l).unwrap().load_failed());
        e.d.release(l).unwrap();
    }
    e.check();
}

#[test]
fn an_exhausted_admission_does_not_hold_or_start_a_fill() {
    let mut e = Env::new();
    let p = keys(17, 2);
    e.write(&p);
    e.evict(e.w);
    let a = e.admit(&p, 1, 0);
    let load = e.d.lease(a).unwrap().loads()[0];
    let before = e.state();
    let result = e.d.admit(&Admit {
        keys: &p,
        use_pages: 2,
        need: KindSet::new(),
        workspace: e.w,
        new_pages: CAP - 1,
        private: &[],
        accounted: 0,
    });
    assert!(matches!(result, Err(Error::Exhausted { .. })));
    assert_eq!(e.state(), before);
    e.check();
    e.finish(load.ticket, false);
    e.d.release(a).unwrap();
    assert_eq!(e.slot(load.dst), SlotState::Free);
    e.check();
}

#[test]
fn completion_after_the_target_region_fails() {
    let mut e = Env::new();
    let p = keys(10, 1);
    e.write(&p);
    let src = e.workspace_copy(p[0]);
    let (_, moves) = e.reclaim(e.w, 8);
    let (t, dst) = (moves[0].ticket, moves[0].dst);
    assert_eq!(dst.region(), e.hkv);
    assert_eq!(e.d.fail_region(e.hkv), Failed::default());
    e.check();
    assert_eq!(e.slot(dst), SlotState::Dead);

    // The source stays an ordinary copy in the workspace.
    e.finish(t, true);
    assert_eq!(e.copies(p[0]), [(e.w, false)]);
    assert_eq!(e.slot(dst), SlotState::Dead);
    assert_eq!(e.d.pool_stats(e.w).evacuating, 0);
    e.finish_unknown(t);

    // With no live KV region left in the host pool, eviction is blocked.
    let (r, moves) = e.reclaim(e.w, 8);
    assert!(moves.is_empty());
    assert_eq!(r.blocked, Some(e.host));
    assert_eq!(e.copies(p[0]), [(e.w, false)]);
    assert_eq!(
        e.slot(src),
        SlotState::Holds {
            page: p[0],
            pool: e.w,
            moving: false
        }
    );
}

#[test]
fn completion_after_the_source_region_fails() {
    let mut e = Env::new();
    let p = keys(11, 1);
    e.write(&p);
    let (_, moves) = e.reclaim(e.w, 8);
    let (t, dst) = (moves[0].ticket, moves[0].dst);
    let f = e.d.fail_region(e.wkv);
    assert_eq!((f.copies_lost, f.pages_removed, f.leases_broken), (1, 1, 0));
    e.check();
    assert!(e.d.replicas(p[0]).is_none());

    e.finish(t, true);
    assert_eq!(e.slot(dst), SlotState::Free);
    assert_eq!(e.d.pool_stats(e.host).used, 0);
    e.finish_unknown(t);
}

#[test]
fn load_after_its_target_region_fails() {
    let mut e = Env::new();
    let p = keys(12, 1);
    e.write(&p);
    e.evict(e.w);
    let l = e.admit(&p, 1, 1);
    let other = e.admit(&p, 1, 0);
    let v = e.d.lease(l).unwrap();
    let (t, dst) = (v.ticket().unwrap(), v.loads()[0].dst);
    let f = e.d.fail_region(e.wkv);
    assert_eq!((f.copies_lost, f.pages_removed, f.leases_broken), (0, 0, 2));
    e.check();
    for holder in [l, other] {
        let v = e.d.lease(holder).unwrap();
        assert!(v.broken());
        assert!(v.load_failed());
    }

    e.d.release(l).unwrap();
    e.finish(t, true);
    assert_eq!(e.slot(dst), SlotState::Dead);
    assert_eq!(e.copies(p[0]), [(e.host, false)]);
    assert_eq!(e.d.seal(other, keys(13, 1)[0], &[]), Err(Error::Broken));
    e.d.release(other).unwrap();
    e.check();
    e.finish_unknown(t);
}

#[test]
fn batched_completions_apply_in_order() {
    let mut e = Env::new();
    let (a, b) = (keys(1, 2), keys(2, 2));
    e.write(&a);
    e.write(&b);
    let (_, moves) = e.reclaim(e.w, 8);
    let ts = tickets(&moves);
    let mut out = Vec::new();
    e.d.apply(
        &[
            Event::Finish {
                ticket: ts[1],
                ok: true,
            },
            Event::Finish {
                ticket: ts[0],
                ok: false,
            },
            Event::Finish {
                ticket: ts[1],
                ok: true,
            },
        ],
        &mut out,
    );
    e.check();
    assert_eq!(out, [Ok(()), Ok(()), Err(Error::UnknownTicket)]);
    for &k in &a {
        assert_eq!(e.copies(k), [(e.w, false)]);
    }
    for &k in &b {
        assert_eq!(e.copies(k), [(e.host, false)]);
    }
}

#[cfg(feature = "serde")]
#[test]
fn migration_finishes_shared_load_and_retains_pin_and_ticket_generations() {
    let mut e = Env::new();
    let p = keys(99, 4);
    e.write(&p);
    e.evict(e.w);
    let a = e.admit(&p, 4, 1);
    let b = e.admit(&p, 4, 0);
    let pin = e.d.pin_prefix(&p, 2).unwrap();
    let ticket = e.d.lease(a).unwrap().ticket().unwrap();
    e.d.close_load_to_joiners(ticket).unwrap();
    let before = e.state();
    let now = std::time::Instant::now();
    let image = e.d.migration_export(now).unwrap();
    let mut target = Directory::new(&[Coverage::EveryPage, Coverage::Boundary]);
    target.migration_import(&image, now).unwrap();
    assert_eq!(target.migration_export(now).unwrap(), image);
    e.d = target;
    assert_eq!(before, e.state());
    assert_eq!(e.d.migration_pool_class(e.w), Some(PoolClass::Workspace));
    assert!(e.d.migration_has_pin(pin));
    assert!(e.d.migration_has_ticket(ticket));
    assert_eq!(e.d.lease(a).unwrap().loads(), e.d.lease(b).unwrap().loads());
    e.d.release(a).unwrap();
    e.finish(ticket, true);
    e.finish_unknown(ticket);
    assert!(!e.d.lease(b).unwrap().load_failed());
    e.d.release(b).unwrap();
    e.d.unpin_prefix(pin).unwrap();
    assert!(!e.d.migration_has_pin(pin));
    assert!(!e.d.migration_has_ticket(ticket));
    let new_pin = e.d.pin_prefix(&p, 2).unwrap();
    assert_ne!(new_pin, pin);
    e.d.unpin_prefix(new_pin).unwrap();
    e.check();
}

#[cfg(feature = "serde")]
#[test]
fn migration_keeps_retired_pools_and_broken_handles_until_release() {
    let mut e = Env::new();
    let p = keys(103, 2);
    e.write(&p);
    let pin = e.d.pin_prefix(&p, 2).unwrap();
    let lease = e.admit(&p, 2, 0);
    e.d.fail_region(e.wkv);
    e.d.fail_region(e.regions[0].0);
    let now = std::time::Instant::now();
    let bytes = e.d.migration_export(now).unwrap();
    let mut target = Directory::new(&[Coverage::EveryPage, Coverage::Boundary]);
    target.migration_import(&bytes, now).unwrap();
    assert_eq!(target.migration_export(now).unwrap(), bytes);
    assert_eq!(target.pool_stats(e.disk).quota, 0);
    assert_eq!(target.available(e.w, KV), 0);
    assert!(target.lease(lease).unwrap().broken());
    assert!(target.migration_has_pin(pin));
    target.release(lease).unwrap();
    target.unpin_prefix(pin).unwrap();
    target.check_invariants().unwrap();
}
