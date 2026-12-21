//! Model-based random test of the directory (design §13).
//!
//! Random sequences of queries, admissions, seals, growth, private
//! allocations, releases, reclaims, completions, batches, restores and region failures
//! run against a reference that keeps every page with its previous key and
//! the full slot table. After every step the directory must pass
//! `check_invariants`, agree with the reference slot for slot, and answer
//! `query` and `locate` the way a linear scan of the reference does.
//!
//! Seals, releases, completions, region failures and allocations that fit
//! without reclaiming are predicted exactly. Which nodes an eviction picks
//! depends on the LRU order, so for reclaims (and allocations that had to
//! reclaim) the reference observes the result and checks that every change is
//! legal: only unpinned copies in the pools concerned are dropped, relabeled
//! or moved, dropped copies leave a persistent copy behind, unregistered pages
//! take their descendants with them.
//!
//! `KEEL_PAGES_SEED` runs a single seed, `KEEL_PAGES_STEPS` sets the number of
//! steps per run.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;

use keel_pages::{
    Admit, Coverage, Directory, Error, Event, Failed, Hit, KindId, KindSet, LeaseId, Locations,
    Move, PageKey, PoolClass, PoolId, PoolSpec, Reclaim, RegionId, RestoreReport, Restored, Salt,
    SlotId, SlotState, Ticket,
};

// ---------------------------------------------------------------------------
// Randomness and keys

#[derive(Clone)]
struct Rng(u64);

impl Rng {
    /// splitmix64.
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `0..n`; 0 when `n` is 0.
    fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next() % n as u64) as usize
        }
    }

    /// Uniform in `lo..=hi`.
    fn between(&mut self, lo: u32, hi: u32) -> u32 {
        lo + self.below((hi - lo + 1) as usize) as u32
    }

    fn chance(&mut self, p: f64) -> bool {
        ((self.next() >> 11) as f64) < p * (1u64 << 53) as f64
    }

    fn pick<T: Copy>(&mut self, v: &[T]) -> Option<T> {
        (!v.is_empty()).then(|| v[self.below(v.len())])
    }
}

const SALT: Salt = Salt(0x6b65_656c);

/// Pages hold one token from a small alphabet, so independent requests often
/// produce the same keys: deduplication, shared prefixes and forks at every
/// depth.
const SYMBOLS: usize = 3;

fn key_after(prev: Option<PageKey>, sym: u32) -> PageKey {
    match prev {
        None => PageKey::first(SALT, &[sym], None),
        Some(p) => p.next(&[sym], None),
    }
}

// ---------------------------------------------------------------------------
// Configurations

#[derive(Clone, Debug)]
struct RegionCfg {
    kind: KindId,
    cap: u32,
}

#[derive(Clone, Debug)]
struct PoolCfg {
    class: PoolClass,
    next: Option<PoolId>,
    quotas: Vec<(RegionId, u32)>,
}

#[derive(Clone, Debug)]
struct Config {
    kinds: Vec<Coverage>,
    regions: Vec<RegionCfg>,
    pools: Vec<PoolCfg>,
    workspaces: Vec<PoolId>,
}

impl Config {
    fn directory(&self) -> Directory {
        let mut dir = Directory::new(&self.kinds);
        for r in &self.regions {
            dir.add_region(r.kind, r.cap).unwrap();
        }
        for p in &self.pools {
            dir.add_pool(&PoolSpec {
                class: p.class,
                quotas: &p.quotas,
                next: p.next,
            })
            .unwrap();
        }
        dir
    }
}

struct Setup {
    dir: Directory,
    cfg: Config,
}

impl Setup {
    fn new(kinds: &[Coverage]) -> Setup {
        Setup {
            dir: Directory::new(kinds),
            cfg: Config {
                kinds: kinds.to_vec(),
                regions: Vec::new(),
                pools: Vec::new(),
                workspaces: Vec::new(),
            },
        }
    }

    fn region(&mut self, kind: u16, cap: u32) -> RegionId {
        let id = self.dir.add_region(KindId(kind), cap).unwrap();
        assert_eq!(id.0 as usize, self.cfg.regions.len());
        self.cfg.regions.push(RegionCfg {
            kind: KindId(kind),
            cap,
        });
        id
    }

    fn pool(
        &mut self,
        class: PoolClass,
        quotas: &[(RegionId, u32)],
        next: Option<PoolId>,
    ) -> PoolId {
        let id = self
            .dir
            .add_pool(&PoolSpec {
                class,
                quotas,
                next,
            })
            .unwrap();
        assert_eq!(id.0 as usize, self.cfg.pools.len());
        self.cfg.pools.push(PoolCfg {
            class,
            next,
            quotas: quotas.to_vec(),
        });
        if class == PoolClass::Workspace {
            self.cfg.workspaces.push(id);
        }
        id
    }
}

const KV: u16 = 0;
const STATE: u16 = 1;
const INDEX: u16 = 2;

/// Two replicas' workspaces → host copy → host shared → storage. Host 7's
/// regions are split between its host copy and the shared pool, so moving
/// between the two only relabels; host 9 only serves the shared pool, so
/// moves there copy. Storage has no `STATE` region: boundary components are
/// dropped on the way down.
fn chained() -> Setup {
    let mut s = Setup::new(&[Coverage::EveryPage, Coverage::Boundary, Coverage::EveryPage]);
    let st = [s.region(KV, 40), s.region(INDEX, 40)];
    let storage = s.pool(PoolClass::Persistent, &[(st[0], 40), (st[1], 40)], None);
    let h7 = [s.region(KV, 24), s.region(STATE, 8), s.region(INDEX, 24)];
    let h9 = [s.region(KV, 10), s.region(STATE, 4), s.region(INDEX, 10)];
    let shared = s.pool(
        PoolClass::Persistent,
        &[
            (h7[0], 12),
            (h7[2], 12),
            (h9[0], 10),
            (h9[1], 4),
            (h9[2], 10),
        ],
        Some(storage),
    );
    let copy = s.pool(
        PoolClass::Persistent,
        &[(h7[0], 12), (h7[1], 8), (h7[2], 12)],
        Some(shared),
    );
    for (kv, state) in [(22, 8), (18, 6)] {
        let r = [
            s.region(KV, kv),
            s.region(STATE, state),
            s.region(INDEX, kv),
        ];
        s.pool(
            PoolClass::Workspace,
            &[(r[0], kv), (r[1], state), (r[2], kv)],
            Some(copy),
        );
    }
    s
}

/// Two workspaces that are last pools themselves: eviction unregisters.
fn flat() -> Setup {
    let mut s = Setup::new(&[Coverage::EveryPage, Coverage::Boundary]);
    for (kv, state) in [(16, 5), (12, 4)] {
        let r = [s.region(KV, kv), s.region(STATE, state)];
        s.pool(PoolClass::Workspace, &[(r[0], kv), (r[1], state)], None);
    }
    s
}

// ---------------------------------------------------------------------------
// Snapshots

#[derive(Clone, Debug, PartialEq)]
struct PageRec {
    prev: Option<PageKey>,
    depth: u32,
    slots: BTreeSet<SlotId>,
}

/// Every registered page and the state of every slot.
#[derive(Clone, Debug, PartialEq, Default)]
struct Snap {
    pages: BTreeMap<PageKey, PageRec>,
    slots: BTreeMap<SlotId, SlotState>,
}

impl Snap {
    /// Reads the directory's state through its public views and checks that
    /// the slot table and the pages' slot lists are inverse to each other.
    fn take(dir: &Directory, cfg: &Config) -> Snap {
        let mut snap = Snap::default();
        for v in dir.pages() {
            let count = v.slots.len();
            let slots: BTreeSet<SlotId> = v.slots.collect();
            assert_eq!(slots.len(), count, "page {:?} lists a slot twice", v.key);
            let rec = PageRec {
                prev: v.prev,
                depth: v.depth,
                slots,
            };
            assert!(
                snap.pages.insert(v.key, rec).is_none(),
                "page {:?} listed twice",
                v.key
            );
        }
        for (r, rc) in cfg.regions.iter().enumerate() {
            let r = RegionId(r as u32);
            for i in 0..rc.cap {
                let s = SlotId::new(r, i);
                snap.slots
                    .insert(s, dir.slot_state(s).expect("slot exists"));
            }
            assert_eq!(dir.slot_state(SlotId::new(r, rc.cap)), None);
        }
        for (key, p) in &snap.pages {
            for s in &p.slots {
                match snap.slots.get(s) {
                    Some(SlotState::Holds { page, .. }) if page == key => {}
                    other => panic!("page {key:?} lists {s:?}, which is {other:?}"),
                }
            }
            let replicas: BTreeSet<SlotId> = dir
                .replicas(*key)
                .expect("listed page is registered")
                .collect();
            assert_eq!(replicas, p.slots, "replicas of {key:?}");
        }
        for (s, st) in &snap.slots {
            if let SlotState::Holds { page, .. } = st {
                assert!(
                    snap.pages.get(page).is_some_and(|p| p.slots.contains(s)),
                    "{s:?} holds {page:?}, which does not list it"
                );
            }
        }
        assert_eq!(dir.page_count(), snap.pages.len());
        snap
    }
}

fn diff(want: &Snap, got: &Snap) -> String {
    let mut out = String::new();
    let mut n = 0;
    let keys: BTreeSet<_> = want.pages.keys().chain(got.pages.keys()).collect();
    for k in keys {
        let (a, b) = (want.pages.get(k), got.pages.get(k));
        if a != b && n < 20 {
            let _ = writeln!(out, "  page {k:?}: want {a:?}, got {b:?}");
            n += 1;
        }
    }
    for (s, a) in &want.slots {
        let b = got.slots.get(s);
        if Some(a) != b && n < 40 {
            let _ = writeln!(out, "  {s:?}: want {a:?}, got {b:?}");
            n += 1;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Reference model

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Owner {
    Lease(usize),
    Ticket(usize),
    Fill(usize),
}

#[derive(Clone, Debug)]
struct MLease {
    id: LeaseId,
    w: PoolId,
    live: bool,
    broken: bool,
    /// Pages admitted from the cache.
    admitted: usize,
    /// Keys of the pages on the path: admitted, then sealed.
    path: Vec<PageKey>,
    /// The keys the lease was admitted with: a natural continuation.
    prompt: Vec<PageKey>,
    /// One page table per `EveryPage` kind, in kind order.
    tables: Vec<Vec<SlotId>>,
    boundary: Vec<(KindId, SlotId)>,
    private: Vec<SlotId>,
    sealed_boundary: Vec<SlotId>,
    ticket: Option<usize>,
    fills: Vec<usize>,
}

#[derive(Clone, Copy, Debug)]
enum TicketKind {
    Load,
    Move { from: PoolId, to: PoolId },
}

#[derive(Clone, Copy, Debug)]
struct MItem {
    key: PageKey,
    kind: KindId,
    src: Option<SlotId>,
    dst: SlotId,
}

#[derive(Clone, Debug)]
struct MTicket {
    id: Ticket,
    kind: TicketKind,
    items: Vec<MItem>,
    sources: Vec<SlotId>,
    fills: Vec<usize>,
    done: bool,
}

type FillKey = (PageKey, KindId, PoolId);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FillState {
    Loading,
    Done,
    Failed,
}

#[derive(Clone, Debug)]
struct MFill {
    key: FillKey,
    dst: SlotId,
    ticket: usize,
    holders: BTreeSet<usize>,
    state: FillState,
}

#[derive(Clone, Debug)]
enum MEvent {
    Seal {
        lease: usize,
        key: PageKey,
        extra: Vec<SlotId>,
    },
    Finish {
        ticket: usize,
        ok: bool,
    },
    Release {
        lease: usize,
    },
}

/// What an eviction-like step may have changed, for [`Model::check_change`].
struct Change<'a> {
    /// Pools whose copies may be dropped or relabeled.
    scope: &'a [PoolId],
    /// Pages that must keep every copy where it is.
    protected: &'a HashSet<PageKey>,
    /// Pool the moves come from.
    source: Option<PoolId>,
    moves: &'a [Move],
    /// Slots the operation allocated after reclaiming; judged as free.
    allocated: &'a HashSet<SlotId>,
    may_delete: bool,
}

#[derive(Clone)]
struct Model {
    cfg: Config,
    /// The state the directory must be in.
    exp: Snap,
    leases: Vec<MLease>,
    live: BTreeSet<usize>,
    tickets: Vec<MTicket>,
    pending: BTreeSet<usize>,
    /// Owner of every slot being written.
    owner: BTreeMap<SlotId, Owner>,
    borrowed: BTreeSet<SlotId>,
    /// Ticket moving each copy that is moving out.
    evac: BTreeMap<SlotId, usize>,
    fills: BTreeMap<usize, MFill>,
    loading: HashMap<FillKey, usize>,
    next_fill: usize,
    failed: BTreeSet<RegionId>,
}

impl Model {
    fn new(cfg: Config, dir: &Directory) -> Model {
        let exp = Snap::take(dir, &cfg);
        Model {
            cfg,
            exp,
            leases: Vec::new(),
            live: BTreeSet::new(),
            tickets: Vec::new(),
            pending: BTreeSet::new(),
            owner: BTreeMap::new(),
            borrowed: BTreeSet::new(),
            evac: BTreeMap::new(),
            fills: BTreeMap::new(),
            loading: HashMap::new(),
            next_fill: 0,
            failed: BTreeSet::new(),
        }
    }

    fn kind(&self, s: SlotId) -> KindId {
        self.cfg.regions[s.region().0 as usize].kind
    }

    fn coverage(&self, k: KindId) -> Coverage {
        self.cfg.kinds[usize::from(k.0)]
    }

    fn kinds(&self) -> Vec<KindId> {
        (0..self.cfg.kinds.len())
            .map(|k| KindId(k as u16))
            .collect()
    }

    fn every(&self) -> Vec<KindId> {
        self.kinds()
            .into_iter()
            .filter(|&k| self.coverage(k) == Coverage::EveryPage)
            .collect()
    }

    fn mask(&self, c: Coverage) -> u64 {
        self.kinds()
            .into_iter()
            .filter(|&k| self.coverage(k) == c)
            .fold(0, |m, k| m | 1 << k.0)
    }

    fn pool(&self, p: PoolId) -> &PoolCfg {
        &self.cfg.pools[p.0 as usize]
    }

    fn chain(&self, p: PoolId) -> Vec<PoolId> {
        let mut v = vec![p];
        while let Some(n) = self.pool(*v.last().unwrap()).next {
            v.push(n);
        }
        v
    }

    fn last(&self, p: PoolId) -> bool {
        self.pool(p).next.is_none()
    }

    fn in_pool(&self, pool: PoolId, s: SlotId) -> bool {
        self.pool(pool).quotas.iter().any(|&(r, _)| r == s.region())
    }

    fn page_kinds(&self, snap: &Snap, key: &PageKey) -> u64 {
        snap.pages.get(key).map_or(0, |p| {
            p.slots.iter().fold(0, |m, &s| m | 1 << self.kind(s).0)
        })
    }

    /// Slots of a region counted by a pool: allocated, and moving out.
    fn used(&self, snap: &Snap, pool: PoolId, region: RegionId) -> (u32, u32) {
        let (mut used, mut moving) = (0, 0);
        for st in snap
            .slots
            .range(SlotId::new(region, 0)..=SlotId::new(region, u32::MAX))
            .map(|(_, st)| *st)
        {
            match st {
                SlotState::Writing { pool: p } if p == pool => used += 1,
                SlotState::Holds {
                    pool: p, moving: m, ..
                } if p == pool => {
                    used += 1;
                    moving += u32::from(m);
                }
                _ => {}
            }
        }
        (used, moving)
    }

    fn live_quotas(&self, pool: PoolId, kind: KindId) -> Vec<(RegionId, u32)> {
        self.pool(pool)
            .quotas
            .iter()
            .copied()
            .filter(|(r, _)| {
                self.cfg.regions[r.0 as usize].kind == kind && !self.failed.contains(r)
            })
            .collect()
    }

    fn avail(&self, snap: &Snap, pool: PoolId, kind: KindId) -> u32 {
        self.live_quotas(pool, kind)
            .into_iter()
            .map(|(r, q)| q - self.used(snap, pool, r).0)
            .sum()
    }

    fn free_or_pending(&self, snap: &Snap, pool: PoolId, kind: KindId) -> u32 {
        self.live_quotas(pool, kind)
            .into_iter()
            .map(|(r, q)| {
                let (u, m) = self.used(snap, pool, r);
                q - u + m
            })
            .sum()
    }

    /// Whether the page has a copy of `kind` in `pool`, moving or not.
    fn has_copy_in(&self, snap: &Snap, key: &PageKey, kind: KindId, pool: PoolId) -> bool {
        snap.pages[key].slots.iter().any(|&s| {
            self.kind(s) == kind
                && matches!(snap.slots[&s], SlotState::Holds { pool: p, .. } if p == pool)
        })
    }

    /// The page and all its ancestors, first page first.
    fn chain_of(&self, snap: &Snap, key: PageKey) -> Vec<PageKey> {
        let mut v = Vec::new();
        let mut k = Some(key);
        while let Some(x) = k {
            v.push(x);
            k = snap.pages[&x].prev;
        }
        v.reverse();
        v
    }

    fn active(&self) -> impl Iterator<Item = &MLease> + '_ {
        self.live
            .iter()
            .map(|&i| &self.leases[i])
            .filter(|l| !l.broken)
    }

    /// Pages on the path of a lease that can still seal: their nodes are
    /// pinned.
    fn pinned(&self) -> HashSet<PageKey> {
        self.active().flat_map(|l| l.path.iter().copied()).collect()
    }

    /// Derive the exact set of physical readers independently from live
    /// lease tables and submitted DMA snapshots.
    fn readers(&self) -> HashSet<SlotId> {
        let mut refs = HashSet::new();
        for &li in &self.live {
            let l = &self.leases[li];
            for t in &l.tables {
                refs.extend(t[..l.path.len()].iter().copied());
            }
            refs.extend(l.boundary.iter().map(|&(_, s)| s));
            refs.extend(l.sealed_boundary.iter().copied());
        }
        for &ti in &self.pending {
            let t = &self.tickets[ti];
            refs.extend(t.sources.iter().copied());
            refs.extend(t.items.iter().filter_map(|it| it.src));
        }
        refs
    }

    fn retire(&mut self) {
        let refs = self.readers();
        for s in self.borrowed.clone() {
            if !refs.contains(&s) {
                self.free(s);
            }
        }
        for (s, st) in &mut self.exp.slots {
            if matches!(st, SlotState::Writing { .. })
                && !self.owner.contains_key(s)
                && !refs.contains(s)
            {
                *st = SlotState::Free;
            }
        }
    }

    fn hit(&self, keys: &[PageKey], need: KindSet) -> Hit {
        let deepest = keys
            .iter()
            .take_while(|k| self.exp.pages.contains_key(k))
            .count();
        let want = need.bits() & self.mask(Coverage::Boundary);
        let mut usable = deepest;
        while usable > 0 && self.page_kinds(&self.exp, &keys[usable - 1]) & want != want {
            usable -= 1;
        }
        Hit {
            deepest: deepest as u32,
            usable: usable as u32,
        }
    }

    /// Takes over an observed state and forgets moves whose source is gone.
    fn adopt(&mut self, post: Snap) {
        self.borrowed
            .retain(|s| matches!(post.slots[s], SlotState::Holds { .. }));
        self.evac
            .retain(|s, _| matches!(post.slots[s], SlotState::Holds { moving: true, .. }));
        self.exp = post;
    }

    fn set(&mut self, s: SlotId, st: SlotState) {
        self.exp.slots.insert(s, st);
    }

    fn attach(&mut self, key: PageKey, s: SlotId, pool: PoolId) {
        let kind = self.kind(s);
        for &old in &self.exp.pages[&key].slots {
            if self.kind(old) == kind && old != s {
                self.borrowed.insert(old);
            }
        }
        self.exp.pages.get_mut(&key).unwrap().slots.insert(s);
        self.set(
            s,
            SlotState::Holds {
                page: key,
                pool,
                moving: false,
            },
        );
    }

    fn free(&mut self, s: SlotId) {
        self.borrowed.remove(&s);
        if let SlotState::Holds { page, .. } = self.exp.slots[&s] {
            self.exp.pages.get_mut(&page).unwrap().slots.remove(&s);
        }
        self.set(s, SlotState::Free);
    }

    /// Checks that `post` follows from `pre` by evictions within `c`.
    fn check_change(&self, pre: &Snap, post: &Snap, c: &Change<'_>) -> Result<(), String> {
        let every = self.mask(Coverage::EveryPage);
        let readers = self.readers();
        for (key, rec) in &post.pages {
            let old = pre
                .pages
                .get(key)
                .ok_or_else(|| format!("page {key:?} appeared"))?;
            if (old.prev, old.depth) != (rec.prev, rec.depth) {
                return Err(format!("page {key:?} changed its place"));
            }
            if let Some(prev) = rec.prev
                && !post.pages.contains_key(&prev)
            {
                return Err(format!("page {key:?} lost its prefix {prev:?}"));
            }
            if self.page_kinds(post, key) & every != every {
                return Err(format!("page {key:?} lost an EveryPage kind"));
            }
        }
        for key in pre.pages.keys() {
            if !post.pages.contains_key(key) {
                if !c.may_delete {
                    return Err(format!("page {key:?} unregistered"));
                }
                if c.protected.contains(key) {
                    return Err(format!("pinned page {key:?} unregistered"));
                }
                if pre.pages[key].slots.iter().any(|s| readers.contains(s)) {
                    return Err(format!("page {key:?} unregistered with active readers"));
                }
            }
        }
        let mut srcs = HashSet::new();
        let mut dsts = HashSet::new();
        for mv in c.moves {
            let from = c.source.ok_or("moves without a source pool")?;
            let to = self.pool(from).next.ok_or("moves out of a last pool")?;
            if !srcs.insert(mv.src) || !dsts.insert(mv.dst) {
                return Err(format!("{mv:?} repeats a slot"));
            }
            if self.kind(mv.src) != self.kind(mv.dst) || mv.src.region() == mv.dst.region() {
                return Err(format!("{mv:?} changes kind or stays in its region"));
            }
            let SlotState::Holds {
                page,
                pool,
                moving: false,
            } = pre.slots[&mv.src]
            else {
                return Err(format!("{mv:?}: source was {:?}", pre.slots[&mv.src]));
            };
            if pool != from || c.protected.contains(&page) {
                return Err(format!("{mv:?}: source in {pool:?} of page {page:?}"));
            }
            let still = post.slots[&mv.src]
                == SlotState::Holds {
                    page,
                    pool,
                    moving: true,
                };
            let gone = post.slots[&mv.src] == SlotState::Writing { pool }
                && !post.pages.contains_key(&page);
            if !still && !gone {
                return Err(format!("{mv:?}: source became {:?}", post.slots[&mv.src]));
            }
            if post.slots[&mv.dst] != (SlotState::Writing { pool: to }) {
                return Err(format!("{mv:?}: target is {:?}", post.slots[&mv.dst]));
            }
            if !self.in_pool(to, mv.dst) {
                return Err(format!("{mv:?}: target outside {to:?}"));
            }
        }
        for (s, &before) in &pre.slots {
            if srcs.contains(s) {
                continue;
            }
            let after = if c.allocated.contains(s) || dsts.contains(s) {
                SlotState::Free
            } else {
                post.slots[s]
            };
            if before == after {
                continue;
            }
            let bad = || format!("{s:?}: {before:?} became {after:?}");
            match (before, after) {
                (SlotState::Holds { page, pool, .. }, SlotState::Writing { pool: p })
                    if pool == p
                        && readers.contains(s)
                        && (!post.pages.contains_key(&page)
                            || (self.coverage(self.kind(*s)) == Coverage::Boundary
                                && c.scope.contains(&pool)
                                && !c.protected.contains(&page))) => {}
                (SlotState::Holds { page, pool, moving }, SlotState::Free) => {
                    if readers.contains(s) {
                        return Err(format!("{s:?} still in use"));
                    }
                    if !post.pages.contains_key(&page) {
                        continue;
                    }
                    if moving || c.protected.contains(&page) || !c.scope.contains(&pool) {
                        return Err(format!("{} (dropped)", bad()));
                    }
                    let k = self.kind(*s);
                    let kept = post.pages[&page].slots.iter().any(|&o| {
                        self.kind(o) == k
                            && matches!(post.slots[&o], SlotState::Holds { pool: p, .. }
                                if self.pool(p).class == PoolClass::Persistent)
                    });
                    if self.coverage(k) == Coverage::EveryPage && !kept {
                        return Err(format!("{} without a persistent copy left", bad()));
                    }
                }
                (
                    SlotState::Holds {
                        page,
                        pool,
                        moving: false,
                    },
                    SlotState::Holds {
                        page: p2,
                        pool: q,
                        moving: false,
                    },
                ) if p2 == page && q != pool => {
                    if c.protected.contains(&page)
                        || !c.scope.contains(&pool)
                        || self.pool(pool).next != Some(q)
                    {
                        return Err(format!("{} (relabeled)", bad()));
                    }
                }
                _ => return Err(bad()),
            }
        }
        Ok(())
    }

    // ---- deterministic events ----

    fn predict(&mut self, ev: &MEvent) -> Result<(), Error> {
        match ev {
            MEvent::Seal { lease, key, extra } => self.predict_seal(*lease, *key, extra),
            MEvent::Finish { ticket, ok } => self.predict_finish(*ticket, *ok),
            MEvent::Release { lease } => self.predict_release(*lease),
        }?;
        self.retire();
        Ok(())
    }

    fn predict_seal(&mut self, li: usize, key: PageKey, extra: &[SlotId]) -> Result<(), Error> {
        let l = &self.leases[li];
        if !l.live {
            return Err(Error::UnknownLease);
        }
        if l.broken {
            return Err(Error::Broken);
        }
        let h = l.path.len();
        if l.tables.iter().any(|t| t.len() <= h) {
            return Err(Error::NoEntry);
        }
        for (i, s) in extra.iter().enumerate() {
            if !l.private.contains(s)
                || extra[..i].contains(s)
                || self.coverage(self.kind(*s)) != Coverage::Boundary
            {
                return Err(Error::NotPrivate);
            }
        }
        let cur = l.path.last().copied();
        if let Some(p) = self.exp.pages.get(&key)
            && p.prev != cur
        {
            return Err(Error::ChainMismatch);
        }
        let w = l.w;
        let slots: Vec<SlotId> = l
            .tables
            .iter()
            .map(|t| t[h])
            .chain(extra.iter().copied())
            .collect();
        self.exp.pages.entry(key).or_insert(PageRec {
            prev: cur,
            depth: h as u32 + 1,
            slots: BTreeSet::new(),
        });
        for s in slots {
            assert_eq!(
                self.owner.remove(&s),
                Some(Owner::Lease(li)),
                "model: {s:?} sealed"
            );
            self.attach(key, s, w);
        }
        let l = &mut self.leases[li];
        l.private.retain(|s| !extra.contains(s));
        l.sealed_boundary.extend_from_slice(extra);
        l.path.push(key);
        Ok(())
    }

    fn predict_release(&mut self, li: usize) -> Result<(), Error> {
        if !self.leases[li].live {
            return Err(Error::UnknownLease);
        }
        let owned: Vec<SlotId> = self
            .owner
            .iter()
            .filter(|(_, o)| **o == Owner::Lease(li))
            .map(|(s, _)| *s)
            .collect();
        for s in owned {
            self.owner.remove(&s);
            self.set(s, SlotState::Free);
        }
        for id in std::mem::take(&mut self.leases[li].fills) {
            assert!(self.fills.get_mut(&id).unwrap().holders.remove(&li));
            self.collect_fill(id);
        }
        self.leases[li].live = false;
        self.live.remove(&li);
        Ok(())
    }

    fn collect_fill(&mut self, id: usize) {
        let f = &self.fills[&id];
        if !f.holders.is_empty() || !self.tickets[f.ticket].done {
            return;
        }
        if self.owner.get(&f.dst) == Some(&Owner::Fill(id)) {
            let dst = f.dst;
            self.owner.remove(&dst);
            self.set(dst, SlotState::Free);
        }
        self.fills.remove(&id);
    }

    fn predict_finish(&mut self, ti: usize, ok: bool) -> Result<(), Error> {
        if self.tickets[ti].done {
            return Err(Error::UnknownTicket);
        }
        self.tickets[ti].done = true;
        self.pending.remove(&ti);
        let t = self.tickets[ti].clone();
        match t.kind {
            TicketKind::Load => {
                for &id in &t.fills {
                    let f = self.fills.get_mut(&id).unwrap();
                    if f.state == FillState::Loading {
                        let (key, _, w) = f.key;
                        let dst = f.dst;
                        assert_eq!(self.loading.remove(&f.key), Some(id));
                        assert_eq!(self.owner.get(&dst), Some(&Owner::Fill(id)));
                        if ok && self.exp.pages.contains_key(&key) {
                            f.state = FillState::Done;
                            self.owner.remove(&dst);
                            self.attach(key, dst, w);
                        } else {
                            f.state = FillState::Failed;
                        }
                    }
                    self.collect_fill(id);
                }
            }
            TicketKind::Move { from, to } => {
                for it in &t.items {
                    let src = it.src.expect("moves have a source");
                    let dst_mine = self.owner.get(&it.dst) == Some(&Owner::Ticket(ti));
                    let src_mine = self.evac.get(&src) == Some(&ti);
                    if src_mine {
                        assert_eq!(
                            self.exp.slots[&src],
                            SlotState::Holds {
                                page: it.key,
                                pool: from,
                                moving: true
                            },
                            "model: moving source"
                        );
                        self.evac.remove(&src);
                    }
                    if dst_mine {
                        self.owner.remove(&it.dst);
                    }
                    if !(ok && dst_mine && src_mine) {
                        if dst_mine {
                            self.set(it.dst, SlotState::Free);
                        }
                        if src_mine {
                            self.set(
                                src,
                                SlotState::Holds {
                                    page: it.key,
                                    pool: from,
                                    moving: false,
                                },
                            );
                        }
                        continue;
                    }
                    self.set(
                        src,
                        SlotState::Holds {
                            page: it.key,
                            pool: from,
                            moving: false,
                        },
                    );
                    assert_eq!(self.kind(src), it.kind);
                    if self.borrowed.contains(&src) {
                        self.set(it.dst, SlotState::Free);
                    } else {
                        self.attach(it.key, it.dst, to);
                    }
                }
            }
        }
        Ok(())
    }

    fn predict_fail(&mut self, r: RegionId) -> Failed {
        let mut out = Failed::default();
        if !self.failed.insert(r) {
            return out;
        }
        let slots: Vec<SlotId> = self
            .exp
            .slots
            .range(SlotId::new(r, 0)..=SlotId::new(r, u32::MAX))
            .map(|(s, _)| *s)
            .collect();
        for s in slots {
            if let SlotState::Holds { page, .. } = self.exp.slots[&s] {
                if !self.borrowed.contains(&s)
                    && let Some(other) = self.exp.pages[&page]
                        .slots
                        .iter()
                        .copied()
                        .find(|&o| o != s && self.kind(o) == self.kind(s))
                {
                    self.borrowed.remove(&other);
                }
                self.free(s);
                out.copies_lost += 1;
            }
            self.set(s, SlotState::Dead);
            if let Some(Owner::Fill(id)) = self.owner.remove(&s) {
                let f = self.fills.get_mut(&id).unwrap();
                if f.state == FillState::Loading {
                    assert_eq!(self.loading.remove(&f.key), Some(id));
                    f.state = FillState::Failed;
                }
            }
            self.evac.remove(&s);
        }
        let every = self.mask(Coverage::EveryPage);
        let lost: HashSet<PageKey> = self
            .exp
            .pages
            .keys()
            .copied()
            .filter(|k| self.page_kinds(&self.exp, k) & every != every)
            .collect();
        let removed: Vec<PageKey> = self
            .exp
            .pages
            .keys()
            .copied()
            .filter(|&k| self.chain_of(&self.exp, k).iter().any(|a| lost.contains(a)))
            .collect();
        let removed_set: HashSet<PageKey> = removed.iter().copied().collect();
        let live: Vec<usize> = self.live.iter().copied().collect();
        for li in live {
            let l = &self.leases[li];
            if l.broken {
                continue;
            }
            let uses = l
                .tables
                .iter()
                .flatten()
                .chain(&l.private)
                .chain(l.boundary.iter().map(|(_, s)| s))
                .any(|s| s.region() == r);
            let through = l.path.iter().any(|k| removed_set.contains(k));
            if uses || through {
                self.leases[li].broken = true;
                out.leases_broken += 1;
            }
        }
        let refs = self.readers();
        for k in removed {
            let rec = self.exp.pages.remove(&k).unwrap();
            for s in rec.slots {
                self.borrowed.remove(&s);
                let SlotState::Holds { pool, .. } = self.exp.slots[&s] else {
                    unreachable!()
                };
                self.set(
                    s,
                    if refs.contains(&s) {
                        SlotState::Writing { pool }
                    } else {
                        SlotState::Free
                    },
                );
                self.evac.remove(&s);
            }
            out.pages_removed += 1;
        }
        out
    }

    // ---- event generation ----

    fn random_page(&self, rng: &mut Rng) -> Option<PageKey> {
        let n = self.exp.pages.len();
        (n > 0).then(|| *self.exp.pages.keys().nth(rng.below(n)).unwrap())
    }

    fn random_kinds(&self, rng: &mut Rng) -> KindSet {
        self.kinds()
            .into_iter()
            .filter(|_| rng.chance(0.5))
            .collect()
    }

    /// A key chain: a cached prefix, a live lease's path or nothing, extended
    /// by a few pages that may or may not exist.
    fn gen_chain(&self, rng: &mut Rng) -> Vec<PageKey> {
        let mut keys = match rng.below(10) {
            0..=5 => self
                .random_page(rng)
                .map(|k| self.chain_of(&self.exp, k))
                .unwrap_or_default(),
            6..=7 => {
                let live: Vec<usize> = self.live.iter().copied().collect();
                rng.pick(&live)
                    .map(|li| self.leases[li].prompt.clone())
                    .unwrap_or_default()
            }
            _ => Vec::new(),
        };
        let lo = u32::from(keys.is_empty());
        for _ in 0..rng.between(lo, 3) {
            keys.push(key_after(keys.last().copied(), rng.below(SYMBOLS) as u32));
        }
        keys
    }

    fn pick_lease(&self, rng: &mut Rng) -> Option<usize> {
        if rng.chance(0.04) || self.live.is_empty() {
            // A released lease, if any.
            return (!self.leases.is_empty() && rng.chance(0.3))
                .then(|| rng.below(self.leases.len()));
        }
        let live: Vec<usize> = self.live.iter().copied().collect();
        rng.pick(&live)
    }

    fn gen_seal(&self, rng: &mut Rng) -> Option<MEvent> {
        let li = self.pick_lease(rng)?;
        let l = &self.leases[li];
        let h = l.path.len();
        let cur = l.path.last().copied();
        let children = || -> Vec<PageKey> {
            self.exp
                .pages
                .iter()
                .filter(|(_, p)| p.prev == cur)
                .map(|(k, _)| *k)
                .collect()
        };
        let key = match rng.below(20) {
            0 => self.random_page(rng),
            1..=7 => rng.pick(&children()),
            8..=10 if l.prompt.len() > h && l.prompt[..h] == l.path[..] => Some(l.prompt[h]),
            _ => None,
        }
        .unwrap_or_else(|| key_after(cur, rng.below(SYMBOLS) as u32));
        let mut extra = Vec::new();
        if rng.chance(0.35) {
            let mut boundary: Vec<SlotId> = l
                .private
                .iter()
                .copied()
                .filter(|&s| self.coverage(self.kind(s)) == Coverage::Boundary)
                .collect();
            for _ in 0..rng.between(1, 2) {
                if boundary.is_empty() {
                    break;
                }
                extra.push(boundary.swap_remove(rng.below(boundary.len())));
            }
        }
        if rng.chance(0.04) {
            let wrong = match rng.below(3) {
                0 => extra.first().copied(),
                1 => l
                    .private
                    .iter()
                    .copied()
                    .find(|&s| self.coverage(self.kind(s)) == Coverage::EveryPage),
                _ => l.tables.first().and_then(|t| t.first()).copied(),
            };
            extra.extend(wrong);
        }
        Some(MEvent::Seal {
            lease: li,
            key,
            extra,
        })
    }

    fn gen_finish(&self, rng: &mut Rng) -> Option<MEvent> {
        // Mostly pending tickets; sometimes one that has finished already.
        let ticket = if rng.chance(0.85) && !self.pending.is_empty() {
            let pending: Vec<usize> = self.pending.iter().copied().collect();
            rng.pick(&pending)?
        } else if !self.tickets.is_empty() && rng.chance(0.3) {
            rng.below(self.tickets.len())
        } else {
            return None;
        };
        Some(MEvent::Finish {
            ticket,
            ok: rng.chance(0.8),
        })
    }

    fn gen_release(&self, rng: &mut Rng) -> Option<MEvent> {
        self.pick_lease(rng).map(|lease| MEvent::Release { lease })
    }

    fn gen_event(&self, rng: &mut Rng) -> Option<MEvent> {
        match rng.below(10) {
            0..=4 => self.gen_seal(rng),
            5..=7 => self.gen_finish(rng),
            _ => self.gen_release(rng),
        }
    }
}

// ---------------------------------------------------------------------------
// Runs

#[derive(Default, Debug)]
struct Stats {
    admitted: u64,
    loads: u64,
    shared_loads: u64,
    exhausted: u64,
    not_cached: u64,
    sealed_new: u64,
    deduplicated: u64,
    splits: u64,
    seal_errors: u64,
    no_entry: u64,
    chain_mismatch: u64,
    not_private: u64,
    released: u64,
    moves: u64,
    relabeled: u64,
    dropped: u64,
    unregistered: u64,
    finished_ok: u64,
    finished_failed: u64,
    unknown_tickets: u64,
    batches: u64,
    failures: u64,
    broken: u64,
    restores: u64,
    restored_copies: u64,
    orphaned_copies: u64,
    /// Live leases summed over steps, and the most at once.
    live_steps: u64,
    live_peak: u64,
}

impl Stats {
    fn add(&mut self, o: &Stats) {
        self.admitted += o.admitted;
        self.loads += o.loads;
        self.shared_loads += o.shared_loads;
        self.exhausted += o.exhausted;
        self.not_cached += o.not_cached;
        self.sealed_new += o.sealed_new;
        self.deduplicated += o.deduplicated;
        self.splits += o.splits;
        self.seal_errors += o.seal_errors;
        self.no_entry += o.no_entry;
        self.chain_mismatch += o.chain_mismatch;
        self.not_private += o.not_private;
        self.released += o.released;
        self.moves += o.moves;
        self.relabeled += o.relabeled;
        self.dropped += o.dropped;
        self.unregistered += o.unregistered;
        self.finished_ok += o.finished_ok;
        self.finished_failed += o.finished_failed;
        self.unknown_tickets += o.unknown_tickets;
        self.batches += o.batches;
        self.failures += o.failures;
        self.broken += o.broken;
        self.restores += o.restores;
        self.restored_copies += o.restored_copies;
        self.orphaned_copies += o.orphaned_copies;
        self.live_steps += o.live_steps;
        self.live_peak = self.live_peak.max(o.live_peak);
    }
}

struct Run {
    name: &'static str,
    seed: u64,
    steps: u64,
    step: u64,
    op: &'static str,
    dir: Directory,
    m: Model,
    rng: Rng,
    loc: Locations,
    stats: Stats,
    /// A pool and kind an allocation ran out of; the next reclaim usually
    /// targets it, as a scheduler would.
    short: Option<(PoolId, KindId)>,
}

impl Run {
    fn new(setup: Setup, name: &'static str, seed: u64, steps: u64) -> Run {
        let m = Model::new(setup.cfg, &setup.dir);
        Run {
            name,
            seed,
            steps,
            step: 0,
            op: "setup",
            dir: setup.dir,
            m,
            rng: Rng(seed),
            loc: Locations::new(),
            stats: Stats::default(),
            short: None,
        }
    }

    fn at(&self) -> String {
        format!(
            "{} seed {} step {} ({})",
            self.name, self.seed, self.step, self.op
        )
    }

    fn take(&self) -> Snap {
        Snap::take(&self.dir, &self.m.cfg)
    }

    fn check(&self, r: Result<(), String>) {
        if let Err(e) = r {
            panic!("{}: {e}", self.at());
        }
    }

    fn run(mut self) -> Stats {
        self.verify();
        while self.step < self.steps {
            self.step += 1;
            self.one();
            let live = self.m.live.len() as u64;
            self.stats.live_steps += live;
            self.stats.live_peak = self.stats.live_peak.max(live);
            self.verify();
            self.check_queries();
        }
        self.stats
    }

    fn one(&mut self) {
        if self.step.is_multiple_of(512) {
            self.op = "restore";
            self.restore();
            return;
        }
        let failable = self.failable();
        if !failable.is_empty() && self.rng.chance(1.0 / 2500.0) {
            self.op = "fail_region";
            // Mostly a region that live leases use, so that failures break
            // leases and cut their paths.
            let used: Vec<RegionId> = self
                .m
                .owner
                .keys()
                .chain(self.m.evac.keys())
                .map(|s| s.region())
                .chain(
                    self.m
                        .pinned()
                        .iter()
                        .flat_map(|k| self.m.exp.pages[k].slots.iter().map(|s| s.region())),
                )
                .filter(|r| failable.contains(r))
                .collect();
            let r = if self.rng.chance(0.7) && !used.is_empty() {
                self.rng.pick(&used).unwrap()
            } else {
                self.rng.pick(&failable).unwrap()
            };
            self.fail(r);
            return;
        }
        match self.rng.below(100) {
            0..=17 => {
                self.op = "admit";
                self.admit();
            }
            18..=49 => {
                self.op = "seal";
                let ev = self.m.gen_seal(&mut self.rng);
                // A lease out of page-table entries usually grows first.
                if let Some(MEvent::Seal { lease, .. }) = ev {
                    let l = &self.m.leases[lease];
                    let full = l.tables.iter().any(|t| t.len() <= l.path.len());
                    if l.live && !l.broken && full && self.rng.chance(0.75) {
                        self.op = "grow";
                        let pages = self.rng.between(1, 4);
                        self.allocate(lease, None, pages);
                        return;
                    }
                }
                if let Some(ev) = ev {
                    self.event(ev);
                }
            }
            50..=54 => {
                self.op = "grow";
                self.grow();
            }
            55..=57 => {
                self.op = "alloc_private";
                self.alloc_private();
            }
            58..=64 => {
                self.op = "release";
                if let Some(ev) = self.m.gen_release(&mut self.rng) {
                    self.event(ev);
                }
            }
            65..=77 => {
                self.op = "reclaim";
                self.reclaim();
            }
            78..=91 => {
                self.op = "finish";
                if let Some(ev) = self.m.gen_finish(&mut self.rng) {
                    self.event(ev);
                }
            }
            92..=98 => {
                self.op = "apply";
                self.batch();
            }
            _ => {
                // A region that already failed: nothing happens.
                self.op = "fail_region again";
                if let Some(&r) = self.m.failed.iter().next() {
                    assert_eq!(self.dir.fail_region(r), Failed::default(), "{}", self.at());
                }
            }
        }
    }

    /// Regions that may fail. Until late in the run, a failure must leave
    /// every pool a live region of each `EveryPage` kind, so the run keeps
    /// exercising every pool.
    fn failable(&self) -> Vec<RegionId> {
        if self.m.failed.len() >= 3 {
            return Vec::new();
        }
        let late = self.step * 5 > self.steps * 4;
        (0..self.m.cfg.regions.len() as u32)
            .map(RegionId)
            .filter(|r| !self.m.failed.contains(r))
            .filter(|&r| {
                late || self.m.cfg.pools.iter().enumerate().all(|(p, pc)| {
                    self.m.every().into_iter().all(|k| {
                        pc.quotas.iter().all(|&(q, _)| q != r)
                            || self
                                .m
                                .live_quotas(PoolId(p as u32), k)
                                .iter()
                                .any(|&(q, _)| q != r)
                    })
                })
            })
            .collect()
    }

    /// The directory must be exactly in the model's state, and every view of
    /// it must agree.
    fn verify(&self) {
        let at = self.at();
        if let Err(e) = self.dir.check_invariants() {
            panic!("{at}: invariant: {e}");
        }
        let got = self.take();
        let m = &self.m;
        if got != m.exp {
            panic!(
                "{at}: state differs from the model:\n{}",
                diff(&m.exp, &got)
            );
        }
        for (s, st) in &m.exp.slots {
            match (st, m.owner.get(s)) {
                (SlotState::Writing { pool }, Some(o)) => {
                    let want = match *o {
                        Owner::Lease(l) => m.leases[l].w,
                        Owner::Ticket(t) => match m.tickets[t].kind {
                            TicketKind::Load => unreachable!("load slots are owned by fills"),
                            TicketKind::Move { to, .. } => to,
                        },
                        Owner::Fill(id) => m.fills[&id].key.2,
                    };
                    assert_eq!(*pool, want, "{at}: {s:?} written for {o:?}");
                }
                (SlotState::Writing { .. }, None) => {
                    assert!(m.readers().contains(s), "{at}: {s:?} reserved for nobody")
                }
                (_, Some(o)) => panic!("{at}: {s:?} is {st:?}, owned by {o:?}"),
                _ => {}
            }
            let moving = matches!(st, SlotState::Holds { moving: true, .. });
            assert_eq!(moving, m.evac.contains_key(s), "{at}: {s:?} is {st:?}");
        }
        let every = m.every();
        for &li in &m.live {
            let l = &m.leases[li];
            let v = self
                .dir
                .lease(l.id)
                .unwrap_or_else(|| panic!("{at}: lease {li} is gone"));
            assert_eq!(v.depth() as usize, l.path.len(), "{at}: lease {li} depth");
            assert_eq!(v.broken(), l.broken, "{at}: lease {li} broken");
            assert_eq!(v.workspace(), l.w, "{at}: lease {li} workspace");
            assert_eq!(
                v.ticket(),
                l.ticket.map(|t| m.tickets[t].id),
                "{at}: lease {li} ticket"
            );
            assert_eq!(
                v.load_failed(),
                l.fills
                    .iter()
                    .any(|id| m.fills[id].state == FillState::Failed),
                "{at}: lease {li} load failure"
            );
            assert_eq!(v.loads().len(), l.fills.len(), "{at}: lease {li} loads");
            for (load, fill) in v.loads().iter().zip(&l.fills) {
                let f = &m.fills[fill];
                assert_eq!(
                    (load.dst, load.ticket),
                    (f.dst, m.tickets[f.ticket].id),
                    "{at}: lease {li} load"
                );
                assert_eq!(
                    (l.path[load.page as usize], load.kind, l.w),
                    f.key,
                    "{at}: lease {li} fill key"
                );
                assert!(f.holders.contains(&li), "{at}: missing model fill holder");
            }
            if l.broken {
                continue;
            }
            let mine = |s: &SlotId, d: usize| match m.owner.get(s) {
                Some(Owner::Lease(o)) => *o == li,
                Some(Owner::Ticket(_)) => false,
                Some(Owner::Fill(id)) => d < l.admitted && l.fills.contains(id),
                None => {
                    d < l.path.len()
                        && matches!(m.exp.slots[s], SlotState::Holds { page, pool, .. }
                            if page == l.path[d] && pool == l.w)
                }
            };
            for (o, &k) in every.iter().enumerate() {
                assert_eq!(
                    v.table(k),
                    Some(&l.tables[o][..]),
                    "{at}: lease {li} table {k:?}"
                );
                for (d, s) in l.tables[o].iter().enumerate() {
                    assert!(
                        mine(s, d),
                        "{at}: lease {li} entry {d} {s:?} is {:?}",
                        m.exp.slots[s]
                    );
                }
            }
            for k in m.kinds() {
                if m.coverage(k) == Coverage::Boundary {
                    assert_eq!(v.table(k), None, "{at}: table of a boundary kind");
                }
            }
            assert_eq!(v.boundary(), &l.boundary[..], "{at}: lease {li} boundary");
            for (_, s) in &l.boundary {
                assert!(mine(s, l.admitted - 1), "{at}: lease {li} boundary {s:?}");
            }
            let mut got: Vec<SlotId> = v.private().to_vec();
            let mut want = l.private.clone();
            got.sort();
            want.sort();
            assert_eq!(got, want, "{at}: lease {li} private");
            for s in &l.private {
                assert_eq!(
                    m.owner.get(s),
                    Some(&Owner::Lease(li)),
                    "{at}: private {s:?}"
                );
            }
        }
        if self.step.is_multiple_of(64) {
            for l in m.leases.iter().filter(|l| !l.live) {
                assert!(
                    self.dir.lease(l.id).is_none(),
                    "{at}: released lease is live"
                );
            }
        }
        for p in 0..m.cfg.pools.len() as u32 {
            let p = PoolId(p);
            let stats = self.dir.pool_stats(p);
            let (mut quota, mut used, mut moving) = (0, 0, 0);
            for &(r, q) in &m.pool(p).quotas {
                if !m.failed.contains(&r) {
                    let (u, mv) = m.used(&m.exp, p, r);
                    quota += q;
                    used += u;
                    moving += mv;
                }
            }
            assert_eq!(
                (stats.quota, stats.used, stats.evacuating),
                (quota, used, moving),
                "{at}: stats of {p:?}"
            );
            for k in m.kinds() {
                assert_eq!(
                    self.dir.available(p, k),
                    m.avail(&m.exp, p, k),
                    "{at}: available {p:?} {k:?}"
                );
            }
        }
    }

    /// `query` and `locate` on a few chains agree with a linear scan of the
    /// reference.
    fn check_queries(&mut self) {
        let at = self.at();
        for _ in 0..3 {
            let keys = self.m.gen_chain(&mut self.rng);
            let need = self.m.random_kinds(&mut self.rng);
            let want = self.m.hit(&keys, need);
            assert_eq!(self.dir.query(&keys, need), want, "{at}: query {need:?}");
            let len = keys.len() as u32;
            let a = self.rng.between(0, len);
            let b = self.rng.between(a, len + 1);
            let n = self.dir.locate(&keys, a..b, &mut self.loc);
            let end = b.min(len).min(self.m.hit(&keys, KindSet::new()).deepest);
            let count = end.saturating_sub(a);
            assert_eq!(
                (n, self.loc.len()),
                (count, count as usize),
                "{at}: locate {a}..{b}"
            );
            for (i, key) in keys[a as usize..(a + count) as usize].iter().enumerate() {
                let got: BTreeSet<SlotId> = self.loc.page(i).iter().copied().collect();
                assert_eq!(
                    got.len(),
                    self.loc.page(i).len(),
                    "{at}: locate repeats a slot"
                );
                assert_eq!(got, self.m.exp.pages[key].slots, "{at}: locate page {i}");
            }
        }
    }

    fn event(&mut self, ev: MEvent) {
        let id_lease = |m: &Model, l: usize| m.leases[l].id;
        let nodes = self.dir.node_count();
        let got = match &ev {
            MEvent::Seal { lease, key, extra } => {
                self.dir.seal(id_lease(&self.m, *lease), *key, extra)
            }
            MEvent::Finish { ticket, ok } => self.dir.finish(self.m.tickets[*ticket].id, *ok),
            MEvent::Release { lease } => self.dir.release(id_lease(&self.m, *lease)).map(|_| ()),
        };
        let existed = match &ev {
            MEvent::Seal { key, .. } => self.m.exp.pages.contains_key(key),
            _ => false,
        };
        let want = self.m.predict(&ev);
        assert_eq!(got, want, "{}: {ev:?}", self.at());
        self.count(&ev, &got, existed);
        if matches!(ev, MEvent::Seal { .. }) && got.is_ok() && self.dir.node_count() >= nodes + 2 {
            self.stats.splits += 1;
        }
    }

    fn count(&mut self, ev: &MEvent, got: &Result<(), Error>, existed: bool) {
        let s = &mut self.stats;
        match (ev, got) {
            (MEvent::Seal { .. }, Ok(())) if existed => s.deduplicated += 1,
            (MEvent::Seal { .. }, Ok(())) => s.sealed_new += 1,
            (MEvent::Seal { .. }, Err(e)) => {
                s.seal_errors += 1;
                match e {
                    Error::NoEntry => s.no_entry += 1,
                    Error::ChainMismatch => s.chain_mismatch += 1,
                    Error::NotPrivate => s.not_private += 1,
                    _ => {}
                }
            }
            (MEvent::Finish { .. }, Err(_)) => s.unknown_tickets += 1,
            (MEvent::Finish { ok: true, .. }, Ok(())) => s.finished_ok += 1,
            (MEvent::Finish { ok: false, .. }, Ok(())) => s.finished_failed += 1,
            (MEvent::Release { .. }, Ok(())) => s.released += 1,
            _ => {}
        }
    }

    /// Seals, completions and releases through `apply`, predicted in order.
    fn batch(&mut self) {
        let mut sim = self.m.clone();
        let mut evs = Vec::new();
        for _ in 0..self.rng.between(2, 6) {
            if let Some(ev) = sim.gen_event(&mut self.rng) {
                let _ = sim.predict(&ev);
                evs.push(ev);
            }
        }
        let events: Vec<Event<'_>> = evs
            .iter()
            .map(|ev| match ev {
                MEvent::Seal { lease, key, extra } => Event::Seal {
                    lease: self.m.leases[*lease].id,
                    key: *key,
                    extra: extra.as_slice(),
                },
                MEvent::Finish { ticket, ok } => Event::Finish {
                    ticket: self.m.tickets[*ticket].id,
                    ok: *ok,
                },
                MEvent::Release { lease } => Event::Release {
                    lease: self.m.leases[*lease].id,
                },
            })
            .collect();
        let mut out = Vec::new();
        self.dir.apply(&events, &mut out);
        assert_eq!(out.len(), evs.len(), "{}: one result per event", self.at());
        for (ev, got) in evs.iter().zip(&out) {
            let existed = match ev {
                MEvent::Seal { key, .. } => self.m.exp.pages.contains_key(key),
                _ => false,
            };
            let want = self.m.predict(ev);
            assert_eq!(*got, want, "{}: batched {ev:?}", self.at());
            self.count(ev, got, existed);
        }
        self.stats.batches += 1;
    }

    /// Counts how copies changed in an observed eviction.
    fn count_changes(&mut self, pre: &Snap, post: &Snap) {
        for (s, before) in &pre.slots {
            match (before, post.slots[s]) {
                (
                    SlotState::Holds { page, pool, .. },
                    SlotState::Holds {
                        page: p2, pool: q, ..
                    },
                ) if *page == p2 && *pool != q => {
                    self.stats.relabeled += 1;
                }
                (SlotState::Holds { page, .. }, after)
                    if post.pages.contains_key(page)
                        && !matches!(after, SlotState::Holds { page: p2, .. } if p2 == *page) =>
                {
                    self.stats.dropped += 1;
                }
                _ => {}
            }
        }
        let gone = pre
            .pages
            .keys()
            .filter(|k| !post.pages.contains_key(*k))
            .count();
        self.stats.unregistered += gone as u64;
    }

    /// Checks an allocation that may have reclaimed synchronously first, and
    /// returns whether it succeeded. `allocated` are the slots the operation
    /// reports as newly allocated; they must all be written for `w` now.
    #[allow(clippy::too_many_arguments)]
    fn check_alloc(
        &mut self,
        pre: &Snap,
        post: &Snap,
        w: PoolId,
        counts: &[u32],
        protected: &HashSet<PageKey>,
        result: &Result<(), Error>,
        allocated: &HashSet<SlotId>,
    ) {
        let m = &self.m;
        let at = self.at();
        let room = m
            .kinds()
            .into_iter()
            .all(|k| counts[usize::from(k.0)] <= m.avail(pre, w, k));
        match result {
            Ok(()) => {
                for &s in allocated {
                    assert_eq!(
                        post.slots[&s],
                        SlotState::Writing { pool: w },
                        "{at}: new {s:?}"
                    );
                    assert!(m.in_pool(w, s), "{at}: {s:?} outside {w:?}");
                    if room {
                        assert_eq!(pre.slots[&s], SlotState::Free, "{at}: {s:?} was not free");
                    }
                }
            }
            Err(Error::Exhausted {
                pool,
                kind,
                requested,
                available,
            }) => {
                assert!(!room, "{at}: exhausted although there was room");
                assert!(allocated.is_empty());
                assert_eq!(*pool, w, "{at}");
                assert_eq!(*requested, counts[usize::from(kind.0)], "{at}");
                assert_eq!(*available, m.avail(post, w, *kind), "{at}");
                assert!(available < requested, "{at}");
                for (k, &c) in counts.iter().enumerate().take(usize::from(kind.0)) {
                    assert!(c <= m.avail(post, w, KindId(k as u16)), "{at}");
                }
            }
            Err(e) => panic!("{at}: unexpected {e:?}"),
        }
        let scope = if room { Vec::new() } else { m.chain(w) };
        let change = Change {
            scope: &scope,
            protected,
            source: None,
            moves: &[],
            allocated,
            may_delete: !room && m.last(w),
        };
        self.check(m.check_change(pre, post, &change));
        // Unregistering pages of a last workspace only helps a kind it has a
        // live region of.
        let gone = pre.pages.keys().any(|k| !post.pages.contains_key(k));
        if gone {
            let helps = m.kinds().into_iter().any(|k| {
                counts[usize::from(k.0)] > m.avail(pre, w, k) && !m.live_quotas(w, k).is_empty()
            });
            assert!(
                helps,
                "{at}: pages unregistered to make room only for kinds {w:?} has no live region of"
            );
        }
        self.count_changes(pre, post);
    }

    fn admit(&mut self) {
        let m = &self.m;
        let w = self.rng.pick(&m.cfg.workspaces).unwrap();
        let keys = m.gen_chain(&mut self.rng);
        let need = m.random_kinds(&mut self.rng);
        let hit = m.hit(&keys, need);
        let len = keys.len() as u32;
        let use_pages = match self.rng.below(12) {
            0 => (hit.usable + 1).min(len),
            1..=2 => self.rng.between(0, hit.deepest),
            _ => hit.usable,
        };
        let new_pages = self.rng.between(0, 4);
        let mut private = Vec::new();
        for k in m.kinds() {
            let p = if m.coverage(k) == Coverage::Boundary {
                0.5
            } else {
                0.15
            };
            if self.rng.chance(p) {
                private.push((k, self.rng.between(1, 2)));
            }
        }
        let mp = use_pages as usize;
        let want = need.bits() & m.mask(Coverage::Boundary);
        let cached = keys[..mp].iter().all(|k| m.exp.pages.contains_key(k))
            && (mp == 0 || m.page_kinds(&m.exp, &keys[mp - 1]) & want == want);
        let pre = m.exp.clone();
        let every = m.every();
        let wanted: Vec<KindId> = KindSet::from_bits(want).iter().collect();
        let mut counts = vec![0u32; m.cfg.kinds.len()];
        let mut protected = m.pinned();
        let mut expected_loads = HashMap::new();
        if cached {
            for (page, key) in keys[..mp].iter().enumerate() {
                protected.insert(*key);
                let boundary = if page + 1 == mp { &wanted[..] } else { &[] };
                for &k in every.iter().chain(boundary) {
                    if !m.has_copy_in(&pre, key, k, w) {
                        let shared = m.loading.get(&(*key, k, w)).copied();
                        counts[usize::from(k.0)] += u32::from(shared.is_none());
                        expected_loads.insert((page as u32, k), shared);
                    }
                }
            }
        }
        for &k in &every {
            counts[usize::from(k.0)] += new_pages;
        }
        for &(k, n) in &private {
            counts[usize::from(k.0)] += n;
        }

        let result = self.dir.admit(&Admit {
            keys: &keys,
            use_pages,
            need,
            workspace: w,
            new_pages,
            private: &private,
            accounted: 0,
        });
        let post = self.take();
        let at = self.at();
        if !cached {
            assert_eq!(result, Err(Error::NotCached), "{at}");
            assert!(post == self.m.exp, "{at}: NotCached changed the state");
            self.stats.not_cached += 1;
            return;
        }
        let id = match result {
            Ok(id) => id,
            Err(e) => {
                self.check_alloc(
                    &pre,
                    &post,
                    w,
                    &counts,
                    &protected,
                    &Err(e),
                    &HashSet::new(),
                );
                self.m.adopt(post);
                self.stats.exhausted += 1;
                if let Error::Exhausted { pool, kind, .. } = e {
                    self.short = Some((pool, kind));
                }
                return;
            }
        };

        // The lease's view: reused workspace copies, loads for the rest.
        let m = &self.m;
        let v = self
            .dir
            .lease(id)
            .unwrap_or_else(|| panic!("{at}: admitted lease missing"));
        assert_eq!(v.depth(), use_pages, "{at}");
        assert!(!v.broken(), "{at}");
        assert!(!v.load_failed(), "{at}: newly admitted load already failed");
        let loads = v.loads().to_vec();
        assert!(
            loads.windows(2).all(|l| l[0].page <= l[1].page),
            "{at}: loads out of page order"
        );
        let ticket_id = v.ticket();
        let mut allocated = HashSet::new();
        let mut load_set = HashSet::new();
        let mut n_shared = 0;
        for ld in &loads {
            assert!(load_set.insert((ld.page, ld.kind)), "{at}: load repeated");
            assert_eq!(m.kind(ld.dst), ld.kind, "{at}: load target kind");
            match expected_loads[&(ld.page, ld.kind)] {
                Some(id) => {
                    let f = &m.fills[&id];
                    assert_eq!(
                        (ld.dst, ld.ticket),
                        (f.dst, m.tickets[f.ticket].id),
                        "{at}: load did not share pending fill"
                    );
                    n_shared += 1;
                }
                None => {
                    assert!(allocated.insert(ld.dst), "{at}: load target repeated");
                    assert_eq!(
                        Some(ld.ticket),
                        ticket_id,
                        "{at}: new fill has the wrong ticket"
                    );
                }
            }
        }
        let reused = |d: usize, k: KindId, s: SlotId| {
            m.kind(s) == k
                && matches!(pre.slots[&s], SlotState::Holds { page, pool, .. }
                    if page == keys[d] && pool == w)
        };
        let mut tables = Vec::new();
        for &k in &every {
            let t = v
                .table(k)
                .unwrap_or_else(|| panic!("{at}: no table for {k:?}"))
                .to_vec();
            assert_eq!(t.len(), mp + new_pages as usize, "{at}: table length");
            for (d, &s) in t.iter().enumerate() {
                if d >= mp {
                    assert_eq!(m.kind(s), k, "{at}: entry kind");
                    assert!(allocated.insert(s), "{at}: entry {s:?} repeated");
                } else if m.has_copy_in(&pre, &keys[d], k, w) {
                    assert!(
                        reused(d, k, s),
                        "{at}: entry {d} {k:?} does not reuse the copy"
                    );
                } else {
                    assert!(
                        loads
                            .iter()
                            .any(|ld| ld.page == d as u32 && ld.kind == k && ld.dst == s),
                        "{at}: entry {d} {k:?} is not loaded"
                    );
                }
            }
            tables.push(t);
        }
        let boundary = v.boundary().to_vec();
        let want_boundary: Vec<KindId> = if mp > 0 { wanted.clone() } else { Vec::new() };
        assert_eq!(
            boundary.iter().map(|(k, _)| *k).collect::<Vec<_>>(),
            want_boundary,
            "{at}: boundary kinds"
        );
        for &(k, s) in &boundary {
            if m.has_copy_in(&pre, &keys[mp - 1], k, w) {
                assert!(
                    reused(mp - 1, k, s),
                    "{at}: boundary {k:?} does not reuse the copy"
                );
            } else {
                assert!(
                    loads
                        .iter()
                        .any(|ld| ld.page as usize == mp - 1 && ld.kind == k && ld.dst == s),
                    "{at}: boundary {k:?} is not loaded"
                );
            }
        }
        assert_eq!(loads.len(), expected_loads.len(), "{at}: number of loads");
        assert_eq!(
            ticket_id.is_some(),
            loads.len() > n_shared,
            "{at}: load ticket"
        );
        let priv_slots = v.private().to_vec();
        let mut kinds_got: Vec<KindId> = priv_slots.iter().map(|&s| m.kind(s)).collect();
        let mut kinds_want: Vec<KindId> = private
            .iter()
            .flat_map(|&(k, n)| std::iter::repeat_n(k, n as usize))
            .collect();
        kinds_got.sort();
        kinds_want.sort();
        assert_eq!(kinds_got, kinds_want, "{at}: private kinds");
        for &s in &priv_slots {
            assert!(allocated.insert(s), "{at}: private {s:?} repeated");
        }

        self.check_alloc(&pre, &post, w, &counts, &protected, &Ok(()), &allocated);

        let m = &mut self.m;
        let li = m.leases.len();
        let ti = ticket_id.map(|id| {
            let index = m.tickets.len();
            m.tickets.push(MTicket {
                id,
                kind: TicketKind::Load,
                items: Vec::new(),
                sources: Vec::new(),
                fills: Vec::new(),
                done: false,
            });
            m.pending.insert(index);
            index
        });
        let mut fills = Vec::new();
        for ld in &loads {
            let id = match expected_loads[&(ld.page, ld.kind)] {
                Some(id) => id,
                None => {
                    let id = m.next_fill;
                    m.next_fill += 1;
                    let key = (keys[ld.page as usize], ld.kind, w);
                    let ticket = ti.unwrap();
                    assert_eq!(m.loading.insert(key, id), None);
                    m.fills.insert(
                        id,
                        MFill {
                            key,
                            dst: ld.dst,
                            ticket,
                            holders: BTreeSet::new(),
                            state: FillState::Loading,
                        },
                    );
                    for &s in &post.pages[&key.0].slots {
                        if m.kind(s) == key.1 {
                            m.tickets[ticket].sources.push(s);
                        }
                    }
                    m.tickets[ticket].fills.push(id);
                    assert_eq!(m.owner.insert(ld.dst, Owner::Fill(id)), None);
                    id
                }
            };
            assert!(m.fills.get_mut(&id).unwrap().holders.insert(li));
            fills.push(id);
        }
        for t in &tables {
            for &s in &t[mp..] {
                m.owner.insert(s, Owner::Lease(li));
            }
        }
        for &s in &priv_slots {
            m.owner.insert(s, Owner::Lease(li));
        }
        m.leases.push(MLease {
            id,
            w,
            live: true,
            broken: false,
            admitted: mp,
            path: keys[..mp].to_vec(),
            prompt: keys.clone(),
            tables,
            boundary,
            private: priv_slots,
            sealed_boundary: Vec::new(),
            ticket: ti,
            fills,
        });
        m.live.insert(li);
        m.adopt(post);
        self.stats.admitted += 1;
        self.stats.loads += loads.len() as u64;
        self.stats.shared_loads += n_shared as u64;
    }

    fn grow(&mut self) {
        let Some(li) = self.m.pick_lease(&mut self.rng) else {
            return;
        };
        let pages = self.rng.between(1, 3);
        self.allocate(li, None, pages);
    }

    fn alloc_private(&mut self) {
        let Some(li) = self.m.pick_lease(&mut self.rng) else {
            return;
        };
        let kinds = self.m.kinds();
        let kind = self.rng.pick(&kinds).unwrap();
        let n = self.rng.between(1, 2);
        self.allocate(li, Some(kind), n);
    }

    /// `grow` (no kind) or `alloc_private` on a lease.
    fn allocate(&mut self, li: usize, private: Option<KindId>, n: u32) {
        let l = &self.m.leases[li];
        let (id, w, live, broken) = (l.id, l.w, l.live, l.broken);
        let pre = self.m.exp.clone();
        let protected = self.m.pinned();
        let mut counts = vec![0u32; self.m.cfg.kinds.len()];
        match private {
            Some(k) => counts[usize::from(k.0)] = n,
            None => {
                for k in self.m.every() {
                    counts[usize::from(k.0)] = n;
                }
            }
        }
        let result = match private {
            Some(k) => self.dir.alloc_private(id, k, n),
            None => self.dir.grow(id, n),
        };
        let post = self.take();
        let at = self.at();
        if !live || broken {
            let want = if live {
                Error::Broken
            } else {
                Error::UnknownLease
            };
            assert_eq!(result, Err(want), "{at}");
            assert!(
                post == self.m.exp,
                "{at}: a refused allocation changed the state"
            );
            return;
        }
        let mut allocated = HashSet::new();
        let mut added: Vec<Vec<SlotId>> = Vec::new();
        if result.is_ok() {
            let v = self.dir.lease(id).unwrap();
            let l = &self.m.leases[li];
            match private {
                Some(k) => {
                    let mut new: Vec<SlotId> = v
                        .private()
                        .iter()
                        .copied()
                        .filter(|s| !l.private.contains(s))
                        .collect();
                    assert_eq!(new.len(), n as usize, "{at}: private slots added");
                    assert_eq!(v.private().len(), l.private.len() + n as usize, "{at}");
                    for &s in &new {
                        assert_eq!(self.m.kind(s), k, "{at}: private kind");
                        allocated.insert(s);
                    }
                    new.sort();
                    added.push(new);
                }
                None => {
                    for (o, k) in self.m.every().into_iter().enumerate() {
                        let t = v.table(k).unwrap();
                        assert_eq!(t[..l.tables[o].len()], l.tables[o][..], "{at}: table kept");
                        let new = t[l.tables[o].len()..].to_vec();
                        assert_eq!(new.len(), n as usize, "{at}: entries added");
                        for &s in &new {
                            assert_eq!(self.m.kind(s), k, "{at}: entry kind");
                            assert!(allocated.insert(s), "{at}: entry repeated");
                        }
                        added.push(new);
                    }
                }
            }
        }
        self.check_alloc(&pre, &post, w, &counts, &protected, &result, &allocated);
        if let Err(Error::Exhausted { pool, kind, .. }) = result {
            self.stats.exhausted += 1;
            self.short = Some((pool, kind));
        }
        let m = &mut self.m;
        for &s in &allocated {
            m.owner.insert(s, Owner::Lease(li));
        }
        let l = &mut m.leases[li];
        match private {
            Some(_) => l.private.extend(added.into_iter().flatten()),
            None => {
                for (t, new) in l.tables.iter_mut().zip(added) {
                    t.extend(new);
                }
            }
        }
        m.adopt(post);
    }

    fn reclaim(&mut self) {
        let m = &self.m;
        let (pool, kind) = match self.short.take() {
            Some(short) if self.rng.chance(0.8) => short,
            _ => {
                let pool = PoolId(self.rng.below(m.cfg.pools.len()) as u32);
                let kinds: Vec<KindId> = m
                    .kinds()
                    .into_iter()
                    .filter(|&k| {
                        m.pool(pool)
                            .quotas
                            .iter()
                            .any(|(r, _)| m.cfg.regions[r.0 as usize].kind == k)
                    })
                    .collect();
                (pool, self.rng.pick(&kinds).unwrap())
            }
        };
        let cap: u32 = m
            .pool(pool)
            .quotas
            .iter()
            .filter(|(r, _)| m.cfg.regions[r.0 as usize].kind == kind)
            .map(|&(_, q)| q)
            .sum();
        let target_free = self.rng.between(0, cap + 1);
        let max_nodes = self.rng.between(1, 6);
        let pre = m.exp.clone();
        let protected = m.pinned();
        let mut out = Vec::new();
        let r = self.dir.reclaim(
            &Reclaim {
                pool,
                kind,
                target_free,
                max_nodes,
            },
            &mut out,
        );
        let post = self.take();
        let at = self.at();
        let m = &self.m;
        let scope = m.chain(pool);
        let next = m.pool(pool).next;
        let change = Change {
            scope: &scope,
            protected: &protected,
            source: Some(pool),
            moves: &out,
            allocated: &HashSet::new(),
            may_delete: m.last(pool)
                || next.is_some_and(|n| m.last(n))
                || r.pressure_pages_removed != 0,
        };
        self.check(m.check_change(&pre, &post, &change));

        let mut ids: Vec<Ticket> = Vec::new();
        for mv in &out {
            if !ids.contains(&mv.ticket) {
                ids.push(mv.ticket);
            }
        }
        assert_eq!(r.moves as usize, out.len(), "{at}: {r:?}");
        assert_eq!(r.tickets as usize, ids.len(), "{at}: {r:?}");
        assert!(r.nodes <= max_nodes, "{at}: {r:?}");
        assert_eq!(
            r.freed,
            m.avail(&post, pool, kind)
                .saturating_sub(m.avail(&pre, pool, kind)),
            "{at}: {r:?}"
        );
        let gone = pre
            .pages
            .keys()
            .filter(|k| !post.pages.contains_key(*k))
            .count() as u32;
        assert_eq!(r.pages_removed, gone, "{at}: {r:?}");
        assert!(r.pressure_pages_removed <= gone, "{at}: {r:?}");
        if r.pressure_pages_removed != 0 {
            assert!(next.is_some(), "{at}: {r:?}");
            assert!(
                pre.pages.keys().any(|key| {
                    !post.pages.contains_key(key) && m.has_copy_in(&pre, key, kind, pool)
                }),
                "{at}: no source capacity reclaimed: {r:?}"
            );
            if !next.is_some_and(|n| m.last(n)) {
                assert_eq!(r.pressure_pages_removed, gone, "{at}: {r:?}");
            }
        }
        if gone > 0
            && let Some(q) = next.filter(|&q| m.last(q))
        {
            // Pages unregistered from the next pool make room there for the
            // copies leaving this one. That is only needed for a kind the
            // next pool can hold, and only if it could not already take
            // every such copy this pool has.
            let short: Vec<KindId> = m
                .kinds()
                .into_iter()
                .filter(|&k| {
                    let leaving = pre
                        .slots
                        .iter()
                        .filter(|(s, st)| {
                            m.kind(**s) == k
                                && matches!(st, SlotState::Holds { pool: p, moving: false, .. }
                                    if *p == pool)
                        })
                        .count() as u32;
                    !m.live_quotas(q, k).is_empty() && m.avail(&pre, q, k) < leaving
                })
                .collect();
            assert!(
                !short.is_empty(),
                "{at}: {r:?} unregistered {gone} pages of {q:?}, which had room for every copy \
                 leaving {pool:?}"
            );
        }
        if let Some(q) = r.blocked {
            assert_eq!(Some(q), next, "{at}: {r:?}");
        }
        if !m.last(pool) && r.blocked.is_none() && r.nodes < max_nodes {
            assert!(
                m.free_or_pending(&post, pool, kind) >= target_free
                    || r.progress == keel_pages::ReclaimProgress::Pending
                    || self.dir.pool_stats(pool).nodes == 0,
                "{at}: {r:?} stopped early"
            );
        }

        self.count_changes(&pre, &post);
        self.stats.moves += out.len() as u64;
        let m = &mut self.m;
        let mut index: HashMap<Ticket, usize> = HashMap::new();
        let mut evac = Vec::new();
        for mv in &out {
            let ti = *index.entry(mv.ticket).or_insert_with(|| {
                m.tickets.push(MTicket {
                    id: mv.ticket,
                    kind: TicketKind::Move {
                        from: pool,
                        to: next.unwrap(),
                    },
                    items: Vec::new(),
                    sources: Vec::new(),
                    fills: Vec::new(),
                    done: false,
                });
                m.pending.insert(m.tickets.len() - 1);
                m.tickets.len() - 1
            });
            let SlotState::Holds { page, .. } = pre.slots[&mv.src] else {
                unreachable!()
            };
            let item = MItem {
                key: page,
                kind: m.kind(mv.src),
                src: Some(mv.src),
                dst: mv.dst,
            };
            m.tickets[ti].items.push(item);
            m.owner.insert(mv.dst, Owner::Ticket(ti));
            if matches!(post.slots[&mv.src], SlotState::Holds { moving: true, .. }) {
                evac.push((mv.src, ti));
            }
        }
        m.adopt(post);
        m.evac.extend(evac);
    }

    fn fail(&mut self, r: RegionId) {
        let want = self.m.predict_fail(r);
        let got = self.dir.fail_region(r);
        assert_eq!(got, want, "{}: fail {r:?}", self.at());
        self.stats.failures += 1;
        self.stats.broken += u64::from(got.leases_broken);
        self.stats.unregistered += u64::from(got.pages_removed);
    }

    fn restore(&mut self) {
        let mut entries = Vec::new();
        for page in self.dir.pages() {
            for slot in page.slots {
                let Some(SlotState::Holds { pool, .. }) = self.dir.slot_state(slot) else {
                    unreachable!("page lists a slot without a replica");
                };
                if self.m.pool(pool).class == PoolClass::Persistent {
                    entries.push(Restored {
                        span: None,
                        slot,
                        key: page.key,
                        prev: page.prev,
                        kind: self.m.kind(slot),
                        pool: Some(pool),
                        stamp: Some(self.rng.next()),
                    });
                }
            }
        }
        entries.retain(|_| !self.rng.chance(0.15));
        for i in (1..entries.len()).rev() {
            entries.swap(i, self.rng.below(i + 1));
        }

        let mut dir = self.m.cfg.directory();
        for &region in &self.m.failed {
            dir.fail_region(region);
        }
        let mut m = Model::new(self.m.cfg.clone(), &dir);
        m.failed = self.m.failed.clone();
        let every = self.m.mask(Coverage::EveryPage);
        let mut pages: Vec<_> = self.m.exp.pages.iter().collect();
        pages.sort_unstable_by_key(|(_, p)| p.depth);
        let mut want = RestoreReport::default();
        for (&key, page) in pages {
            let mut kinds_taken = HashSet::new();
            let slots: BTreeSet<_> = entries
                .iter()
                .filter(|e| e.key == key)
                .filter_map(|e| {
                    if kinds_taken.insert(e.kind) {
                        Some(e.slot)
                    } else {
                        want.rejected += 1;
                        None
                    }
                })
                .collect();
            if slots.is_empty() {
                continue;
            }
            let kinds = slots.iter().fold(0, |mask, &s| mask | 1 << m.kind(s).0);
            if kinds & every != every || page.prev.is_some_and(|p| !m.exp.pages.contains_key(&p)) {
                want.orphaned_pages += 1;
                want.orphaned_copies += slots.len() as u32;
                continue;
            }
            want.pages += 1;
            want.copies += slots.len() as u32;
            for &s in &slots {
                let SlotState::Holds { pool, .. } = self.m.exp.slots[&s] else {
                    unreachable!("exported slot without a model replica");
                };
                m.set(
                    s,
                    SlotState::Holds {
                        page: key,
                        pool,
                        moving: false,
                    },
                );
            }
            m.exp.pages.insert(
                key,
                PageRec {
                    slots,
                    ..page.clone()
                },
            );
        }
        assert_eq!(dir.restore(&entries), Ok(want), "{}", self.at());
        self.dir = dir;
        self.m = m;
        self.short = None;
        self.stats.restores += 1;
        self.stats.restored_copies += u64::from(want.copies);
        self.stats.orphaned_copies += u64::from(want.orphaned_copies);
    }
}

// ---------------------------------------------------------------------------
// Tests

fn env(name: &str) -> Option<u64> {
    std::env::var(name).ok().map(|v| {
        v.parse()
            .unwrap_or_else(|_| panic!("{name} must be an unsigned integer, got {v:?}"))
    })
}

fn steps() -> u64 {
    env("KEEL_PAGES_STEPS").unwrap_or(if cfg!(debug_assertions) { 1500 } else { 12_000 })
}

/// Runs every seed and returns the summed counters; `None` when the seeds
/// come from the environment.
fn run_all(name: &'static str, setup: fn() -> Setup, seeds: &[u64]) -> Option<Stats> {
    let fixed = env("KEEL_PAGES_SEED").is_none();
    let seeds = match env("KEEL_PAGES_SEED") {
        Some(s) => vec![s],
        None => seeds.to_vec(),
    };
    let steps = steps();
    let mut total = Stats::default();
    for seed in seeds {
        let stats = Run::new(setup(), name, seed, steps).run();
        eprintln!("{name} seed {seed}: {stats:?}");
        total.add(&stats);
    }
    (fixed && env("KEEL_PAGES_STEPS").is_none()).then_some(total)
}

#[test]
fn chained_pools_follow_the_model() {
    let Some(s) = run_all("chained", chained, &[1, 2, 3, 10, 0x5eed_cafe]) else {
        return;
    };
    // The fixed seeds reach every kind of event the test is meant to cover.
    let reached = [
        ("loads", s.loads),
        ("shared loads", s.shared_loads),
        ("exhausted", s.exhausted),
        ("not cached", s.not_cached),
        ("deduplicated", s.deduplicated),
        ("splits", s.splits),
        ("no entry", s.no_entry),
        ("chain mismatch", s.chain_mismatch),
        ("not private", s.not_private),
        ("moves", s.moves),
        ("relabeled", s.relabeled),
        ("dropped", s.dropped),
        ("unregistered", s.unregistered),
        ("finished ok", s.finished_ok),
        ("finished failed", s.finished_failed),
        ("unknown tickets", s.unknown_tickets),
        ("batches", s.batches),
        ("failures", s.failures),
        ("broken leases", s.broken),
        ("restored copies", s.restored_copies),
        ("orphaned copies", s.orphaned_copies),
    ];
    for (what, n) in reached {
        assert!(n > 0, "the fixed seeds never reached: {what}");
    }
}

#[test]
fn workspaces_as_last_pools_follow_the_model() {
    let Some(s) = run_all("flat", flat, &[11, 12, 13]) else {
        return;
    };
    let reached = [
        ("loads", s.loads),
        ("shared loads", s.shared_loads),
        ("exhausted", s.exhausted),
        ("deduplicated", s.deduplicated),
        ("splits", s.splits),
        ("unregistered", s.unregistered),
        ("finished ok", s.finished_ok),
        ("failures", s.failures),
        ("restores", s.restores),
    ];
    for (what, n) in reached {
        assert!(n > 0, "the fixed seeds never reached: {what}");
    }
}

#[cfg(feature = "serde")]
#[test]
fn migration_continues_randomized_work_against_reference() {
    for setup in [chained(), flat()] {
        let mut run = Run::new(setup, "migration", 0x5eed_cafe, 768);
        for step in 1..=run.steps {
            run.step = step;
            run.one();
            if step % 19 == 0 {
                let now = std::time::Instant::now();
                let image = run.dir.migration_export(now).unwrap();
                let mut target = Directory::new(&run.m.cfg.kinds);
                target
                    .migration_import(&image, now)
                    .unwrap_or_else(|e| panic!("{}: {e}", run.at()));
                assert_eq!(target.migration_export(now).unwrap(), image);
                run.dir = target;
            }
            run.verify();
            run.check_queries();
        }
    }
}

#[cfg(feature = "serde")]
#[test]
fn cumulative_deltas_match_full_images_across_randomized_work() {
    for seed in [0x5eed_cafe, 572, 1319] {
        for setup in [chained(), flat()] {
            let mut run = Run::new(setup, "directory delta", seed, 768);
            let now = std::time::Instant::now();
            let shifted = now + std::time::Duration::from_secs(5);
            let mut base = run.dir.migration_export(now).unwrap();
            run.dir.migration_start_delta().unwrap();
            for step in 1..=run.steps {
                run.step = step;
                run.one();
                if run.op == "fail_region" || run.op == "restore" {
                    // A failure changes the layout. A cold restore replaces the directory.
                    assert!(run.dir.migration_delta(now).is_err());
                } else if matches!(step % 17, 0 | 7) {
                    let mut shadow = Directory::new(&run.m.cfg.kinds);
                    shadow.migration_import(&base, shifted).unwrap();
                    let delta = run.dir.migration_delta(now).unwrap();
                    shadow
                        .migration_apply_delta(&delta, shifted)
                        .unwrap_or_else(|e| panic!("{}: {e}", run.at()));
                    run.check(shadow.check_invariants());
                    assert_eq!(
                        shadow.migration_export(shifted).unwrap(),
                        run.dir.migration_export(now).unwrap(),
                        "{}",
                        run.at()
                    );
                    if step % 17 == 0 {
                        run.dir = shadow;
                    }
                }
                if run.op == "fail_region" || run.op == "restore" || step % 17 == 0 {
                    run.dir.migration_stop_delta();
                    base = run.dir.migration_export(now).unwrap();
                    run.dir.migration_start_delta().unwrap();
                }
                run.verify();
                run.check_queries();
            }
        }
    }
}
