//! A bind transaction holds the device gates from the first fresh sample through
//! activation. Later binders see resident allocations in the next sample and
//! only the remaining private commitments in the reservation book.
use crate::{
    KvBacking, KvPoolError, KvPoolSpec, Layouts,
    kv_pool::{RankAllocation, rank_allocation},
};
use keel_cuda::{Device, Driver, vmm_charge};
use keel_engine_protocol::{Coverage, KvKindSpec, KvRankSpec, MemoryOffer};
use parking_lot::Mutex;
use std::{
    collections::BTreeMap,
    sync::{Arc, LazyLock, Weak},
};

type Result<T> = std::result::Result<T, KvPoolError>;
type DeviceKey = Option<[u8; 16]>;
fn error(e: impl ToString) -> KvPoolError {
    KvPoolError::AutoSlots(e.to_string())
}

#[derive(Clone, Debug)]
pub struct MemoryPolicy {
    pub kv_cap: Option<u64>,
    pub node_reserve: u64,
    pub transport_reserve: u64,
    pub safety_margin: u64,
    pub min_pages: u32,
    pub max_pages: u32,
    pub rank_caps: BTreeMap<u32, u64>,
}
impl Default for MemoryPolicy {
    fn default() -> Self {
        Self {
            kv_cap: None,
            node_reserve: 0,
            transport_reserve: 0,
            safety_margin: 0,
            min_pages: 1,
            max_pages: u32::MAX,
            rank_caps: BTreeMap::new(),
        }
    }
}
impl MemoryPolicy {
    pub(crate) fn reserve(&self) -> Result<u64> {
        self.node_reserve
            .checked_add(self.transport_reserve)
            .and_then(|v| v.checked_add(self.safety_margin))
            .ok_or_else(|| error("node + transport + safety reserve overflow"))
    }
}
#[derive(Debug, Default, Clone)]
struct Budget {
    free: u64,
    pending: u64,
    peak: u64,
    reserve: u64,
    limit: u64,
}
impl Budget {
    fn prepare_headroom(&self) -> Option<u64> {
        self.free
            .checked_sub(self.pending)?
            .checked_sub(self.peak)?
            .checked_sub(self.reserve)
    }
}
struct Gate {
    bind: Mutex<()>,
    pending: Mutex<u64>,
}
static BOOK: LazyLock<Mutex<BTreeMap<DeviceKey, Weak<Gate>>>> = LazyLock::new(Default::default);
#[derive(Default)]
pub(crate) struct Reservation(Vec<(Arc<Gate>, u64)>);
impl Drop for Reservation {
    fn drop(&mut self) {
        for (g, n) in self.0.drain(..) {
            *g.pending.lock() -= n;
        }
    }
}

pub(crate) struct Allocation<'a> {
    pub uses_prepare_reserve: bool,
    pub segmented: Option<keel_engine_protocol::SegmentedRegionSpec>,
    pub kind: &'a KvKindSpec,
    pub rank: &'a KvRankSpec,
    pub slots: u32,
    pub layout: RankAllocation,
    pub backing: KvBacking,
    pub charge: u64,
}
impl Allocation<'_> {
    pub fn detail(&self) -> String {
        format!(
            "rank={} device={:?} kind={:?} requested={} charged={}",
            self.rank.rank, self.rank.gpu_uuid, self.kind.id, self.layout.total_len, self.charge
        )
    }
}

fn budgets(
    memory: &MemoryOffer,
    policy: &MemoryPolicy,
    samples: &BTreeMap<DeviceKey, (u64, u64)>,
    private: u64,
) -> Result<BTreeMap<DeviceKey, Budget>> {
    let mut budgets = BTreeMap::new();
    for r in &memory.ranks {
        let key = r.gpu_uuid;
        let &(fresh, pending) = samples.get(&key).ok_or_else(|| {
            error(format!(
                "rank {} device {key:?} missing fresh sample",
                r.rank
            ))
        })?;
        let b = budgets.entry(key).or_insert(Budget {
            free: fresh,
            peak: private,
            pending,
            reserve: policy.reserve()?,
            limit: 0,
        });
        b.free = b.free.min(r.free_bytes);
        b.peak = b
            .peak
            .checked_add(r.post_attach_live_peak_bytes)
            .ok_or_else(|| error(format!("rank {} device {key:?} peak overflow", r.rank)))?;
        b.limit = b
            .prepare_headroom()
            .ok_or_else(|| {
                error(format!(
                    "rank {} device {key:?} negative headroom {b:?}",
                    r.rank
                ))
            })?
            .min(policy.kv_cap.unwrap_or(u64::MAX));
    }
    Ok(budgets)
}

pub(crate) fn slots(kind: &KvKindSpec, n: u32, s: &KvPoolSpec) -> u32 {
    match kind.coverage {
        Coverage::EveryPage => n,
        Coverage::Boundary => s.boundary_slots,
        Coverage::Handoff => s.handoff_slots,
    }
}

fn candidate<'a>(
    kinds: &'a [KvKindSpec],
    memory: &MemoryOffer,
    s: &KvPoolSpec,
    b: &BTreeMap<DeviceKey, Budget>,
    backing: &[KvBacking],
    n: u32,
) -> Result<Vec<Allocation<'a>>> {
    let mut devices = BTreeMap::new();
    let mut ranks = BTreeMap::new();
    let mut list = Vec::new();
    for k in kinds {
        let count = k.physical_slots(slots(k, n, s));
        if count == 0 {
            return Err(error(format!("zero capacity for required kind {:?}", k.id)));
        }
        for r in &k.ranks {
            let m = memory
                .ranks
                .iter()
                .find(|m| m.rank == r.rank && m.gpu_uuid == r.gpu_uuid)
                .ok_or_else(|| {
                    error(format!(
                        "inventory mismatch for rank {} device {:?}",
                        r.rank, r.gpu_uuid
                    ))
                })?;
            let key = m.gpu_uuid;
            let layout = rank_allocation(k, r, count, s.align).map_err(|e| {
                error(format!(
                    "layout rank {} device {key:?} kind {:?} slots {count}: {e}",
                    r.rank, k.id
                ))
            })?;
            let backing = &backing[list.len()];
            let charge = if matches!(s.backing, KvBacking::CudaDevice { .. })
                && matches!(backing, KvBacking::SharedHost { .. })
            {
                // The transport region is pinned in host memory by the consuming rank.
                0
            } else {
                vmm_charge(layout.total_len, m.alloc_granularity).map_err(|e| {
                    error(format!(
                        "round rank {} device {key:?} kind {:?} logical {}: {e}",
                        r.rank, k.id, layout.total_len
                    ))
                })?
            };
            let a = Allocation {
                uses_prepare_reserve: false,
                segmented: None,
                rank: r,
                kind: k,
                slots: count,
                layout,
                backing: backing.clone(),
                charge,
            };
            for sum in [
                devices.entry(key).or_insert(0u64),
                ranks.entry(m.rank).or_insert(0u64),
            ] {
                *sum = sum
                    .checked_add(charge)
                    .ok_or_else(|| error(format!("sum overflow {}", a.detail())))?;
            }
            list.push(a);
        }
    }
    for a in &mut list {
        let key = a.rank.gpu_uuid;
        // An elastic Decode budget can spend the private peak required to
        // start an engine. Count all kinds and ranks sharing this device.
        a.uses_prepare_reserve = devices[&key] > b[&key].prepare_headroom().unwrap_or(0);
        if devices[&key] > b[&key].limit
            || s.memory
                .rank_caps
                .get(&a.rank.rank)
                .is_some_and(|&v| ranks[&a.rank.rank] > v)
        {
            return Err(error(format!(
                "fits({n}) device required={} budget={:?} rank totals={ranks:?} caps={:?} allocations={:?}",
                devices[&key],
                b[&key],
                s.memory.rank_caps,
                list.iter().map(Allocation::detail).collect::<Vec<_>>()
            )));
        }
    }
    Ok(list)
}

fn plan<'a>(
    kinds: &'a [KvKindSpec],
    m: &MemoryOffer,
    s: &KvPoolSpec,
    b: &BTreeMap<DeviceKey, Budget>,
    layouts: &Layouts,
) -> Result<(u32, Vec<Allocation<'a>>)> {
    // All capacity probes and the final binding use identical per-rank placement.
    let backing: Vec<_> = kinds
        .iter()
        .flat_map(|kind| &kind.ranks)
        .map(|rank| s.backing.for_rank(rank, layouts))
        .collect();
    let fit = |n| candidate(kinds, m, s, b, &backing, n);
    if !kinds.iter().any(|k| k.coverage == Coverage::EveryPage) {
        return Ok((0, fit(0)?));
    }
    let mut lo = s.memory.min_pages.max(1);
    let mut hi = s.memory.max_pages;
    for k in kinds.iter().filter(|k| k.coverage == Coverage::EveryPage) {
        if let Some(bytes) = k.schema.arena_bytes {
            if k.schema.align == 0 || k.schema.max_object_bytes == 0 {
                return Err(error("zero arena alignment or object size"));
            }
            let stride = k
                .schema
                .max_object_bytes
                .checked_next_multiple_of(k.schema.align)
                .ok_or(KvPoolError::Size)?;
            let descriptors =
                u32::try_from(bytes.div_ceil(stride)).map_err(|_| KvPoolError::Size)?;
            lo = lo.max(descriptors);
            if s.every_page_slots == 0 {
                hi = hi.min(descriptors);
            }
        }
    }
    if hi < lo {
        return Err(error("empty page capacity interval"));
    }
    if s.every_page_slots != 0 {
        let n = s.every_page_slots;
        if !(lo..=hi).contains(&n) {
            return Err(error(format!("N={n} outside {lo}..={hi}")));
        }
        return Ok((n, fit(n)?));
    }
    // Host allocations have zero device charge. A device-only free-memory
    // sample cannot bound the number of host pages, even in a mixed pool.
    if hi == u32::MAX
        && matches!(s.backing, KvBacking::CudaDevice { .. })
        && kinds
            .iter()
            .filter(|k| k.coverage == Coverage::EveryPage)
            .flat_map(|k| &k.ranks)
            .any(|r| matches!(s.backing.for_rank(r, layouts), KvBacking::SharedHost { .. }))
    {
        return Err(error(
            "host-backed pages in a device pool need a finite page limit",
        ));
    }
    let mut best = fit(lo)?;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        match fit(mid) {
            Ok(a) => {
                lo = mid;
                best = a
            }
            Err(_) => hi = mid - 1,
        }
    }
    Ok((lo, best))
}

fn elastic_plan<'a>(
    kinds: &'a [KvKindSpec],
    m: &MemoryOffer,
    s: &KvPoolSpec,
    b: &BTreeMap<DeviceKey, Budget>,
    layouts: &Layouts,
) -> Result<(u32, Vec<Allocation<'a>>)> {
    let caps = s
        .prefill_available_kv_bytes
        .zip(s.decode_available_kv_bytes)
        .filter(|(p, d)| d > p);
    if caps.is_none() && s.elastic_base_slots.is_none() {
        return plan(kinds, m, s, b, layouts);
    }
    let mut base_budget = b.clone();
    let mut total_budget = b.clone();
    if let Some((p, d)) = caps {
        for (key, v) in &mut base_budget {
            let free = v
                .free
                .checked_sub(v.pending)
                .and_then(|n| n.checked_sub(v.reserve))
                .ok_or_else(|| error("negative elastic KV headroom"))?;
            v.limit = p.min(
                free.checked_sub(v.peak)
                    .ok_or_else(|| error("negative elastic base headroom"))?,
            );
            total_budget.get_mut(key).ok_or(KvPoolError::Size)?.limit = d.min(free);
        }
    }
    let (total, trial) = plan(kinds, m, s, &total_budget, layouts)?;
    let base = if let Some(base) = s.elastic_base_slots {
        base
    } else {
        let mut auto = s.clone();
        auto.every_page_slots = 0;
        plan(kinds, m, &auto, &base_budget, layouts)?.0.min(total)
    };
    let granularity = |a: &Allocation<'_>| {
        if matches!(a.backing, KvBacking::SharedHost { .. }) {
            1
        } else {
            m.ranks
                .iter()
                .find(|r| r.rank == a.rank.rank)
                .unwrap()
                .alloc_granularity
        }
    };
    let every = |a: &&Allocation<'_>| a.kind.coverage == Coverage::EveryPage;
    let step = crate::layout::slot_granularity(trial.iter().filter(every).flat_map(|a| {
        let g = granularity(a);
        let groups = a.kind.schema.rank_groups.len().max(1) as u64;
        a.layout
            .placements
            .iter()
            .map(move |p| (p.stride, g, groups))
    }))
    .ok_or(KvPoolError::Size)?;
    let (base, total) = (base / step * step, total / step * step);
    if base < s.memory.min_pages.max(1) || base > total {
        return Err(error("invalid aligned elastic slot range"));
    }
    let mut exact = s.clone();
    exact.every_page_slots = base;
    plan(kinds, m, &exact, &base_budget, layouts)?;
    exact.every_page_slots = total;
    let (_, mut list) = plan(kinds, m, &exact, &total_budget, layouts)?;
    if base < total {
        for a in &mut list {
            if a.kind.coverage != Coverage::EveryPage {
                continue;
            }
            if a.kind.schema.storage == keel_engine_protocol::CacheStorage::Span {
                return Err(error("elastic pages require fixed strides"));
            }
            let base_slots = a.kind.physical_slots(base);
            let ext_slots = a.slots.checked_sub(base_slots).ok_or(KvPoolError::Size)?;
            let mut planes = Vec::new();
            let mut base_alloc_len = 0u64;
            let mut ext_alloc_len = 0u64;
            for p in &a.layout.placements {
                let packed = matches!(a.rank.layout, crate::planning::KvLayout::SlotMajor);
                if packed && !planes.is_empty() {
                    break;
                }
                let base_len = p
                    .stride
                    .checked_mul(u64::from(base_slots))
                    .ok_or(KvPoolError::Size)?;
                let ext_len = p
                    .stride
                    .checked_mul(u64::from(ext_slots))
                    .ok_or(KvPoolError::Size)?;
                base_alloc_len = base_alloc_len
                    .checked_add(base_len)
                    .ok_or(KvPoolError::Size)?;
                ext_alloc_len = ext_alloc_len
                    .checked_add(ext_len)
                    .ok_or(KvPoolError::Size)?;
                planes.push(keel_engine_protocol::PlaneSpan {
                    va_offset: if packed { 0 } else { p.base },
                    base_len,
                    ext_len,
                });
            }
            a.segmented = Some(keel_engine_protocol::SegmentedRegionSpec {
                base_slots,
                total_slots: a.slots,
                granularity: granularity(a),
                ext_initially_mapped: false,
                base_alloc_len,
                ext_alloc_len,
                planes,
            });
        }
    }
    Ok((total, list))
}

pub(crate) fn transaction<T>(
    kinds: &[KvKindSpec],
    memory: &MemoryOffer,
    s: &KvPoolSpec,
    private: u64,
    fresh_layouts: Option<&Layouts>,
    bind: impl FnOnce(u32, Vec<Allocation<'_>>, Option<&Arc<Driver>>) -> Result<T>,
) -> Result<(T, Reservation)> {
    if memory.ranks.is_empty() {
        return Err(error("missing rank memory inventory"));
    }
    let mut gates = BTreeMap::new();
    let mut m = memory.clone();
    let mut seen = std::collections::HashSet::new();
    for r in &m.ranks {
        if !seen.insert(r.rank) {
            return Err(error("duplicate memory rank"));
        }
        let mut book = BOOK.lock();
        let gate = book.entry(r.gpu_uuid).or_default();
        let live = gate.upgrade().unwrap_or_else(|| {
            Arc::new(Gate {
                bind: Mutex::new(()),
                pending: Mutex::new(0),
            })
        });
        *gate = Arc::downgrade(&live);
        gates.insert(r.gpu_uuid, live);
    }
    let _locks: Vec<_> = gates.values().map(|g| g.bind.lock()).collect();
    let driver = matches!(s.backing, KvBacking::CudaDevice { .. })
        .then(|| Driver::load(None))
        .transpose()?;
    let mut samples = BTreeMap::new();
    let mut devices = BTreeMap::new();
    for (&key, g) in &gates {
        let free = if let Some(d) = &driver {
            let uuid = key.ok_or_else(|| error("device allocation requires UUID"))?;
            let ord = d
                .device_ordinal_by_uuid(&uuid)?
                .ok_or_else(|| error(format!("unknown UUID {uuid:?}")))?;
            let dev = Device::open(d, ord)?;
            let free = dev.free_bytes()?;
            devices.insert(key, dev);
            free
        } else {
            // Host-only peers can supply the synchronized free sample per rank.
            let host = m.host_free_bytes.unwrap_or(u64::MAX);
            let mut info = std::mem::MaybeUninit::<libc::sysinfo>::uninit();
            // SAFETY: sysinfo fills the entire structure on success.
            let physical = unsafe {
                if libc::sysinfo(info.as_mut_ptr()) != 0 {
                    return Err(error("sysinfo"));
                }
                info.assume_init()
            };
            let fresh = physical
                .freeram
                .checked_mul(u64::from(physical.mem_unit))
                .ok_or(KvPoolError::Size)?;
            if matches!(s.backing, KvBacking::SharedHost { lock: true, .. }) {
                host.min(fresh).min(
                    m.pinned_free_bytes
                        .ok_or_else(|| error("missing pinned RAM budget"))?,
                )
            } else {
                host.min(fresh)
            }
        };
        samples.insert(key, (free, *g.pending.lock()));
    }
    for r in &mut m.ranks {
        if let KvBacking::CudaDevice { gpu_direct_rdma } = s.backing {
            if gpu_direct_rdma && !r.supports_gpudirect {
                return Err(error(format!("rank {} lacks GPUDirect", r.rank)));
            }
            r.alloc_granularity = devices[&r.gpu_uuid].shareable_granularity(gpu_direct_rdma)?;
        }
    }
    let b = budgets(&m, &s.memory, &samples, private)?;
    let (n, list) = if let Some(layouts) = fresh_layouts {
        elastic_plan(kinds, &m, s, &b, layouts)?
    } else {
        (0, vec![])
    };
    let mut reservation = Reservation::default();
    for (key, budget) in &b {
        let gate = gates[key].clone();
        let bytes = budget.peak + budget.reserve;
        *gate.pending.lock() += bytes;
        reservation.0.push((gate, bytes));
    }
    let details = list.iter().map(Allocation::detail).collect::<Vec<_>>();
    let result = bind(n, list, driver.as_ref()).map_err(|e| {
        error(format!(
            "bind/prepare {e}; devices {b:?} allocations {details:?}"
        ))
    })?;
    Ok((result, reservation))
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_engine_mock::MockConfig;
    use keel_engine_protocol::{KvLayout, SessionId};

    #[test]
    fn elastic_budgets_and_planes_keep_wide_byte_counts() {
        let mut offer = MockConfig {
            ranks: 1,
            slot_bytes: 16384,
            has_boundary: false,
            has_handoff: false,
            ..Default::default()
        }
        .offer(SessionId::generate());
        let rank = &mut offer.memory.ranks[0];
        rank.alloc_granularity = 1 << 20;
        let key = rank.gpu_uuid;
        let spec = KvPoolSpec {
            every_page_slots: 0,
            prefill_available_kv_bytes: Some(8 << 30),
            decode_available_kv_bytes: Some(16 << 30),
            ..Default::default()
        };
        let layouts = Layouts::default();
        let run = |b| {
            elastic_plan(
                &offer.kv_kinds,
                &offer.memory,
                &spec,
                &BTreeMap::from([(key, b)]),
                &layouts,
            )
        };
        let mut b = Budget {
            free: 17 << 30,
            peak: 8 << 30,
            reserve: 1 << 30,
            ..Default::default()
        };
        let (slots, list) = run(b.clone()).unwrap();
        assert_eq!(slots, 1 << 20);
        let seg = list[0].segmented.as_ref().unwrap();
        assert_eq!((seg.base_alloc_len, seg.ext_alloc_len), (8 << 30, 8 << 30));
        b.free = 8 << 30;
        assert!(run(b.clone()).is_err());
        b.pending = b.free;
        assert!(run(b).is_err());
        let mut kinds = offer.kv_kinds.clone();
        kinds[0].schema.arena_bytes = Some(4096);
        for (align, size) in [(0, 64), (64, 0)] {
            kinds[0].schema.align = align;
            kinds[0].schema.max_object_bytes = size;
            assert!(plan(&kinds, &offer.memory, &spec, &BTreeMap::new(), &layouts).is_err());
        }
    }

    #[test]
    fn segmented_budget_reserves_prepare_peak_only_for_the_base() {
        let mut offer = MockConfig {
            ranks: 1,
            slot_bytes: 64,
            has_handoff: false,
            has_boundary: false,
            ..Default::default()
        }
        .offer(SessionId::generate());
        let m = &mut offer.memory.ranks[0];
        m.alloc_granularity = 256;
        m.free_bytes = 4096;
        m.post_attach_live_peak_bytes = 2048;
        let spec = KvPoolSpec {
            every_page_slots: 0,
            prefill_available_kv_bytes: Some(1800),
            decode_available_kv_bytes: Some(3900),
            backing: KvBacking::CudaDevice {
                gpu_direct_rdma: false,
            },
            ..Default::default()
        };
        let samples = BTreeMap::from([(m.gpu_uuid, (4096, 0))]);
        let budget = budgets(&offer.memory, &spec.memory, &samples, 0).unwrap();
        let (_, list) = elastic_plan(
            &offer.kv_kinds,
            &offer.memory,
            &spec,
            &budget,
            &Layouts::default(),
        )
        .unwrap();
        let s = list[0].segmented.as_ref().unwrap();
        assert!(list[0].uses_prepare_reserve);
        assert_eq!((s.base_slots, s.total_slots), (28, 60));
        assert_eq!((s.base_alloc_len, s.ext_alloc_len), (1792, 2048));
        assert!(!s.ext_initially_mapped);
        let mut roomy = budget;
        roomy.get_mut(&offer.memory.ranks[0].gpu_uuid).unwrap().free = 8192;
        let (_, list) = elastic_plan(
            &offer.kv_kinds,
            &offer.memory,
            &spec,
            &roomy,
            &Layouts::default(),
        )
        .unwrap();
        assert!(list[0].segmented.is_some());
        assert!(!list[0].uses_prepare_reserve);
    }
    #[test]
    fn sparse_rank_limits_charge_only_declared_views_and_reserve_all_private_peaks() {
        let mut offer = MockConfig {
            ranks: 4,
            state_ranks: vec![vec![1, 3], vec![0], vec![1]],
            slot_bytes: 64,
            ..Default::default()
        }
        .offer(SessionId::generate());
        for m in &mut offer.memory.ranks {
            m.alloc_granularity = 64;
            m.free_bytes = 4096;
        }
        offer.memory.ranks[2].post_attach_live_peak_bytes = 256;
        let samples = BTreeMap::from([(None, (4096, 0))]);
        let mut spec = KvPoolSpec {
            every_page_slots: 0,
            boundary_slots: 4,
            handoff_slots: 2,
            ..Default::default()
        };
        spec.memory.rank_caps = BTreeMap::from([(0, 256), (1, 768), (2, 0), (3, 2048)]);
        let budget = budgets(&offer.memory, &spec.memory, &samples, 0).unwrap();
        let layouts = Layouts::default();
        let plan_slots = |s: &KvPoolSpec| {
            plan(&offer.kv_kinds, &offer.memory, s, &budget, &layouts).map(|(n, _)| n)
        };
        // Rank 1 has room for two handoff slots plus ten pages.
        assert_eq!(plan_slots(&spec).unwrap(), 10);
        spec.memory.rank_caps.clear();
        // Shared budget admits (4096 - 256 - 6 * 64) / (2 * 64) pages.
        assert_eq!(plan_slots(&spec).unwrap(), 27);
        spec.memory.rank_caps.insert(0, 255);
        assert!(plan_slots(&spec).is_err());
    }

    #[test]
    fn host_exchange_slots_do_not_reduce_device_page_capacity() {
        let mut o = MockConfig {
            ranks: 1,
            has_handoff: true,
            has_boundary: false,
            slot_bytes: 64,
            ..Default::default()
        }
        .offer(SessionId::generate());
        let m = &mut o.memory.ranks[0];
        m.free_bytes = 4096;
        m.alloc_granularity = 64;
        m.post_attach_live_peak_bytes = 0;
        let samples = BTreeMap::from([(m.gpu_uuid, (4096, 0))]);
        let mut s = KvPoolSpec {
            every_page_slots: 0,
            handoff_slots: 1,
            backing: KvBacking::CudaDevice {
                gpu_direct_rdma: true,
            },
            ..Default::default()
        };
        let b = budgets(&o.memory, &s.memory, &samples, 0).unwrap();
        let handoff = o
            .kv_kinds
            .iter_mut()
            .find(|k| k.coverage == Coverage::Handoff)
            .unwrap();
        handoff.ranks[0].packing = "metadata".into();
        let layouts = Layouts::default();
        layouts
            .register_packings([(
                "metadata",
                crate::KvPacking::new(crate::PackingBacking::Host),
            )])
            .unwrap();
        let (n, allocations) = plan(&o.kv_kinds, &o.memory, &s, &b, &layouts).unwrap();
        assert_eq!(n, 64);
        assert_eq!(allocations.last().unwrap().charge, 0);
        s.handoff_slots = 512;
        let (larger, allocations) = plan(&o.kv_kinds, &o.memory, &s, &b, &layouts).unwrap();
        assert_eq!(larger, n);
        assert_eq!(allocations.last().unwrap().slots, 512);
        assert!(matches!(
            allocations[0].backing,
            KvBacking::CudaDevice { .. }
        ));
        o.kv_kinds[0].ranks[0].packing = "metadata".into();
        assert!(plan(&o.kv_kinds, &o.memory, &s, &b, &layouts).is_err());
        s.memory.max_pages = 73;
        assert_eq!(
            plan(&o.kv_kinds, &o.memory, &s, &b, &layouts).unwrap().0,
            73
        );
    }

    #[test]
    fn exact_search_matches_enumeration_on_shared_and_distinct_devices() {
        for shared in [false, true] {
            for layout in [KvLayout::SlotMajor, KvLayout::LayerMajor] {
                for granularity in [1u64, 32, 96, 256] {
                    let mut o = MockConfig {
                        ranks: 2,
                        slot_bytes: 66,
                        layout,
                        ..Default::default()
                    }
                    .offer(SessionId::generate());
                    let mut samples = BTreeMap::new();
                    for (i, m) in o.memory.ranks.iter_mut().enumerate() {
                        let device = Some([if shared { 1 } else { i as u8 }; 16]);
                        m.gpu_uuid = device;
                        m.free_bytes = [7901, 5100][i];
                        m.post_attach_live_peak_bytes = 120;
                        m.alloc_granularity = granularity;
                        samples.insert(device, (6000, 40));
                        for k in &mut o.kv_kinds {
                            k.ranks[i].gpu_uuid = device;
                        }
                    }
                    for cap in [700, 1687, 3040, 5500] {
                        let mut s = KvPoolSpec {
                            every_page_slots: 0,
                            align: 16,
                            boundary_slots: 2,
                            handoff_slots: 1,
                            ..Default::default()
                        };
                        s.memory.max_pages = 64;
                        s.memory.kv_cap = Some(cap);
                        s.memory.safety_margin = 40;
                        s.memory.node_reserve = 8;
                        s.memory.transport_reserve = 12;
                        let b = budgets(&o.memory, &s.memory, &samples, 0).unwrap();
                        assert_eq!(b.len(), if shared { 1 } else { 2 });
                        let expected = (1..=64).rev().find(|&n| {
                            let stride = if layout == KvLayout::SlotMajor {
                                80u64
                            } else {
                                96
                            };
                            let per_rank = [n, 2, 1]
                                .into_iter()
                                .map(|slots| {
                                    (stride * u64::from(slots)).next_multiple_of(granularity)
                                })
                                .sum::<u64>();
                            if shared {
                                per_rank * 2 <= cap.min(5100 - 240 - 40 - 60)
                            } else {
                                per_rank <= cap.min(5100 - 120 - 40 - 60)
                            }
                        });
                        assert_eq!(
                            plan(&o.kv_kinds, &o.memory, &s, &b, &Layouts::default())
                                .ok()
                                .map(|x| x.0),
                            expected
                        );
                        if let Some(n) = expected {
                            s.every_page_slots = n;
                            assert!(
                                plan(&o.kv_kinds, &o.memory, &s, &b, &Layouts::default()).is_ok()
                            );
                            s.every_page_slots = n + 1;
                            assert!(
                                plan(&o.kv_kinds, &o.memory, &s, &b, &Layouts::default()).is_err()
                            );
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn arithmetic_and_rank_caps_fail_closed() {
        let mut o = MockConfig::default().offer(SessionId::generate());
        let mut s = KvPoolSpec::default();
        let samples = BTreeMap::from([(None, (1 << 20, 42))]);
        let b = budgets(&o.memory, &s.memory, &samples, 8).unwrap();
        s.memory.rank_caps.insert(0, 1);
        assert!(plan(&o.kv_kinds, &o.memory, &s, &b, &Layouts::default()).is_err());
        s.memory.rank_caps.clear();
        o.kv_kinds[0].ranks[0].slot_bytes = u64::MAX;
        assert!(plan(&o.kv_kinds, &o.memory, &s, &b, &Layouts::default()).is_err());
        o.memory.ranks[0].post_attach_live_peak_bytes = u64::MAX;
        assert!(budgets(&o.memory, &s.memory, &samples, 8).is_err());
        assert!(budgets(&o.memory, &s.memory, &samples, 0).is_err());
        assert!(keel_cuda::vmm_charge(u64::MAX, 2).is_err());
        assert!(keel_cuda::vmm_charge(7, 0).is_err());
    }
    #[test]
    fn explicit_arena_keeps_independent_descriptors_and_grouped_rows_round_up() {
        let mut o = MockConfig {
            ranks: 2,
            has_boundary: false,
            has_handoff: false,
            variable_pages: true,
            arena_bytes: Some(264),
            ..Default::default()
        }
        .offer(SessionId::generate());
        let mut s = KvPoolSpec::default();
        s.memory.kv_cap = Some(528);
        let b = budgets(
            &o.memory,
            &s.memory,
            &BTreeMap::from([(None, (8192, 0))]),
            0,
        )
        .unwrap();
        assert_eq!(
            plan(&o.kv_kinds, &o.memory, &s, &b, &Layouts::default())
                .unwrap()
                .1[0]
                .layout
                .total_len,
            264
        );
        s.every_page_slots = 2;
        assert!(plan(&o.kv_kinds, &o.memory, &s, &b, &Layouts::default()).is_err());
        o = MockConfig {
            ranks: 2,
            has_boundary: false,
            has_handoff: false,
            page_groups: vec![vec![0], vec![1]],
            ..Default::default()
        }
        .offer(SessionId::generate());
        s.every_page_slots = 0;
        assert_eq!(
            plan(&o.kv_kinds, &o.memory, &s, &b, &Layouts::default())
                .unwrap()
                .0,
            4
        );
    }
}
