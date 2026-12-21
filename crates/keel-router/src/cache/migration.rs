//! Live cache state for a model-selected master handoff. The caller owns
//! the cut and supplies the same monotonic origin for every directory.

use super::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error as _};
use std::{hash::Hash, time::Instant};

#[derive(Clone, Copy)]
enum Capture {
    Base,
    Delta,
}

impl Capture {
    fn version(self) -> &'static [u8] {
        match self {
            Self::Base => b"KCC\x01",
            Self::Delta => b"KCD\x01",
        }
    }
}

#[derive(Serialize, Deserialize)]
struct Image<D> {
    next_region_id: u32,
    next_pool_id: u32,
    next_id: u64,
    min_frontier_branch_tokens: u32,
    has_eviction_factory: bool,
    #[serde(with = "ordered")]
    extent_bases: HashMap<RegionId, u32>,
    #[serde(with = "ordered")]
    pools: HashMap<PoolId, (u32, pages::PoolId)>,
    #[serde(with = "ordered")]
    frontier_moves: HashMap<TicketId, (u32, NodeId, pages::FrontierMoveId)>,
    domains: D,
}

impl ClusterCache {
    pub(crate) fn migration_workspace(&self, rep: &crate::ReplicaState) -> bool {
        let Some(&(idx, pool)) = self.global_to_native_pool.get(&rep.workspace_pool) else {
            return false;
        };
        let dom = &self.domains[idx];
        dom.domain == rep.domain
            && dom.pool_classes.get(pool.0 as usize) == Some(&pages::PoolClass::Workspace)
            && dom
                .pool_regions
                .get(&rep.workspace_pool)
                .is_some_and(|regions| regions.iter().map(|(_, id)| id).eq(&rep.workspace_regions))
    }

    pub(crate) fn migration_grant(&self, lease: LeaseId) -> Option<(PoolId, Option<TicketId>)> {
        let &idx = self.lease_to_domain.get(&lease)?;
        let dom = &self.domains[idx];
        let view = dom.dir.lease(*dom.leases.get(&lease)?)?;
        let pool = *self.native_to_global_pool.get(&(idx, view.workspace()))?;
        let load = view
            .ticket()
            .and_then(|t| dom.pending_loads.get(&t).copied());
        Some((pool, load))
    }

    pub(crate) fn migration_pin_domain(&self, pin: PinId) -> Option<&CacheDomain> {
        Some(&self.domains[*self.pin_to_domain.get(&pin)?].domain)
    }

    pub(crate) fn migration_pin_count(&self) -> usize {
        self.pin_to_domain.len()
    }

    pub(crate) fn migration_withdrawn_lease(&self, id: LeaseId) -> bool {
        let Some(&idx) = self.lease_to_domain.get(&id) else {
            return false;
        };
        let dom = &self.domains[idx];
        dom.leases
            .get(&id)
            .and_then(|&l| dom.dir.lease(l))
            .is_some_and(|view| {
                view.broken()
                    && !self
                        .native_to_global_pool
                        .contains_key(&(idx, view.workspace()))
            })
    }

    /// Export metadata, outstanding grants and complete native directories.
    /// Physical KV storage and the deployment's policy factory stay local.
    pub fn migration_export(&self, now: Instant) -> Result<Vec<u8>, String> {
        self.encode_cache(Capture::Base, now)
    }

    /// Begin tracking in the same owner turn as the successful base export.
    /// The caller must hold the layout fixed until capture ends.
    pub fn migration_start_delta(&mut self) -> Result<(), String> {
        for idx in 0..self.domains.len() {
            if let Err(error) = self.domains[idx].dir.migration_start_delta() {
                for started in &mut self.domains[..idx] {
                    started.dir.migration_stop_delta();
                }
                return Err(error);
            }
        }
        Ok(())
    }

    /// Return the cumulative changes since the base using its time reference.
    /// Reading the changes does not reset the native dirty sets.
    pub fn migration_delta(&self, origin: Instant) -> Result<Vec<u8>, String> {
        self.encode_cache(Capture::Delta, origin)
    }

    /// Release tracking state after commit, abort or a failed export.
    pub fn migration_stop_delta(&mut self) {
        for dom in &mut self.domains {
            dom.dir.migration_stop_delta();
        }
    }

    /// Prefix and router metadata shared by synchronous and deferred export.
    /// Each native directory and its length follow in domain order.
    pub(super) fn migration_header(&self, full: bool) -> Result<Vec<u8>, String> {
        u32::try_from(self.domains.len()).map_err(|_| "too many cache domains")?;
        let image = Image {
            next_region_id: self.next_region_id,
            next_pool_id: self.next_pool_id,
            next_id: self.next_id,
            min_frontier_branch_tokens: self.min_frontier_branch_tokens,
            has_eviction_factory: self.eviction.is_some(),
            extent_bases: self.extent_bases.clone(),
            pools: self
                .global_to_native_pool
                .iter()
                .map(|(&id, &(i, pool))| (id, (i as u32, pool)))
                .collect(),
            frontier_moves: self
                .frontier_moves
                .iter()
                .map(|(&id, &(i, node, grant))| (id, (i as u32, node, grant)))
                .collect(),
            domains: &self.domains,
        };
        let capture = if full { Capture::Base } else { Capture::Delta };
        let mut data = capture.version().to_vec();
        postcard::to_io(&image, &mut data).map_err(|e| format!("encode cluster cache: {e}"))?;
        Ok(data)
    }

    fn encode_cache(&self, capture: Capture, now: Instant) -> Result<Vec<u8>, String> {
        let mut data = self.migration_header(matches!(capture, Capture::Base))?;
        // Patch lengths in place so the largest part of the image never needs
        // a second full-size allocation for an intermediate serialized directory.
        for dom in &self.domains {
            let offset = data.len();
            data.extend_from_slice(&[0; 8]);
            match capture {
                Capture::Base => dom.dir.migration_export_to(now, &mut data)?,
                Capture::Delta => data.extend_from_slice(&dom.dir.migration_delta(now)?),
            }
            let size = (data.len() - offset - 8) as u64;
            data[offset..offset + 8].copy_from_slice(&size.to_le_bytes());
        }
        Ok(data)
    }

    /// Stage a replacement without firing effects. The host must verify the
    /// policy binding, worker inventory and external references before activation.
    pub fn migration_import(&mut self, data: &[u8], now: Instant) -> Result<(), String> {
        self.restore_cache(Capture::Base, data, now)
    }

    /// Apply one cumulative delta to a private, passive shadow of the matching
    /// base, with the target reference used for base import. Native directories
    /// are consumed in place. Discard the entire shadow on any error.
    pub fn migration_apply_delta(&mut self, bytes: &[u8], origin: Instant) -> Result<(), String> {
        self.restore_cache(Capture::Delta, bytes, origin)
    }

    fn restore_cache(&mut self, capture: Capture, data: &[u8], now: Instant) -> Result<(), String> {
        let data = data
            .strip_prefix(capture.version())
            .ok_or("unsupported cluster cache schema")?;
        let (image, mut tail): (Image<Vec<DomainCache>>, _) =
            postcard::take_from_bytes(data).map_err(|e| format!("decode cluster cache: {e}"))?;
        if image.has_eviction_factory != self.eviction.is_some() {
            return Err("cache eviction policy binding mismatch".into());
        }
        if matches!(image.next_id, 0 | u64::MAX)
            || matches!(image.next_pool_id, 0 | u32::MAX)
            || matches!(image.next_region_id, 0 | u32::MAX)
        {
            return Err("invalid cache allocator".into());
        }
        if matches!(capture, Capture::Delta) {
            self.check_delta_base(&image)?;
        }
        let mut staged = ClusterCache {
            eviction: self.eviction.clone(),
            extent_bases: image.extent_bases,
            next_region_id: image.next_region_id,
            next_pool_id: image.next_pool_id,
            next_id: image.next_id,
            min_frontier_branch_tokens: image.min_frontier_branch_tokens,
            ..Self::new()
        };
        let mut ids = HashSet::new();
        let mut claim = |id| {
            if id == 0 || id >= image.next_id || !ids.insert(id) {
                return Err("duplicate or invalid cache grant ID");
            }
            Ok(())
        };
        for (idx, mut cache) in image.domains.into_iter().enumerate() {
            let (size, rest) = tail
                .split_first_chunk::<8>()
                .ok_or("missing cache directory")?;
            let size = usize::try_from(u64::from_le_bytes(*size))
                .map_err(|_| "cache directory too large")?;
            let (directory, rest) = rest
                .split_at_checked(size)
                .ok_or("truncated cache directory")?;
            tail = rest;
            if cache.domain.page_tokens == 0
                || cache.domain.kinds.len() > 64
                || staged
                    .domain_index
                    .insert(cache.domain.clone(), idx)
                    .is_some()
            {
                return Err("invalid or duplicate cache domain".into());
            }
            match capture {
                Capture::Base => {
                    cache.dir = Self::empty_directory(&cache.domain, staged.eviction.as_ref());
                    cache.dir.migration_import(directory, now)?;
                }
                Capture::Delta => {
                    std::mem::swap(&mut cache.dir, &mut self.domains[idx].dir);
                    cache.dir.migration_apply_delta(directory, now)?;
                }
            }
            cache.rebuild_grants()?;
            for (native, &region) in cache.regions.0.iter().enumerate() {
                let Some(global) = region else { continue };
                let native =
                    pages::RegionId(u32::try_from(native).map_err(|_| "invalid native region")?);
                if global.0 == 0
                    || global.0 >= staged.next_region_id
                    || cache.dir.region_kind(native).is_none()
                    || staged
                        .global_to_native_region
                        .insert(global, (idx, native))
                        .is_some()
                {
                    return Err("invalid cache region mapping".into());
                }
            }
            for &id in cache.leases.keys() {
                claim(id.0)?;
                staged.lease_to_domain.insert(id, idx);
            }
            for &id in cache.pins.keys() {
                claim(id.0)?;
                staged.pin_to_domain.insert(id, idx);
            }
            for &id in cache
                .load_tickets
                .keys()
                .chain(cache.sub_ticket_to_barrier.keys())
            {
                claim(id.0)?;
                staged.ticket_to_domain.insert(id, idx);
            }
            for &id in cache.move_barriers.keys() {
                claim(id)?;
            }
            staged.domains.push(cache);
        }
        if !tail.is_empty() {
            return Err("trailing cluster cache bytes".into());
        }
        for (id, (idx, node, grant)) in image.frontier_moves {
            if idx as usize >= staged.domains.len() {
                return Err("unknown frontier move domain".into());
            }
            claim(id.0)?;
            staged
                .frontier_moves
                .insert(id, (idx as usize, node, grant));
        }
        for (id, (idx, native)) in image.pools {
            let idx = idx as usize;
            let dom = staged.domains.get(idx).ok_or("unknown cache pool domain")?;
            if id.0 == 0
                || id.0 >= staged.next_pool_id
                || native.0 as usize >= dom.pool_classes.len()
                || dom.dir.migration_pool_class(native) != Some(dom.pool_classes[native.0 as usize])
                || !dom.pool_regions.contains_key(&id)
                || staged
                    .native_to_global_pool
                    .insert((idx, native), id)
                    .is_some()
            {
                return Err("invalid cache pool mapping".into());
            }
            staged.global_to_native_pool.insert(id, (idx, native));
        }
        staged.validate_layout()?;
        *self = staged;
        Ok(())
    }

    fn check_delta_base(&self, image: &Image<Vec<DomainCache>>) -> Result<(), String> {
        if image.next_id < self.next_id {
            return Err("cache grant allocator moved backwards".into());
        }
        if image.next_region_id != self.next_region_id
            || image.next_pool_id != self.next_pool_id
            || image.min_frontier_branch_tokens != self.min_frontier_branch_tokens
            || image.extent_bases != self.extent_bases
            || image.pools.len() != self.global_to_native_pool.len()
            || image.pools.iter().any(|(id, &(idx, pool))| {
                self.global_to_native_pool.get(id) != Some(&(idx as usize, pool))
            })
            || image.domains.len() != self.domains.len()
            || !self
                .domains
                .iter()
                .zip(&image.domains)
                .all(|(base, delta)| base.same_layout(delta))
        {
            return Err("cache layout changed during capture".into());
        }
        Ok(())
    }

    fn validate_layout(&self) -> Result<(), String> {
        if self
            .extent_bases
            .keys()
            .any(|r| !self.global_to_native_region.contains_key(r))
        {
            return Err("unknown cache extent region".into());
        }
        for (idx, dom) in self.domains.iter().enumerate() {
            if dom
                .contracts
                .iter()
                .any(|caps| caps.validate().is_err() || CacheDomain::of(caps) != dom.domain)
                || (!dom.arenas.is_empty() && dom.arenas.len() != dom.domain.kinds.len())
                || dom.arenas.iter().flatten().any(|cfg| {
                    cfg.align == 0
                        || cfg.max == 0
                        || cfg.max.checked_next_multiple_of(cfg.align) != Some(cfg.stride)
                })
            {
                return Err("cache domain layout mismatch".into());
            }
            let region = |&(kind, id): &(KindId, RegionId)| {
                let native = self
                    .resolve_native_region(idx, id)
                    .map_err(|_| "unknown cache region")?;
                if dom.dir.region_kind(native) != Some(pages::KindId(kind.0)) {
                    return Err("cache region kind mismatch");
                }
                Ok(native)
            };
            for (&pool, members) in &dom.pool_regions {
                self.resolve_native_pool(idx, pool)
                    .map_err(|_| "unknown cache pool")?;
                for member in members {
                    region(member)?;
                }
            }
            for (&pool, desc) in &dom.frontier_pools {
                let frontiers = dom.dir.frontiers();
                let stats = frontiers.pool_stats(pool).ok_or("missing frontier pool")?;
                let regions = frontiers
                    .pool_regions(pool)
                    .ok_or("missing frontier regions")?;
                if stats.node.0 != desc.node.0
                    || stats.tier != desc.tier
                    || stats.capacity_groups != desc.groups
                    || stats.group_bytes != desc.group_bytes
                {
                    return Err("frontier pool layout mismatch".into());
                }
                for member in desc.snapshot_regions.iter().chain(&desc.tail_regions) {
                    if !regions.contains(&region(member)?) {
                        return Err("frontier pool region mismatch".into());
                    }
                }
            }
        }
        Ok(())
    }
}

impl DomainCache {
    fn same_layout(&self, other: &Self) -> bool {
        self.domain == other.domain
            && self.regions.0 == other.regions.0
            && self.pool_classes == other.pool_classes
            && self.pool_regions == other.pool_regions
            && self.arenas == other.arenas
            && self.contracts == other.contracts
            && self.identity == other.identity
            && self.frontier_pools.len() == other.frontier_pools.len()
            && self.frontier_pools.iter().all(|(id, pool)| {
                other.frontier_pools.get(id).is_some_and(|p| {
                    p.tier == pool.tier
                        && p.node == pool.node
                        && p.group_bytes == pool.group_bytes
                        && p.actual_bytes == pool.actual_bytes
                        && p.groups == pool.groups
                        && p.snapshot_regions == pool.snapshot_regions
                        && p.tail_regions == pool.tail_regions
                })
            })
    }

    fn rebuild_grants(&mut self) -> Result<(), String> {
        let mut leases = HashSet::new();
        for &native in self.leases.values() {
            if !leases.insert(native) || self.dir.lease(native).is_none() {
                return Err("invalid native cache lease".into());
            }
        }
        let mut pins = HashSet::new();
        if self
            .pins
            .values()
            .copied()
            .chain(
                self.frontier_reads
                    .values()
                    .filter_map(|read| read.fork_page_pin),
            )
            .any(|pin| !pins.insert(pin) || !self.dir.migration_has_pin(pin))
        {
            return Err("invalid native cache pin".into());
        }
        for (&key, writer) in &self.writers {
            if self.writing.insert(writer.lease, key).is_some() {
                return Err("duplicate cache writer".into());
            }
        }
        if self
            .sessions
            .keys()
            .chain(self.frontier_reads.keys())
            .chain(self.frontier_writers.keys())
            .chain(self.lease_prompt_full_pages.keys())
            .chain(self.writing.keys())
            .chain(&self.prefill_heads)
            .any(|id| !self.leases.contains_key(id))
            || self
                .hybrid_keys
                .keys()
                .any(|id| !self.writing.contains_key(id))
        {
            return Err("unknown cache lease owner".into());
        }
        for (&id, &ticket) in &self.load_tickets {
            if !self.dir.migration_has_ticket(ticket)
                || self.pending_loads.insert(ticket, id).is_some()
            {
                return Err("invalid native load ticket".into());
            }
        }
        let mut remaining = HashMap::new();
        for &(id, _) in self.sub_ticket_to_barrier.values() {
            if !self.move_barriers.contains_key(&id) {
                return Err("unknown cache move barrier".into());
            }
            *remaining.entry(id).or_insert(0usize) += 1;
        }
        let mut moves = HashSet::new();
        let mut reclaim = HashMap::new();
        for (&id, barrier) in &self.move_barriers {
            if remaining.get(&id) != Some(&(barrier.remaining as usize))
                || !self.dir.migration_has_ticket(barrier.native_ticket)
                || !moves.insert(barrier.native_ticket)
                || self.pending_loads.contains_key(&barrier.native_ticket)
            {
                return Err("invalid cache move barrier".into());
            }
            *reclaim.entry(barrier.src_pool).or_insert(0u64) += u64::from(barrier.reclaim_moves);
        }
        for (pool, stats) in &self.reclaim {
            if u64::from(stats.moves_in_flight) != reclaim.get(pool).copied().unwrap_or(0) {
                return Err("cache reclaim count mismatch".into());
            }
        }
        Ok(())
    }
}

// The native directory is bound to the destination's own policy factory
// before importing its image, independently of the router metadata codec.
pub(super) fn unbound_directory() -> pages::Directory {
    pages::Directory::new(&[])
}

pub(super) mod ordered {
    use super::*;

    pub fn serialize<K: Serialize + Ord, V: Serialize, S: Serializer>(
        map: &HashMap<K, V>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut entries: Vec<_> = map.iter().collect();
        entries.sort_unstable_by_key(|&(key, _)| key);
        entries.serialize(serializer)
    }

    pub fn deserialize<
        'de,
        K: Deserialize<'de> + Ord + Hash,
        V: Deserialize<'de>,
        D: Deserializer<'de>,
    >(
        deserializer: D,
    ) -> Result<HashMap<K, V>, D::Error> {
        let entries = Vec::<(K, V)>::deserialize(deserializer)?;
        if entries.windows(2).any(|w| w[0].0 >= w[1].0) {
            return Err(D::Error::custom("out of order cache keys"));
        }
        Ok(entries.into_iter().collect())
    }
}

pub(super) mod heads {
    use super::*;

    pub fn serialize<S: Serializer>(
        heads: &HashSet<LeaseId>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut ids: Vec<_> = heads.iter().copied().collect();
        ids.sort_unstable();
        ids.serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<HashSet<LeaseId>, D::Error> {
        let ids = Vec::<LeaseId>::deserialize(deserializer)?;
        if ids.windows(2).any(|w| w[0] >= w[1]) {
            return Err(D::Error::custom("out of order prefill head IDs"));
        }
        Ok(ids.into_iter().collect())
    }
}

pub(super) mod arenas {
    use super::*;

    #[derive(Serialize, Deserialize)]
    struct Arena(u64, u64, u64, Option<u64>, bool);

    pub fn serialize<S: Serializer>(
        arenas: &[Option<ArenaConfig>],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(
            arenas.iter().map(|cfg| {
                cfg.map(|c| Arena(c.align, c.max, c.stride, c.budget, c.aligned_payload))
            }),
        )
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<Option<ArenaConfig>>, D::Error> {
        Ok(Vec::<Option<Arena>>::deserialize(deserializer)?
            .into_iter()
            .map(|cfg| {
                cfg.map(
                    |Arena(align, max, stride, budget, aligned_payload)| ArenaConfig {
                        align,
                        max,
                        stride,
                        budget,
                        aligned_payload,
                    },
                )
            })
            .collect())
    }
}

// The engine contract contains arbitrary JSON extensions and omits absent
// optional fields. Keep its self-describing encoding inside the cache image.
pub(super) mod metadata {
    use super::*;

    pub fn serialize<T: Serialize, S: Serializer>(
        value: &T,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let bytes = rmp_serde::to_vec_named(value).map_err(serde::ser::Error::custom)?;
        serializer.serialize_bytes(&bytes)
    }

    pub fn deserialize<'de, T: serde::de::DeserializeOwned, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<T, D::Error> {
        let bytes = <&[u8]>::deserialize(deserializer)?;
        let mut decoder = rmp_serde::Deserializer::new(std::io::Cursor::new(bytes));
        let meta = T::deserialize(&mut decoder).map_err(D::Error::custom)?;
        if decoder.position() != bytes.len() as u64 {
            return Err(D::Error::custom("trailing cache metadata bytes"));
        }
        Ok(meta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::RegionMeta;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use std::time::Duration;

    fn domain(compat: u128) -> CacheDomain {
        CacheDomain {
            cache_compat: compat,
            page_tokens: 16,
            kinds: vec![("kv".into(), Coverage::EveryPage)],
        }
    }

    fn migrate(cache: &ClusterCache) -> ClusterCache {
        let now = Instant::now();
        let data = cache.migration_export(now).unwrap();
        let mut target = ClusterCache::new();
        let rebased = now + Duration::from_secs(3);
        target.migration_import(&data, rebased).unwrap();
        assert_eq!(target.migration_export(rebased).unwrap(), data);
        target
    }

    #[test]
    fn cumulative_delta_rebinds_writers_and_pins_across_domains() {
        let mut source = ClusterCache::new();
        let factories = Arc::new(AtomicUsize::new(0));
        let calls = factories.clone();
        source.set_eviction_factory(Some(EvictionFactory::new(move |_| {
            calls.fetch_add(1, Ordering::Relaxed);
            Box::new(pages::IdleExpiration::new(Duration::from_secs(5)).unwrap())
        })));
        let a = domain(1);
        let b = domain(2);
        let (first, regions) = source.add_workspace(&a, &[2], None).unwrap();
        let (second, _) = source.add_workspace(&b, &[2], None).unwrap();
        assert_ne!(source.mutation_epoch(&a), source.mutation_epoch(&b));
        let now = Instant::now();
        let rebased = now + Duration::from_secs(3);
        let base = source.migration_export(now).unwrap();
        source.migration_start_delta().unwrap();
        let replay = |source: &ClusterCache| {
            let mut shadow = ClusterCache::new();
            shadow.set_eviction_factory(source.eviction.clone());
            shadow.migration_import(&base, rebased).unwrap();
            let count = factories.load(Ordering::Relaxed);
            let delta = source.migration_delta(now).unwrap();
            let stamp = shadow.mutation_epoch(&a);
            assert_ne!(stamp, source.mutation_epoch(&a));
            shadow.migration_apply_delta(&delta, rebased).unwrap();
            assert_ne!(stamp, shadow.mutation_epoch(&a));
            assert_eq!(factories.load(Ordering::Relaxed), count);
            assert_eq!(
                shadow.migration_export(rebased).unwrap(),
                source.migration_export(now).unwrap()
            );
            shadow
        };
        let keys = [PageKey(7)];
        let cluster = ClusterState::new();
        let admit = |cache: &mut ClusterCache, domain: &CacheDomain, workspace| {
            cache
                .admit(
                    &cluster,
                    &AdmitParams {
                        domain,
                        workspace,
                        dst_node: NodeId(1),
                        keys: &keys,
                        max_use_pages: 0,
                        need_boundary: &[],
                        total_pages: 1,
                        private_slots: &[],
                        snapshots: None,
                        accounted_pages: 0,
                    },
                    |_, _| None,
                )
                .unwrap()
                .lease
        };
        let writer = admit(&mut source, &a, first);
        source.track_prefill(ReqId(1), writer, &keys, 0, true);
        let shadow = replay(&source);
        assert_eq!(shadow.domains[0].writing[&writer], keys[0]);
        source.seal(writer, keys[0], &[]).unwrap();
        source.release(writer).unwrap();
        let pin = source.pin_prefix(&a, &keys, 1).unwrap();
        let other = admit(&mut source, &b, second);
        let mut shadow = replay(&source);
        source.migration_stop_delta();
        assert!(source.migration_delta(now).is_err());
        assert!(shadow.migration_grant(writer).is_none());
        assert_eq!(shadow.migration_grant(other), Some((second, None)));
        assert_eq!(shadow.migration_pin_domain(pin), Some(&a));
        assert_eq!(
            shadow
                .query_prefix(&a, &keys, &[], Some(&regions))
                .local_pages,
            1
        );
        assert_eq!(shadow.query_prefix(&b, &keys, &[], None).usable_pages, 0);
        shadow.unpin_prefix(pin).unwrap();
        shadow.seal(other, keys[0], &[]).unwrap();
        shadow.release(other).unwrap();
        assert_eq!(shadow.live_lease_count(), 0);
    }

    #[test]
    fn failed_start_releases_only_new_directory_captures() {
        let mut source = ClusterCache::new();
        source.add_workspace(&domain(1), &[2], None).unwrap();
        source.add_workspace(&domain(2), &[2], None).unwrap();
        let now = Instant::now();
        source.domains[1].dir.migration_start_delta().unwrap();
        assert!(source.migration_start_delta().is_err());
        assert!(source.domains[0].dir.migration_delta(now).is_err());
        assert!(source.domains[1].dir.migration_delta(now).is_ok());
        source.domains[1].dir.migration_stop_delta();
        source.migration_start_delta().unwrap();
        source.migration_stop_delta();
    }

    #[test]
    fn delta_rejects_wrong_layout_invalid_grants_and_bad_frames() {
        let mut source = ClusterCache::new();
        source.add_workspace(&domain(1), &[2], None).unwrap();
        source.add_workspace(&domain(2), &[2], None).unwrap();
        let now = Instant::now();
        let base = source.migration_export(now).unwrap();
        source.migration_start_delta().unwrap();
        let apply = |bytes: &[u8]| {
            let mut shadow = ClusterCache::new();
            shadow.migration_import(&base, now).unwrap();
            shadow.migration_apply_delta(bytes, now)
        };
        let mut delta = source.migration_delta(now).unwrap();
        apply(&delta).unwrap();
        assert!(apply(&base).is_err());
        assert!(ClusterCache::new().migration_import(&delta, now).is_err());
        assert!(apply(&delta[..delta.len() - 1]).is_err());
        delta.push(0);
        assert!(apply(&delta).is_err());
        source.domains.swap(0, 1);
        assert!(apply(&source.migration_delta(now).unwrap()).is_err());
        source.domains.swap(0, 1);
        source.domains[1].prefill_heads.insert(LeaseId(77));
        assert!(apply(&source.migration_delta(now).unwrap()).is_err());
        source.migration_stop_delta();
    }

    #[test]
    fn resume_writer_move_and_shared_load() {
        let mut cache = ClusterCache::new();
        let domain = domain(u128::MAX);
        let (host, cold) = cache
            .add_host_pool(&domain, &[(KindId(0), 1)], None)
            .unwrap();
        let (workspace, warm) = cache.add_workspace(&domain, &[1], Some(host)).unwrap();
        let mut cluster = ClusterState::new();
        let node = NodeId(1);
        let regions = [
            (cold[0].1, CacheTier::HostLocal),
            (warm[0], CacheTier::GpuWorkspace),
        ]
        .into_iter()
        .map(|(region, tier)| RegionMeta {
            region,
            node,
            kind: KindId(0),
            slots: 1,
            tier,
            scope: Default::default(),
            draining: false,
            exports: vec![],
        })
        .collect();
        cluster.register_frontier_regions(node, regions);
        let keys = [PageKey(u128::MAX)];
        let mut req = AdmitParams {
            domain: &domain,
            workspace,
            dst_node: node,
            keys: &keys,
            max_use_pages: 0,
            need_boundary: &[],
            total_pages: 1,
            private_slots: &[],
            snapshots: None,
            accounted_pages: 0,
        };
        let producer = cache.admit(&cluster, &req, |_, _| None).unwrap().lease;
        cache.track_prefill(ReqId(3), producer, &keys, 0, true);
        cache.hold_hybrid_keys(producer, keys.to_vec());
        cache.set_lease_prompt_full_pages(producer, 1);
        let mut cache = migrate(&cache);
        assert_eq!(cache.domains[0].writing[&producer], keys[0]);
        cache.seal(producer, keys[0], &[]).unwrap();
        cache.advance_writer(producer, 1, None, false);
        cache.release(producer).unwrap();
        let outcome = cache.reclaim(
            &cluster,
            ReclaimPlan {
                pool: workspace,
                kind: KindId(0),
                target_free: 1,
                max_nodes: 4,
            },
        );
        assert_eq!(outcome.batches.len(), 1);
        let ticket = outcome.batches[0].ticket;
        let mut cache = migrate(&cache);
        assert_eq!(
            cache.finish_move(ticket, true).unwrap(),
            Some((workspace, true))
        );
        assert!(cache.finish_move(ticket, true).is_err());
        assert_eq!(cache.reclaim_stats(workspace).moves_in_flight, 0);

        req.max_use_pages = 1;
        let pin = cache.pin_prefix(&domain, &keys, 1).unwrap();
        let reader = cache
            .admit(&cluster, &req, |_, slots| slots.first().map(|s| s.slot))
            .unwrap();
        let load = reader.load_ticket.unwrap();
        let next_id = cache.next_id;
        let mut cache = migrate(&cache);
        let shared = cache.admit(&cluster, &req, |_, _| None).unwrap();
        assert!(shared.lease.0 >= next_id);
        assert_eq!(shared.shared_tickets, [load]);
        cache.finish_load(load, true).unwrap();
        assert!(cache.finish_load(load, false).is_err());
        cache.unpin_prefix(pin).unwrap();
        cache.release(reader.lease).unwrap();
        cache.release(shared.lease).unwrap();
        assert_eq!(cache.live_lease_count(), 0);
        assert!(cache.ticket_to_domain.is_empty());
    }

    #[test]
    fn frontier_reservation_survives_other_domain_retirement() {
        let mut cache = ClusterCache::new();
        cache.set_min_frontier_branch_tokens(7);
        let layout = domain(11);
        let (_, retired) = cache.add_workspace(&layout, &[3], None).unwrap();
        let (_, live) = cache.add_workspace(&layout, &[3], None).unwrap();
        cache.withdraw_regions(&retired);
        let mut frontier = domain(12);
        frontier.kinds.push(("state".into(), Coverage::Handoff));
        let (_, regions) = cache
            .register_frontier_pool(
                &frontier,
                NodeId(1),
                CacheTier::HostPool,
                2,
                128,
                512,
                &[KindId(1)],
            )
            .unwrap();
        let request = pages::ReserveFrontierReq {
            point: pages::FrontierPoint::Prompt,
            scope: 9,
            format: 1,
            tp_layout: pages::TpLayout {
                rank_count: 1,
                layout_tag: 0,
            },
            position: 1,
            epoch: 1,
            preferred_tier: pages::FrontierRouteTier::HostPool,
            preferred_node: None,
            allow_host_pool_fallback: false,
        };
        let (pages::ReserveFrontierOutcome::Reserved(grant), _) =
            cache.reserve_frontier(&frontier, request).unwrap()
        else {
            panic!("frontier pool unavailable")
        };
        cache.set_frontier_admissions_enabled(&frontier, false);
        let mut target = migrate(&cache);
        assert_eq!(target.min_frontier_branch_tokens(), 7);
        assert!(!target.has_frontier_pools(&frontier));
        assert!(target.region_busy(regions[0].1));
        target.abort_frontier_write(&frontier, grant, true).unwrap();
        assert!(!target.region_busy(regions[0].1));
        assert!(!target.global_to_native_region.contains_key(&retired[0]));
        assert_eq!(
            target.global_to_native_region[&live[0]],
            cache.global_to_native_region[&live[0]]
        );
        assert_eq!(
            target.add_workspace(&layout, &[1], None).unwrap(),
            cache.add_workspace(&layout, &[1], None).unwrap()
        );
    }

    #[test]
    fn retained_layout_preserves_span_budget_and_extensions() {
        let caps: keel_engine_protocol::Capabilities = serde_json::from_value(serde_json::json!({
            "protocol_version": keel_engine_protocol::PROTOCOL_VERSION,
            "engine_name": "test", "build_id": "1", "model_id": "test",
            "cache_compat": format!("{:032x}", 23), "page_tokens": 16,
            "vocab_size": 100, "max_seqs": 1, "max_batch_tokens": 64, "max_queue_depth": 1,
            "modes": [], "kv_kinds": [{
                "id": 0, "name": "kv", "coverage": Coverage::EveryPage,
                "schema": { "storage": keel_engine_protocol::CacheStorage::Span,
                    "align": 8, "max_object_bytes": 30, "arena_bytes": 48 },
                "ranks": [{ "rank": 0, "slot_bytes": 32, "parts": [{ "offset": 0, "len": 32 }] }]
            }],
            "extensions": {"optional": [true, null, 9]}
        }))
        .unwrap();
        let domain = CacheDomain::of(&caps);
        let mut src = ClusterCache::new();
        src.configure_schema(&caps).unwrap();
        src.add_workspace(&domain, &[2], None).unwrap();
        let mut target = migrate(&src);
        assert_eq!(target.domains[0].contracts, [caps]);
        assert_eq!(target.domains[0].arenas[0].unwrap().budget, Some(48));
        target.add_workspace(&domain, &[2], None).unwrap();
    }

    #[test]
    fn invalid_image_never_replaces_active_state() {
        let now = Instant::now();
        let mut target = ClusterCache::new();
        let (pool, regions) = target.add_workspace(&domain(21), &[2], None).unwrap();
        let mut src = ClusterCache::new();
        let (other, _) = src.add_workspace(&domain(22), &[1], None).unwrap();
        let mut bytes = src.migration_export(now).unwrap();
        assert!(
            target
                .migration_import(&bytes[..bytes.len() - 1], now)
                .is_err()
        );
        bytes.push(0);
        assert!(target.migration_import(&bytes, now).is_err());
        src.next_pool_id = other.0;
        let bad = src.migration_export(now).unwrap();
        assert!(target.migration_import(&bad, now).is_err());
        assert_eq!(target.domain_index[&domain(21)], 0);
        assert_eq!(target.domains[0].pool_regions[&pool][0].1, regions[0]);
    }
}
