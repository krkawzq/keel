//! Reachability is stable only while both the directory and cluster are borrowed.
use super::*;
use std::cell::{OnceCell, RefCell};

/// Borrowed placement snapshot. No cached decision survives a change to either owner.
pub struct PrefixRoutes<'a> {
    cache: &'a ClusterCache,
    cluster: &'a ClusterState,
    unavailable: OnceCell<bool>,
    tables: RefCell<Tables>,
}

#[derive(Default)]
struct Tables {
    workspaces: HashMap<PoolId, usize>,
    classes: Vec<SourceClass>,
}

struct SourceClass {
    domain: usize,
    every: u64,
    restricted: u64,
    // Native region IDs index the directory slab. Global IDs can be sparse.
    bits: Vec<u64>,
    last_chain: Option<(PageKey, u32, u32)>,
}

impl SourceClass {
    fn compile(
        idx: usize,
        dom: &DomainCache,
        destinations: &[(KindId, RegionId)],
        cluster: &ClusterState,
    ) -> Self {
        let every = dom
            .domain
            .kinds_with(Coverage::EveryPage)
            .fold(0, |mask, k| mask | (1 << k.0));
        let mut restricted = 0;
        let bits = dom
            .regions
            .0
            .iter()
            .enumerate()
            .map(|(i, &source)| {
                let Some(kind) = dom.dir.region_kind(pages::RegionId(i as u32)) else {
                    return 0;
                };
                let bit = 1u64 << kind.0;
                if let Some(src) = source
                    && let Some(&(_, dst)) = destinations.get(usize::from(kind.0))
                    && cluster.can_transfer(src, dst)
                {
                    return bit;
                }
                restricted |= bit;
                0
            })
            .collect();
        Self {
            domain: idx,
            every,
            restricted,
            bits,
            last_chain: None,
        }
    }

    fn chain_hit(&mut self, dom: &DomainCache, keys: &[PageKey]) -> u32 {
        let depth = keys.len() as u32;
        let tail = keys[keys.len() - 1];
        if let Some((key, len, usable)) = self.last_chain
            && key == tail
            && len == depth
        {
            return usable;
        }
        // Each certified resident path is prefix closed. A matching tip
        // proves the whole chain for that kind, even with other sources offline.
        let mut missing = self.every;
        for (i, &bit) in self.bits.iter().enumerate() {
            if missing & bit != 0
                && dom
                    .dir
                    .resident_path(pages::RegionId(i as u32))
                    .get(keys.len() - 1)
                    == Some(&tail)
            {
                missing &= !bit;
                if missing == 0 {
                    break;
                }
            }
        }
        let usable = if missing == 0 {
            depth
        } else {
            self.scan(dom, keys, 0)
        };
        self.last_chain = Some((tail, depth, usable));
        usable
    }

    fn scan(&self, dom: &DomainCache, keys: &[PageKey], boundary: u64) -> u32 {
        let required = self.every | boundary;
        let mut usable = 0;
        for (page, &key) in keys.iter().enumerate() {
            let Some(copies) = dom.dir.replicas(key) else {
                break;
            };
            let mut present = 0;
            for slot in copies {
                present |= self
                    .bits
                    .get(slot.region().0 as usize)
                    .copied()
                    .unwrap_or(0);
                if present & required == required {
                    break;
                }
            }
            if present & self.every != self.every {
                break;
            }
            if present & boundary == boundary {
                usable = page as u32 + 1;
            }
        }
        usable
    }
}

impl<'a> PrefixRoutes<'a> {
    pub(super) fn new(cache: &'a ClusterCache, cluster: &'a ClusterState) -> Self {
        Self {
            cache,
            cluster,
            unavailable: OnceCell::new(),
            tables: RefCell::default(),
        }
    }

    /// Check a directory hit with optional boundary requirements.
    pub fn reachable_prefix(
        &self,
        domain: &CacheDomain,
        workspace: PoolId,
        keys: &[PageKey],
        need: &[KindId],
        hit: u32,
    ) -> u32 {
        self.resolve(domain, workspace, keys, need, hit, false)
    }

    /// Placement uses chained page keys. The last key identifies all ancestors,
    /// so candidates with identical source sets share a single exact scan.
    pub fn reachable_chain_prefix(
        &self,
        domain: &CacheDomain,
        workspace: PoolId,
        keys: &[PageKey],
        hit: u32,
    ) -> u32 {
        self.resolve(domain, workspace, keys, &[], hit, true)
    }

    fn resolve(
        &self,
        domain: &CacheDomain,
        workspace: PoolId,
        keys: &[PageKey],
        need: &[KindId],
        hit: u32,
        chained: bool,
    ) -> u32 {
        let hit = hit.min(u32::try_from(keys.len()).unwrap_or(u32::MAX));
        if hit == 0 || domain.kinds_with(Coverage::EveryPage).next().is_none() {
            return 0;
        }
        let Some(&idx) = self.cache.domain_index.get(domain) else {
            return 0;
        };
        let dom = &self.cache.domains[idx];
        let Tables {
            workspaces,
            classes,
        } = &mut *self.tables.borrow_mut();
        let class = match workspaces.entry(workspace) {
            std::collections::hash_map::Entry::Occupied(e) => *e.get(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let Some(destinations) = dom.pool_regions.get(&workspace).filter(|v| !v.is_empty())
                else {
                    return 0;
                };
                if !destinations
                    .iter()
                    .any(|&(_, r)| self.cluster.named_layout(r))
                    && !*self
                        .unavailable
                        .get_or_init(|| self.cluster.has_unavailable_transfer_regions())
                {
                    return hit;
                }
                let row = SourceClass::compile(idx, dom, destinations, self.cluster);
                let id = classes
                    .iter()
                    .position(|c| c.domain == idx && c.bits == row.bits)
                    .unwrap_or_else(|| {
                        classes.push(row);
                        classes.len() - 1
                    });
                *e.insert(id)
            }
        };
        let row = &mut classes[class];
        if row.domain != idx {
            return 0;
        }
        let mut boundary = 0;
        for &kind in need {
            if usize::from(kind.0) >= domain.kinds.len() {
                return 0;
            }
            boundary |= 1u64 << kind.0;
        }
        // A plain directory hit certifies EveryPage coverage. A boundary
        // request may still need to stop at an earlier snapshot.
        let keys = &keys[..hit as usize];
        if boundary == 0 && row.restricted & row.every == 0 {
            hit
        } else if chained {
            row.chain_hit(dom, keys)
        } else {
            row.scan(dom, keys, boundary)
        }
    }
}
