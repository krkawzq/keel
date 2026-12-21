//! Registration-time layout validation. A pool can contain many regions of
//! the same shape. A route is a property of a pair of shapes, never of a slot.
use super::{Capabilities, ClusterState, KindId, RegionExport, RegionId, RegionMeta};
use crate::ClusterCacheError;
use keel_engine_protocol::profile::{ShardingRef, TransferPath};
use keel_scheduling::prefix::ShardingSpec;
use std::collections::HashMap;

#[derive(Debug, Default, PartialEq, Eq)]
struct Layout {
    sharding: ShardingSpec,
    ranks: Vec<(u32, Vec<u64>)>,
}

impl Layout {
    fn from_caps_ranks(caps: &Capabilities, kind: KindId, persistent: bool) -> Self {
        let kv_kind = &caps.kv_kinds[usize::from(kind.0)];
        let span = caps.span_spec(kind);
        let rank_entry = |r: &keel_engine_protocol::KvRankSpec| {
            (
                r.rank,
                match span {
                    Some((_, max)) => vec![max],
                    None => r.parts.iter().map(|p| p.len).collect(),
                },
            )
        };
        let mut ranks: Vec<_> = if persistent {
            kv_kind
                .persistent_ranks()
                .into_iter()
                .map(rank_entry)
                .collect()
        } else {
            kv_kind.ranks.iter().map(rank_entry).collect()
        };
        ranks.sort_unstable_by_key(|r| r.0);
        Self {
            sharding: caps.sharding(kind),
            ranks,
        }
    }

    fn from_caps(caps: &Capabilities, kind: KindId) -> Self {
        Self::from_caps_ranks(caps, kind, false)
    }

    fn from_persistent_caps(caps: &Capabilities, kind: KindId) -> Self {
        Self::from_caps_ranks(caps, kind, true)
    }

    fn from_exports<'a>(
        exports: impl Iterator<Item = &'a RegionExport>,
    ) -> Result<Self, ClusterCacheError> {
        let mut layout = Self::default();
        for e in exports {
            let shard = ShardingSpec::decode(&e.sharding)
                .map_err(|err| ClusterCacheError::Other(err.to_string()))?;
            if layout.ranks.is_empty() {
                layout.sharding = shard;
            } else if layout.sharding != shard {
                return Err(ClusterCacheError::Other(
                    "inconsistent rank sharding".into(),
                ));
            }
            if e.parts.is_empty() || e.parts.iter().any(|p| p.len == 0) {
                return Err(ClusterCacheError::Other(
                    "empty exported KV geometry".into(),
                ));
            }
            layout
                .ranks
                .push((e.rank, e.parts.iter().map(|p| p.len).collect()));
        }
        layout.ranks.sort_unstable_by_key(|r| r.0);
        if layout.ranks.windows(2).any(|r| r[0].0 == r[1].0) {
            return Err(ClusterCacheError::Other(
                "duplicate exported KV rank".into(),
            ));
        }
        if layout.sharding.replicated
            && layout
                .ranks
                .first()
                .is_some_and(|first| layout.ranks[1..].iter().any(|(_, p)| p != &first.1))
        {
            return Err(ClusterCacheError::Other(
                "inconsistent replicated rank geometry".into(),
            ));
        }
        Ok(layout)
    }

    fn can_send_to(&self, other: &Self) -> bool {
        // An unexported local region has no remotely observable rank layout.
        // Explicitly named layouts always require a complete declaration.
        let unexported = |l: &Layout| l.ranks.is_empty() && l.sharding == ShardingSpec::default();
        if (unexported(self) && other.sharding.layout.is_empty())
            || (unexported(other) && self.sharding.layout.is_empty())
        {
            return true;
        }
        let width = |l: &Layout| {
            l.ranks
                .iter()
                .filter(|(r, _)| l.sharding.rank_groups.first().is_none_or(|g| g.contains(r)))
                .flat_map(|(_, parts)| parts)
                .try_fold(0u64, |n, p| n.checked_add(*p))
        };
        match ShardingRef::from(&self.sharding).path_to(ShardingRef::from(&other.sharding), || {
            width(self).zip(width(other))
        }) {
            Some(TransferPath::Direct) => self.ranks == other.ranks,
            // Every replica was checked against the canonical rank on import.
            Some(TransferPath::Replicated) => self
                .ranks
                .first()
                .zip(other.ranks.first())
                .is_some_and(|((_, a), (_, b))| a == b),
            Some(TransferPath::Planned(_)) => true,
            None => false,
        }
    }
}

pub(crate) fn validate_exports(
    exports: &[RegionExport],
    kinds: usize,
    caps: Option<&Capabilities>,
) -> Result<(), ClusterCacheError> {
    validate_exports_inner(exports, kinds, caps, false)
}

pub(crate) fn validate_persistent_exports(
    exports: &[RegionExport],
    kinds: usize,
    caps: Option<&Capabilities>,
) -> Result<(), ClusterCacheError> {
    validate_exports_inner(exports, kinds, caps, true)
}

fn validate_exports_inner(
    exports: &[RegionExport],
    kinds: usize,
    caps: Option<&Capabilities>,
    persistent: bool,
) -> Result<(), ClusterCacheError> {
    if exports.iter().any(|e| usize::from(e.kind.0) >= kinds) {
        return Err(ClusterCacheError::Other("unknown exported KV kind".into()));
    }
    for i in 0..kinds {
        let kind = KindId(i as u16);
        let actual = Layout::from_exports(exports.iter().filter(|e| e.kind == kind))?;
        if persistent && actual.sharding.replicated && actual.ranks.len() > 1 {
            return Err(ClusterCacheError::Other(format!(
                "replicated persistent kind {} must export a single canonical rank, got {}",
                kind.0,
                actual.ranks.len()
            )));
        }
        if let Some(caps) = caps
            && !actual.ranks.is_empty()
        {
            let expected = if persistent {
                Layout::from_persistent_caps(caps, kind)
            } else {
                Layout::from_caps(caps, kind)
            };
            if expected != actual {
                return Err(ClusterCacheError::Other(format!(
                    "KV exports disagree with capabilities for kind {}",
                    kind.0
                )));
            }
        }
    }
    Ok(())
}

/// Intern immutable contracts and compile each direction once. IDs are local
/// to this matrix and must be released when the corresponding owner retires.
pub(crate) struct RouteMatrix<T> {
    entries: Vec<Option<(T, usize)>>,
    allowed: Vec<Vec<bool>>,
}

impl<T> Default for RouteMatrix<T> {
    fn default() -> Self {
        Self {
            entries: vec![],
            allowed: vec![],
        }
    }
}

impl<T> RouteMatrix<T> {
    pub(crate) fn acquire(
        &mut self,
        value: T,
        same: impl Fn(&T, &T) -> bool,
        can_send: impl Fn(&T, &T) -> bool,
    ) -> usize {
        for (index, item) in self.entries.iter_mut().enumerate() {
            if let Some((current, users)) = item
                && same(current, &value)
            {
                *users += 1;
                return index;
            }
        }
        let i = self
            .entries
            .iter()
            .position(Option::is_none)
            .unwrap_or(self.entries.len());
        if i == self.entries.len() {
            for row in &mut self.allowed {
                row.push(false);
            }
            self.allowed.push(vec![false; i + 1]);
            self.entries.push(None);
        }
        self.allowed[i][i] = can_send(&value, &value);
        for (j, item) in self.entries.iter().enumerate() {
            if let Some((peer, _)) = item {
                self.allowed[i][j] = can_send(&value, peer);
                self.allowed[j][i] = can_send(peer, &value);
            }
        }
        self.entries[i] = Some((value, 1));
        i
    }

    pub(crate) fn release(&mut self, i: usize) {
        let (_, users) = self.entries[i].as_mut().expect("live route class");
        *users -= 1;
        if *users == 0 {
            self.entries[i] = None;
        }
    }

    pub(crate) fn reachable(&self, src: usize, dst: usize) -> bool {
        self.allowed[src][dst]
    }
}

#[derive(Default)]
pub(super) struct Routes {
    layouts: RouteMatrix<Layout>,
    by_region: HashMap<RegionId, usize>,
}

impl Routes {
    pub(super) fn insert(&mut self, region: &RegionMeta, caps: Option<&Capabilities>) {
        self.remove(region.region);
        let layout = if let Some(caps) = caps {
            Layout::from_caps(caps, region.kind)
        } else {
            let Ok(layout) = Layout::from_exports(region.exports.iter()) else {
                return;
            };
            layout
        };
        let index = self
            .layouts
            .acquire(layout, Layout::eq, Layout::can_send_to);
        self.by_region.insert(region.region, index);
    }

    pub(super) fn remove(&mut self, region: RegionId) {
        if let Some(i) = self.by_region.remove(&region) {
            self.layouts.release(i);
        }
    }

    fn layout(&self, region: RegionId) -> Option<&Layout> {
        let i = self.by_region.get(&region)?;
        self.layouts.entries[*i].as_ref().map(|(layout, _)| layout)
    }

    fn reachable(&self, src: RegionId, dst: RegionId) -> bool {
        let (Some(&s), Some(&d)) = (self.by_region.get(&src), self.by_region.get(&dst)) else {
            return false;
        };
        self.layouts.reachable(s, d)
    }
}

impl ClusterState {
    /// Returns `true` if `region` belongs to a replica's GPU workspace and that
    /// replica is currently unhealthy, recovering (`HotReattach`/`ColdRebuild`),
    /// or quarantined.
    pub(crate) fn is_region_replica_unavailable(&self, region: RegionId) -> bool {
        self.replica_by_region.get(&region).is_some_and(|rep_id| {
            self.replicas
                .get(rep_id)
                .is_none_or(|rep| !rep.is_transfer_available())
        })
    }

    /// Returns `true` when any node is frozen or any replica's workspace regions are
    /// temporarily excluded from transfers, requiring reachability filtering during
    /// prefix lookup.
    pub(crate) fn has_unavailable_transfer_regions(&self) -> bool {
        !self.frozen.is_empty() || self.replicas.values().any(|r| !r.is_transfer_available())
    }

    /// The caller must also own an authorization for the specific object and
    /// target. This predicate only checks kind, layout, and replica/node transfer reachability.
    pub fn can_transfer(&self, src: RegionId, dst: RegionId) -> bool {
        self.transfer_source(src, dst).is_some()
    }

    pub(crate) fn transfer_source(&self, src: RegionId, dst: RegionId) -> Option<&RegionMeta> {
        self.region(src)
            .zip(self.region(dst))
            .filter(|&(a, b)| {
                a.kind == b.kind
                    && self.routes.reachable(src, dst)
                    && (self.frozen.is_empty()
                        || [a, b].iter().all(|region| {
                            !self.frozen.contains(&region.node)
                                && !region.exports.iter().any(|e| self.frozen.contains(&e.node))
                        }))
                    && !self.is_region_replica_unavailable(src)
                    && !self.is_region_replica_unavailable(dst)
            })
            .map(|(a, _)| a)
    }

    /// Payload across the ranks actually registered for this region. A virtual
    /// slot striped over alternate rank groups has no single fixed footprint.
    pub(crate) fn fixed_slot_payload_bytes(&self, region: RegionId) -> Option<u64> {
        let layout = self.routes.layout(region)?;
        if layout.sharding.rank_groups.len() > 1 {
            return None;
        }
        layout
            .ranks
            .iter()
            .flat_map(|(_, parts)| parts)
            .try_fold(0u64, |sum, &part| sum.checked_add(part))
            .filter(|bytes| *bytes > 0)
    }

    pub(crate) fn named_layout(&self, region: RegionId) -> bool {
        self.routes
            .layout(region)
            .is_some_and(|layout| !layout.sharding.layout.is_empty())
    }
}
