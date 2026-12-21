//! Cache geometry, byte-arena schemas, sharding routes, and compatibility predicates.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::protocol::{Coverage, ExecMode, KindId, KvLayout, OpenError, StepShape};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModeWorkspace {
    pub mode: ExecMode,
    pub bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RankBudget {
    pub rank: u32,
    pub available_kv_bytes: Option<u64>,
}

/// One contiguous byte slice inside a KV slot (e.g., K block or V block of a layer).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PartSpec {
    pub offset: u64,
    pub len: u64,
}

/// Absolute placement of one KV part across all slots in a shared region backing.
/// Slot `i` occupies `[base + i * stride, base + i * stride + len)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PartPlacement {
    pub base: u64,
    pub stride: u64,
    pub len: u64,
}

/// Per-rank KV slot geometry required by a managed step engine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvRankSpec {
    pub rank: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_uuid: Option<[u8; 16]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_ordinal: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numa: Option<u16>,
    pub slot_bytes: u64,
    pub parts: Vec<PartSpec>,
    #[serde(default)]
    pub part_ids: Vec<String>,
    #[serde(default)]
    pub dtype: String,
    #[serde(default)]
    pub packing: String,
    #[serde(default)]
    pub layout: KvLayout,
}

impl KvRankSpec {
    /// Strides and offsets can differ when copying equivalent semantic parts.
    fn same_payload(&self, other: &Self) -> bool {
        self.dtype == other.dtype
            && self.packing == other.packing
            && self.part_ids == other.part_ids
            && self
                .parts
                .iter()
                .map(|p| p.len)
                .eq(other.parts.iter().map(|p| p.len))
    }
}

/// Declaration of one KV cache component kind.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvKindSpec {
    pub id: KindId,
    pub name: String,
    pub coverage: Coverage,
    #[serde(default)]
    pub schema: CacheKindSchema,
    pub ranks: Vec<KvRankSpec>,
}

impl KvKindSpec {
    pub fn validate(&self) -> Result<(), OpenError> {
        if self.name.is_empty() {
            return Err(OpenError::Invalid("kv kind name must be non-empty".into()));
        }
        if self.ranks.is_empty() {
            return Err(OpenError::Invalid(format!(
                "kv kind {} declares no ranks",
                self.name
            )));
        }
        let mut seen_ranks = HashSet::with_capacity(self.ranks.len());
        for rank in &self.ranks {
            if !seen_ranks.insert(rank.rank) {
                return Err(OpenError::Invalid(format!(
                    "duplicate rank {} for kv kind {}",
                    rank.rank, self.name
                )));
            }
            if rank.slot_bytes == 0 || rank.parts.is_empty() {
                return Err(OpenError::Invalid(format!(
                    "kv kind {} rank {} has empty slot geometry",
                    self.name, rank.rank
                )));
            }
            if !rank.part_ids.is_empty()
                && (rank.part_ids.len() != rank.parts.len()
                    || rank.part_ids.iter().any(|s| s.trim().is_empty())
                    || rank.part_ids.iter().collect::<HashSet<_>>().len() != rank.part_ids.len())
            {
                return Err(OpenError::Invalid(format!(
                    "kv kind {} rank {} part_ids count mismatch",
                    self.name, rank.rank
                )));
            }
            match rank.layout {
                KvLayout::SlotMajor => {
                    let mut end = 0;
                    let mut sorted = rank.parts.clone();
                    sorted.sort_unstable_by_key(|p| p.offset);
                    for part in &sorted {
                        if part.offset < end {
                            return Err(OpenError::Invalid("overlapping slot parts".into()));
                        }
                        end = part.offset.saturating_add(part.len);
                        if part.len == 0
                            || part
                                .offset
                                .checked_add(part.len)
                                .is_none_or(|end| end > rank.slot_bytes)
                        {
                            return Err(OpenError::Invalid(format!(
                                "kv kind {} rank {} part exceeds slot_bytes",
                                self.name, rank.rank
                            )));
                        }
                    }
                }
                KvLayout::LayerMajor => {
                    let mut total = 0u64;
                    for part in &rank.parts {
                        if part.len == 0 {
                            return Err(OpenError::Invalid(format!(
                                "kv kind {} rank {} has zero-length part",
                                self.name, rank.rank
                            )));
                        }
                        total = total.checked_add(part.len).ok_or_else(|| {
                            OpenError::Invalid(format!(
                                "kv kind {} rank {} part lengths overflow",
                                self.name, rank.rank
                            ))
                        })?;
                    }
                    if total > rank.slot_bytes {
                        return Err(OpenError::Invalid(format!(
                            "kv kind {} rank {} total part bytes ({total}) exceed slot_bytes ({})",
                            self.name, rank.rank, rank.slot_bytes
                        )));
                    }
                }
            }
        }
        self.schema.validate(self)
    }

    fn same_component(&self, other: &Self) -> bool {
        self.id == other.id && self.name == other.name && self.coverage == other.coverage
    }

    pub fn can_direct_copy_to(&self, other: &Self) -> bool {
        self.same_component(other)
            && self.ranks.len() == other.ranks.len()
            && self.ranks.iter().enumerate().all(|(i, src)| {
                // Fast path for ranks reported in the same order on both endpoints.
                other
                    .ranks
                    .get(i)
                    .filter(|r| r.rank == src.rank)
                    .or_else(|| other.ranks.iter().find(|r| r.rank == src.rank))
                    .is_some_and(|dst| src.same_payload(dst))
            })
    }

    pub fn can_transfer_to(&self, dst: &Self) -> bool {
        if !self.same_component(dst)
            || self.schema.storage != dst.schema.storage
            || self.schema.align != dst.schema.align
            || self.schema.max_object_bytes != dst.schema.max_object_bytes
            || self.schema.aligned_payload != dst.schema.aligned_payload
            || self.schema.reusable != dst.schema.reusable
            || self.schema.independent != dst.schema.independent
            || self.schema.format != dst.schema.format
        {
            return false;
        }
        let width = |kind: &Self| {
            kind.ranks
                .iter()
                .filter(|r| {
                    kind.schema
                        .rank_groups
                        .first()
                        .is_none_or(|g| g.contains(&r.rank))
                })
                .flat_map(|r| &r.parts)
                .try_fold(0u64, |n, part| n.checked_add(part.len))
        };
        match ShardingRef::from(&self.schema).path_to(ShardingRef::from(&dst.schema), || {
            (self.schema.storage == CacheStorage::Fixed)
                .then(|| width(self).zip(width(dst)))
                .flatten()
        }) {
            Some(TransferPath::Direct) => self.can_direct_copy_to(dst),
            Some(TransferPath::Replicated) => self.ranks.first().is_some_and(|src| {
                !dst.ranks.is_empty()
                    && self
                        .ranks
                        .iter()
                        .chain(&dst.ranks)
                        .all(|r| src.same_payload(r))
            }),
            Some(TransferPath::Planned(_)) => true,
            None => false,
        }
    }

    pub fn physical_slots(&self, virtual_slots: u32) -> u32 {
        let groups = self.schema.rank_groups.len().max(1) as u32;
        virtual_slots.div_ceil(groups)
    }

    /// Returns `true` when every rank holds bit-identical bytes for every page slot,
    /// allowing Host/L3 persistent, staging, and frontier tiers to store one canonical copy.
    pub fn is_replicated(&self) -> bool {
        self.schema.replicated
    }

    /// Returns the ranks materialized in persistent Host/L3/staging/frontier pools:
    /// a single canonical rank (smallest rank ordinal, i.e. rank 0) for replicated kinds,
    /// or all ranks for sharded/rank-specific kinds.
    pub fn persistent_ranks(&self) -> Vec<&KvRankSpec> {
        if self.schema.replicated {
            self.ranks
                .iter()
                .min_by_key(|r| r.rank)
                .into_iter()
                .collect()
        } else {
            self.ranks.iter().collect()
        }
    }
}

/// One directed layout conversion route. Both endpoints must attest the same planner.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Route {
    pub from: String,
    pub to: String,
    pub planner: String,
}

/// Model-defined partition identity, independent of physical stride and address.
#[derive(Debug, Default, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ShardingSpec {
    pub layout: String,
    pub routes: Vec<Route>,
    pub rank_groups: Vec<Vec<u32>>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub replicated: bool,
}

fn schema_error(detail: impl std::fmt::Display) -> OpenError {
    OpenError::Invalid(format!("invalid cache schema: {detail}"))
}

impl ShardingSpec {
    const MAX_BYTES: usize = 64 * 1024;

    pub fn encode(&self) -> Vec<u8> {
        if self.layout.is_empty()
            && self.routes.is_empty()
            && self.rank_groups.is_empty()
            && !self.replicated
        {
            return Vec::new();
        }
        serde_json::to_vec(self).expect("strings are valid JSON")
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, OpenError> {
        if bytes.is_empty() {
            return Ok(Self::default());
        }
        if bytes.len() > Self::MAX_BYTES {
            return Err(schema_error("oversized sharding declaration"));
        }
        let value: Self = serde_json::from_slice(bytes).map_err(schema_error)?;
        value.validate()?;
        Ok(value)
    }

    pub fn validate(&self) -> Result<(), OpenError> {
        if self.replicated
            && (!self.rank_groups.is_empty()
                || self.routes.iter().any(|r| r.planner == "contiguous_shards"))
        {
            return Err(schema_error(
                "replicated kinds cannot use rank groups or concatenate replicas as shards",
            ));
        }
        let named = |s: &str| !s.trim().is_empty() && s.len() <= 128 && s == s.trim();
        if (!self.layout.is_empty() && !named(&self.layout)) || self.routes.len() > 64 {
            return Err(schema_error("invalid layout name or too many routes"));
        }
        if let Some(first) = self.rank_groups.first() {
            let mut seen = HashSet::new();
            if self.layout.is_empty()
                || first.is_empty()
                || self
                    .rank_groups
                    .iter()
                    .any(|g| g.len() != first.len() || g.iter().any(|r| !seen.insert(*r)))
            {
                return Err(schema_error(
                    "rank groups require a named layout and equal, disjoint nonempty groups",
                ));
            }
        }
        for (idx, r) in self.routes.iter().enumerate() {
            if !named(&r.from)
                || !named(&r.to)
                || !named(&r.planner)
                || r.from == r.to
                || (r.from != self.layout && r.to != self.layout)
                || self.routes[..idx]
                    .iter()
                    .any(|old| old.from == r.from && old.to == r.to)
            {
                return Err(schema_error(
                    "invalid, unrelated or ambiguous transfer route",
                ));
            }
        }
        if self.encode().len() > Self::MAX_BYTES {
            return Err(schema_error("oversized sharding declaration"));
        }
        Ok(())
    }
}

/// A non-owning view shared by capability negotiation and exported region routing.
#[derive(Clone, Copy)]
pub struct ShardingRef<'a> {
    layout: &'a str,
    routes: &'a [Route],
    groups: &'a [Vec<u32>],
    replicated: bool,
}

impl<'a> From<&'a CacheKindSchema> for ShardingRef<'a> {
    fn from(s: &'a CacheKindSchema) -> Self {
        Self {
            layout: &s.layout,
            routes: &s.routes,
            groups: &s.rank_groups,
            replicated: s.replicated,
        }
    }
}

impl<'a> From<&'a ShardingSpec> for ShardingRef<'a> {
    fn from(s: &'a ShardingSpec) -> Self {
        Self {
            layout: &s.layout,
            routes: &s.routes,
            groups: &s.rank_groups,
            replicated: s.replicated,
        }
    }
}

/// A direct path still requires matching semantic and physical payloads.
#[derive(Debug, PartialEq, Eq)]
pub enum TransferPath<'a> {
    Direct,
    Replicated,
    Planned(&'a str),
}

impl<'a> ShardingRef<'a> {
    fn planner_to(self, dst: ShardingRef<'_>) -> Option<&'a str> {
        self.routes
            .iter()
            .find(|r| r.from == self.layout && r.to == dst.layout && dst.routes.contains(r))
            .map(|r| r.planner.as_str())
    }

    /// Resolve a directed path between validated layouts. Logical widths are
    /// only needed for the built-in contiguous byte-stream conversion.
    pub fn path_to(
        self,
        dst: ShardingRef<'_>,
        widths: impl FnOnce() -> Option<(u64, u64)>,
    ) -> Option<TransferPath<'a>> {
        if self.layout == dst.layout {
            if self.groups != dst.groups || self.replicated != dst.replicated {
                return None;
            }
            return Some(if self.replicated {
                TransferPath::Replicated
            } else {
                TransferPath::Direct
            });
        }
        let name = self.planner_to(dst)?;
        if name == "contiguous_shards"
            && (self.replicated
                || dst.replicated
                || !widths().is_some_and(|(x, y)| x > 0 && x == y))
        {
            return None;
        }
        Some(TransferPath::Planned(name))
    }
}

/// Fixed slot storage or byte-arena span storage.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheStorage {
    #[default]
    Fixed,
    Span,
}

/// Per-kind storage, byte-arena, snapshot, and routing contract.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CacheKindSchema {
    pub storage: CacheStorage,
    pub align: u64,
    pub max_object_bytes: u64,
    pub arena_bytes: Option<u64>,
    pub aligned_payload: bool,
    pub reusable: bool,
    pub independent: bool,
    pub format: String,
    pub layout: String,
    pub routes: Vec<Route>,
    pub rank_groups: Vec<Vec<u32>>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub replicated: bool,
}

impl Default for CacheKindSchema {
    fn default() -> Self {
        Self {
            storage: CacheStorage::Fixed,
            align: 1,
            max_object_bytes: 0,
            arena_bytes: None,
            aligned_payload: false,
            reusable: false,
            independent: false,
            format: String::new(),
            layout: String::new(),
            routes: Vec::new(),
            rank_groups: Vec::new(),
            replicated: false,
        }
    }
}

impl CacheKindSchema {
    pub fn sharding(&self) -> ShardingSpec {
        ShardingSpec {
            layout: self.layout.clone(),
            routes: self.routes.clone(),
            rank_groups: self.rank_groups.clone(),
            replicated: self.replicated,
        }
    }

    pub fn span_spec(&self) -> Option<(u64, u64)> {
        (self.storage == CacheStorage::Span).then_some((self.align, self.max_object_bytes))
    }

    pub fn validate(&self, kind: &KvKindSpec) -> Result<(), OpenError> {
        if !self.align.is_power_of_two() || self.format.len() > 256 {
            return Err(schema_error("invalid alignment or state format"));
        }
        if kind.coverage != Coverage::Handoff && (self.independent || self.reusable) {
            return Err(schema_error(
                "only handoff state can declare independent or reusable snapshots",
            ));
        }
        if self.replicated {
            if kind.coverage != Coverage::EveryPage || self.storage != CacheStorage::Fixed {
                return Err(schema_error(
                    "replicated kinds must be fixed every_page components",
                ));
            }
            if let Some(first) = kind.ranks.first()
                && kind.ranks[1..].iter().any(|r| !r.same_payload(first))
            {
                return Err(schema_error(
                    "replicated ranks must agree on dtype, packing, part_ids, and part lengths",
                ));
            }
        }
        if !self.rank_groups.is_empty() {
            let ranks: Vec<_> = self.rank_groups.iter().flatten().collect();
            if kind.coverage != Coverage::EveryPage
                || self.storage != CacheStorage::Fixed
                || ranks.len() != kind.ranks.len()
                || kind.ranks.iter().any(|r| !ranks.contains(&&r.rank))
            {
                return Err(schema_error(
                    "rank groups must partition all ranks of a fixed page component",
                ));
            }
            let reference = &self.rank_groups[0];
            let by_id = |id: &u32| kind.ranks.iter().find(|r| r.rank == *id);
            for group in &self.rank_groups {
                for (a, b) in reference.iter().zip(group) {
                    if !by_id(a)
                        .zip(by_id(b))
                        .is_some_and(|(a, b)| a.same_payload(b))
                    {
                        return Err(schema_error(
                            "corresponding allocation shards must have matching payloads",
                        ));
                    }
                }
            }
        }
        match self.storage {
            CacheStorage::Fixed
                if self.max_object_bytes != 0
                    || self.arena_bytes.is_some()
                    || self.aligned_payload =>
            {
                return Err(schema_error("byte capacities require span storage"));
            }
            CacheStorage::Span => {
                if self.routes.iter().any(|r| r.planner == "contiguous_shards") {
                    return Err(schema_error("contiguous_shards requires fixed storage"));
                }
                let size = self.max_object_bytes;
                if size == 0
                    || size.checked_next_multiple_of(self.align).is_none()
                    || self
                        .arena_bytes
                        .is_some_and(|bytes| bytes < size || !bytes.is_multiple_of(self.align))
                    || kind.ranks.iter().any(|r| {
                        r.layout != KvLayout::SlotMajor
                            || r.parts.len() != 1
                            || r.parts[0].offset != 0
                            || r.parts[0].len < size
                    })
                {
                    return Err(schema_error(
                        "span storage needs a non-empty contiguous range and aligned capacity",
                    ));
                }
            }
            CacheStorage::Fixed => {}
        }
        self.sharding().validate()
    }
}

/// Intersect complete shape tuples across ranks (never Cartesian product of separate dimensions!).
pub fn intersect_shapes(per_rank: &[Vec<StepShape>]) -> Vec<StepShape> {
    let Some((first, rest)) = per_rank.split_first() else {
        return Vec::new();
    };
    let mut result = Vec::new();
    for shape in first {
        if rest.iter().all(|shapes| shapes.contains(shape)) && !result.contains(shape) {
            result.push(*shape);
        }
    }
    result
}
