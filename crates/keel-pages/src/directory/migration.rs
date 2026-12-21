//! Online directory image. The owner supplies an immutable cut and a monotonic
//! reference shared with the other components of the migration.
use super::*;
mod delta;
mod pages;
pub(crate) mod precopy;
mod slots;
pub(super) use delta::Base;
use serde::{Deserialize, Serialize};
use std::io::{self, Read, Write};
use std::time::{Duration, Instant};

impl Directory {
    /// Inline page copy width is part of the directory serialization contract.
    pub fn migration_copy_width() -> u32 {
        fn width<const N: usize>(_: fn(&Page) -> &[u32; N]) -> u32 {
            N as u32
        }
        width(|p| &p.copies)
    }
}

// A remote derive keeps unchecked deserialization off the public Directory API.
// Exhaustive construction forces new state to acquire an explicit disposition.
// Delta metadata shares this schema, omitting just the indexed slabs.
macro_rules! image {
    ($name:ident, $(#[$slab:meta])*, $(#[$tree:meta])*) => {
        #[derive(Serialize, Deserialize)]
        #[serde(remote = "Directory")]
        struct $name {
            #[serde(skip)]
            capture: Option<std::sync::Arc<Base>>,
            draining_extents: usize,
            #[serde(skip)]
            mutation_epoch: u64,
            catalog: crate::catalog::Catalog,
            #[serde(with = "crate::frontier::FrontierImage")]
            frontiers: crate::frontier::FrontierDirectory,
            kinds: Vec<Coverage>,
            #[serde(skip)]
            every: Vec<KindId>,
            #[serde(skip)]
            ordinal: Vec<u16>,
            #[serde(skip)]
            every_mask: u64,
            span_mask: u64,
            #[serde(skip)]
            boundary_mask: u64,
            #[serde(skip)]
            request_mask: u64,
            #[serde(skip)]
            pages: crate::Slab<Page>,
            #[serde(skip)]
            evicted_heads: Box<[Option<PageKey>]>,
            #[serde(skip)]
            page_incarnations: crate::Slab<u64>,
            #[serde(skip)]
            page_parent_incarnations: crate::Slab<u64>,
            next_incarnation: u64,
            free_page: u32,
            page_count: u32,
            #[serde(skip)]
            table: HashTable<u32>,
            $(#[$slab])*
            spill: crate::Slab<Spill>,
            free_spill: u32,
            $(#[$slab])*
            members: crate::Slab<Member>,
            free_member: u32,
            $(#[$tree])*
            nodes: Segments<PhysicalNode>,
            regions: Vec<Region>,
            #[serde(skip)]
            objects: ObjectTable,
            #[serde(with = "backups")]
            backups: std::collections::HashSet<u32>,
            pools: Vec<Pool>,
            leases: Vec<lease::Lease>,
            free_lease: Vec<u32>,
            pins: Vec<lease::PinRec>,
            free_pin: Vec<u32>,
            tickets: Vec<ticket::TicketRec>,
            free_ticket: Vec<u32>,
            fills: Vec<fill::FillEntry>,
            free_fill: u32,
            #[serde(skip)]
            loading: HashTable<u32>,
            #[serde(skip)]
            load_plan: Vec<lease::PlannedLoad>,
            #[serde(skip)]
            eviction: Option<Box<dyn crate::EvictionPolicy>>,
            #[serde(skip, default = "Instant::now")]
            clock_origin: std::time::Instant,
            enabled_at: u64,
            #[cfg(test)]
            #[serde(skip)]
            test_tick: Option<u64>,
            #[serde(skip)]
            placement: Option<Box<dyn Placement>>,
            #[serde(skip)]
            candidates: Vec<Candidate>,
            #[serde(skip)]
            scratch_pages: Vec<u32>,
        }
    };
}
image!(Image, , );
image!(Metadata, #[serde(skip)], #[serde(skip, default = "empty_tree")]);

fn empty_tree() -> Segments<PhysicalNode> {
    Segments {
        entries: Default::default(),
        count: 0,
        free: NONE,
    }
}

// Map iteration depends on process-local random seeds. Encode sorted pairs and
// reject duplicate or reordered keys before collecting into a fresh hash map.
pub(crate) mod ordered {
    use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error};
    use std::{collections::HashMap, hash::Hash};

    pub(crate) fn serialize<K: Ord + Serialize, V: Serialize, S: Serializer>(
        map: &HashMap<K, V>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut entries: Vec<_> = map.iter().collect();
        entries.sort_unstable_by_key(|e| e.0);
        entries.serialize(serializer)
    }

    pub(crate) fn deserialize<
        'de,
        K: Ord + Hash + Deserialize<'de>,
        V: Deserialize<'de>,
        D: Deserializer<'de>,
    >(
        deserializer: D,
    ) -> Result<HashMap<K, V>, D::Error> {
        let entries = Vec::<(K, V)>::deserialize(deserializer)?;
        if !entries.windows(2).all(|pair| pair[0].0 < pair[1].0) {
            return Err(D::Error::custom("unordered directory keys"));
        }
        Ok(entries.into_iter().collect())
    }
}

mod backups {
    use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error};
    use std::collections::HashSet;

    pub(super) fn serialize<S: Serializer>(
        set: &HashSet<u32>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut slots: Vec<_> = set.iter().copied().collect();
        slots.sort_unstable();
        slots.serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<HashSet<u32>, D::Error> {
        let slots = Vec::<u32>::deserialize(deserializer)?;
        if !slots.windows(2).all(|pair| pair[0] < pair[1]) {
            return Err(D::Error::custom("unordered backup slots"));
        }
        Ok(slots.into_iter().collect())
    }
}

const FORMAT: &[u8; 8] = b"KLPAGES\x04";

#[derive(Serialize)]
struct Export<'a>(
    pages::Blocks<'a>,
    i128,
    #[serde(with = "Image")] &'a Directory,
);
#[derive(Deserialize)]
struct Header(pages::Rows, i128, #[serde(with = "Image")] Directory);
struct Import(i128, Directory);

struct Digest<T>(T, blake3::Hasher);

impl<T: Write> Write for Digest<T> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let n = self.0.write(bytes)?;
        self.1.update(&bytes[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}

impl<T: Read> Read for Digest<T> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        let n = self.0.read(bytes)?;
        self.1.update(&bytes[..n]);
        Ok(n)
    }
}

impl Directory {
    /// Export the complete online directory, including in-flight ownership.
    /// Use the same monotonic reference as the other state owners at this cut.
    pub fn migration_export(&self, now: Instant) -> Result<Vec<u8>, String> {
        let mut bytes = Vec::new();
        self.migration_export_to(now, &mut bytes)?;
        Ok(bytes)
    }

    /// Stream one stable image into a bounded writer. Discard partial output on
    /// failure. The host owns the cut, framing, authentication and byte budgets.
    pub fn migration_export_to(&self, now: Instant, mut writer: impl Write) -> Result<(), String> {
        let offset = self.clock_origin.saturating_duration_since(now).as_nanos() as i128
            - now.saturating_duration_since(self.clock_origin).as_nanos() as i128;
        writer.write_all(FORMAT).map_err(|e| e.to_string())?;
        let digest = Digest(&mut writer, blake3::Hasher::new());
        let buf = io::BufWriter::with_capacity(64 * 1024, digest);
        let writer = postcard::to_io(
            &(
                Export(pages::Blocks(self), offset, self),
                slots::Blocks(self),
            ),
            buf,
        )
        .map_err(|e| e.to_string())?;
        let Digest(out, hash) = writer.into_inner().map_err(|e| e.to_string())?;
        out.write_all(hash.finalize().as_bytes())
            .map_err(|e| e.to_string())
    }

    /// Install one authenticated online image into a fresh, matching directory.
    /// Any error leaves the target unchanged. The caller supplies the target
    /// instant corresponding to the reference used by the source.
    pub fn migration_import(&mut self, data: &[u8], now: Instant) -> Result<(), String> {
        let data = data
            .strip_prefix(FORMAT)
            .ok_or("unknown directory image version")?;
        let (body, digest) = data.split_at(data.len().saturating_sub(32));
        if blake3::hash(body).as_bytes() != digest {
            return Err("directory image checksum mismatch".into());
        }
        let (image, tail) = postcard::take_from_bytes(body).map_err(|e| e.to_string())?;
        if !tail.is_empty() {
            return Err("trailing directory bytes".into());
        }
        self.install(image, now)
    }

    /// Consume exactly one length-delimited image from a stream of verified
    /// parts, without assembling a second buffer containing every encoded slot.
    pub fn migration_import_from(
        &mut self,
        mut reader: impl Read,
        len: u64,
        now: Instant,
    ) -> Result<(), String> {
        let size = len
            .checked_sub((FORMAT.len() + 32) as u64)
            .ok_or("truncated directory image")?;
        let mut prefix = [0; FORMAT.len()];
        reader.read_exact(&mut prefix).map_err(|e| e.to_string())?;
        if &prefix != FORMAT {
            return Err("unknown directory image version".into());
        }
        let digest = Digest(reader.by_ref().take(size), blake3::Hasher::new());
        let buf = io::BufReader::with_capacity(64 * 1024, digest);
        let (image, (buf, _)) =
            postcard::from_io((buf, &mut vec![0; pages::SCRATCH])).map_err(|e| e.to_string())?;
        if !buf.buffer().is_empty() || buf.get_ref().0.limit() != 0 {
            return Err("trailing directory bytes".into());
        }
        let hash = buf.into_inner().1.finalize();
        let mut footer = [0; 32];
        reader.read_exact(&mut footer).map_err(|e| e.to_string())?;
        if hash.as_bytes() != &footer {
            return Err("directory image checksum mismatch".into());
        }
        self.install(image, now)
    }

    fn install(
        &mut self,
        Import(offset, mut candidate): Import,
        now: Instant,
    ) -> Result<(), String> {
        if !self.regions.is_empty()
            || !self.pools.is_empty()
            || !self.pages.is_empty()
            || !self.leases.is_empty()
            || !self.pins.is_empty()
            || !self.tickets.is_empty()
            || !self.catalog.fresh()
            || self
                .frontiers
                .pool_availability(crate::FrontierPoolId(0))
                .is_some()
        {
            return Err("migration requires a fresh directory".into());
        }
        if self.kinds != candidate.kinds {
            return Err("directory kind configuration mismatch".into());
        }
        let age = Duration::from_nanos(
            offset
                .unsigned_abs()
                .try_into()
                .map_err(|_| "invalid directory clock")?,
        );
        candidate.clock_origin = if offset < 0 {
            now.checked_sub(age)
        } else {
            now.checked_add(age)
        }
        .ok_or("directory clock outside local range")?;
        candidate.every.clone_from(&self.every);
        candidate.ordinal.clone_from(&self.ordinal);
        candidate.every_mask = self.every_mask;
        candidate.boundary_mask = self.boundary_mask;
        candidate.request_mask = self.request_mask;
        // The invariant walker uses direct slab indexing for trusted local
        // state. An inconsistent cross-reference must never publish a shadow.
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            candidate.rebuild()?;
            candidate.check_rebuilt_slots()
        }))
        .map_err(|_| "invalid directory cross-reference")??;
        candidate.catalog.install_read_floor();
        candidate.mutation_epoch = self.mutation_epoch.wrapping_add(1);
        candidate.advise_hugepages();
        candidate.placement = self.placement.take();
        candidate.eviction = self.eviction.take();
        *self = candidate;
        Ok(())
    }

    fn rebuild(&mut self) -> Result<(), String> {
        self.catalog.restore_indexes()?;
        self.frontiers.restore_indexes()?;
        self.restore_layout()?;
        self.restore_pages()?;
        self.restore_grants()
    }

    fn restore_grants(&mut self) -> Result<(), String> {
        check_handles(&self.leases, &self.free_lease, |l| (l.live, l.generation))?;
        check_handles(&self.pins, &self.free_pin, |p| (p.live, p.generation))?;
        check_handles(&self.tickets, &self.free_ticket, |t| (t.live, t.generation))?;
        for (i, entry) in self.fills.iter().enumerate() {
            if let fill::FillEntry::Live(f) = entry
                && f.state == fill::FillState::Loading
            {
                self.loading.insert_unique(f.key.hash(), i as u32, |&i| {
                    self.fills[i as usize].live().key.hash()
                });
            }
        }
        for l in self.leases.iter().filter(|l| l.live) {
            if l.tables.len() != self.every.len()
                || l.tables.iter().any(|t| t.len() < l.depth as usize)
                || l.admitted > l.depth
                || l.workspace as usize >= self.pools.len()
                || !l.broken
                    && l.depth > 0
                    && self.page_incarnations.get(l.cur as usize) != Some(&l.cur_incarnation)
            {
                return Err("invalid lease table or incarnation".into());
            }
        }
        Ok(())
    }

    fn restore_layout(&mut self) -> Result<(), String> {
        let mut committed = vec![0u64; self.regions.len()];
        for (i, pool) in self.pools.iter().enumerate() {
            let mut next = pool.next;
            let mut hops = 0;
            while next != NONE {
                let p = self
                    .pools
                    .get(next as usize)
                    .ok_or("missing downstream pool")?;
                hops += 1;
                if p.class != PoolClass::Persistent || hops > self.pools.len() {
                    return Err("invalid pool chain".into());
                }
                next = p.next;
            }
            // Failed regions unlink their quotas. An existing pool may therefore
            // have only a subset of its original kinds, or no surviving quota.
            for (ordinal, q) in pool.quotas.iter().enumerate() {
                let r = self
                    .regions
                    .get_mut(q.region as usize)
                    .ok_or("missing quota region")?;
                if r.failed
                    || r.shares.last().is_some_and(|s| s.0 == i as u32)
                    || r.kind.0 as usize >= self.kinds.len()
                {
                    return Err("duplicate quota or unknown kind".into());
                }
                r.shares.push((i as u32, ordinal as u32));
                committed[q.region as usize] += u64::from(q.quota);
            }
        }
        for (i, r) in self.regions.iter_mut().enumerate() {
            if r.kind.0 as usize >= self.kinds.len()
                || r.mapping_generation == 0
                || r.closed.start > r.closed.end
                || r.closed.end > r.len
                || r.base.checked_add(r.len).is_none()
                || !r.failed && committed[i] > u64::from(r.len)
                || !r.failed
                    && !r.shares.is_empty()
                    && r.arena.is_some() != (self.span_mask & (1 << r.kind.0) != 0)
            {
                return Err("invalid directory region or quota".into());
            }
            if let Some(arena) = &mut r.arena {
                arena.restore_identity(r.len)?;
            }
        }
        Ok(())
    }

    fn restore_pages(&mut self) -> Result<(), String> {
        if self.pages.len() > END as usize
            || self.page_count as usize > self.pages.len()
            || self.next_incarnation == 0
            || self
                .page_incarnations
                .iter()
                .any(|&g| g >= self.next_incarnation)
        {
            return Err("invalid page allocator".into());
        }
        self.table = HashTable::with_capacity(
            self.page_count as usize + (self.page_count as usize / 32).min(1 << 20),
        );
        for (i, p) in self.pages.iter().enumerate().filter(|(_, p)| p.depth != 0) {
            // Establish uniqueness while touching each bucket to build the
            // index. A second round of random probes can dwarf a full scan.
            let hashbrown::hash_table::Entry::Vacant(entry) = self.table.entry(
                p.key_lo,
                |&id| self.pages[id as usize].key() == p.key(),
                |&id| self.pages[id as usize].key_lo,
            ) else {
                return Err("duplicate directory page key".into());
            };
            entry.insert(i as u32);
        }
        check_free_chain(&self.pages, self.free_page, |p| {
            (p.depth == 0).then_some(p.prev)
        })?;
        check_free_chain(&self.nodes, self.nodes.free, |n| {
            (!n.live).then_some(n.parent)
        })?;
        if self
            .nodes
            .first()
            .is_none_or(|r| !r.live || r.parent != NONE || r.first != NONE || r.end != NONE)
            || self.nodes.iter().filter(|n| n.live).count() != self.nodes.count as usize + 1
        {
            return Err("invalid segment root or count".into());
        }
        for i in 1..self.nodes.len() {
            let n = &self.nodes[i];
            if !n.live {
                continue;
            }
            let key = self
                .pages
                .get(n.first as usize)
                .ok_or("missing segment head")?
                .key();
            let parent = n.parent;
            let parent = self
                .nodes
                .get_mut(parent as usize)
                .ok_or("missing parent")?;
            if !parent.live || parent.children.get(key).is_some() {
                return Err("invalid segment parent or duplicate edge".into());
            }
            parent.children.insert(key, i as u32);
        }
        Ok(())
    }
}

fn check_free_chain<T>(
    rows: &[T],
    mut head: u32,
    next: impl Fn(&T) -> Option<u32>,
) -> Result<(), String> {
    let mut left = rows.iter().filter(|row| next(row).is_some()).count();
    while head != NONE {
        left = left.checked_sub(1).ok_or("cyclic free list")?;
        head = rows
            .get(head as usize)
            .and_then(&next)
            .ok_or("invalid free list")?;
    }
    if left != 0 {
        return Err("incomplete free list".into());
    }
    Ok(())
}

fn check_handles<T>(
    rows: &[T],
    free: &[u32],
    state: impl Fn(&T) -> (bool, u32),
) -> Result<(), String> {
    let mut seen = vec![false; rows.len()];
    for &id in free {
        let bit = seen.get_mut(id as usize).ok_or("invalid free handle")?;
        if std::mem::replace(bit, true) {
            return Err("duplicate free handle".into());
        }
    }
    for (row, free) in rows.iter().zip(seen) {
        let (live, generation) = state(row);
        // A failed first admission can recycle an unissued lease at generation zero.
        if live == free || live && generation == 0 {
            return Err("inconsistent grant allocator".into());
        }
    }
    Ok(())
}

impl Directory {
    /// Whether this exact pin generation still needs an unpin, even if broken.
    pub fn migration_has_pin(&self, id: crate::PinId) -> bool {
        self.pin_idx(id).is_ok()
    }

    /// Whether this exact transfer generation still requires a completion.
    pub fn migration_has_ticket(&self, ticket: Ticket) -> bool {
        self.ticket_idx(ticket).is_ok()
    }

    /// Resolve a router pool binding against the imported physical layout.
    pub fn migration_pool_class(&self, pool: PoolId) -> Option<PoolClass> {
        self.pools.get(pool.0 as usize).map(|p| p.class)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_image_does_not_publish_or_consume_target_policies() {
        let mut source = Directory::new(&[Coverage::EveryPage]);
        let region = source.add_region(KindId(0), 2).unwrap();
        let now = Instant::now();
        let good = source.migration_export(now).unwrap();
        let mut target = Directory::with_placement(&source.kinds, Box::new(DefaultPlacement));
        target.set_eviction_policy(Some(Box::new(
            crate::IdleExpiration::new(Duration::from_secs(1)).unwrap(),
        )));
        let mut bad = good.clone();
        bad[10] ^= 8;
        let mut trailing = good.clone();
        trailing.push(0);
        source.regions[region.0 as usize].mapping_generation = 0;
        let invalid_region = source.migration_export(now).unwrap();
        for image in [&good[..good.len() - 1], &bad, &trailing, &invalid_region] {
            assert!(target.migration_import(image, now).is_err());
            assert!(
                target
                    .migration_import_from(image, image.len() as u64, now)
                    .is_err()
            );
            assert!(target.regions.is_empty());
            assert!(target.placement.is_some() && target.eviction.is_some());
        }
        let mut incompatible = Directory::new(&[Coverage::Boundary]);
        assert!(incompatible.migration_import(&good, now).is_err());
        let shifted = now + Duration::from_secs(2);
        target.migration_import(&good, shifted).unwrap();
        assert_eq!(
            target.clock_origin,
            source.clock_origin + Duration::from_secs(2)
        );
        assert!(target.placement.is_some() && target.eviction.is_some());
        assert!(target.migration_import(&good, shifted).is_err());
    }
}
