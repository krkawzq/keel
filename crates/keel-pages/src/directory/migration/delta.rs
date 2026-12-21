//! Cumulative post-images relative to an authenticated base. The caller owns
//! the transfer identity and discards the entire passive shadow on any error.
use super::*;
use crate::Slab;
use std::collections::{HashMap, HashSet};

mod validate;

const DELTA: &[u8; 8] = b"KLPDIFF\x02";

#[derive(Serialize, Deserialize, PartialEq, Eq)]
pub(in crate::directory) struct Base {
    layout: [u8; 32],
    next_incarnation: u64,
    lengths: [usize; 4],
}

impl Base {
    fn at(d: &Directory) -> Result<Self, String> {
        let regions: Vec<_> = d
            .regions
            .iter()
            .map(|r| {
                (
                    r.kind,
                    r.base,
                    r.len,
                    &r.closed,
                    r.mapping_generation,
                    r.failed,
                    r.draining,
                    r.evacuating,
                    r.locality,
                    r.arena.as_ref().map(|a| {
                        (
                            a.alignment(),
                            a.max_object_bytes(),
                            a.stats().capacity_bytes,
                        )
                    }),
                )
            })
            .collect();
        let pools: Vec<_> = d
            .pools
            .iter()
            .map(|p| {
                let quotas: Vec<_> = p
                    .quotas
                    .iter()
                    .map(|q| (q.region, q.quota, q.byte_limit))
                    .collect();
                (p.class, p.next, quotas)
            })
            .collect();
        let bytes = postcard::to_stdvec(&(&d.kinds, d.span_mask, regions, pools))
            .map_err(|e| e.to_string())?;
        Ok(Self {
            layout: *blake3::hash(&bytes).as_bytes(),
            next_incarnation: d.next_incarnation,
            lengths: [d.pages.len(), d.nodes.len(), d.members.len(), d.spill.len()],
        })
    }
}

#[derive(Serialize)]
struct Meta<'a>(#[serde(with = "Metadata")] &'a Directory);

type Rows<T> = Vec<(u32, T)>;

#[derive(Deserialize)]
struct Patch {
    base: Base,
    offset: i128,
    #[serde(with = "Metadata")]
    state: Directory,
    free_node: u32,
    node_count: u32,
    pages: Rows<(Page, u64, u64)>,
    nodes: Rows<Node>,
    members: Rows<Member>,
    spill: Rows<Spill>,
    slots: Rows<SlotEntry>,
}

fn changes<T>(slab: &Slab<T>) -> Result<Rows<&T>, String> {
    Ok(slab
        .changes()?
        .into_iter()
        .map(|i| (i, &slab[i as usize]))
        .collect())
}

fn check_ids<T>(rows: &Rows<T>, len: usize, limit: usize) -> Result<(), String> {
    let mut end = len;
    let mut last = None;
    for &(id, _) in rows {
        if last >= Some(id) || id as usize > end || id as usize >= limit {
            return Err("out-of-order or invalid directory delta index".into());
        }
        last = Some(id);
        end += usize::from(id as usize == end);
    }
    Ok(())
}

fn put<T>(slab: &mut Slab<T>, id: u32, value: T) {
    if id as usize == slab.len() {
        slab.push(value);
    } else {
        slab[id as usize] = value;
    }
}

impl Directory {
    /// Start recording cumulative changes in the same owner turn as the base
    /// export. Layout changes require a fresh attempt.
    pub fn migration_start_delta(&mut self) -> Result<(), String> {
        if self.capture.is_some() {
            return Err("directory capture already active".into());
        }
        self.capture = Some(std::sync::Arc::new(Base::at(self)?));
        self.pages.start();
        self.page_incarnations.start();
        self.page_parent_incarnations.start();
        self.nodes.entries.start();
        self.members.start();
        self.spill.start();
        self.objects.entries.start();
        Ok(())
    }

    /// Release the source journal on abort or after the final handoff.
    pub fn migration_stop_delta(&mut self) {
        self.capture = None;
        self.pages.stop();
        self.page_incarnations.stop();
        self.page_parent_incarnations.stop();
        self.nodes.entries.stop();
        self.members.stop();
        self.spill.stop();
        self.objects.entries.stop();
    }

    /// Export all changes since tracking started. A read never clears the journal.
    pub fn migration_delta(&self, origin: Instant) -> Result<Vec<u8>, String> {
        let base = self
            .capture
            .as_deref()
            .ok_or("inactive directory capture")?;
        if Base::at(self)?.layout != base.layout {
            return Err("directory layout changed during capture".into());
        }
        let offset = self
            .clock_origin
            .saturating_duration_since(origin)
            .as_nanos() as i128
            - origin
                .saturating_duration_since(self.clock_origin)
                .as_nanos() as i128;
        let mut ids = self.pages.changes()?;
        ids.extend(self.page_incarnations.changes()?);
        ids.extend(self.page_parent_incarnations.changes()?);
        ids.sort_unstable();
        ids.dedup();
        let pages: Rows<_> = ids
            .into_iter()
            .map(|id| {
                let i = id as usize;
                (
                    id,
                    (
                        &self.pages[i],
                        self.page_incarnations[i],
                        self.page_parent_incarnations[i],
                    ),
                )
            })
            .collect();
        let mut bytes = postcard::to_io(
            &(
                base,
                offset,
                Meta(self),
                self.nodes.free,
                self.nodes.count,
                pages,
                changes(&self.nodes.entries)?,
                changes(&self.members)?,
                changes(&self.spill)?,
                changes(&self.objects.entries)?,
            ),
            DELTA.to_vec(),
        )
        .map_err(|e| e.to_string())?;
        let hash = blake3::hash(&bytes[DELTA.len()..]);
        bytes.extend_from_slice(hash.as_bytes());
        Ok(bytes)
    }

    /// Apply once to an isolated shadow imported from the same authenticated
    /// base and monotonic origin. On any error the caller MUST discard it.
    pub fn migration_apply_delta(&mut self, bytes: &[u8], origin: Instant) -> Result<(), String> {
        if self.capture.is_some() {
            return Err("cannot replay onto a capturing directory".into());
        }
        let data = bytes
            .strip_prefix(DELTA)
            .ok_or("unknown directory delta version")?;
        let (body, digest) = data.split_at(data.len().saturating_sub(32));
        if blake3::hash(body).as_bytes() != digest {
            return Err("directory delta checksum mismatch".into());
        }
        let (patch, tail): (Patch, _) =
            postcard::take_from_bytes(body).map_err(|e| e.to_string())?;
        if !tail.is_empty() {
            return Err("trailing directory delta bytes".into());
        }
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.apply_patch(patch, origin)
        }))
        .map_err(|_| "invalid directory delta cross-reference")?
    }

    fn apply_patch(&mut self, patch: Patch, origin: Instant) -> Result<(), String> {
        let offset = self
            .clock_origin
            .saturating_duration_since(origin)
            .as_nanos() as i128
            - origin
                .saturating_duration_since(self.clock_origin)
                .as_nanos() as i128;
        if patch.offset != offset
            || Base::at(self)? != patch.base
            || Base::at(&patch.state)?.layout != patch.base.layout
            || patch.state.next_incarnation < self.next_incarnation
        {
            return Err("directory delta base mismatch".into());
        }
        check_ids(&patch.pages, self.pages.len(), END as usize)?;
        check_ids(&patch.nodes, self.nodes.len(), END as usize)?;
        check_ids(&patch.members, self.members.len(), NONE as usize)?;
        check_ids(&patch.spill, self.spill.len(), NONE as usize)?;
        check_ids(
            &patch.slots,
            self.objects.entries.len(),
            self.objects.entries.len(),
        )?;
        let checks = validate::Affected::prepare(self, &patch)?;
        let Patch {
            state: mut next,
            free_node,
            node_count,
            pages,
            nodes,
            members,
            spill,
            slots,
            ..
        } = patch;
        next.clock_origin = self.clock_origin;
        next.every = std::mem::take(&mut self.every);
        next.ordinal = std::mem::take(&mut self.ordinal);
        next.every_mask = self.every_mask;
        next.boundary_mask = self.boundary_mask;
        next.request_mask = self.request_mask;
        next.eviction = self.eviction.take();
        next.placement = self.placement.take();
        next.catalog.restore_indexes()?;
        next.frontiers.restore_indexes()?;
        next.restore_layout()?;

        // Remove old edges while their original head keys still resolve. A
        // reused ID can be both the parent and the child of other dirty nodes.
        for &(id, _) in &nodes {
            if let Some(old) = self.nodes.get(id as usize)
                && id != ROOT
                && old.live
            {
                let parent = old.parent;
                let key = self.first_key(id);
                self.nodes[parent as usize].children.remove(key);
            }
        }
        for &(id, _) in &pages {
            if let Some(old) = self.pages.get(id as usize)
                && old.depth != 0
            {
                self.table
                    .find_entry(old.key_lo, |&i| i == id)
                    .map_err(|_| "missing base page key")?
                    .remove();
            }
        }

        next.pages = std::mem::take(&mut self.pages);
        next.page_incarnations = std::mem::take(&mut self.page_incarnations);
        next.page_parent_incarnations = std::mem::take(&mut self.page_parent_incarnations);
        next.table = std::mem::take(&mut self.table);
        for (id, (page, generation, parent)) in pages {
            if page.depth != 0 {
                if next.lookup(page.key()).is_some() {
                    return Err("duplicate directory delta page key".into());
                }
                next.table
                    .insert_unique(page.key_lo, id, |&i| next.pages[i as usize].key_lo);
            }
            put(&mut next.pages, id, page);
            put(&mut next.page_incarnations, id, generation);
            put(&mut next.page_parent_incarnations, id, parent);
        }
        next.nodes.entries = std::mem::take(&mut self.nodes.entries);
        next.nodes.free = free_node;
        next.nodes.count = node_count;
        for (id, mut node) in nodes {
            if let Some(old) = next.nodes.get_mut(id as usize) {
                std::mem::swap(&mut old.children, &mut node.children);
            }
            put(&mut next.nodes.entries, id, node);
        }
        for &id in &checks.nodes {
            let node = &next.nodes[id as usize];
            if id != ROOT && node.live {
                let parent = node.parent;
                let key = next.first_key(id);
                let parent = &mut next.nodes[parent as usize];
                if !parent.live || parent.children.get(key).is_some() {
                    return Err("invalid delta segment edge".into());
                }
                parent.children.insert(key, id);
            }
        }
        next.members = std::mem::take(&mut self.members);
        for (id, member) in members {
            put(&mut next.members, id, member);
        }
        next.spill = std::mem::take(&mut self.spill);
        for (id, item) in spill {
            put(&mut next.spill, id, item);
        }
        next.objects = std::mem::take(&mut self.objects);
        for (id, slot) in slots {
            next.objects.entries[id as usize] = slot;
        }
        next.restore_grants()?;
        checks.validate(&next)?;
        next.catalog.install_read_floor();
        next.mutation_epoch = self.mutation_epoch.wrapping_add(1);
        next.advise_hugepages();
        *self = next;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn directory() -> (Directory, PoolId) {
        let mut source = Directory::new(&[Coverage::EveryPage]);
        let r = source.add_region(KindId(0), 65_536).unwrap();
        let w = source
            .add_pool(&PoolSpec {
                class: PoolClass::Workspace,
                quotas: &[(r, 65_536)],
                next: None,
            })
            .unwrap();
        (source, w)
    }

    fn admit(d: &mut Directory, w: PoolId, count: u32) -> LeaseId {
        d.admit(&Admit {
            keys: &[],
            use_pages: 0,
            workspace: w,
            new_pages: count,
            private: &[],
            need: KindSet::new(),
            accounted: 0,
        })
        .unwrap()
    }

    #[test]
    fn replay_sparse_write_then_release_and_reuse() {
        let (mut d, w) = directory();
        for key in 0..2048 {
            let lease = admit(&mut d, w, 1);
            d.seal(lease, PageKey(key), &[]).unwrap();
            d.release(lease).unwrap();
        }
        let now = Instant::now();
        let base = d.migration_export(now).unwrap();
        d.migration_start_delta().unwrap();
        assert!(d.migration_start_delta().is_err());
        let lease = admit(&mut d, w, 2);
        d.seal(lease, PageKey(9000), &[]).unwrap();
        let replay = |d: &Directory| {
            let mut b = Directory::new(d.kinds());
            b.migration_import(&base, now).unwrap();
            let patch = d.migration_delta(now).unwrap();
            assert!(patch.len() * 10 < base.len());
            assert_eq!(patch, d.migration_delta(now).unwrap());
            b.migration_apply_delta(&patch, now).unwrap();
            b.check_invariants().unwrap();
            assert_eq!(
                b.migration_export(now).unwrap(),
                d.migration_export(now).unwrap()
            );
            b
        };
        assert!(replay(&d).lease(lease).is_some());
        d.release(lease).unwrap();
        let next = admit(&mut d, w, 1);
        d.seal(next, PageKey(9001), &[]).unwrap();
        d.release(next).unwrap();
        assert!(replay(&d).lease(lease).is_none());
        assert!(d.nodes.entries.changes().unwrap().len() < 10);
        assert!(d.members.changes().unwrap().len() < 10);
        assert_eq!(d.objects.entries.changes().unwrap().len(), 2);
        d.migration_stop_delta();
        assert!(d.migration_delta(now).is_err());
        d.migration_start_delta().unwrap();
        d.add_region(KindId(0), 1).unwrap();
        assert!(d.migration_delta(now).is_err());
    }

    #[test]
    fn reject_corruption_and_semantically_invalid_updates() {
        let (mut d, w) = directory();
        let now = Instant::now();
        let base = d.migration_export(now).unwrap();
        d.migration_start_delta().unwrap();
        let lease = admit(&mut d, w, 2);
        d.seal(lease, PageKey(1), &[]).unwrap();
        d.seal(lease, PageKey(2), &[]).unwrap();
        let reject = |delta: &[u8], origin| {
            let mut b = Directory::new(&[Coverage::EveryPage]);
            b.migration_import(&base, now).unwrap();
            assert!(b.migration_apply_delta(delta, origin).is_err());
        };
        let mut damaged = d.migration_delta(now).unwrap();
        reject(&damaged, now + Duration::from_secs(1));
        damaged[13] ^= 0x10;
        reject(&damaged, now);
        let parent = d.page_parent_incarnations[1];
        d.page_parent_incarnations[1] = 0;
        reject(&d.migration_delta(now).unwrap(), now);
        d.page_parent_incarnations[1] = parent;
        d.pages[1].key_lo = d.pages[0].key_lo;
        reject(&d.migration_delta(now).unwrap(), now);
        d.pages[1].key_lo = 2;
        d.objects.entries[1].b += 1;
        reject(&d.migration_delta(now).unwrap(), now);
    }
}
