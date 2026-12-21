//! Cooperatively copy large slabs before the base cut. Between slices the
//! router can keep mutating the source. The dirty index repairs every such
//! write at the cut before the independent image leaves the owner thread.
use super::*;
use crate::Slab;
use std::sync::Arc;
use zerocopy::FromZeros;

#[derive(Serialize)]
struct Small<'a>(#[serde(with = "Metadata")] &'a Directory);
#[derive(Deserialize)]
struct OwnedSmall(#[serde(with = "Metadata")] Directory);

/// An opaque partial copy. Use only with the same source during one capture.
pub struct DirectoryCopy {
    capture: Arc<Base>,
    pages: Vec<Page>,
    generations: Vec<u64>,
    parents: Vec<u64>,
    members: Vec<Member>,
    spill: Vec<Spill>,
    nodes: Vec<Node>,
    entries: Vec<SlotEntry>,
    ranges: Vec<std::ops::Range<usize>>,
    sizes: [usize; 6],
}

fn reserved<T>(len: usize) -> Result<Vec<T>, String> {
    let mut data = Vec::new();
    data.try_reserve_exact(len.saturating_add((len / 32).min(1 << 20)))
        .map_err(|e| e.to_string())?;
    Ok(data)
}

fn copy<T: Clone>(
    dst: &mut Vec<T>,
    src: &[T],
    size: usize,
    left: &mut usize,
) -> Result<bool, String> {
    copy_rows(dst, src, size, left, Vec::extend_from_slice)
}

// Child edges are derived on import. A single root can have millions of
// children, so cloning the lookup table would defeat the per-slice budget.
fn snapshot_node(n: &Node) -> Node {
    Node {
        parent: n.parent,
        start: n.start,
        children: Children::new(),
        live: n.live,
        data: n.data.clone(),
    }
}

fn copy_rows<T>(
    dst: &mut Vec<T>,
    src: &[T],
    size: usize,
    left: &mut usize,
    extend: impl FnOnce(&mut Vec<T>, &[T]),
) -> Result<bool, String> {
    let width = std::mem::size_of::<T>().max(1);
    let end = size.min(dst.len() + *left / width);
    let rows = src
        .get(dst.len()..end)
        .ok_or("slab shrank during precopy")?;
    *left -= rows.len() * width;
    extend(dst, rows);
    Ok(end == size)
}

fn repair<T: Clone>(dst: Vec<T>, src: &Slab<T>) -> Result<Slab<T>, String> {
    repair_rows(dst, src, Clone::clone)
}

fn repair_rows<T>(
    mut dst: Vec<T>,
    src: &Slab<T>,
    project: impl Fn(&T) -> T,
) -> Result<Slab<T>, String> {
    for i in src.changes()? {
        let i = i as usize;
        if i == dst.len() {
            dst.push(project(&src[i]))
        } else {
            *dst.get_mut(i).ok_or("invalid dirty slab index")? = project(&src[i]);
        }
    }
    if dst.len() != src.len() {
        return Err("incomplete slab copy".into());
    }
    Ok(dst.into())
}

/// The frozen copy is only suitable for serialization. Its derived indices
/// are rebuilt and verified by the receiving directory.
pub struct FrozenDirectory(Directory);
impl FrozenDirectory {
    pub fn export(self, origin: Instant, out: impl Write) -> Result<(), String> {
        self.0.migration_export_to(origin, out)
    }
}

impl Directory {
    pub fn migration_precopy(&mut self) -> Result<DirectoryCopy, String> {
        if self.capture.is_some() {
            return Err("directory capture already active".into());
        }
        let mut ranges = Vec::new();
        for r in &self.regions {
            if !r.failed && r.slots.fresh != 0 {
                ranges.push(r.base as usize..r.base as usize + r.slots.fresh as usize);
            }
        }
        let pages = reserved(self.pages.len())?;
        let generations = reserved(self.page_incarnations.len())?;
        let parents = reserved(self.page_parent_incarnations.len())?;
        let members = reserved(self.members.len())?;
        let spill = reserved(self.spill.len())?;
        let nodes = reserved(self.nodes.len())?;
        let entries = SlotEntry::new_vec_zeroed(self.objects.entries.len())
            .map_err(|_| "slot precopy allocation")?;
        self.migration_start_delta()?;
        Ok(DirectoryCopy {
            capture: self.capture.as_ref().unwrap().clone(),
            pages,
            generations,
            parents,
            members,
            spill,
            nodes,
            entries,
            ranges,
            sizes: [
                self.pages.len(),
                self.page_incarnations.len(),
                self.page_parent_incarnations.len(),
                self.members.len(),
                self.spill.len(),
                self.nodes.len(),
            ],
        })
    }
}

impl DirectoryCopy {
    fn check(&self, src: &Directory) -> Result<(), String> {
        // An abort followed by a retry can have identical layout and lengths
        // but a different dirty set. Only the original journal can repair S.
        if src
            .capture
            .as_ref()
            .is_none_or(|base| !Arc::ptr_eq(base, &self.capture))
        {
            return Err("directory copy cancelled or source changed".into());
        }
        Ok(())
    }

    pub fn advance(&mut self, src: &Directory, bytes: usize) -> Result<bool, String> {
        self.check(src)?;
        if bytes < 1024 || src.objects.entries.len() != self.entries.len() {
            return Err("invalid precopy session or budget".into());
        }
        let mut left = bytes;
        if !copy(&mut self.pages, &src.pages, self.sizes[0], &mut left)?
            || !copy(
                &mut self.generations,
                &src.page_incarnations,
                self.sizes[1],
                &mut left,
            )?
            || !copy(
                &mut self.parents,
                &src.page_parent_incarnations,
                self.sizes[2],
                &mut left,
            )?
            || !copy(&mut self.members, &src.members, self.sizes[3], &mut left)?
            || !copy(&mut self.spill, &src.spill, self.sizes[4], &mut left)?
            || !copy_rows(
                &mut self.nodes,
                &src.nodes.entries,
                self.sizes[5],
                &mut left,
                |dst, rows| dst.extend(rows.iter().map(snapshot_node)),
            )?
        {
            return Ok(false);
        }
        while let Some(range) = self.ranges.last_mut() {
            let n = range.len().min(left / std::mem::size_of::<SlotEntry>());
            if n == 0 {
                return Ok(false);
            }
            let slice = range.start..range.start + n;
            self.entries[slice.clone()].copy_from_slice(&src.objects.entries[slice]);
            range.start += n;
            left -= n * std::mem::size_of::<SlotEntry>();
            if range.start == range.end {
                self.ranges.pop();
            }
        }
        Ok(true)
    }

    pub fn freeze(self, src: &mut Directory) -> Result<FrozenDirectory, String> {
        self.check(src)?;
        if !self.ranges.is_empty()
            || self.nodes.len() != self.sizes[5]
            || src.objects.entries.len() != self.entries.len()
        {
            return Err("incomplete directory precopy".into());
        }
        let bytes = postcard::to_stdvec(&Small(src)).map_err(|e| e.to_string())?;
        let OwnedSmall(mut image) = postcard::from_bytes(&bytes).map_err(|e| e.to_string())?;
        image.clock_origin = src.clock_origin;
        image.pages = repair(self.pages, &src.pages)?;
        image.page_incarnations = repair(self.generations, &src.page_incarnations)?;
        image.page_parent_incarnations = repair(self.parents, &src.page_parent_incarnations)?;
        image.members = repair(self.members, &src.members)?;
        image.spill = repair(self.spill, &src.spill)?;
        image.nodes.entries = repair_rows(self.nodes, &src.nodes.entries, snapshot_node)?;
        image.nodes.free = src.nodes.free;
        image.nodes.count = src.nodes.count;
        image.objects.entries = repair(self.entries, &src.objects.entries)?;
        image.objects.chunks = src.objects.chunks.clone();
        src.migration_stop_delta();
        Ok(FrozenDirectory(image))
    }
}
