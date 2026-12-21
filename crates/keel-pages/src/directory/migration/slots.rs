//! Regions own the physical layout. Transmit only the touched prefix of
//! each live region, in physical order even when region IDs were recycled.
use super::*;
use serde::{
    Deserializer, Serializer,
    de::{DeserializeSeed, Error, SeqAccess, Visitor},
    ser::SerializeSeq,
};
use std::fmt;
use zerocopy::FromZeros;

const BLOCK: u32 = 4096;

// Runs preserve all descriptor bits. The first word often advances by one
// for successive owner pages or links adjacent slots on a free list.
#[derive(Serialize, Deserialize)]
struct Run {
    first: SlotEntry,
    len: u16,
    stride: i8,
}

impl Run {
    fn take(entries: &[SlotEntry]) -> Self {
        let first = entries[0];
        let stride = match entries
            .get(1)
            .map(|next| i64::from(next.a) - i64::from(first.a))
        {
            Some(1) => 1,
            Some(-1) => -1,
            _ => 0,
        };
        let mut len = 1;
        let mut last = first;
        for &next in &entries[1..] {
            let Some(a) = last.a.checked_add_signed(i32::from(stride)) else {
                break;
            };
            last.a = a;
            if next != last {
                break;
            }
            len += 1;
        }
        Self { first, len, stride }
    }
}

fn layout(regions: &[Region]) -> Result<(Vec<(usize, &Region)>, usize, usize), &'static str> {
    let mut physical: Vec<_> = regions
        .iter()
        .enumerate()
        .filter(|(_, r)| r.len != 0)
        .collect();
    physical.sort_unstable_by_key(|(_, r)| r.base);
    let mut end = 0u32;
    let mut blocks = 0;
    for (_, r) in &physical {
        if end.checked_next_multiple_of(CHUNK) != Some(r.base) || r.slots.fresh > r.len {
            return Err("invalid physical slot layout");
        }
        end = r
            .base
            .checked_add(r.len)
            .filter(|&n| n < NONE)
            .ok_or("slot range overflow")?;
        if !r.failed {
            blocks += r.slots.fresh.div_ceil(BLOCK) as usize;
        }
    }
    Ok((physical, end as usize, blocks))
}

pub(super) struct Blocks<'a>(pub(super) &'a Directory);

impl Serialize for Blocks<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let (regions, end, blocks) = layout(&self.0.regions).map_err(serde::ser::Error::custom)?;
        if end != self.0.objects.entries.len() {
            return Err(serde::ser::Error::custom("invalid object table length"));
        }
        let mut seq = serializer.serialize_seq(Some(blocks))?;
        let mut runs = Vec::new();
        for (_, r) in regions {
            if r.failed {
                continue;
            }
            let prefix =
                &self.0.objects.entries[r.base as usize..(r.base + r.slots.fresh) as usize];
            for mut block in prefix.chunks(BLOCK as usize) {
                runs.clear();
                while !block.is_empty() {
                    let run = Run::take(block);
                    block = &block[run.len as usize..];
                    runs.push(run);
                }
                seq.serialize_element(&runs)?;
            }
        }
        seq.end()
    }
}

// Decode the header first so geometry and allocator cursors, not wire run
// lengths, determine how much space to allocate and where each block ends.
impl<'de> Deserialize<'de> for Import {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ImageVisitor;
        impl<'de> Visitor<'de> for ImageVisitor {
            type Value = Import;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("directory header and physical slot blocks")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Import, A::Error> {
                let Header(pages, offset, mut dir) = seq
                    .next_element()?
                    .ok_or_else(|| A::Error::custom("missing header"))?;
                pages.install(&mut dir);
                dir.objects = seq
                    .next_element_seed(Blocks(&dir))?
                    .ok_or_else(|| A::Error::custom("missing slot blocks"))?;
                Ok(Import(offset, dir))
            }
        }
        deserializer.deserialize_tuple(2, ImageVisitor)
    }
}

impl<'de> DeserializeSeed<'de> for Blocks<'_> {
    type Value = ObjectTable;
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<ObjectTable, D::Error> {
        deserializer.deserialize_seq(self)
    }
}

impl<'de> Visitor<'de> for Blocks<'_> {
    type Value = ObjectTable;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("slot blocks matching region cursors")
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<ObjectTable, A::Error> {
        let (regions, end, blocks) = layout(&self.0.regions).map_err(A::Error::custom)?;
        if seq.size_hint() != Some(blocks) {
            return Err(A::Error::custom("wrong number of slot blocks"));
        }
        // Keep the dense index for ordinary lookups. The allocator can map
        // fresh suffixes to demand-zero memory until the first assignment.
        let mut objects = ObjectTable {
            entries: SlotEntry::new_vec_zeroed(end)
                .map_err(|_| A::Error::custom("slot allocation failed"))?
                .into(),
            chunks: Vec::new(),
        };
        let mut cursor = 0;
        objects
            .chunks
            .try_reserve_exact(end.div_ceil(CHUNK as usize))
            .map_err(A::Error::custom)?;
        for (id, r) in regions {
            let end = (r.base + r.len) as usize;
            objects.chunks.resize(
                end.div_ceil(CHUNK as usize),
                SlotChunk {
                    region: id as u32,
                    kind: r.kind,
                },
            );
            if r.failed {
                objects.entries[cursor..end].fill(SlotEntry::DEAD);
                cursor = end;
                continue;
            }
            objects.entries[cursor..r.base as usize].fill(SlotEntry::DEAD);
            cursor = r.base as usize;
            let prefix = (r.base + r.slots.fresh) as usize;
            for block in objects.entries[cursor..prefix].chunks_mut(BLOCK as usize) {
                seq.next_element_seed(SlotBlock(block))?
                    .ok_or_else(|| A::Error::custom("missing slot block"))?;
            }
            cursor = end;
        }
        Ok(objects)
    }
}

struct SlotBlock<'a>(&'a mut [SlotEntry]);

impl<'de> DeserializeSeed<'de> for SlotBlock<'_> {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        d.deserialize_seq(self)
    }
}

impl<'de> Visitor<'de> for SlotBlock<'_> {
    type Value = ();
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("bounded slot runs")
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        let mut remaining = self.0;
        while let Some(run) = seq.next_element::<Run>()? {
            if run.len == 0 || !(-1..=1).contains(&run.stride) || run.len as usize > remaining.len()
            {
                return Err(A::Error::custom("invalid slot run"));
            }
            let (dst, tail) = remaining.split_at_mut(run.len as usize);
            remaining = tail;
            for (i, entry) in dst.iter_mut().enumerate() {
                let a = run
                    .first
                    .a
                    .checked_add_signed(i32::from(run.stride) * i as i32)
                    .ok_or_else(|| A::Error::custom("slot run overflow"))?;
                *entry = SlotEntry { a, ..run.first };
            }
        }
        if !remaining.is_empty() {
            return Err(A::Error::custom("short slot block"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn migration_rebuilds_fresh_extents_and_recycled_regions_in_physical_order() {
        let kinds = [Coverage::EveryPage];
        let mut dir = Directory::new(&kinds);
        let old = dir.add_region(KindId(0), BLOCK + 7).unwrap();
        let tail = dir.add_region(KindId(0), BLOCK * 2 + 1).unwrap();
        dir.fail_region(old);
        let replacement = dir.add_region_recycling(KindId(0), BLOCK + 7).unwrap();
        let pool = dir
            .add_pool(&PoolSpec {
                class: PoolClass::Workspace,
                quotas: &[(replacement, BLOCK + 7), (tail, BLOCK * 2 + 1)],
                next: None,
            })
            .unwrap();
        let now = Instant::now();
        let mut target = Directory::new(&kinds);
        let image = dir.migration_export(now).unwrap();
        target.migration_import(&image, now).unwrap();
        assert_eq!(target.migration_export(now).unwrap(), image);
        assert!(target.slot_state(SlotId::new(old, 0)).is_none());
        for d in [&mut dir, &mut target] {
            let generation = d.exclude_extent(tail, 17..BLOCK + 9).unwrap();
            d.check_invariants().unwrap();
            d.include_extent(tail, generation, true).unwrap();
            d.check_invariants().unwrap();
            d.exclude_extent(replacement, 3..7).unwrap();
            let lease = d
                .admit(&Admit {
                    keys: &[],
                    use_pages: 0,
                    need: KindSet::new(),
                    workspace: pool,
                    new_pages: 23,
                    private: &[],
                    accounted: 0,
                })
                .unwrap();
            d.release(lease).unwrap();
            d.check_invariants().unwrap();
        }
        let original = dir.migration_export(now).unwrap();
        assert_eq!(target.migration_export(now).unwrap(), original);
        let mut restored = Directory::new(&kinds);
        restored.migration_import(&original, now).unwrap();
        assert_eq!(&restored.objects.entries[..], &dir.objects.entries[..]);
    }

    #[test]
    fn migration_rejects_runs_outside_the_allocator_cursor() {
        let mut source = Directory::new(&[Coverage::EveryPage]);
        let region = source.add_region(KindId(0), 2).unwrap();
        source
            .add_pool(&PoolSpec {
                class: PoolClass::Workspace,
                quotas: &[(region, 2)],
                next: None,
            })
            .unwrap();
        source.exclude_extent(region, 0..2).unwrap();
        let mut target = Directory::new(&source.kinds);
        let now = Instant::now();
        for (len, stride) in [(0, 0), (1, 0), (3, 0), (2, 2), (2, 1)] {
            let blocks = vec![vec![Run {
                first: SlotEntry::FREE,
                len,
                stride,
            }]];
            let encoded =
                postcard::to_stdvec(&(Export(pages::Blocks(&source), 0, &source), blocks)).unwrap();
            let mut bad = FORMAT.to_vec();
            bad.extend_from_slice(&encoded);
            bad.extend_from_slice(blake3::hash(&encoded).as_bytes());
            assert!(target.migration_import(&bad, now).is_err());
            assert!(target.regions.is_empty());
        }
        target
            .migration_import(&source.migration_export(now).unwrap(), now)
            .unwrap();
    }
}
