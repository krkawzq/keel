//! Explicit model opt-in for an ordered, padding-free stream of fixed rank shards.
//! The model must guarantee that concatenation has the same meaning on both ends.
use crate::{
    KindId, LayoutError, LogicalCopy, RankSlice, RegionTopology, TransferPlanner, TransferStep,
};

#[derive(Default)]
pub struct ContiguousShards;

// Visit the selected ranks in declaration order. The topology snapshot owns
// all descriptors for the entire batch, including non-contiguous rank groups.
fn shards(
    topology: &RegionTopology,
    index: u32,
) -> Result<impl ExactSizeIterator<Item = Result<(u32, u64), LayoutError>> + '_, LayoutError> {
    let group = topology.rank_group(index)?;
    let count = group.map_or(topology.ranks.len(), <[u32]>::len);
    Ok((0..count).map(move |i| {
        let rank = match group {
            Some(ids) => topology.rank(ids[i])?,
            None => &topology.ranks[i],
        };
        Ok((rank.rank, rank.geometry.page_bytes()))
    }))
}

pub(super) fn width(t: &RegionTopology) -> Option<u64> {
    if t.sharding().ok()?.replicated {
        return None;
    }
    shards(t, 0)
        .ok()?
        .try_fold(0u64, |n, shard| n.checked_add(shard.ok()?.1))
}

impl TransferPlanner for ContiguousShards {
    fn name(&self) -> &str {
        "contiguous_shards"
    }

    fn can_transfer(&self, _: KindId, src: &RegionTopology, dst: &RegionTopology) -> bool {
        width(src)
            .zip(width(dst))
            .is_some_and(|(a, b)| a > 0 && a == b)
    }

    fn plan(
        &self,
        items: &[&LogicalCopy],
        src: &RegionTopology,
        dst: &RegionTopology,
    ) -> Result<TransferStep, LayoutError> {
        let mut slices: Vec<RankSlice> = Vec::new();
        // Without allocation groups, rank boundaries are independent of
        // slot number. Only the logical item index changes between pages.
        let fixed =
            src.sharding()?.rank_groups.is_empty() && dst.sharding()?.rank_groups.is_empty();
        let mut template_len = 0;
        for (item, copy) in items.iter().enumerate() {
            if copy.src.span.is_some() || copy.dst.span.is_some() {
                return Err(LayoutError::InvalidPlan(
                    "contiguous_shards requires fixed allocations",
                ));
            }
            if fixed && item != 0 {
                for i in 0..template_len {
                    slices.push(RankSlice { item, ..slices[i] });
                }
                continue;
            }
            let mut sources = shards(src, copy.src.index)?;
            let mut targets = shards(dst, copy.dst.index)?;
            if item == 0 {
                let max_per_item = (sources.len() + targets.len()).saturating_sub(1);
                slices
                    .try_reserve(items.len().saturating_mul(max_per_item))
                    .map_err(|_| LayoutError::InvalidPlan("too many rank slices"))?;
            }
            let (mut src_offset, mut dst_offset) = (0, 0);
            let mut source = sources.next().transpose()?;
            let mut target = targets.next().transpose()?;
            while let (Some((src_rank, a)), Some((dst_rank, b))) = (source, target) {
                let len = (a - src_offset).min(b - dst_offset);
                if len == 0 {
                    return Err(LayoutError::InvalidPlan("empty rank shard"));
                }
                slices.push(RankSlice {
                    item,
                    src_rank,
                    src_offset,
                    dst_rank,
                    dst_offset,
                    len,
                });
                src_offset += len;
                dst_offset += len;
                if src_offset == a {
                    source = sources.next().transpose()?;
                    src_offset = 0;
                }
                if dst_offset == b {
                    target = targets.next().transpose()?;
                    dst_offset = 0;
                }
            }
            if source.is_some() || target.is_some() {
                return Err(LayoutError::Incompatible(src.id, dst.id));
            }
            template_len = slices.len();
        }
        Ok(TransferStep::Slices(slices))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Layouts, LogicalAnchor, RankPlace, RegionId, SlotRef, TransferExecutor};
    use keel_pages::Geometry;
    use keel_scheduling::prefix::{Route, ShardingSpec};
    use keel_transport::{Fabric, FabricConfig, HostOpts, Notifier, Priority, Status};
    use std::{
        sync::Arc,
        time::{Duration, Instant},
    };

    #[test]
    fn uneven_shards_cross_rank_boundaries_in_the_selected_group() {
        let fabric = Fabric::new(FabricConfig::default()).unwrap();
        let layouts = Layouts::default();
        layouts
            .register_planner(Arc::new(ContiguousShards))
            .unwrap();
        let add = |id, layout: &str, widths: &[u64], rank_groups| {
            let spec = ShardingSpec {
                layout: layout.into(),
                rank_groups,
                routes: vec![Route {
                    from: "src".into(),
                    to: "dst".into(),
                    planner: "contiguous_shards".into(),
                }],
                replicated: false,
            };
            let mut registered = Vec::new();
            let mut data = Vec::new();
            for (rank, &width) in widths.iter().enumerate() {
                let region = fabric.alloc_host(width, HostOpts::default()).unwrap();
                // SAFETY: These fresh, independent host buffers have no active users.
                unsafe {
                    region
                        .host_ptr()
                        .unwrap()
                        .write_bytes(if id == 0 { 1 + rank as u8 } else { 0 }, width as usize)
                };
                registered.push(
                    RankPlace::local(
                        rank as u32,
                        region.clone(),
                        Geometry::single(0, width, width),
                    )
                    .with_sharding(spec.encode()),
                );
                data.push(region);
            }
            layouts.insert(RegionId(id), registered);
            data
        };
        add(0, "src", &[3, 4, 1], vec![]);
        let dst = add(1, "dst", &[4, 4, 4, 4], vec![vec![0, 2], vec![3, 1]]);
        let plan = layouts
            .plan(&[LogicalCopy {
                kind: KindId(0),
                anchor: LogicalAnchor::Page { index: 42 },
                src: SlotRef {
                    region: RegionId(0),
                    index: 0,
                    span: None,
                },
                dst: SlotRef {
                    region: RegionId(1),
                    index: 1,
                    span: None,
                },
            }])
            .unwrap();
        let ticket =
            TransferExecutor::submit(&fabric, plan, Priority::Normal, &Notifier::new().unwrap());
        let start = Instant::now();
        while ticket.try_get().is_none() {
            assert!(start.elapsed() < Duration::from_secs(3));
            std::thread::yield_now();
        }
        assert_eq!(ticket.try_get(), Some(Status::Ok));
        let actual: Vec<_> = dst
            .iter()
            .map(|r| {
                // SAFETY: The ticket has drained, and each retained destination has four bytes.
                unsafe { std::slice::from_raw_parts(r.host_ptr().unwrap(), 4) }
            })
            .collect();
        assert_eq!(actual, [[0; 4], [2, 2, 2, 3], [0; 4], [1, 1, 1, 2]]);
    }
}
