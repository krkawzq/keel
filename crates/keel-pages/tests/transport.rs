//! Geometries as transport locations: compatible layouts of the same pages
//! correspond byte for byte through a real fabric.

#![cfg(feature = "geometry")]

use std::sync::Arc;

use keel_pages::{Geometry, Part};
use keel_transport::{Batch, Fabric, FabricConfig, HostOpts, Op, Region, SubmitOpts, Transfer};

fn fabric(name: &str) -> Arc<Fabric> {
    let cfg = FabricConfig {
        name: format!("pages-{name}-{}", std::process::id()),
        cuda: None,
        io: None,
        ..FabricConfig::default()
    };
    Fabric::new(cfg).unwrap()
}

#[allow(clippy::mut_from_ref)]
fn bytes(r: &Region) -> &mut [u8] {
    // SAFETY: the region is host memory of `r.len()` bytes that only this
    // test touches, and no transfer is in flight while the slice is used.
    unsafe { std::slice::from_raw_parts_mut(r.host_ptr().unwrap(), r.len() as usize) }
}

/// Part `k` of page `i`, in a layout where parts live in separate areas, holds
/// a pattern derived from `(k, i, offset)`; a packed copy of a page set must
/// hold the same pattern at the packed positions, and the copy back must
/// restore exactly those bytes.
#[test]
fn split_and_packed_layouts_correspond_through_the_fabric() {
    let f = fabric("split-packed");
    let pages = 64u32;
    let lens = [584u64 * 3, 68 * 3, 4100];
    // Split layout: each part in its own area, strides rounded up.
    let strides = [1792u64, 256, 4224];
    let mut base = 0;
    let split = Geometry::new(
        lens.iter()
            .zip(strides)
            .map(|(&len, stride)| {
                let p = Part { base, stride, len };
                base += stride * u64::from(pages);
                p
            })
            .collect(),
    );
    let packed = Geometry::packed(&lens, 0, 64);
    assert!(split.compatible(&packed));

    let dev = f.alloc_host(base, HostOpts::default()).unwrap();
    let host = f
        .alloc_host(
            packed.parts()[0].stride * u64::from(pages),
            HostOpts::default(),
        )
        .unwrap();
    split.extent(dev.len(), pages).unwrap();
    packed.extent(host.len(), pages).unwrap();
    let pattern = |k: usize, i: u32, o: u64| (k as u64 * 131 + u64::from(i) * 7 + o * 3) as u8;
    for (k, p) in split.parts().iter().enumerate() {
        for i in 0..pages {
            for o in 0..p.len {
                bytes(&dev)[(p.base + u64::from(i) * p.stride + o) as usize] = pattern(k, i, o);
            }
        }
    }

    let source: Arc<[u32]> = (5..25).collect();
    let back: Arc<[u32]> = (25..45).collect();
    let out = Batch::new(vec![Op::moves(vec![Transfer::new(
        split.loc(&dev, &source),
        packed.loc_range(&host, 0, 20),
    )])]);
    assert!(f.submit(out, SubmitOpts::default()).wait().is_ok());
    for (k, p) in packed.parts().iter().enumerate() {
        for (j, &i) in source.iter().enumerate() {
            for o in 0..p.len {
                assert_eq!(
                    bytes(&host)[(p.base + j as u64 * p.stride + o) as usize],
                    pattern(k, i, o)
                );
            }
        }
    }
    let batch = Batch::new(vec![Op::moves(vec![Transfer::new(
        packed.loc_range(&host, 0, 20),
        split.loc(&dev, &back),
    )])]);
    assert!(f.submit(batch, SubmitOpts::default()).wait().is_ok());
    for (k, p) in split.parts().iter().enumerate() {
        for (&from, &to) in source.iter().zip(back.iter()) {
            for o in 0..p.len {
                assert_eq!(
                    bytes(&dev)[(p.base + u64::from(to) * p.stride + o) as usize],
                    pattern(k, from, o)
                );
            }
        }
    }
}

#[test]
fn loc_length_is_page_bytes_times_pages() {
    let f = fabric("len");
    let r = f.alloc_host(1 << 20, HostOpts::default()).unwrap();
    let g = Geometry::new(vec![
        Part {
            base: 0,
            stride: 100,
            len: 60,
        },
        Part {
            base: 50_000,
            stride: 40,
            len: 0,
        },
        Part {
            base: 60_000,
            stride: 32,
            len: 32,
        },
    ]);
    let ids: Arc<[u32]> = vec![3, 1, 4, 1, 5].into();
    assert_eq!(g.loc(&r, &ids).len(), g.page_bytes() * 5);
    assert_eq!(g.loc_range(&r, 10, 7).len(), g.page_bytes() * 7);
}
