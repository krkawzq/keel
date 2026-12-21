//! GPU tests. Skipped without a usable driver and device, unless
//! `KEEL_CUDA_REQUIRE_GPU` is set, which turns the skip into a failure.
//! Tests that run the transfer kernels are also skipped when the crate was
//! built without them (no nvcc, or `KEEL_CUDA_NO_KERNELS`): that is a build
//! choice, not a missing GPU. The peer tests need two visible devices.

use std::sync::Arc;

use keel_cuda::{
    Device, DeviceBuffer, DeviceDesc, Driver, Error, KernelImage, KernelSource, Order, Paged,
    PagedPlan, Stager, StagerConfig, StreamPriority, kernel_build, probe,
};

fn driver() -> Option<Arc<Driver>> {
    let skip = |why: String| {
        if std::env::var_os("KEEL_CUDA_REQUIRE_GPU").is_some() {
            panic!("GPU required: {why}");
        }
        eprintln!("skipping GPU test: {why}");
        None
    };
    match Driver::load(None) {
        Ok(d) if d.device_count().unwrap_or(0) > 0 => Some(d),
        Ok(_) => skip("no visible device".into()),
        Err(e) => skip(e.to_string()),
    }
}

fn device() -> Option<Device> {
    driver().map(|d| Device::open(&d, 0).unwrap())
}

/// Whether this build embeds the transfer kernels; says why not otherwise.
fn have_kernels() -> bool {
    let b = kernel_build();
    if !b.available() {
        eprintln!("skipping kernel test: built without kernels ({})", b.note);
    }
    b.available()
}

/// The test device, when the build also has the kernels.
fn kernel_device() -> Option<Device> {
    if !have_kernels() {
        return None;
    }
    device()
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn fill(&mut self, out: &mut [u8]) {
        for c in out.chunks_mut(8) {
            let v = self.next().to_ne_bytes();
            c.copy_from_slice(&v[..c.len()]);
        }
    }

    /// `n` distinct numbers below `cap`, in random order.
    fn distinct(&mut self, n: usize, cap: u32) -> Vec<u32> {
        let mut all: Vec<u32> = (0..cap).collect();
        for i in 0..n {
            let j = i + self.below((cap as usize - i) as u64) as usize;
            all.swap(i, j);
        }
        all.truncate(n);
        all
    }
}

/// A paged tensor in device memory with a host mirror of its expected
/// contents.
struct Tensor {
    buf: DeviceBuffer,
    /// Offset of page 0 within the allocation, to vary alignment.
    offset: u64,
    stride: u64,
    page_len: u64,
    mirror: Vec<u8>,
}

impl Tensor {
    fn new(
        dev: &Device,
        rng: &mut Rng,
        offset: u64,
        stride: u64,
        page_len: u64,
        capacity: u32,
    ) -> Tensor {
        let len = offset + stride * capacity as u64;
        let buf = dev.alloc(len).unwrap();
        let mut mirror = vec![0u8; len as usize];
        rng.fill(&mut mirror);
        buf.write(0, &mirror).unwrap();
        Tensor {
            buf,
            offset,
            stride,
            page_len,
            mirror,
        }
    }

    fn paged<'a>(&self, pages: &'a [u32]) -> Paged<'a> {
        Paged {
            base: self.buf.ptr() + self.offset,
            stride: self.stride,
            page_len: self.page_len,
            pages,
        }
    }

    /// Applies a scatter of `data` (this tensor's part of the stream) to the
    /// mirror.
    fn expect_scatter(&mut self, pages: &[u32], data: &[u8]) {
        for (i, &p) in pages.iter().enumerate() {
            let at = (self.offset + p as u64 * self.stride) as usize;
            let n = self.page_len as usize;
            self.mirror[at..at + n].copy_from_slice(&data[i * n..(i + 1) * n]);
        }
    }

    fn check(&self, what: &str) {
        let mut got = vec![0u8; self.mirror.len()];
        self.buf.read(0, &mut got).unwrap();
        if let Some(i) = got.iter().zip(&self.mirror).position(|(a, b)| a != b) {
            panic!(
                "{what}: tensor byte {i} is {:#x}, expected {:#x}",
                got[i], self.mirror[i]
            );
        }
    }
}

/// Tensors with varied page lengths (odd, small, split into pieces),
/// strides and alignments, and their page lists; some share one list.
struct Layout {
    tensors: Vec<Tensor>,
    lists: Vec<Vec<u32>>,
    /// Page list used by each tensor.
    which: Vec<usize>,
}

impl Layout {
    fn new(dev: &Device, rng: &mut Rng, npages: usize) -> Layout {
        let capacity = (npages * 3) as u32;
        let specs: [(u64, u64, u64); 7] = [
            (0, 4032, 4032),
            (8, 1000, 1024),
            (1, 3, 7),
            (0, 100_000, 100_096),
            (16, 4096, 8192),
            (5, 17, 17),
            (0, 4032, 4032),
        ];
        let tensors = specs
            .iter()
            .map(|&(off, page, stride)| Tensor::new(dev, rng, off, stride, page, capacity))
            .collect();
        let lists = vec![
            rng.distinct(npages, capacity),
            rng.distinct(npages / 2 + 1, capacity),
            rng.distinct(npages, capacity),
        ];
        Layout {
            tensors,
            lists,
            which: vec![0, 1, 2, 0, 1, 2, 0],
        }
    }

    fn parts(&self) -> Vec<Paged<'_>> {
        self.tensors
            .iter()
            .zip(&self.which)
            .map(|(t, &w)| t.paged(&self.lists[w]))
            .collect()
    }

    fn len(&self) -> u64 {
        self.parts().iter().map(|p| p.len()).sum()
    }

    fn expect_scatter(&mut self, data: &[u8]) {
        let mut at = 0usize;
        for (t, &w) in self.tensors.iter_mut().zip(&self.which) {
            let n = self.lists[w].len() * t.page_len as usize;
            t.expect_scatter(&self.lists[w], &data[at..at + n]);
            at += n;
        }
        assert_eq!(at, data.len());
    }

    /// The stream as a gather of the mirrors would produce it.
    fn expected_stream(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for (t, &w) in self.tensors.iter().zip(&self.which) {
            for &p in &self.lists[w] {
                let at = (t.offset + p as u64 * t.stride) as usize;
                out.extend_from_slice(&t.mirror[at..at + t.page_len as usize]);
            }
        }
        out
    }

    fn check(&self, what: &str) {
        for (i, t) in self.tensors.iter().enumerate() {
            t.check(&format!("{what}, tensor {i}"));
        }
    }
}

fn assert_same(what: &str, got: &[u8], want: &[u8]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    if let Some(i) = got.iter().zip(want).position(|(a, b)| a != b) {
        panic!("{what}: byte {i} is {:#x}, expected {:#x}", got[i], want[i]);
    }
}

fn configs() -> Vec<StagerConfig> {
    vec![
        // Many chunks, slot reuse, page and piece boundaries inside chunks.
        StagerConfig {
            chunk_bytes: 64 << 10,
            slots: 2,
            piece_bytes: 1 << 10,
            ..Default::default()
        },
        // An odd chunk size misaligns the staging slots.
        StagerConfig {
            chunk_bytes: (1 << 20) + 13,
            slots: 3,
            max_ctas: 4,
            ..Default::default()
        },
        StagerConfig::default(),
    ]
}

#[test]
fn host_to_paged_and_back_is_byte_exact() {
    let Some(dev) = kernel_device() else { return };
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    for (ci, cfg) in configs().into_iter().enumerate() {
        let stager = Stager::new(&dev, cfg).unwrap();
        let mut layout = Layout::new(&dev, &mut rng, 300);
        let len = layout.len();
        let mut src = dev.alloc_pinned(len, None).unwrap();
        rng.fill(src.as_mut_slice());
        let p =
            unsafe { stager.host_to_paged(src.as_ptr(), len, &layout.parts(), Order::default()) }
                .unwrap();
        p.wait().unwrap();
        assert_eq!(p.len(), len);
        layout.expect_scatter(src.as_slice());
        layout.check(&format!("config {ci}: host_to_paged"));

        let mut back = dev.alloc_pinned(len, None).unwrap();
        unsafe { stager.paged_to_host(&layout.parts(), back.as_mut_ptr(), len, Order::default()) }
            .unwrap()
            .wait()
            .unwrap();
        assert_same(
            &format!("config {ci}: paged_to_host"),
            back.as_slice(),
            src.as_slice(),
        );

        // Pageable host memory gives the same bytes.
        let mut plain = vec![0u8; len as usize];
        rng.fill(&mut plain);
        unsafe { stager.host_to_paged(plain.as_ptr(), len, &layout.parts(), Order::default()) }
            .unwrap()
            .wait()
            .unwrap();
        layout.expect_scatter(&plain);
        layout.check(&format!("config {ci}: pageable host_to_paged"));
        let mut out = vec![0u8; len as usize];
        unsafe { stager.paged_to_host(&layout.parts(), out.as_mut_ptr(), len, Order::default()) }
            .unwrap()
            .wait()
            .unwrap();
        assert_same(
            &format!("config {ci}: pageable paged_to_host"),
            &out,
            &layout.expected_stream(),
        );
    }
}

/// Random cut points splitting `len` bytes into segments (some empty).
fn cuts(rng: &mut Rng, len: u64, n: usize) -> Vec<(u64, u64)> {
    let mut at: Vec<u64> = (0..n).map(|_| rng.below(len + 1)).collect();
    at.extend([0, len]);
    at.sort_unstable();
    at.windows(2).map(|w| (w[0], w[1] - w[0])).collect()
}

#[test]
fn segmented_host_side_is_byte_exact() {
    let Some(dev) = kernel_device() else { return };
    let mut rng = Rng(0xA5A5_0123_4567_89AB);
    let stager = Stager::new(&dev, configs().remove(0)).unwrap();
    let mut layout = Layout::new(&dev, &mut rng, 120);
    let len = layout.len();
    let mut src = vec![0u8; len as usize];
    rng.fill(&mut src);
    // The segments sit in the buffer out of order, as separate sources do.
    let segs = cuts(&mut rng, len, 37);
    let mut host = vec![0u8; len as usize];
    let mut placed = Vec::new();
    let mut at = len;
    for &(lo, n) in &segs {
        at -= n;
        host[at as usize..(at + n) as usize].copy_from_slice(&src[lo as usize..(lo + n) as usize]);
        placed.push((at, n));
    }
    let srcs: Vec<(*const u8, u64)> = placed
        .iter()
        .map(|&(o, n)| (unsafe { host.as_ptr().add(o as usize) }, n))
        .collect();
    unsafe { stager.host_to_paged_v(&srcs, &layout.parts(), Order::default()) }
        .unwrap()
        .wait()
        .unwrap();
    layout.expect_scatter(&src);
    layout.check("host_to_paged_v");
    let mut back = vec![0u8; len as usize];
    let dsts: Vec<(*mut u8, u64)> = placed
        .iter()
        .map(|&(o, n)| (unsafe { back.as_mut_ptr().add(o as usize) }, n))
        .collect();
    unsafe { stager.paged_to_host_v(&layout.parts(), &dsts, Order::default()) }
        .unwrap()
        .wait()
        .unwrap();
    assert_same("paged_to_host_v", &back, &host);
}

#[test]
fn device_to_paged_and_back_is_byte_exact() {
    let Some(dev) = kernel_device() else { return };
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let stager = Stager::new(
        &dev,
        StagerConfig {
            max_ctas: 3,
            ..Default::default()
        },
    )
    .unwrap();
    let mut layout = Layout::new(&dev, &mut rng, 200);
    let len = layout.len();
    let mut data = vec![0u8; len as usize];
    rng.fill(&mut data);
    let src = dev.alloc(len).unwrap();
    src.write(0, &data).unwrap();
    unsafe { stager.device_to_paged(src.ptr(), len, &layout.parts(), Order::default()) }
        .unwrap()
        .wait()
        .unwrap();
    layout.expect_scatter(&data);
    layout.check("device_to_paged");
    // An odd offset into the destination exercises the narrow copy paths.
    let dst = dev.alloc(len + 1).unwrap();
    unsafe { stager.paged_to_device(&layout.parts(), dst.ptr() + 1, len, Order::default()) }
        .unwrap()
        .wait()
        .unwrap();
    let mut got = vec![0u8; len as usize];
    dst.read(1, &mut got).unwrap();
    assert_same("paged_to_device", &got, &data);
}

/// Uploads a plan's descriptor for launches on caller streams.
fn upload(dev: &Device, plan: &PagedPlan) -> DeviceBuffer {
    let mut bytes = vec![0u8; plan.desc_len()];
    plan.write_desc(&mut bytes);
    let buf = dev.alloc(bytes.len() as u64).unwrap();
    buf.write(0, &bytes).unwrap();
    buf
}

/// About 100 ms of a single-thread spin on a current data-center GPU clock.
const SPIN_CYCLES: u64 = 200_000_000;

#[test]
fn engine_stream_kernel_sees_scattered_data_after_enqueue_wait() {
    let Some(dev) = kernel_device() else { return };
    let mut rng = Rng(77);
    let stager = Stager::new(&dev, StagerConfig::default()).unwrap();
    let mut layout = Layout::new(&dev, &mut rng, 500);
    let len = layout.len();
    let mut src = dev.alloc_pinned(len, None).unwrap();
    rng.fill(src.as_mut_slice());
    let engine = dev.stream(StreamPriority::Normal).unwrap();
    let blocker = dev.stream(StreamPriority::Normal).unwrap();
    let plan = PagedPlan::new(&layout.parts(), 16 << 10).unwrap();
    let desc = upload(&dev, &plan);
    let out = dev.alloc(len).unwrap();
    // The scatter cannot start before the blocker's spin, so a reader that
    // did not wait would see the old pages. Nothing between the spin and the
    // check below may block the host (allocations can synchronise).
    dev.launch_spin(blocker.handle(), SPIN_CYCLES).unwrap();
    let p = unsafe {
        stager.host_to_paged(
            src.as_ptr(),
            len,
            &layout.parts(),
            Order {
                after: Some(blocker.handle()),
                ..Default::default()
            },
        )
    }
    .unwrap();
    p.enqueue_wait(engine.handle()).unwrap();
    unsafe {
        dev.launch_gather(
            engine.handle(),
            &plan,
            DeviceDesc { ptr: desc.ptr() },
            0..len,
            out.ptr(),
            16,
        )
    }
    .unwrap();
    assert!(
        !p.is_done().unwrap(),
        "the transfer finished before the blocker; the test proves nothing"
    );
    engine.synchronize().unwrap();
    let mut got = vec![0u8; len as usize];
    out.read(0, &mut got).unwrap();
    assert_same("gather on the engine stream", &got, src.as_slice());
    layout.expect_scatter(src.as_slice());
    layout.check("after the engine's gather");
}

#[test]
fn gather_waits_for_engine_writes_given_as_after() {
    let Some(dev) = kernel_device() else { return };
    let mut rng = Rng(99);
    let stager = Stager::new(&dev, StagerConfig::default()).unwrap();
    let mut layout = Layout::new(&dev, &mut rng, 500);
    let len = layout.len();
    let mut data = vec![0u8; len as usize];
    rng.fill(&mut data);
    let staged = dev.alloc(len).unwrap();
    staged.write(0, &data).unwrap();
    // The engine writes the pages late: a spin, then a scatter.
    let engine = dev.stream(StreamPriority::Normal).unwrap();
    let plan = PagedPlan::new(&layout.parts(), 16 << 10).unwrap();
    let desc = upload(&dev, &plan);
    let mut out = dev.alloc_pinned(len, None).unwrap();
    let written = dev.event(false).unwrap();
    dev.launch_spin(engine.handle(), SPIN_CYCLES).unwrap();
    unsafe {
        dev.launch_scatter(
            engine.handle(),
            &plan,
            DeviceDesc { ptr: desc.ptr() },
            0..len,
            staged.ptr(),
            16,
        )
    }
    .unwrap();
    written.record(engine.handle()).unwrap();
    let p = unsafe {
        stager.paged_to_host(
            &layout.parts(),
            out.as_mut_ptr(),
            len,
            Order {
                after: Some(engine.handle()),
                ..Default::default()
            },
        )
    }
    .unwrap();
    assert!(
        !written.query().unwrap(),
        "the engine finished before the gather was enqueued; the test proves nothing"
    );
    p.wait().unwrap();
    assert_same(
        "paged_to_host after the engine's writes",
        out.as_slice(),
        &data,
    );
    layout.expect_scatter(&data);
    layout.check("engine scatter");
}

#[test]
fn concurrent_transfers_share_rings_and_descriptor_area() {
    let Some(dev) = kernel_device() else { return };
    // A small descriptor area and ring force wrap-around and waiting.
    let cfg = StagerConfig {
        chunk_bytes: 32 << 10,
        slots: 2,
        desc_bytes: 8 << 10,
        piece_bytes: 2 << 10,
        ..Default::default()
    };
    let stager = Arc::new(Stager::new(&dev, cfg).unwrap());
    let (threads, rounds, pages_per) = (4usize, 25usize, 64usize);
    let page_len = 4032u64;
    let tensors: Vec<DeviceBuffer> = (0..3)
        .map(|_| dev.alloc(page_len * (threads * pages_per) as u64).unwrap())
        .collect();
    let bases: Arc<Vec<u64>> = Arc::new(tensors.iter().map(|t| t.ptr()).collect());
    let handles: Vec<_> = (0..threads)
        .map(|t| {
            let (stager, bases, dev) = (stager.clone(), bases.clone(), dev.clone());
            std::thread::spawn(move || {
                let mut rng = Rng(1000 + t as u64);
                // Each thread owns a disjoint page range.
                let mut pages: Vec<u32> = (0..pages_per as u32)
                    .map(|i| (t * pages_per) as u32 + i)
                    .collect();
                let len = 3 * pages_per as u64 * page_len;
                let mut src = dev.alloc_pinned(len, None).unwrap();
                let mut back = dev.alloc_pinned(len, None).unwrap();
                for r in 0..rounds {
                    for i in (1..pages.len()).rev() {
                        pages.swap(i, rng.below(i as u64 + 1) as usize);
                    }
                    let parts: Vec<Paged<'_>> = bases
                        .iter()
                        .map(|&b| Paged {
                            base: b,
                            stride: page_len,
                            page_len,
                            pages: &pages,
                        })
                        .collect();
                    rng.fill(src.as_mut_slice());
                    unsafe { stager.host_to_paged(src.as_ptr(), len, &parts, Order::default()) }
                        .unwrap();
                    unsafe {
                        stager.paged_to_host(&parts, back.as_mut_ptr(), len, Order::default())
                    }
                    .unwrap();
                    // Outbound and inbound lanes are independent: order the
                    // gather after the scatter through the host.
                    let p = unsafe {
                        stager.host_to_paged(src.as_ptr(), len, &parts, Order::default())
                    }
                    .unwrap();
                    p.wait().unwrap();
                    unsafe {
                        stager.paged_to_host(&parts, back.as_mut_ptr(), len, Order::default())
                    }
                    .unwrap()
                    .wait()
                    .unwrap();
                    assert_same(
                        &format!("thread {t} round {r}"),
                        back.as_slice(),
                        src.as_slice(),
                    );
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn ptx_and_cubin_images_both_work() {
    if !have_kernels() {
        return;
    }
    let Some(drv) = driver() else { return };
    let auto = Device::open(&drv, 0).unwrap();
    let cc = auto.info().unwrap().compute_capability;
    let image = auto.kernels().unwrap().image();
    if kernel_build().cubin_archs.contains(&(cc.0 * 10 + cc.1)) {
        assert_eq!(image, KernelImage::Cubin(cc.0 * 10 + cc.1));
    }
    let ptx = Device::open_with(&drv, 0, KernelSource::Ptx).unwrap();
    assert!(matches!(
        ptx.kernels().unwrap().image(),
        KernelImage::Ptx(_)
    ));
    let mut rng = Rng(5);
    for dev in [auto, ptx] {
        let stager = Stager::new(
            &dev,
            StagerConfig {
                chunk_bytes: 256 << 10,
                ..Default::default()
            },
        )
        .unwrap();
        let mut layout = Layout::new(&dev, &mut rng, 100);
        let len = layout.len();
        let mut src = dev.alloc_pinned(len, None).unwrap();
        rng.fill(src.as_mut_slice());
        unsafe { stager.host_to_paged(src.as_ptr(), len, &layout.parts(), Order::default()) }
            .unwrap()
            .wait()
            .unwrap();
        layout.expect_scatter(src.as_slice());
        layout.check(&format!("{:?}", dev.kernels().unwrap().image()));

        let mut other = Layout::new(&dev, &mut rng, 100);
        let expected = layout.expected_stream();
        let copied =
            unsafe { stager.paged_to_paged(&layout.parts(), &other.parts(), Order::default()) }
                .unwrap();
        assert_eq!(copied.len(), len);
        copied.wait().unwrap();
        other.expect_scatter(&expected);
        other.check("direct page copy");
        layout.check("source retained");
    }
}

#[test]
fn bad_requests_leave_the_stager_usable() {
    let Some(dev) = kernel_device() else { return };
    let stager = Stager::new(
        &dev,
        StagerConfig {
            desc_bytes: 4096,
            ..Default::default()
        },
    )
    .unwrap();
    let t = dev.alloc(1 << 20).unwrap();
    let pages: Vec<u32> = (0..16).collect();
    let parts = [Paged {
        base: t.ptr(),
        stride: 4096,
        page_len: 4096,
        pages: &pages,
    }];
    let src = vec![7u8; 16 * 4096];
    let wrong = [Paged {
        page_len: 2048,
        ..parts[0]
    }];
    assert!(matches!(
        unsafe { stager.paged_to_paged(&parts, &wrong, Order::default()) },
        Err(Error::InvalidArgument(_))
    ));
    let e = unsafe { stager.host_to_paged(src.as_ptr(), 1000, &parts, Order::default()) }
        .err()
        .unwrap();
    assert!(matches!(e, Error::InvalidArgument(_)), "{e}");
    let many: Vec<u32> = (0..2000).map(|i| i % 256).collect();
    let big = [Paged {
        base: t.ptr(),
        stride: 4096,
        page_len: 1,
        pages: &many,
    }];
    let e = unsafe { stager.host_to_paged(src.as_ptr(), 2000, &big, Order::default()) }
        .err()
        .unwrap();
    assert!(matches!(e, Error::InvalidArgument(_)), "{e}");
    unsafe { stager.host_to_paged(src.as_ptr(), src.len() as u64, &parts, Order::default()) }
        .unwrap()
        .wait()
        .unwrap();
    let mut got = vec![0u8; src.len()];
    t.read(0, &mut got).unwrap();
    assert_same("after refused requests", &got, &src);
    // Empty transfers complete.
    unsafe { stager.paged_to_host(&[], std::ptr::null_mut(), 0, Order::default()) }
        .unwrap()
        .wait()
        .unwrap();
}

#[test]
fn pinned_and_registered_host_memory_round_trip() {
    let Some(dev) = device() else { return };
    let len = 3 << 20;
    let mut pinned = dev.alloc_pinned(len, dev.numa_node()).unwrap();
    Rng(3).fill(pinned.as_mut_slice());
    assert_ne!(pinned.device_ptr().unwrap(), 0);
    let mut plain = vec![0u8; len as usize];
    let reg = unsafe { dev.register_host(plain.as_mut_ptr(), len) }.unwrap();
    let buf = dev.alloc(len).unwrap();
    let s = dev.stream(StreamPriority::High).unwrap();
    unsafe {
        dev.h2d_async(buf.ptr(), pinned.as_ptr(), len, s.handle())
            .unwrap();
        dev.d2h_async(reg.ptr(), buf.ptr(), len, s.handle())
            .unwrap();
    }
    s.synchronize().unwrap();
    drop(reg);
    assert_same("pinned -> device -> registered", &plain, pinned.as_slice());
}

#[test]
fn peer_copies_between_devices() {
    let Some(drv) = driver() else { return };
    if drv.device_count().unwrap() < 2 {
        eprintln!("skipping: needs two devices");
        return;
    }
    let caps = probe(&drv).unwrap();
    assert!(caps.kernels.available() || !caps.kernels.note.is_empty());
    let (a, b) = (
        Device::open(&drv, 0).unwrap(),
        Device::open(&drv, 1).unwrap(),
    );
    assert_eq!(a.can_access_peer(&b).unwrap(), caps.p2p[0][1]);
    assert_eq!(b.can_access_peer(&a).unwrap(), caps.p2p[1][0]);
    assert!(!caps.p2p[0][0]);
    let len = 5 << 20;
    let mut data = vec![0u8; len as usize];
    Rng(11).fill(&mut data);
    let src = a.alloc(len).unwrap();
    src.write(0, &data).unwrap();
    let dst = b.alloc(len).unwrap();
    let s = b.stream(StreamPriority::Normal).unwrap();
    // Without peer access the driver stages through the host.
    unsafe { b.copy_peer_async(dst.ptr(), &a, src.ptr(), len, s.handle()) }.unwrap();
    s.synchronize().unwrap();
    let mut got = vec![0u8; len as usize];
    dst.read(0, &mut got).unwrap();
    assert_same("peer copy", &got, &data);
    if caps.p2p[1][0] {
        b.enable_peer_access(&a).unwrap();
        b.enable_peer_access(&a).unwrap();
        let dst2 = b.alloc(len).unwrap();
        unsafe { b.d2d_async(dst2.ptr(), src.ptr(), len, s.handle()) }.unwrap();
        s.synchronize().unwrap();
        dst2.read(0, &mut got).unwrap();
        assert_same("direct d2d over peer access", &got, &data);
    }
}

#[test]
fn probe_matches_opened_devices() {
    let Some(drv) = driver() else { return };
    let caps = probe(&drv).unwrap();
    assert_eq!(caps.gpus.len() as u32, drv.device_count().unwrap());
    let dev = Device::open(&drv, 0).unwrap();
    assert_eq!(caps.gpus[0], dev.info().unwrap());
    assert_eq!(caps.gpus[0].numa_node, dev.numa_node());
    if !kernel_build().available() {
        let e = Stager::new(&dev, StagerConfig::default()).err().unwrap();
        assert!(matches!(e, Error::KernelsUnavailable(_)), "{e}");
    }
}

#[test]
fn vmm_planning_matches_the_exported_mapping() {
    let Some(device) = device() else { return };
    let free = device.free_bytes().unwrap();
    let g = device.shareable_granularity(false).unwrap();
    let len = g + 17;
    let expected = keel_cuda::vmm_charge(len, g).unwrap();
    assert!(free >= expected);
    let buffer = device.alloc_shareable_with(len, false).unwrap();
    assert_eq!(buffer.len(), len);
    assert_eq!(buffer.mapped_bytes(), expected);
    let share = device.ipc_export(buffer.ptr(), len).unwrap();
    assert_eq!(share.desc.len(), len);
    assert_eq!(share.desc.alloc_len(), expected);
    eprintln!(
        "VMM logical={len} granularity={g} charged={expected} free_before={free} free_after={}",
        device.free_bytes().unwrap()
    );
}

#[test]
fn segmented_vmm_exports_complete_plane_allocations() {
    let Some(device) = device() else { return };
    let g = device.shareable_granularity(false).unwrap();
    let planes: Vec<_> = (0..4)
        .map(|i| keel_cuda::PlaneSpan {
            va_offset: i * 5 * g,
            base_len: (i + 1) * g,
            ext_len: (4 - i) * g,
        })
        .collect();
    let buf = device
        .alloc_segmented_vmm(20 * g, &planes, false, false)
        .unwrap();
    let probe = buf.release_probe();
    let check = |exports: Vec<keel_cuda::IpcExport>, ext: bool| {
        assert_eq!(exports.len(), planes.len());
        for (export, plane) in exports.iter().zip(&planes) {
            let len = if ext { plane.ext_len } else { plane.base_len };
            assert!(export.fd.is_some());
            assert_eq!(export.desc.offset(), 0);
            assert_eq!(export.desc.alloc_len(), len);
            assert_eq!(export.desc.len(), len);
        }
    };
    check(buf.export_base_planes().unwrap(), false);
    check(buf.map_extension_planes().unwrap(), true);
    check(buf.export_extension_planes().unwrap(), true);
    assert!(buf.ext_mapped());
    buf.unmap_extension().unwrap();
    assert_eq!(buf.active_segments(), buf.base_segments());
    check(buf.map_extension_planes().unwrap(), true);
    drop(buf);
    probe.result().unwrap().as_ref().unwrap();
}
