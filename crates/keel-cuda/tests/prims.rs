//! GPU tests of the stream-ordered primitives: event snapshots, batched
//! copies, the kernels' grid cap and device memory shared across processes.
//! Skipped without a usable driver and device, unless
//! `KEEL_CUDA_REQUIRE_GPU` is set. The timing tests expect the GPU to
//! themselves; run this binary with `--test-threads=1`.
//!
//! The IPC tests re-run this binary as a child process for the importing
//! side, selected by `KEEL_IPC_CHILD`; the export travels over a Unix
//! socket with the file descriptor of a VMM allocation as `SCM_RIGHTS`.

use std::io::{Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::net::{UnixListener, UnixStream};
use std::sync::Arc;
use std::time::{Duration, Instant};

use keel_cuda::{
    Device, DeviceDesc, Driver, Error, IpcDesc, IpcExport, IpcKind, Order, Paged, PagedPlan,
    Stager, StagerConfig, StreamPriority, kernel_build,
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

/// The test device, when the build also has the kernels.
fn kernel_device() -> Option<Device> {
    let b = kernel_build();
    if !b.available() {
        eprintln!("skipping kernel test: built without kernels ({})", b.note);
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

    fn bytes(&mut self, n: usize) -> Vec<u8> {
        let mut v = vec![0u8; n];
        self.fill(&mut v);
        v
    }
}

fn assert_same(what: &str, got: &[u8], want: &[u8]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    if let Some(i) = got.iter().zip(want).position(|(a, b)| a != b) {
        panic!(
            "{what}: first difference at byte {i} of {}: got {:#04x}, want {:#04x}",
            got.len(),
            got[i],
            want[i]
        );
    }
}

/// About 100 ms of a single-thread spin on a current data-center GPU clock.
const SPIN_100MS: u64 = 200_000_000;

#[test]
fn snapshot_keeps_the_record_it_was_taken_at() {
    let Some(dev) = kernel_device() else { return };
    let s = dev.stream(StreamPriority::Normal).unwrap();
    let ev = dev.event(false).unwrap();
    dev.launch_spin(s.handle(), SPIN_100MS).unwrap();
    ev.record(s.handle()).unwrap();
    let snap = dev.snapshot(ev.handle()).unwrap();
    // Re-record the event behind a much longer spin: the snapshot must
    // still complete with the first spin.
    dev.launch_spin(s.handle(), 20 * SPIN_100MS).unwrap();
    ev.record(s.handle()).unwrap();
    assert!(
        !snap.query().unwrap(),
        "the snapshot completed before the work it captured"
    );
    let t = Instant::now();
    snap.synchronize().unwrap();
    let waited = t.elapsed();
    assert!(
        !ev.query().unwrap(),
        "the re-recorded event finished; the test proves nothing"
    );
    assert!(
        waited < Duration::from_millis(1000),
        "the snapshot waited {waited:?}, as if for the second record"
    );
    s.synchronize().unwrap();
}

#[test]
fn snapshot_waits_only_for_its_own_event() {
    let Some(dev) = kernel_device() else { return };
    let busy = dev.stream(StreamPriority::Normal).unwrap();
    let idle = dev.stream(StreamPriority::Normal).unwrap();
    let (eb, ei) = (dev.event(false).unwrap(), dev.event(false).unwrap());
    dev.launch_spin(busy.handle(), 10 * SPIN_100MS).unwrap();
    eb.record(busy.handle()).unwrap();
    let pending = dev.snapshot(eb.handle()).unwrap();
    ei.record(idle.handle()).unwrap();
    let quick = dev.snapshot(ei.handle()).unwrap();
    quick.synchronize().unwrap();
    assert!(
        !pending.query().unwrap(),
        "the snapshot of the idle stream waited for the busy one"
    );
    // An event never recorded captures nothing.
    let never = dev.event(false).unwrap();
    dev.snapshot(never.handle()).unwrap().synchronize().unwrap();
    pending.synchronize().unwrap();
}

#[test]
fn snapshots_from_many_threads() {
    let Some(dev) = device() else { return };
    std::thread::scope(|sc| {
        for _ in 0..8 {
            let dev = dev.clone();
            sc.spawn(move || {
                let s = dev.stream(StreamPriority::Normal).unwrap();
                let ev = dev.event(false).unwrap();
                let buf = dev.alloc(1 << 20).unwrap();
                for i in 0..200u32 {
                    unsafe { dev.memset_async(buf.ptr(), i as u8, 1 << 20, s.handle()) }.unwrap();
                    ev.record(s.handle()).unwrap();
                    let snap = dev.snapshot(ev.handle()).unwrap();
                    if i % 20 == 0 {
                        snap.synchronize().unwrap();
                        let mut b = [0u8; 4];
                        buf.read(0, &mut b).unwrap();
                        assert_eq!(b, [i as u8; 4]);
                    }
                }
                s.synchronize().unwrap();
            });
        }
    });
}

/// One copy of the batch test: `(dst, src, len)` plus where to check it.
#[derive(Clone, Copy, Debug)]
enum Side {
    Host,
    Dev,
}

/// Random disjoint destination ranges of `cap` bytes, mixing tiny and large
/// lengths, each with a random source offset in a `cap`-byte source.
fn segments(rng: &mut Rng, cap: u64, n: usize) -> Vec<(u64, u64, u64)> {
    let mut out = Vec::new();
    let mut at = 0u64;
    while out.len() < n {
        at += rng.below(64);
        let len = match rng.below(4) {
            0 => 1 + rng.below(16),
            1 => 1 + rng.below(4096),
            2 => 1 + rng.below(256 << 10),
            _ => 1 + rng.below(4 << 20),
        };
        if at + len > cap {
            break;
        }
        out.push((at, rng.below(cap - len + 1), len));
        at += len;
    }
    out
}

#[test]
fn memcpy_batch_is_byte_exact_in_all_directions() {
    let Some(dev) = device() else { return };
    const CAP: u64 = 48 << 20;
    let mut rng = Rng(0x5eed);
    let src_host_data = rng.bytes(CAP as usize);
    let src_dev_data = rng.bytes(CAP as usize);
    let mut src_host = dev.alloc_pinned(CAP, None).unwrap();
    src_host.as_mut_slice().copy_from_slice(&src_host_data);
    let src_dev = dev.alloc(CAP).unwrap();
    src_dev.write(0, &src_dev_data).unwrap();
    // A legacy-stream run takes the one-by-one path.
    let stream = dev.stream(StreamPriority::Normal).unwrap();
    for (round, s) in [stream.handle(), 0].into_iter().enumerate() {
        let mut dst_host = dev.alloc_pinned(CAP, None).unwrap();
        let init_host = rng.bytes(CAP as usize);
        dst_host.as_mut_slice().copy_from_slice(&init_host);
        let dst_dev = dev.alloc(CAP).unwrap();
        let init_dev = rng.bytes(CAP as usize);
        dst_dev.write(0, &init_dev).unwrap();
        let (mut want_host, mut want_dev) = (init_host, init_dev);
        let mut copies = Vec::new();
        for (side, segs) in [
            (Side::Dev, segments(&mut rng, CAP, 300)),
            (Side::Host, segments(&mut rng, CAP, 300)),
        ] {
            for (at, from, len) in segs {
                let (at_u, from_u, len_u) = (at as usize, from as usize, len as usize);
                let from_host = rng.below(2) == 0;
                let src_ptr = if from_host {
                    src_host.as_ptr() as u64 + from
                } else {
                    src_dev.ptr() + from
                };
                let data = if from_host {
                    &src_host_data[from_u..from_u + len_u]
                } else {
                    &src_dev_data[from_u..from_u + len_u]
                };
                match side {
                    Side::Dev => {
                        want_dev[at_u..at_u + len_u].copy_from_slice(data);
                        copies.push((dst_dev.ptr() + at, src_ptr, len));
                    }
                    Side::Host => {
                        want_host[at_u..at_u + len_u].copy_from_slice(data);
                        copies.push((dst_host.as_mut_ptr() as u64 + at, src_ptr, len));
                    }
                }
            }
        }
        copies.push((dst_dev.ptr(), src_dev.ptr(), 0));
        unsafe { dev.memcpy_batch_async(&copies, s) }.unwrap();
        dev.synchronize_stream(s).unwrap();
        let mut got = vec![0u8; CAP as usize];
        dst_dev.read(0, &mut got).unwrap();
        assert_same(&format!("round {round}: device side"), &got, &want_dev);
        assert_same(
            &format!("round {round}: host side"),
            dst_host.as_slice(),
            &want_host,
        );
        eprintln!("round {round}: {} copies", copies.len());
    }
}

#[test]
fn memcpy_batch_runs_in_stream_order() {
    let Some(dev) = kernel_device() else { return };
    const LEN: u64 = 1 << 20;
    let s = dev.stream(StreamPriority::Normal).unwrap();
    let a = dev.alloc(LEN).unwrap();
    let b = dev.alloc(LEN).unwrap();
    let mut out = dev.alloc_pinned(LEN, None).unwrap();
    unsafe { dev.memset_async(b.ptr(), 0, LEN, s.handle()) }.unwrap();
    s.synchronize().unwrap();
    // The fill and the second copy must see the batch before and after
    // them: a, then b from a, then host from b.
    dev.launch_spin(s.handle(), SPIN_100MS).unwrap();
    unsafe { dev.memset_async(a.ptr(), 0xab, LEN, s.handle()) }.unwrap();
    unsafe { dev.memcpy_batch_async(&[(b.ptr(), a.ptr(), LEN)], s.handle()) }.unwrap();
    let dst = out.as_mut_ptr() as u64;
    unsafe { dev.memcpy_batch_async(&[(dst, b.ptr(), LEN)], s.handle()) }.unwrap();
    s.synchronize().unwrap();
    assert!(out.as_slice().iter().all(|&x| x == 0xab));
}

#[test]
fn memcpy_batch_reaches_a_peer_device() {
    let Some(d) = driver() else { return };
    if d.device_count().unwrap() < 2 {
        eprintln!("skipping: needs two devices");
        return;
    }
    let (a, b) = (Device::open(&d, 0).unwrap(), Device::open(&d, 1).unwrap());
    if !a.can_access_peer(&b).unwrap() {
        eprintln!("skipping: no peer access between devices 0 and 1");
        return;
    }
    a.enable_peer_access(&b).unwrap();
    const LEN: u64 = 8 << 20;
    let data = Rng(3).bytes(LEN as usize);
    let src = b.alloc(LEN).unwrap();
    src.write(0, &data).unwrap();
    let dst = a.alloc(LEN).unwrap();
    let s = a.stream(StreamPriority::Normal).unwrap();
    let half = LEN / 2;
    unsafe {
        a.memcpy_batch_async(
            &[
                (dst.ptr() + half, src.ptr(), half),
                (dst.ptr(), src.ptr() + half, half),
            ],
            s.handle(),
        )
    }
    .unwrap();
    s.synchronize().unwrap();
    let mut got = vec![0u8; LEN as usize];
    dst.read(0, &mut got).unwrap();
    let mut want = data[half as usize..].to_vec();
    want.extend_from_slice(&data[..half as usize]);
    assert_same("peer batch", &got, &want);
}

/// Milliseconds of one gather of `plan` capped at `max_ctas` blocks.
fn gather_ms(dev: &Device, plan: &PagedPlan, desc: u64, out: u64, max_ctas: u32) -> f32 {
    let s = dev.stream(StreamPriority::Normal).unwrap();
    let (t0, t1) = (dev.event(true).unwrap(), dev.event(true).unwrap());
    let go = || unsafe {
        dev.launch_gather(
            s.handle(),
            plan,
            DeviceDesc { ptr: desc },
            0..plan.len(),
            out,
            max_ctas,
        )
    };
    go().unwrap();
    t0.record(s.handle()).unwrap();
    for _ in 0..3 {
        go().unwrap();
    }
    t1.record(s.handle()).unwrap();
    t1.synchronize().unwrap();
    t1.elapsed_ms(&t0).unwrap() / 3.0
}

#[test]
fn max_ctas_caps_the_kernel_grid() {
    let Some(dev) = kernel_device() else { return };
    const PAGE: u64 = 16 << 10;
    const PAGES: u32 = 8192;
    let pool = dev.alloc(PAGE * PAGES as u64).unwrap();
    let ids: Vec<u32> = (0..PAGES).rev().collect();
    let parts = [Paged {
        base: pool.ptr(),
        stride: PAGE,
        page_len: PAGE,
        pages: &ids,
    }];
    let plan = PagedPlan::new(&parts, PAGE).unwrap();
    let mut bytes = vec![0u8; plan.desc_len()];
    plan.write_desc(&mut bytes);
    let desc = dev.alloc(bytes.len() as u64).unwrap();
    desc.write(0, &bytes).unwrap();
    let out = dev.alloc(plan.len()).unwrap();
    let one = gather_ms(&dev, &plan, desc.ptr(), out.ptr(), 1);
    let four = gather_ms(&dev, &plan, desc.ptr(), out.ptr(), 4);
    let all = gather_ms(&dev, &plan, desc.ptr(), out.ptr(), 0);
    let sms = dev.sm_count().unwrap();
    eprintln!(
        "128 MiB gather: 1 block {one:.3} ms, 4 blocks {four:.3} ms, 0 (= {sms} SMs) {all:.3} ms"
    );
    assert!(one > 2.5 * four, "4 blocks are not faster than 1");
    assert!(
        four > 4.0 * all,
        "a grid of 0 does not use the whole device"
    );

    // The stager passes its configured cap to every launch.
    let staged = |max_ctas: u32| {
        let st = Stager::new(
            &dev,
            StagerConfig {
                max_ctas,
                ..Default::default()
            },
        )
        .unwrap();
        let p =
            unsafe { st.paged_to_device(&parts, out.ptr(), plan.len(), Order::default()) }.unwrap();
        p.wait().unwrap();
        let t = Instant::now();
        for _ in 0..3 {
            unsafe { st.paged_to_device(&parts, out.ptr(), plan.len(), Order::default()) }
                .unwrap()
                .wait()
                .unwrap();
        }
        t.elapsed().as_secs_f64() / 3.0
    };
    let (one, all) = (staged(1), staged(0));
    eprintln!(
        "stager paged_to_device: max_ctas 1 {:.3} ms, 0 {:.3} ms",
        one * 1e3,
        all * 1e3
    );
    assert!(one > 4.0 * all, "the stager ignores max_ctas");
}

#[test]
fn ipc_export_refuses_memory_it_cannot_share() {
    let Some(dev) = device() else { return };
    let host = dev.alloc_pinned(1 << 20, None).unwrap();
    match dev.ipc_export(host.as_ptr() as u64, 4096) {
        Err(Error::InvalidArgument(_)) => {}
        r => panic!("exporting host memory: {r:?}"),
    }
    let buf = dev.alloc(1 << 20).unwrap();
    match dev.ipc_export(buf.ptr() + 4096, 1 << 20) {
        Err(Error::InvalidArgument(_)) => {}
        r => panic!("exporting past the allocation: {r:?}"),
    }
    let vmm = dev.alloc_shareable(1 << 20).unwrap();
    let e = dev.ipc_export(vmm.ptr(), 4096).unwrap();
    let without_fd = IpcExport {
        desc: e.desc.clone(),
        fd: None,
    };
    match dev.ipc_import(&without_fd) {
        Err(Error::InvalidArgument(_)) => {}
        r => panic!("importing a VMM export without its descriptor: {r:?}"),
    }
}

/// Sends `data` with an optional file descriptor attached.
fn send_msg(sock: &UnixStream, data: &[u8], fd: Option<RawFd>) {
    let mut len = (data.len() as u32).to_le_bytes().to_vec();
    len.extend_from_slice(data);
    let mut iov = libc::iovec {
        iov_base: len.as_mut_ptr() as *mut libc::c_void,
        iov_len: len.len(),
    };
    let space = unsafe { libc::CMSG_SPACE(std::mem::size_of::<RawFd>() as u32) } as usize;
    let mut control = vec![0u8; space];
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    if let Some(fd) = fd {
        msg.msg_control = control.as_mut_ptr() as *mut libc::c_void;
        msg.msg_controllen = space as _;
        unsafe {
            let c = libc::CMSG_FIRSTHDR(&msg);
            (*c).cmsg_level = libc::SOL_SOCKET;
            (*c).cmsg_type = libc::SCM_RIGHTS;
            (*c).cmsg_len = libc::CMSG_LEN(std::mem::size_of::<RawFd>() as u32) as _;
            std::ptr::write_unaligned(libc::CMSG_DATA(c) as *mut RawFd, fd);
        }
    }
    let n = unsafe { libc::sendmsg(sock.as_raw_fd(), &msg, 0) };
    assert_eq!(n as usize, len.len(), "sendmsg");
}

/// Receives one [`send_msg`] message.
fn recv_msg(sock: &mut UnixStream) -> (Vec<u8>, Option<OwnedFd>) {
    let mut head = [0u8; 4];
    let mut iov = libc::iovec {
        iov_base: head.as_mut_ptr() as *mut libc::c_void,
        iov_len: 4,
    };
    let space = unsafe { libc::CMSG_SPACE(std::mem::size_of::<RawFd>() as u32) } as usize;
    let mut control = vec![0u8; space];
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = control.as_mut_ptr() as *mut libc::c_void;
    msg.msg_controllen = space as _;
    let n = unsafe { libc::recvmsg(sock.as_raw_fd(), &mut msg, libc::MSG_WAITALL) };
    assert_eq!(n, 4, "recvmsg");
    let mut fd = None;
    unsafe {
        let c = libc::CMSG_FIRSTHDR(&msg);
        if !c.is_null() && (*c).cmsg_type == libc::SCM_RIGHTS {
            let raw = std::ptr::read_unaligned(libc::CMSG_DATA(c) as *const RawFd);
            fd = Some(OwnedFd::from_raw_fd(raw));
        }
    }
    let mut body = vec![0u8; u32::from_le_bytes(head) as usize];
    sock.read_exact(&mut body).unwrap();
    (body, fd)
}

const ALLOC: u64 = 4 << 20;
const OFFSET: u64 = 4096 + 3;
const RANGE: u64 = (1 << 20) + 5;

/// Exporting side: fills an allocation, exports a range of it twice, lets a
/// child process check and rewrite the range, then checks the rewrite.
fn ipc_parent(test: &str, kind: IpcKind) {
    let Some(dev) = device() else { return };
    let buf = match kind {
        IpcKind::Legacy => dev.alloc(ALLOC).unwrap(),
        IpcKind::Vmm => dev.alloc_shareable(ALLOC).unwrap(),
    };
    let before = Rng(11).bytes(ALLOC as usize);
    buf.write(0, &before).unwrap();
    let exports: Vec<IpcExport> = (0..2)
        .map(|_| dev.ipc_export(buf.ptr() + OFFSET, RANGE).unwrap())
        .collect();
    for e in &exports {
        assert_eq!(e.desc.kind(), kind);
        assert_eq!(e.desc.offset(), OFFSET);
        assert_eq!(e.desc.len(), RANGE);
        assert_eq!(e.fd.is_some(), kind == IpcKind::Vmm);
        assert_eq!(e.desc.pci_bus_id(), dev.info().unwrap().pci_bus_id);
    }
    let path = std::env::temp_dir().join(format!("keel-ipc-{}-{test}.sock", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let listener = UnixListener::bind(&path).unwrap();
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([test, "--exact", "--nocapture", "--test-threads=1"])
        .env("KEEL_IPC_CHILD", &path)
        .spawn()
        .unwrap();
    let (mut sock, _) = listener.accept().unwrap();
    for e in &exports {
        send_msg(
            &sock,
            &e.desc.to_bytes(),
            e.fd.as_ref().map(|f| f.as_raw_fd()),
        );
    }
    drop(exports);
    let mut ack = [0u8; 1];
    sock.read_exact(&mut ack).unwrap();
    assert!(
        child.wait().unwrap().success(),
        "the importing process failed"
    );
    let _ = std::fs::remove_file(&path);
    assert_eq!(ack[0], 1);
    let mut got = vec![0u8; ALLOC as usize];
    buf.read(0, &mut got).unwrap();
    let mut want = before;
    let (lo, hi) = (OFFSET as usize, (OFFSET + RANGE) as usize);
    want[lo..hi].copy_from_slice(&Rng(12).bytes(RANGE as usize));
    assert_same("written by the importer", &got, &want);
}

/// Importing side, in the child process.
fn ipc_child(path: &std::ffi::OsStr, kind: IpcKind) {
    let d = Driver::load(None).unwrap();
    let dev = Device::open(&d, 0).unwrap();
    let mut sock = UnixStream::connect(path).unwrap();
    let exports: Vec<IpcExport> = (0..2)
        .map(|_| {
            let (bytes, fd) = recv_msg(&mut sock);
            IpcExport {
                desc: IpcDesc::from_bytes(&bytes).unwrap(),
                fd,
            }
        })
        .collect();
    let m1 = dev.ipc_import(&exports[0]).unwrap();
    if kind == IpcKind::Vmm {
        let missing = IpcExport {
            desc: exports[0].desc.clone(),
            fd: None,
        };
        assert!(matches!(
            dev.ipc_import(&missing),
            Err(Error::InvalidArgument(_))
        ));
    }
    let m2 = dev.ipc_import(&exports[1]).unwrap();
    assert_eq!(m1.kind(), kind);
    assert!(m1.same_mapping(&m2), "the allocation was mapped twice");
    assert_eq!(m1.ptr(), m2.ptr());
    assert_eq!(m1.len(), RANGE);
    drop(m2);
    let mut got = vec![0u8; RANGE as usize];
    let s = dev.stream(StreamPriority::Normal).unwrap();
    unsafe { dev.d2h_async(got.as_mut_ptr(), m1.ptr(), RANGE, s.handle()) }.unwrap();
    s.synchronize().unwrap();
    let before = Rng(11).bytes(ALLOC as usize);
    assert_same(
        "read by the importer",
        &got,
        &before[OFFSET as usize..(OFFSET + RANGE) as usize],
    );
    let after = Rng(12).bytes(RANGE as usize);
    unsafe { dev.h2d_async(m1.ptr(), after.as_ptr(), RANGE, s.handle()) }.unwrap();
    s.synchronize().unwrap();
    drop(m1);
    // Mapped again after the last mapping went.
    let m3 = dev.ipc_import(&exports[0]).unwrap();
    let mut back = vec![0u8; RANGE as usize];
    unsafe { dev.d2h_async(back.as_mut_ptr(), m3.ptr(), RANGE, s.handle()) }.unwrap();
    s.synchronize().unwrap();
    assert_same("re-imported", &back, &after);
    drop(m3);
    sock.write_all(&[1]).unwrap();
}

fn ipc_test(test: &str, kind: IpcKind) {
    match std::env::var_os("KEEL_IPC_CHILD") {
        Some(path) => ipc_child(&path, kind),
        None => ipc_parent(test, kind),
    }
}

#[test]
fn legacy_ipc_across_processes() {
    ipc_test("legacy_ipc_across_processes", IpcKind::Legacy);
}

#[test]
fn vmm_ipc_across_processes() {
    ipc_test("vmm_ipc_across_processes", IpcKind::Vmm);
}
