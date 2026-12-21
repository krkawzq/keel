#![allow(dead_code)]

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use keel_transport::*;

/// Small chunks so modest transfers span many chunks and staging slots.
pub const CHUNK: u64 = 64 << 10;

pub fn readable(fd: std::os::fd::RawFd, timeout_ms: i32) -> bool {
    let mut p = libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: p is a live pollfd for this call.
    let ready = unsafe { libc::poll(&mut p, 1, timeout_ms) };
    assert!(ready >= 0, "{}", std::io::Error::last_os_error());
    ready == 1 && p.revents & libc::POLLIN != 0
}

pub fn config(name: &str) -> FabricConfig {
    FabricConfig {
        name: name.to_string(),
        threads: ThreadConfig {
            copy_threads_per_numa: 2,
            ..ThreadConfig::default()
        },
        staging: StagingConfig {
            host_bytes_per_numa: 8 * CHUNK,
            device_bytes_per_gpu: 0,
            chunk_bytes: CHUNK,
        },
        io: Some(IoConfig {
            rings_per_device: 2,
            queue_depth: 16,
            max_io_bytes: 16 << 10,
        }),
        ..FabricConfig::default()
    }
}

static N: AtomicU64 = AtomicU64::new(0);

/// A fabric with a process-unique name.
pub fn fabric(prefix: &str) -> Arc<Fabric> {
    let name = format!(
        "{prefix}-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    );
    Fabric::new(config(&name)).unwrap()
}

/// Directory for O_DIRECT test files: `KEEL_TEST_DIR`, else cargo's
/// per-target scratch directory (tmpfs does not support O_DIRECT).
pub fn test_dir() -> PathBuf {
    let dir = std::env::var_os("KEEL_TEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_TARGET_TMPDIR")));
    let dir = dir.join(format!(
        "keel-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Removes a test directory on drop.
pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new() -> TempDir {
        TempDir(test_dir())
    }

    pub fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub fn open_file(f: &Fabric, path: &std::path::Path, len: u64) -> Region {
    match f.open_file(path, len, FileOpts::default()) {
        Err(Error::Unsupported(m)) => {
            panic!("{m}; set KEEL_TEST_DIR to a directory on a filesystem with O_DIRECT")
        }
        r => r.unwrap(),
    }
}

/// xorshift64*: deterministic per seed, no dependencies.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `[lo, hi]`.
    pub fn range(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.next() % (hi - lo + 1)
    }

    pub fn chance(&mut self, percent: u64) -> bool {
        self.next() % 100 < percent
    }

    pub fn fill(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let v = self.next().to_le_bytes();
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
    }

    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            v.swap(i, self.range(0, i as u64) as usize);
        }
    }
}

/// The bytes of a host region.
#[allow(clippy::mut_from_ref)]
pub fn bytes(r: &Region) -> &mut [u8] {
    // SAFETY: tests touch region memory only while no batch on it runs.
    unsafe { std::slice::from_raw_parts_mut(r.host_ptr().unwrap(), r.len() as usize) }
}

/// Region ranges of a location's window, in stream order, computed from its
/// pieces independently of the transport.
pub fn extents(loc: &Loc) -> Vec<(u64, u64)> {
    let mut all = Vec::new();
    for p in loc.pieces().iter() {
        match p {
            Piece::Span { offset, len } => all.push((*offset, *len)),
            Piece::Pages {
                base,
                stride,
                len,
                ids,
            } => {
                for k in 0..ids.len() {
                    all.push((base + ids.get(k) as u64 * stride, *len));
                }
            }
            Piece::Extents(l) => all.extend(l.iter().copied()),
        }
    }
    let (mut skip, mut left) = loc.window();
    let mut out = Vec::new();
    for (o, l) in all {
        if left == 0 {
            break;
        }
        if skip >= l {
            skip -= l;
            continue;
        }
        let n = (l - skip).min(left);
        if n > 0 {
            out.push((o + skip, n));
        }
        left -= n;
        skip = 0;
    }
    out
}

/// Something with a byte stream a model can produce.
pub trait Stream {
    fn read(&self, model: &[u8]) -> Vec<u8>;
}

impl Stream for Loc {
    fn read(&self, model: &[u8]) -> Vec<u8> {
        extents(self)
            .into_iter()
            .flat_map(|(o, l)| model[o as usize..(o + l) as usize].iter().copied())
            .collect()
    }
}

impl Stream for Source {
    fn read(&self, model: &[u8]) -> Vec<u8> {
        match self {
            Source::Loc(l) => l.read(model),
            Source::Inline(b) => b.to_vec(),
            Source::Fill { byte, len } => vec![*byte; *len as usize],
        }
    }
}

/// Reads a location's (or source's) stream from a model of its region.
pub fn gather(model: &[u8], s: &impl Stream) -> Vec<u8> {
    s.read(model)
}

/// Writes a stream into a model at a location.
pub fn scatter(model: &mut [u8], loc: &Loc, data: &[u8]) {
    let mut at = 0;
    for (o, l) in extents(loc) {
        model[o as usize..(o + l) as usize].copy_from_slice(&data[at..at + l as usize]);
        at += l as usize;
    }
}

/// Page lengths for a stream of `n` bytes: divisors that are multiples of
/// `align`, with at most 4096 pages.
fn divisors(n: u64, align: u64) -> Vec<u64> {
    let mut out = Vec::new();
    let mut d = 1;
    while d * d <= n {
        if n.is_multiple_of(d) {
            out.extend(
                [d, n / d]
                    .into_iter()
                    .filter(|x| x % align == 0 && n / x <= 4096),
            );
        }
        d += 1;
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn pick<T: Copy>(rng: &mut Rng, v: &[T]) -> T {
    v[rng.range(0, v.len() as u64 - 1) as usize]
}

/// `n` distinct values below `slots`, in random order.
fn distinct(rng: &mut Rng, slots: u64, n: u64) -> Vec<u32> {
    if slots <= 4 * n {
        let mut all: Vec<u32> = (0..slots as u32).collect();
        rng.shuffle(&mut all);
        all.truncate(n as usize);
        return all;
    }
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    while (out.len() as u64) < n {
        let v = rng.range(0, slots - 1) as u32;
        if seen.insert(v) {
            out.push(v);
        }
    }
    out
}

/// One piece of `len` bytes (a multiple of `align`) inside `[lo, lo + room)`.
/// With `distinct`, its bytes never overlap each other; otherwise pages may
/// repeat. Offsets, page starts and strides are multiples of `align`.
fn random_piece(
    rng: &mut Rng,
    lo: u64,
    room: u64,
    len: u64,
    align: u64,
    distinct_bytes: bool,
) -> Piece {
    assert!(len <= room);
    let span = |rng: &mut Rng| Piece::Span {
        offset: lo + rng.range(0, (room - len) / align) * align,
        len,
    };
    if len == 0 {
        return span(rng);
    }
    match rng.range(0, 4) {
        0 => span(rng),
        // Pages by list.
        1 | 2 => {
            for _ in 0..32 {
                let page = pick(rng, &divisors(len, align));
                let n = len / page;
                let stride = page + rng.range(0, 2) * align;
                let base = rng.range(0, 2) * align;
                if base + page > room {
                    continue;
                }
                let slots = (room - base - page) / stride + 1;
                if distinct_bytes && slots < n {
                    continue;
                }
                let ids: Vec<u32> = if distinct_bytes {
                    distinct(rng, slots, n)
                } else {
                    (0..n).map(|_| rng.range(0, slots - 1) as u32).collect()
                };
                return Piece::Pages {
                    base: lo + base,
                    stride,
                    len: page,
                    ids: Ids::List(ids.into()),
                };
            }
            span(rng)
        }
        // Pages by range: a strided 2-D access.
        3 => {
            for _ in 0..32 {
                let page = pick(rng, &divisors(len, align));
                let n = len / page;
                let stride = page + rng.range(0, 3) * align;
                let need = (n - 1) * stride + page;
                if need > room {
                    continue;
                }
                let first_max = (room - need) / stride;
                let first = rng.range(0, first_max.min(1000));
                return Piece::Pages {
                    base: lo,
                    stride,
                    len: page,
                    ids: Ids::Range {
                        first: first as u32,
                        count: n as u32,
                    },
                };
            }
            span(rng)
        }
        // Extents of varied lengths, laid out in shuffled order.
        _ => {
            let mut lens = Vec::new();
            let mut left = len / align;
            while left > 0 {
                let n = rng.range(1, left.min(64));
                lens.push(n * align);
                left -= n;
                if rng.chance(10) {
                    lens.push(0);
                }
            }
            let mut order: Vec<usize> = (0..lens.len()).collect();
            rng.shuffle(&mut order);
            let start = lo + rng.range(0, (room - len) / align) * align;
            let mut at = vec![0u64; lens.len()];
            let mut pos = start;
            for &i in &order {
                at[i] = pos;
                pos += lens[i];
            }
            Piece::Extents(
                lens.iter()
                    .zip(&at)
                    .map(|(&l, &o)| (o, l))
                    .collect::<Vec<_>>()
                    .into(),
            )
        }
    }
}

/// A location of `len` bytes (a multiple of `align`) inside `[lo, hi)`: one
/// to three pieces of any kind, sometimes seen through a window of a longer
/// stream. With `distinct`, its bytes never overlap each other.
fn random_loc(
    rng: &mut Rng,
    region: &RegionRef,
    lo: u64,
    hi: u64,
    len: u64,
    align: u64,
    distinct_bytes: bool,
) -> Loc {
    let room = hi - lo;
    assert!(len <= room);
    // Extra stream before and after the window, when there is room.
    let (mut pre, mut post) = (0, 0);
    if rng.chance(30) {
        pre = rng.range(0, 3) * align;
        post = rng.range(0, 3) * align;
        if pre + len + post > room {
            (pre, post) = (0, 0);
        }
    }
    let total = pre + len + post;
    let k = if total >= 2 * align {
        rng.range(1, 3)
    } else {
        1
    };
    let mut parts = Vec::new();
    let mut left = total / align;
    for i in 0..k {
        let n = if i + 1 == k { left } else { rng.range(0, left) };
        parts.push(n * align);
        left -= n;
    }
    let slack = (room - total) / k / align * align;
    let mut pos = lo;
    let pieces: Vec<Piece> = parts
        .iter()
        .map(|&p| {
            let piece = random_piece(rng, pos, p + slack, p, align, distinct_bytes);
            pos += p + slack;
            piece
        })
        .collect();
    let l = Loc::new(region.clone(), pieces);
    if pre + post > 0 { l.slice(pre, len) } else { l }
}

/// A destination of `len` bytes inside `[lo, hi)`, never overlapping itself.
pub fn random_dst(
    rng: &mut Rng,
    region: &RegionRef,
    lo: u64,
    hi: u64,
    len: u64,
    align: u64,
) -> Loc {
    random_loc(rng, region, lo, hi, len, align, true)
}

/// A source of `len` bytes anywhere in `[0, region_len)`; pages may repeat.
pub fn random_src(rng: &mut Rng, region: &RegionRef, region_len: u64, len: u64, align: u64) -> Loc {
    random_loc(rng, region, 0, region_len, len, align, false)
}

/// A random length: empty, small, or spanning many chunks.
pub fn random_len(rng: &mut Rng, max: u64, align: u64) -> u64 {
    let n = match rng.range(0, 3) {
        0 => rng.range(0, 64),
        1 => rng.range(1, 64 << 10),
        _ => rng.range(64 << 10, 1 << 20),
    };
    (n / align * align).min(max / align * align)
}

pub fn single(src: Loc, dst: Loc) -> Batch {
    Batch::new(vec![Op::moves(vec![Transfer::new(src, dst)])])
}

pub fn moves(transfers: Vec<Transfer>, tag: u64) -> Batch {
    Batch {
        tag,
        ..Batch::new(vec![Op::moves(transfers)])
    }
}

pub fn run(f: &Fabric, batch: Batch) -> Completion {
    f.submit(batch, SubmitOpts::default()).wait()
}

pub fn assert_ok(c: &Completion) {
    assert_eq!(c.status, Status::Ok, "failed: {:?}", c.failed);
}

/// `(op, transfer, dst, kind)` of each failure.
pub fn kinds(c: &Completion) -> Vec<(u32, u32, Option<u32>, &'static str)> {
    c.failed
        .iter()
        .map(|f| (f.op, f.transfer, f.dst, f.error.kind()))
        .collect()
}

/// Applies a transfer to models: `models[i]` is the model of the region of
/// the `i`-th entry of `regions` (by id); every end must be among them.
pub fn apply(models: &mut [Vec<u8>], ids: &[u64], t: &Transfer, id_of: impl Fn(&Loc) -> u64) {
    let data = match &t.src {
        Source::Loc(l) => {
            let i = ids
                .iter()
                .position(|&x| x == id_of(l))
                .expect("source region in the model");
            l.read(&models[i])
        }
        s => s.read(&[]),
    };
    for d in &t.dsts {
        let i = ids
            .iter()
            .position(|&x| x == id_of(d))
            .expect("destination region in the model");
        scatter(&mut models[i], d, &data);
    }
}

/// Region id of a location (local or imported).
pub fn region_id(l: &Loc) -> u64 {
    match l.region() {
        RegionRef::Local(r) => r.id(),
        RegionRef::Remote(r) => r.desc().id,
    }
}
