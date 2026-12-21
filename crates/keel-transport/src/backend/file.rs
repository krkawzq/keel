//! File backend: O_DIRECT files driven by io_uring, several rings per block
//! device sharing one priority queue.
//!
//! Every step this backend sees is fully aligned: the executor checks file
//! extents at submit and routes host memory that is not aligned through
//! staging. Staging slots are registered with every ring as fixed buffers,
//! so I/O into them skips per-request page pinning. Without io_uring the
//! same steps run with `preadv`/`pwritev`.
//!
//! A device may limit its background I/O (`QosConfig::file`): held-back
//! background steps stay queued while the rings serve other work, and idle
//! rings sleep until the limit allows the next one.

use std::collections::VecDeque;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::Instant;

use io_uring::{IoUring, opcode, types};
use parking_lot::{Condvar, Mutex};

use super::{Backend, Side, Step};
use crate::config::IoConfig;
use crate::metrics::{self, Meter, Metrics, PathKind};
use crate::qos::Limiter;
use crate::queue::PrioQueue;
use crate::threads::Threads;
use crate::{Error, Result};

/// Largest iovec count of one vectored request (IOV_MAX).
const MAX_IOV: usize = 1024;

/// An open file behind a file region (`O_DIRECT` when `direct` is `true`).
pub(crate) struct FileInner {
    pub file: File,
    pub path: PathBuf,
    pub align: u32,
    pub direct: bool,
    pub numa: Option<u16>,
    pub dev: Arc<FileDevice>,
    /// Whether I/O on this file may use the rings' fixed buffers.
    pub fixed_ok: AtomicBool,
}

/// The rings of one block device.
pub(crate) struct FileDevice {
    shared: Arc<Shared>,
    threads: Mutex<Vec<JoinHandle<()>>>,
}

struct Shared {
    state: Mutex<State>,
    cv: Condvar,
    cfg: IoConfig,
    /// Fixed buffers `(addr, len)`, sorted by address.
    fixed: Vec<(usize, usize)>,
    use_uring: bool,
    metrics: Arc<Metrics>,
    read: Arc<Meter>,
    write: Arc<Meter>,
}

struct State {
    queue: PrioQueue<Step>,
    limit: Option<Limiter>,
    closed: bool,
}

impl FileDevice {
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        dev: u64,
        cfg: IoConfig,
        fixed: Vec<(usize, usize)>,
        use_uring: bool,
        numa: Option<u16>,
        threads: &Threads,
        limit: Option<u64>,
        metrics: Arc<Metrics>,
    ) -> Result<Arc<FileDevice>> {
        // glibc's encoding of dev_t.
        let name = format!(
            "blk{}:{}",
            ((dev >> 32) & 0xffff_f000) | ((dev >> 8) & 0xfff),
            ((dev >> 12) & 0xffff_ff00) | (dev & 0xff)
        );
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                queue: PrioQueue::default(),
                limit: Limiter::new(limit, || metrics.paths.qos("file", &name)),
                closed: false,
            }),
            cv: Condvar::new(),
            cfg,
            fixed,
            use_uring,
            read: metrics.paths.meter(PathKind::FileRead, &name),
            write: metrics.paths.meter(PathKind::FileWrite, &name),
            metrics,
        });
        let cpus = threads.near(numa, &format!("block device {name}"));
        let mut handles: Vec<JoinHandle<()>> = Vec::new();
        for r in 0..shared.cfg.rings_per_device.max(1) {
            let s = shared.clone();
            match threads.spawn_on(format!("keel-io-{dev:x}-{r}"), cpus.clone(), move || {
                serve(&s)
            }) {
                Ok(t) => handles.push(t),
                Err(e) => {
                    shared.state.lock().closed = true;
                    shared.cv.notify_all();
                    for t in handles {
                        let _ = t.join();
                    }
                    return Err(Error::os("spawn I/O thread", e));
                }
            }
        }
        Ok(Arc::new(FileDevice {
            shared,
            threads: Mutex::new(handles),
        }))
    }

    pub fn expire(&self) {
        let mut expired = Vec::new();
        self.shared
            .state
            .lock()
            .queue
            .retain(|s| s.gate.admit().is_ok(), &mut expired);
        for step in expired {
            let error = step.gate.admit().err().unwrap_or(Error::Cancelled);
            step.finish(Err(error));
        }
    }

    /// Runs what is queued, then stops the rings.
    pub fn close(&self) {
        self.shared.state.lock().closed = true;
        self.shared.cv.notify_all();
        let me = std::thread::current().id();
        for t in self.threads.lock().drain(..) {
            if t.thread().id() != me {
                let _ = t.join();
            }
        }
    }
}

impl Backend for FileDevice {
    fn submit(&self, step: Step) {
        self.submit_many(vec![step]);
    }

    fn submit_many(&self, steps: Vec<Step>) {
        let n = steps.len();
        let mut st = self.shared.state.lock();
        if st.closed {
            drop(st);
            for s in steps {
                s.finish(Err(Error::invalid("fabric is closed")));
            }
            return;
        }
        for s in steps {
            st.queue.push(s.prio, s);
        }
        drop(st);
        if n >= self.shared.cfg.rings_per_device {
            self.shared.cv.notify_all();
        } else {
            for _ in 0..n {
                self.shared.cv.notify_one();
            }
        }
    }
}

struct Ring {
    ring: IoUring,
    /// Whether `Shared::fixed` is registered with this ring.
    fixed: bool,
}

fn open_ring(shared: &Shared) -> Option<Ring> {
    if !shared.use_uring {
        return None;
    }
    let ring = IoUring::new(shared.cfg.queue_depth.checked_next_power_of_two()?).ok()?;
    // The kernel's worker threads for this ring (blocking I/O falls back to
    // them) otherwise run on any CPU of the device's NUMA node; keep them on
    // the ring thread's CPUs. Older kernels lack the call.
    if let Some(set) = crate::threads::cpu_set() {
        let _ = ring.submitter().register_iowq_aff(&set);
    }
    let mut fixed = false;
    if !shared.fixed.is_empty() && shared.fixed.len() <= u16::MAX as usize {
        let iov: Vec<libc::iovec> = shared
            .fixed
            .iter()
            .map(|&(a, l)| libc::iovec {
                iov_base: a as *mut libc::c_void,
                iov_len: l,
            })
            .collect();
        // SAFETY: staging memory outlives the rings (the fabric closes the
        // rings before releasing staging).
        fixed = unsafe { ring.submitter().register_buffers(&iov) }.is_ok();
    }
    Some(Ring { ring, fixed })
}

fn serve(shared: &Shared) {
    let mut ring = open_ring(shared);
    loop {
        let mut step = {
            let mut st = shared.state.lock();
            loop {
                let held = match next(&mut st) {
                    Ok(s) => break s,
                    Err(held) => held,
                };
                if st.closed && held.is_none() {
                    return;
                }
                match held {
                    Some(at) => {
                        shared.cv.wait_until(&mut st, at);
                    }
                    None => shared.cv.wait(&mut st),
                }
            }
        };
        let result = step.gate.admit().and_then(|()| {
            let meter = if matches!(step.dst, Side::File(..)) {
                &shared.write
            } else {
                &shared.read
            };
            step.start(meter);
            run(shared, &mut ring, &step)
        });
        step.finish(result);
    }
}

/// The most urgent queued step; background steps only while the device's
/// limit allows (always once closing). Otherwise when the limit next allows
/// one, if some are held back.
fn next(st: &mut State) -> std::result::Result<Step, Option<Instant>> {
    for class in 0..2 {
        if let Some(s) = st.queue.pop_class(class) {
            return Ok(s);
        }
    }
    let Some(front) = st.queue.front_mut(2) else {
        return Err(None);
    };
    if !st.closed
        && let Some(lim) = &mut st.limit
        && !lim.admit(front, Instant::now())
    {
        return Err(Some(lim.ready_at()));
    }
    Ok(st.queue.pop_class(2).expect("front exists"))
}

/// One read or write: a contiguous file range from or into `iov`.
struct Io {
    off: u64,
    len: usize,
    iov: Vec<libc::iovec>,
}

// DONTNEED ignores partial pages. Include the pages containing both ends
// of a packed part, even if the part is smaller than one page.
fn cache_range(off: u64, len: usize, page: u64) -> (i64, i64) {
    let start = off / page * page;
    let end = (off + len as u64)
        .next_multiple_of(page)
        .min(i64::MAX as u64);
    (start as i64, (end - start) as i64)
}

// Keep both the submission length and the signed completion count representable.
// One GiB also leaves room below Linux's page-aligned per-call transfer limit.
fn io_limit(configured: u32, align: u32) -> Result<usize> {
    if configured == 0 || !align.is_power_of_two() || align > 1 << 30 {
        return Err(Error::invalid("invalid file I/O size or alignment"));
    }
    Ok(configured.min(1 << 30).next_multiple_of(align) as usize)
}

fn run(shared: &Shared, ring: &mut Option<Ring>, step: &Step) -> Result<()> {
    let (file, fext, mem, write) = match (&step.src, &step.dst) {
        (Side::File(f, e), Side::Mem(m)) => (f, e, m, false),
        (Side::Mem(m), Side::File(f, e)) => (f, e, m, true),
        _ => {
            return Err(Error::invalid(
                "the file backend moves between a file and host memory",
            ));
        }
    };
    // Every I/O must stay aligned: split on multiples of the file's alignment.
    let ios = plan(fext, mem, io_limit(shared.cfg.max_io_bytes, file.align)?);
    let r = match ring {
        Some(active) => {
            let mut retire = false;
            let result = ring_io(shared, active, file, &ios, write, &mut retire);
            if retire {
                // Discard unsubmitted SQEs before dropping their iovecs.
                drop(ring.take());
                metrics::add(&shared.metrics.ring_retired, 1);
            }
            result
        }
        None => sync_io(file, &ios, write),
    };
    r.map_err(|e| {
        Error::os(
            format!(
                "{} {}",
                if write { "write" } else { "read" },
                file.path.display()
            ),
            e,
        )
    })?;
    if !file.direct {
        let fd = file.file.as_raw_fd();
        let page = crate::host::page_size() as u64;
        for io in &ios {
            let (off, len) = cache_range(io.off, io.len, page);
            // SAFETY: the live descriptor covers the submitted range. Advisory
            // eviction may be unsupported, but a writeback failure loses KV.
            unsafe {
                if write {
                    if libc::sync_file_range(fd, off, len, libc::SYNC_FILE_RANGE_WRITE) != 0 {
                        let err = std::io::Error::last_os_error();
                        if matches!(
                            err.raw_os_error(),
                            Some(libc::EIO | libc::ENOSPC | libc::EDQUOT)
                        ) {
                            return Err(Error::os(
                                format!("writeback {}", file.path.display()),
                                err,
                            ));
                        }
                    }
                } else {
                    let _ = libc::posix_fadvise(fd, off, len, libc::POSIX_FADV_DONTNEED);
                }
            }
        }
    }
    let m = &shared.metrics;
    metrics::add(
        if write {
            &m.file_write_bytes
        } else {
            &m.file_read_bytes
        },
        step.len,
    );
    metrics::add(&m.file_steps, 1);
    Ok(())
}

/// Pairs file extents with memory extents; consecutive pieces that are
/// contiguous in the file share one (vectored) I/O of at most `max_io` bytes.
fn plan(file: &[(u64, u64)], mem: &[(usize, usize)], max_io: usize) -> Vec<Io> {
    let mut ios: Vec<Io> = Vec::new();
    let (mut i, mut j, mut fi, mut mj) = (0usize, 0usize, 0u64, 0usize);
    while i < file.len() && j < mem.len() {
        let n = ((file[i].1 - fi) as usize).min(mem[j].1 - mj);
        let (mut off, mut addr, mut left) = (file[i].0 + fi, mem[j].0 + mj, n);
        while left > 0 {
            let extend = matches!(ios.last(), Some(io) if io.off + io.len as u64 == off && io.len < max_io
                && (io.iov.len() < MAX_IOV || iov_end(io) == addr));
            if !extend {
                ios.push(Io {
                    off,
                    len: 0,
                    iov: Vec::new(),
                });
            }
            let io = ios.last_mut().unwrap();
            let k = left.min(max_io - io.len);
            match io.iov.last_mut() {
                Some(v) if v.iov_base as usize + v.iov_len == addr => v.iov_len += k,
                _ => io.iov.push(libc::iovec {
                    iov_base: addr as *mut libc::c_void,
                    iov_len: k,
                }),
            }
            io.len += k;
            off += k as u64;
            addr += k;
            left -= k;
        }
        fi += n as u64;
        mj += n;
        if fi == file[i].1 {
            i += 1;
            fi = 0;
        }
        if mj == mem[j].1 {
            j += 1;
            mj = 0;
        }
    }
    ios
}

fn iov_end(io: &Io) -> usize {
    io.iov.last().map_or(0, |v| v.iov_base as usize + v.iov_len)
}

fn fixed_index(fixed: &[(usize, usize)], addr: usize, len: usize) -> Option<u16> {
    let i = fixed.partition_point(|r| r.0 + r.1 <= addr);
    let r = fixed.get(i)?;
    (addr >= r.0 && addr + len <= r.0 + r.1).then_some(i as u16)
}

fn ring_io(
    shared: &Shared,
    ring: &mut Ring,
    file: &FileInner,
    ios: &[Io],
    write: bool,
    retire: &mut bool,
) -> std::io::Result<()> {
    let fd = types::Fd(file.file.as_raw_fd());
    let depth = shared.cfg.queue_depth.max(1) as usize;
    // I/Os to issue, with whether a fixed buffer may be used.
    let mut todo: VecDeque<(usize, bool)> = (0..ios.len()).map(|i| (i, true)).collect();
    let mut issued_fixed = vec![false; ios.len()];
    let mut inflight = 0;
    let mut first_err: Option<std::io::Error> = None;
    loop {
        while inflight < depth && first_err.is_none() {
            let Some((i, allow_fixed)) = todo.pop_front() else {
                break;
            };
            let io = &ios[i];
            let use_fixed = allow_fixed && ring.fixed && file.fixed_ok.load(Ordering::Relaxed);
            let entry = if io.iov.len() == 1 {
                let (buf, len) = (io.iov[0].iov_base as *mut u8, io.len as u32);
                let k = use_fixed
                    .then(|| fixed_index(&shared.fixed, buf as usize, io.len))
                    .flatten();
                issued_fixed[i] = k.is_some();
                match (write, k) {
                    (true, Some(k)) => opcode::WriteFixed::new(fd, buf, len, k)
                        .offset(io.off)
                        .build(),
                    (true, None) => opcode::Write::new(fd, buf, len).offset(io.off).build(),
                    (false, Some(k)) => opcode::ReadFixed::new(fd, buf, len, k)
                        .offset(io.off)
                        .build(),
                    (false, None) => opcode::Read::new(fd, buf, len).offset(io.off).build(),
                }
            } else if write {
                opcode::Writev::new(fd, io.iov.as_ptr(), io.iov.len() as u32)
                    .offset(io.off)
                    .build()
            } else {
                opcode::Readv::new(fd, io.iov.as_ptr(), io.iov.len() as u32)
                    .offset(io.off)
                    .build()
            };
            // SAFETY: at most `depth` entries are in flight and the queue holds
            // at least that many; `ios` and the memory outlive the loop.
            unsafe { ring.ring.submission().push(&entry.user_data(i as u64)) }
                .expect("submission queue sized to depth");
            inflight += 1;
        }
        if inflight == 0 {
            break;
        }
        if let Err(e) = ring.ring.submit_and_wait(1) {
            if e.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            if e.raw_os_error() != Some(libc::EBUSY) || ring.ring.completion().is_empty() {
                *retire = true;
                drain_consumed(&mut ring.ring, inflight);
                return Err(e);
            }
        }
        for cqe in ring.ring.completion() {
            inflight -= 1;
            let i = cqe.user_data() as usize;
            let (io, res) = (&ios[i], cqe.result());
            if usize::try_from(res) == Ok(io.len) {
                continue;
            }
            // Some filesystems' O_DIRECT paths cannot take registered
            // buffers (GPFS fails them with ENOMEM); use plain buffers there.
            if issued_fixed[i]
                && matches!(
                    -res,
                    libc::ENOMEM | libc::EFAULT | libc::EINVAL | libc::EOPNOTSUPP
                )
            {
                file.fixed_ok.store(false, Ordering::Relaxed);
                todo.push_back((i, false));
                continue;
            }
            if first_err.is_none() {
                first_err = Some(if res < 0 {
                    std::io::Error::from_raw_os_error(-res)
                } else {
                    std::io::Error::other(format!(
                        "short transfer of {res} of {} bytes at offset {}",
                        io.len, io.off
                    ))
                });
            }
        }
    }
    first_err.map_or(Ok(()), Err)
}

/// These rings have one submitter, no SQPOLL and one CQE per consumed
/// entry. After a failed enter, never submit again. Only entries the
/// kernel has already consumed can still access buffers. Poll the mapped CQ independently
/// of enter and keep the step and all its iovecs alive until they finish.
fn drain_consumed(ring: &mut IoUring, inflight: usize) {
    let mut pending = inflight - ring.submission().len();
    while pending > 0 {
        pending -= ring.completion().count();
        if pending > 0 {
            std::thread::sleep(std::time::Duration::from_micros(100));
        }
    }
}

fn sync_io(file: &FileInner, ios: &[Io], write: bool) -> std::io::Result<()> {
    let fd = file.file.as_raw_fd();
    for io in ios {
        // SAFETY: the iovecs describe live memory (step contract).
        let n = unsafe {
            if write {
                libc::pwritev(
                    fd,
                    io.iov.as_ptr(),
                    io.iov.len() as i32,
                    io.off as libc::off_t,
                )
            } else {
                libc::preadv(
                    fd,
                    io.iov.as_ptr(),
                    io.iov.len() as i32,
                    io.off as libc::off_t,
                )
            }
        };
        if n < 0 {
            return Err(std::io::Error::last_os_error());
        }
        if n as usize != io.len {
            return Err(std::io::Error::other(format!(
                "short transfer of {n} of {} bytes at offset {}",
                io.len, io.off
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_file_ranges_split_into_aligned_signed_completions() {
        assert!(io_limit(1, 0).is_err());
        assert!(io_limit(0, 4096).is_err());
        assert_eq!(io_limit(4097, 4096).unwrap(), 8192);
        let limit = io_limit(u32::MAX, 4096).unwrap();
        let ios = plan(&[(1 << 33, 5 << 30)], &[(4096, 5 << 30)], limit);
        assert_eq!(ios.iter().map(|io| io.len).sum::<usize>(), 5 << 30);
        assert!(
            ios.iter()
                .all(|io| i32::try_from(io.len).is_ok() && io.len.is_multiple_of(4096))
        );
        let last = ios.last().unwrap();
        assert_eq!(last.off + last.len as u64, (1 << 33) + (5 << 30));
    }

    #[test]
    fn packed_cache_ranges_cover_partial_pages_and_fit_off_t() {
        assert_eq!(cache_range(64, 2176, 4096), (0, 4096));
        assert_eq!(cache_range(6272, 2176, 4096), (4096, 8192));
        assert_eq!(cache_range(4096, 4096, 4096), (4096, 4096));
        let (off, len) = cache_range(i64::MAX as u64 - 1, 1, 4096);
        assert_eq!(off + len, i64::MAX);
    }

    #[test]
    fn retiring_ring_drains_consumed_entries_without_submitting_the_tail() {
        let Ok(mut ring) = IoUring::new(4) else {
            return;
        };
        let push = |ring: &mut IoUring| {
            // SAFETY: NOP references no external buffers.
            unsafe { ring.submission().push(&opcode::Nop::new().build()).unwrap() };
        };
        push(&mut ring);
        push(&mut ring);
        assert_eq!(ring.submit().unwrap(), 2);
        push(&mut ring);
        drain_consumed(&mut ring, 3);
        assert!(ring.completion().is_empty());
        assert_eq!(ring.submission().len(), 1);
    }
}
