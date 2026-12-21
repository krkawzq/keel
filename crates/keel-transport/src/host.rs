//! Host memory: anonymous or memfd-backed mappings with NUMA binding and
//! page locking, and mappings of memfds received from other processes.

use std::collections::BTreeMap;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

use crate::numa;
use crate::{Error, Result};

/// Address alignment of new mappings, so transparent huge pages fit.
const THP: usize = 2 << 20;
/// Linux 5.14+ `madvise` flag: synchronously fault writable pages under `mmap_read_lock`.
const MADV_POPULATE_WRITE: libc::c_int = 23;
/// Minimum mapping size before fanning out page population across threads.
const PREFAULT_THRESHOLD: usize = 64 << 20;
/// Chunk size for parallel page population (`mmap_read_lock` released per chunk).
const PREFAULT_CHUNK: usize = 128 << 20;
/// Chunk size for `mlock` calls (`mmap_write_lock` released per chunk).
const MLOCK_CHUNK: usize = 128 << 20;
/// Free order-9+ buddy headroom kept per NUMA node when THP defrag is synchronous.
const THP_SAFETY_HEADROOM: usize = 16 << 30;
/// Below this free order-9+ threshold on a node, avoid requesting THP under synchronous defrag.
const THP_MIN_FREE_BYTES: usize = 2 << 30;

pub(crate) fn page_size() -> usize {
    // SAFETY: sysconf has no preconditions.
    let n = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if n > 0 { n as usize } else { 4096 }
}

/// Returns whether the process's soft `RLIMIT_MEMLOCK` is unlimited.
pub(crate) fn rlimit_memlock_unlimited() -> bool {
    let mut rl = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: valid pointer to initialized rlimit struct.
    unsafe {
        libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut rl) == 0 && rl.rlim_cur == libc::RLIM_INFINITY
    }
}

/// Adaptive Transparent Huge Page budget for a batch of host mappings.
///
/// When `/sys/kernel/mm/transparent_hugepage/defrag` is `[madvise]` or `[always]`,
/// requesting `MADV_HUGEPAGE` past the kernel's free order-9+ (2 MiB) buddy pool
/// triggers synchronous direct compaction on every fault, collapsing allocation
/// throughput by >1000x and holding `mmap_lock` for minutes. This tracker grants
/// `MADV_HUGEPAGE` only within the safe free buddy budget and marks the remainder
/// `MADV_NOHUGEPAGE` so large allocations stay fast and compaction-free.
#[derive(Clone, Debug)]
pub(crate) enum ThpBudget {
    /// Kernel defrag is asynchronous (`defer`/`never`); `MADV_HUGEPAGE` never stalls.
    Unlimited,
    /// Per-NUMA-node remaining safe 2 MiB-aligned budget.
    Bounded { per_node: BTreeMap<u16, usize> },
}

impl ThpBudget {
    pub fn detect() -> Self {
        let defrag = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/defrag")
            .unwrap_or_default();
        if !defrag_may_stall(&defrag) {
            return Self::Unlimited;
        }
        let buddy = std::fs::read_to_string("/proc/buddyinfo").unwrap_or_default();
        Self::from_buddyinfo(&buddy, page_size())
    }

    fn from_buddyinfo(contents: &str, base_page: usize) -> Self {
        let mut raw_per_node: BTreeMap<u16, usize> = BTreeMap::new();
        let min_order = (THP / base_page.max(4096)).trailing_zeros() as usize;
        for line in contents.lines() {
            let mut parts = line.split_whitespace();
            if parts.next() != Some("Node") {
                continue;
            }
            let Some(node_tok) = parts.next() else {
                continue;
            };
            let Ok(node) = node_tok.trim_end_matches(',').parse::<u16>() else {
                continue;
            };
            if parts.next() != Some("zone") {
                continue;
            }
            let Some(zone) = parts.next() else { continue };
            if zone != "Normal" {
                continue;
            }
            let mut node_bytes = 0usize;
            for (order, cnt_str) in parts.enumerate() {
                if order < min_order {
                    continue;
                }
                let Ok(count) = cnt_str.parse::<usize>() else {
                    continue;
                };
                let block = base_page.checked_shl(order as u32).unwrap_or(0);
                node_bytes = node_bytes.saturating_add(count.saturating_mul(block));
            }
            *raw_per_node.entry(node).or_default() = raw_per_node
                .get(&node)
                .copied()
                .unwrap_or(0)
                .saturating_add(node_bytes);
        }
        let mut per_node = BTreeMap::new();
        for (node, free) in raw_per_node {
            let usable = safe_thp_usable(free);
            per_node.insert(node, usable);
        }
        Self::Bounded { per_node }
    }

    /// Reserves up to `len` bytes of 2 MiB-aligned THP budget for `numa`.
    pub fn take(&mut self, numa: Option<u16>, len: usize) -> usize {
        let aligned_req = len & !(THP - 1);
        if aligned_req == 0 {
            return 0;
        }
        match self {
            Self::Unlimited => aligned_req,
            Self::Bounded { per_node } => {
                if let Some(node) = numa {
                    let Some(available) = per_node.get_mut(&node) else {
                        return 0;
                    };
                    let grant = aligned_req.min(*available);
                    *available -= grant;
                    grant
                } else {
                    // First touch may place the entire mapping on any one
                    // node. Remote free blocks cannot cover local compaction.
                    let grant = aligned_req.min(per_node.values().copied().min().unwrap_or(0));
                    for available in per_node.values_mut() {
                        *available -= grant;
                    }
                    grant
                }
            }
        }
    }
}

fn defrag_may_stall(defrag: &str) -> bool {
    // Active mode is bracketed in sysfs, e.g. `always defer defer+madvise [madvise] never`.
    let active = defrag
        .split_whitespace()
        .find(|tok| tok.starts_with('[') && tok.ends_with(']'))
        .map(|tok| &tok[1..tok.len() - 1]);
    !matches!(active, Some("defer" | "never"))
}

fn safe_thp_usable(free_order9_bytes: usize) -> usize {
    if free_order9_bytes < THP_MIN_FREE_BYTES {
        return 0;
    }
    let headroom = if free_order9_bytes >= 64 << 30 {
        THP_SAFETY_HEADROOM
    } else {
        free_order9_bytes / 4
    };
    free_order9_bytes.saturating_sub(headroom) & !(THP - 1)
}

/// A range of host memory: either mapped (and unmapped on drop) by this
/// module, or borrowed from the caller.
pub(crate) struct HostMem {
    ptr: *mut u8,
    len: usize,
    map_len: usize,
    /// Prefix length advised with `MADV_HUGEPAGE` (2 MiB aligned).
    thp_len: usize,
    /// The memfd behind a shareable mapping.
    fd: Option<OwnedFd>,
    owned: bool,
}

// SAFETY: HostMem is an address range; synchronising access to the bytes is
// the job of whoever submits transfers over it.
unsafe impl Send for HostMem {}
unsafe impl Sync for HostMem {}

impl HostMem {
    /// Reserves virtual address space (and sealed memfd when shareable),
    /// applies NUMA binding and adaptive THP advice without faulting or locking pages.
    pub fn reserve(
        len: usize,
        numa: Option<u16>,
        shareable: bool,
        name: &str,
        thp: &mut ThpBudget,
    ) -> Result<HostMem> {
        let map_len = mapped_len(len)?;
        let fd = if shareable {
            let cname = std::ffi::CString::new(name)
                .map_err(|_| Error::invalid("region name contains NUL"))?;
            // SAFETY: plain syscall; the descriptor is owned right away.
            let raw = unsafe {
                libc::memfd_create(cname.as_ptr(), libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING)
            };
            if raw < 0 {
                return Err(Error::last_os("memfd_create"));
            }
            let fd = unsafe { OwnedFd::from_raw_fd(raw) };
            if unsafe { libc::ftruncate(raw, len as libc::off_t) } != 0 {
                return Err(Error::last_os("size memfd"));
            }
            // Importers map the same file; resizing it would break their mappings.
            let seals = libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;
            if unsafe { libc::fcntl(raw, libc::F_ADD_SEALS, seals) } < 0 {
                return Err(Error::last_os("seal memfd"));
            }
            Some(fd)
        } else {
            None
        };
        let ptr = map_aligned(map_len, fd.as_ref())?;
        let thp_len = if shareable {
            0
        } else {
            thp.take(numa, map_len)
        };
        let mem = HostMem {
            ptr,
            len,
            map_len,
            thp_len,
            fd,
            owned: true,
        };
        // Linux can eagerly copy DMA-pinned private pages during fork.
        // Exclude the entire arena before any registration or page population.
        if !shareable {
            // SAFETY: mem owns this page-aligned mapping and its full extent.
            if unsafe { libc::madvise(ptr.cast(), map_len, libc::MADV_DONTFORK) } != 0 {
                return Err(Error::last_os("MADV_DONTFORK for private host memory"));
            }
        }
        if let Some(node) = numa {
            numa::bind_memory(ptr, map_len, node)
                .map_err(|e| Error::os(format!("bind host memory to NUMA node {node}"), e))?;
        }
        // SAFETY: advice on this mapping only.
        unsafe {
            if thp_len > 0 {
                libc::madvise(ptr.cast(), thp_len, libc::MADV_HUGEPAGE);
            }
            if thp_len < map_len {
                libc::madvise(
                    ptr.add(thp_len).cast(),
                    map_len - thp_len,
                    libc::MADV_NOHUGEPAGE,
                );
            }
        }
        Ok(mem)
    }

    /// Maps `len` bytes, bound to `numa` and locked as requested. A
    /// shareable mapping is backed by a sealed memfd, others are anonymous
    /// (which io_uring can register as fixed buffers).
    pub fn alloc(
        len: usize,
        numa: Option<u16>,
        lock: bool,
        shareable: bool,
        name: &str,
    ) -> Result<HostMem> {
        let mut thp = ThpBudget::detect();
        let mem = Self::reserve(len, numa, shareable, name, &mut thp)?;
        if lock {
            let workers = std::thread::available_parallelism()
                .map_or(4, |n| n.get())
                .min(16);
            mem.populate_parallel(workers)?;
            mem.lock()?;
        }
        Ok(mem)
    }

    /// Maps the first `len` bytes of a memfd received from another process.
    pub fn map_fd(fd: OwnedFd, len: usize, lock: bool) -> Result<HostMem> {
        let map_len = mapped_len(len)?;
        use std::os::fd::AsRawFd;
        let seals = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_GET_SEALS) };
        if seals < 0 || seals & libc::F_SEAL_SHRINK == 0 {
            return Err(Error::invalid(
                "shared memory requires a shrink-sealed memfd",
            ));
        }
        // SAFETY: fstat writes into the zeroed struct.
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstat(fd.as_raw_fd(), &mut st) } != 0 {
            return Err(Error::last_os("fstat shared memory"));
        }
        if st.st_size < 0 || (st.st_size as u64) < len as u64 {
            return Err(Error::invalid(format!(
                "shared memory holds {} bytes, {len} requested",
                st.st_size
            )));
        }
        let ptr = map_aligned(map_len, Some(&fd))?;
        let mem = HostMem {
            ptr,
            len,
            map_len,
            thp_len: 0,
            fd: Some(fd),
            owned: true,
        };
        if lock {
            mem.lock()?;
        }
        Ok(mem)
    }

    /// Wraps caller memory, optionally locking it. Locked pages stay locked
    /// until the caller unmaps them: unlocking could release a lock that
    /// another user of the same pages holds.
    ///
    /// # Safety
    /// `[ptr, ptr + len)` must stay mapped while the result exists.
    pub unsafe fn borrowed(ptr: *mut u8, len: usize, lock: bool) -> Result<HostMem> {
        if ptr.is_null() || len == 0 || len > isize::MAX as usize {
            return Err(Error::invalid(
                "host region needs a non-null pointer and an addressable positive length",
            ));
        }
        if !addressable(ptr, len) {
            return Err(Error::invalid("host memory range overflows"));
        }
        let mem = HostMem {
            ptr,
            len,
            map_len: len,
            thp_len: 0,
            fd: None,
            owned: false,
        };
        if lock {
            mem.lock()?;
        }
        Ok(mem)
    }

    /// Faults writable pages in parallel chunks under `mmap_read_lock` (never
    /// taking `mmap_write_lock`).
    pub fn populate_parallel(&self, workers: usize) -> Result<()> {
        if !self.owned {
            return Err(Error::invalid("cannot prefault borrowed host memory"));
        }
        if self.map_len < PREFAULT_THRESHOLD || workers <= 1 {
            return populate_range(self.ptr, self.map_len, self.fd.is_none());
        }
        let n_chunks = self.map_len.div_ceil(PREFAULT_CHUNK);
        let n_threads = workers.min(n_chunks);
        let mem = self;
        let total = self.map_len;
        let next = std::sync::atomic::AtomicUsize::new(0);
        let results = std::thread::scope(|s| {
            let handles: Vec<Result<_>> = (0..n_threads)
                .map(|_| {
                    let next_ref = &next;
                    std::thread::Builder::new()
                        .spawn_scoped(s, move || -> Result<()> {
                            loop {
                                let idx =
                                    next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                let off = idx.saturating_mul(PREFAULT_CHUNK);
                                if off >= total {
                                    return Ok(());
                                }
                                let sz = PREFAULT_CHUNK.min(total - off);
                                populate_range(mem.ptr().wrapping_add(off), sz, mem.fd.is_none())?;
                            }
                        })
                        .map_err(|e| Error::os("spawn host populate worker", e))
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    handle?
                        .join()
                        .unwrap_or_else(|_| Err(Error::Io("host populate thread panicked".into())))
                })
                .collect::<Vec<Result<()>>>()
        });
        for r in results {
            r?;
        }
        Ok(())
    }

    pub fn lock(&self) -> Result<()> {
        lock_range(self.ptr, self.map_len, self.owned)
    }

    pub fn thp_len(&self) -> usize {
        self.thp_len
    }

    pub fn map_len(&self) -> usize {
        self.map_len
    }

    pub fn ptr(&self) -> *mut u8 {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn fd(&self) -> Option<&OwnedFd> {
        self.fd.as_ref()
    }
}

fn addressable(ptr: *mut u8, len: usize) -> bool {
    (ptr as usize).checked_add(len).is_some()
}

fn populate_range(ptr: *mut u8, len: usize, anonymous: bool) -> Result<()> {
    let page = page_size();
    let mut off = 0usize;
    while off < len {
        let sz = PREFAULT_CHUNK.min(len - off);
        // SAFETY: `[ptr + off, ptr + off + sz)` lies within the live mapping.
        let rc = unsafe { libc::madvise(ptr.add(off).cast(), sz, MADV_POPULATE_WRITE) };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            if matches!(err.raw_os_error(), Some(libc::EINVAL | libc::ENOSYS)) {
                // A userspace write to sparse or shared memfd pages can SIGBUS
                // or overwrite a peer's data. Let mlock or registration fault them.
                if !anonymous {
                    return Ok(());
                }
                // Fallback for fresh anonymous mappings on kernels older than Linux 5.14.
                let mut pos = off;
                while pos < off + sz {
                    // SAFETY: fresh anonymous writable mapping; touching first byte of each page.
                    unsafe { std::ptr::write_volatile(ptr.add(pos), 0) };
                    pos = pos.saturating_add(page);
                }
            } else {
                return Err(Error::os(format!("populate host memory ({sz} bytes)"), err));
            }
        }
        off += sz;
    }
    Ok(())
}

fn lock_range(ptr: *mut u8, len: usize, owned: bool) -> Result<()> {
    let page = page_size();
    let start = ptr as usize / page * page;
    let end = round_up(
        (ptr as usize)
            .checked_add(len)
            .ok_or_else(|| Error::invalid("host memory range overflows"))?,
        page,
    )
    .ok_or_else(|| Error::invalid("host memory range overflows"))?;
    let total = end - start;
    let mut off = 0usize;
    while off < total {
        // A borrowed range may already contain locked pages. A failed
        // multi-call lock cannot safely roll back earlier chunks with munlock.
        let sz = if owned {
            MLOCK_CHUNK.min(total - off)
        } else {
            total
        };
        // SAFETY: the range covers mapped pages only.
        if unsafe { libc::mlock((start + off) as *const libc::c_void, sz) } != 0 {
            return Err(Error::last_os(format!(
                "mlock {total} bytes (check RLIMIT_MEMLOCK)"
            )));
        }
        off += sz;
    }
    Ok(())
}

impl Drop for HostMem {
    fn drop(&mut self) {
        if self.owned {
            // SAFETY: this module mapped exactly this range.
            unsafe { libc::munmap(self.ptr.cast(), self.map_len) };
        }
    }
}

/// Maps `len` bytes (anonymous, or `fd` shared) at a THP-aligned address.
fn map_aligned(len: usize, fd: Option<&OwnedFd>) -> Result<*mut u8> {
    let span = len
        .checked_add(THP)
        .filter(|&span| span <= isize::MAX as usize)
        .ok_or_else(|| Error::invalid("host mapping is too large"))?;
    // SAFETY: the reservation is private to this call; MAP_FIXED below only
    // replaces pages of that reservation.
    unsafe {
        let reserve = libc::mmap(
            std::ptr::null_mut(),
            span,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
            -1,
            0,
        );
        if reserve == libc::MAP_FAILED {
            return Err(Error::last_os("reserve address space"));
        }
        let start = reserve as usize;
        let aligned = start.next_multiple_of(THP);
        let (flags, raw) = match fd {
            Some(fd) => (libc::MAP_SHARED | libc::MAP_FIXED, fd.as_raw_fd()),
            None => (
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED,
                -1,
            ),
        };
        let ptr = libc::mmap(
            aligned as *mut libc::c_void,
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            flags,
            raw,
            0,
        );
        if ptr == libc::MAP_FAILED {
            let err = std::io::Error::last_os_error();
            libc::munmap(reserve, span);
            return Err(Error::os("map host memory", err));
        }
        if aligned > start {
            libc::munmap(reserve, aligned - start);
        }
        let tail = aligned + len;
        if start + span > tail {
            libc::munmap(tail as *mut libc::c_void, start + span - tail);
        }
        Ok(ptr.cast())
    }
}

fn mapped_len(len: usize) -> Result<usize> {
    if len == 0 {
        return Err(Error::invalid("host region length must be positive"));
    }
    if len > isize::MAX as usize {
        return Err(Error::invalid(
            "host region length exceeds the addressable range",
        ));
    }
    round_up(len, page_size())
        .filter(|&rounded| rounded <= isize::MAX as usize)
        .ok_or_else(|| Error::invalid("host region length overflows page alignment"))
}

fn round_up(value: usize, alignment: usize) -> Option<usize> {
    let remainder = value % alignment;
    if remainder == 0 {
        Some(value)
    } else {
        value.checked_add(alignment - remainder)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unsealed_memfd_before_mapping() {
        let fd = unsafe { libc::memfd_create(c"unsealed".as_ptr(), libc::MFD_CLOEXEC) };
        assert!(fd >= 0);
        let fd = unsafe { OwnedFd::from_raw_fd(fd) };
        assert!(HostMem::map_fd(fd, 1, false).is_err());
    }

    #[test]
    fn maps_shrink_sealed_memfd() {
        let fd = unsafe {
            libc::memfd_create(
                c"sealed".as_ptr(),
                libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
            )
        };
        assert!(fd >= 0);
        let fd = unsafe { OwnedFd::from_raw_fd(fd) };
        assert_eq!(unsafe { libc::ftruncate(fd.as_raw_fd(), 1) }, 0);
        assert_eq!(
            unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_ADD_SEALS, libc::F_SEAL_SHRINK) },
            0
        );
        let mem = HostMem::map_fd(fd, 1, false).unwrap();
        assert_eq!(mem.len(), 1);
    }

    #[test]
    fn rejects_host_lengths_that_cannot_be_mapped() {
        assert!(mapped_len(0).is_err());
        assert!(mapped_len(usize::MAX).is_err());
        assert!(round_up(usize::MAX, page_size()).is_none());
    }

    #[test]
    fn thp_budget_detects_defrag_mode_and_respects_buddy_headroom() {
        assert!(defrag_may_stall(
            "always defer defer+madvise [madvise] never\n"
        ));
        assert!(defrag_may_stall(
            "[always] defer defer+madvise madvise never\n"
        ));
        assert!(!defrag_may_stall(
            "always [defer] defer+madvise madvise never\n"
        ));
        assert!(!defrag_may_stall(
            "always defer defer+madvise madvise [never]\n"
        ));

        // Node 0: 100 GiB of order-9 (2 MiB) -> 16 GiB headroom -> 84 GiB usable.
        // Node 1: 0 order-9 -> 0 usable.
        let sample = "\
Node 0, zone      DMA      3 1 2 0 0 0 0 0 1 1 2
Node 0, zone   Normal 100 100 100 100 100 100 100 100 100 51200 0
Node 1, zone   Normal 100 100 100 100 100 100 100 100 100 0 0
";
        let mut budget = ThpBudget::from_buddyinfo(sample, 4096);
        assert_eq!(budget.take(None, 64 << 30), 0);
        assert_eq!(budget.take(Some(1), 64 << 30), 0);
        assert_eq!(budget.take(Some(0), 60 << 30), 60 << 30);
        assert_eq!(budget.take(Some(0), 60 << 30), 24 << 30);
        assert_eq!(budget.take(Some(0), 60 << 30), 0);
    }

    #[test]
    fn unbound_first_touch_reserves_headroom_on_each_possible_node() {
        let mut budget = ThpBudget::Bounded {
            per_node: BTreeMap::from([(0, 4 << 30), (1, 12 << 30)]),
        };
        assert_eq!(budget.take(None, 6 << 30), 4 << 30);
        assert_eq!(budget.take(Some(1), 12 << 30), 8 << 30);
        assert_eq!(budget.take(Some(0), 1 << 30), 0);
    }

    #[test]
    fn rejects_wrapping_borrowed_range_before_locking() {
        assert!(!addressable(usize::MAX as *mut u8, 2));
        let mut data = [42u8; 16];
        // SAFETY: the buffer outlives the borrowed wrapper.
        let mem = unsafe { HostMem::borrowed(data.as_mut_ptr(), data.len(), false) }.unwrap();
        assert!(mem.populate_parallel(1).is_err());
        drop(mem);
        assert_eq!(data, [42; 16]);
    }

    #[test]
    fn reserve_and_populate_parallel_works() {
        let mut thp = ThpBudget::Bounded {
            per_node: BTreeMap::new(),
        };
        let mem = HostMem::reserve(4 << 20, None, false, "test", &mut thp).unwrap();
        assert_eq!(mem.thp_len(), 0);
        mem.populate_parallel(2).unwrap();
    }
}
