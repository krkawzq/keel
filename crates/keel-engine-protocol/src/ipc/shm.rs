use std::ffi::{CStr, c_void};
use std::io;
use std::mem::size_of;
use std::os::fd::{AsRawFd, BorrowedFd, FromRawFd, OwnedFd};
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::schema_constants::{MAX_RING_CAPACITY, MIN_RING_CAPACITY, PROTOCOL_VERSION, SHM_MAGIC};

const SEALS: libc::c_int = libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_SEAL;

fn new_fd(fd: libc::c_int) -> io::Result<OwnedFd> {
    if fd < 0 {
        Err(io::Error::last_os_error())
    } else {
        // SAFETY: successful fd-creating syscall returned an owned descriptor.
        Ok(unsafe { OwnedFd::from_raw_fd(fd) })
    }
}

pub(crate) fn verify_sealed_memfd(fd: &OwnedFd, min_len: u64, exact: bool) -> io::Result<()> {
    // SAFETY: fd is open; F_GET_SEALS takes no extra arguments.
    let seals = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_GET_SEALS) };
    if seals < 0 || (seals & libc::F_SEAL_SHRINK) == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "shared memory descriptor lacks F_SEAL_SHRINK",
        ));
    }
    let stat = unsafe {
        let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
        if libc::fstat(fd.as_raw_fd(), st.as_mut_ptr()) != 0 {
            return Err(io::Error::last_os_error());
        }
        st.assume_init()
    };
    if (stat.st_mode & libc::S_IFMT) != libc::S_IFREG
        || u64::try_from(stat.st_size)
            .ok()
            .is_none_or(|sz| sz < min_len || (exact && sz != min_len))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "shared memory descriptor size mismatch",
        ));
    }
    Ok(())
}

pub struct Mapping {
    ptr: NonNull<u8>,
    len: usize,
}

// SAFETY: Mapping holds a stable mmap address range; synchronization is provided
// by atomic headers in SHM rings or external KV slot leases.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}

impl Mapping {
    pub fn create(name: &CStr, len: usize) -> io::Result<(Self, OwnedFd)> {
        if len == 0 || len > isize::MAX as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid shared memory mapping length",
            ));
        }
        // SAFETY: name is a valid NUL-terminated C string.
        let fd = new_fd(unsafe {
            libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING)
        })?;
        // SAFETY: fd is owned and valid.
        if unsafe { libc::ftruncate(fd.as_raw_fd(), len as libc::off_t) } != 0
            || unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_ADD_SEALS, SEALS) } != 0
        {
            return Err(io::Error::last_os_error());
        }
        Ok((Self::map(&fd, len, true)?, fd))
    }

    pub fn map(fd: &OwnedFd, len: usize, exact: bool) -> io::Result<Self> {
        Self::map_with_prot(fd, len, exact, libc::PROT_READ | libc::PROT_WRITE)
    }

    pub fn map_readonly(fd: &OwnedFd, len: usize, exact: bool) -> io::Result<Self> {
        Self::map_with_prot(fd, len, exact, libc::PROT_READ)
    }

    fn map_with_prot(fd: &OwnedFd, len: usize, exact: bool, prot: libc::c_int) -> io::Result<Self> {
        if len == 0 || len > isize::MAX as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid shared memory mapping length",
            ));
        }
        verify_sealed_memfd(fd, len as u64, exact)?;
        // SAFETY: extent is verified and sealed against shrinking.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                prot,
                libc::MAP_SHARED,
                fd.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let Some(ptr) = NonNull::new(ptr.cast()) else {
            // SAFETY: mmap returned a valid mapping of `len` bytes.
            unsafe { libc::munmap(ptr, len) };
            return Err(io::Error::other("mmap returned null"));
        };
        Ok(Self { ptr, len })
    }

    pub fn ptr(&self) -> NonNull<u8> {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: Mapping exclusively owns this mmap extent.
        unsafe { libc::munmap(self.ptr.as_ptr().cast::<c_void>(), self.len) };
    }
}

/// Non-blocking `eventfd` wakeup primitive shared across Master and Engine processes.
#[derive(Clone)]
pub struct Signal(Arc<OwnedFd>);

impl Signal {
    pub fn new() -> io::Result<Self> {
        // SAFETY: plain eventfd syscall.
        new_fd(unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) })
            .map(Self::from_fd)
    }

    pub fn from_fd(fd: OwnedFd) -> Self {
        Self(Arc::new(fd))
    }

    pub fn fd(&self) -> &OwnedFd {
        &self.0
    }

    pub fn as_fd(&self) -> BorrowedFd<'_> {
        self.0.as_fd()
    }

    pub fn notify(&self) {
        let value = 1u64;
        loop {
            // SAFETY: writing 8 bytes to a live eventfd.
            let n = unsafe { libc::write(self.0.as_raw_fd(), (&raw const value).cast(), 8) };
            if n >= 0 || io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
                return;
            }
        }
    }

    pub fn drain(&self) -> u64 {
        let mut value = 0u64;
        loop {
            // SAFETY: reading 8 bytes from a live eventfd.
            let n = unsafe { libc::read(self.0.as_raw_fd(), (&raw mut value).cast(), 8) };
            if n >= 0 {
                return value;
            }
            if io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
                return 0;
            }
        }
    }
}

use std::os::fd::AsFd;

/// 64-byte cache-line-aligned atomic counter matching `keel_ring_ctl_t` in C.
#[repr(C, align(64))]
pub(crate) struct PaddedAtomicU64 {
    val: AtomicU64,
    _pad: [u8; 56],
}

impl std::ops::Deref for PaddedAtomicU64 {
    type Target = AtomicU64;
    fn deref(&self) -> &Self::Target {
        &self.val
    }
}

/// One directional SPSC ring control block matching `keel_ring_ctl_t`.
#[repr(C)]
pub(crate) struct RingCtl {
    pub(crate) head: PaddedAtomicU64,
    pub(crate) tail: PaddedAtomicU64,
    pub(crate) data_wait: PaddedAtomicU64,
    pub(crate) space_wait: PaddedAtomicU64,
}

/// Shared memory header matching `keel_shm_hdr_t`.
#[repr(C)]
pub(crate) struct ShmHeader {
    pub(crate) magic: u64,
    pub(crate) version: u32,
    pub(crate) reserved: u32,
    pub(crate) cmd_offset: u64,
    pub(crate) cmd_capacity: u64,
    pub(crate) evt_offset: u64,
    pub(crate) evt_capacity: u64,
    pub(crate) _pad: [u8; 16],
    pub(crate) cmd: RingCtl,
    pub(crate) evt: RingCtl,
}

const _: () = assert!(size_of::<RingCtl>() == 256);
const _: () = assert!(size_of::<ShmHeader>() == 64 + 512);

pub(crate) struct SharedRings {
    map: Mapping,
    cmd_offset: usize,
    cmd_capacity: usize,
    evt_offset: usize,
    evt_capacity: usize,
}

impl SharedRings {
    pub(crate) fn create(
        cmd_capacity: usize,
        evt_capacity: usize,
    ) -> io::Result<(Arc<Self>, OwnedFd)> {
        validate_ring_capacity(cmd_capacity)?;
        validate_ring_capacity(evt_capacity)?;
        let cmd_offset = size_of::<ShmHeader>().next_multiple_of(64);
        let evt_offset = cmd_offset
            .checked_add(cmd_capacity)
            .and_then(|v| v.checked_next_multiple_of(64))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "ring layout overflow"))?;
        let total = evt_offset
            .checked_add(evt_capacity)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "ring total overflow"))?;
        let (map, fd) = Mapping::create(c"keel-engine-rings", total)?;
        // SAFETY: freshly created zero-initialized mapping is aligned and sized for ShmHeader.
        unsafe {
            let hdr = map.ptr().as_ptr().cast::<ShmHeader>();
            (*hdr).magic = SHM_MAGIC;
            (*hdr).version = PROTOCOL_VERSION;
            (*hdr).reserved = 0;
            (*hdr).cmd_offset = cmd_offset as u64;
            (*hdr).cmd_capacity = cmd_capacity as u64;
            (*hdr).evt_offset = evt_offset as u64;
            (*hdr).evt_capacity = evt_capacity as u64;
            // Either endpoint may enter epoll immediately after AttachRing.
            (*hdr).cmd.data_wait.val.store(1, Ordering::Relaxed);
            (*hdr).evt.data_wait.val.store(1, Ordering::Relaxed);
        }
        std::sync::atomic::fence(Ordering::Release);
        Ok((
            Arc::new(Self {
                map,
                cmd_offset,
                cmd_capacity,
                evt_offset,
                evt_capacity,
            }),
            fd,
        ))
    }

    pub(crate) fn attach(
        fd: OwnedFd,
        expected_cmd_cap: u64,
        expected_evt_cap: u64,
    ) -> io::Result<Arc<Self>> {
        let cmd_capacity = usize::try_from(expected_cmd_cap)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "cmd capacity overflow"))?;
        let evt_capacity = usize::try_from(expected_evt_cap)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "evt capacity overflow"))?;
        validate_ring_capacity(cmd_capacity)?;
        validate_ring_capacity(evt_capacity)?;
        let cmd_offset = size_of::<ShmHeader>().next_multiple_of(64);
        let evt_offset = cmd_offset
            .checked_add(cmd_capacity)
            .and_then(|v| v.checked_next_multiple_of(64))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "ring layout overflow"))?;
        let total = evt_offset
            .checked_add(evt_capacity)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "ring total overflow"))?;
        let map = Mapping::map(&fd, total, true)?;
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: mapping is verified to cover ShmHeader and sealed against shrink.
        let hdr = unsafe { &*map.ptr().as_ptr().cast::<ShmHeader>() };
        if hdr.magic != SHM_MAGIC
            || hdr.version != PROTOCOL_VERSION
            || hdr.cmd_offset != cmd_offset as u64
            || hdr.cmd_capacity != expected_cmd_cap
            || hdr.evt_offset != evt_offset as u64
            || hdr.evt_capacity != expected_evt_cap
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid shared ring header",
            ));
        }
        Ok(Arc::new(Self {
            map,
            cmd_offset,
            cmd_capacity,
            evt_offset,
            evt_capacity,
        }))
    }

    pub(crate) fn capacity(&self, commands: bool) -> usize {
        if commands {
            self.cmd_capacity
        } else {
            self.evt_capacity
        }
    }

    pub(crate) fn ctl(&self, commands: bool) -> &RingCtl {
        // SAFETY: mapping covers ShmHeader for the lifetime of Self.
        let hdr = unsafe { &*self.map.ptr().as_ptr().cast::<ShmHeader>() };
        if commands { &hdr.cmd } else { &hdr.evt }
    }

    pub(crate) fn word(&self, commands: bool, offset: usize) -> &AtomicU64 {
        let (base, cap) = if commands {
            (self.cmd_offset, self.cmd_capacity)
        } else {
            (self.evt_offset, self.evt_capacity)
        };
        debug_assert!(offset.is_multiple_of(8) && offset + 8 <= cap);
        // SAFETY: offset is 8-byte aligned and strictly within the ring region.
        unsafe {
            &*self
                .map
                .ptr()
                .as_ptr()
                .add(base + offset)
                .cast::<AtomicU64>()
        }
    }
}

fn validate_ring_capacity(cap: usize) -> io::Result<()> {
    if !(MIN_RING_CAPACITY..=MAX_RING_CAPACITY).contains(&cap) || !cap.is_multiple_of(8) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "ring capacity {cap} must be 8-byte aligned in [{MIN_RING_CAPACITY}, {MAX_RING_CAPACITY}]"
            ),
        ));
    }
    Ok(())
}
