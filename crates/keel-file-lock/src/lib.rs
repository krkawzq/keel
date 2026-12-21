//! Exclusive locks scoped to one open file description. Closing a different
//! descriptor for the same inode must never release a live writer's lock.
use std::{fs::File, io, os::fd::AsRawFd};

/// Lock the whole file, including future extensions. The caller must open it
/// for writing and keep it open until all protected work is finished.
/// Returns false on contention. Unsupported lock operations are errors.
pub fn try_exclusive(file: &File) -> io::Result<bool> {
    // SAFETY: a zeroed flock is a valid whole-file range starting at SEEK_SET.
    // The file stays open and the initialized structure lives through fcntl.
    let mut range: libc::flock = unsafe { std::mem::zeroed() };
    range.l_type = libc::F_WRLCK as _;
    range.l_whence = libc::SEEK_SET as _;
    // SAFETY: F_OFD_SETLK takes a pointer to the flock defined above.
    if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_OFD_SETLK, &mut range) } == 0 {
        return Ok(true);
    }
    let error = io::Error::last_os_error();
    match error.raw_os_error() {
        Some(libc::EAGAIN | libc::EACCES) => Ok(false),
        _ => Err(error),
    }
}
