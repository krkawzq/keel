use std::future::poll_fn;
use std::io;
use std::mem::{MaybeUninit, size_of};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::ptr;
use std::task::{Context, Poll, ready};

use libc::c_int;

use crate::{AsyncFd, Interest, Ready, sys};

/// A signalfd receiver bound to the runtime loop that created it.
pub struct Signals {
    // Deregister before closing the descriptor.
    registration: AsyncFd,
    fd: OwnedFd,
}

/// Registers a signalfd on the current runtime loop.
///
/// Block these signals before creating any threads, using [`crate::block_signals`]
/// or [`crate::Builder::block_signals`]. This checks the calling thread's mask.
pub fn signals(signals: &[c_int]) -> io::Result<Signals> {
    Signals::register(open(signals)?)
}

impl Signals {
    pub(crate) fn register(fd: OwnedFd) -> io::Result<Self> {
        let registration = AsyncFd::new(fd.as_raw_fd(), Interest::READABLE)?;
        Ok(Self { registration, fd })
    }

    /// Waits for one signal. `None` indicates that the receiver could not read
    /// from its registration.
    pub async fn recv(&mut self) -> Option<c_int> {
        poll_fn(|cx| self.poll_recv(cx)).await
    }

    /// Polls for one signal on the owning loop.
    pub fn poll_recv(&mut self, cx: &mut Context<'_>) -> Poll<Option<c_int>> {
        self.poll_signal(cx).map(Result::ok)
    }

    pub(crate) fn poll_signal(&mut self, cx: &mut Context<'_>) -> Poll<io::Result<c_int>> {
        loop {
            let mut guard = ready!(self.registration.poll_read_ready(cx))?;
            let mut info = MaybeUninit::<libc::signalfd_siginfo>::uninit();
            let size = size_of::<libc::signalfd_siginfo>();
            // SAFETY: info provides writable storage for one signalfd record.
            let count = unsafe { libc::read(self.fd.as_raw_fd(), info.as_mut_ptr().cast(), size) };
            if count == size as isize {
                // SAFETY: a complete record was read into info.
                return Poll::Ready(Ok(unsafe { info.assume_init() }.ssi_signo as c_int));
            }
            if count >= 0 {
                return Poll::Ready(Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "incomplete signalfd record",
                )));
            }
            let err = io::Error::last_os_error();
            let terminal = !(guard.ready() & (Ready::ERROR | Ready::HUP)).is_empty();
            match err.kind() {
                io::ErrorKind::Interrupted => continue,
                io::ErrorKind::WouldBlock if !terminal => {
                    guard.clear_ready();
                    // Poll again to register the waker after rearming the fd.
                }
                _ => return Poll::Ready(Err(err)),
            }
        }
    }
}

pub(crate) fn open(signals: &[c_int]) -> io::Result<OwnedFd> {
    let set = sys::signal_set(signals)?;
    ensure_blocked(signals)?;
    // SAFETY: set is initialized and -1 requests a new descriptor.
    let fd = unsafe { libc::signalfd(-1, &set, libc::SFD_NONBLOCK | libc::SFD_CLOEXEC) };
    if fd == -1 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: signalfd returned a new descriptor owned by this function.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

pub(crate) fn ensure_blocked(signals: &[c_int]) -> io::Result<()> {
    let mut mask = MaybeUninit::<libc::sigset_t>::uninit();
    // SAFETY: a null set queries the current mask into writable storage.
    let rc = unsafe { libc::pthread_sigmask(libc::SIG_BLOCK, ptr::null(), mask.as_mut_ptr()) };
    if rc != 0 {
        return Err(io::Error::from_raw_os_error(rc));
    }
    // SAFETY: pthread_sigmask initialized the mask on success.
    let mask = unsafe { mask.assume_init() };
    for &signal in signals {
        // SAFETY: mask is an initialized signal set.
        match unsafe { libc::sigismember(&mask, signal) } {
            1 => (),
            0 => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("signal {signal} must be blocked on this thread before using signalfd"),
                ));
            }
            _ => return Err(io::Error::last_os_error()),
        }
    }
    Ok(())
}
