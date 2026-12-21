use std::io;
use std::mem::MaybeUninit;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::time::{Duration, Instant};

macro_rules! syscall {
    ($call:ident, $fd:expr, $syscall:expr) => {{
        #[cfg(test)]
        let result = crate::fault::invoke(crate::fault::Call::$call, $fd, || $syscall);
        #[cfg(not(test))]
        let result = $syscall;
        result
    }};
}

fn status(result: libc::c_int) -> io::Result<()> {
    if result == -1 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

fn owned(fd: RawFd) -> io::Result<OwnedFd> {
    status(fd)?;
    // SAFETY: a successful creation syscall returned a new descriptor.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

pub(crate) struct Epoll(OwnedFd);

impl Epoll {
    pub(crate) fn new() -> io::Result<Self> {
        // SAFETY: no pointers are passed.
        owned(unsafe { libc::epoll_create1(libc::EPOLL_CLOEXEC) }).map(Self)
    }

    pub(crate) fn update(
        &self,
        op: libc::c_int,
        fd: RawFd,
        token: u64,
        events: u32,
    ) -> io::Result<()> {
        let mut event = libc::epoll_event { events, u64: token };
        // SAFETY: event is initialized and lives through the call.
        status(syscall!(EpollCtl, fd, unsafe {
            libc::epoll_ctl(self.0.as_raw_fd(), op, fd, &mut event)
        }))
    }

    pub(crate) fn wait(
        &self,
        events: &mut [libc::epoll_event],
        timeout: libc::c_int,
    ) -> io::Result<usize> {
        #[cfg(test)]
        if timeout != 0 {
            crate::fault::before_epoll_sleep(self.0.as_raw_fd());
        }
        // SAFETY: epoll writes at most events.len() entries.
        let result = syscall!(EpollWait, self.0.as_raw_fd(), unsafe {
            libc::epoll_wait(
                self.0.as_raw_fd(),
                events.as_mut_ptr(),
                events.len() as libc::c_int,
                timeout,
            )
        });
        if result >= 0 {
            return Ok(result as usize);
        }
        let error = io::Error::last_os_error();
        if error.kind() == io::ErrorKind::Interrupted {
            Ok(0)
        } else {
            Err(error)
        }
    }
}

pub(crate) fn eventfd() -> io::Result<OwnedFd> {
    // SAFETY: no pointers are passed.
    owned(unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) })
}

pub(crate) fn write_event(fd: &OwnedFd) -> io::Result<bool> {
    let value = 1_u64;
    loop {
        // SAFETY: the buffer is an initialized eventfd counter value.
        let result = syscall!(WriteEvent, fd.as_raw_fd(), unsafe {
            libc::write(fd.as_raw_fd(), (&raw const value).cast(), size_of::<u64>())
        });
        if result >= 0 {
            return Ok(true);
        }
        let error = io::Error::last_os_error();
        match error.kind() {
            io::ErrorKind::Interrupted => continue,
            io::ErrorKind::WouldBlock => return Ok(false),
            _ => return Err(error),
        }
    }
}

pub(crate) fn drain_event(fd: &OwnedFd) -> io::Result<()> {
    loop {
        let mut value = 0_u64;
        // SAFETY: the buffer is the size required by eventfd.
        let result = syscall!(Drain, fd.as_raw_fd(), unsafe {
            libc::read(fd.as_raw_fd(), (&raw mut value).cast(), size_of::<u64>())
        });
        if result >= 0 {
            return Ok(());
        }
        let error = io::Error::last_os_error();
        match error.kind() {
            io::ErrorKind::Interrupted => continue,
            io::ErrorKind::WouldBlock => return Ok(()),
            _ => return Err(error),
        }
    }
}

pub(crate) struct TimerFd {
    pub(crate) fd: OwnedFd,
    instant: Instant,
    monotonic: Duration,
}

impl TimerFd {
    pub(crate) fn new() -> io::Result<Self> {
        let instant = Instant::now();
        let mut tp = MaybeUninit::<libc::timespec>::uninit();
        // SAFETY: clock_gettime initializes the provided timespec on success.
        let tp = unsafe {
            status(libc::clock_gettime(libc::CLOCK_MONOTONIC, tp.as_mut_ptr()))?;
            tp.assume_init()
        };
        // SAFETY: no pointers are passed.
        let fd = owned(unsafe {
            libc::timerfd_create(
                libc::CLOCK_MONOTONIC,
                libc::TFD_NONBLOCK | libc::TFD_CLOEXEC,
            )
        })?;
        Ok(Self {
            fd,
            instant,
            monotonic: Duration::new(tp.tv_sec as u64, tp.tv_nsec as u32),
        })
    }

    pub(crate) fn set(&self, deadline: Option<Instant>) -> io::Result<()> {
        let mut tp = Duration::ZERO;
        if let Some(at) = deadline {
            tp = if at >= self.instant {
                self.monotonic
                    .saturating_add(at.duration_since(self.instant))
            } else {
                self.monotonic
                    .saturating_sub(self.instant.duration_since(at))
            };
            // Zero disarms the timer, including when using an absolute time.
            tp = tp.max(Duration::from_nanos(1));
        }
        let spec = libc::itimerspec {
            it_interval: libc::timespec {
                tv_sec: 0,
                tv_nsec: 0,
            },
            it_value: libc::timespec {
                tv_sec: tp.as_secs() as libc::time_t,
                tv_nsec: tp.subsec_nanos().into(),
            },
        };
        // SAFETY: spec is initialized; the previous value is not requested.
        status(syscall!(TimerSet, self.fd.as_raw_fd(), unsafe {
            libc::timerfd_settime(
                self.fd.as_raw_fd(),
                libc::TFD_TIMER_ABSTIME,
                &spec,
                std::ptr::null_mut(),
            )
        }))
    }
}

pub(crate) struct TimerSlack(libc::c_ulong);

impl TimerSlack {
    pub(crate) fn set() -> Self {
        // SAFETY: these prctl operations take integer arguments only.
        unsafe {
            let previous = libc::prctl(libc::PR_GET_TIMERSLACK, 0, 0, 0, 0);
            let _ = libc::prctl(libc::PR_SET_TIMERSLACK, 1 as libc::c_ulong, 0, 0, 0);
            Self(previous.max(0) as libc::c_ulong)
        }
    }
}

impl Drop for TimerSlack {
    fn drop(&mut self) {
        // SAFETY: PR_SET_TIMERSLACK takes an integer argument.
        unsafe { libc::prctl(libc::PR_SET_TIMERSLACK, self.0, 0, 0, 0) };
    }
}

pub fn block_signals(signals: &[libc::c_int]) -> io::Result<()> {
    let set = signal_set(signals)?;
    // SAFETY: set is initialized and no old mask is requested.
    let rc = unsafe { libc::pthread_sigmask(libc::SIG_BLOCK, &set, std::ptr::null_mut()) };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::from_raw_os_error(rc))
    }
}

pub(crate) fn signal_set(signals: &[libc::c_int]) -> io::Result<libc::sigset_t> {
    let mut set = MaybeUninit::<libc::sigset_t>::uninit();
    // SAFETY: sigemptyset initializes the set on success.
    let mut set = unsafe {
        status(libc::sigemptyset(set.as_mut_ptr()))?;
        set.assume_init()
    };
    for &signal in signals {
        // SAFETY: set is a valid, initialized mask.
        status(unsafe { libc::sigaddset(&mut set, signal) })?;
    }
    Ok(set)
}
