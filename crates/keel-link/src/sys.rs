use std::io;
use std::mem::{MaybeUninit, size_of};
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd, RawFd};
use std::time::{Duration, Instant};

pub(crate) fn check(n: libc::c_int) -> io::Result<libc::c_int> {
    if n < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(n)
    }
}

pub(crate) fn monotonic_ns() -> u64 {
    let mut ts = MaybeUninit::<libc::timespec>::uninit();
    // SAFETY: CLOCK_MONOTONIC is supported on Linux and ts is writable.
    assert_eq!(
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, ts.as_mut_ptr()) },
        0
    );
    let ts = unsafe { ts.assume_init() };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

pub(crate) fn random_u64() -> io::Result<u64> {
    let mut bytes = [0; size_of::<u64>()];
    let mut used = 0;
    while used < bytes.len() {
        let rest = &mut bytes[used..];
        // SAFETY: the buffer is writable for the given length.
        let n = unsafe { libc::getrandom(rest.as_mut_ptr().cast(), rest.len(), 0) };
        if n > 0 {
            used += n as usize;
        } else {
            let err = io::Error::last_os_error();
            if err.kind() != io::ErrorKind::Interrupted {
                return Err(err);
            }
        }
    }
    Ok(u64::from_ne_bytes(bytes))
}

fn timespec(duration: Duration) -> libc::timespec {
    libc::timespec {
        tv_sec: duration.as_secs().min(libc::time_t::MAX as u64) as libc::time_t,
        tv_nsec: duration.subsec_nanos().into(),
    }
}

pub(crate) fn wait_readable(fd: BorrowedFd<'_>, until: Option<Instant>) -> io::Result<bool> {
    let mut pollfd = libc::pollfd {
        fd: fd.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    loop {
        let remaining = until.map(|at| timespec(at.saturating_duration_since(Instant::now())));
        // SAFETY: pollfd is live and the optional timeout is initialized.
        let n = check(unsafe {
            libc::ppoll(
                &mut pollfd,
                1,
                remaining
                    .as_ref()
                    .map_or(std::ptr::null(), std::ptr::from_ref),
                std::ptr::null(),
            )
        });
        match n {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            other => return other.map(|n| n != 0),
        }
    }
}

#[derive(Debug)]
pub(crate) struct Epoll {
    fd: OwnedFd,
    #[cfg(feature = "runtime")]
    pub(crate) registrations: Option<std::sync::Arc<crate::runtime::Registrations>>,
}

impl Epoll {
    pub(crate) fn new() -> io::Result<Self> {
        // SAFETY: successful creation gives this object unique ownership.
        let fd = check(unsafe { libc::epoll_create1(libc::EPOLL_CLOEXEC) })?;
        Ok(Self {
            fd: unsafe { OwnedFd::from_raw_fd(fd) },
            #[cfg(feature = "runtime")]
            registrations: None,
        })
    }

    pub(crate) fn add(&self, fd: RawFd, key: u64, flags: u32) -> io::Result<()> {
        #[cfg(feature = "runtime")]
        let observed = self
            .registrations
            .as_ref()
            .map(|_| {
                let copy = check(unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) })?;
                // SAFETY: fcntl returned a new descriptor with unique ownership.
                Ok::<OwnedFd, io::Error>(unsafe { OwnedFd::from_raw_fd(copy) })
            })
            .transpose()?;
        self.ctl(libc::EPOLL_CTL_ADD, fd, key, flags)?;
        #[cfg(feature = "runtime")]
        if let (Some(registrations), Some(copy)) = (&self.registrations, observed) {
            registrations.add(fd, key, copy, flags);
        }
        Ok(())
    }

    pub(crate) fn modify(&self, fd: RawFd, key: u64, flags: u32) -> io::Result<()> {
        self.ctl(libc::EPOLL_CTL_MOD, fd, key, flags)?;
        #[cfg(feature = "runtime")]
        if let Some(registrations) = &self.registrations {
            registrations.modify(fd, flags);
        }
        Ok(())
    }

    pub(crate) fn delete(&self, fd: RawFd) {
        let _ = self.ctl(libc::EPOLL_CTL_DEL, fd, 0, 0);
        #[cfg(feature = "runtime")]
        if let Some(registrations) = &self.registrations {
            registrations.remove(fd);
        }
    }

    fn ctl(&self, op: libc::c_int, fd: RawFd, key: u64, flags: u32) -> io::Result<()> {
        let mut event = libc::epoll_event {
            events: flags,
            u64: key,
        };
        // SAFETY: event is valid for the duration of this call.
        check(unsafe { libc::epoll_ctl(self.fd.as_raw_fd(), op, fd, &mut event) }).map(drop)
    }

    pub(crate) fn fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }

    pub(crate) fn wait_once(
        &self,
        events: &mut [libc::epoll_event],
        timeout: Option<Duration>,
    ) -> io::Result<usize> {
        if let Some(timeout) = timeout.filter(|d| !d.is_zero()) {
            // The raw syscall uses a time64 pair on both 32- and 64-bit Linux.
            let ts = [
                timeout.as_secs().min(i64::MAX as u64) as i64,
                i64::from(timeout.subsec_nanos()),
            ];
            // SAFETY: both pointers refer to initialized live buffers of the stated size.
            let n = unsafe {
                libc::syscall(
                    libc::SYS_epoll_pwait2,
                    self.fd.as_raw_fd(),
                    events.as_mut_ptr(),
                    events.len() as libc::c_int,
                    ts.as_ptr(),
                    std::ptr::null::<libc::sigset_t>(),
                    0usize,
                )
            };
            if n >= 0 {
                return Ok(n as usize);
            }
            let err = io::Error::last_os_error();
            if err.raw_os_error() != Some(libc::ENOSYS) {
                return Err(err);
            }
        }
        let ms = timeout.map_or(-1, |d| {
            d.as_millis().min(libc::c_int::MAX as u128) as libc::c_int
        });
        // SAFETY: events has writable space for maxevents records.
        check(unsafe {
            libc::epoll_wait(
                self.fd.as_raw_fd(),
                events.as_mut_ptr(),
                events.len() as i32,
                ms,
            )
        })
        .map(|n| n as usize)
    }

    pub(crate) fn wait(
        &self,
        events: &mut [libc::epoll_event],
        timeout: Option<Duration>,
    ) -> io::Result<usize> {
        let start = Instant::now();
        loop {
            let ms = timeout.map_or(-1, |limit| {
                limit
                    .saturating_sub(start.elapsed())
                    .as_nanos()
                    .div_ceil(1_000_000)
                    .min(libc::c_int::MAX as u128) as libc::c_int
            });
            // SAFETY: events has writable space for maxevents records.
            match check(unsafe {
                libc::epoll_wait(
                    self.fd.as_raw_fd(),
                    events.as_mut_ptr(),
                    events.len() as i32,
                    ms,
                )
            }) {
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {
                    if timeout.is_some_and(|limit| start.elapsed() >= limit) {
                        return Ok(0);
                    }
                }
                other => return other.map(|n| n as usize),
            }
        }
    }
}

#[derive(Debug)]
pub(crate) struct CounterFd {
    fd: OwnedFd,
    coalesce: bool,
    pending: std::sync::atomic::AtomicBool,
}

impl CounterFd {
    pub(crate) fn event() -> io::Result<Self> {
        Self::open_event(false)
    }

    pub(crate) fn coalesced_event() -> io::Result<Self> {
        Self::open_event(true)
    }

    fn open_event(coalesce: bool) -> io::Result<Self> {
        // SAFETY: successful creation gives this object unique ownership.
        let fd = check(unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) })?;
        Ok(Self {
            fd: unsafe { OwnedFd::from_raw_fd(fd) },
            coalesce,
            pending: std::sync::atomic::AtomicBool::new(false),
        })
    }

    pub(crate) fn timer() -> io::Result<Self> {
        // SAFETY: successful creation gives this object unique ownership.
        let fd = check(unsafe {
            libc::timerfd_create(
                libc::CLOCK_MONOTONIC,
                libc::TFD_NONBLOCK | libc::TFD_CLOEXEC,
            )
        })?;
        Ok(Self {
            fd: unsafe { OwnedFd::from_raw_fd(fd) },
            coalesce: false,
            pending: std::sync::atomic::AtomicBool::new(false),
        })
    }

    pub(crate) fn fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }

    pub(crate) fn notify(&self) {
        if self.coalesce
            && self
                .pending
                .swap(true, std::sync::atomic::Ordering::Release)
        {
            return;
        }
        let one = 1u64.to_ne_bytes();
        loop {
            // SAFETY: eventfd takes an eight-byte value.
            let n = unsafe { libc::write(self.fd.as_raw_fd(), one.as_ptr().cast(), one.len()) };
            if n >= 0 || io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
                return;
            }
        }
    }

    pub(crate) fn drain(&self) {
        let mut value = [0u8; 8];
        loop {
            // SAFETY: eventfd and timerfd return an eight-byte value.
            let n =
                unsafe { libc::read(self.fd.as_raw_fd(), value.as_mut_ptr().cast(), value.len()) };
            if n >= 0 || io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
                break;
            }
        }
        if self.coalesce {
            // The single driver inspects all work *after* this exchange.
            // Acquire the release sequence of publishers folded into this
            // drain, including those racing read(). Later publishers see
            // false and write a new event, which this read cannot consume.
            self.pending
                .swap(false, std::sync::atomic::Ordering::Acquire);
        }
    }

    pub(crate) fn set_timer(&self, at_ns: Option<u64>) {
        let spec = libc::itimerspec {
            it_interval: timespec(Duration::ZERO),
            it_value: timespec(Duration::from_nanos(at_ns.map_or(0, |at| at.max(1)))),
        };
        // SAFETY: this is a timerfd with a valid absolute monotonic deadline.
        unsafe {
            libc::timerfd_settime(
                self.fd.as_raw_fd(),
                libc::TFD_TIMER_ABSTIME,
                &spec,
                std::ptr::null_mut(),
            );
        }
    }
}

#[cfg(test)]
#[test]
fn coalesced_wake_publishes_all_producers_before_sleep() {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    let wake = CounterFd::coalesced_event().unwrap();
    let published = [const { AtomicUsize::new(0) }; 4];
    let consumed = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for counter in &published {
            scope.spawn(|| {
                for n in 1..=1024 {
                    while consumed.load(Relaxed) + 1 < n {
                        std::thread::yield_now();
                    }
                    counter.store(n, Relaxed);
                    wake.notify();
                }
            });
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        while consumed.load(Relaxed) < 1024 {
            if !wait_readable(wake.fd(), Some(deadline)).unwrap() {
                consumed.store(1024, Relaxed);
                panic!("work stranded without an event");
            }
            wake.drain();
            consumed.store(
                published.iter().map(|p| p.load(Relaxed)).min().unwrap(),
                Relaxed,
            );
        }
    });
}
