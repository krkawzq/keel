use std::future::poll_fn;
use std::io;
use std::os::fd::{AsRawFd, RawFd};
use std::rc::{Rc, Weak};
use std::task::{Context, Poll};

use crate::event_loop::{Direction, LoopState, closed};
use crate::{FdKey, Interest, Local, Ready};

/// A level-triggered registration. The caller keeps the descriptor open until
/// this object is dropped. Each direction keeps the most recent waiting waker.
pub struct AsyncFd {
    fd: RawFd,
    key: FdKey,
    owner: Weak<LoopState>,
}

impl AsyncFd {
    pub fn new(fd: RawFd, interest: Interest) -> io::Result<Self> {
        let local = Local::with_current(|local| local.0.clone()).ok_or_else(wrong_loop)?;
        if local.shared.is_closed() {
            return Err(closed());
        }
        let key = Local(local.clone()).register_async_fd(fd, interest)?;
        Ok(Self {
            fd,
            key,
            owner: Rc::downgrade(&local),
        })
    }

    pub async fn readable(&self) -> io::Result<ReadyGuard<'_>> {
        poll_fn(|cx| self.poll_read_ready(cx)).await
    }

    pub async fn writable(&self) -> io::Result<ReadyGuard<'_>> {
        poll_fn(|cx| self.poll_write_ready(cx)).await
    }

    pub fn poll_read_ready(&self, cx: &mut Context<'_>) -> Poll<io::Result<ReadyGuard<'_>>> {
        self.poll_ready(Direction::Read, cx)
    }

    pub fn poll_write_ready(&self, cx: &mut Context<'_>) -> Poll<io::Result<ReadyGuard<'_>>> {
        self.poll_ready(Direction::Write, cx)
    }

    fn poll_ready(
        &self,
        direction: Direction,
        cx: &Context<'_>,
    ) -> Poll<io::Result<ReadyGuard<'_>>> {
        let owner = self.owner.upgrade().ok_or_else(closed)?;
        Local::with_current(|local| {
            if !Rc::ptr_eq(&local.0, &owner) {
                return Poll::Ready(Err(wrong_loop()));
            }
            local
                .poll_fd(self.key, direction, cx)
                .map_ok(|ready| ReadyGuard {
                    fd: self,
                    direction,
                    ready,
                })
        })
        .unwrap_or_else(|| Poll::Ready(Err(wrong_loop())))
    }
}

impl AsRawFd for AsyncFd {
    fn as_raw_fd(&self) -> RawFd {
        self.fd
    }
}

impl Drop for AsyncFd {
    fn drop(&mut self) {
        if let Some(owner) = self.owner.upgrade() {
            let _ = Local(owner).deregister_fd(self.key);
        }
    }
}

pub struct ReadyGuard<'a> {
    fd: &'a AsyncFd,
    direction: Direction,
    ready: Ready,
}

impl ReadyGuard<'_> {
    pub fn ready(&self) -> Ready {
        self.ready
    }

    pub fn clear_ready(&mut self) {
        if let Some(owner) = self.fd.owner.upgrade() {
            assert!(
                Local::with_current(|local| Rc::ptr_eq(&owner, &local.0)) == Some(true),
                "clear_ready requires the owning runtime loop"
            );
            Local(owner).clear_fd_ready(self.fd.key, self.direction, self.ready);
            self.ready = Ready::EMPTY;
        }
    }
}

fn wrong_loop() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        "AsyncFd requires its owning runtime loop",
    )
}
