use std::io;
use std::os::fd::{AsRawFd, BorrowedFd};
use std::time::Duration;

use crate::sys::Epoll;

#[derive(Debug)]
pub struct WaitSet {
    epoll: Epoll,
}

impl WaitSet {
    pub fn new() -> io::Result<Self> {
        Ok(Self {
            epoll: Epoll::new()?,
        })
    }

    pub fn add(&mut self, fd: BorrowedFd<'_>) -> io::Result<()> {
        self.epoll.add(fd.as_raw_fd(), 0, libc::EPOLLIN as u32)
    }

    pub fn wait(&mut self, timeout: Option<Duration>) -> io::Result<usize> {
        let mut events = [libc::epoll_event { events: 0, u64: 0 }; 64];
        self.epoll.wait(&mut events, timeout)
    }
}
