use std::collections::HashSet;
use std::io;
use std::os::fd::RawFd;
use std::task::{Poll, Waker};

use crate::sys::Epoll;
use crate::task::TaskRef;
use crate::{FdKey, Interest, Ready};

#[derive(Default)]
pub(super) struct Fds {
    slots: Vec<Slot>,
    free: Vec<u32>,
    registered: HashSet<RawFd>,
}

struct Slot {
    generation: u32,
    entry: Option<Entry>,
}

pub(super) struct Entry {
    fd: RawFd,
    interest: Interest,
    ready: Ready,
    owner: Owner,
}

enum Owner {
    Source(TaskRef),
    AsyncFd(AsyncState),
}

#[derive(Default)]
struct AsyncState {
    read: Option<Waker>,
    write: Option<Waker>,
    // A direction with cached readiness is disarmed until its guard clears it.
    armed: Interest,
    read_ready: Ready,
    write_ready: Ready,
    error: Option<i32>,
}

#[derive(Clone, Copy)]
pub(crate) enum Direction {
    Read,
    Write,
}

impl Direction {
    fn interest(self) -> Interest {
        match self {
            Self::Read => Interest::READABLE,
            Self::Write => Interest::WRITABLE,
        }
    }

    fn ready(self) -> Ready {
        match self {
            Self::Read => Ready::READABLE,
            Self::Write => Ready::WRITABLE,
        }
    }

    fn cache(self, state: &mut AsyncState) -> (&mut Ready, &mut Option<Waker>) {
        match self {
            Self::Read => (&mut state.read_ready, &mut state.read),
            Self::Write => (&mut state.write_ready, &mut state.write),
        }
    }
}

pub(super) enum Notify {
    Source(TaskRef),
    AsyncFd(Option<Waker>, Option<Waker>),
}

impl Fds {
    pub(super) fn is_empty(&self) -> bool {
        self.registered.is_empty()
    }

    fn register(
        &mut self,
        epoll: &Epoll,
        fd: RawFd,
        interest: Interest,
        owner: Owner,
    ) -> io::Result<FdKey> {
        if self.registered.contains(&fd) {
            return Err(io::Error::from_raw_os_error(libc::EEXIST));
        }
        let index = if let Some(index) = self.free.pop() {
            index
        } else {
            let index = u32::try_from(self.slots.len()).map_err(io::Error::other)?;
            self.slots.push(Slot {
                generation: 1,
                entry: None,
            });
            index
        };
        let slot = &mut self.slots[index as usize];
        let key = FdKey(u64::from(slot.generation) << 32 | u64::from(index));
        if let Err(err) = epoll.update(libc::EPOLL_CTL_ADD, fd, key.0, interest.events()) {
            self.free.push(index);
            return Err(err);
        }
        slot.entry = Some(Entry {
            fd,
            interest,
            ready: Ready::EMPTY,
            owner,
        });
        self.registered.insert(fd);
        Ok(key)
    }

    pub(super) fn register_source(
        &mut self,
        epoll: &Epoll,
        fd: RawFd,
        interest: Interest,
        task: TaskRef,
    ) -> io::Result<FdKey> {
        self.register(epoll, fd, interest, Owner::Source(task))
    }

    pub(super) fn register_async(
        &mut self,
        epoll: &Epoll,
        fd: RawFd,
        interest: Interest,
    ) -> io::Result<FdKey> {
        if interest.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "AsyncFd requires read or write interest",
            ));
        }
        self.register(
            epoll,
            fd,
            interest,
            Owner::AsyncFd(AsyncState {
                armed: interest,
                ..AsyncState::default()
            }),
        )
    }

    pub(super) fn reregister(
        &mut self,
        epoll: &Epoll,
        key: FdKey,
        interest: Interest,
    ) -> io::Result<()> {
        let entry = self.entry(key).ok_or_else(missing)?;
        epoll.update(libc::EPOLL_CTL_MOD, entry.fd, key.0, interest.events())?;
        entry.interest = interest;
        Ok(())
    }

    pub(super) fn deregister(
        &mut self,
        epoll: &Epoll,
        key: FdKey,
    ) -> io::Result<(io::Result<()>, Entry)> {
        let slot = self.slot(key).ok_or_else(missing)?;
        let entry = slot.entry.take().ok_or_else(missing)?;
        let result = if matches!(&entry.owner, Owner::AsyncFd(state) if state.armed.is_empty()) {
            Ok(())
        } else {
            epoll.update(libc::EPOLL_CTL_DEL, entry.fd, key.0, 0)
        };
        // Retire a slot on generation overflow to keep old epoll tokens invalid.
        if let Some(generation) = slot.generation.checked_add(1) {
            slot.generation = generation;
            self.free.push(key.0 as u32);
        }
        self.registered.remove(&entry.fd);
        Ok((result, entry))
    }

    fn slot(&mut self, key: FdKey) -> Option<&mut Slot> {
        self.slots
            .get_mut(key.0 as u32 as usize)
            .filter(|s| u64::from(s.generation) == key.0 >> 32)
    }

    fn entry(&mut self, key: FdKey) -> Option<&mut Entry> {
        self.slot(key)?.entry.as_mut()
    }

    pub(super) fn take_ready(&mut self, key: FdKey) -> Ready {
        self.entry(key)
            .map_or(Ready::EMPTY, |e| std::mem::take(&mut e.ready))
    }

    pub(super) fn notify(&mut self, epoll: &Epoll, key: FdKey, events: u32) -> Option<Notify> {
        let entry = self.entry(key)?;
        let ready = Ready::from_events(events);
        match &mut entry.owner {
            Owner::Source(task) => {
                entry.ready |= ready;
                Some(Notify::Source(task.clone()))
            }
            Owner::AsyncFd(state) => {
                for direction in [Direction::Read, Direction::Write] {
                    if entry.interest.contains(direction.interest()) {
                        let hup = match direction {
                            Direction::Read => Ready::HUP,
                            Direction::Write if events & libc::EPOLLHUP as u32 != 0 => Ready::HUP,
                            Direction::Write => Ready::EMPTY,
                        };
                        let terminal = ready & (Ready::ERROR | hup);
                        *direction.cache(state).0 |= (ready & direction.ready()) | terminal;
                    }
                }
                if let Err(err) = rearm(epoll, entry.fd, key, entry.interest, state) {
                    state.error = err.raw_os_error();
                }
                Some(Notify::AsyncFd(
                    (!state.read_ready.is_empty() || state.error.is_some())
                        .then(|| state.read.take())
                        .flatten(),
                    (!state.write_ready.is_empty() || state.error.is_some())
                        .then(|| state.write.take())
                        .flatten(),
                ))
            }
        }
    }

    pub(super) fn poll(
        &mut self,
        key: FdKey,
        direction: Direction,
        waker: Waker,
    ) -> (Poll<io::Result<Ready>>, Option<Waker>) {
        let Some(entry) = self.entry(key) else {
            return (Poll::Ready(Err(missing())), Some(waker));
        };
        if !entry.interest.contains(direction.interest()) {
            let err = io::Error::new(
                io::ErrorKind::InvalidInput,
                "AsyncFd direction is not registered",
            );
            return (Poll::Ready(Err(err)), Some(waker));
        }
        let Owner::AsyncFd(state) = &mut entry.owner else {
            unreachable!()
        };
        if let Some(err) = state.error {
            return (
                Poll::Ready(Err(io::Error::from_raw_os_error(err))),
                Some(waker),
            );
        }
        let (ready, slot) = direction.cache(state);
        if !ready.is_empty() {
            return (Poll::Ready(Ok(*ready)), Some(waker));
        }
        let unused = if slot.as_ref().is_some_and(|saved| saved.will_wake(&waker)) {
            Some(waker)
        } else {
            slot.replace(waker)
        };
        (Poll::Pending, unused)
    }

    pub(super) fn clear_ready(
        &mut self,
        epoll: &Epoll,
        key: FdKey,
        direction: Direction,
        ready: Ready,
    ) {
        let Some(entry) = self.entry(key) else { return };
        let Owner::AsyncFd(state) = &mut entry.owner else {
            return;
        };
        direction.cache(state).0.remove(ready);
        if let Err(err) = rearm(epoll, entry.fd, key, entry.interest, state) {
            state.error = err.raw_os_error();
        }
    }
}

fn rearm(
    epoll: &Epoll,
    fd: RawFd,
    key: FdKey,
    interest: Interest,
    state: &mut AsyncState,
) -> io::Result<()> {
    let mut armed = Interest::default();
    for direction in [Direction::Read, Direction::Write] {
        let mask = direction.interest();
        if interest.contains(mask) && direction.cache(state).0.is_empty() {
            armed |= mask;
        }
    }
    if armed != state.armed {
        let op = if armed.is_empty() {
            libc::EPOLL_CTL_DEL
        } else if state.armed.is_empty() {
            libc::EPOLL_CTL_ADD
        } else {
            libc::EPOLL_CTL_MOD
        };
        epoll.update(op, fd, key.0, armed.events())?;
        state.armed = armed;
    }
    Ok(())
}

fn missing() -> io::Error {
    io::Error::new(io::ErrorKind::NotFound, "fd registration no longer exists")
}
