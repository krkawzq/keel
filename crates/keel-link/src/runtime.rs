//! Drive Link transport descriptors on a keel-runtime loop.

use std::collections::{HashMap, HashSet};
use std::io;
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use keel_runtime::{Cx, FdKey, Flow, Interest, Ready, Registrar, Source};
use parking_lot::Mutex;

use crate::Link;
use crate::sys::CounterFd;

#[derive(Clone, Debug)]
struct Watched {
    key: u64,
    fd: Arc<OwnedFd>,
    interest: Interest,
}

#[derive(Debug, Default)]
struct Registry {
    fds: HashMap<RawFd, Watched>,
    changed: HashSet<RawFd>,
}

#[derive(Debug)]
pub(crate) struct Registrations {
    wake: Arc<CounterFd>,
    active: AtomicBool,
    dirty: AtomicBool,
    registry: Mutex<Registry>,
}

impl Registrations {
    pub(crate) fn new(wake: Arc<CounterFd>) -> Self {
        Self {
            wake,
            active: AtomicBool::new(false),
            dirty: AtomicBool::new(false),
            registry: Mutex::default(),
        }
    }

    pub(crate) fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    pub(crate) fn bind(self: &Arc<Self>, link: Link) -> io::Result<Binding> {
        self.active
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| {
                io::Error::new(io::ErrorKind::AlreadyExists, "Link has a runtime driver")
            })?;
        Ok(Binding(self.clone(), link))
    }

    pub(crate) fn add(&self, raw_fd: RawFd, key: u64, fd: OwnedFd, flags: u32) {
        let mut registry = self.registry.lock();
        registry.fds.insert(
            raw_fd,
            Watched {
                key,
                fd: Arc::new(fd),
                interest: interest(flags),
            },
        );
        self.changed(&mut registry, raw_fd);
    }

    pub(crate) fn modify(&self, fd: RawFd, flags: u32) {
        let mut registry = self.registry.lock();
        if let Some(watched) = registry.fds.get_mut(&fd) {
            watched.interest = interest(flags);
            self.changed(&mut registry, fd);
        }
    }

    pub(crate) fn remove(&self, fd: RawFd) {
        let mut registry = self.registry.lock();
        if registry.fds.remove(&fd).is_some() {
            self.changed(&mut registry, fd);
        }
    }

    fn changed(&self, registry: &mut Registry, fd: RawFd) {
        // Publishers can change write interest from an application thread
        // while the reactor is asleep on its current descriptor set.
        if self.is_active() {
            registry.changed.insert(fd);
            self.dirty.store(true, Ordering::Release);
            self.wake.notify();
        }
    }

    fn collect(&self, initial: bool, updates: &mut Vec<(RawFd, Option<Watched>)>) {
        let mut registry = self.registry.lock();
        let Registry { fds, changed } = &mut *registry;
        if initial {
            changed.clear();
            updates.extend(fds.iter().map(|(&fd, w)| (fd, Some(w.clone()))));
        } else {
            // Coalesce changes under the lock. Registrar operations happen
            // after unlocking, with each duplicate kept alive by its Arc.
            updates.extend(changed.drain().map(|fd| (fd, fds.get(&fd).cloned())));
        }
        self.dirty.store(false, Ordering::Release);
    }
}

pub(crate) struct Binding(Arc<Registrations>, Link);

impl Drop for Binding {
    fn drop(&mut self) {
        self.0.active.store(false, Ordering::Release);
        // Pair with publishers rechecking the binding after enqueue. The
        // dirty-set lock orders the final drain against racing insertions.
        self.1.flush();
    }
}

struct Registered {
    watched: Watched,
    key: FdKey,
}

/// Runtime driver for a Link created by [Link::new_runtime].
///
/// An attached driver owns Link progress. Its callback can drain inline
/// endpoints and submit work on the same Link.
pub struct LinkSource<F> {
    link: Link,
    registrations: Arc<Registrations>,
    on_ready: F,
    binding: Option<Binding>,
    registered: HashMap<RawFd, Registered>,
    keys: HashMap<FdKey, u64>,
    updates: Vec<(RawFd, Option<Watched>)>,
    ready: Vec<libc::epoll_event>,
}

impl Link {
    /// Build a Source that registers transport descriptors directly on the runtime.
    ///
    /// Only one Source can be attached at a time. The callback is invoked at
    /// startup and when Link makes progress, including after Link closes.
    /// A registration error after attach closes the Link and is delivered to
    /// the callback before the Source detaches. Attach errors are available
    /// through the handle returned by the runtime.
    pub fn runtime_source<F>(&self, on_ready: F) -> io::Result<LinkSource<F>>
    where
        F: FnMut(&Link, io::Result<()>) -> Flow + 'static,
    {
        Ok(LinkSource {
            link: self.clone(),
            registrations: self.runtime_registrations()?,
            on_ready,
            binding: None,
            registered: HashMap::new(),
            keys: HashMap::new(),
            updates: Vec::new(),
            ready: Vec::new(),
        })
    }
}

impl<F> LinkSource<F> {
    fn sync(&mut self, reg: &mut Registrar<'_>, initial: bool) -> io::Result<()> {
        if !initial && !self.registrations.dirty.load(Ordering::Acquire) {
            return Ok(());
        }
        self.registrations.collect(initial, &mut self.updates);
        for (fd, current) in self.updates.drain(..) {
            if let (Some(previous), Some(watched)) = (self.registered.get_mut(&fd), &current)
                && watched.key == previous.watched.key
                && Arc::ptr_eq(&watched.fd, &previous.watched.fd)
            {
                if previous.watched.interest != watched.interest {
                    reg.reregister(previous.key, watched.interest)?;
                    previous.watched.interest = watched.interest;
                }
                continue;
            }
            // The kernel may have reused the original fd between callbacks.
            if let Some(removed) = self.registered.remove(&fd) {
                self.keys.remove(&removed.key);
                reg.deregister(removed.key)?;
            }
            if let Some(watched) = current {
                let key = reg.register(watched.fd.as_raw_fd(), watched.interest)?;
                self.keys.insert(key, watched.key);
                self.registered.insert(fd, Registered { watched, key });
            }
        }
        Ok(())
    }
}

impl<F> Source for LinkSource<F>
where
    F: FnMut(&Link, io::Result<()>) -> Flow + 'static,
{
    fn name(&self) -> &str {
        "link"
    }

    fn attach(&mut self, reg: &mut Registrar<'_>) -> io::Result<()> {
        self.binding = Some(self.link.bind_runtime(&self.registrations)?);
        self.sync(reg, true)?;
        reg.waker().wake();
        Ok(())
    }

    fn drive(&mut self, cx: &mut Cx<'_>) -> Flow {
        self.ready.clear();
        for &(key, ready) in cx.ready() {
            if let Some(&link_key) = self.keys.get(&key) {
                self.ready.push(libc::epoll_event {
                    events: events(ready),
                    u64: link_key,
                });
            }
        }
        let closed = self.link.runtime_dispatch(&self.ready);
        if !closed && let Err(error) = self.sync(cx, false) {
            self.link.close();
            (self.on_ready)(&self.link, Err(error));
            return Flow::Done;
        }
        let flow = (self.on_ready)(&self.link, Ok(()));
        if closed { Flow::Done } else { flow }
    }

    fn detach(&mut self, reg: &mut Registrar<'_>) {
        for (_, registration) in self.registered.drain() {
            let _ = reg.deregister(registration.key);
        }
        self.keys.clear();
        self.binding.take();
    }
}

fn interest(flags: u32) -> Interest {
    let mut interest = Interest::default();
    if flags & (libc::EPOLLIN | libc::EPOLLRDHUP) as u32 != 0 {
        interest |= Interest::READABLE;
    }
    if flags & libc::EPOLLOUT as u32 != 0 {
        interest |= Interest::WRITABLE;
    }
    interest
}

fn events(ready: Ready) -> u32 {
    let mut flags = 0;
    if ready.contains(Ready::READABLE) {
        flags |= libc::EPOLLIN;
    }
    if ready.contains(Ready::WRITABLE) {
        flags |= libc::EPOLLOUT;
    }
    if ready.contains(Ready::HUP) {
        flags |= libc::EPOLLHUP;
    }
    if ready.contains(Ready::ERROR) {
        flags |= libc::EPOLLERR;
    }
    flags as u32
}

#[cfg(test)]
mod tests;
