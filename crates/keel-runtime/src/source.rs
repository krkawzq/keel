use std::fmt;
use std::io;
use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, Deref, DerefMut};
use std::os::fd::RawFd;
use std::pin::Pin;
use std::sync::{Arc, OnceLock};
use std::task::Waker;
use std::time::Instant;

use crate::JoinError;
use crate::event_loop::LoopShared;
use crate::sync::Notify;
use crate::task::{EXPIRED, TaskPool, TaskRef, WOKEN, Work, WorkPoll};
use crate::wheel::TimerKey;
use crate::{JoinHandle, Local, LoopHandle, TaskKind, TaskOpts};

pub trait Source: 'static {
    fn name(&self) -> &str {
        "source"
    }

    /// An error removes the Source and rolls back its registrations without calling detach.
    fn attach(&mut self, reg: &mut Registrar<'_>) -> io::Result<()>;

    fn drive(&mut self, cx: &mut Cx<'_>) -> Flow;

    fn detach(&mut self, _reg: &mut Registrar<'_>) {}
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flow {
    Idle,
    Again,
    Done,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FdKey(pub(crate) u64);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Interest(u32);

impl Interest {
    pub const READABLE: Self = Self((libc::EPOLLIN | libc::EPOLLRDHUP) as u32);
    pub const WRITABLE: Self = Self(libc::EPOLLOUT as u32);

    pub fn contains(self, other: Self) -> bool {
        self & other == other
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub(crate) fn events(self) -> u32 {
        self.0
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ready(u8);

impl Ready {
    pub const READABLE: Self = Self(1 << 0);
    pub const WRITABLE: Self = Self(1 << 1);
    pub const ERROR: Self = Self(1 << 2);
    pub const HUP: Self = Self(1 << 3);
    pub const EMPTY: Self = Self(0);

    pub fn contains(self, other: Self) -> bool {
        self & other == other
    }

    pub fn is_empty(self) -> bool {
        self == Self::EMPTY
    }

    pub(crate) fn from_events(events: u32) -> Self {
        let mut ready = Self::EMPTY;
        for (mask, flag) in [
            (libc::EPOLLIN | libc::EPOLLPRI, Self::READABLE),
            (libc::EPOLLOUT, Self::WRITABLE),
            (libc::EPOLLERR, Self::ERROR),
            (libc::EPOLLHUP | libc::EPOLLRDHUP, Self::HUP),
        ] {
            if events & mask as u32 != 0 {
                ready |= flag;
            }
        }
        ready
    }

    pub(crate) fn remove(&mut self, other: Self) {
        self.0 &= !other.0;
    }
}

macro_rules! bitset {
    ($name:ident) => {
        impl BitOr for $name {
            type Output = Self;
            fn bitor(self, rhs: Self) -> Self {
                Self(self.0 | rhs.0)
            }
        }

        impl BitOrAssign for $name {
            fn bitor_assign(&mut self, rhs: Self) {
                self.0 |= rhs.0;
            }
        }

        impl BitAnd for $name {
            type Output = Self;
            fn bitand(self, rhs: Self) -> Self {
                Self(self.0 & rhs.0)
            }
        }

        impl BitAndAssign for $name {
            fn bitand_assign(&mut self, rhs: Self) {
                self.0 &= rhs.0;
            }
        }
    };
}

bitset!(Interest);
bitset!(Ready);

pub struct Registrar<'a> {
    local: &'a Local,
    task: &'a TaskRef,
    fds: &'a mut Vec<FdKey>,
    ready: &'a mut Vec<(FdKey, Ready)>,
    deadline: &'a mut Option<(TimerKey, Instant)>,
    cleanup: bool,
}

impl Registrar<'_> {
    pub fn register(&mut self, fd: RawFd, interest: Interest) -> io::Result<FdKey> {
        let key = self
            .local
            .register_source_fd(fd, interest, self.task.clone())?;
        self.fds.push(key);
        if self.ready.capacity() < self.fds.len() {
            self.ready.reserve(self.fds.len() - self.ready.len());
        }
        Ok(key)
    }

    pub fn reregister(&mut self, key: FdKey, interest: Interest) -> io::Result<()> {
        self.check_owner(key)?;
        self.local.reregister_fd(key, interest)
    }

    pub fn deregister(&mut self, key: FdKey) -> io::Result<()> {
        let pos = self.check_owner(key)?;
        self.fds.swap_remove(pos);
        self.local.deregister_fd(key)
    }

    fn check_owner(&self, key: FdKey) -> io::Result<usize> {
        self.fds.iter().position(|&fd| fd == key).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                "fd key does not belong to this Source",
            )
        })
    }

    /// The requested instant, independent of clock rounding. An expired timer
    /// is cleared before entering drive.
    pub fn deadline(&self) -> Option<Instant> {
        self.deadline.map(|(_, at)| at)
    }

    /// Combine a wrapper's deadline with an inner component's timer.
    pub fn set_earlier_deadline(&mut self, at: Instant) {
        if self.deadline().is_none_or(|current| at < current) {
            self.set_deadline(at);
        }
    }

    /// Replace the current deadline, even if the new one is later.
    pub fn set_deadline(&mut self, at: Instant) {
        if let Some((key, current)) = self.deadline.as_mut()
            && (*current == at || self.local.reset_timer(*key, at))
        {
            *current = at;
            return;
        }
        *self.deadline = Some((self.local.source_timer(at, self.task.clone()), at));
    }

    pub fn clear_deadline(&mut self) {
        if let Some((key, _)) = self.deadline.take() {
            self.local.cancel_timer(key);
        }
    }

    pub fn waker(&self) -> Waker {
        self.task.waker()
    }

    /// Returns the time sampled at the start of the current loop round.
    /// Relative timers such as [`crate::sleep`] read the clock at construction.
    pub fn now(&self) -> Instant {
        self.local.now()
    }
}

impl Drop for Registrar<'_> {
    fn drop(&mut self) {
        if self.cleanup {
            self.clear_deadline();
            for key in self.fds.drain(..) {
                let _ = self.local.deregister_fd(key);
            }
        }
    }
}

pub struct Cx<'a> {
    reg: Registrar<'a>,
    flags: usize,
    remaining: usize,
}

impl Cx<'_> {
    /// Check after making progress. Return Flow::Again to continue runnable
    /// work on a later dispatch, or Flow::Idle when waiting for an event.
    pub fn should_yield(&self) -> bool {
        self.remaining == 0 || self.local().should_yield()
    }

    /// Available units in this drive call. Check should_yield for the separate
    /// elapsed-time limit, which is shared by every callback in the round.
    pub fn remaining_budget(&self) -> usize {
        self.remaining
    }

    pub fn consume(&mut self, units: usize) {
        self.remaining = self.remaining.saturating_sub(units);
    }

    pub fn ready(&self) -> &[(FdKey, Ready)] {
        self.reg.ready
    }

    pub fn is_ready(&self, key: FdKey) -> Ready {
        self.ready()
            .iter()
            .find(|(fd, _)| *fd == key)
            .map_or(Ready::EMPTY, |(_, ready)| *ready)
    }

    pub fn expired(&self) -> bool {
        self.flags & EXPIRED != 0
    }

    pub fn woken(&self) -> bool {
        self.flags & WOKEN != 0
    }

    pub fn wake_self(&self) {
        self.reg.task.schedule(0);
    }

    pub fn set_deadline(&mut self, at: Instant) {
        self.reg.set_deadline(at);
    }

    pub fn spawn_local<F: std::future::Future + 'static>(
        &self,
        future: F,
    ) -> JoinHandle<F::Output> {
        self.local().spawn_local(future)
    }

    pub fn loop_handle(&self) -> LoopHandle {
        self.local().loop_handle()
    }

    pub fn local(&self) -> &Local {
        self.reg.local
    }
}

impl<'a> Deref for Cx<'a> {
    type Target = Registrar<'a>;

    fn deref(&self) -> &Self::Target {
        &self.reg
    }
}

impl DerefMut for Cx<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.reg
    }
}

/// Terminal failures observable by all handles of the same Source.
#[derive(Clone, Debug)]
pub enum SourceError {
    Attach(Arc<io::Error>),
    /// Explicit detach, loop shutdown or rejection by a closed loop.
    Cancelled,
    Panicked(String),
}

impl fmt::Display for SourceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Attach(err) => write!(f, "source attach failed: {err}"),
            Self::Cancelled => f.write_str("source was cancelled"),
            Self::Panicked(message) => write!(f, "source panicked: {message}"),
        }
    }
}

impl std::error::Error for SourceError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Attach(err) => Some(err.as_ref()),
            _ => None,
        }
    }
}

#[derive(Default)]
pub(crate) struct Lifecycle {
    attached: OnceLock<Result<(), SourceError>>,
    finished: OnceLock<Result<(), SourceError>>,
    changed: Notify,
}

impl Lifecycle {
    async fn wait(&self, result: &OnceLock<Result<(), SourceError>>) -> Result<(), SourceError> {
        loop {
            // Snapshot the broadcast before observing state: a publication between
            // the check and the first poll of notified cannot be lost.
            let changed = self.changed.notified();
            if let Some(outcome) = result.get() {
                return outcome.clone();
            }
            changed.await;
        }
    }

    pub(crate) fn finish(&self, failure: Option<&JoinError>) {
        let outcome = match failure {
            Some(JoinError::Cancelled) => Err(SourceError::Cancelled),
            Some(JoinError::Panicked(message)) => Err(SourceError::Panicked(message.clone())),
            None => self
                .attached
                .get()
                .cloned()
                .unwrap_or(Err(SourceError::Cancelled)),
        };
        // A factory may be cancelled or panic before attach runs.
        self.attached.get_or_init(|| outcome.clone());
        self.finished.get_or_init(|| outcome);
        self.changed.notify_waiters_isolated();
    }
}

#[derive(Clone)]
pub struct SourceHandle {
    task: TaskRef,
    lifecycle: Arc<Lifecycle>,
}

impl SourceHandle {
    pub fn wake(&self) {
        self.task.schedule(WOKEN);
    }

    pub fn waker(&self) -> Waker {
        self.task.waker()
    }

    pub fn detach(&self) {
        self.task.cancel();
    }

    pub fn is_finished(&self) -> bool {
        self.task.is_finished()
    }

    /// Returns the error reported by [`Source::attach`], if it has failed.
    pub fn error(&self) -> Option<&io::Error> {
        match self.lifecycle.attached.get() {
            Some(Err(SourceError::Attach(error))) => Some(error),
            _ => None,
        }
    }

    /// Wait for attach to return. Success does not imply that drive has run.
    pub async fn attached(&self) -> Result<(), SourceError> {
        self.lifecycle.wait(&self.lifecycle.attached).await
    }

    /// Completes after detach and destruction. Only a normal Flow::Done is Ok.
    /// Dropping this wait has no effect on the Source or on other waiters.
    pub async fn finished(&self) -> Result<(), SourceError> {
        self.lifecycle.wait(&self.lifecycle.finished).await
    }
}

struct SourceWork<S, Make> {
    make: Option<Make>,
    source: Option<S>,
    fds: Vec<FdKey>,
    ready: Vec<(FdKey, Ready)>,
    deadline: Option<(TimerKey, Instant)>,
    named: bool,
    lifecycle: Arc<Lifecycle>,
}

impl<S, Make> Unpin for SourceWork<S, Make> {}

#[cold]
fn attach_source(
    source: &mut impl Source,
    mut reg: Registrar<'_>,
    named: bool,
    lifecycle: &Lifecycle,
) -> bool {
    if !named {
        reg.local.name_task(reg.task, source.name());
    }
    if let Err(cause) = source.attach(&mut reg) {
        let local = reg.local;
        let task = reg.task;
        reg.cleanup = true;
        drop(reg);
        let cause = Arc::new(cause);
        let _ = lifecycle
            .attached
            .set(Err(SourceError::Attach(cause.clone())));
        local.report_attach_failure(task, &cause);
        return false;
    }
    let _ = lifecycle.attached.set(Ok(()));
    lifecycle.changed.notify_waiters_isolated();
    true
}

impl<S: Source, Make: FnOnce() -> S> Work for SourceWork<S, Make> {
    type Output = ();
    const KIND: TaskKind = TaskKind::Source;

    fn poll(self: Pin<&mut Self>, task: &TaskRef, local: &Local, flags: usize) -> WorkPoll<()> {
        let this = self.get_mut();
        if let Some(make) = this.make.take() {
            this.source = Some(make());
            let reg = Registrar {
                local,
                task,
                fds: &mut this.fds,
                ready: &mut this.ready,
                deadline: &mut this.deadline,
                cleanup: false,
            };
            if !attach_source(
                this.source.as_mut().unwrap(),
                reg,
                this.named,
                &this.lifecycle,
            ) {
                return WorkPoll::Ready(());
            }
            if flags & WOKEN == 0 {
                return WorkPoll::Pending;
            }
        }
        let source = this.source.as_mut().unwrap();
        let reg = Registrar {
            local,
            task,
            fds: &mut this.fds,
            ready: &mut this.ready,
            deadline: &mut this.deadline,
            cleanup: false,
        };
        if flags & EXPIRED != 0 {
            *reg.deadline = None;
        }
        reg.ready.clear();
        for &key in reg.fds.iter() {
            let ready = local.take_source_ready(key);
            if !ready.is_empty() {
                reg.ready.push((key, ready));
            }
        }
        match source.drive(&mut Cx {
            reg,
            flags,
            remaining: local.shared().config.source_budget,
        }) {
            Flow::Idle => WorkPoll::Pending,
            Flow::Again => WorkPoll::Again,
            Flow::Done => WorkPoll::Ready(()),
        }
    }

    fn lifecycle(&self) -> Option<Arc<Lifecycle>> {
        Some(self.lifecycle.clone())
    }

    fn detach(self: Pin<&mut Self>, task: &TaskRef, local: &Local) {
        let this = self.get_mut();
        if let Some(source) = &mut this.source
            && !matches!(this.lifecycle.attached.get(), Some(Err(_)))
        {
            let mut reg = Registrar {
                local,
                task,
                fds: &mut this.fds,
                ready: &mut this.ready,
                deadline: &mut this.deadline,
                cleanup: true,
            };
            source.detach(&mut reg);
        }
    }
}

pub(crate) fn prepare<S: Source, Make: FnOnce() -> S>(
    shared: &Arc<LoopShared>,
    pool: Option<&TaskPool>,
    opts: Option<TaskOpts>,
    make: Make,
) -> (TaskRef, SourceHandle) {
    let lifecycle = Arc::new(Lifecycle::default());
    let task = TaskRef::source(
        shared,
        pool,
        opts.unwrap_or(TaskOpts {
            name: "source",
            ..TaskOpts::default()
        }),
        SourceWork {
            make: Some(make),
            source: None,
            fds: Vec::new(),
            ready: Vec::new(),
            deadline: None,
            named: opts.is_some(),
            lifecycle: lifecycle.clone(),
        },
    );
    (task.clone(), SourceHandle { task, lifecycle })
}

pub struct FdSource<F> {
    name: &'static str,
    fds: Vec<(RawFd, Interest)>,
    step: F,
}

impl<F: FnMut(Instant) -> Step> FdSource<F> {
    pub fn new(name: &'static str, fd: RawFd, step: F) -> Self {
        Self {
            name,
            fds: vec![(fd, Interest::READABLE)],
            step,
        }
    }

    pub fn with_fds(name: &'static str, fds: &[(RawFd, Interest)], step: F) -> Self {
        Self {
            name,
            fds: fds.to_vec(),
            step,
        }
    }
}

impl<F: FnMut(Instant) -> Step + 'static> Source for FdSource<F> {
    fn name(&self) -> &str {
        self.name
    }

    fn attach(&mut self, reg: &mut Registrar<'_>) -> io::Result<()> {
        for &(fd, interest) in &self.fds {
            reg.register(fd, interest)?;
        }
        // Give the component a chance to publish its first deadline without fd activity.
        reg.waker().wake();
        Ok(())
    }

    fn drive(&mut self, cx: &mut Cx<'_>) -> Flow {
        let step = (self.step)(cx.now());
        if step.done {
            return Flow::Done;
        }
        if let Some(deadline) = step.deadline {
            cx.set_deadline(deadline);
        } else {
            cx.clear_deadline();
        }
        if step.again { Flow::Again } else { Flow::Idle }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Step {
    pub again: bool,
    pub deadline: Option<Instant>,
    pub done: bool,
}

impl Step {
    pub const fn idle() -> Self {
        Self {
            again: false,
            deadline: None,
            done: false,
        }
    }

    pub const fn again() -> Self {
        Self {
            again: true,
            ..Self::idle()
        }
    }

    pub const fn done() -> Self {
        Self {
            done: true,
            ..Self::idle()
        }
    }

    pub const fn at(deadline: Instant) -> Self {
        Self {
            deadline: Some(deadline),
            ..Self::idle()
        }
    }
}
