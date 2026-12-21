use std::collections::HashMap;
use std::os::fd::RawFd;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, LazyLock};
use std::thread;

use parking_lot::Mutex;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum Call {
    EpollCtl,
    EpollWait,
    BeforeEpollSleep,
    TimerSet,
    WriteEvent,
    Drain,
}

type Effect = dyn Fn(RawFd, usize) -> Option<libc::c_int> + Send + Sync;
type Rules = HashMap<&'static str, HashMap<Call, Arc<Rule>>>;

static RULES: LazyLock<Mutex<Rules>> = LazyLock::new(Mutex::default);

struct Rule {
    calls: AtomicUsize,
    effect: Box<Effect>,
}

struct Injection {
    thread: &'static str,
    call: Call,
    rule: Arc<Rule>,
}

impl Injection {
    fn calls(&self) -> usize {
        self.rule.calls.load(Relaxed)
    }
}

impl Drop for Injection {
    fn drop(&mut self) {
        let mut rules = RULES.lock();
        let calls = rules.get_mut(self.thread).unwrap();
        calls.remove(&self.call);
        if calls.is_empty() {
            rules.remove(self.thread);
        }
    }
}

fn register(
    thread: &'static str,
    call: Call,
    effect: impl Fn(RawFd, usize) -> Option<libc::c_int> + Send + Sync + 'static,
) -> Injection {
    let rule = Arc::new(Rule {
        calls: AtomicUsize::new(0),
        effect: Box::new(effect),
    });
    let mut rules = RULES.lock();
    let calls = rules.entry(thread).or_default();
    assert!(
        !calls.contains_key(&call),
        "{thread}: duplicate {call:?} injection"
    );
    calls.insert(call, rule.clone());
    Injection { thread, call, rule }
}

fn fail(thread: &'static str, call: Call, first: usize, errno: libc::c_int) -> Injection {
    assert!(first > 0);
    register(thread, call, move |_, count| {
        (count >= first).then_some(errno)
    })
}

fn effect(call: Call, fd: RawFd) -> Option<libc::c_int> {
    let thread = thread::current();
    let rule = RULES.lock().get(thread.name()?)?.get(&call)?.clone();
    let count = rule.calls.fetch_add(1, Relaxed) + 1;
    (rule.effect)(fd, count)
}

pub(crate) fn before_epoll_sleep(fd: RawFd) {
    let _ = effect(Call::BeforeEpollSleep, fd);
}

pub(crate) fn invoke<T: From<i8>>(call: Call, fd: RawFd, syscall: impl FnOnce() -> T) -> T {
    if let Some(errno) = effect(call, fd) {
        // SAFETY: errno points to writable storage for the calling thread.
        unsafe { *libc::__errno_location() = errno };
        T::from(-1)
    } else {
        syscall()
    }
}
