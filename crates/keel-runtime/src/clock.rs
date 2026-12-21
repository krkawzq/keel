use std::mem::MaybeUninit;
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use crate::event_loop::LoopShared;

#[derive(Clone, Default)]
pub struct Clock(Option<Arc<Mutex<ManualState>>>);

#[derive(Clone)]
pub struct ManualClock(Arc<Mutex<ManualState>>);

struct ManualState {
    now: Instant,
    auto: bool,
    loops: Vec<Weak<LoopShared>>,
}

/// The runtime's Linux clocks use CLOCK_MONOTONIC. Keep accounting in
/// nanoseconds and construct an Instant only for the loop's public clock.
pub(crate) fn monotonic_ns() -> u64 {
    let mut time = MaybeUninit::<libc::timespec>::uninit();
    // SAFETY: clock_gettime initializes the writable timespec on success.
    let time = unsafe {
        assert_eq!(
            libc::clock_gettime(libc::CLOCK_MONOTONIC, time.as_mut_ptr()),
            0
        );
        time.assume_init()
    };
    time.tv_sec as u64 * 1_000_000_000 + time.tv_nsec as u64
}

pub(crate) struct Monotonic {
    instant: Instant,
    nanos: u64,
}

impl Monotonic {
    pub(crate) fn new() -> Self {
        // Choose the narrowest sample pair. Sampling the Instant first keeps
        // derived deadlines conservative even if the thread is preempted here.
        let mut best = None;
        for _ in 0..3 {
            let before = monotonic_ns();
            let instant = Instant::now();
            let nanos = monotonic_ns();
            let span = nanos - before;
            if best.as_ref().is_none_or(|(old, _)| span < *old) {
                best = Some((span, Self { instant, nanos }));
            }
        }
        best.unwrap().1
    }

    pub(crate) fn at(&self, nanos: u64) -> Instant {
        self.instant + Duration::from_nanos(nanos.saturating_sub(self.nanos))
    }
}

impl Clock {
    pub fn system() -> Self {
        Self::default()
    }

    pub fn manual() -> (Self, ManualClock) {
        let state = Arc::new(Mutex::new(ManualState {
            now: Instant::now(),
            auto: false,
            loops: Vec::new(),
        }));
        (Self(Some(state.clone())), ManualClock(state))
    }

    pub fn now(&self) -> Instant {
        self.0
            .as_ref()
            .map_or_else(Instant::now, |state| state.lock().now)
    }

    pub(crate) fn is_manual(&self) -> bool {
        self.0.is_some()
    }

    pub(crate) fn manual_now(&self) -> Option<Instant> {
        self.0.as_ref().map(|state| state.lock().now)
    }

    pub(crate) fn auto(&self) -> bool {
        self.0.as_ref().is_some_and(|state| state.lock().auto)
    }

    pub(crate) fn register(&self, shared: &Arc<LoopShared>) {
        if let Some(state) = &self.0 {
            state.lock().loops.push(Arc::downgrade(shared));
        }
    }

    pub(crate) fn advance_idle(&self, at: Instant, owner: &Arc<LoopShared>) {
        if let Some(state) = &self.0 {
            let mut state = state.lock();
            if state.auto && state.now < at {
                state.now = at;
                state.notify(Some(owner));
            }
        }
    }
}

impl ManualClock {
    pub fn now(&self) -> Instant {
        self.0.lock().now
    }

    pub fn advance(&self, by: Duration) {
        let mut state = self.0.lock();
        state.now += by;
        state.notify(None);
    }

    pub fn set_auto_advance(&self, enabled: bool) {
        let mut state = self.0.lock();
        state.auto = enabled;
        state.notify(None);
    }
}

impl ManualState {
    fn notify(&mut self, owner: Option<&Arc<LoopShared>>) {
        self.loops.retain(|lp| {
            if let Some(lp) = lp.upgrade() {
                if owner.is_none_or(|owner| !Arc::ptr_eq(owner, &lp)) {
                    lp.signal();
                }
                true
            } else {
                false
            }
        });
    }
}
