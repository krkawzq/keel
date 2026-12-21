//! Background collection from service-owned counters. Sampling avoids an
//! extra write on each loop iteration, frame, scheduler round or copy.

use parking_lot::Mutex;
use std::collections::{HashMap, HashSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, LazyLock};

const MAX_SOURCES: usize = 256;
type Key = &'static str;

#[derive(Default)]
pub struct Snapshot {
    counters: HashMap<Key, u64>,
    gauges: HashMap<Key, f64>,
    peaks: HashMap<Key, f64>,
}

impl Snapshot {
    /// Add a cumulative value, monotonic within the lifetime of this source.
    pub fn counter(&mut self, key: Key, value: u64) {
        let counter = self.counters.entry(key).or_default();
        *counter = counter.saturating_add(value);
    }
    /// Sum instantaneous values across all active instances.
    pub fn gauge(&mut self, key: Key, value: f64) {
        *self.gauges.entry(key).or_default() += value;
    }
    /// Maximum nonnegative value over all active instances.
    pub fn peak(&mut self, key: Key, value: f64) {
        let previous = self.peaks.entry(key).or_default();
        *previous = previous.max(value);
    }
}

type ReadSource = Box<dyn Fn(&mut Snapshot) -> Option<bool> + Send>;
struct Source {
    read: ReadSource,
    last: Snapshot,
    owner: std::sync::Weak<dyn Send + Sync>,
}

impl Source {
    fn sample(&mut self, totals: &mut Snapshot) -> bool {
        let mut next = Snapshot::default();
        let result = catch_unwind(AssertUnwindSafe(|| (self.read)(&mut next)));
        match result {
            Ok(None) => return false,
            Err(payload) => {
                if let Err(nested) = catch_unwind(AssertUnwindSafe(|| drop(payload))) {
                    std::mem::forget(nested);
                }
                totals.counter("observability_source_panics_total", 1);
                return false;
            }
            Ok(Some(false)) => totals.counter("observability_source_skips_total", 1),
            Ok(Some(true)) => {
                for (&key, &value) in &next.counters {
                    let previous = self.last.counters.get(key).copied().unwrap_or_default();
                    totals.counter(key, value.saturating_sub(previous));
                }
                self.last = next;
            }
        }
        for (&key, &value) in &self.last.gauges {
            totals.gauge(key, value);
        }
        for (&key, &value) in &self.last.peaks {
            totals.peak(key, value);
        }
        true
    }
}

#[derive(Default)]
struct Registry {
    sources: Vec<Source>,
    collecting: Option<usize>,
    published: HashSet<Key>,
}

static REGISTRY: LazyLock<Mutex<Registry>> = LazyLock::new(Default::default);

impl Registry {
    fn add<T: Send + Sync + 'static>(
        &mut self,
        instance: &Arc<T>,
        sample: fn(&T, &mut Snapshot) -> bool,
    ) -> bool {
        let capacity = MAX_SOURCES.saturating_sub(self.collecting.unwrap_or_default());
        if self.sources.len() >= capacity {
            // Services can be created and retired between two collection ticks.
            self.sources
                .retain(|source| source.owner.strong_count() != 0);
            if self.sources.len() >= capacity {
                return false;
            }
        }
        let weak = Arc::downgrade(instance);
        self.sources.push(Source {
            read: Box::new(move |out| weak.upgrade().map(|owner| sample(&owner, out))),
            last: Snapshot::default(),
            owner: Arc::<T>::downgrade(instance),
        });
        true
    }

    fn poll(registry: &Mutex<Registry>) -> Option<Snapshot> {
        let mut sources = {
            let mut state = registry.lock();
            if state.collecting.is_some() {
                return None;
            }
            state.collecting = Some(state.sources.len());
            std::mem::take(&mut state.sources)
        };
        let mut totals = Snapshot::default();
        // A callback may inspect scheduler state or register another source.
        // Never invoke it, or release its last weak reference, under our lock.
        sources.retain_mut(|source| source.sample(&mut totals));
        let mut state = registry.lock();
        state.sources.append(&mut sources);
        state.collecting = None;
        totals.gauges.extend(totals.peaks.drain());
        let live = totals.gauges.keys().copied().collect();
        for key in std::mem::replace(&mut state.published, live) {
            totals.gauges.entry(key).or_insert(0.0);
        }
        Some(totals)
    }
}

/// Register a weak reference to the counter owner. Return false from the
/// sampler if a lock is busy to retain the previous values until the next tick.
/// Use static metric names and keep the same counter set across ticks.
pub fn register<T: Send + Sync + 'static>(
    instance: &Arc<T>,
    sample: fn(&T, &mut Snapshot) -> bool,
) {
    let admitted = REGISTRY.lock().add(instance, sample);
    if !admitted {
        crate::count("observability_source_rejections_total", 1);
    }
}

/// Call periodically from a single background worker. Counter deltas are
/// computed separately per source so retiring one pool cannot reset others.
pub fn collect() {
    if crate::enabled()
        && let Some(totals) = Registry::poll(&REGISTRY)
    {
        for (key, value) in totals.counters {
            crate::count(key, value);
        }
        for (key, value) in totals.gauges {
            crate::gauge(key, value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(input: &Mutex<u64>, out: &mut Snapshot) -> bool {
        let Some(value) = input.try_lock() else {
            return false;
        };
        out.counter("requests_total", *value);
        out.gauge("workers", 1.);
        out.peak("largest", *value as f64);
        true
    }

    #[test]
    fn per_owner_deltas_and_busy_or_retired_instances() {
        let mut registry = Registry::default();
        let a = Arc::new(Mutex::new(11));
        let b = Arc::new(Mutex::new(7));
        assert!(registry.add(&a, read));
        assert!(registry.add(&b, read));
        let registry = Mutex::new(registry);
        let poll = || Registry::poll(&registry).unwrap();
        let sample = poll();
        assert_eq!(sample.counters["requests_total"], 18);
        assert_eq!(sample.gauges["workers"], 2.);
        assert_eq!(sample.gauges["largest"], 11.);
        let busy = a.lock();
        *b.lock() += 2;
        let sample = poll();
        assert_eq!(sample.counters["requests_total"], 2);
        assert_eq!(sample.gauges["workers"], 2.);
        assert_eq!(sample.counters["observability_source_skips_total"], 1);
        drop(busy);
        drop(a);
        *b.lock() += 3;
        let sample = poll();
        assert_eq!(sample.counters["requests_total"], 3);
        assert_eq!(sample.gauges["workers"], 1.);
        drop(b);
        assert_eq!(poll().gauges["workers"], 0.);
        assert!(poll().gauges.is_empty());
    }

    #[test]
    fn churn_does_not_exhaust_admission_before_first_sample() {
        let mut registry = Registry::default();
        for _ in 0..MAX_SOURCES {
            let owner = Arc::new(Mutex::new(1));
            assert!(registry.add(&owner, read));
            assert_eq!(Arc::strong_count(&owner), 1);
        }
        let live = Arc::new(Mutex::new(10));
        assert!(registry.add(&live, read));
        let sample = Registry::poll(&Mutex::new(registry)).unwrap();
        assert_eq!(sample.counters["requests_total"], 10);
    }

    #[test]
    fn registry_bounds_and_isolates_failing_callbacks() {
        let mut registry = Registry::default();
        let owner = Arc::new(Mutex::new(1));
        assert!(registry.add(&owner, |_, _| panic!("failed sampler")));
        for _ in 1..MAX_SOURCES {
            assert!(registry.add(&owner, read));
        }
        assert!(!registry.add(&owner, read));
        let registry = Mutex::new(registry);
        let sample = Registry::poll(&registry).unwrap();
        assert_eq!(sample.counters["observability_source_panics_total"], 1);
        assert_eq!(sample.counters["requests_total"], (MAX_SOURCES - 1) as u64);
        assert!(registry.lock().add(&owner, read));
    }
}
