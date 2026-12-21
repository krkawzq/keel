use std::{
    collections::HashMap,
    ops::Range,
    sync::{Arc, Weak},
};

use parking_lot::{Condvar, Mutex};

use crate::{ChunkKey, Result, pipeline::Fragment};

/// Request-shared registry of encoding work. A lease keeps fragments alive
/// until the request can publish the assembled chunk to its store.
/// Clones share the registry.
#[derive(Clone, Default)]
pub struct Inflight {
    chunks: Arc<Mutex<HashMap<ChunkKey, Weak<ChunkFlight>>>>,
}

#[derive(Default)]
struct ChunkFlight {
    units: Mutex<HashMap<Range<usize>, Arc<Flight>>>,
}

impl Inflight {
    pub(crate) fn register(&self, key: ChunkKey) -> Lease {
        let mut chunks = self.chunks.lock();
        let previous = chunks.get(&key).and_then(Weak::upgrade);
        let fresh = previous.is_none();
        let flight = previous.unwrap_or_else(|| {
            let flight = Arc::new(ChunkFlight::default());
            chunks.insert(key, Arc::downgrade(&flight));
            flight
        });
        Lease {
            registry: self.chunks.clone(),
            key,
            flight: Some(flight),
            fresh,
        }
    }
}

pub(crate) struct Lease {
    registry: Arc<Mutex<HashMap<ChunkKey, Weak<ChunkFlight>>>>,
    key: ChunkKey,
    flight: Option<Arc<ChunkFlight>>,
    pub(crate) fresh: bool,
}

impl Lease {
    pub(crate) fn unit(&self, relative_range: Range<usize>) -> Arc<Flight> {
        self.flight
            .as_ref()
            .unwrap()
            .units
            .lock()
            .entry(relative_range)
            .or_default()
            .clone()
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut chunks = self.registry.lock();
        if Arc::into_inner(self.flight.take().unwrap()).is_some() {
            chunks.remove(&self.key);
        }
    }
}

#[derive(Default)]
pub(crate) struct Flight {
    state: Mutex<State>,
    ready: Condvar,
}

#[derive(Default)]
enum State {
    #[default]
    Vacant,
    Running,
    Ready(Fragment),
}

impl Flight {
    /// Claim only in a running leaf. The owner never queues or waits for
    /// another job, so a waiting worker always has an owner that can advance.
    pub(crate) fn run(
        &self,
        encode: impl FnOnce() -> Result<Fragment>,
    ) -> Result<(Fragment, bool)> {
        let mut state = self.state.lock();
        loop {
            match &*state {
                State::Ready(fragment) => return Ok((fragment.clone(), true)),
                State::Running => {
                    // The owner runs a leaf with no further dependencies.
                    // Release the mutex before reclaiming a compute permit.
                    keel_multithread::blocking(|| {
                        self.ready
                            .wait_while(&mut state, |s| matches!(s, State::Running));
                        drop(state);
                    });
                    state = self.state.lock();
                }
                State::Vacant => {
                    *state = State::Running;
                    break;
                }
            }
        }
        drop(state);
        let mut owner = Owner {
            flight: self,
            result: None,
        };
        let result = encode()?;
        owner.result = Some(result.clone());
        Ok((result, false))
    }
}

struct Owner<'a> {
    flight: &'a Flight,
    result: Option<Fragment>,
}

impl Drop for Owner<'_> {
    fn drop(&mut self) {
        *self.flight.state.lock() = self.result.take().map_or(State::Vacant, State::Ready);
        self.flight.ready.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use std::{
        panic::{AssertUnwindSafe, catch_unwind},
        sync::mpsc,
        thread,
    };

    use super::*;

    #[test]
    fn abandoned_owner_releases_waiters() {
        for panic in [false, true] {
            let flight = Flight::default();
            thread::scope(|scope| {
                let (running_tx, running_rx) = mpsc::channel();
                let (abandon_tx, abandon_rx) = mpsc::channel();
                let flight = &flight;
                let owner = scope.spawn(move || {
                    catch_unwind(AssertUnwindSafe(|| {
                        flight.run(|| {
                            running_tx.send(()).unwrap();
                            abandon_rx.recv().unwrap();
                            assert!(!panic, "encoding panic");
                            Err(crate::Error::Cancelled)
                        })
                    }))
                });
                running_rx.recv().unwrap();
                let (waiting_tx, waiting_rx) = mpsc::channel();
                let waiter = scope.spawn(move || {
                    waiting_tx.send(()).unwrap();
                    flight.run(|| Ok(Fragment::default())).unwrap()
                });
                waiting_rx.recv().unwrap();
                abandon_tx.send(()).unwrap();
                let outcome = owner.join().unwrap();
                if panic {
                    assert!(outcome.is_err());
                } else {
                    assert!(outcome.unwrap().is_err());
                }
                assert!(!waiter.join().unwrap().1);
                assert!(flight.run(|| unreachable!()).unwrap().1);
            });
        }
    }
}
