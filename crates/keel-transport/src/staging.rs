//! Host staging: locked, chunk-sized slots per NUMA node for paths that
//! need an intermediate hop. A chunk holds its slot from its first hop to
//! its last; when no slot is free it waits in a priority queue, so the slot
//! count bounds the pipeline depth of staged transfers.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use parking_lot::Mutex;

use crate::backend::Gate;
use crate::batch::Priority;
use crate::host::HostMem;
use crate::metrics::{self, Metrics};
use crate::numa::Topology;
use crate::queue::PrioQueue;
use crate::{Error, Result};

pub(crate) struct Staging {
    pools: Vec<Arc<SlotPool>>,
    next: AtomicUsize,
}

pub(crate) struct SlotPool {
    numa: Option<u16>,
    mem: HostMem,
    slot_len: usize,
    state: Mutex<PoolState>,
    metrics: Arc<Metrics>,
}

struct PoolState {
    retired: Vec<bool>,
    usable: usize,
    free: Vec<usize>,
    waiters: PrioQueue<Waiter>,
}

struct Waiter {
    gate: Arc<dyn Gate>,
    cb: Box<dyn FnOnce(Result<Slot>) + Send>,
}

/// A staging slot; returned to its pool on drop.
pub(crate) struct Slot {
    pool: Arc<SlotPool>,
    index: usize,
}

impl Slot {
    pub fn addr(&self) -> usize {
        self.pool.mem.ptr() as usize + self.index * self.pool.slot_len
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.pool.release(self.index);
    }
}

impl Staging {
    pub fn new(
        topo: &Topology,
        bytes_per_numa: u64,
        chunk: u64,
        metrics: Arc<Metrics>,
    ) -> Result<Staging> {
        let slot_len = usize::try_from(chunk)
            .map_err(|_| Error::invalid("staging chunk exceeds the addressable range"))?;
        let slots = usize::try_from((bytes_per_numa / chunk).max(1))
            .map_err(|_| Error::invalid("staging slot count exceeds the addressable range"))?;
        let bytes = slots
            .checked_mul(slot_len)
            .ok_or_else(|| Error::invalid("staging allocation size overflows"))?;
        let mut pools = Vec::new();
        for node in &topo.nodes {
            let numa = topo.numa.then_some(node.id);
            let mem = HostMem::alloc(bytes, numa, true, false, "keel-staging")?;
            let mut free = Vec::new();
            free.try_reserve_exact(slots)
                .map_err(|e| Error::NoSpace(format!("reserve staging slot table: {e}")))?;
            free.extend((0..slots).rev());
            pools.push(Arc::new(SlotPool {
                numa,
                mem,
                slot_len,
                state: Mutex::new(PoolState {
                    free,
                    retired: vec![false; slots],
                    usable: slots,
                    waiters: PrioQueue::default(),
                }),
                metrics: metrics.clone(),
            }));
        }
        Ok(Staging {
            pools,
            next: AtomicUsize::new(0),
        })
    }

    /// Every slot as `(addr, len)`, sorted by address (for fixed buffers).
    pub fn slots(&self) -> Vec<(usize, usize)> {
        let mut out: Vec<(usize, usize)> = self
            .pools
            .iter()
            .flat_map(|p| {
                let n = p.mem.len() / p.slot_len;
                (0..n).map(move |i| (p.mem.ptr() as usize + i * p.slot_len, p.slot_len))
            })
            .collect();
        out.sort_unstable();
        out
    }

    /// The pools, one per NUMA node.
    pub fn pools(&self) -> &[Arc<SlotPool>] {
        &self.pools
    }

    pub fn expire(&self) {
        let mut expired = Vec::new();
        for pool in &self.pools {
            pool.state
                .lock()
                .waiters
                .retain(|w| w.gate.admit().is_ok(), &mut expired);
        }
        for waiter in expired {
            let error = waiter.gate.admit().err().unwrap_or(Error::Cancelled);
            (waiter.cb)(Err(error));
        }
    }

    /// A failed DMA release leaves its slot unavailable even after the
    /// step callback drops the Slot. Fail waiters if the pool is exhausted.
    pub fn quarantine(&self, address: usize) -> bool {
        for pool in &self.pools {
            let (start, len) = pool.range();
            let Some(offset) = address.checked_sub(start).filter(|&o| o < len) else {
                continue;
            };
            let mut st = pool.state.lock();
            let index = offset / pool.slot_len;
            if !st.retired[index] {
                st.retired[index] = true;
                st.usable -= 1;
                metrics::add(&pool.metrics.quarantined_slots, 1);
            }
            if st.usable == 0 {
                let mut waiting = std::mem::take(&mut st.waiters);
                drop(st);
                while let Some(w) = waiting.pop() {
                    (w.cb)(Err(Error::NoSpace("all staging slots quarantined".into())));
                }
            }
            return true;
        }
        false
    }

    /// Pool of `numa`, else the next pool in turn.
    pub fn pool(&self, numa: Option<u16>) -> &Arc<SlotPool> {
        numa.and_then(|n| self.pools.iter().find(|p| p.numa == Some(n)))
            .unwrap_or_else(|| {
                &self.pools[self.next.fetch_add(1, Ordering::Relaxed) % self.pools.len()]
            })
    }
}

impl SlotPool {
    /// The pool's memory as `(address, length)`.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub fn range(&self) -> (usize, usize) {
        (self.mem.ptr() as usize, self.mem.len())
    }

    /// Calls `cb` with a slot now, or once one is released. A waiter whose
    /// gate refuses by then gets the gate's error instead.
    pub fn acquire(
        self: &Arc<Self>,
        prio: Priority,
        gate: Arc<dyn Gate>,
        cb: Box<dyn FnOnce(Result<Slot>) + Send>,
    ) {
        let mut st = self.state.lock();
        if st.usable == 0 {
            drop(st);
            return cb(Err(Error::NoSpace("all staging slots quarantined".into())));
        }
        if let Some(index) = st.free.pop() {
            drop(st);
            cb(Ok(Slot {
                pool: self.clone(),
                index,
            }));
            return;
        }
        if let Err(e) = gate.admit() {
            drop(st);
            return cb(Err(e));
        }
        st.waiters.push(prio, Waiter { gate, cb });
        metrics::add(&self.metrics.staging_waits, 1);
    }

    fn release(self: &Arc<Self>, index: usize) {
        loop {
            let mut st = self.state.lock();
            if st.retired[index] {
                return;
            }
            let Some(w) = st.waiters.pop() else {
                st.free.push(index);
                return;
            };
            drop(st);
            match w.gate.admit() {
                Ok(()) => {
                    (w.cb)(Ok(Slot {
                        pool: self.clone(),
                        index,
                    }));
                    return;
                }
                Err(e) => (w.cb)(Err(e)),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Open;

    impl Gate for Open {
        fn admit(&self) -> Result<()> {
            Ok(())
        }
    }

    #[test]
    fn quarantined_slot_never_reenters_the_free_list() {
        let metrics = Arc::new(Metrics::default());
        let staging = Staging::new(&Topology::detect(), 65536, 65536, metrics.clone()).unwrap();
        let pool = staging.pool(None);
        let (send, recv) = std::sync::mpsc::channel();
        let acquire = || {
            let tx = send.clone();
            pool.acquire(
                Priority::Normal,
                Arc::new(Open),
                Box::new(move |result| tx.send(result).unwrap()),
            );
        };
        acquire();
        let slot = recv.recv().unwrap().unwrap();
        acquire();
        assert!(recv.try_recv().is_err());
        assert!(staging.quarantine(slot.addr()));
        assert!(staging.quarantine(slot.addr()));
        drop(slot);
        assert!(matches!(recv.try_recv(), Ok(Err(Error::NoSpace(_)))));
        acquire();
        assert!(matches!(recv.try_recv(), Ok(Err(Error::NoSpace(_)))));
        assert_eq!(metrics.quarantined_slots.load(Ordering::Relaxed), 1);
    }
}
