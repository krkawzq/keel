//! Admission and drain accounting shared by local and peer submissions.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

use crate::exec::BatchState;
use crate::{Batch, Error, OpKind, Priority, Result};

/// Per-fabric resource limits. A batch reserves its entire logical cost
/// before any operation is dispatched. Exhaustion returns [`Error::NoSpace`].
#[derive(Clone, Debug)]
pub struct FabricLimits {
    /// Batches executing or waiting for dependencies.
    pub batches: usize,
    /// Transfer destinations, counting each notification or empty op as one.
    pub destinations: usize,
    /// Logical payload, counting each destination of a fan-out separately.
    pub bytes: u64,
    /// Share (1..=100) of `batches`, `destinations` and `bytes` that
    /// [`Priority::Background`](crate::Priority::Background) batches may hold
    /// together. The remainder stays available to `Normal` and `Expedited`
    /// work, so write-back cannot starve demand loads. 100 shares everything.
    pub background_percent: u8,
    /// Maximum number of concurrent chunks of one transfer.
    pub chunks_per_transfer: usize,
    /// Total concurrent control connections (including handshakes).
    pub connections: usize,
    /// Pending requests per connection in each direction.
    pub requests_per_peer: usize,
    /// Outbound frame bytes per connection, including the active write.
    pub send_bytes_per_peer: usize,
    /// Maximum number of undelivered notifications.
    pub notifications: usize,
    /// Combined payload and sender name bytes of undelivered notifications.
    pub notification_bytes: usize,
    /// Graceful drain before shutdown requests cancellation and disconnects
    /// stalled peers. Local devices still have to complete their in-flight I/O.
    pub shutdown_grace: Duration,
}

impl Default for FabricLimits {
    fn default() -> Self {
        Self {
            batches: 4096,
            destinations: 65536,
            bytes: 1 << 40,
            background_percent: 100,
            chunks_per_transfer: 64,
            connections: 256,
            requests_per_peer: 4096,
            send_bytes_per_peer: 128 << 20,
            notifications: 16384,
            notification_bytes: 64 << 20,
            shutdown_grace: Duration::from_secs(5),
        }
    }
}

impl FabricLimits {
    pub(crate) fn validate(&self) -> Result<()> {
        if self.chunks_per_transfer == 0
            || self.requests_per_peer == 0
            || self.send_bytes_per_peer == 0
        {
            return Err(Error::invalid(
                "chunk window and control queue limits must be positive",
            ));
        }
        if !(1..=100).contains(&self.background_percent) {
            return Err(Error::invalid("background_percent must be in 1..=100"));
        }
        if self.requests_per_peer > 1 << 20 {
            return Err(Error::invalid("control queue exceeds 2^20 requests"));
        }
        if Instant::now().checked_add(self.shutdown_grace).is_none() {
            return Err(Error::invalid("shutdown grace exceeds clock range"));
        }
        Ok(())
    }
}

#[derive(Default, Clone, Copy)]
struct Cost {
    bytes: u64,
    destinations: usize,
}

impl Cost {
    fn of(batch: &Batch) -> Result<Self> {
        let mut cost = Cost::default();
        for op in &batch.ops {
            if let OpKind::Notify { payload, .. } = &op.kind {
                cost.bytes = cost.bytes.saturating_add(payload.len() as u64);
            }
            if op.transfers().is_empty() {
                cost.destinations = cost.destinations.saturating_add(1);
            }
            for t in op.transfers() {
                let n = t.dsts.len().max(1);
                cost.destinations = cost.destinations.saturating_add(n);
                cost.bytes = t
                    .src
                    .len()
                    .checked_mul(n as u64)
                    .and_then(|n| cost.bytes.checked_add(n))
                    .ok_or_else(|| Error::invalid("batch payload size overflows"))?;
            }
        }
        Ok(cost)
    }
}

#[derive(Default)]
struct State {
    used: Cost,
    /// The part of `used` held by background batches.
    background: Cost,
    background_batches: usize,
    active: HashMap<u64, (Cost, Arc<BatchState>)>,
    publishing: usize,
    rejected: u64,
    background_rejected: u64,
}

fn share(limit: usize, percent: u8) -> usize {
    if percent >= 100 {
        return limit;
    }
    (limit / 100 * usize::from(percent) + limit % 100 * usize::from(percent) / 100).max(1)
}

fn share_bytes(limit: u64, percent: u8) -> u64 {
    if percent >= 100 {
        return limit;
    }
    (limit / 100 * u64::from(percent) + limit % 100 * u64::from(percent) / 100).max(1)
}

#[derive(Default)]
pub(crate) struct Admission {
    state: Mutex<State>,
    idle: Condvar,
}

impl Admission {
    pub fn begin(&self, id: u64, batch: &Batch, owner: &Arc<BatchState>) -> Result<()> {
        let core = &owner.core;
        let limits = &core.limits;
        let cost = Cost::of(batch)?;
        let mut st = self.state.lock();
        if core.is_closed() {
            return Err(Error::invalid("fabric is closed"));
        }
        let background = owner.ctl.prio == Priority::Background;
        if st.active.len() >= limits.batches
            || cost.destinations > limits.destinations - st.used.destinations
            || cost.bytes > limits.bytes - st.used.bytes
        {
            st.rejected += 1;
            st.background_rejected += u64::from(background);
            return Err(Error::NoSpace("fabric in-flight limit reached".into()));
        }
        if background {
            let pct = limits.background_percent;
            let bg = st.background;
            if st.background_batches >= share(limits.batches, pct)
                || bg.destinations + cost.destinations > share(limits.destinations, pct)
                || bg.bytes.saturating_add(cost.bytes) > share_bytes(limits.bytes, pct)
            {
                st.rejected += 1;
                st.background_rejected += 1;
                return Err(Error::NoSpace("fabric background share reached".into()));
            }
            st.background.bytes += cost.bytes;
            st.background.destinations += cost.destinations;
            st.background_batches += 1;
        }
        st.used.bytes += cost.bytes;
        st.used.destinations += cost.destinations;
        st.active.insert(id, (cost, owner.clone()));
        Ok(())
    }

    /// Release capacity before notifying dependents or waking a submitter.
    pub fn publishing(&self, id: u64) {
        let mut st = self.state.lock();
        let (cost, owner) = st
            .active
            .remove(&id)
            .expect("one completion per admitted batch");
        st.used.bytes -= cost.bytes;
        st.used.destinations -= cost.destinations;
        if owner.ctl.prio == Priority::Background {
            st.background.bytes -= cost.bytes;
            st.background.destinations -= cost.destinations;
            st.background_batches -= 1;
        }
        st.publishing += 1;
    }

    pub fn published(&self) {
        let mut st = self.state.lock();
        st.publishing -= 1;
        if st.publishing == 0 && st.active.is_empty() {
            self.idle.notify_all();
        }
    }

    pub fn wait(&self, until: Option<Instant>) -> bool {
        let mut st = self.state.lock();
        while st.publishing != 0 || !st.active.is_empty() {
            match until {
                Some(d) if Instant::now() >= d => return false,
                Some(d) => {
                    self.idle.wait_until(&mut st, d);
                }
                None => self.idle.wait(&mut st),
            }
        }
        true
    }

    pub fn cancel(&self) {
        let active: Vec<_> = self
            .state
            .lock()
            .active
            .values()
            .map(|(_, b)| b.ctl.clone())
            .collect();
        for ctl in active {
            ctl.cancel();
        }
    }

    pub fn observe(&self, out: &mut keel_observability::sources::Snapshot) -> bool {
        let Some(st) = self.state.try_lock() else {
            return false;
        };
        let (batches, used, rejected) = (st.active.len(), st.used, st.rejected);
        let bg_rejected = st.background_rejected;
        drop(st);
        out.gauge("transport_inflight_batches", batches as f64);
        out.gauge("transport_inflight_destinations", used.destinations as f64);
        out.gauge("transport_inflight_bytes", used.bytes as f64);
        out.counter("transport_admission_rejected_total", rejected);
        out.counter("transport_background_rejected_total", bg_rejected);
        true
    }

    pub fn metrics(&self, out: &mut Vec<(String, f64)>) {
        let st = self.state.lock();
        out.extend([
            ("inflight.batches".into(), st.active.len() as f64),
            ("inflight.destinations".into(), st.used.destinations as f64),
            ("inflight.bytes".into(), st.used.bytes as f64),
            ("admission.rejected".into(), st.rejected as f64),
            (
                "admission.background_rejected".into(),
                st.background_rejected as f64,
            ),
        ]);
    }
}
