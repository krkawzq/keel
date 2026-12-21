use std::collections::HashMap;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use crate::{Incarnation, MethodId, Peer, SessionId};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReceivePressure {
    /// Live encoded buffers and their mailbox event allowance, in bytes.
    pub buffered: usize,
    /// Whether delivery backlog has paused reads across the Link.
    pub paused: bool,
    /// Byte reservations for incomplete large frames, independent of delivery.
    pub assembly_reserved: usize,
    pub assembly_limit: usize,
    /// Connections waiting to start a large body, in arrival order.
    pub waiting_connections: usize,
}

#[derive(Debug, Clone, Default)]
pub struct LinkStats {
    pub sessions: Vec<SessionStats>,
    /// Per-method telemetry is bounded to at most 4096 distinct IDs per Link.
    pub methods: HashMap<MethodId, MethodStats>,
    pub no_endpoint: u64,
    pub fenced: u64,
    pub late_replies: u64,
    pub protocol_errors: u64,
    pub dial_failures: u64,
    pub sessions_up: u64,
    pub sessions_down: u64,
    /// Live encoded buffer capacities plus one event allowance per buffer.
    pub recv_buffered: usize,
}

#[derive(Debug, Clone)]
pub struct SessionStats {
    pub peer: Peer,
    pub name: String,
    pub session: SessionId,
    pub incarnation: Incarnation,
    pub last_rtt: Option<Duration>,
    pub min_rtt: Option<Duration>,
    pub clock_offset_ns: Option<i64>,
    pub sent_frames: u64,
    pub recv_frames: u64,
    pub sent_bytes: u64,
    pub recv_bytes: u64,
    pub normal_queued: usize,
    pub urgent_queued: usize,
    pub writev_calls: u64,
}

#[derive(Debug, Clone, Default)]
pub struct MethodStats {
    pub sent: u64,
    pub received: u64,
    pub one_way: Histogram,
    pub round_trip: Histogram,
}

#[derive(Debug, Clone, Default)]
pub struct Histogram {
    count: u64,
    buckets: Vec<u64>,
}

impl Histogram {
    pub fn count(&self) -> u64 {
        self.count
    }

    pub fn quantile(&self, q: f64) -> Option<Duration> {
        if self.count == 0 || !(0.0..=1.0).contains(&q) {
            return None;
        }
        let rank = ((self.count as f64 * q).ceil() as u64).max(1);
        let mut total = 0;
        let index = self.buckets.iter().position(|n| {
            total += *n;
            total >= rank
        })?;
        if index == 0 {
            return Some(Duration::ZERO);
        }
        let exponent = (index - 1) / 8;
        let sub = ((index - 1) % 8) as u64;
        let base = 1u64 << exponent;
        let offset = if exponent < 3 {
            sub >> (3 - exponent)
        } else {
            sub << (exponent - 3)
        };
        Some(Duration::from_nanos(base + offset))
    }
}

use parking_lot::RwLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const BUCKETS: usize = 1 + 64 * 8;

pub(crate) struct HistogramCounter([AtomicU64; BUCKETS]);

impl Default for HistogramCounter {
    fn default() -> Self {
        Self(std::array::from_fn(|_| AtomicU64::new(0)))
    }
}

impl HistogramCounter {
    pub(crate) fn record(&self, ns: u64) {
        let bucket = if ns == 0 {
            0
        } else {
            let exponent = ns.ilog2();
            let base = 1u64 << exponent;
            let offset = ns - base;
            let sub = if exponent < 3 {
                offset << (3 - exponent)
            } else {
                offset >> (exponent - 3)
            };
            1 + exponent as usize * 8 + sub as usize
        };
        self.0[bucket].fetch_add(1, Relaxed);
    }

    fn snapshot(&self) -> Histogram {
        let buckets: Vec<_> = self.0.iter().map(|v| v.load(Relaxed)).collect();
        Histogram {
            count: buckets.iter().sum(),
            buckets,
        }
    }
}

#[derive(Default)]
struct MethodCounters {
    sent: AtomicU64,
    received: AtomicU64,
    one_way: HistogramCounter,
    round_trip: HistogramCounter,
}

// Each method owns two histograms. Remote IDs must not grow this table
// indefinitely, even when messages are consumed as quickly as they arrive.
const FAST_SLOTS: usize = 32;
const MAX_COLLISIONS: usize = 4096 - FAST_SLOTS;

#[derive(Default)]
pub(crate) struct Counters {
    slots: [OnceLock<(MethodId, Box<MethodCounters>)>; FAST_SLOTS],
    methods: RwLock<HashMap<MethodId, Arc<MethodCounters>>>,
    pub no_endpoint: AtomicU64,
    pub fenced: AtomicU64,
    pub late_replies: AtomicU64,
    pub protocol_errors: AtomicU64,
    pub dial_failures: AtomicU64,
    pub sessions_up: AtomicU64,
    pub sessions_down: AtomicU64,
}

impl Counters {
    fn with_method(&self, id: MethodId, update: impl FnOnce(&MethodCounters)) {
        // A matching slot stays valid for the lifetime of these counters.
        let slot = &self.slots[id.0 as usize & (self.slots.len() - 1)];
        let (key, method) = slot.get_or_init(|| (id, Box::default()));
        if *key == id {
            update(method);
            return;
        }
        let methods = self.methods.read();
        if let Some(method) = methods.get(&id) {
            update(method);
            return;
        }
        if methods.len() >= MAX_COLLISIONS {
            return;
        }
        drop(methods);
        let mut methods = self.methods.write();
        let full = methods.len() >= MAX_COLLISIONS;
        match methods.entry(id) {
            std::collections::hash_map::Entry::Occupied(entry) => update(entry.get()),
            std::collections::hash_map::Entry::Vacant(entry) if !full => {
                update(entry.insert(Arc::default()))
            }
            _ => {}
        }
    }

    pub(crate) fn sent(&self, id: MethodId) {
        self.with_method(id, |method| {
            method.sent.fetch_add(1, Relaxed);
        });
    }

    pub(crate) fn received(&self, id: MethodId, latency: Option<u64>) {
        self.with_method(id, |method| {
            method.received.fetch_add(1, Relaxed);
            if let Some(latency) = latency {
                method.one_way.record(latency);
            }
        });
    }

    pub(crate) fn round_trip(&self, id: MethodId, latency: u64) {
        self.with_method(id, |method| method.round_trip.record(latency));
    }

    pub(crate) fn observe(&self, out: &mut keel_observability::sources::Snapshot) -> bool {
        let Some(methods) = self.methods.try_read() else {
            return false;
        };
        // Only the collision table needs cloning. Scan the histogram bins
        // after releasing the lock required by newly encountered methods.
        let collisions = methods.values().cloned().collect::<Vec<_>>();
        drop(methods);
        let mut rpc = Histogram {
            count: 0,
            buckets: vec![0; BUCKETS],
        };
        let mut sent = 0u64;
        let mut received = 0u64;
        let fast = self
            .slots
            .iter()
            .filter_map(|slot| slot.get().map(|(_, m)| m.as_ref()));
        for m in fast.chain(collisions.iter().map(Arc::as_ref)) {
            sent = sent.saturating_add(m.sent.load(Relaxed));
            received = received.saturating_add(m.received.load(Relaxed));
            for (bucket, source) in rpc.buckets.iter_mut().zip(&m.round_trip.0) {
                *bucket = bucket.saturating_add(source.load(Relaxed));
            }
        }
        rpc.count = rpc.buckets.iter().copied().fold(0, u64::saturating_add);
        out.counter("link_messages_sent_total", sent);
        out.counter("link_messages_received_total", received);
        out.counter("link_round_trips_total", rpc.count);
        if let Some(p99) = rpc.quantile(0.99) {
            out.peak("link_worst_rpc_p99_seconds", p99.as_secs_f64());
        }
        out.counter("link_no_endpoint_total", self.no_endpoint.load(Relaxed));
        out.counter("link_fenced_total", self.fenced.load(Relaxed));
        out.counter("link_late_replies_total", self.late_replies.load(Relaxed));
        out.counter(
            "link_protocol_errors_total",
            self.protocol_errors.load(Relaxed),
        );
        out.counter("link_dial_failures_total", self.dial_failures.load(Relaxed));
        out.counter(
            "link_session_connects_total",
            self.sessions_up.load(Relaxed),
        );
        out.counter(
            "link_session_disconnects_total",
            self.sessions_down.load(Relaxed),
        );
        true
    }

    pub(crate) fn snapshot(&self, recv_buffered: usize, sessions: Vec<SessionStats>) -> LinkStats {
        let methods = self
            .methods
            .read()
            .iter()
            .map(|(id, m)| (id, m.as_ref()))
            .chain(
                self.slots
                    .iter()
                    .filter_map(|slot| slot.get().map(|(id, method)| (id, method.as_ref()))),
            )
            .map(|(id, m)| {
                (
                    *id,
                    MethodStats {
                        sent: m.sent.load(Relaxed),
                        received: m.received.load(Relaxed),
                        one_way: m.one_way.snapshot(),
                        round_trip: m.round_trip.snapshot(),
                    },
                )
            })
            .collect();
        LinkStats {
            methods,
            sessions,
            no_endpoint: self.no_endpoint.load(Relaxed),
            fenced: self.fenced.load(Relaxed),
            late_replies: self.late_replies.load(Relaxed),
            protocol_errors: self.protocol_errors.load(Relaxed),
            dial_failures: self.dial_failures.load(Relaxed),
            sessions_up: self.sessions_up.load(Relaxed),
            sessions_down: self.sessions_down.load(Relaxed),
            recv_buffered,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_use_eight_subdivisions_per_octave() {
        let histogram = HistogramCounter::default();
        for ns in [0, 1, 8, 128, 255, 256, u64::MAX] {
            histogram.record(ns);
        }
        let histogram = histogram.snapshot();
        assert_eq!(histogram.count(), 7);
        assert_eq!(histogram.quantile(0.0), Some(Duration::ZERO));
        assert_eq!(histogram.quantile(0.5), Some(Duration::from_nanos(128)));
        assert_eq!(histogram.quantile(0.7), Some(Duration::from_nanos(240)));
        assert_eq!(
            histogram.quantile(1.0),
            Some(Duration::from_nanos(u64::MAX - (1 << 60) + 1))
        );
        assert_eq!(histogram.quantile(f64::NAN), None);
    }

    #[test]
    fn method_limit_keeps_existing_counters_live() {
        let counters = Counters::default();
        for i in 0..MAX_COLLISIONS + 10 {
            counters.received(MethodId((i * FAST_SLOTS) as u64), None);
        }
        let tracked = MethodId(FAST_SLOTS as u64);
        counters.received(tracked, None);
        let methods = counters.methods.read();
        assert_eq!(methods.len(), MAX_COLLISIONS);
        assert_eq!(methods[&tracked].received.load(Relaxed), 2);
    }

    #[test]
    fn method_counters_keep_colliding_ids_separate() {
        let counters = Counters::default();
        let first = MethodId(3);
        let second = MethodId(first.0 + counters.slots.len() as u64);
        counters.sent(first);
        counters.received(first, Some(1500));
        counters.sent(second);
        counters.sent(second);
        counters.round_trip(second, 3000);
        let methods = counters.snapshot(0, Vec::new()).methods;
        assert_eq!(methods.len(), 2);
        assert_eq!(methods[&first].sent, 1);
        assert_eq!(methods[&first].received, 1);
        assert_eq!(methods[&first].one_way.count(), 1);
        assert_eq!(methods[&first].round_trip.count(), 0);
        assert_eq!(methods[&second].sent, 2);
        assert_eq!(methods[&second].received, 0);
        assert_eq!(methods[&second].round_trip.count(), 1);
    }
}
