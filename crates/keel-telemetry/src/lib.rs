//! Bounded, best-effort observation batches on a serving process's existing Link.
//! Owners keep driving the Link. Only the two telemetry mailboxes have dedicated consumers.

mod batch;
#[cfg(feature = "otlp")]
pub mod otlp;

use batch::{Batch, Payload};
use keel_link::{
    Addr, Endpoint, EndpointOpts, EpId, Error, Incoming, Link, Message, Peer, SendOpts, Spin,
    Target,
};
use keel_observability::{self as obs, Record, Tuning};
use std::sync::{
    Arc, Mutex, OnceLock,
    atomic::{AtomicU64, Ordering},
    mpsc::{self, Receiver, RecvTimeoutError, SyncSender},
};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const MASTER: &str = "keel.telemetry.collector";
const EXPORTER: &str = "keel.telemetry.exporter";
const BATCH: Message<(u64, Payload)> = Message::new("telemetry.batch", 1);
type Receipt = (u64, bool, Option<(Tuning, u64)>);
const RECEIPT: Message<Receipt> = Message::new("telemetry.receipt", 1);

const QUEUE: usize = 64;
const MAX_AGE: Duration = Duration::from_secs(2);
const RECEIPT_WAIT: Duration = Duration::from_millis(500);
const TICK: Duration = Duration::from_millis(20);
const DRAIN: Duration = Duration::from_millis(100);

// A new exporter on an existing Link must not accept a delayed receipt for a prior batch.
static NEXT_BATCH: AtomicU64 = AtomicU64::new(1);

/// Owns an endpoint and its consumer. Drop before closing the Link if draining is desired.
#[must_use]
pub struct Guard {
    tx: Option<SyncSender<Batch>>,
    stop: Arc<OnceLock<Instant>>,
    worker: Option<JoinHandle<()>>,
}

impl Guard {
    fn start(
        link: &Link,
        name: &'static str,
        tx: Option<SyncSender<Batch>>,
        run: impl FnOnce(Link, Endpoint, &OnceLock<Instant>) + Send + 'static,
    ) -> Result<Self, String> {
        let endpoint = link
            .endpoint(
                name,
                EndpointOpts {
                    spin: Spin::Off,
                    ..Default::default()
                },
            )
            .map_err(|e| format!("open {name}: {e}"))?;
        let link = link.clone();
        let stop = Arc::new(OnceLock::new());
        let signal = stop.clone();
        let worker = thread::Builder::new()
            .name("keel-telemetry".into())
            .spawn(move || run(link, endpoint, &signal))
            .map_err(|e| format!("start {name}: {e}"))?;
        Ok(Self {
            tx,
            stop,
            worker: Some(worker),
        })
    }

    /// Called from the observation writer. No disk, Link send or wait for queue space.
    /// The collector never forwards, even if installed as a writer sink.
    pub fn submit(&self, records: &[Record]) {
        if let Some(tx) = &self.tx {
            batch::submit(tx, records);
        }
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        let _ = self.stop.set(Instant::now() + DRAIN);
        self.tx.take();
        if let Some(worker) = self.worker.take()
            && worker.thread().id() != thread::current().id()
            && worker.join().is_err()
        {
            obs::count("keel_telemetry_worker_panics_total", 1);
        }
    }
}

/// Receive remote observations at the sole history owner.
pub fn master(link: &Link) -> Result<Guard, String> {
    collect(link, obs::try_ingest)
}

fn collect(
    link: &Link,
    ingest: impl Fn(Vec<Record>) -> bool + Send + 'static,
) -> Result<Guard, String> {
    Guard::start(link, MASTER, None, move |link, mut ep, stop| {
        loop {
            let incoming = if let Some(deadline) = stop.get() {
                if Instant::now() >= *deadline {
                    break;
                }
                let Some(item) = ep.poll() else {
                    break;
                };
                item
            } else {
                let Some(item) = ep.poll_timeout(Some(TICK)) else {
                    continue;
                };
                item
            };
            let Incoming::Message(msg) = incoming else {
                continue;
            };
            let from = msg.from();
            let Some(identity) = msg.source_session() else {
                continue;
            };
            if from.ep != EpId::of(EXPORTER) || msg.method() != BATCH.id() {
                continue;
            }
            let Ok((id, data)) = msg.take(&BATCH) else {
                obs::count("keel_telemetry_invalid_batches_total", 1);
                continue;
            };
            // Protect the current metrics for a peer that reconnected while queued.
            if link
                .session(from.peer)
                .is_some_and(|session| session != identity)
            {
                obs::count("keel_telemetry_stale_batches_total", 1);
                continue;
            }
            let records = link
                .peer_name(from.peer)
                .and_then(|peer| data.decode(&peer));
            let accepted = if let Some(records) = records {
                let n = records.len() as u64;
                let accepted = ingest(records);
                obs::count(
                    if accepted {
                        "keel_telemetry_received_total"
                    } else {
                        "keel_telemetry_overflow_total"
                    },
                    n,
                );
                accepted
            } else {
                obs::count("keel_telemetry_invalid_batches_total", 1);
                false
            };
            // The receipt confirms recorder admission, independent of persistence. Normal
            // messages can be dropped without consuming the urgent control budget.
            if ep
                .send(
                    Target::Session(from, identity.0),
                    &RECEIPT,
                    (id, accepted, obs::distribution()),
                    SendOpts::default(),
                )
                .is_err()
            {
                obs::count("keel_telemetry_receipt_failures_total", 1);
            }
        }
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Destination {
    peer: Peer,
    // A later handoff can return to a peer whose original session is still open.
    generation: u64,
}

/// A collector follows the active router on a single Link across handoffs.
#[derive(Clone)]
pub struct CollectorRoute(Arc<Mutex<Destination>>);

impl From<Addr> for CollectorRoute {
    fn from(router: Addr) -> Self {
        Self(Arc::new(Mutex::new(Destination {
            peer: router.peer,
            generation: 0,
        })))
    }
}

impl CollectorRoute {
    fn current(&self) -> std::sync::MutexGuard<'_, Destination> {
        // A failed exporter thread must not poison a subsequent controller switch.
        self.0.lock().unwrap_or_else(|err| err.into_inner())
    }

    /// Switch at local send admission. Unconfirmed batches stay with their sender.
    pub fn redirect(&self, router: Addr) {
        let mut route = self.current();
        route.peer = router.peer;
        route.generation = route.generation.wrapping_add(1);
    }

    /// Start an exporter. Redirect another clone when the active router changes.
    pub fn forward(self, link: &Link) -> Result<Guard, String> {
        if self.current().peer == Peer::LOCAL {
            return Err("telemetry forwarding requires a remote router".into());
        }
        let (tx, rx) = mpsc::sync_channel(QUEUE);
        Guard::start(link, EXPORTER, Some(tx), move |link, ep, stop| {
            export(&link, ep, &self, rx, stop);
        })
    }
}

/// Use the router peer on this Link. Re-resolve the session on each unsent batch.
pub fn forward(link: &Link, router: Addr) -> Result<Guard, String> {
    CollectorRoute::from(router).forward(link)
}

fn expired(stop: &OnceLock<Instant>, until: Instant) -> bool {
    let now = Instant::now();
    now >= until || stop.get().is_some_and(|deadline| now >= *deadline)
}

fn export(
    link: &Link,
    mut ep: Endpoint,
    route: &CollectorRoute,
    rx: Receiver<Batch>,
    stop: &OnceLock<Instant>,
) {
    let mut pending = None;
    loop {
        let mut batch = match pending.take() {
            Some(batch) => batch,
            None => match rx.recv_timeout(TICK) {
                Ok(batch) => batch,
                Err(RecvTimeoutError::Disconnected) => break,
                Err(RecvTimeoutError::Timeout) => {
                    // Release late frames even when the writer is idle.
                    for _ in 0..QUEUE {
                        if ep.poll().is_none() {
                            break;
                        }
                    }
                    continue;
                }
            },
        };
        // Avoid expiring fresh submissions together with an old backlog.
        while batch.created.elapsed() < MAX_AGE - TICK
            && let Ok(next) = rx.try_recv()
        {
            if !batch.merge(&next) {
                pending = Some(next);
                break;
            }
        }
        let outcome = deliver(link, &mut ep, route, &batch, stop);
        obs::count(outcome, batch.count as u64);
    }
}

fn deliver(
    link: &Link,
    ep: &mut Endpoint,
    route: &CollectorRoute,
    batch: &Batch,
    stop: &OnceLock<Instant>,
) -> &'static str {
    let id = NEXT_BATCH.fetch_add(1, Ordering::Relaxed);
    let (destination, target, session) = loop {
        if expired(stop, batch.created + MAX_AGE) {
            return "keel_telemetry_dropped_total";
        }
        // Serialize only local admission with redirect. Never hold the route
        // across a backoff or a wait for the receiver.
        let current = route.current();
        let target = Addr {
            peer: current.peer,
            ep: EpId::of(MASTER),
        };
        if target.peer == Peer::LOCAL {
            return "keel_telemetry_send_failures_total";
        }
        if let Some(session) = link.session(target.peer) {
            let sent = ep.send_notify(
                Target::Session(target, session.0),
                &BATCH,
                (id, batch.payload.clone()),
                SendOpts::default(),
            );
            match sent {
                Ok(()) => break (*current, target, session),
                Err(Error::Full) => {
                    drop(current);
                    let _ = ep.poll_timeout(Some(TICK));
                    continue;
                }
                Err(Error::NoRoute | Error::PeerLost) => {}
                Err(_) => return "keel_telemetry_send_failures_total",
            }
        }
        drop(current);
        thread::sleep(TICK);
    };
    // A sender has at most one outstanding batch during normal operation. Do not replay
    // ambiguous deliveries: losing a receipt must not double-count traffic at the master.
    let until = Instant::now() + RECEIPT_WAIT;
    while !expired(stop, until)
        && link.session(target.peer) == Some(session)
        && *route.current() == destination
    {
        let Some(Incoming::Message(msg)) = ep.poll_timeout(Some(TICK)) else {
            continue;
        };
        if msg.from() == target
            && msg.source_session() == Some(session)
            && let Ok((ack, accepted, tuning)) = msg.take(&RECEIPT)
            && ack == id
            && link.session(target.peer) == Some(session)
        {
            let current = route.current();
            if *current != destination {
                break;
            }
            obs::apply_remote(tuning);
            return if accepted {
                "keel_telemetry_acknowledged_total"
            } else {
                "keel_telemetry_rejected_total"
            };
        }
    }
    "keel_telemetry_unconfirmed_total"
}

#[cfg(test)]
mod tests;
