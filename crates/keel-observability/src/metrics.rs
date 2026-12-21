//! Workers update a cached handle. Only registration and scraping touch the registry lock.
use super::*;
use std::{cell::RefCell, fmt::Write};
const BOUNDS: [f64; 18] = [
    0.00001, 0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1., 2.5, 5.,
    10., 30., 120.,
];
const RATES: [f64; 18] = [
    1., 2., 4., 8., 10., 15., 20., 25., 30., 40., 50., 60., 80., 100., 150., 200., 300., 500.,
];
fn boundaries(name: &str) -> &'static [f64] {
    if name.ends_with("tokens_per_second") {
        &RATES
    } else {
        &BOUNDS
    }
}

#[derive(Default)]
struct Histogram {
    bins: [AtomicU64; 19],
    sum: AtomicU64,
}
impl Histogram {
    fn record(&self, name: &str, val: f64) {
        self.bins[boundaries(name).partition_point(|b| *b < val)].fetch_add(1, Relaxed);
        self.sum.fetch_add((val * 1e9) as u64, Relaxed);
    }
}
enum Meter {
    Counter(AtomicU64),
    Gauge(AtomicU64),
    Distribution(Histogram),
}
type Series = BTreeMap<String, f64>;
#[derive(Default)]
struct PeerMetrics {
    published: Option<(Instant, Arc<Series>)>,
    instance: String,
    assembling: Series,
    next: Option<(u64, u64, u64)>,
}
#[derive(Default)]
pub(super) struct Registry {
    meters: Mutex<BTreeMap<&'static str, Arc<Meter>>>,
    remote: Mutex<HashMap<String, PeerMetrics>>,
}
thread_local! {
 static CACHE:RefCell<(u64,HashMap<&'static str,Arc<Meter>>)>=RefCell::default();
}
static GENERATION: AtomicU64 = AtomicU64::new(0);
pub(super) fn reset() {
    GENERATION.fetch_add(1, Relaxed);
}
fn update(name: &'static str, create: impl FnOnce() -> Meter, update: impl FnOnce(&Meter)) {
    if !indexed() {
        return;
    }
    CACHE.with_borrow_mut(|slot| {
        let gen_id = GENERATION.load(Relaxed);
        if gen_id != slot.0 {
            slot.0 = gen_id;
            slot.1.clear()
        }
        if let Some(m) = slot.1.get(name) {
            update(m);
            return;
        }
        if let Some(h) = CURRENT.load().as_ref() {
            let meter = h
                .metrics
                .meters
                .lock()
                .entry(name)
                .or_insert_with(|| Arc::new(create()))
                .clone();
            update(&meter);
            slot.1.insert(name, meter);
        }
    })
}
pub fn count(name: &'static str, amount: u64) {
    update(
        name,
        || Meter::Counter(AtomicU64::new(0)),
        |m| {
            if let Meter::Counter(v) = m {
                v.fetch_add(amount, Relaxed);
            }
        },
    )
}
pub fn gauge(name: &'static str, value: f64) {
    if value.is_finite() {
        update(
            name,
            || Meter::Gauge(AtomicU64::new(0)),
            |m| {
                if let Meter::Gauge(v) = m {
                    v.store(value.to_bits(), Relaxed)
                }
            },
        )
    }
}
pub fn observe(name: &'static str, seconds: f64) {
    if seconds >= 0. && seconds.is_finite() {
        update(
            name,
            || Meter::Distribution(Histogram::default()),
            |m| {
                if let Meter::Distribution(h) = m {
                    h.record(name, seconds)
                }
            },
        )
    }
}

pub(super) fn delivery(r: &Record) {
    count("http_requests_total", 1);
    if r.event == "request.completed" && r.fields.get("stream") == Some(&Value::Bool(true)) {
        count("generation_successful_streams_total", 1);
        count(
            "generation_measured_streams_total",
            u64::from(r.fields.contains_key("delivery_tps")),
        );
        count(
            "generation_unaligned_streams_total",
            u64::from(r.fields.get("tokens_aligned") == Some(&Value::Bool(false))),
        );
    }
    if r.event == "request.failed"
        && r.fields.get("http_status").and_then(Value::as_u64) == Some(200)
    {
        count("http_failed_after_200_total", 1);
    }
    if r.fields.get("slow") == Some(&Value::Bool(true)) {
        count("http_slow_requests_total", 1);
    }
    count(
        match r.event.as_str() {
            "request.completed" => "http_completed_total",
            "request.rejected" => "http_rejected_total",
            "request.cancelled" => "http_cancelled_total",
            "request.failed" => "http_failed_total",
            _ => "http_abandoned_total",
        },
        1,
    );
    for (field, name) in [
        ("ttft_us", "generation_ttft_seconds"),
        ("max_output_gap_us", "generation_max_output_gap_seconds"),
        ("output_tail_us", "generation_output_tail_seconds"),
        ("total_us", "http_request_duration_seconds"),
        ("first_frame_us", "generation_first_frame_seconds"),
    ] {
        if let Some(us) = r.fields.get(field).and_then(Value::as_u64) {
            observe(name, us as f64 * 1e-6)
        }
    }
    if let Some(rate) = r.fields.get("delivery_tps").and_then(Value::as_f64) {
        observe("generation_delivery_tokens_per_second", rate);
    }
}
impl Registry {
    fn snapshot(&self, h: &Hub) -> BTreeMap<String, f64> {
        let mut out = BTreeMap::new();
        let meters = self.meters.lock().clone();
        for (name, m) in meters {
            let n = format!("keel_{}", name.trim_start_matches("keel_"));
            match m.as_ref() {
                Meter::Counter(v) => {
                    out.insert(n, v.load(Relaxed) as f64);
                }
                Meter::Gauge(v) => {
                    out.insert(n, f64::from_bits(v.load(Relaxed)));
                }
                Meter::Distribution(hist) => {
                    let mut total = 0u64;
                    for (idx, b) in hist.bins.iter().enumerate() {
                        total = total.saturating_add(b.load(Relaxed));
                        out.insert(format!("{n}__bucket_{idx}"), total as f64);
                    }
                    out.insert(format!("{n}_count"), total as f64);
                    out.insert(format!("{n}_sum"), hist.sum.load(Relaxed) as f64 * 1e-9);
                }
            }
        }
        for (n, v) in [
            ("events_total", h.received.load(Relaxed)),
            ("dropped_total", h.dropped.load(Relaxed)),
            ("writer_errors_total", h.writer_errors.load(Relaxed)),
            ("output_dropped_total", h.output_dropped.load(Relaxed)),
            ("output_queue_bytes", h.output_bytes.load(Relaxed) as u64),
            ("queue_depth", h.pending.load(Relaxed) as u64),
        ] {
            out.insert(format!("keel_observability_{n}"), v as f64);
        }
        if let Value::Object(values) = h.loss.snapshot() {
            for (name, v) in values {
                let suffix = if name == "last_output_drop_us" {
                    ""
                } else {
                    "_total"
                };
                out.insert(
                    format!("keel_observability_output_{name}{suffix}"),
                    v.as_f64().unwrap_or(0.),
                );
            }
        }
        out.insert(
            "keel_http_requests_active".into(),
            h.store
                .lock()
                .active
                .values()
                .filter(|r| r.instance == h.instance)
                .count() as f64,
        );
        out
    }
    pub fn collect(&self, h: &Hub) -> Vec<Record> {
        let values: Vec<_> = self.snapshot(h).into_iter().collect();
        let total = values.len().div_ceil(32);
        values
            .chunks(32)
            .enumerate()
            .map(|(i, chunk)| Record {
                timestamp_us: now_us(),
                source: h.source.clone(),
                instance: h.instance.clone(),
                sequence: h.seq.fetch_add(1, Relaxed),
                component: "observability".into(),
                event: "telemetry.metrics".into(),
                level: "info".into(),
                fields: chunk
                    .iter()
                    .map(|(k, v)| (k.clone(), Value::from(*v)))
                    .chain([("index".into(), i.into()), ("parts".into(), total.into())])
                    .collect(),
                ..Record::default()
            })
            .collect()
    }
    pub fn receive(&self, r: Record) {
        let index = r.fields.get("index").and_then(Value::as_u64).unwrap_or(0);
        let parts = r.fields.get("parts").and_then(Value::as_u64).unwrap_or(1);
        if index >= parts || parts > 128 {
            return;
        }
        let mut peers = self.remote.lock();
        if peers.len() >= 256 && !peers.contains_key(&r.source) {
            peers.retain(|_, v| {
                v.published
                    .as_ref()
                    .is_some_and(|(t, _)| t.elapsed().as_secs() < 30)
            });
            if peers.len() >= 256 {
                return;
            }
        }
        let peer = peers.entry(r.source).or_default();
        if index == 0 {
            if peer.instance != r.instance {
                peer.published = None;
                peer.instance = r.instance;
            }
            peer.assembling.clear();
        } else if peer.instance != r.instance || peer.next != Some((r.sequence, index, parts)) {
            return;
        }
        peer.next = Some((r.sequence.wrapping_add(1), index + 1, parts));
        for (k, v) in r.fields {
            if k.starts_with("keel_")
                && k.len() < 128
                && k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                && peer.assembling.len() < 4096
                && let Some(f) = v.as_f64().filter(|n| n.is_finite())
            {
                peer.assembling.insert(k, f);
            }
        }
        // Never expose a mixture of histogram buckets from two different scrapes.
        if index + 1 == parts {
            let old = peer.published.replace((
                Instant::now(),
                Arc::new(std::mem::take(&mut peer.assembling)),
            ));
            peer.next = None;
            drop(peers);
            drop(old);
        }
    }

    // Hold the registry lock only while retaining immutable publications.
    // Incomplete samples stay private to the collector.
    fn publications(&self) -> Vec<(String, Arc<Series>)> {
        self.remote
            .lock()
            .iter()
            .filter_map(|(source, peer)| {
                let (at, fields) = peer.published.as_ref()?;
                (at.elapsed() < Duration::from_secs(30)).then(|| (source.clone(), fields.clone()))
            })
            .collect()
    }

    pub fn render(&self, h: &Hub) -> String {
        let local = self.snapshot(h);
        let mut out = String::new();
        let mut append = |source: &str, fields: &BTreeMap<String, f64>| {
            let source = source
                .replace('\\', "\\\\")
                .replace('"', "\\\"")
                .replace('\n', "\\n");
            for (name, v) in fields {
                if let Some((base, i)) = name.rsplit_once("__bucket_")
                    && let Ok(i) = i.parse::<usize>()
                {
                    let bound = boundaries(base)
                        .get(i)
                        .map_or_else(|| "+Inf".into(), f64::to_string);
                    let _ = writeln!(
                        out,
                        "{base}_bucket{{source=\"{source}\",le=\"{bound}\"}} {v}"
                    );
                } else {
                    let _ = writeln!(out, "{name}{{source=\"{source}\"}} {v}");
                }
            }
        };
        append(&h.source, &local);
        for (source, fields) in self.publications() {
            if source != h.source {
                append(&source, &fields)
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scrapes_keep_one_complete_generation_during_partial_refresh() {
        let registry = Registry::default();
        let receive = |sequence: u64, index: u64, parts: u64, instance: &str| {
            registry.receive(Record {
                sequence,
                instance: instance.into(),
                source: "worker".into(),
                fields: serde_json::Map::from_iter([
                    ("index".into(), index.into()),
                    ("parts".into(), parts.into()),
                    (format!("keel_counter_{index}"), sequence.into()),
                ]),
                ..Default::default()
            });
        };
        receive(1, 0, 1, "a");
        let initial = registry.publications().pop().unwrap().1;
        receive(2, 0, 3, "a");
        receive(3, 2, 3, "a");
        receive(3, 1, 2, "a");
        assert!(Arc::ptr_eq(&initial, &registry.publications()[0].1));
        receive(3, 1, 3, "a");
        receive(4, 2, 3, "a");
        let current = registry.publications().pop().unwrap().1;
        assert_eq!(current.len(), 3);
        assert_eq!(current["keel_counter_0"], 2.);
        assert_eq!(initial["keel_counter_0"], 1.);
        receive(5, 0, 2, "b");
        receive(6, 1, 2, "a");
        assert!(registry.publications().is_empty());
        receive(6, 1, 2, "b");
        assert_eq!(registry.publications()[0].1["keel_counter_1"], 6.);
    }
}
