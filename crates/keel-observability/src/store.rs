//! The consumer owns mutation. Queries clone references under the lock, then
//! filter, sort and serialize off the serving loops.
use super::*;

fn stall_window_ms(base: u64, stage: Option<&str>, tokens: u64) -> u64 {
    if matches!(stage, Some("prefill_queue" | "prefill")) {
        base.saturating_mul(tokens.div_ceil(262_144).clamp(1, 4))
    } else {
        base
    }
}

#[test]
fn long_prefill_stall_window_does_not_mask_decode_stalls() {
    assert_eq!(
        stall_window_ms(30_000, Some("prefill_queue"), 524_288),
        60_000
    );
    assert_eq!(stall_window_ms(30_000, Some("prefill"), 1_048_576), 120_000);
    assert_eq!(stall_window_ms(30_000, Some("prefill"), 0), 30_000);
    assert_eq!(stall_window_ms(30_000, Some("decode"), 1_048_576), 30_000);
    assert_eq!(stall_window_ms(0, Some("prefill"), u64::MAX), 0);
}

pub fn terminal(r: &Record) -> bool {
    is_terminal(&r.component, &r.event)
}
pub(super) fn is_terminal(component: &str, event: &str) -> bool {
    component == "gateway"
        && matches!(
            event,
            "request.completed"
                | "request.failed"
                | "request.cancelled"
                | "request.rejected"
                | "request.abandoned"
        )
}
pub fn incident(r: &Record) -> bool {
    matches!(r.level.as_str(), "error" | "warn")
        || r.event == "incident"
        || r.fields.get("slow") == Some(&Value::Bool(true))
}
pub(super) fn cost(r: &Record) -> usize {
    512 + r.source.len()
        + r.instance.len()
        + r.component.len()
        + r.event.len()
        + r.request_id.len()
        + r.req_id.len()
        + r.level.len()
        + r.fields
            .iter()
            .map(|(k, v)| 128 + k.len() + v.as_str().map_or(0, str::len))
            .sum::<usize>()
}
const REPLAY_WINDOW: usize = 2048;
const REPLAY_LIMIT: usize = 64;

// Absolute offsets survive deque rotation. Index only unsampled details,
// and expire offsets on both byte eviction and replay window rollover.
#[derive(Default)]
struct FlightIndex {
    by_request: HashMap<Arc<str>, VecDeque<u64>>,
    order: VecDeque<(u64, Arc<str>)>,
}
impl FlightIndex {
    fn track(&mut self, r: &Record, first: u64, len: usize) {
        let floor = first + len.saturating_sub(REPLAY_WINDOW) as u64;
        while self
            .order
            .front()
            .is_some_and(|(offset, _)| *offset < floor)
        {
            let (offset, id) = self.order.pop_front().unwrap();
            if let Some(entries) = self.by_request.get_mut(&id)
                && entries.front() == Some(&offset)
            {
                entries.pop_front();
                if entries.is_empty() {
                    self.by_request.remove(&id);
                }
            }
        }
        if len != 0 && !r.request_id.is_empty() && r.fields.contains_key("flight") {
            let id: Arc<str> = Arc::from(r.request_id.as_str());
            let offset = first + len as u64 - 1;
            self.by_request
                .entry(id.clone())
                .or_default()
                .push_back(offset);
            self.order.push_back((offset, id));
        }
    }
}

#[derive(Default)]
pub(super) struct Store {
    pub recent: VecDeque<Arc<Record>>,
    pub active: HashMap<String, Arc<Record>>,
    pub evicted: u64,
    bytes: usize,
    pub(super) active_bytes: usize,
    pub archive: archive::Archive,
    exceptional: archive::Archive,
    pub journal: diagnostics::Journal,
    rolled: u64,
    flight: FlightIndex,
    incident_rolled: u64,
    incidents: VecDeque<Arc<Record>>,
    incident_bytes: usize,
}
fn push(
    q: &mut VecDeque<Arc<Record>>,
    bytes: &mut usize,
    r: &Arc<Record>,
    limit: usize,
    cap: usize,
    rolled: &mut u64,
) {
    *bytes += cost(r);
    q.push_back(r.clone());
    while q.len() > cap || *bytes > limit {
        *rolled += 1;
        *bytes -= cost(&q.pop_front().unwrap())
    }
}
impl Store {
    pub fn retention(&self) -> Value {
        json!({
          "summaries":self.archive.status(),
          "exceptional":self.exceptional.status(),
          "recent":{"evicted":self.rolled,"oldest_us":self.recent.front().map(|r|r.timestamp_us),"records":self.recent.len(),"bytes":self.bytes},
          "incidents":{"evicted":self.incident_rolled,"oldest_us":self.incidents.front().map(|r|r.timestamp_us),"records":self.incidents.len(),"bytes":self.incident_bytes},
          "journal_evicted":self.journal.evictions
        })
    }
    fn retain_exception(&mut self, r: &Record, cfg: &Config) {
        if r.event != "request.completed"
            || incident(r)
            || ["had_stall", "retry"]
                .iter()
                .any(|key| r.fields.get(*key) == Some(&Value::Bool(true)))
        {
            self.exceptional
                .insert(r, cfg.memory_mb * 1024 * 1024 / 16, cfg.history_capacity);
        }
    }
    pub fn enrich(&mut self, r: &mut Record, cfg: &Config) {
        if r.request_id.is_empty() {
            return;
        }
        if terminal(r) {
            if let Some(prev) = self.active.get(&r.request_id) {
                for (k, v) in &prev.fields {
                    if !matches!(
                        k.as_str(),
                        "stage"
                            | "stalled"
                            | "blocked_reason"
                            | "queue_depth"
                            | "last_progress_us"
                            | "delivered_tokens"
                            | "delivery_tps"
                            | "tokens_aligned"
                            | "ttft_us"
                            | "max_output_gap_us"
                    ) {
                        r.fields.entry(k.clone()).or_insert_with(|| v.clone());
                    }
                }
            }
            r.fields.entry("retry").or_insert(false.into());
            if r.fields.get("retry") == Some(&Value::Bool(true)) {
                r.fields.insert(
                    "retry_result".into(),
                    if r.event == "request.completed" {
                        "recovered"
                    } else {
                        "unrecovered"
                    }
                    .into(),
                );
            }
        } else if r.event != "request.started" && !self.active.contains_key(&r.request_id) {
            if let Some(mut row) = self.archive.get(&r.request_id) {
                diagnostics::merge(&mut row, r);
                self.retain_exception(&row, cfg);
                self.archive.insert(
                    &row,
                    cfg.memory_mb * 1024 * 1024 * 3 / 8,
                    cfg.history_capacity,
                );
            } else if let Some(mut row) = self.exceptional.get(&r.request_id) {
                diagnostics::merge(&mut row, r);
                self.retain_exception(&row, cfg);
            }
        }
    }
    pub fn insert(&mut self, r: Arc<Record>, cfg: &Config) -> Vec<Record> {
        let mut replay = Vec::new();
        let id = &r.request_id;
        let limit = cfg.memory_mb * 1024 * 1024;
        self.journal.ingest(&r, limit / 16);
        if !id.is_empty() {
            if terminal(&r) {
                if let Some(old) = self.active.remove(id) {
                    self.active_bytes -= cost(&old);
                }
                self.retain_exception(&r, cfg);
                self.archive.insert(&r, limit * 3 / 8, cfg.history_capacity);
            } else if r.event == "request.started" && r.component == "gateway" {
                if self.active_bytes + cost(&r) <= limit / 8 && self.active.len() < 65536 {
                    if let Some(old) = self.active.insert(id.clone(), r.clone()) {
                        self.active_bytes -= cost(&old);
                    }
                    self.active_bytes += cost(&r);
                } else {
                    self.evicted += 1
                }
            } else if let Some(prev) = self.active.get_mut(id) {
                let last = prev
                    .fields
                    .get("last_progress_us")
                    .and_then(Value::as_u64)
                    .unwrap_or(prev.timestamp_us);
                let old = cost(prev);
                let next = Arc::make_mut(prev);
                let prev_visible = next.fields.get("last_visible_write_us").cloned();
                diagnostics::merge(next, &r);
                if next.fields.get("last_visible_write_us") != prev_visible.as_ref() {
                    next.fields.remove("visible_stalled");
                }
                if r.timestamp_us >= last
                    && !matches!(
                        r.event.as_str(),
                        "incident" | "qos.candidate" | "node.response_transport"
                    )
                {
                    if r.fields.contains_key("stage")
                        && r.fields.get("stage") != next.fields.get("stage")
                    {
                        next.fields.remove("blocked_reason");
                    }
                    for key in [
                        "stage",
                        "model",
                        "tier",
                        "node",
                        "replica",
                        "attempt",
                        "lease",
                        "prompt_tokens",
                        "generated_tokens",
                        "delivered_tokens",
                        "blocked_reason",
                        "prefill_node",
                        "queue_depth",
                    ] {
                        if let Some(v) = r.fields.get(key) {
                            next.fields.insert(key.into(), v.clone());
                        }
                    }
                    next.fields
                        .insert("last_progress_us".into(), r.timestamp_us.into());
                    next.fields.remove("stalled");

                    if !r.req_id.is_empty() {
                        next.req_id.clone_from(&r.req_id);
                    }
                }
                {
                    let bytes = self.active_bytes - old + cost(next);
                    if bytes <= limit / 8 {
                        self.active_bytes = bytes;
                    } else {
                        self.active_bytes -= old;
                        self.active.remove(id);
                        self.evicted += 1;
                    }
                }
            }
        }
        if incident(&r) {
            push(
                &mut self.incidents,
                &mut self.incident_bytes,
                &r,
                limit / 8,
                cfg.history_capacity.min(4096),
                &mut self.incident_rolled,
            );
            if let Some(entries) = self.flight.by_request.get_mut(id.as_str()) {
                for _ in 0..REPLAY_LIMIT {
                    let Some(offset) = entries.pop_back() else {
                        break;
                    };
                    let e = &mut self.recent[(offset - self.rolled) as usize];
                    let old = cost(e);
                    let v = Arc::make_mut(e);
                    v.fields.remove("flight");
                    self.bytes -= old - cost(v);
                    replay.push(v.clone());
                }
                if entries.is_empty() {
                    self.flight.by_request.remove(id.as_str());
                }
                replay.reverse();
            }
        }
        push(
            &mut self.recent,
            &mut self.bytes,
            &r,
            limit / 4,
            cfg.history_capacity.saturating_mul(8),
            &mut self.rolled,
        );
        self.flight.track(&r, self.rolled, self.recent.len());
        replay
    }
    pub fn stalled(&mut self, now: u64, timeout: u64) -> Vec<(u128, String)> {
        self.active.retain(|_, r| {
            let last = r
                .fields
                .get("last_progress_us")
                .and_then(Value::as_u64)
                .unwrap_or(r.timestamp_us);
            let window = stall_window_ms(
                timeout,
                r.fields.get("stage").and_then(Value::as_str),
                r.fields
                    .get("prompt_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
            );
            let deadline = window.saturating_mul(2000).max(3_600_000_000);
            if now.saturating_sub(last) <= deadline {
                return true;
            }
            self.active_bytes -= cost(r);
            self.evicted += 1;
            false
        });
        if timeout == 0 {
            return vec![];
        }
        let mut alerts = Vec::new();
        for r in self.active.values_mut() {
            let last = r
                .fields
                .get("last_progress_us")
                .and_then(Value::as_u64)
                .unwrap_or(r.timestamp_us);
            if let Some(visible) = r
                .fields
                .get("last_visible_write_us")
                .and_then(Value::as_u64)
                && now.saturating_sub(visible) > timeout.saturating_mul(1000)
                && !r.fields.contains_key("visible_stalled")
                && let Ok(trace) = u128::from_str_radix(&r.request_id, 16)
            {
                let old = cost(r);
                Arc::make_mut(r)
                    .fields
                    .insert("visible_stalled".into(), true.into());
                self.active_bytes += cost(r) - old;
                alerts.push((trace, "visible_output".into()));
                if alerts.len() >= 32 {
                    break;
                }
                continue;
            }
            let stage = r.fields.get("stage").and_then(Value::as_str);
            let tokens = r
                .fields
                .get("prompt_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let window = stall_window_ms(timeout, stage, tokens);
            if now.saturating_sub(last) > window.saturating_mul(1000)
                && !r.fields.contains_key("stalled")
                && let Ok(id) = u128::from_str_radix(&r.request_id, 16)
            {
                alerts.push((
                    id,
                    r.fields
                        .get("stage")
                        .and_then(Value::as_str)
                        .unwrap_or("gateway")
                        .into(),
                ));
                let old = cost(r);
                Arc::make_mut(r)
                    .fields
                    .insert("stalled".into(), true.into());
                self.active_bytes += cost(r) - old;
                if alerts.len() >= 32 {
                    break;
                }
            }
        }
        alerts
    }
    pub fn snapshot(&self, q: &Query) -> Vec<Arc<Record>> {
        match q.view {
            View::Requests if q.active => self.active.values().cloned().collect(),
            View::Requests => unreachable!("packed summaries are decoded outside the lock"),
            View::Incidents => self.incidents.iter().cloned().collect(),
            View::Detail => {
                let mut rows = BTreeMap::new();
                for r in self
                    .recent
                    .iter()
                    .chain(&self.incidents)
                    .filter(|r| r.request_id == q.request_id)
                {
                    rows.insert((r.instance.clone(), r.sequence), r.clone());
                }
                if let Some(end) = self
                    .archive
                    .get(&q.request_id)
                    .or_else(|| self.exceptional.get(&q.request_id))
                {
                    rows.insert((end.instance.clone(), end.sequence), Arc::new(end));
                }
                rows.into_values().collect()
            }
            View::Logs => self.recent.iter().cloned().collect(),
        }
    }
}
pub(super) fn matches(r: &Record, q: &Query) -> bool {
    let exact = |expected: &str, actual: &str| expected.is_empty() || expected == actual;
    let now = now_us();
    if let Some((ts, seq, id)) = &q.cursor {
        let cmp = (r.timestamp_us, r.sequence, &r.instance).cmp(&(*ts, *seq, id));
        if !(if q.view == View::Detail {
            cmp.is_gt()
        } else {
            cmp.is_lt()
        }) {
            return false;
        }
    }
    if !q.filters.iter().all(|(k, expected)| {
        if k.starts_with("min_") {
            let key = filter_field(k);
            return r
                .fields
                .get(key)
                .and_then(Value::as_u64)
                .zip(expected.parse::<u64>().ok())
                .is_some_and(|(v, n)| v >= n);
        }
        r.fields.get(k).is_some_and(|v| match v {
            Value::Bool(b) => expected.parse::<bool>() == Ok(*b),
            Value::Number(n) => n
                .as_u64()
                .is_some_and(|val| expected.parse::<u64>() == Ok(val)),
            Value::String(s) => s == expected,
            _ => false,
        })
    }) {
        return false;
    }
    {
        (q.node.is_empty()
            || ["node", "prefill_node", "decode_node"].iter().any(|key| {
                r.fields.get(*key).is_some_and(|v| {
                    v.as_str() == Some(&q.node)
                        || v.as_u64().is_some_and(|n| n.to_string() == q.node)
                })
            }))
            && now.saturating_sub(
                r.fields
                    .get("last_progress_us")
                    .and_then(Value::as_u64)
                    .unwrap_or(r.timestamp_us),
            ) >= q.stalled_for_us
            && (q.before_us == 0 || r.timestamp_us < q.before_us)
            && r.timestamp_us >= q.since_us
            && exact(&q.request_id, &r.request_id)
            && exact(&q.level, &r.level)
            && exact(&q.component, &r.component)
            && exact(&q.event, &r.event)
            && [
                ("stage", &q.stage),
                ("model", &q.model),
                ("tier", &q.tier),
                ("outcome", &q.outcome),
            ]
            .iter()
            .all(|(k, s)| exact(s, r.fields.get(*k).and_then(Value::as_str).unwrap_or("")))
    }
}
pub(super) fn page(mut rows: Vec<Arc<Record>>, q: Query) -> Page {
    rows.retain(|r| matches(r, &q));
    let limit = if q.limit == 0 { 100 } else { q.limit.min(1000) };
    let truncated = rows.len() > limit;
    let order = |a: &Arc<Record>, b: &Arc<Record>| {
        if q.view == View::Detail {
            (a.timestamp_us, a.sequence, &a.instance).cmp(&(
                b.timestamp_us,
                b.sequence,
                &b.instance,
            ))
        } else {
            (b.timestamp_us, b.sequence, &b.instance).cmp(&(
                a.timestamp_us,
                a.sequence,
                &a.instance,
            ))
        }
    };
    if truncated {
        rows.select_nth_unstable_by(limit, order);
        rows.truncate(limit)
    }
    rows.sort_unstable_by(order);
    Page {
        records: rows.into_iter().map(Arc::unwrap_or_clone).collect(),
        truncated,
        source: "memory".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn event(id: u64, seq: u64, t: u64, name: &str, fields: Value) -> Record {
        Record {
            request_id: format!("{id:032x}"),
            instance: format!("{:032x}", 3),
            sequence: seq,
            timestamp_us: t,
            event: name.into(),
            component: if name.starts_with("request.") {
                "gateway"
            } else {
                "node"
            }
            .into(),
            fields: fields.as_object().unwrap().clone(),
            ..Default::default()
        }
    }
    fn record(s: &mut Store, mut r: Record) {
        let cfg = Config {
            history_capacity: 2,
            memory_mb: 1,
            ..Default::default()
        };
        s.enrich(&mut r, &cfg);
        s.insert(Arc::new(r), &cfg);
    }
    #[test]
    fn queued_pull_replaces_the_target_pair_and_preserves_the_preparation() {
        let mut s = Store::default();
        record(&mut s, event(1, 1, 1, "request.started", json!({})));
        for (seq, duration) in [(2, 100), (3, 50)] {
            record(
                &mut s,
                event(
                    1,
                    seq,
                    seq,
                    "gateway.worker_selection",
                    json!({"duration_us": duration}),
                ),
            );
        }
        record(
            &mut s,
            event(
                1,
                4,
                4,
                "router.decode_prepare_dispatched",
                json!({"replica": 31, "decode_node": 16, "handoff_mode":"push"}),
            ),
        );
        record(
            &mut s,
            event(
                1,
                5,
                5,
                "router.decode_dispatched",
                json!({"replica": 38, "decode_node": 19, "handoff_mode":"pull"}),
            ),
        );
        let mut end = event(1, 6, 6, "request.completed", json!({}));
        s.enrich(&mut end, &Config::default());
        assert_eq!(end.fields["decode_replica"], 38);
        assert_eq!(end.fields["decode_node"], 19);
        assert_eq!(end.fields["handoff_mode"], "pull");
        assert_eq!(end.fields["prepared_decode_replica"], 31);
        assert_eq!(end.fields["prepared_decode_node"], 16);
        assert_eq!(end.fields["worker_selection_us"], 150);
    }

    #[test]
    fn retry_drops_old_handoff_evidence_and_tracks_a_pull_without_preparation() {
        let mut s = Store::default();
        record(&mut s, event(1, 1, 1, "request.started", json!({})));
        record(
            &mut s,
            event(
                1,
                2,
                2,
                "router.decode_prepare_dispatched",
                json!({"replica": 1, "decode_node": 3, "handoff_mode":"push"}),
            ),
        );
        record(&mut s, event(1, 3, 3, "node.handoff_ready", json!({})));
        record(
            &mut s,
            event(1, 4, 4, "router.handoff_push_receipt", json!({})),
        );
        record(
            &mut s,
            event(1, 5, 5, "router.dispatched", json!({"attempt":2})),
        );
        let active = s.active.values().next().unwrap();
        for key in [
            "decode_replica",
            "decode_node",
            "handoff_mode",
            "prepared_decode_replica",
            "prepared_decode_node",
            "handoff_ready_us",
            "handoff_receipt_us",
            "handoff_wall_us",
        ] {
            assert!(!active.fields.contains_key(key), "{key}");
        }
        record(
            &mut s,
            event(
                1,
                6,
                6,
                "router.decode_dispatched",
                json!({"replica": 7, "decode_node": 4, "handoff_mode":"pull"}),
            ),
        );
        let active = s.active.values().next().unwrap();
        assert_eq!(active.fields["decode_replica"], 7);
        assert_eq!(active.fields["decode_node"], 4);
        assert!(!active.fields.contains_key("prepared_decode_replica"));
    }

    #[test]
    fn replay_follows_retention_across_bursts_and_reused_ids() {
        for (memory_mb, history_capacity) in [(64, 16384), (1, 16384), (64, 12)] {
            let cfg = Config {
                memory_mb,
                history_capacity,
                ..Default::default()
            };
            let mut s = Store::default();
            for i in 0..4800 {
                let id = if i % 3 == 0 { 1 } else { i + 2 };
                let row = event(id, i, i, "node.step", json!({"flight":true}));
                s.insert(Arc::new(row), &cfg);
                if i % 800 == 799 {
                    for _ in 0..3 {
                        let mut alarm = event(1, i, i, "incident", json!({}));
                        alarm.level = "warn".into();
                        let mut expected: Vec<_> = s
                            .recent
                            .iter()
                            .rev()
                            .take(2048)
                            .filter(|r| {
                                r.request_id == alarm.request_id && r.fields.contains_key("flight")
                            })
                            .take(64)
                            .map(|r| r.sequence)
                            .collect();
                        expected.reverse();
                        let actual = s.insert(Arc::new(alarm), &cfg);
                        assert_eq!(
                            actual.iter().map(|r| r.sequence).collect::<Vec<_>>(),
                            expected
                        );
                        assert!(actual.iter().all(|r| !r.fields.contains_key("flight")));
                        assert!(s.flight.order.len() <= s.recent.len().min(2048));
                        assert!(s.flight.by_request.len() <= s.flight.order.len());
                        assert_eq!(s.bytes, s.recent.iter().map(|r| cost(r)).sum::<usize>());
                    }
                }
            }
            let mut row = event(1, 5000, 5000, "node.step", json!({"flight":true}));
            row.fields.insert(
                "large".into(),
                "x".repeat(memory_mb * 1024 * 1024 / 4).into(),
            );
            s.insert(Arc::new(row), &cfg);
            assert!(s.recent.is_empty());
            assert!(s.flight.order.is_empty());
            assert!(s.flight.by_request.is_empty());
        }
    }

    #[test]
    fn progress_on_a_different_lane_does_not_mask_a_silent_stream() {
        let mut s = Store::default();
        record(&mut s, event(1, 1, 1, "request.started", json!({})));
        record(
            &mut s,
            event(
                1,
                2,
                100,
                "gateway.output",
                json!({"last_visible_write_us":100,"delivered_tokens":2}),
            ),
        );
        record(
            &mut s,
            event(
                1,
                3,
                2400,
                "engine.progress",
                json!({"generated_tokens":134}),
            ),
        );
        assert_eq!(s.stalled(2500, 2), vec![(1, "visible_output".into())]);
        assert!(s.stalled(2600, 2).is_empty());
        record(
            &mut s,
            event(
                1,
                4,
                2700,
                "gateway.output",
                json!({"last_visible_write_us":2700,"tokens_aligned":false}),
            ),
        );
        let a = s.active.values().next().unwrap();
        assert!(!a.fields.contains_key("delivered_tokens"));
        assert!(!a.fields.contains_key("visible_stalled"));
        assert_eq!(a.fields["last_engine_progress_us"], 2400);
        assert_eq!(s.active_bytes, cost(a));
    }
    #[test]
    fn late_failure_survives_trace_rollover_without_duplicate_terminals() {
        let mut s = Store::default();
        record(
            &mut s,
            event(1, 1, 1, "request.started", json!({"tier":"low"})),
        );
        record(
            &mut s,
            event(
                1,
                2,
                2,
                "request.failed",
                json!({"http_status":200,"max_output_gap_us":123}),
            ),
        );
        let mut reject = event(1, 3, 3, "stream.failed", json!({"parser_code":"other"}));
        reject.level = "warn".into();
        record(&mut s, reject);
        for i in 4..30 {
            record(&mut s, event(2, i, i, "engine.progress", json!({})))
        }
        let q = Query {
            request_id: format!("{:032x}", 1),
            view: View::Detail,
            ..Default::default()
        };
        let result = page(s.snapshot(&q), q);
        assert_eq!(result.records.len(), 2);
        assert_eq!(result.envelope(true)["coverage"]["missing_start"], true);
        assert_eq!(result.records[0].fields["parser_code"], "other");
        let filter = Query {
            view: View::Requests,
            filters: BTreeMap::from([
                ("parser_code".into(), "other".into()),
                ("min_output_gap_us".into(), "120".into()),
            ]),
            ..Default::default()
        };
        assert_eq!(
            archive::Archive::query(s.archive.snapshot(&filter), filter)
                .records
                .len(),
            1
        );
    }
    #[test]
    fn successful_traffic_cannot_displace_the_last_exception() {
        let mut s = Store::default();
        record(
            &mut s,
            event(
                1,
                1,
                1,
                "request.cancelled",
                json!({"error_code":"client_disconnected"}),
            ),
        );
        for i in 2..30 {
            record(&mut s, event(i, i, i, "request.completed", json!({})))
        }
        let id = format!("{:032x}", 1);
        assert!(s.archive.get(&id).is_none());
        let rows = s.snapshot(&Query {
            view: View::Detail,
            request_id: id,
            ..Default::default()
        });
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].fields["error_code"], "client_disconnected");
    }

    #[test]
    fn cursor_is_exclusive_with_equal_timestamps_and_sequences() {
        let mut rows = vec![];
        for instance in 1..=3 {
            let mut r = event(1, 1, 100, "node.received", json!({}));
            r.instance = format!("{instance:032x}");
            rows.push(Arc::new(r));
        }
        for view in [View::Detail, View::Logs] {
            let first = page(
                rows.clone(),
                Query {
                    view,
                    limit: 2,
                    ..Default::default()
                },
            );
            assert!(first.truncated);
            let next = page(
                rows.clone(),
                Query {
                    view,
                    limit: 2,
                    cursor: Some((100, 1, format!("{:032x}", 2))),
                    ..Default::default()
                },
            );
            assert_eq!(next.records.len(), 1);
            assert_ne!(next.records[0].instance, first.records[0].instance);
        }
    }
}
