//! Bounded projections of sanitized records. All mutation runs on the recorder.
use super::*;
use serde_json::Map;

fn numeric(f: &Map<String, Value>, key: &str) -> u64 {
    f.get(key).and_then(Value::as_u64).unwrap_or_default()
}
fn n(r: &Record, k: &str) -> u64 {
    r.fields.get(k).and_then(Value::as_u64).unwrap_or(0)
}
fn add(f: &mut Map<String, Value>, k: &str, v: u64) {
    let value = f
        .get(k)
        .and_then(Value::as_u64)
        .unwrap_or(0)
        .saturating_add(v);
    f.insert(k.into(), value.into());
}
fn stamp(f: &mut Map<String, Value>, key: &str, t: u64) {
    if t > f.get(key).and_then(Value::as_u64).unwrap_or(0) {
        f.insert(key.into(), t.into());
    }
}

pub(super) fn merge(dst: &mut Record, r: &Record) {
    let f = &mut dst.fields;
    let t = r.timestamp_us;
    let copy = |f: &mut Map<String, Value>, from: &str, to: &str| {
        if let Some(v) = r.fields.get(from) {
            f.insert(to.into(), v.clone());
        }
    };
    if matches!(
        r.event.as_str(),
        "router.blocked"
            | "router.dispatched"
            | "router.terminal"
            | "router.decode_dispatched"
            | "router.cancel_requested"
    ) {
        let wait = r.timestamp_us;
        if let Some(reason) = f
            .remove("wait_reason")
            .and_then(|s| s.as_str().map(str::to_owned))
            && let Some(start) = f.remove("wait_since_us").and_then(|v| v.as_u64())
        {
            add(f, &format!("wait_{reason}_us"), wait.saturating_sub(start));
        }
        if r.event == "router.blocked" {
            copy(f, "blocked_reason", "wait_reason");
            f.insert("wait_since_us".into(), wait.into());
        }
    }
    match r.event.as_str() {
        "gateway.worker_selection" => {
            if let Some(us) = r.fields.get("duration_us").and_then(Value::as_u64) {
                add(f, "worker_selection_us", us);
            }
        }
        "gateway.output" => {
            stamp(f, "last_socket_progress_us", t);
            for key in [
                "response_bytes",
                "socket_blocked_us",
                "last_visible_write_us",
                "delivery_tps",
                "ttft_us",
                "tokens_aligned",
                "max_output_gap_us",
            ] {
                copy(f, key, key)
            }
            if r.fields.get("tokens_aligned") == Some(&Value::Bool(false)) {
                f.remove("delivered_tokens");
                f.remove("delivery_tps");
            }
        }
        "node.response_transport" => {
            for k in [
                "pending_output_bytes",
                "backpressure_us",
                "sent_bytes",
                "peak_pending_bytes",
            ] {
                copy(f, k, k)
            }
        }
        "engine.progress" | "engine.first_sample" => {
            let previous = numeric(f, "engine_generated_tokens");
            copy(f, "generated_tokens", "engine_generated_tokens");
            stamp(f, "last_engine_progress_us", t);
            if n(r, "generated_tokens") > previous || r.event == "engine.first_sample" {
                stamp(f, "last_generated_token_us", t);
            }
            copy(f, "first_sample_us", "first_sample_us");
        }
        "engine.sequence_ended" => {
            let prefill = r.fields.get("outcome").and_then(Value::as_str) == Some("handoff");
            if prefill {
                copy(f, "peak_batch_size", "prefill_peak_batch_size");
                copy(f, "prefill_rows", "prefill_rows");
            }
            copy(
                f,
                "duration_us",
                if prefill {
                    "prefill_elapsed_us"
                } else {
                    "decode_elapsed_us"
                },
            );
            for k in [
                "generation_tpot_us",
                "engine_build",
                "prefill_chunks",
                "prefill_ticket_us",
                "prefill_wait_us",
                "prefill_first_submit_us",
                "prefill_first_service_wait_us",
                "prefill_max_service_gap_us",
                "prefill_after_step_us",
                "first_sample_us",
            ] {
                copy(f, k, k)
            }
            if !prefill {
                copy(f, "generated_tokens", "generated_tokens");
            }
        }
        "engine.kv_load" => {
            let us = n(r, "duration_us");
            add(f, "kv_load_us", us);
            if r.fields.get("stage").and_then(Value::as_str) == Some("prefill") {
                add(f, "prefill_kv_load_us", us);
            }
        }
        "node.kv_move" => {
            add(f, "transfer_us", n(r, "duration_us"));
            add(f, "transfer_bytes", n(r, "bytes"));
        }
        "node.decode_activated" => {
            copy(f, "preparation_us", "decode_prepare_us");
            stamp(f, "decode_activated_us", t);
        }
        "stream.first_parse" => {
            stamp(f, "first_parse_us", t);
            copy(f, "parse_queue_us", "parse_queue_us");
        }
        "node.response_opened" => stamp(f, "response_opened_us", t),
        "node.generation_ended" => {
            copy(f, "generated_tokens", "generated_tokens");
            copy(f, "finish_reason", "finish_reason");
        }
        "stream.published" => {
            copy(f, "first_publish_us", "first_publish_us");
            copy(f, "last_publish_us", "last_publish_us");
        }
        "stream.progress" => {
            stamp(f, "last_parser_progress_us", t);
            for k in [
                "parsed_tokens",
                "withheld_tokens",
                "hold_reason",
                "output_epoch",
                "last_publish_us",
                "first_publish_us",
                "alignment_reason",
            ] {
                copy(f, k, k)
            }
        }
        "stream.parse_rejected" => {
            copy(f, "retry_budget_remaining", "retry_budget_remaining");
            add(f, "parse_rejections", 1);
            copy(f, "parser_code", "parser_code");
            copy(f, "parser_phase", "parser_phase");
            copy(f, "retry_eligible", "retry_eligible");
            copy(f, "parsed_tokens", "parsed_tokens");
        }
        "stream.retry_requested" => {
            if dst.event == "request.completed" {
                f.insert("retry_result".into(), "recovered".into());
            } else if matches!(dst.event.as_str(), "request.failed" | "request.cancelled") {
                f.insert("retry_result".into(), "unrecovered".into());
            }
            add(f, "retries", 1);
            copy(f, "retry_budget_remaining", "retry_budget_remaining");
            copy(f, "retained_tokens", "retained_tokens");
            f.insert("retry".into(), true.into());
        }
        "stream.retry_settled" => add(f, "retry_cost_us", n(r, "retry_cost_us")),
        "engine.retry_accepted" => {
            add(f, "discarded_tokens", n(r, "discarded_tokens"));
            copy(f, "output_epoch", "output_epoch");
        }
        "stream.failed" => {
            copy(f, "parser_code", "parser_code");
            copy(f, "error_stage", "cause_stage");
            copy(f, "error_code", "cause_code");
        }
        "router.terminal" => {
            for k in [
                "physical_hit_tokens",
                "cached_tokens",
                "best_candidate_tokens",
                "generated_tokens",
                "attempts",
                "published_pages",
                "first_rejected_page",
                "execution_outcome",
            ] {
                copy(f, k, k)
            }
        }
        "router.dispatched" => {
            if n(r, "attempt") > 1 {
                for k in [
                    "prefill_residual_us",
                    "prefill_kv_load_us",
                    "prefill_peak_batch_size",
                    "prefill_rows",
                    "prefill_elapsed_us",
                    "prefill_ticket_us",
                    "prefill_chunks",
                    "prefill_wait_us",
                    "prefill_first_submit_us",
                    "prefill_first_service_wait_us",
                    "prefill_max_service_gap_us",
                    "prefill_after_step_us",
                    "first_absent_page",
                    "prefix_gap",
                    "queued_directory_pages",
                    "first_parse_us",
                    "parse_queue_us",
                    "prepared_decode_node",
                    "prepared_decode_replica",
                    "decode_node",
                    "decode_replica",
                    "handoff_mode",
                    "handoff_ready_us",
                    "handoff_receipt_us",
                    "handoff_wall_us",
                    "decode_prepare_us",
                    "decode_activated_us",
                    "response_opened_us",
                    "frontier_hit",
                    "frontier_bytes",
                ] {
                    f.remove(k);
                }
            }
            copy(f, "replica", "prefill_replica");
            copy(f, "prefill_node", "prefill_node");
            for k in [
                "prefill_queue_us",
                "prefix_limit",
                "prefix_gap",
                "first_absent_page",
                "queued_directory_pages",
                "usable_pages",
                "directory_pages",
                "writer_pending",
                "frontier_selected",
                "frontier_source",
                "frontier_hit",
                "restore_cursor",
                "protected_end",
                "matched_pages",
                "loads",
                "p_minus_r",
                "early_rows",
                "late_rows",
                "draft_rows",
                "frontier_anchor_candidates",
                "frontier_anchor_recent_eviction",
            ] {
                copy(f, k, k)
            }
        }
        "router.decode_prepare_dispatched" | "router.decode_dispatched" => {
            // The queued pull can select a different destination after an early
            // reservation. Keep the pair together even for late archive updates.
            if r.event == "router.decode_prepare_dispatched" {
                copy(f, "replica", "prepared_decode_replica");
                copy(f, "decode_node", "prepared_decode_node");
            }
            copy(f, "replica", "decode_replica");
            copy(f, "decode_node", "decode_node");
            copy(f, "handoff_mode", "handoff_mode");
        }
        "router.frontier_read" => {
            copy(f, "frontier_hit", "frontier_hit");
            copy(f, "payload_bytes", "frontier_bytes");
        }
        "router.admitted" => copy(f, "master_epoch", "master_epoch"),
        "router.vision_dispatched" => {
            f.insert("vision_start_us".into(), t.into());
        }
        "router.vision_ready" => {
            if let Some(a) = f.get("vision_start_us").and_then(Value::as_u64) {
                f.insert("vision_us".into(), t.saturating_sub(a).into());
            }
        }
        "node.handoff_ready" => {
            f.insert("handoff_ready_us".into(), t.into());
        }
        "router.handoff_push_receipt" | "router.handoff_pull_receipt" => {
            f.insert("handoff_receipt_us".into(), t.into());
            if let Some(ready) = f.get("handoff_ready_us").and_then(Value::as_u64)
                && let Some(elapsed) = t.checked_sub(ready)
            {
                f.insert("handoff_wall_us".into(), elapsed.into());
            }
        }
        "qos.proposal" => {
            for k in [
                "predicted_queued_work_us",
                "predicted_prefill_us",
                "predicted_gather_us",
                "predicted_gather_rate",
                "predicted_prefill_rows",
                "predicted_downstream_us",
                "predicted_insertion_us",
                "predicted_in_flight_us",
            ] {
                copy(f, k, k)
            }
        }
        "incident" => {
            f.insert("had_stall".into(), true.into());
        }
        _ => {}
    }
    if let (Some(actual), Some(predicted)) = (
        f.get("prefill_ticket_us").and_then(Value::as_i64),
        f.get("predicted_prefill_us").and_then(Value::as_i64),
    ) {
        f.insert(
            "prefill_residual_us".into(),
            actual.saturating_sub(predicted).into(),
        );
    }
}
#[derive(Default, Clone, Serialize)]
pub(super) struct Minute {
    pub timestamp_us: u64,
    started: u64,
    completed: u64,
    failed: u64,
    rejected: u64,
    cancelled: u64,
    abandoned: u64,
    after_200: u64,
    slow: u64,
    stalls: u64,
    retries: u64,
    recovered: u64,
    discarded_tokens: u64,
    parse_rejections: u64,
    streams: u64,
    measured: u64,
    ttft_samples: u64,
    ttft_sum_us: u64,
    max_ttft_us: u64,
    max_gap_us: u64,
    max_tail_us: u64,
    prompt_tokens: u64,
    generated_tokens: u64,
    physical_hit_tokens: u64,
    frontier_reads: u64,
    frontier_hits: u64,
    frontier_bytes: u64,
    transfer_us: u64,
    revision: u64,
    transfer_bytes: u64,
    retry_requests: u64,
    retry_cost_us: u64,
    replay_rows: u64,
    prediction_samples: u64,
    prefill_absolute_error_us: u64,
    prefill_actual_us: u64,
    prefill_predicted_us: u64,
    tpot_samples: u64,
    tpot_sum_us: u64,
    #[serde(skip)]
    latency: [u32; 24],
    ttft_p95_upper_us: Option<u64>,
}
impl Minute {
    fn finish(&mut self) {
        if self.ttft_samples > 0 {
            let mut rank = (self.ttft_samples * 95).div_ceil(100);
            for (bin, count) in self.latency.iter().enumerate() {
                rank = rank.saturating_sub(u64::from(*count));
                if rank == 0 {
                    self.ttft_p95_upper_us = Some(if bin == self.latency.len() - 1 {
                        self.max_ttft_us
                    } else {
                        (1u64 << bin).min(self.max_ttft_us)
                    });
                    break;
                }
            }
        }
    }
    fn ingest(&mut self, r: &Record) {
        match r.event.as_str() {
            "request.started" => self.started += 1,
            "request.completed" => {
                self.completed += 1;
                if r.fields.get("stream") == Some(&Value::Bool(true)) {
                    self.streams += 1;
                    self.measured += u64::from(r.fields.contains_key("delivery_tps"));
                }
                if n(r, "retries") > 0 {
                    self.recovered += 1;
                }
            }
            "request.failed" => {
                self.failed += 1;
                self.after_200 += u64::from(n(r, "http_status") == 200);
            }
            "request.rejected" => self.rejected += 1,
            "request.cancelled" => self.cancelled += 1,
            "request.abandoned" => self.abandoned += 1,
            "incident" => self.stalls += 1,
            "router.terminal" => {
                self.prompt_tokens += n(r, "prompt_tokens");
                self.generated_tokens += n(r, "generated_tokens");
                self.physical_hit_tokens += n(r, "physical_hit_tokens");
            }
            "router.frontier_read" => {
                self.frontier_reads += 1;
                self.frontier_hits +=
                    u64::from(r.fields.get("frontier_hit") == Some(&Value::Bool(true)));
                self.frontier_bytes += n(r, "payload_bytes");
            }
            "stream.parse_rejected" => self.parse_rejections += 1,
            "stream.retry_requested" => self.retries += 1,
            "engine.retry_accepted" => self.discarded_tokens += n(r, "discarded_tokens"),
            "node.kv_move" => {
                self.transfer_us += n(r, "duration_us");
                self.transfer_bytes += n(r, "bytes");
            }
            "stream.retry_settled" => self.retry_cost_us += n(r, "retry_cost_us"),
            "engine.sequence_ended" => {
                if let Some(tpot) = r.fields.get("generation_tpot_us").and_then(Value::as_u64) {
                    self.tpot_samples += 1;
                    self.tpot_sum_us += tpot;
                }
            }
            "config.applied" => self.revision = n(r, "revision"),
            _ => {}
        }
        if terminal(r) {
            if let Some(latency) = r.fields.get("ttft_us").and_then(Value::as_u64) {
                let bin = (64 - latency.saturating_sub(1).leading_zeros() as usize)
                    .min(self.latency.len() - 1);
                self.latency[bin] = self.latency[bin].saturating_add(1);
            }
            self.slow += u64::from(r.fields.get("slow") == Some(&Value::Bool(true)));
            self.ttft_samples += u64::from(r.fields.contains_key("ttft_us"));
            self.ttft_sum_us += n(r, "ttft_us");
            self.max_ttft_us = self.max_ttft_us.max(n(r, "ttft_us"));
            self.max_gap_us = self.max_gap_us.max(n(r, "max_output_gap_us"));
            self.max_tail_us = self.max_tail_us.max(n(r, "output_tail_us"));
        }
    }
}

#[derive(Default)]
pub(super) struct Journal {
    minutes: BTreeMap<u64, Minute>,
    special: BTreeMap<&'static str, (usize, VecDeque<Arc<Record>>)>,
    pub revision: u64,
    pub evictions: u64,
}
pub const REPORTS: &[&str] = &[
    "series",
    "requests/stats",
    "incidents/groups",
    "scheduler/decisions",
    "scheduler/rebalances",
    "cache/stats",
    "transfers",
    "engines/steps",
    "runtime/changes",
];
pub fn category(e: &str) -> Option<&'static str> {
    Some(match e {
        "qos.proposal" | "qos.candidate" | "router.blocked" | "router.retry"
        | "router.decision" => "scheduler/decisions",
        "qos.rebalance"
        | "qos.rebalance_candidate"
        | "router.replica_recover_requested"
        | "router.replica_reattached"
        | "capacity_changed"
        | "capacity_requested"
        | "operation_blocked" => "scheduler/rebalances",
        "node.kv_move"
        | "router.handoff_push_receipt"
        | "router.handoff_pull_receipt"
        | "router.handoff_receipt_timeout"
        | "node.kv_move_timeout"
        | "engine.transfer_timeout" => "transfers",
        "engine.slow_step" | "engine.prefill_step" | "engine.decode_step" => "engines/steps",
        "config.applied" | "config.change" | "deployment.started" => "runtime/changes",
        _ => return None,
    })
}
impl Journal {
    pub fn ingest(&mut self, r: &Arc<Record>, limit: usize) {
        let t = r.timestamp_us / 60_000_000 * 60_000_000;
        self.minutes
            .entry(t)
            .or_insert_with(|| Minute {
                timestamp_us: t,
                ..Default::default()
            })
            .ingest(r);
        while self.minutes.len() > 1440
            || self
                .minutes
                .first_key_value()
                .is_some_and(|(&a, _)| a.saturating_add(86_400_000_000) <= t)
        {
            self.minutes.pop_first();
        }
        if r.event == "config.applied" {
            self.revision = n(r, "revision");
        }
        if let Some(name) = category(&r.event) {
            // Keep high-volume transfers from displacing config and rebalance evidence.
            let (bytes, rows) = self.special.entry(name).or_default();
            *bytes += store::cost(r);
            rows.push_back(r.clone());
            while *bytes > limit / 5 {
                *bytes -= store::cost(&rows.pop_front().unwrap());
                self.evictions += 1;
            }
        }
    }
}
pub fn report(name: &str, mut q: Query) -> Result<Value, String> {
    let h = CURRENT.load_full().ok_or("observability disabled")?;
    if name == "series" {
        let mut points: Vec<_> = h
            .store
            .lock()
            .journal
            .minutes
            .values()
            .filter(|m| {
                m.timestamp_us >= q.since_us && (q.before_us == 0 || m.timestamp_us < q.before_us)
            })
            .cloned()
            .collect();
        for point in &mut points {
            point.finish();
        }
        return Ok(
            json!({"source":"memory","bucket_seconds":60,"instance":h.instance,"now_us":now_us(),"points":points}),
        );
    }
    if matches!(name, "requests/stats" | "cache/stats") {
        q.view = View::Requests;
        let rows = h.store.lock().archive.snapshot(&q);
        #[derive(Default, Serialize, PartialEq, Eq, PartialOrd, Ord)]
        struct Cohort {
            tier: String,
            surface: String,
            parser_code: String,
            frontier_source: String,
            output_length: String,
            model: String,
            decode_node: Option<u64>,
            revision: Option<u64>,
        }
        let mut groups = BTreeMap::<Cohort, Minute>::new();
        let mut total = Minute::default();
        let mut oldest = None;
        let mut counts = BTreeMap::<String, u64>::new();
        for row in rows {
            let Some(r) = row.read() else { continue };
            if !store::matches(&r, &q) {
                continue;
            }
            let label = |k: &str| {
                r.fields
                    .get(k)
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .to_owned()
            };
            let length = match n(&r, "generated_tokens") {
                0 => "unknown",
                1..=128 => "1–128",
                129..=1024 => "129–1024",
                _ => "1025+",
            };
            let key = Cohort {
                tier: label("tier"),
                surface: label("surface"),
                parser_code: label("parser_code"),
                frontier_source: label("frontier_source"),
                output_length: length.to_owned(),
                model: label("model"),
                decode_node: r.fields.get("decode_node").and_then(Value::as_u64),
                revision: r.fields.get("runtime_revision").and_then(Value::as_u64),
            };
            let key = if groups.len() >= 512 && !groups.contains_key(&key) {
                Cohort {
                    tier: "other".into(),
                    ..Default::default()
                }
            } else {
                key
            };
            let group = groups.entry(key).or_default();
            for item in [&mut total, group] {
                item.ingest(&r);
                item.stalls += u64::from(r.fields.get("had_stall") == Some(&Value::Bool(true)));
                if r.fields.contains_key("physical_hit_tokens") {
                    item.prompt_tokens += n(&r, "prompt_tokens");
                }
                item.generated_tokens += n(&r, "generated_tokens");
                item.physical_hit_tokens += n(&r, "physical_hit_tokens");
                item.frontier_reads +=
                    u64::from(r.fields.get("frontier_selected") == Some(&Value::Bool(true)));
                item.frontier_hits +=
                    u64::from(r.fields.get("frontier_hit") == Some(&Value::Bool(true)));
                item.frontier_bytes += n(&r, "frontier_bytes");
                item.transfer_us += n(&r, "transfer_us");
                item.transfer_bytes += n(&r, "transfer_bytes");
                item.retry_requests += u64::from(n(&r, "retries") > 0);
                item.retry_cost_us += n(&r, "retry_cost_us");
                item.replay_rows += n(&r, "early_rows");
                if let Some(tpot) = r.fields.get("generation_tpot_us").and_then(Value::as_u64) {
                    item.tpot_samples += 1;
                    item.tpot_sum_us += tpot;
                }
                if let Some(residual) = r.fields.get("prefill_residual_us").and_then(Value::as_i64)
                {
                    item.prediction_samples += 1;
                    item.prefill_absolute_error_us += residual.unsigned_abs();
                    item.prefill_actual_us += n(&r, "prefill_ticket_us");
                    item.prefill_predicted_us += n(&r, "predicted_prefill_us");
                }
                item.retries += n(&r, "retries");
                item.parse_rejections += n(&r, "parse_rejections");
                item.discarded_tokens += n(&r, "discarded_tokens");
            }
            if r.event == "request.completed"
                && r.fields.get("tokens_aligned") == Some(&Value::Bool(false))
            {
                *counts.entry(label("alignment_reason")).or_default() += 1;
            }
            oldest = Some(oldest.map_or(r.timestamp_us, |old: u64| old.min(r.timestamp_us)));
        }
        total.finish();
        for group in groups.values_mut() {
            group.finish();
        }
        let overflow = groups.len() > 512;
        let groups: Vec<_> = groups
            .into_iter()
            .map(|(key, stats)| {
                let mut row = json!(key);
                row["stats"] = json!(stats);
                row
            })
            .collect();
        return Ok(
            json!({"source":"memory","oldest_us":oldest,"group_overflow":overflow,"total":total,"groups":groups,"unaligned":counts}),
        );
    }
    let rows = if name == "incidents/groups" {
        q.view = View::Incidents;
        let rows = h.store.lock().snapshot(&q);
        let cursor = q.cursor.take();
        let mut groups = BTreeMap::<String, Record>::new();
        for r in rows.into_iter().filter(|r| store::matches(r, &q)) {
            let key = if r.request_id.is_empty() {
                format!("{}:{}", r.instance, r.sequence)
            } else {
                r.request_id.clone()
            };
            let group = groups.entry(key).or_insert_with(|| (*r).clone());
            add(&mut group.fields, "event_count", 1);
            for k in [
                "parser_code",
                "error_code",
                "outcome",
                "http_status",
                "tier",
                "model",
                "stage",
            ] {
                if let Some(v) = r.fields.get(k) {
                    group.fields.insert(k.into(), v.clone());
                }
            }
        }
        q.cursor = cursor;
        groups.into_values().map(Arc::new).collect()
    } else {
        h.store
            .lock()
            .journal
            .special
            .get(name)
            .map(|(_, rows)| rows.iter().cloned().collect())
            .unwrap_or_default()
    };
    let page = store::page(rows, q);
    Ok(page.envelope(false))
}

impl Page {
    pub fn envelope(&self, detail: bool) -> Value {
        let mut result = json!(self);
        if self.truncated
            && let Some(last) = self.records.last()
        {
            result["next_cursor"] = json!(format!(
                "{}.{}.{}",
                last.timestamp_us, last.sequence, last.instance
            ));
        }
        if detail {
            let has = |e: &str| self.records.iter().any(|r| r.event == e);
            let end = self.records.iter().find(|r| terminal(r));
            result["coverage"] = json!({"has_start":has("request.started"),"has_terminal":end.is_some(),"has_execution":has("engine.sequence_ended")||has("router.terminal"),"has_parser_error":has("stream.failed")||has("stream.parse_rejected"),"missing_start":end.is_some()&&!has("request.started"),"sampled":end.and_then(|r|r.fields.get("sampled"))});
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefill_measurements_exclude_decode_and_reset_on_retry() {
        let mut dst = Record::default();
        let mut r = Record {
            event: "engine.kv_load".into(),
            ..Default::default()
        };
        for (stage, n) in [("prefill", 180), ("decode", 700)] {
            r.fields.insert("stage".into(), stage.into());
            r.fields.insert("duration_us".into(), n.into());
            merge(&mut dst, &r);
        }
        assert_eq!(dst.fields["kv_load_us"], 880);
        assert_eq!(dst.fields["prefill_kv_load_us"], 180);
        r.event = "engine.sequence_ended".into();
        for (outcome, peak) in [("handoff", 1), ("finished", 32)] {
            r.fields.insert("outcome".into(), outcome.into());
            r.fields.insert("peak_batch_size".into(), peak.into());
            merge(&mut dst, &r);
        }
        assert_eq!(dst.fields["prefill_peak_batch_size"], 1);
        r.event = "router.dispatched".into();
        r.fields.insert("attempt".into(), 2.into());
        merge(&mut dst, &r);
        assert!(!dst.fields.contains_key("prefill_kv_load_us"));
        assert!(!dst.fields.contains_key("prefill_peak_batch_size"));
    }

    #[test]
    fn retry_replaces_prefix_evidence_and_first_output_clocks() {
        let mut dst = Record::default();
        let mut r = Record {
            event: "router.dispatched".into(),
            ..Default::default()
        };
        r.fields.insert("first_absent_page".into(), 7.into());
        r.fields.insert("prefix_gap".into(), "diverged".into());
        merge(&mut dst, &r);
        r.event = "stream.first_parse".into();
        r.timestamp_us = 123;
        r.fields.insert("parse_queue_us".into(), 10.into());
        merge(&mut dst, &r);
        assert_eq!(dst.fields["first_absent_page"], 7);
        assert_eq!(dst.fields["first_parse_us"], 123);
        assert_eq!(dst.fields["parse_queue_us"], 10);
        r.event = "router.dispatched".into();
        r.fields.clear();
        r.fields.insert("attempt".into(), 2.into());
        r.fields.insert("prefix_gap".into(), "complete".into());
        merge(&mut dst, &r);
        assert_eq!(dst.fields["prefix_gap"], "complete");
        assert!(!dst.fields.contains_key("first_absent_page"));
        assert!(!dst.fields.contains_key("first_parse_us"));
        assert!(!dst.fields.contains_key("parse_queue_us"));
    }

    #[test]
    fn delay_and_sparse_minutes_preserve_distributions_and_audit_evidence() {
        let mut log = Journal::default();
        let mut r = Record {
            timestamp_us: 60_000_001,
            event: "config.applied".into(),
            ..Default::default()
        };
        r.fields.insert("revision".into(), 2.into());
        log.ingest(&Arc::new(r.clone()), 8192);
        r.event = "node.kv_move".into();
        for _ in 0..100 {
            log.ingest(&Arc::new(r.clone()), 8192)
        }
        assert_eq!(log.special["runtime/changes"].1.len(), 1);
        assert_eq!(log.revision, 2);
        r.event = "request.completed".into();
        r.component = "gateway".into();
        for t in [1, 5, 17, 33, 89, 1000] {
            r.fields.insert("ttft_us".into(), t.into());
            log.ingest(&Arc::new(r.clone()), 8192)
        }
        let mut bucket = log.minutes[&60_000_000].clone();
        bucket.finish();
        assert_eq!(bucket.ttft_samples, 6);
        assert_eq!(bucket.ttft_p95_upper_us, Some(1000));
        r.timestamp_us += 86_400_000_000;
        log.ingest(&Arc::new(r), 8192);
        assert_eq!(log.minutes.len(), 1);
    }
}
