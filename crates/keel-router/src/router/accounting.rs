//! Stage on first lease acquisition. Observe and commit around the actual
//! send so blocked, cancelled and undeliverable actions cannot publish a hit.
use super::*;
use crate::{DispatchFacts, UsageObservation, usage::CacheUsageGroup};

const GROUP_LIMIT: usize = 256;
const LABEL_BYTES: usize = 128;
type ClampLabel = &'static str;

#[derive(Default, serde::Serialize, serde::Deserialize)]
pub(super) struct Accounting {
    #[serde(serialize_with = "crate::router::migrate_work::sorted_map")]
    requests: HashMap<ReqId, Account>,
    groups: Vec<CacheUsageGroup>,
    #[serde(skip)]
    timings: Vec<Timings>,
    overflow: Option<usize>,
}

#[derive(Default, serde::Serialize, serde::Deserialize)]
struct Publication {
    prefix: crate::cache::PrefixQueryResult,
    #[serde(deserialize_with = "decode_clamp")]
    clamp: ClampLabel,
    gap: crate::cache::PrefixGap,
    queued_depth: u32,
    depth: u32,
    rejected: Option<(u32, SealRejectReason)>,
}

impl Accounting {
    pub(super) fn migration_count(&self) -> usize {
        self.requests.len()
    }

    pub(super) fn migration_account(
        &self,
        id: ReqId,
        job: Option<&PreprocessedJob>,
        dispatched: bool,
    ) -> Result<bool, String> {
        let Some(account) = self.requests.get(&id) else {
            return Ok(false);
        };
        let group = self
            .groups
            .get(account.group)
            .ok_or("missing usage group")?;
        if !account.managed
            || account.attempts == 0
            || dispatched && !account.committed
            || account.cached > account.facts.prompt_tokens
            || job.is_some_and(|job| {
                job.req_id != id
                    || account.trace != job.trace_id
                    || job.tokens.len() != account.facts.prompt_tokens as usize
                    || !group.overflow
                        && (group.model != job.model_id || group.tier != job.tier.as_str())
            })
        {
            return Err("inconsistent request accounting".into());
        }
        Ok(true)
    }

    pub(super) fn move_clock(
        &self,
        id: ReqId,
    ) -> Option<(Instant, Option<Instant>, Duration, u64, Option<u64>)> {
        let a = self.requests.get(&id)?;
        Some((
            a.arrival,
            a.deadline,
            a.spent,
            a.last_move.map_or(1, |m| m.0),
            a.last_move.map(|m| m.1),
        ))
    }

    pub(super) fn moved(&mut self, id: ReqId, owner: u64, cursor: u64, spent: Duration) {
        if let Some(a) = self.requests.get_mut(&id) {
            a.last_move = Some((owner, cursor));
            a.spent = spent;
        }
    }

    pub(super) fn record_wait(&mut self, id: ReqId, spent: Duration) {
        if let Some(a) = self.requests.get_mut(&id) {
            a.spent = spent;
        }
    }

    pub(super) fn note_prefix(
        &mut self,
        id: ReqId,
        prefix: crate::cache::PrefixQueryResult,
        depth: u32,
        clamp: &'static str,
        gap: crate::cache::PrefixGap,
        queued_depth: u32,
    ) {
        if let Some(a) = self.requests.get_mut(&id) {
            a.publication = Publication {
                prefix,
                depth,
                clamp,
                gap,
                queued_depth,
                rejected: None,
            };
        }
    }

    pub(super) fn prefix_fields(&self, id: ReqId, event: obs::Event) -> obs::Event {
        let Some(a) = self.requests.get(&id) else {
            return event;
        };
        let p = &a.publication;
        let event = event
            .num("directory_pages", p.prefix.deepest_pages.into())
            .num("usable_pages", p.prefix.usable_pages.into())
            .label("prefix_limit", p.clamp)
            .num("queued_directory_pages", p.queued_depth.into())
            .flag(
                "writer_pending",
                p.gap == crate::cache::PrefixGap::BranchWriter,
            )
            .label("prefix_gap", p.gap.label());
        if p.gap == crate::cache::PrefixGap::Complete {
            event
        } else {
            event.num("first_absent_page", p.prefix.deepest_pages.into())
        }
    }

    pub(super) fn publication_depth(&mut self, id: ReqId, depth: u32) {
        if let Some(a) = self.requests.get_mut(&id) {
            a.publication.depth = a.publication.depth.max(depth);
        }
    }

    pub(super) fn observe_seal(&mut self, reply: &SealProgressMsg) {
        let Some(a) = self.requests.get_mut(&reply.req_id) else {
            return;
        };
        let p = &mut a.publication;
        p.depth = p.depth.max(reply.sealed_depth);
        if p.rejected.is_none()
            && let Some((page, reason)) = reply.rejected
        {
            p.rejected = reply.rejected;
            if obs::enabled() {
                obs::Event::new("router", "router.seal_rejected")
                    .req(reply.req_id.0)
                    .trace(a.trace)
                    .num("lease", reply.lease.0)
                    .num("attempt", a.attempts.into())
                    .num("page_index", page.into())
                    .num("sealed_depth", reply.sealed_depth.into())
                    .text("reason", &format!("{reason:?}"))
                    .emit();
            }
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Account {
    #[serde(with = "crate::router::migrate_work::clock")]
    arrival: Instant,
    #[serde(with = "crate::router::migrate_work::optional_clock")]
    deadline: Option<Instant>,
    spent: Duration,
    last_move: Option<(u64, u64)>,
    publication: Publication,
    trace: u128,
    attempts: u32,
    managed: bool,
    group: usize,
    facts: DispatchFacts,
    observation: UsageObservation,
    committed: bool,
    cached: u32,
}

pub(super) enum Terminal<'a> {
    Failed,
    Cancelled,
    Completed { outputs: u32, keys: &'a [PageKey] },
}

#[derive(Default)]
struct Timings {
    stage: Histogram,
    observe: Histogram,
    commit: Histogram,
    finish: Histogram,
}

// Inclusive bounds 1, 2, 4, ..., 2^63, u64::MAX ns. Quantiles are
// computed only on admin reads. Recording uses one leading-zero count.
struct Histogram([u64; 65]);

impl Default for Histogram {
    fn default() -> Self {
        Self([0; 65])
    }
}

impl Histogram {
    fn measure(&mut self, start: Instant, total: &mut u64, peak: &mut u64) {
        let ns = start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
        *total = total.saturating_add(ns);
        *peak = (*peak).max(ns);
        self.record(ns);
    }

    fn record(&mut self, ns: u64) {
        self.0[(64 - ns.saturating_sub(1).leading_zeros()) as usize] += 1;
    }

    fn quantiles(&self) -> (u64, u64) {
        let n = self.0.iter().sum::<u64>();
        if n == 0 {
            return (0, 0);
        }
        let mut p50 = 0;
        let mut count = 0;
        for (i, &samples) in self.0.iter().enumerate() {
            count += samples;
            let bound = 1u64.checked_shl(i as u32).unwrap_or(u64::MAX);
            if p50 == 0 && count >= n.div_ceil(2) {
                p50 = bound;
            }
            if count >= n - n / 100 {
                return (p50, bound);
            }
        }
        unreachable!()
    }
}

impl Accounting {
    pub(super) fn snapshot(&self) -> Vec<CacheUsageGroup> {
        self.groups
            .iter()
            .cloned()
            .zip(&self.timings)
            .map(|(mut g, t)| {
                (g.stage_p50_ns, g.stage_p99_ns) = t.stage.quantiles();
                (g.observe_p50_ns, g.observe_p99_ns) = t.observe.quantiles();
                (g.commit_p50_ns, g.commit_p99_ns) = t.commit.quantiles();
                (g.finish_p50_ns, g.finish_p99_ns) = t.finish.quantiles();
                g
            })
            .collect()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.requests.is_empty()
    }

    /// The normal case is a handful of configured tiers. Scan borrowed
    /// labels to avoid allocating model/tier strings on every admission.
    fn group(&mut self, model: &str, tier: &str, domain: Option<&str>) -> usize {
        if let Some(i) = self.groups.iter().position(|g| {
            !g.overflow && g.model == model && g.tier == tier && g.domain.as_deref() == domain
        }) {
            return i;
        }
        let i = self.groups.len();
        let overflow = i - usize::from(self.overflow.is_some()) >= GROUP_LIMIT
            || model.len() > LABEL_BYTES
            || tier.len() > LABEL_BYTES
            || domain.is_some_and(|d| d.len() > LABEL_BYTES);
        self.groups.push(if overflow {
            if let Some(existing) = self.overflow {
                return existing;
            }
            self.overflow = Some(i);
            CacheUsageGroup {
                overflow: true,
                ..Default::default()
            }
        } else {
            CacheUsageGroup {
                model: model.to_owned(),
                tier: tier.to_owned(),
                domain: domain.map(str::to_owned),
                ..Default::default()
            }
        });
        self.timings.push(Timings::default());
        i
    }

    fn complete<'a>(
        group: &mut CacheUsageGroup,
        account: Account,
        outputs: u32,
        keys: &'a [PageKey],
    ) -> &'a [PageKey] {
        let facts = account.facts;
        group.completed += 1;
        group.prompt_tokens += u64::from(facts.prompt_tokens);
        group.physical_tokens += u64::from(facts.physical_tokens);
        group.best_candidate_tokens += u64::from(facts.best_candidate_tokens);
        group.gap_tokens += u64::from(
            facts
                .best_candidate_tokens
                .saturating_sub(facts.physical_tokens),
        );
        group.cached_tokens += u64::from(account.cached);
        if let Some(history) = account.observation.history_tokens {
            group.history_requests += 1;
            group.history_tokens += u64::from(history.min(facts.prompt_tokens));
        }
        if let Some(c) = account.observation.continuation
            && c.block_tokens > 0
        {
            let computed = u64::from(facts.prompt_tokens % c.block_tokens)
                + u64::from(outputs.saturating_sub(1));
            let expected = computed / u64::from(c.block_tokens);
            // The control frame can omit the extension on a size limit.
            // Never publish keys beyond the sequence confirmed by the node.
            if expected == keys.len() as u64 {
                return keys;
            }
            group.dropped_extensions += 1;
        }
        &[]
    }
}

impl<P: RouterPolicy> Router<P> {
    pub(super) fn stage_usage(
        &mut self,
        job: &mut PreprocessedJob,
        facts: DispatchFacts,
        managed: bool,
    ) {
        let ledger = &mut self.accounting;
        if let Some(account) = ledger.requests.get_mut(&job.req_id) {
            // A new physical lease can see a different hit. Keep the
            // original observation even if the first attempt warmed the KV.
            // A replay starts a fresh physical cursor. Keep the writer
            // generation monotonic across attempts of the logical request.
            if let Some((_, cursor)) = &mut account.last_move {
                *cursor = 0;
            }
            account.facts = facts;
            account.attempts = account.attempts.saturating_add(1);
            ledger.groups[account.group].retries += 1;
        } else {
            let domain = self.usage_policy.as_ref().and_then(|p| p.domain(job));
            let group = ledger.group(&job.model_id, job.tier.as_str(), domain);
            let stats = &mut ledger.groups[group];
            stats.admitted += 1;
            stats.inflight += 1;
            if let Some(policy) = self.usage_policy.as_mut() {
                let start = Instant::now();
                let keys = std::mem::take(&mut job.usage_keys);
                policy.stage(job, keys);
                ledger.timings[group].stage.measure(
                    start,
                    &mut stats.stage_ns,
                    &mut stats.stage_max_ns,
                );
            }
            ledger.requests.insert(
                job.req_id,
                Account {
                    arrival: self
                        .prefill_queue
                        .waits
                        .arrival(job.req_id)
                        .unwrap_or_else(Instant::now),
                    deadline: self.prefill_queue.waits.deadline(job.req_id),
                    spent: Duration::ZERO,
                    last_move: None,
                    trace: job.trace_id,
                    attempts: 1,
                    publication: Publication::default(),
                    managed,
                    group,
                    facts,
                    observation: UsageObservation::default(),
                    committed: false,
                    cached: facts.physical_tokens,
                },
            );
        }
        // The worker and retained prefill job only need physical keys.
        job.billing = Default::default();
        job.usage_keys = Vec::new();
        job.usage_seed = None;
    }

    pub(super) fn prepare_dispatch(&mut self, cmd: &mut RunPrefillCmd) -> bool {
        let id = cmd.job.req_id;
        let Some(state) = self.active.get_mut(&id) else {
            return false;
        };
        let usage = match state {
            RequestState::Prefill(p) if p.p.lease == cmd.lease => &mut p.usage,
            RequestState::Generation(g) if g.d.lease == cmd.lease => {
                cmd.local.as_mut().expect("local generation usage")
            }
            _ => return false,
        };
        Self::prepare_usage(
            &mut self.accounting,
            &mut self.usage_policy,
            &cmd.job,
            usage,
        );
        true
    }
    pub(super) fn prepare_usage(
        accounting: &mut Accounting,
        policy: &mut Option<Box<dyn crate::UsagePolicy>>,
        job: &PreprocessedJob,
        usage: &mut PromptUsage,
    ) {
        let id = job.req_id;
        let Some(policy) = policy.as_mut() else {
            return;
        };
        let account = accounting.requests.get_mut(&id).expect("admitted request");
        if !account.committed {
            let start = Instant::now();
            account.observation = policy.observe(job);
            let stats = &mut accounting.groups[account.group];
            stats.observations += 1;
            accounting.timings[account.group].observe.measure(
                start,
                &mut stats.observe_ns,
                &mut stats.observe_max_ns,
            );
        }
        let facts = account.facts;
        account.cached = policy
            .cached_tokens(job, facts, account.observation)
            .min(facts.prompt_tokens);
        usage.cached_tokens = account.cached;
        usage.history_tokens = account
            .observation
            .history_tokens
            .map(|h| h.min(facts.prompt_tokens));
        usage.continuation = account.observation.continuation;
    }

    pub(super) fn commit_dispatch(&mut self, id: ReqId) {
        let account = self
            .accounting
            .requests
            .get_mut(&id)
            .expect("admitted request");
        if !account.committed {
            account.committed = true;
            let stats = &mut self.accounting.groups[account.group];
            stats.commits += 1;
            if let Some(policy) = self.usage_policy.as_mut() {
                let start = Instant::now();
                policy.commit(id);
                self.accounting.timings[account.group].commit.measure(
                    start,
                    &mut stats.commit_ns,
                    &mut stats.commit_max_ns,
                );
            }
        }
    }

    pub(super) fn record_dispatch_failure(&mut self, id: ReqId) {
        if let Some(account) = self.accounting.requests.get(&id) {
            self.accounting.groups[account.group].dispatch_failures += 1;
        }
    }

    pub(super) fn end_accounting(&mut self, id: ReqId, outcome: Terminal<'_>) {
        self.checkpoint_scopes.remove(&id);
        let Some(account) = self.accounting.requests.remove(&id) else {
            // Queue-only exits have no physical usage account.
            if obs::enabled()
                && let Some(entry) = self.prefill_queue.get(id)
            {
                let (name, result) = if matches!(outcome, Terminal::Cancelled) {
                    ("router_cancelled_total", "cancelled")
                } else {
                    ("router_failed_total", "failed")
                };
                obs::count(name, 1);
                obs::Event::new("router", "router.terminal")
                    .req(id.0)
                    .trace(entry.job.trace_id)
                    .label("execution_outcome", result)
                    .num("attempts", 0)
                    .flag("committed", false)
                    .duration("prefill_queue_us", entry.enqueued_at.elapsed())
                    .emit();
            }
            return;
        };
        if obs::enabled() {
            let (name, result, outputs) = match &outcome {
                Terminal::Completed { outputs, .. } if account.committed => {
                    ("router_completed_total", "completed", Some(*outputs))
                }
                Terminal::Cancelled => ("router_cancelled_total", "cancelled", None),
                _ => ("router_failed_total", "failed", None),
            };
            obs::count(name, 1);
            let mut event = obs::Event::new("router", "router.terminal")
                .req(id.0)
                .trace(account.trace)
                .label("execution_outcome", result)
                .num("attempts", account.attempts.into())
                .flag("committed", account.committed)
                .num("prompt_tokens", account.facts.prompt_tokens.into())
                .num(
                    "best_candidate_tokens",
                    account.facts.best_candidate_tokens.into(),
                )
                .num("cached_tokens", account.cached.into());
            if account.managed {
                let p = &account.publication;
                event = event
                    .num("physical_hit_tokens", account.facts.physical_tokens.into())
                    .num("published_pages", p.depth.into())
                    .num("directory_pages", p.prefix.deepest_pages.into())
                    .label("prefix_limit", p.clamp);
                if let Some((index, reason)) = p.rejected {
                    event = event
                        .num("first_rejected_page", index.into())
                        .text("seal_reject", &format!("{reason:?}"));
                }
            }
            if let Some(n) = outputs {
                event = event.num("generated_tokens", n.into());
            }
            event.emit();
        }
        let group = account.group;
        let stats = &mut self.accounting.groups[group];
        stats.inflight -= 1;
        let extension = match outcome {
            Terminal::Failed => {
                stats.failed += 1;
                None
            }
            Terminal::Cancelled => {
                stats.cancelled += 1;
                None
            }
            Terminal::Completed { outputs, keys } if account.committed => {
                Some(Accounting::complete(stats, account, outputs, keys))
            }
            Terminal::Completed { .. } => {
                stats.failed += 1;
                None
            }
        };
        if let Some(policy) = self.usage_policy.as_mut() {
            let start = Instant::now();
            policy.finish(id, extension);
            stats.finishes += 1;
            self.accounting.timings[group].finish.measure(
                start,
                &mut stats.finish_ns,
                &mut stats.finish_max_ns,
            );
        }
    }
}

fn decode_clamp<'de, D: serde::Deserializer<'de>>(d: D) -> Result<&'static str, D::Error> {
    let value = <&str as serde::Deserialize>::deserialize(d)?;
    [
        "",
        "none",
        "retry_local_only",
        "policy_limit",
        "boundary",
        "unreachable",
    ]
    .into_iter()
    .find(|label| *label == value)
    .ok_or_else(|| serde::de::Error::custom("unknown prefix clamp"))
}

impl Accounting {
    pub(super) fn rebuild(&mut self) -> Result<(), String> {
        if self.groups.len() > GROUP_LIMIT + 1
            || self.overflow.is_some_and(|n| n >= self.groups.len())
            || self
                .groups
                .iter()
                .enumerate()
                .any(|(i, g)| g.overflow != (Some(i) == self.overflow))
        {
            return Err("invalid accounting group index".into());
        }
        let mut counts = vec![0u64; self.groups.len()];
        for account in self.requests.values() {
            *counts
                .get_mut(account.group)
                .ok_or("unknown accounting group")? += 1;
        }
        if self.groups.iter().zip(counts).any(|(g, n)| g.inflight != n) {
            return Err("inconsistent accounting group totals".into());
        }
        self.timings
            .resize_with(self.groups.len(), Timings::default);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantiles_are_nearest_rank_upper_bounds_even_at_extremes() {
        let mut h = Histogram::default();
        assert_eq!(h.quantiles(), (0, 0));
        for _ in 0..50 {
            h.record(4);
        }
        for _ in 0..49 {
            h.record(65);
        }
        h.record(u64::MAX);
        assert_eq!(h.quantiles(), (4, 128));
        h.record(u64::MAX);
        assert_eq!(h.quantiles(), (128, u64::MAX));
    }

    #[test]
    fn usage_groups_bound_both_label_length_and_cardinality() {
        let mut ledger = Accounting::default();
        let overflow = ledger.group("m", &"x".repeat(LABEL_BYTES + 1), None);
        for i in 0..GROUP_LIMIT {
            let tier = format!("t{i}");
            let group = ledger.group("m", &tier, Some("domain"));
            assert_ne!(group, overflow);
            assert_eq!(ledger.group("m", &tier, Some("domain")), group);
        }
        assert_eq!(ledger.group("m", "t1", Some("other")), overflow);
        assert_eq!(ledger.group("x", "t1", Some("domain")), overflow);
        assert_eq!(ledger.groups.len(), GROUP_LIMIT + 1);
        assert!(ledger.groups[overflow].overflow);
    }
}
