//! Drive an isolated, configured Router with synthetic text completions.
//! Rounds track control events, not device time.
use keel_router::{
    HandoffDesc, PreprocessedJob, PromptUsage, ReqId, Router, RouterAction, RouterPolicy,
    wire::{
        FinishLeaseMsg, HandoffOffloadedMsg, HybridPrefillDone, KvLoadedMsg, PrefillDoneMsg,
        ReclaimDoneMsg, SealPagesMsg,
    },
};
use serde::Serialize;
use std::collections::{BTreeMap, HashSet};

#[derive(Debug, Clone)]
pub struct ReplayConfig {
    /// Cancel accepted requests before the first dispatch.
    pub cancel: Vec<ReqId>,
    pub lose_first_prefiller: bool,
    pub max_rounds: usize,
}

impl Default for ReplayConfig {
    fn default() -> Self {
        Self {
            cancel: Vec::new(),
            lose_first_prefiller: false,
            max_rounds: 256,
        }
    }
}

#[derive(Default, Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ReplayReport {
    pub accepted: BTreeMap<String, usize>,
    pub rejected: BTreeMap<String, usize>,
    pub completed: BTreeMap<String, usize>,
    pub retries: usize,
    pub failed: usize,
    pub cancelled: usize,
    pub rounds: usize,
    pub peak_pool_pages: u32,
    pub peak_handoffs: usize,
    pub unfinished: usize,
}

/// Consume a fresh router. Supply jobs with unique IDs and full-page
/// physical keys, as the normal preprocessor does. A decoder finishes
/// after max_new_tokens logical rounds. A round limit retains unfinished
/// requests in the report.
pub fn run<P: RouterPolicy>(
    mut router: Router<P>,
    jobs: impl IntoIterator<Item = PreprocessedJob>,
    config: &ReplayConfig,
) -> Result<ReplayReport, String> {
    if config.max_rounds == 0
        || router.active_count() + router.prefill_queue_len() + router.decode_queue_len() != 0
    {
        return Err("replay requires an empty router and positive round limit".into());
    }
    let mut report = ReplayReport::default();
    let mut ids = HashSet::new();
    let mut open = HashSet::new();
    for job in jobs {
        let id = job.req_id;
        if !ids.insert(id)
            || !job.media_spans.is_empty()
            || !job.media_blobs.is_empty()
            || job.tokens.is_empty()
            || job.max_new_tokens == 0
        {
            return Err(format!("invalid or duplicate text request {id:?}"));
        }
        let tier = job.tier.0.clone();
        let counts = if router.submit_job(job).accepted {
            open.insert(id);
            &mut report.accepted
        } else {
            &mut report.rejected
        };
        *counts.entry(tier).or_default() += 1;
    }
    for &id in &config.cancel {
        if open.remove(&id) {
            router.cancel_job(id);
            report.cancelled += 1;
        }
    }
    let mut attempts = HashSet::new();
    let mut finishes = BTreeMap::<usize, Vec<(FinishLeaseMsg, String)>>::new();
    let mut native = BTreeMap::<usize, Vec<keel_router::wire::StartRequest>>::new();
    let mut lost = None;
    for step in 1..=config.max_rounds {
        report.rounds = step;
        for cmd in native.remove(&step).unwrap_or_default() {
            use keel_router::wire::{ReplicaReport, RuntimeReport};
            let req = cmd.job.req_id;
            if open.remove(&req) {
                let usage = keel_engine_protocol::RequestUsage {
                    prompt_tokens: cmd.job.tokens.len() as u64,
                    generated_tokens: cmd.job.max_new_tokens.into(),
                    cached_tokens: None,
                    replayed_tokens: None,
                };
                for event in [
                    RuntimeReport::Terminal {
                        req,
                        permit: cmd.permit,
                        outcome: keel_engine_protocol::RequestOutcome::Length,
                        usage,
                    },
                    RuntimeReport::Retired {
                        req,
                        permit: cmd.permit,
                    },
                ] {
                    router.on_replica_report(ReplicaReport {
                        replica: cmd.replica,
                        event,
                    });
                }
                *report.completed.entry(cmd.job.tier.0).or_default() += 1;
            }
        }
        if let Some(batch) = finishes.remove(&step) {
            for (msg, tier) in batch {
                if open.remove(&msg.req_id) {
                    router.on_finish_lease(msg);
                    *report.completed.entry(tier).or_default() += 1;
                }
            }
        }
        router.step();
        for pool in router.cache().pool_occupancies() {
            if pool.used > pool.quota {
                return Err("physical page quota exceeded".into());
            }
            report.peak_pool_pages = report.peak_pool_pages.max(pool.used);
        }
        for action in router.take_actions() {
            let (job, lease) = match action {
                RouterAction::StartRequest { cmd, .. }
                    if matches!(
                        cmd.grant,
                        keel_router::wire::RequestGrant::Private
                            | keel_router::wire::RequestGrant::Leased(None)
                    ) =>
                {
                    native
                        .entry(
                            step.checked_add(cmd.job.max_new_tokens as usize)
                                .ok_or("round overflow")?,
                        )
                        .or_default()
                        .push(cmd);
                    continue;
                }
                RouterAction::RunPrefill { node_id, cmd } => {
                    let id = cmd.job.req_id;
                    if !attempts.insert(id) {
                        report.retries += 1;
                    }
                    if config.lose_first_prefiller && lost.is_none() {
                        lost = Some(node_id);
                        router.on_node_down(node_id);
                    }
                    if lost == Some(node_id) {
                        continue;
                    }
                    if cmd.load_ticket.is_some() {
                        router.on_kv_loaded(KvLoadedMsg {
                            req_id: id,
                            ticket: cmd.load_ticket,
                            handoff: None,
                            ok: true,
                            error: None,
                        });
                    }
                    let domain = cmd
                        .job
                        .cache_domain
                        .as_ref()
                        .ok_or("missing cache domain")?;
                    let pt = domain.page_tokens as usize;
                    let full = cmd.job.page_keys.len();
                    if pt == 0 || full != cmd.job.tokens.len() / pt {
                        return Err("incorrect full-page key count".into());
                    }
                    let sealed = cmd
                        .job
                        .page_keys
                        .iter()
                        .map(|key| (*key, Vec::new()))
                        .collect();
                    if cmd.local.is_some() {
                        router.on_seal_pages(SealPagesMsg {
                            lease: cmd.lease,
                            pages: sealed,
                        });
                        router.on_hybrid_prefill_done(HybridPrefillDone {
                            replica_id: cmd.replica_id,
                            req_id: id,
                            lease: cmd.lease,
                        });
                        (cmd.job, cmd.lease)
                    } else {
                        let mut tail_pages = Vec::new();
                        if !cmd.job.tokens.len().is_multiple_of(pt) {
                            for (kind, slots) in &cmd.page_tables {
                                tail_pages
                                    .push((*kind, *slots.get(full).ok_or("missing prompt tail")?));
                            }
                        }
                        router.on_prefill_done(PrefillDoneMsg {
                            handoff: HandoffDesc {
                                req_id: id,
                                prefill_node: node_id,
                                prefill_replica: cmd.replica_id,
                                prefill_lease: cmd.lease,
                                first_token: 1,
                                first_token_logprob: None,
                                sealed_pages: full as u32,
                                tail_pages,
                                state_slots: cmd.private_slots,
                                prompt_usage: PromptUsage::default(),
                            },
                            sealed,
                            error: None,
                        });
                        continue;
                    }
                }
                RouterAction::StartDecode { cmd, .. } => {
                    router.on_kv_loaded(KvLoadedMsg {
                        req_id: cmd.job.req_id,
                        ticket: cmd.load_ticket,
                        handoff: Some(keel_engine_protocol::TransferId(cmd.lease.0)),
                        ok: true,
                        error: None,
                    });
                    (cmd.job, cmd.lease)
                }
                RouterAction::JobFailed { msg, .. } => {
                    if open.remove(&msg.req_id) {
                        report.failed += 1;
                    }
                    continue;
                }
                RouterAction::SetReplicaRole(cmd) => {
                    router.on_replica_role_applied(&cmd);
                    continue;
                }
                RouterAction::ReclaimMove { cmd, .. } => {
                    router.on_reclaim_done(ReclaimDoneMsg {
                        ticket: cmd.ticket,
                        ok: true,
                    });
                    continue;
                }
                RouterAction::OffloadHandoff { cmd, .. } => {
                    router.on_handoff_offloaded(HandoffOffloadedMsg {
                        req_id: cmd.req_id,
                        ticket: cmd.ticket,
                        ok: true,
                    });
                    continue;
                }
                RouterAction::RegionFailed { .. }
                | RouterAction::SharedLoadDone { .. }
                | RouterAction::UpdateReplicaSchedParams { .. } => continue,
                other => {
                    return Err(format!(
                        "unsupported replay action {:?}",
                        std::mem::discriminant(&other)
                    ));
                }
            };
            let at = step
                .checked_add(job.max_new_tokens as usize)
                .ok_or("round overflow")?;
            finishes.entry(at).or_default().push((
                FinishLeaseMsg {
                    output_keys: Vec::new(),
                    req_id: job.req_id,
                    lease,
                    outputs: job.max_new_tokens,
                    error: None,
                    physical_depth: 0,
                    confirmed_tokens: 0,
                },
                job.tier.0,
            ));
        }
        report.peak_handoffs = report.peak_handoffs.max(router.decode_queue_len());
        report.unfinished = open.len();
        if open.is_empty()
            && router.active_count() == 0
            && router.prefill_queue_len() == 0
            && router.decode_queue_len() == 0
        {
            break;
        }
    }
    Ok(report)
}
