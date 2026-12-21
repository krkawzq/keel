//! Configurable cache accounting. The scheduling ledger continues to charge
//! submitted work independently of the cache hit reported to a caller.
mod config;
mod keys;
mod migration;

pub use keel_accounting::SnapshotConfig;
use keel_accounting::{
    DomainLimits, HistoryConfig, HistoryLimits, HistorySession, HistoryStore, IndexSize,
    PromptChain, Stage,
};
use keel_pages::PageKey;
use keel_router::{
    BillSalt, BillingIdentity, DispatchFacts, PhysicalNamespace, PreprocessedJob, ReqId,
    UsageObservation, UsagePolicy,
    wire::{HistoryStats, TrimSaltReply, TrimSaltReq},
};
use keel_scheduling::prefix::MediaInput;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};

pub use config::{BillingBasis, BillingConfig, DomainConfig, PendingPressure, Unsalted};
pub use keys::identity;
pub use keys::prepare_keys;

/// Exceptional reporting choices persist across transport retries and
/// transparent physical re-admissions.
#[derive(Clone, Copy, Serialize, Deserialize)]
enum Override {
    Basis(BillingBasis),
    Miss,
    Physical,
}

pub struct Billing {
    namespace: String,
    config: BillingConfig,
    model_id: String,
    session: HistorySession<ReqId, Option<u128>>,
    capture: migration::Capture,
    overrides: HashMap<ReqId, Override>,
}

impl Billing {
    pub fn validate_tuning(
        &self,
        physical: PhysicalNamespace,
        config: &BillingConfig,
    ) -> Result<(), String> {
        let storage = config.storage(&self.namespace, &self.model_id, physical)?;
        self.session.validate_tuning(&storage)
    }
    pub fn retune(
        &mut self,
        physical: PhysicalNamespace,
        config: BillingConfig,
    ) -> Result<(), String> {
        let storage = config.storage(&self.namespace, &self.model_id, physical)?;
        self.session.retune(storage, config.max_pending_bytes)?;
        self.config = config;
        Ok(())
    }

    /// The physical namespace labels the snapshot's key scheme only. The
    /// router resolves physical keys independently before scheduling.
    pub fn open(
        namespace: &str,
        model_id: &str,
        physical: PhysicalNamespace,
        config: BillingConfig,
    ) -> std::io::Result<Self> {
        let storage = config
            .storage(namespace, model_id, physical)
            .map_err(std::io::Error::other)?;
        let mut store = HistoryStore::new(storage).map_err(std::io::Error::other)?;
        if let Some(path) = config.snapshot.load.as_deref() {
            let size = store.load_file(path).map_err(|e| {
                std::io::Error::new(e.kind(), format!("load {}: {e}", path.display()))
            })?;
            eprintln!(
                "loaded prefix history from {} ({} records, {} pages)",
                path.display(),
                size.records,
                size.pages
            );
        }
        Ok(Self {
            namespace: namespace.to_owned(),
            model_id: model_id.to_owned(),
            session: HistorySession::new(store, config.max_pending_bytes),
            capture: migration::Capture::Idle,
            config,
            overrides: HashMap::new(),
        })
    }
}

impl BillingBasis {
    fn report(self, facts: DispatchFacts, history: Option<u32>) -> u32 {
        let p = facts.physical_tokens;
        let Some(h) = history else { return p };
        match self {
            Self::Physical => p,
            Self::History => h,
            Self::PhysicalAndHistory => p.min(h),
            Self::BestAndHistory => h.min(p.max(facts.best_candidate_tokens)),
        }
    }
}

impl UsagePolicy for Billing {
    fn migration_precopy(&mut self) -> Result<bool, String> {
        if !matches!(self.capture, migration::Capture::Idle) {
            return Err("billing migration already active".into());
        }
        self.session.precopy()
    }

    fn migration_freeze(
        &mut self,
        origin: std::time::Instant,
    ) -> Result<keel_router::UsageEncoder, String> {
        let frozen = self.session.freeze_migration(origin)?;
        self.capture = migration::Capture::Recording(origin);
        Ok(Box::new(move || frozen.encode()))
    }

    fn migration_begin(&mut self, origin: std::time::Instant) -> Result<Vec<u8>, String> {
        self.begin_capture(origin)
    }

    fn migration_stage(&mut self, data: &[u8]) -> Result<(), String> {
        self.stage_capture(data)
    }

    fn migration_release(&mut self) {
        self.session.end_migration();
        self.capture = migration::Capture::Idle;
    }

    fn migration_export(&self, now: std::time::Instant) -> Result<Vec<u8>, String> {
        self.export_state(now)
    }

    fn migration_import(&mut self, data: &[u8], now: std::time::Instant) -> Result<(), String> {
        self.import_state(data, now)
    }

    fn preprocess_hint(&self) -> Vec<u8> {
        keys::hint(&self.config)
    }

    fn domain<'a>(&'a self, job: &PreprocessedJob) -> Option<&'a str> {
        self.config
            .tier_domains
            .get(job.tier.as_str())
            .map(String::as_str)
    }

    fn history_stats(&self) -> Vec<HistoryStats> {
        self.session
            .stats()
            .into_iter()
            .map(|row| HistoryStats {
                model: self.model_id.clone(),
                domain: row.domain,
                partitions: row.partitions,
                records: row.records,
                pages: row.pages,
                active_bytes: row.active_bytes,
                allocated_bytes: row.allocated_bytes,
                pending_bytes: row.pending_bytes,
                pending_requests: row.pending_requests,
                max_pages: row.max_pages,
                max_records: row.max_records,
                max_bytes: row.max_bytes,
                expired_pages: row.expired_pages,
                expired_records: row.expired_records,
                evicted_pages: row.evicted_pages,
                evicted_records: row.evicted_records,
                trimmed_pages: row.trimmed_pages,
                pressure_skips: row.pressure_skips,
                reclaim_pending: row.reclaim_pending,
                global_pressure: row.global_pressure,
                max_pending_bytes: row.max_pending_bytes,
                global_max_bytes: row.global_max_bytes,
                continuation_skips: row.continuation_skips,
                prepared_chains: row.prepared_chains,
                local_chains: row.local_chains,
                restored_pages: row.restored_pages,
                restored_bytes: row.restored_bytes,
                restore_ms: row.restore_ms,
            })
            .collect()
    }

    fn stage(&mut self, job: &PreprocessedJob, prepared_keys: Vec<PageKey>) {
        let domain = self
            .config
            .tier_domains
            .get(job.tier.as_str())
            .map(String::as_str);
        let policy = self.config.resolve(domain);
        let partition = match job.billing {
            BillingIdentity::Explicit(salt) => Some(salt),
            BillingIdentity::Body(salt) if self.config.accept_body_salt => Some(salt),
            BillingIdentity::Invalid | BillingIdentity::InvalidBody
                if self.config.accept_body_salt || job.billing == BillingIdentity::Invalid =>
            {
                self.overrides.insert(job.req_id, Override::Miss);
                return;
            }
            _ => match policy.unsalted {
                Unsalted::Physical => return,
                Unsalted::Partition => None,
                Unsalted::Miss => {
                    self.overrides.insert(job.req_id, Override::Miss);
                    return;
                }
            },
        };
        let block_tokens = self.config.block_tokens;
        let page = block_tokens as usize;
        let seed = keys::seed(&self.namespace, job, block_tokens, &job.tenant);
        let prepared =
            job.usage_seed == Some(seed) && prepared_keys.len() == job.tokens.len() / page;
        let keys = if prepared {
            prepared_keys
        } else {
            keys::chain(job, block_tokens, seed)
        };
        let max_extension_pages = if policy.extend_output {
            (job.tokens.len() % page + job.max_new_tokens.saturating_sub(1) as usize) / page
        } else {
            0
        };
        let stage = self
            .session
            .stage(
                job.req_id,
                domain,
                partition.map(|salt| salt.0),
                PromptChain {
                    seed,
                    keys,
                    prepared,
                    max_extension_pages,
                },
            )
            .expect("validated billing domain");
        // Retries inherit the basis selected when the transaction was staged,
        // even if its tier changes reporting policy before transport commits.
        self.overrides
            .insert(job.req_id, Override::Basis(policy.basis));
        if stage == Stage::ReadOnly {
            let fallback = match self.config.pending_pressure {
                PendingPressure::ReadOnly => return,
                PendingPressure::Miss => Override::Miss,
                PendingPressure::Physical => Override::Physical,
            };
            self.overrides.insert(job.req_id, fallback);
        }
    }

    fn observe(&mut self, job: &PreprocessedJob) -> UsageObservation {
        let Some(observation) = self.session.observe(job.req_id) else {
            return UsageObservation::default();
        };
        let block_tokens = self.config.block_tokens;
        UsageObservation {
            history_tokens: Some(observation.pages.saturating_mul(block_tokens)),
            continuation: observation
                .continuation
                .map(|previous| keel_router::UsageContinuation {
                    previous,
                    block_tokens,
                }),
        }
    }

    fn commit(&mut self, id: ReqId) {
        self.session.commit(id);
    }

    fn cached_tokens(
        &self,
        job: &PreprocessedJob,
        facts: DispatchFacts,
        observation: UsageObservation,
    ) -> u32 {
        match self.overrides.get(&job.req_id) {
            Some(Override::Basis(basis)) => basis.report(facts, observation.history_tokens),
            Some(Override::Miss) => 0,
            Some(Override::Physical) => facts.physical_tokens,
            None => self
                .config
                .resolve(self.domain(job))
                .basis
                .report(facts, observation.history_tokens),
        }
    }

    fn finish(&mut self, id: ReqId, extension: Option<&[PageKey]>) {
        self.overrides.remove(&id);
        self.session.finish(id, extension);
    }

    fn maintain(&mut self) {
        self.session.maintain();
    }

    fn save_snapshot(self: Box<Self>) -> std::io::Result<()> {
        let mut session = self.session;
        if let Some(path) = self.config.snapshot.save.as_deref() {
            let store = session
                .drained()
                .ok_or_else(|| std::io::Error::other("in-flight prefix extensions"))?;
            let size = store.save_file(path, self.config.snapshot.domains.as_deref())?;
            eprintln!(
                "saved prefix history to {} ({} records, {} pages)",
                path.display(),
                size.records,
                size.pages
            );
        }
        Ok(())
    }

    fn trim(&mut self, req: &TrimSaltReq) -> TrimSaltReply {
        let size = self.session.trim_all(
            Some(req.salt.0),
            IndexSize {
                pages: req.max_pages,
                records: req.max_records,
            },
            req.ttl_ms,
        );
        TrimSaltReply {
            pages: size.pages,
            records: size.records,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn malformed_body_values_are_never_reinterpreted_as_missing() {
        for raw in ["null", "7", r#""""#, r#""value""#] {
            let text =
                format!(r#"{{"billing-salt":{raw},"messages":[{{"role":"user","content":"a"}}]}}"#);
            let req =
                keel_protocol::convert(keel_protocol::Surface::Chat, text.as_bytes(), &[]).unwrap();
            let key = identity("fixture", &req.request);
            if raw == r#""value""# {
                assert!(matches!(key, BillingIdentity::Body(_)));
            } else {
                assert_eq!(key, BillingIdentity::InvalidBody);
            }
        }
    }

    #[test]
    fn formulas_distinguish_an_unknown_history_from_a_miss() {
        let facts = DispatchFacts {
            prompt_tokens: 1024,
            physical_tokens: 128,
            best_candidate_tokens: 512,
        };
        for (basis, expected) in [
            (BillingBasis::Physical, 128),
            (BillingBasis::PhysicalAndHistory, 128),
            (BillingBasis::BestAndHistory, 512),
            (BillingBasis::History, 768),
        ] {
            assert_eq!(basis.report(facts, Some(768)), expected);
            assert_eq!(basis.report(facts, None), 128);
            if basis != BillingBasis::Physical {
                assert_eq!(basis.report(facts, Some(0)), 0);
                assert_eq!(basis.report(facts, Some(64)), 64);
            }
        }
    }

    #[test]
    fn accounting_config_roundtrips_and_validates_time_and_capacity_limits() {
        let mut cfg = BillingConfig::default();
        assert!(toml::from_str::<BillingConfig>("max_pags = 42").is_err());
        assert!(toml::from_str::<BillingConfig>("[domains.public]\nmax_pags = 42").is_err());
        let encoded = toml::to_string(&cfg).unwrap();
        assert_eq!(toml::from_str::<BillingConfig>(&encoded).unwrap(), cfg);
        cfg.limits.retention_seconds = cfg.limits.ttl_seconds - 1;
        assert!(cfg.validate().is_err());
        cfg.limits.retention_seconds = cfg.limits.ttl_seconds;
        cfg.limits.max_scope_records = 0;
        assert!(cfg.validate().is_err());
    }
}
