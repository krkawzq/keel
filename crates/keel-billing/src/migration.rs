//! The router owns the observation selected at dispatch. The policy owns
//! the transaction that published it and the reporting rule across retries.
use super::*;
use std::time::Instant;

const VERSION: u8 = 1;
const TAIL: u8 = 2;

pub(super) enum Capture {
    Idle,
    Recording(Instant),
    Staged(Box<HistorySession<ReqId, Option<u128>>>, Instant),
}

#[derive(Serialize, Deserialize)]
struct Header {
    version: u8,
    binding: [u8; 32],
    overrides: Vec<(ReqId, Override)>,
}

impl Billing {
    fn migration_binding(&self) -> Result<[u8; 32], String> {
        let c = &self.config;
        // The history binding covers domain limits and the physical key
        // scheme. Maintenance snapshot paths belong to the receiving host.
        let domains: Vec<_> = c
            .domains
            .iter()
            .map(|(name, d)| (name, d.basis, d.unsalted, d.extend_output))
            .collect();
        let manifest = postcard::to_stdvec(&(
            &self.namespace,
            &self.model_id,
            c.block_tokens,
            &c.tier_domains,
            domains,
            c.basis,
            c.pending_pressure,
            c.accept_body_salt,
            c.unsalted,
            c.extend_output,
        ))
        .map_err(|_| "cannot encode billing binding")?;
        Ok(Sha256::digest(manifest).into())
    }

    pub(super) fn begin_capture(&mut self, origin: Instant) -> Result<Vec<u8>, String> {
        if !matches!(self.capture, Capture::Idle) {
            return Err("billing migration already active".into());
        }
        let base = self.session.begin_migration(origin)?;
        self.capture = Capture::Recording(origin);
        Ok(base)
    }

    pub(super) fn stage_capture(&mut self, data: &[u8]) -> Result<(), String> {
        if !matches!(self.capture, Capture::Idle) {
            return Err("billing migration already active".into());
        }
        let now = Instant::now();
        let base = self.session.read_migration(data, now)?;
        self.capture = Capture::Staged(Box::new(base), now);
        Ok(())
    }

    pub(super) fn export_state(&self, now: Instant) -> Result<Vec<u8>, String> {
        let mut overrides: Vec<_> = self
            .overrides
            .iter()
            .map(|(&id, &rule)| (id, rule))
            .collect();
        overrides.sort_unstable_by_key(|&(id, _)| id);
        let version = match self.capture {
            Capture::Idle => VERSION,
            Capture::Recording(origin) if origin == now => TAIL,
            _ => return Err("invalid billing capture state or origin".into()),
        };
        let header = Header {
            version,
            binding: self.migration_binding()?,
            overrides,
        };
        let out = postcard::to_stdvec(&header).map_err(|_| "cannot encode billing header")?;
        let mut data = if version == TAIL {
            self.session.write_migration_tail(out, now)?
        } else {
            self.session.write_migration(out, now)?
        };
        data.extend_from_slice(&Sha256::digest(&data));
        Ok(data)
    }

    pub(super) fn import_state(&mut self, data: &[u8], now: Instant) -> Result<(), String> {
        let end = data
            .len()
            .checked_sub(32)
            .ok_or("truncated billing image")?;
        let (image, digest) = data.split_at(end);
        if Sha256::digest(image)[..] != *digest {
            return Err("invalid billing image checksum".into());
        }
        let (header, body): (Header, _) =
            postcard::take_from_bytes(image).map_err(|_| "invalid billing migration header")?;
        if header.binding != self.migration_binding()? {
            return Err("incompatible billing migration header".into());
        }
        if header.overrides.windows(2).any(|w| w[0].0 >= w[1].0) {
            return Err("invalid billing override order".into());
        }
        let overrides: HashMap<_, _> = header.overrides.into_iter().collect();
        let session = match (&self.capture, header.version) {
            (Capture::Idle, VERSION) => self.session.read_migration(body, now)?,
            (Capture::Staged(..), TAIL) => {
                let Capture::Staged(base, staged_at) =
                    std::mem::replace(&mut self.capture, Capture::Idle)
                else {
                    unreachable!()
                };
                self.session
                    .read_migration_tail(*base, staged_at, body, now)?
            }
            _ => return Err("invalid billing migration sequence".into()),
        };
        for (id, read_only) in session.pending_requests() {
            match overrides.get(&id) {
                Some(Override::Basis(_)) => (),
                Some(Override::Physical | Override::Miss) if read_only => (),
                _ => return Err("missing or inconsistent billing override".into()),
            }
        }
        self.session = session;
        self.overrides = overrides;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_protocol::{Envelope, Surface};

    fn job(id: u64) -> PreprocessedJob {
        PreprocessedJob {
            trace_id: 0,
            tokenizer_id: None,
            cache_domain: None,
            req_id: ReqId(id),
            model_id: "model".into(),
            tier: keel_router::TierId::new("fast"),
            priority: 0,
            tenant: vec![7],
            billing: BillingIdentity::Explicit(BillSalt(123)),
            usage_keys: Vec::new(),
            usage_seed: None,
            shared_page_keys: false,
            tokens: vec![1, 2, 3, 4],
            page_keys: Vec::new(),
            media_spans: Vec::new(),
            media_blobs: Vec::new(),
            sampling: Default::default(),
            max_new_tokens: 3,
            stop_strings: Vec::new(),
            stream: true,
            include_usage: false,
            logprobs: None,
            envelope: Envelope {
                surface: Surface::Chat,
                anthropic_version: None,
                anthropic_beta: None,
                include: None,
                reasoning_summary: None,
                reasoning_exclude: None,
                thinking_display: None,
                context_window_capped: false,
            },
            engine_extra: Default::default(),
            output_init: Vec::new(),
            policy_meta: Vec::new(),
            ingress: keel_router::IngressReturn {
                proc_name: "gw".into(),
                ep_id: 1,
                link_addr: None,
            },
        }
    }

    fn open(c: BillingConfig) -> Billing {
        Billing::open("namespace", "model", PhysicalNamespace::Request, c).unwrap()
    }

    #[test]
    fn transfer_retains_accepted_and_blocked_dispatches_and_read_only_credit() {
        let mut config = BillingConfig {
            block_tokens: 2,
            max_pending_bytes: 32,
            basis: BillingBasis::History,
            tier_domains: [("fast".into(), "shared".into())].into(),
            ..Default::default()
        };
        let mut source = open(config.clone());
        let accepted = job(1);
        let blocked = job(2);
        let mut read_only = job(3);
        read_only.tokens[3] = 5;
        source.stage(&accepted, vec![]);
        source.stage(&blocked, vec![]);
        assert_eq!(source.observe(&blocked).history_tokens, Some(0));
        let observation = source.observe(&accepted);
        let tip = observation.continuation.unwrap().previous;
        source.commit(accepted.req_id);
        source.stage(&read_only, vec![]);
        assert_eq!(source.observe(&read_only).history_tokens, Some(2));
        config.basis = BillingBasis::Physical;
        source
            .retune(PhysicalNamespace::Request, config.clone())
            .unwrap();
        let now = Instant::now();
        let bytes = source.migration_export(now).unwrap();
        let mut target: Box<dyn UsagePolicy> = Box::new(open(config));
        target.migration_import(&bytes, now).unwrap();
        assert_eq!(target.migration_export(now).unwrap(), bytes);
        assert_eq!(target.history_stats()[1].pending_bytes, 32);
        assert_eq!(target.history_stats()[1].pending_requests, 2);
        assert_eq!(target.observe(&blocked).history_tokens, Some(4));
        let facts = DispatchFacts {
            physical_tokens: 4,
            ..Default::default()
        };
        assert_eq!(target.cached_tokens(&accepted, facts, observation), 0);
        let trim = TrimSaltReq {
            salt: BillSalt(123),
            max_pages: 0,
            max_records: 0,
            ttl_ms: None,
        };
        assert_eq!(target.trim(&trim).pages, 2);
        // A retry cannot republish a trimmed prefix from a committed send.
        target.commit(accepted.req_id);
        assert_eq!(target.observe(&blocked).history_tokens, Some(0));
        let prior = target.observe(&read_only);
        assert_eq!(target.cached_tokens(&read_only, facts, prior), 2);
        target.commit(read_only.req_id);
        target.finish(read_only.req_id, None);
        target.commit(blocked.req_id);
        let extra = tip.next(&[8, 9], None);
        target.finish(accepted.req_id, Some(&[extra]));
        target.finish(accepted.req_id, Some(&[extra]));
        assert_eq!(target.history_stats()[1].pending_bytes, 32);
        target.finish(blocked.req_id, None);
        let row = &target.history_stats()[1];
        assert_eq!(row.pending_bytes, 0);
        assert_eq!(row.pending_requests, 0);
        assert_eq!(row.trimmed_pages, 2);
        assert_eq!(row.pages, 3);
    }

    #[test]
    fn invalid_or_mismatched_state_cannot_replace_a_live_policy() {
        let mut source = open(BillingConfig::default());
        let mut target = open(BillingConfig::default());
        target.stage(&job(77), vec![]);
        source.stage(&job(1), vec![]);
        let now = Instant::now();
        let prior = target.migration_export(now).unwrap();
        let bytes = source.migration_export(now).unwrap();
        assert!(target.migration_import(&bytes[1..], now).is_err());
        let mut config = source.config.clone();
        config.accept_body_salt = true;
        assert!(open(config).migration_import(&bytes, now).is_err());
        source.overrides.clear();
        let incomplete = source.migration_export(now).unwrap();
        assert!(target.migration_import(&incomplete, now).is_err());
        assert_eq!(target.migration_export(now).unwrap(), prior);
    }

    #[test]
    fn staged_history_replays_once_and_abort_releases_capture() {
        let config = BillingConfig {
            block_tokens: 2,
            basis: BillingBasis::History,
            ..Default::default()
        };
        let mut source = open(config.clone());
        let mut target = open(config);
        source.stage(&job(1), vec![]);
        let now = Instant::now();
        let base = source.migration_begin(now).unwrap();
        assert!(source.migration_begin(now).is_err());
        assert!(
            source
                .migration_export(Instant::now() + std::time::Duration::from_secs(1))
                .is_err()
        );
        let first = source.migration_export(now).unwrap();
        assert!(target.migration_import(&first, now).is_err());
        assert!(target.migration_stage(&base[..base.len() - 1]).is_err());
        target.migration_stage(&base).unwrap();
        assert!(target.migration_stage(&base).is_err());
        assert_eq!(target.history_stats()[0].pending_requests, 0);
        source.commit(ReqId(1));
        source.stage(&job(2), vec![]);
        let previous = source.observe(&job(2)).history_tokens;
        let tail = source.migration_export(now).unwrap();
        assert_ne!(tail, first);
        target.migration_import(&tail, now).unwrap();
        assert!(target.migration_import(&tail, now).is_err());
        assert_eq!(target.observe(&job(2)).history_tokens, previous);
        source.migration_release();
        assert_eq!(
            source.migration_export(now).unwrap(),
            target.migration_export(now).unwrap()
        );
        let fresh = source.migration_begin(now).unwrap();
        target.migration_stage(&fresh).unwrap();
        source.migration_release();
        target.migration_release();
        assert_eq!(
            source.migration_export(now).unwrap(),
            target.migration_export(now).unwrap()
        );
    }
}
