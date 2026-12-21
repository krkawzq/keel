//! Compose a negotiated engine session with model-specific replica components.
use crate::ManagedReplicaSpec;
use keel_engine::{
    DefaultPolicy, EngineSession, Layouts, LocalCache, Replica, ReplicaBuilder, ReplicaConfig,
    ReplicaError,
};
use keel_router::{ReplicaRole, TierId};
use keel_scheduling::SpecSchedule;
use keel_transport::Fabric;
use std::sync::Arc;

pub type LaunchedReplica = (ManagedReplicaSpec, Arc<LocalCache>);

/// One schedule for capability checks, live batch selection and mock registration.
pub struct BatchSettings<'a> {
    pub schedule: SpecSchedule<'a>,
    pub prefill_chunk: u32,
    pub lookahead: bool,
}
impl<'a> BatchSettings<'a> {
    pub fn new(
        prefill_chunk: u32,
        lookahead: bool,
        no_draft: bool,
        fixed: u16,
        adaptive: &'a [(usize, u16)],
    ) -> Self {
        Self {
            prefill_chunk,
            lookahead,
            schedule: if no_draft {
                SpecSchedule::default()
            } else {
                SpecSchedule { fixed, adaptive }
            },
        }
    }

    pub fn check_engine(
        &self,
        role: ReplicaRole,
        caps: &keel_engine_protocol::Capabilities,
    ) -> Result<(), keel_engine_protocol::OpenError> {
        if !role.supported_by(caps) {
            return Err(keel_engine_protocol::OpenError::Unsupported(format!(
                "unsupported role {role:?}"
            )));
        }
        self.schedule
            .validate(caps.max_batch_tokens)
            .map_err(keel_engine_protocol::OpenError::Unsupported)?;
        let width = self.schedule.max_width();
        if width > 0
            && !caps.has_feature("fused")
            && !(caps.supports_mode(keel_engine_protocol::ExecMode::SpecDraft)
                && caps.supports_mode(keel_engine_protocol::ExecMode::SpecVerify))
        {
            return Err(keel_engine_protocol::OpenError::Unsupported(
                "speculative execution modes".into(),
            ));
        }
        caps.check_spec_width(width)
    }

    pub fn policy(&self) -> DefaultPolicy {
        DefaultPolicy {
            prefill_chunk: self.prefill_chunk,
            lookahead: self.lookahead,
            spec_width: self.schedule.fixed,
            adaptive_spec_widths: self.schedule.adaptive.to_vec(),
            ..Default::default()
        }
    }
}

pub struct ReplicaTarget<'a> {
    pub role: ReplicaRole,
    pub tier: Option<&'a TierId>,
    pub ep_name: &'a str,
}
impl ReplicaTarget<'_> {
    /// Keep slots and local cache paired with the session that allocated them.
    pub fn assemble<E: From<ReplicaError>>(
        self,
        session: EngineSession,
        fabric: &Arc<Fabric>,
        layouts: &Arc<Layouts>,
        mut policy: DefaultPolicy,
        config: ReplicaConfig,
        compose: impl FnOnce(ReplicaBuilder) -> Result<Replica, E>,
    ) -> Result<LaunchedReplica, E> {
        policy.lookahead &= session
            .client
            .step_capabilities()
            .is_some_and(|caps| caps.has_feature("lookahead_decode"));
        self.assemble_with_policy(session, fabric, layouts, Box::new(policy), config, compose)
    }

    /// Use an adapter's own batch policy after validating it against the session.
    pub fn assemble_with_policy<E: From<ReplicaError>>(
        self,
        session: EngineSession,
        fabric: &Arc<Fabric>,
        layouts: &Arc<Layouts>,
        policy: Box<dyn keel_engine::BatchPolicy>,
        config: ReplicaConfig,
        compose: impl FnOnce(ReplicaBuilder) -> Result<Replica, E>,
    ) -> Result<LaunchedReplica, E> {
        let EngineSession {
            client,
            kv_pool,
            cache,
            slots_per_kind,
            ..
        } = session;
        let caps = client
            .step_capabilities()
            .ok_or(ReplicaError::Invalid("expected step scheduling"))?;
        if !self.role.supported_by(caps) {
            return Err(ReplicaError::Invalid("engine does not support the requested role").into());
        }
        let cache = cache.ok_or(ReplicaError::Invalid("missing managed session cache"))?;
        let kv_pool = kv_pool.ok_or(ReplicaError::Invalid("missing managed session workspace"))?;
        let builder = Replica::builder(
            client,
            kv_pool,
            cache.clone(),
            fabric.clone(),
            layouts.clone(),
            policy,
            config,
        );
        let replica = compose(builder)?;
        Ok((
            ManagedReplicaSpec {
                replica,
                role: self.role,
                tier: self.tier.cloned(),
                ep_name: self.ep_name.to_owned(),
                slots_per_kind,
                role_rebuilder: None,
                cold_rebuilder: None,
            },
            cache,
        ))
    }
}

pub trait SessionLauncher {
    type Error;
    fn launch_session(
        &self,
        fabric: &Arc<Fabric>,
        layouts: &Arc<Layouts>,
        cache: Option<Arc<LocalCache>>,
    ) -> Result<LaunchedReplica, Self::Error>;
}

/// Share a single local cache and region namespace across successive launches.
pub struct NodeReplicaBuilder<C: SessionLauncher> {
    launcher: std::marker::PhantomData<fn(&C)>,
    fabric: Arc<Fabric>,
    layouts: Arc<Layouts>,
    local_cache: Option<Arc<LocalCache>>,
}

impl<C: SessionLauncher> NodeReplicaBuilder<C> {
    pub fn new(fabric: Arc<Fabric>, layouts: Arc<Layouts>) -> Self {
        Self {
            launcher: std::marker::PhantomData,
            fabric,
            layouts,
            local_cache: None,
        }
    }

    pub fn with_local_cache(mut self, local_cache: Arc<LocalCache>) -> Self {
        self.local_cache = Some(local_cache);
        self
    }

    pub fn fabric(&self) -> &Arc<Fabric> {
        &self.fabric
    }

    pub fn layouts(&self) -> &Arc<Layouts> {
        &self.layouts
    }

    pub fn local_cache(&self) -> Option<&Arc<LocalCache>> {
        self.local_cache.as_ref()
    }

    pub fn launch(&mut self, cfg: &C) -> Result<ManagedReplicaSpec, C::Error>
    where
        C::Error: From<ReplicaError>,
    {
        let (mut spec, cache) =
            cfg.launch_session(&self.fabric, &self.layouts, self.local_cache.clone())?;
        if self
            .local_cache
            .as_ref()
            .is_some_and(|shared| !Arc::ptr_eq(shared, &cache))
        {
            spec.replica.shutdown(false);
            return Err(ReplicaError::Invalid("launcher replaced the shared cache").into());
        }
        self.local_cache.get_or_insert(cache);
        Ok(spec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_engine::{KvPoolSpec, RestartMode};
    use keel_engine_mock::{MockConfig, run_slave_conn};
    use keel_engine_protocol::{ClientConfig, EngineClient, SchedulerOwner, SlaveConn};
    use std::os::unix::net::UnixStream;

    #[test]
    fn hot_pd_checks_both_roles_against_one_negotiated_schedule() {
        let mut caps = MockConfig {
            support_spec: true,
            max_seqs: 512,
            max_batch_tokens: 2048,
            ..Default::default()
        }
        .capabilities();
        caps.extensions = serde_json::json!({"max_spec_tokens": 4});
        let settings = BatchSettings::new(0, false, false, 0, &[(96, 4), (384, 3), (512, 2)]);
        settings.check_engine(ReplicaRole::Prefill, &caps).unwrap();
        settings.check_engine(ReplicaRole::Decode, &caps).unwrap();
        let policy = settings.policy();
        assert_eq!(policy.effective_spec_width(&caps, 96), 4);
        assert_eq!(policy.effective_spec_width(&caps, 384), 3);
        assert_eq!(policy.effective_spec_width(&caps, 512), 2);
        caps.extensions["max_spec_tokens"] = 2.into();
        assert!(settings.check_engine(ReplicaRole::Decode, &caps).is_err());
        assert_eq!(policy.effective_spec_width(&caps, 96), 2);
        caps.extensions["max_spec_tokens"] = 4.into();
        caps.max_batch_tokens = 4;
        assert!(settings.check_engine(ReplicaRole::Prefill, &caps).is_err());
        caps.max_batch_tokens = 2048;
        caps.modes
            .retain(|m| *m != keel_engine_protocol::ExecMode::SpecVerify);
        assert!(settings.check_engine(ReplicaRole::Decode, &caps).is_err());
    }

    #[test]
    fn request_owned_sessions_cannot_enter_managed_step_assembly() {
        let fabric = Fabric::new(Default::default()).unwrap();
        let layouts = Arc::new(Layouts::default());
        let (master, slave) = UnixStream::pair().unwrap();
        let slave = SlaveConn::from_stream(slave).unwrap();
        let handle = std::thread::spawn(move || {
            let _ = run_slave_conn(
                MockConfig {
                    request_mode: true,
                    ..Default::default()
                },
                slave,
            );
        });
        let wire = EngineClient::from_stream(master, ClientConfig::default()).unwrap();
        let plan =
            keel_engine::select_plan(wire.offer(), SchedulerOwner::Request, RestartMode::Disabled)
                .unwrap();
        let session =
            EngineSession::bind(wire, plan, &fabric, &layouts, None, &KvPoolSpec::default())
                .unwrap();
        let target = ReplicaTarget {
            role: ReplicaRole::Prefill,
            tier: None,
            ep_name: "p",
        };
        let result = target.assemble(
            session,
            &fabric,
            &layouts,
            DefaultPolicy::default(),
            ReplicaConfig::default(),
            ReplicaBuilder::build,
        );
        assert!(matches!(result, Err(ReplicaError::Invalid(_))));
        handle.join().unwrap();
    }
}
