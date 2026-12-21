//! Model deployment settings for embedded and standalone prompt workers.
use super::{Deployment, StandaloneConfig};
use crate::config::{AssignedPreprocessExtra, MasterConfig};
use keel_engine::Domain;
use keel_media::{FetchOptions, Limits};
use keel_preprocess::PreprocessConfig;
pub(super) use keel_preprocess::worker::WorkerHost;
use keel_preprocess::worker::{Worker, WorkerOptions};
use std::{sync::Arc, time::Duration};

pub(super) struct WorkerPlan<'a> {
    pub ep: &'a str,
    pub constraint_pool: Option<&'a keel_preprocess::PoolConfig>,
    pub stash_bytes: u64,
    pub chunk_bytes: u64,
    pub threads: usize,
    pub extra: AssignedPreprocessExtra,
}

impl<'a> WorkerPlan<'a> {
    pub fn cli<D: Deployment>(cfg: &'a StandaloneConfig<D>) -> Self {
        Self {
            ep: &cfg.preprocess_ep,
            constraint_pool: cfg.constraint_pool.as_ref(),
            stash_bytes: cfg.stash_bytes,
            chunk_bytes: cfg.chunk_cache_bytes,
            threads: cfg.worker_threads,
            extra: AssignedPreprocessExtra {
                requires_pool: false,
                admission: cfg.admission.clone(),
                chunk_cache: cfg.chunk_cache,
                chunk_fetch_timeout_ms: cfg.chunk_fetch_timeout_ms,
                media_fetch_timeout_ms: cfg.media_fetch_timeout_ms,
                media_url_text_fallback: cfg.media_url_text_fallback,
                media_max_images: cfg.media_max_images,
                media_max_bytes: cfg.media_max_bytes,
            },
        }
    }

    pub fn embedded<D: Deployment>(cfg: &'a MasterConfig<D>) -> Self {
        let g = &cfg.gateway;
        Self {
            ep: &g.preprocess_ep,
            constraint_pool: cfg.constraint_pool.as_ref(),
            stash_bytes: g.stash_bytes.as_u64(),
            chunk_bytes: g.chunk_cache_bytes.as_u64(),
            threads: cfg.cluster.worker_threads,
            extra: g.into(),
        }
    }

    pub fn assigned<D: Deployment>(
        spec: &'a keel_router::AssignedPreprocessSpec,
        model: &crate::config::AssignedModelConfig<D>,
        threads: usize,
        constraint_pool: Option<&'a keel_preprocess::PoolConfig>,
    ) -> Result<Self, String> {
        let extra: AssignedPreprocessExtra = if spec.extra_config_json.trim().is_empty() {
            AssignedPreprocessExtra {
                chunk_fetch_timeout_ms: model.chunk_fetch_timeout_ms,
                media_fetch_timeout_ms: model.media_fetch_timeout_ms,
                media_url_text_fallback: model.media_url_text_fallback,
                media_max_images: model.media_max_images,
                media_max_bytes: model.media_max_bytes,
                ..Default::default()
            }
        } else {
            serde_json::from_str(&spec.extra_config_json)
                .map_err(|e| format!("parse preprocess extra_config_json: {e}"))?
        };
        if extra.requires_pool && constraint_pool.is_none() {
            return Err(
                "preprocessing assignment requires local [constraint_pool] in node.toml".into(),
            );
        }
        Ok(Self {
            ep: &spec.ep_name,
            threads,
            stash_bytes: spec.stash_bytes,
            chunk_bytes: spec.chunk_cache_bytes,
            constraint_pool,
            extra,
        })
    }

    pub fn build<D: Deployment>(
        self,
        model: &Arc<D::Model>,
        domain: Domain,
        host: WorkerHost<'_>,
    ) -> Result<Worker<D::Model>, String> {
        self.build_controlled::<D>(model, domain, host, None)
    }
    pub fn build_controlled<D: Deployment>(
        self,
        model: &Arc<D::Model>,
        domain: Domain,
        host: WorkerHost<'_>,
        live: Option<&keel_gateway::admission::LiveAdmission>,
    ) -> Result<Worker<D::Model>, String> {
        let mut cfg = input_config::<D>(model, &self.extra)?;
        cfg.constraint_pool = self.constraint_pool.cloned();
        WorkerOptions {
            admission: self.extra.admission,
            ep: self.ep,
            threads: self.threads,
            stash_bytes: self.stash_bytes,
            chunk_bytes: self.chunk_bytes,
            chunk_fetch_timeout: Duration::from_millis(self.extra.chunk_fetch_timeout_ms),
            sync: self.extra.chunk_cache.sync,
            config: cfg,
        }
        .build_with_admission(
            model,
            domain,
            host,
            |store| self.extra.chunk_cache.configure(store),
            live,
        )
    }
}
pub(super) fn input_config<D: Deployment>(
    model: &D::Model,
    extra: &AssignedPreprocessExtra,
) -> Result<PreprocessConfig, String> {
    let mut media_limits = Limits::default();
    if let Some(n) = extra.media_max_images {
        media_limits.max_images = n;
    }
    if let Some(n) = extra.media_max_bytes {
        media_limits.max_image_bytes = n;
    }
    let mut cfg = PreprocessConfig {
        media_fetch_timeout: Duration::from_millis(extra.media_fetch_timeout_ms),
        media_url_text_fallback: extra.media_url_text_fallback,
        fetch_options: FetchOptions {
            max_images: media_limits.max_images,
            ..Default::default()
        },
        media_limits,
        ..Default::default()
    };

    D::preprocess(model, &mut cfg)?;
    Ok(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{AssignedModelConfig, GatewayConfig, NodeConfig};
    use crate::serving::{ServeMode, tests::Fixture};

    const POOL: &str = r#"
        [constraint_pool]
        command = ["/opt/local/compiler", "--model", "/opt/model with spaces", "--ready"]
        workers = 3
    "#;

    #[test]
    fn direct_launch_preserves_pool_options_and_resolves_remote_only_topology() {
        use crate::serving::cli::{parse_all_in_one_subcmd, parse_master_subcmd};
        use std::io::Write;
        let path = std::env::temp_dir().join(format!("keel-compiler-{}.toml", std::process::id()));
        let mut file = std::fs::File::create_new(&path).unwrap();
        file.write_all(POOL.as_bytes()).unwrap();
        let direct = parse_all_in_one_subcmd::<Fixture>(vec![
            "--constraint-pool-config".into(),
            path.display().to_string(),
        ])
        .unwrap()
        .unwrap();
        assert_eq!(direct.constraint_pool.unwrap().workers, 3);
        std::fs::write(&path, "[cluster]\nrequire_compiled_constraints=true").unwrap();
        let master = parse_master_subcmd::<Fixture>(vec![
            "--config".into(),
            path.display().to_string(),
            "--no-gateway".into(),
        ])
        .unwrap()
        .unwrap();
        std::fs::remove_file(path).unwrap();
        assert!(!master.gateway.enabled);
        assert!(master.requires_compiled_constraints());
        assert!(master.constraint_pool.is_none());
    }

    #[test]
    fn remote_only_master_reports_and_preserves_strict_admission() {
        use crate::serving::Serving;
        let mut cfg = MasterConfig::<Fixture>::from_toml_str(
            r#"
            [cluster]
            link_listen = "tcp:127.0.0.1:0"
            admin_bind = "127.0.0.1:0"
            require_compiled_constraints = true
            [gateway]
            enabled = false
            "#,
        )
        .unwrap();
        cfg.affinity.mode = keel_runtime::affinity::AffinityMode::Off;
        let handle = Serving::master(cfg).start().unwrap();
        let admin = handle.endpoints().admin.unwrap();
        let client = keel_gateway::AdminHttpClient::new(format!("http://{admin}"));
        let path = "/admin/v1/runtime";
        let patch = r#"{"expected_revision":0,"changes":{"cluster":{"require_compiled_constraints":false}}}"#;
        let (status, _) = client.request("PATCH", path, Some(patch)).unwrap();
        assert_eq!(status, 400);
        let (status, body) = client.request("GET", path, None).unwrap();
        assert_eq!(status, 200);
        let data: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(data["revision"], 0);
        assert_eq!(data["scope"]["requires_compiled_constraints"], true);
        assert_eq!(data["scope"]["embedded_compiler_workers"], 0);
        handle.shutdown().unwrap();
    }

    #[test]
    fn local_pool_commands_are_validated_at_startup() {
        for invalid in [
            "command=[]",
            "command=['/opt/compiler','--ready']\nworkers=0",
            "command=['/opt/compiler','--ready']\nworker=2",
            "command=['/opt/compiler','--ready']\ncache_bytes=0",
            "command=['/opt/compiler','--ready']\nstartup_ms=0",
            "command=['/opt/compiler','--ready']\ntimeout_ms=0",
            "command=['/opt/compiler','--ready']\nretention_ms=0",
        ] {
            let config = format!("[constraint_pool]\n{invalid}");
            assert!(NodeConfig::<Fixture>::from_toml_str(&config).is_err());
            assert!(GatewayConfig::<Fixture>::from_toml_str(&config).is_err());
            assert!(MasterConfig::<Fixture>::from_toml_str(&config).is_err());
        }
        assert!(
            MasterConfig::<Fixture>::from_toml_str("[cluster]\nrequire_compiled_constraints=true")
                .is_err()
        );
        assert!(
            GatewayConfig::<Fixture>::from_toml_str(&format!(
                "{POOL}\n[gateway]\nwith_preprocess=false"
            ))
            .is_err()
        );
    }

    #[test]
    fn url_text_fallback_reaches_local_and_assigned_workers() {
        let master =
            MasterConfig::<Fixture>::from_toml_str("[gateway]\nmedia_url_text_fallback = true")
                .unwrap();
        let cli = crate::serving::cli::parse_all_in_one_subcmd::<Fixture>(vec![
            "--media-url-text-fallback".into(),
        ])
        .unwrap()
        .unwrap();
        let embedded = WorkerPlan::embedded(&master);
        let spec = keel_router::AssignedPreprocessSpec {
            ep_name: "test".into(),
            stash_bytes: 0,
            chunk_cache_bytes: 0,
            extra_config_json: serde_json::to_string(&embedded.extra).unwrap(),
        };
        let assigned =
            WorkerPlan::assigned(&spec, &AssignedModelConfig::<Fixture>::default(), 1, None)
                .unwrap();
        let model = Fixture::load(std::path::Path::new("."), "test", &Default::default()).unwrap();
        for plan in [embedded, WorkerPlan::cli(&cli), assigned] {
            assert!(
                input_config::<Fixture>(&model, &plan.extra)
                    .unwrap()
                    .media_url_text_fallback
            );
        }
    }

    #[test]
    fn local_preprocessing_plans_preserve_argv_and_explicit_limits() {
        let master = MasterConfig::<Fixture>::from_toml_str(POOL).unwrap();
        let gateway = GatewayConfig::<Fixture>::from_toml_str(POOL).unwrap();
        let cli = StandaloneConfig::<Fixture> {
            constraint_pool: gateway.constraint_pool,
            ..Default::default()
        };
        cli.validate().unwrap();
        assert!(master.requires_compiled_constraints());
        for plan in [WorkerPlan::embedded(&master), WorkerPlan::cli(&cli)] {
            let config = plan.constraint_pool.unwrap();
            assert_eq!(config.command[2], "/opt/model with spaces");
            assert_eq!(config.workers, 3);
        }
        let mut disabled = cli.clone();
        disabled.mode = ServeMode::Node;
        assert!(disabled.validate().is_err());
        disabled.with_preprocess = true;
        disabled.validate().unwrap();
        disabled.mode = ServeMode::Router;
        assert!(disabled.validate().is_err());
        disabled.constraint_pool = None;
        disabled.require_compiled_constraints = true;
        disabled.validate().unwrap();
    }

    #[test]
    fn assigned_workers_can_only_use_the_local_command() {
        let node = NodeConfig::<Fixture>::from_toml_str(POOL).unwrap();
        let mut spec = keel_router::AssignedPreprocessSpec {
            ep_name: "test".to_string(),
            stash_bytes: 0,
            chunk_cache_bytes: 0,
            extra_config_json: r#"{"requires_pool":true,"constraint_pool":{"command":["remote"]}}"#
                .into(),
        };
        let model = AssignedModelConfig::<Fixture>::default();
        assert!(WorkerPlan::assigned(&spec, &model, 1, None).is_err());
        let plan = WorkerPlan::assigned(&spec, &model, 1, node.constraint_pool.as_ref()).unwrap();
        assert_eq!(
            plan.constraint_pool.unwrap().command[0],
            "/opt/local/compiler"
        );
        spec.extra_config_json.clear();
        assert!(
            WorkerPlan::assigned(&spec, &model, 1, None)
                .unwrap()
                .constraint_pool
                .is_none()
        );
        assert_eq!(
            WorkerPlan::assigned(&spec, &model, 1, node.constraint_pool.as_ref())
                .unwrap()
                .constraint_pool,
            node.constraint_pool.as_ref()
        );
    }
}
