//! Bundled model replica composition.
//!
//! Centralizes which [`keel_engine::ReplicaComponent`]s a model replica installs,
//! their configuration bounds, and their registration order:
//!
//! 1. [`EngramComponent`] (when `engram_uds` is configured)
//! 2. [`MediaComponent`] (when `enable_vision` is true)

use std::io;
use std::path::PathBuf;

use keel_engine::{MediaComponent, Replica, ReplicaBuilder, ReplicaError};
use thiserror::Error;

use super::engram::{EngramComponent, EngramHostClient, EngramRowFormat};

/// Minimum staging buffer size for host Engram lookups.
pub const MIN_ENGRAM_STAGING_BYTES: usize = 1 << 20;

/// Minimum staging buffer size for vision pixel prefetch.
pub const MIN_MEDIA_BUFFER_BYTES: usize = 65536;

/// Component configuration for a model [`Replica`].
#[derive(Debug, Clone)]
pub struct DeepSeekV41EngineSpec {
    /// UDS socket of the node-wide `keel-engram-host` server, if Engram is enabled.
    pub engram_uds: Option<PathBuf>,
    /// Row storage format negotiated with `keel-engram-host` and the slave.
    pub engram_format: EngramRowFormat,
    /// Total staging ring size for Engram lookups (clamped to [`MIN_ENGRAM_STAGING_BYTES`]).
    pub engram_staging_bytes: usize,
    /// Whether the replica runs the vision encoder and needs a media pixel staging ring.
    pub enable_vision: bool,
    /// Staging ring size for preprocessed RGB8 pixels (clamped to [`MIN_MEDIA_BUFFER_BYTES`]).
    pub media_buffer_bytes: usize,
}

impl Default for DeepSeekV41EngineSpec {
    fn default() -> Self {
        Self {
            engram_uds: None,
            engram_format: EngramRowFormat::PackedFp8E8m0,
            engram_staging_bytes: 16 << 20,
            enable_vision: false,
            media_buffer_bytes: 16 << 20,
        }
    }
}

#[derive(Debug, Error)]
pub enum DeepSeekV41ComposeError {
    #[error("connect engram host: {0}")]
    EngramConnect(#[from] io::Error),
    #[error("build replica: {0}")]
    Replica(#[from] ReplicaError),
}

/// Installs the model components specified by `spec` onto `builder` in canonical
/// order (`engram`, then `media`) and builds the [`Replica`].
pub fn compose_deepseek_v41_replica(
    builder: ReplicaBuilder,
    spec: &DeepSeekV41EngineSpec,
) -> Result<Replica, DeepSeekV41ComposeError> {
    let client = spec
        .engram_uds
        .as_ref()
        .map(EngramHostClient::connect)
        .transpose()?;
    Ok(Components::new(spec, client).build(builder)?)
}

pub struct Components {
    engram: Option<EngramComponent>,
    vision: Option<MediaComponent>,
}

impl Components {
    pub fn new(spec: &DeepSeekV41EngineSpec, client: Option<EngramHostClient>) -> Self {
        Self {
            engram: client.map(|c| {
                EngramComponent::new(
                    c,
                    spec.engram_format,
                    spec.engram_staging_bytes.max(MIN_ENGRAM_STAGING_BYTES),
                )
            }),
            vision: spec
                .enable_vision
                .then(|| MediaComponent::new(spec.media_buffer_bytes.max(MIN_MEDIA_BUFFER_BYTES))),
        }
    }
    pub fn bind(&mut self, driver: &mut keel_engine::SessionDriver) -> Result<(), ReplicaError> {
        use keel_engine::ReplicaComponent;
        if let Some(c) = &mut self.engram {
            c.attach(driver)?;
        }
        if let Some(c) = &mut self.vision {
            c.attach(driver)?;
        }
        Ok(())
    }
    pub fn build(self, mut builder: ReplicaBuilder) -> Result<Replica, ReplicaError> {
        if let Some(c) = self.engram {
            builder = builder.component(c);
        }
        if let Some(c) = self.vision {
            builder = builder.component(c);
        }
        let mut replica = builder.build()?;
        if replica.capabilities().engine_name == "vllm-keel-deepseek-v41" {
            replica.set_replay_adapter(super::replay::Replay {
                window: 128,
                late_tail: super::replay::Replay::negotiated_tail(replica.capabilities()),
            })?;
        }
        Ok(replica)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use keel_engine::{
        DefaultPolicy, Domain, KvPool, KvPoolSpec, Layouts, LocalCache, Notice, Output,
        ReplicaConfig, Request,
    };
    use keel_engine_mock::{MockConfig, mock_binary_path};
    use keel_engine_protocol::SamplingParams;
    use keel_render::FinishReason;
    use keel_transport::{Fabric, FabricConfig};
    use parking_lot::Mutex;

    use super::*;
    use crate::deepseek_v41::engram::{
        EngramHasher, EngramHostServer, EngramLayoutConfig, EngramTableStore,
    };

    #[derive(Default)]
    struct TestOutput {
        tokens: Mutex<Vec<u32>>,
    }

    impl Output for TestOutput {
        fn append(&self, _epoch: u32, tokens: &[u32]) -> bool {
            self.tokens.lock().extend_from_slice(tokens);
            true
        }

        fn finish(&self, _epoch: u32, _reason: FinishReason) -> bool {
            true
        }
    }

    fn mock_builder() -> ReplicaBuilder {
        mock_builder_with(Default::default())
    }

    fn mock_builder_with(base: MockConfig) -> ReplicaBuilder {
        let cfg = MockConfig {
            extensions: crate::deepseek_v41::engram::schemas(false),
            page_tokens: 4,
            has_boundary: false,
            has_handoff: false,
            ..base
        };
        let mut client = keel_engine::SessionDriver::step(
            cfg.spawn(mock_binary_path()).expect("spawn mock engine"),
        )
        .unwrap();
        let fabric = Fabric::new(FabricConfig::default()).expect("fabric");
        let cache = Arc::new(LocalCache::new(Domain::of(client.capabilities())));
        let layouts = Arc::new(Layouts::default());
        let kv_pool = KvPool::alloc_and_attach(
            &fabric,
            cache.as_ref(),
            &layouts,
            &mut client,
            &KvPoolSpec::default(),
        )
        .expect("alloc kv pool");
        Replica::builder(
            client,
            kv_pool,
            cache,
            fabric,
            layouts,
            Box::new(DefaultPolicy::default()),
            ReplicaConfig::default(),
        )
    }

    fn start_test_engram(tag: &str) -> (EngramHostServer, PathBuf) {
        let cfg = EngramLayoutConfig {
            layer_ids: vec![1, 3],
            num_embeddings: vec![2048, 2048],
            max_ngram_size: 4,
            n_heads: 2,
            head_dim: 64,
            engram_vocab_size: 200,
            compressed_vocab_size: 128,
            pad_token_id: 0,
            dead_token_ids: Vec::new(),
            token_map: (0..256).map(|i| i % 128).collect(),
            multipliers: Vec::new(),
        };
        let hasher = EngramHasher::from_config(cfg).expect("hasher");
        let store = Arc::new(EngramTableStore::synthetic(hasher, 1));
        let uds = std::env::temp_dir().join(format!(
            "keel-deepseek-v41-compose-{tag}-{}.sock",
            std::process::id()
        ));
        let server = EngramHostServer::start(&uds, store).expect("start engram server");
        (server, uds)
    }

    #[test]
    fn engram_and_vision_resume_after_the_first_sample_on_a_new_replica() {
        use keel_engine::{Admission, CutRequest, SlotRequest};

        let (server, uds) = start_test_engram("resume");
        let expected: Vec<u32> = (11..=22).collect();
        let make = || {
            let builder = mock_builder_with(MockConfig {
                exact_resume: true,
                support_spec: false,
                scripted_tokens: Some(expected.clone()),
                max_queue_depth: 1,
                ..Default::default()
            });
            compose_deepseek_v41_replica(
                builder,
                &DeepSeekV41EngineSpec {
                    engram_uds: Some(uds.clone()),
                    enable_vision: true,
                    engram_staging_bytes: 2 << 20,
                    media_buffer_bytes: 1 << 20,
                    ..Default::default()
                },
            )
            .unwrap()
        };
        let mut src = make();
        let mut dst = make();
        let output = Arc::new(TestOutput::default());
        let req = Request {
            id: 7,
            tokens: vec![1, 2, 3, 4, 5, 6, 7],
            media: Vec::new(),
            sampling: SamplingParams::default(),
            max_new_tokens: expected.len() as u32,
            priority: 0,
            tenant: vec![],
            extra: Vec::new(),
            top_logprobs: None,
            output: output.clone(),
        };
        src.submit(req.clone()).unwrap();
        let limit = Instant::now() + Duration::from_secs(10);
        while output.tokens.lock().is_empty() {
            src.poll();
            assert!(Instant::now() < limit);
            std::thread::yield_now();
        }
        src.begin_freeze(req.id, CutRequest::default()).unwrap();
        while src.poll_frozen().unwrap().is_none() {
            src.poll();
            assert!(Instant::now() < limit);
            std::thread::yield_now();
        }
        let cut = src.export_cut(req.id).unwrap();
        let committed = output.tokens.lock().len();
        assert!((1..expected.len()).contains(&committed));
        dst.import_inactive(
            SlotRequest {
                admission: Admission::local(req),
                owner_epoch: 1,
                output_ack: None,
            },
            &cut.manifest,
            &cut.state_bytes,
        )
        .unwrap();
        dst.poll();
        assert_eq!(*output.tokens.lock(), expected[..committed]);
        src.cancel(7);
        dst.activate_imported(7, 1).unwrap();
        loop {
            src.poll();
            dst.poll();
            if dst
                .take_notices()
                .iter()
                .any(|n| matches!(n, Notice::Finished { id: 7, .. }))
            {
                break;
            }
            assert!(Instant::now() < limit);
            std::thread::yield_now();
        }
        assert_eq!(*output.tokens.lock(), expected);
        src.shutdown(false);
        dst.shutdown(false);
        server.stop();
    }

    #[test]
    fn compose_installs_engram_and_media_according_to_spec() {
        let (server, uds) = start_test_engram("both");

        // Prefill-like: both engram and vision installed.
        let mut both = compose_deepseek_v41_replica(
            mock_builder(),
            &DeepSeekV41EngineSpec {
                engram_uds: Some(uds.clone()),
                enable_vision: true,
                engram_staging_bytes: 2 << 20,
                media_buffer_bytes: 1 << 20,
                ..DeepSeekV41EngineSpec::default()
            },
        )
        .expect("compose both");
        assert!(both.component_mut::<EngramComponent>().is_some());
        both.component_mut::<MediaComponent>()
            .unwrap()
            .enable_token_reuse(5 << 30, 5120 * 2, |p| {
                u64::from(p.grid_h) * (u64::from(p.grid_w) + 1) + 2
            });
        assert_eq!(
            both.registration_capabilities().extensions["vision_cache_tokens"],
            524_288
        );

        // Execute a request end-to-end through the composed replica.
        let out = Arc::new(TestOutput::default());
        both.submit(Request {
            id: 1,
            tokens: vec![1, 2, 3, 4],
            media: Vec::new(),
            sampling: SamplingParams::default(),
            max_new_tokens: 2,
            priority: 0,
            tenant: b"t".to_vec(),
            extra: Vec::new(),
            top_logprobs: None,
            output: out.clone(),
        })
        .expect("submit");
        let start = Instant::now();
        loop {
            both.poll();
            if both
                .take_notices()
                .into_iter()
                .any(|n| matches!(n, Notice::Finished { id: 1, .. }))
            {
                break;
            }
            assert!(start.elapsed() < Duration::from_secs(3), "timed out");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(out.tokens.lock().len(), 2);
        both.shutdown(false);

        // Decode-like: engram only, vision off.
        let mut decode_only = compose_deepseek_v41_replica(
            mock_builder(),
            &DeepSeekV41EngineSpec {
                engram_uds: Some(uds),
                enable_vision: false,
                ..DeepSeekV41EngineSpec::default()
            },
        )
        .expect("compose decode only");
        assert!(decode_only.component_mut::<EngramComponent>().is_some());
        assert!(decode_only.component_mut::<MediaComponent>().is_none());
        decode_only.shutdown(false);

        // Plain: neither component.
        let mut plain =
            compose_deepseek_v41_replica(mock_builder(), &DeepSeekV41EngineSpec::default())
                .expect("compose plain");
        assert!(plain.component_mut::<EngramComponent>().is_none());
        assert!(plain.component_mut::<MediaComponent>().is_none());
        plain.shutdown(false);

        server.stop();
    }
}
