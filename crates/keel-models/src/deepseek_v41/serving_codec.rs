//! Bundled model job parameters and cache identities.
use super::{DeepseekV41, tokens::Controls};
use keel_engine::Domain;
use keel_engine_protocol::Coverage;
pub use keel_media::{
    Fit as SerializedFit, Format as SerializedFormat, Transform as SerializedTransform,
    VisionPlan as SerializedVisionPlan,
};
use keel_preprocess::{JobEncoder, JobParameters};
pub use keel_preprocess::{
    generation_to_sampling,
    image::{ImageMetadata as DeepSeekV41MediaMeta, decode_stashed_media},
};
#[cfg(test)]
use keel_protocol::Json;
use keel_protocol::{ApiError, Request};
#[cfg(test)]
use keel_qos::QosPolicy;
pub use keel_render::codec::{
    OutputInit as DeepSeekV41OutputInit, SerializedOutputTool, SerializedPublishMode,
    SerializedResponseFormat, SerializedToolChoice, SerializedToolIdentity, SerializedToolType,
};
use keel_render::{Constraint, Generation, OutputParser, OutputSpec, Prepared};
use serde::{Deserialize, Serialize};

pub type DeepSeekV41PreprocessHandler = keel_preprocess::ModelPreprocessor<DeepseekV41>;

impl keel_render::codec::ParserFactory for Controls {
    fn parser(self, spec: &OutputSpec) -> Box<dyn OutputParser> {
        super::output_parser(self, spec)
    }
}

/// KV cache kind name for MLA compressed latent pages.
pub const MLA_LATENT_KIND_NAME: &str = "mla_latent";

/// KV cache kind name for DSA sparse-attention index key pages.
pub const INDEX_K_KIND_NAME: &str = "index_k";

/// KV cache kind name for sliding-window attention handoff state.
pub const SWA_STATE_KIND_NAME: &str = "swa_state";

/// Constructs the model cache domain covering both `EveryPage` KV kinds.
pub fn deepseek_v41_cache_domain(cache_compat: u128, page_tokens: u32) -> Domain {
    Domain {
        cache_compat,
        page_tokens,
        kinds: vec![
            (MLA_LATENT_KIND_NAME.to_owned(), Coverage::EveryPage),
            (INDEX_K_KIND_NAME.to_owned(), Coverage::EveryPage),
        ],
    }
}

/// Constructs the full model cache domain aligned with `vllm.keel` capabilities,
/// covering `mla_latent` (`EveryPage`), `index_k` (`EveryPage`), and `swa_state` (`Handoff`).
pub fn deepseek_v41_full_cache_domain(cache_compat: u128, page_tokens: u32) -> Domain {
    Domain {
        cache_compat,
        page_tokens,
        kinds: vec![
            (MLA_LATENT_KIND_NAME.to_owned(), Coverage::EveryPage),
            (INDEX_K_KIND_NAME.to_owned(), Coverage::EveryPage),
            (SWA_STATE_KIND_NAME.to_owned(), Coverage::Handoff),
        ],
    }
}

pub use keel_preprocess::generation::SerializedConstraint;

fn is_false(v: &bool) -> bool {
    !*v
}

/// Extended model generation parameters serialized into `PreprocessedJob.engine_extra`
/// for parameters beyond the wire-common [`keel_engine_protocol::SamplingParams`] fields.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DeepSeekV41EngineExtra {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_budget: Option<u32>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub starts_in_reasoning: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_end_token_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub banned_tokens: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constraint: Option<SerializedConstraint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control_gate: Option<keel_engine_protocol::StdControlGate>,
}

pub(super) fn reasoning_digest() -> &'static str {
    static DIGEST: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
        keel_engine_protocol::sha256_hex(
            b"vendor.deepseek_v41.reasoning:generation:<III:starts,end,budget",
        )
    });
    &DIGEST
}

impl DeepSeekV41EngineExtra {
    pub fn from_generation(generation: &Generation) -> Self {
        let constraint = generation
            .constraint
            .as_ref()
            .map(SerializedConstraint::from);
        Self {
            min_p: generation.min_p,
            thinking_budget: generation.thinking_budget,
            starts_in_reasoning: false,
            thinking_end_token_id: None,
            banned_tokens: generation.banned_tokens.to_vec(),
            constraint,
            control_gate: generation
                .control_gate
                .as_ref()
                .map(keel_preprocess::generation::control_gate),
        }
    }

    pub fn from_prepared(
        generation: &Generation,
        output: &OutputSpec,
        controls: &Controls,
    ) -> Self {
        let mut extra = Self::from_generation(generation);
        let track_thinking = output.starts_in_reasoning;
        if track_thinking || generation.thinking_budget.is_some() {
            extra.starts_in_reasoning = track_thinking;
            extra.thinking_end_token_id = Some(controls.thinking_end);
        }
        extra
    }

    pub fn is_empty(&self) -> bool {
        self.min_p.is_none()
            && self.thinking_budget.is_none()
            && !self.starts_in_reasoning
            && self.thinking_end_token_id.is_none()
            && self.banned_tokens.is_empty()
            && self.constraint.is_none()
            && self.control_gate.is_none()
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        let activation = Self::activation(self.starts_in_reasoning);
        let mut options = keel_preprocess::generation::standard_options(
            self.min_p,
            self.banned_tokens.clone(),
            None,
            activation,
            self.control_gate.clone(),
        );
        Self::add_reasoning(
            &mut options,
            self.starts_in_reasoning,
            self.thinking_budget,
            self.thinking_end_token_id,
        )?;
        keel_preprocess::generation::encode_options(
            &options,
            self.constraint
                .as_ref()
                .map(|c| c.as_standard_ref(activation)),
        )
    }

    fn activation(starts_in_reasoning: bool) -> keel_engine_protocol::ConstraintActivation {
        use keel_engine_protocol::ConstraintActivation;
        if starts_in_reasoning {
            ConstraintActivation::AfterReasoning
        } else {
            ConstraintActivation::Immediate
        }
    }

    fn add_reasoning(
        options: &mut keel_engine_protocol::generation::GenerationOptions,
        starts_in_reasoning: bool,
        thinking_budget: Option<u32>,
        thinking_end_token_id: Option<u32>,
    ) -> Result<(), String> {
        if thinking_budget == Some(u32::MAX) {
            return Err("reasoning budget collides with the unbounded sentinel".into());
        }
        if starts_in_reasoning || thinking_budget.is_some() {
            let end = thinking_end_token_id.ok_or("missing reasoning end token")?;
            let payload = [
                starts_in_reasoning as u32,
                end,
                thinking_budget.unwrap_or(u32::MAX),
            ]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
            options.vendor.push((
                "vendor.deepseek_v41".into(),
                "reasoning".into(),
                reasoning_digest().to_owned(),
                payload,
            ));
        } else if thinking_end_token_id.is_some() {
            return Err("unused reasoning end token".into());
        }
        Ok(())
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        use keel_engine_protocol::*;
        let options = generation::GenerationOptions::decode(bytes)?;
        // The portable codec validates standard controls. This projection
        // can only represent the banned IDs of a token filter.
        if options
            .filter
            .as_ref()
            .is_some_and(|filter| !filter.logit_biases.is_empty())
        {
            return Err("DEEPSEEK_V41 engine extra cannot represent logit biases".into());
        }
        let activation = options.constraint.as_ref().map(|c| c.activation);
        let mut value = Self {
            min_p: options.min_p.map(|x| x.min_p),
            banned_tokens: options.filter.map(|x| x.banned_ids).unwrap_or_default(),
            control_gate: options.control_gate,
            constraint: options
                .constraint
                .map(SerializedConstraint::try_from)
                .transpose()?,
            ..Self::default()
        };
        for (ns, name, digest, data) in options.vendor {
            if ns != "vendor.deepseek_v41"
                || name != "reasoning"
                || digest != reasoning_digest()
                || data.len() != 12
                || value.thinking_end_token_id.is_some()
            {
                return Err("invalid reasoning record".into());
            }
            let word = |i: usize| u32::from_le_bytes(data[i..i + 4].try_into().unwrap());
            value.starts_in_reasoning = match word(0) {
                0 => false,
                1 => true,
                _ => return Err("invalid reasoning flag".into()),
            };
            value.thinking_end_token_id = Some(word(4));
            value.thinking_budget = (word(8) != u32::MAX).then(|| word(8));
        }
        if activation.is_some_and(|mode| {
            mode != ConstraintActivation::Triggered
                && (mode == ConstraintActivation::AfterReasoning) != value.starts_in_reasoning
        }) {
            return Err("constraint activation disagrees with reasoning state".into());
        }
        if value.thinking_end_token_id.is_some()
            && !value.starts_in_reasoning
            && value.thinking_budget.is_none()
        {
            return Err("unused reasoning end token".into());
        }
        Ok(value)
    }

    pub fn into_constraint(&self) -> Result<Option<Constraint>, String> {
        self.constraint
            .as_ref()
            .map(Constraint::try_from)
            .transpose()
    }
}

impl JobEncoder for DeepseekV41 {
    fn tokenizer_id(&self) -> Option<String> {
        Some(self.tokenizer_id.clone())
    }
    fn billing_identity(&self, request: &Request) -> keel_router::BillingIdentity {
        super::billing::identity(request)
    }

    fn prepare_usage(
        &self,
        job: &keel_router::PreprocessedJob,
        hint: &[u8],
    ) -> Option<(keel_router::PageKey, Vec<keel_router::PageKey>)> {
        super::billing::prepare_keys(job, hint)
    }

    fn context_limit(&self) -> u32 {
        self.context_length()
    }
    fn job_parameters(
        &self,
        request: &Request,
        prepared: &mut Prepared,
        input_tokens: u32,
        max_context: u32,
        extra_stop_ids: &[u32],
    ) -> Result<JobParameters, ApiError> {
        let max_new_tokens = crate::custom::generation::output_budget(
            prepared.generation.max_tokens,
            input_tokens,
            max_context,
        )?;
        if let Some(budget) = prepared.generation.thinking_budget {
            prepared.generation.thinking_budget =
                (max_new_tokens > 1).then(|| budget.min(max_new_tokens - 1));
        }

        let starts = prepared.output.starts_in_reasoning;
        let budget = prepared.generation.thinking_budget;
        let controls = self.controls();
        keel_preprocess::generation::job_with_generation(
            request,
            prepared,
            max_new_tokens,
            controls.eos,
            extra_stop_ids,
            DeepSeekV41EngineExtra::activation(starts),
            |options| {
                DeepSeekV41EngineExtra::add_reasoning(
                    options,
                    starts,
                    budget,
                    (starts || budget.is_some()).then_some(controls.thinking_end),
                )
            },
        )
    }
}
#[cfg(test)]
mod tests {

    use bytes::Bytes;
    use keel_gateway::{
        DecodeMediaReq, MediaStash, PreprocessHandler, PreprocessInput, PreprocessOutcome,
        preprocess::PreprocessStep,
    };
    use keel_media::{Detail, FetchOptions, Fetcher, Format, MediaId, MediaItem, Remote};
    use keel_multithread::{Budget, Group, Pool};
    use keel_preprocess::image::decode_item;
    use keel_protocol::ToolType;
    use keel_render::{Model as _, PublishMode, ResponseFormatSpec, ToolChoiceSpec};
    use keel_router::{BillSalt, ReqId};
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::{sync::Arc, time::Duration};

    use keel_engine_protocol::{
        Capabilities, ExecMode, KindId, KvKindSpec, KvLayout, KvRankSpec, PROTOCOL_VERSION,
        PartSpec,
    };
    use keel_media::Planner as _;
    use keel_multithread::{LaneConfig, PoolConfig};
    use keel_protocol::{Surface, convert};
    use keel_render::OutputSpec;
    use keel_router::wire::{PreprocessLoadReport, ReplicaLoadReport};
    use keel_router::{
        CacheDomain, CachePolicy, CachePoolView, DecodeDecision, DecodeJobView, DecodePolicy,
        DecodeTierView, HandoffLocation, IngressReturn, NodeId, PoolId, PoolOccupancy,
        PrefillPolicy, PrefillRequestDirective, PrefillSchedView, PrefixQueryResult,
        PreprocessClusterView, PreprocessDecision, PreprocessHint, PreprocessPolicy,
        PreprocessWorkerState, QueuedPrefillView, RegionId, ReplicaId, ReplicaRole, ReplicaState,
        SlotLocation, SlotRef, TierId,
    };
    use serde_json::json;

    use super::*;
    use crate::deepseek_v41::{DeepseekV41Planner, Policy, VisionConfig, tokens};

    // --- Pure-Rust tiny PNG encoder for in-memory media tests ---

    fn crc32(bytes: &[u8]) -> u32 {
        let mut crc = 0xffff_ffffu32;
        for &b in bytes {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xedb8_8320 & mask);
            }
        }
        !crc
    }

    fn adler32(bytes: &[u8]) -> u32 {
        const MOD: u32 = 65521;
        let mut s1 = 1u32;
        let mut s2 = 0u32;
        for &b in bytes {
            s1 = (s1 + u32::from(b)) % MOD;
            s2 = (s2 + s1) % MOD;
        }
        (s2 << 16) | s1
    }

    fn push_png_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(&chunk_type);
        out.extend_from_slice(data);
        let crc = crc32(&out[start..]);
        out.extend_from_slice(&crc.to_be_bytes());
    }

    fn tiny_png_rgb(width: u32, height: u32, rgb: [u8; 3]) -> Vec<u8> {
        let mut png = vec![137, 80, 78, 71, 13, 10, 26, 10];
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        push_png_chunk(&mut png, *b"IHDR", &ihdr);

        let mut row = Vec::with_capacity(1 + (width as usize) * 3);
        row.push(0); // filter: None
        for _ in 0..width {
            row.extend_from_slice(&rgb);
        }
        let mut raw = Vec::with_capacity(row.len() * (height as usize));
        for _ in 0..height {
            raw.extend_from_slice(&row);
        }
        let len = u16::try_from(raw.len()).expect("tiny PNG fits in single deflate block");
        let mut zlib = Vec::with_capacity(2 + 5 + raw.len() + 4);
        zlib.extend_from_slice(&[0x78, 0x01, 0x01]);
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(&raw);
        zlib.extend_from_slice(&adler32(&raw).to_be_bytes());
        push_png_chunk(&mut png, *b"IDAT", &zlib);
        push_png_chunk(&mut png, *b"IEND", &[]);
        png
    }

    fn base64_encode(input: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
        for chunk in input.chunks(3) {
            let b0 = chunk[0];
            let b1 = *chunk.get(1).unwrap_or(&0);
            let b2 = *chunk.get(2).unwrap_or(&0);
            out.push(TABLE[(b0 >> 2) as usize] as char);
            out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
            if chunk.len() > 1 {
                out.push(TABLE[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char);
            } else {
                out.push('=');
            }
            if chunk.len() > 2 {
                out.push(TABLE[(b2 & 0x3f) as usize] as char);
            } else {
                out.push('=');
            }
        }
        out
    }

    fn write_synthetic_checkpoint() -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let dir = std::env::temp_dir().join(format!(
            "keel-deepseek-v41-serving-codec-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();

        let specials = [
            tokens::BOS,
            tokens::EOS,
            tokens::THINK,
            tokens::END_THINK,
            tokens::DSML,
            tokens::IMAGE,
            tokens::SYSTEM,
            tokens::USER,
            tokens::ASSISTANT,
            tokens::REMINDER,
            "<｜action｜>",
            "<｜query｜>",
            "<｜authority｜>",
            "<｜domain｜>",
            "<｜title｜>",
            "<｜read_url｜>",
        ];
        let tokenizer_json = keel_tokenize::mock_tokenizer(&specials);
        let config_json = json!({
            "model_type": "deepseek_v41",
            "bos_token_id": 256,
            "eos_token_id": 257,
            "image_token_id": 261,
            "text_config": {
                "max_position_embeddings": 8192,
                "vocab_size": 256 + specials.len()
            },
            "vision_config": {
                "patch_size": 14,
                "downsample_ratio": 2,
                "max_image_tokens": 64,
                "min_pixels": 784,
                "max_wh_ratio": 4.0
            }
        });

        fs::write(
            dir.join("config.json"),
            serde_json::to_vec(&config_json).unwrap(),
        )
        .unwrap();
        fs::write(
            dir.join("tokenizer.json"),
            serde_json::to_vec(&tokenizer_json).unwrap(),
        )
        .unwrap();
        dir
    }

    fn sample_caps(model_id: &str, max_seqs: u32) -> Capabilities {
        let make_kind = |id: u16, name: &str| KvKindSpec {
            schema: Default::default(),
            id: KindId(id),
            name: name.to_owned(),
            coverage: Coverage::EveryPage,
            ranks: vec![KvRankSpec {
                rank: 0,
                gpu_uuid: None,
                gpu_ordinal: Some(0),
                numa: Some(0),
                slot_bytes: 4096,
                parts: vec![PartSpec {
                    offset: 0,
                    len: 4096,
                }],
                layout: KvLayout::SlotMajor,
                part_ids: vec![],
                dtype: "u8".into(),
                packing: "plain".into(),
            }],
        };
        Capabilities {
            scheduling: Default::default(),
            replay: None,
            protocol_version: PROTOCOL_VERSION,
            engine_name: "deepseek-v41-mock".into(),
            build_id: "test".into(),
            model_id: model_id.into(),
            cache_compat: format!("{:032x}", 0x41u128),
            page_tokens: 64,
            vocab_size: 129280,
            max_seqs,
            max_batch_tokens: 4096,
            max_queue_depth: 4,
            modes: vec![ExecMode::Prefill, ExecMode::Decode],
            features: Vec::new(),
            kv_kinds: vec![
                make_kind(0, MLA_LATENT_KIND_NAME),
                make_kind(1, INDEX_K_KIND_NAME),
            ],
            buckets: Vec::new(),
            extensions: serde_json::Value::Null,
        }
    }

    struct TestReplicaLoad {
        max_seqs: u32,
        active_seqs: u32,
        queued_tokens: u64,
        free_kv_slots: u32,
    }

    fn make_replica(
        id: u32,
        node_id: u32,
        role: ReplicaRole,
        tier: Option<&str>,
        model_id: &str,
        load: TestReplicaLoad,
    ) -> ReplicaState {
        let caps = sample_caps(model_id, load.max_seqs);
        let domain = CacheDomain::from_capabilities(&caps);
        ReplicaState {
            parallelism: Default::default(),
            registration: None,
            device: None,
            role_generation: 0,
            pending_role: None,
            id: ReplicaId(id),
            node_id: NodeId(node_id),
            proc_name: format!("node-{node_id}"),
            ep_name: format!("rep-{id}"),
            role,
            tier: tier.map(TierId::new),
            domain,
            capabilities: caps,
            workspace_pool: PoolId(id),
            workspace_regions: vec![RegionId(id * 2), RegionId(id * 2 + 1)],
            load: ReplicaLoadReport {
                replica_id: ReplicaId(id),
                active_seqs: load.active_seqs,
                queued_tokens: load.queued_tokens,
                active_kv_tokens: 0,
                free_kv_slots: load.free_kv_slots,
                tpot_us: 1000,
                healthy: true,
                draining: false,
                sched: Default::default(),
                ..Default::default()
            },
            reserved_seqs: 0,
            reserved_kv_tokens: 0,
            prefill_work: (load.queued_tokens > 0)
                .then(|| {
                    let n = load.queued_tokens as u32;
                    (
                        keel_router::LeaseId(1),
                        keel_router::cluster::PrefillWork::new(n, n),
                    )
                })
                .into_iter()
                .collect(),
            free_handoff_slots: u32::MAX,
            healthy: true,
            draining: false,
            admin_draining: false,
            replica_epoch: 0,
            health_state: Default::default(),
        }
    }

    #[test]
    fn unconstrained_generation_tracks_reasoning_and_excludes_disabled_controls() {
        let dir = write_synthetic_checkpoint();
        let model = DeepseekV41::load(&dir, Policy::default()).unwrap();
        let _ = fs::remove_dir_all(&dir);
        for (mode, thinking) in [("enabled", true), ("disabled", false)] {
            let body = json!({
                "messages": [{"role":"user","content":"test"}],
                "thinking": {"type":mode}
            });
            let req = convert(Surface::Chat, &serde_json::to_vec(&body).unwrap(), &[])
                .unwrap()
                .request;
            let prepared = model.prepare(&req, &[]).unwrap();
            let controls = model.controls();
            let extra = DeepSeekV41EngineExtra::from_prepared(
                &prepared.generation,
                &prepared.output,
                &controls,
            );
            assert_eq!(extra.starts_in_reasoning, thinking);
            assert_eq!(
                extra.thinking_end_token_id,
                thinking.then_some(controls.thinking_end)
            );
            assert!(extra.banned_tokens.contains(&controls.dsml));
            assert_eq!(
                extra.banned_tokens.contains(&controls.thinking_end),
                !thinking
            );
            assert!(!extra.banned_tokens.contains(&controls.eos));
            let gate = extra.control_gate.as_ref().unwrap();
            assert_eq!(gate.initial_state, u8::from(!thinking));
            assert_eq!(gate.state_ban_masks, [0b101, 0b110]);
            assert_eq!(
                gate.token_ids,
                [controls.eos, controls.thinking_end, controls.dsml]
            );
            assert_eq!(gate.transitions.len(), 1);
            assert_eq!(
                DeepSeekV41EngineExtra::from_bytes(&extra.to_bytes().unwrap()).unwrap(),
                extra
            );
        }
    }

    #[test]
    fn tool_constraints_and_gate_round_trip_in_each_activation_mode() {
        use keel_engine_protocol::{ConstraintActivation, generation::GenerationOptions};
        use keel_render::ParsePolicy;
        let dir = write_synthetic_checkpoint();
        let model = DeepseekV41::load(&dir, Policy::default()).unwrap();
        let _ = fs::remove_dir_all(&dir);
        let ids = model.controls();
        let named = json!({"type":"function","function":{"name":"f"}});
        for (thinking, choice, state) in [
            (true, json!("auto"), 0),
            (false, json!("auto"), 1),
            (true, json!("required"), 0),
            (false, json!("required"), 2),
            (true, named.clone(), 0),
            (false, named, 2),
        ] {
            let forced = choice != "auto";
            let body = json!({
                "messages":[{"role":"user","content":"question"}],
                "thinking":{"type":if thinking {"enabled"} else {"disabled"}},
                "tool_choice":choice, "parallel_tool_calls":false,
                "temperature":0.4, "top_p":0.65,
                "tools":[{"type":"function","function":{"name":"f","strict":true,"parameters":{
                    "type":"object","properties":{"n":{"type":"integer"}},"required":["n"]
                }}},{"type":"function","function":{"name":"other"}}],
                "response_format":{"type":"json_object"}
            });
            let req = convert(Surface::Chat, &serde_json::to_vec(&body).unwrap(), &[])
                .unwrap()
                .request;
            let mut prepared = model.prepare(&req, &[]).unwrap();
            let spec = &prepared.output;
            assert_eq!(spec.parse_policy, ParsePolicy::Compat);
            assert_eq!(spec.starts_in_tool_calls, state == 2);
            assert_eq!(spec.starts_in_reasoning, thinking);
            assert_eq!(prepared.generation.top_p, if thinking { 0.95 } else { 1.0 });
            assert_eq!(
                prepared.generation.temperature,
                if thinking { 1.0 } else { 0.4 }
            );
            assert_eq!(
                prepared.prompt.text.ends_with("\n\n<｜DSML｜ calls>\n"),
                state == 2
            );
            let gate = prepared.generation.control_gate.as_ref().unwrap();
            assert_eq!(gate.initial_state, state);
            assert_eq!(
                gate.token_ids,
                [ids.eos, ids.thinking_end, ids.dsml, ids.thinking_start]
            );
            assert_eq!(gate.state_ban_masks, [0b1101, 0b1010, 0]);
            assert_eq!(gate.transitions, [(0, 1, 1), (1, 2, 2)]);
            let extra = DeepSeekV41EngineExtra::from_prepared(&prepared.generation, spec, &ids);
            let bytes = extra.to_bytes().unwrap();
            let decoded = DeepSeekV41EngineExtra::from_bytes(&bytes).unwrap();
            assert_eq!(decoded, extra);
            assert_eq!(
                decoded.into_constraint().unwrap(),
                prepared.generation.constraint
            );
            let wire = GenerationOptions::decode(&bytes)
                .unwrap()
                .constraint
                .unwrap();
            assert_eq!(
                wire.format,
                keel_engine_protocol::ConstraintFormat::Custom {
                    format_id: 1,
                    schema_digest: keel_engine_protocol::sha256(b"vendor.deepseek_v41.tools.v1"),
                    max_bytes: 524288
                }
            );
            assert!(wire.fallback.is_none());
            assert_ne!(wire.digest, [0; 16]);
            let plan: serde_json::Value = serde_json::from_str(&wire.payload).unwrap();
            assert_eq!(plan["parallel"], false);
            assert_eq!(plan["prefilled"], state == 2);
            assert_eq!(
                plan["tools"][0],
                json!({
                    "name": "f", "custom": false, "schema": {
                        "type":"object","properties":{"n":{"type":"integer"}},"required":["n"]
                    }
                })
            );
            if choice.is_string() {
                assert_eq!(
                    plan["tools"][1],
                    json!({"name":"other","custom":false,"schema":null})
                );
            } else {
                assert_eq!(plan["tools"].as_array().unwrap().len(), 1);
            }
            assert_eq!(
                wire.bound_token_id,
                (thinking && forced).then_some(ids.thinking_end)
            );
            if state == 2 {
                assert_eq!(wire.activation, ConstraintActivation::Immediate);
                assert!(wire.trigger_token_ids.is_empty());
            } else {
                assert_eq!(wire.activation, ConstraintActivation::Triggered);
                let trigger = if forced {
                    "\n\n<｜DSML｜"
                } else {
                    "｜DSML｜"
                };
                assert_eq!(
                    wire.trigger_token_ids,
                    model.tokenization().tokenizer().encode(trigger).unwrap()
                );
                assert_eq!(wire.trigger_token_ids.last(), Some(&ids.dsml));
            }
            let job = model
                .job_parameters(&req, &mut prepared, 1, 0, &[])
                .unwrap();
            assert_eq!(job.engine_extra, bytes);
            let policy = Policy {
                official_strict_required_in_thinking: true,
                parse_policy: ParsePolicy::Strict,
                ..Policy::default()
            };
            let strict = model.prepare_with(&policy, &req, &[]);
            if thinking && forced {
                let err = strict.unwrap_err();
                assert_eq!(err.code, "invalid_tool_choice");
                assert_eq!(err.path.as_deref(), Some("tool_choice"));
            } else {
                assert_eq!(strict.unwrap().output.parse_policy, ParsePolicy::Strict);
            }
        }
    }

    #[test]
    fn gate_tracks_the_rendered_boundary_and_native_argument_tokens() {
        let dir = write_synthetic_checkpoint();
        let model = DeepseekV41::load(&dir, Policy::default()).unwrap();
        let _ = fs::remove_dir_all(&dir);
        let ids = model.controls();
        for choice in [
            json!({"type":"function","function":{"name":"missing"}}),
            json!({"type":"allowed_tools","allowed_tools":{"mode":"required",
                "tools":[{"type":"function","function":{"name":"missing"}}]}}),
        ] {
            let body = json!({
                "messages":[{"role":"user","content":"q"}],
                "tools":[{"type":"function","function":{"name":"echo"}}],
                "tool_choice":choice
            });
            let request = convert(Surface::Chat, &serde_json::to_vec(&body).unwrap(), &[])
                .unwrap()
                .request;
            assert_eq!(
                model.prepare(&request, &[]).unwrap_err().code,
                "invalid_tool_choice"
            );
        }
        for (choice, content, reasoning, initial) in [
            ("required", "", "plan", 0),
            ("required", "answer", "plan", 2),
            ("auto", "answer", "plan", 1),
            ("none", "", "plan", 0),
            ("none", "answer", "plan", 1),
        ] {
            let body = json!({
                "messages":[{"role":"user","content":"q"},
                    {"role":"assistant","content":content,"reasoning_content":reasoning}],
                "tools":[{"type":"function","function":{"name":"echo"}}],
                "tool_choice":choice, "thinking_token_budget":100
            });
            let req = convert(Surface::Chat, &serde_json::to_vec(&body).unwrap(), &[])
                .unwrap()
                .request;
            let prepared = model.prepare(&req, &[]).unwrap();
            let generation = &prepared.generation;
            let gate = generation.control_gate.as_ref().unwrap();
            assert_eq!(gate.initial_state, initial);
            assert_eq!(prepared.output.starts_in_tool_calls, initial == 2);
            assert_eq!(
                prepared.prompt.text.ends_with("\n\n<｜DSML｜ calls>\n"),
                initial == 2
            );
            assert_eq!(generation.thinking_budget, (initial == 0).then_some(100));
            let allowed = |state: u8, token: u32| {
                !generation.banned_tokens.contains(&token)
                    && gate
                        .token_ids
                        .iter()
                        .position(|id| *id == token)
                        .is_none_or(|i| gate.state_ban_masks[state as usize] & (1 << i) == 0)
            };
            assert!(
                !allowed(0, ids.eos) && !allowed(0, ids.thinking_start) && !allowed(0, ids.dsml)
            );
            assert!(allowed(0, ids.thinking_end) || initial != 0);
            assert!(
                allowed(1, ids.eos)
                    && !allowed(1, ids.thinking_end)
                    && !allowed(1, ids.thinking_start)
            );
            assert_eq!(allowed(1, ids.dsml), choice != "none");
            if choice == "none" {
                assert!(generation.constraint.is_none());
            } else {
                for token in [ids.dsml, ids.thinking_start, ids.thinking_end, ids.eos] {
                    assert!(allowed(2, token));
                }
            }
        }
    }

    #[test]
    fn retryable_tool_groups_hold_until_validation() {
        use crate::deepseek_v41::serving::DeepSeekV41OutputFactory;
        use keel_node::StreamOutputFactory;

        let dir = write_synthetic_checkpoint();
        let model = Arc::new(DeepseekV41::load(&dir, Policy::default()).unwrap());
        let _ = fs::remove_dir_all(&dir);
        let request = convert(
            Surface::Chat,
            br#"{
            "messages":[{"role":"user","content":"test"}],
            "thinking":{"type":"disabled"},
            "tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]
        }"#,
            &[],
        )
        .unwrap()
        .request;
        let mut spec = model.prepare(&request, &[]).unwrap().output;
        spec.starts_in_reasoning = false;
        let bytes = DeepSeekV41OutputInit::from_prepared(&request, &spec)
            .to_bytes()
            .unwrap();
        let factory = DeepSeekV41OutputFactory::new(model.clone());
        for retryable in [false, true] {
            let mut init = factory
                .build_stream_for_generation(model.id(), &bytes, vec![], retryable)
                .unwrap();
            let mut events = vec![];
            for token in model
                .tokenization()
                .tokenizer()
                .encode("\n\n<｜DSML｜ calls>\n")
                .unwrap()
            {
                init.parser
                    .push(token, init.detokenizer.push(token), &mut events)
                    .unwrap();
            }
            assert_eq!(init.parser.holding(), retryable);
            let mut stream = factory
                .build_stream_for_delivery(model.id(), &bytes, vec![], retryable, true)
                .unwrap();
            let mut deltas = vec![];
            for token in model
                .tokenization()
                .tokenizer()
                .encode("\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n")
                .unwrap()
            {
                stream
                    .parser
                    .push(token, stream.detokenizer.push(token), &mut deltas)
                    .unwrap();
            }
            assert!(
                deltas
                    .iter()
                    .any(|e| matches!(e, keel_render::OutputEvent::ToolCallStart { .. }))
            );
        }
    }

    #[test]
    fn strict_response_string_lengths_survive_decode_handoff() {
        use keel_render::{FinishReason, OutputEvent};
        let dir = write_synthetic_checkpoint();
        let model = DeepseekV41::load(&dir, Policy::default()).unwrap();
        let _ = fs::remove_dir_all(&dir);
        let raw = json!({
            "messages":[{"role":"user","content":"q"}],
            "thinking":{"type":"disabled"},
            "response_format":{"type":"json_schema","json_schema":{
                "name":"answer","strict":true,
                "schema":{"type":"object","required":["name"],"additionalProperties":false,
                    "properties":{"name":{"type":"string","minLength":2,"maxLength":3}}}
            }}
        });
        let req = convert(Surface::Chat, &serde_json::to_vec(&raw).unwrap(), &[])
            .unwrap()
            .request;
        let prepared = model.prepare(&req, &[]).unwrap();
        let Some(Constraint::JsonSchema(plan)) = prepared.generation.constraint else {
            panic!()
        };
        assert_eq!(
            serde_json::to_value(plan).unwrap(),
            json!({
                "type":"object","required":["name"],"additionalProperties":false,
                "properties":{"name":{"type":"string"}}
            })
        );
        let init = DeepSeekV41OutputInit::from_prepared(&req, &prepared.output)
            .to_bytes()
            .unwrap();
        let parser =
            || DeepSeekV41OutputInit::build_output_parser(model.controls(), &init).unwrap();
        let mut p = parser();
        let mut events = Vec::new();
        p.push(0, r#"{"name":"海"#, &mut events).unwrap();
        assert!(p.holding() && events.is_empty());
        let saved = p.export_portable().unwrap();
        for suffix in [r#""}"#, r#"abc"}"#] {
            let mut invalid = p.snapshot();
            invalid.push(0, suffix, &mut events).unwrap();
            assert_eq!(
                invalid
                    .finish(FinishReason::Eos, &mut events)
                    .unwrap_err()
                    .code,
                "response_schema_violation"
            );
            assert!(events.is_empty());
        }
        let mut restored = parser();
        restored.import_portable(&saved).unwrap();
        restored.push(0, r#"\u9c7c"}"#, &mut events).unwrap();
        restored
            .push(model.controls().eos, tokens::EOS, &mut events)
            .unwrap();
        restored.finish(FinishReason::Eos, &mut events).unwrap();
        assert_eq!(
            events,
            [OutputEvent::Content(r#"{"name":"海\u9c7c"}"#.into())]
        );
        assert!(!restored.holding());
        events.clear();
        p.finish(FinishReason::Length, &mut events).unwrap();
        assert_eq!(events, [OutputEvent::Content(r#"{"name":"海"#.into())]);
    }

    #[test]
    fn strict_schema_errors_surface_before_engine_submission() {
        let dir = write_synthetic_checkpoint();
        let model = DeepseekV41::load(&dir, Policy::default()).unwrap();
        let _ = fs::remove_dir_all(&dir);
        for strict in [false, true] {
            let schema =
                json!({"type":"object","properties":{"id":{"type":"string","pattern":"^a"}}});
            let mut request = json!({"messages":[{"role":"user","content":"q"}]});
            request["response_format"] = json!({"type":"json_schema","json_schema":{
                "name":"answer","strict":strict,"schema":schema
            }});
            let prepare = |body: &serde_json::Value| {
                let req = convert(Surface::Chat, &serde_json::to_vec(body).unwrap(), &[])
                    .unwrap()
                    .request;
                model.prepare(&req, &[])
            };
            let prepared = prepare(&request);
            if strict {
                assert_eq!(prepared.unwrap_err().code, "invalid_response_schema");
            } else {
                let Some(Constraint::JsonSchema(summary)) = prepared.unwrap().generation.constraint
                else {
                    panic!()
                };
                assert_eq!(
                    serde_json::to_value(summary).unwrap(),
                    json!({"type":"object","properties":{"id":{"type":"string"}}})
                );
            }
            request["tools"] = json!([{"type":"function","function":{"name":"f","strict":strict,"parameters":schema}}]);
            let prepared = prepare(&request);
            if strict {
                assert_eq!(prepared.unwrap_err().code, "invalid_tool_schema");
            } else {
                let Some(Constraint::Custom { payload, .. }) =
                    prepared.unwrap().generation.constraint
                else {
                    panic!()
                };
                let plan: serde_json::Value = serde_json::from_str(&payload).unwrap();
                assert!(plan["tools"][0]["schema"].is_null());
            }
        }
    }

    #[test]
    fn output_init_round_trip_rebuilds_strict_validator_and_response_format() {
        let raw = json!({
            "messages": [{"role": "user", "content": "find weather"}],
            "thinking": {"type": "enabled"},
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "namespace": "weather",
                        "strict": true,
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "city": {"type": "string"},
                                "days": {"type": "integer", "minimum": 1}
                            },
                            "required": ["city"],
                            "additionalProperties": false
                        }
                    }
                },
                {
                    "type": "custom",
                    "custom": {"name": "raw_shell", "description": "run"}
                }
            ],
            "tool_choice": "required",
            "parallel_tool_calls": false,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "reply",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "properties": {"answer": {"type": "string"}},
                        "required": ["answer"]
                    }
                }
            }
        });
        let req = convert(Surface::Chat, raw.to_string().as_bytes(), &[])
            .unwrap()
            .request;

        let dir = write_synthetic_checkpoint();
        let model = DeepseekV41::load(&dir, Policy::default()).unwrap();
        let _ = fs::remove_dir_all(&dir);

        let mut prepared = model.prepare(&req, &[]).unwrap();
        prepared.output.publish = PublishMode::Atomic;

        let init = DeepSeekV41OutputInit::from_prepared(&req, &prepared.output);
        let bytes = init.to_bytes().unwrap();
        let decoded = DeepSeekV41OutputInit::from_bytes(&bytes).unwrap();
        assert_eq!(decoded, init);

        let rebuilt: OutputSpec = decoded.into_output_spec().unwrap();
        assert_eq!(rebuilt.thinking, prepared.output.thinking);
        assert_eq!(
            rebuilt.starts_in_reasoning,
            prepared.output.starts_in_reasoning
        );
        assert_eq!(rebuilt.tool_choice, ToolChoiceSpec::Required);
        assert!(!rebuilt.parallel_tool_calls);
        assert_eq!(rebuilt.publish, PublishMode::Atomic);
        assert_eq!(rebuilt.response_format, prepared.output.response_format);
        assert_eq!(rebuilt.effective_tools.len(), 2);

        let weather = &rebuilt.effective_tools[0];
        assert_eq!(weather.model_name, "weather::get_weather");
        assert_eq!(weather.identity.kind, ToolType::Function);
        assert_eq!(weather.identity.name, "get_weather");
        assert_eq!(weather.identity.namespace.as_deref(), Some("weather"));
        let validator = weather
            .validator
            .as_ref()
            .expect("strict validator rebuilt");
        assert!(validator.is_valid(&json!({"city": "Shanghai", "days": 3})));
        assert!(!validator.is_valid(&json!({"city": "Shanghai", "days": 0})));
        assert!(!validator.is_valid(&json!({"city": "Shanghai", "extra": 1})));
        let closed = weather.closed_keys.as_ref().expect("closed_keys preserved");
        assert!(closed.contains("city"));
        assert!(closed.contains("days"));
        assert_eq!(closed.len(), 2);

        let custom = &rebuilt.effective_tools[1];
        assert_eq!(custom.identity.kind, ToolType::Custom);
        assert!(custom.validator.is_none());
        assert!(custom.closed_keys.is_none());

        // Also test JsonObject response format round-trip.
        let mut json_obj_spec = OutputSpec {
            thinking: false,
            starts_in_reasoning: false,
            starts_in_tool_calls: false,
            parse_policy: keel_render::ParsePolicy::Compat,
            tool_choice: ToolChoiceSpec::None,
            response_format: Some(ResponseFormatSpec::JsonObject),
            effective_tools: Vec::new(),
            parallel_tool_calls: true,
            publish: PublishMode::Incremental,
        };
        let obj_init = DeepSeekV41OutputInit::from_prepared(&Request::default(), &json_obj_spec);
        let obj_rebuilt = DeepSeekV41OutputInit::from_bytes(&obj_init.to_bytes().unwrap())
            .unwrap()
            .into_output_spec()
            .unwrap();
        assert_eq!(obj_rebuilt, json_obj_spec);
        json_obj_spec.thinking = true;
        assert_ne!(obj_rebuilt, json_obj_spec);
    }

    #[test]
    fn generation_to_sampling_maps_fields_and_dedups_stops() {
        let generation = Generation {
            max_tokens: 1024,
            temperature: 0.7,
            top_p: 0.95,
            top_k: Some(40),
            min_p: Some(0.05),
            presence_penalty: 0.25,
            frequency_penalty: 0.5,
            repetition_penalty: Some(1.1),
            seed: Some(123456),
            stop: vec!["END".into()],
            logprobs: None,
            thinking_budget: Some(256),
            banned_tokens: Arc::from([]),
            constraint: None,
            control_gate: None,
        };

        let sampling = generation_to_sampling(&generation, 257, &[10, 257, 20, 10, 30]);
        assert_eq!(sampling.temperature, 0.7);
        assert_eq!(sampling.top_p, 0.95);
        assert_eq!(sampling.top_k, 40);
        assert_eq!(sampling.repetition_penalty, 1.1);
        assert_eq!(sampling.presence_penalty, 0.25);
        assert_eq!(sampling.frequency_penalty, 0.5);
        assert_eq!(sampling.seed, 123456);
        assert_eq!(sampling.eos_token, Some(257));
        assert_eq!(sampling.stop_token_ids, vec![257, 10, 20, 30]);

        let defaults = Generation {
            max_tokens: 64,
            temperature: 1.0,
            top_p: 1.0,
            top_k: None,
            min_p: None,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: None,
            seed: None,
            stop: Vec::new(),
            logprobs: None,
            thinking_budget: None,
            banned_tokens: Arc::from([]),
            constraint: None,
            control_gate: None,
        };
        let default_sampling = generation_to_sampling(&defaults, 2, &[]);
        assert_eq!(default_sampling.top_k, -1);
        assert_eq!(default_sampling.repetition_penalty, 1.0);
        assert_eq!(default_sampling.seed, 0);
        assert_eq!(default_sampling.eos_token, Some(2));
        assert_eq!(default_sampling.stop_token_ids, vec![2]);
    }

    #[test]
    fn media_meta_stash_and_decode_rgb8_exact_dimensions() {
        let png = tiny_png_rgb(16, 12, [40, 120, 200]);
        let planner = DeepseekV41Planner::new(VisionConfig {
            patch_size: 14,
            downsample_ratio: 2,
            max_image_tokens: 64,
            min_pixels: 784,
            max_wh_ratio: Some(4.0),
        })
        .unwrap();
        let plan = planner.plan((16, 12), Detail::Auto);
        let media_id = MediaId::new(&png, Detail::Auto);
        let item = MediaItem {
            id: media_id,
            bytes: Bytes::from(png.clone()),
            format: Format::Png,
            size: (16, 12),
            orientation: 1,
            plan,
            position: None,
        };

        let meta = DeepSeekV41MediaMeta::from_item(&item);
        let meta_bytes = meta.to_bytes().unwrap();
        let meta_back = DeepSeekV41MediaMeta::from_bytes(&meta_bytes).unwrap();
        assert_eq!(meta_back, meta);

        let stash = MediaStash::new(1 << 20);
        let blob_id = stash
            .insert_with_meta(ReqId(7), media_id.0, Bytes::from(png), meta_bytes)
            .unwrap();
        let req = DecodeMediaReq {
            req_id: ReqId(7),
            blob_id,
            target_width: plan.transform.target.0,
            target_height: plan.transform.target.1,
            grid_h: plan.grid.0 as u16,
            grid_w: plan.grid.1 as u16,
        };

        let need = keel_media::rgb8_working_bytes(&item).unwrap();
        let budget = Budget::new(need);
        let hold = budget.try_acquire(1).unwrap().unwrap();
        assert_eq!(
            decode_item(item.clone(), &req, &budget)
                .unwrap_err()
                .http_status(),
            503
        );
        drop(hold);
        assert_eq!(
            decode_item(item.clone(), &req, &Budget::new(need - 1))
                .unwrap_err()
                .http_status(),
            413
        );
        let mut broken = item.clone();
        broken.bytes = Bytes::from_static(b"not an image");
        assert!(decode_item(broken, &req, &budget).is_err());
        assert_eq!(budget.available(), need);
        assert!(decode_item(item, &req, &budget).is_ok());
        assert_eq!(budget.available(), need);
        let mut wrong = req.clone();
        wrong.req_id = ReqId(8);
        assert!(decode_stashed_media(&wrong, &stash).is_err());
        wrong = req.clone();
        wrong.target_width += 1;
        assert_eq!(
            decode_stashed_media(&wrong, &stash).unwrap_err().code,
            "invalid_media_plan"
        );
        let reply = decode_stashed_media(&req, &stash).unwrap();
        assert_eq!(reply.media_id, media_id.0);
        assert_eq!(reply.width, plan.transform.target.0);
        assert_eq!(reply.height, plan.transform.target.1);
        assert_eq!(reply.grid_h, plan.grid.0 as u16);
        assert_eq!(reply.grid_w, plan.grid.1 as u16);
        assert_eq!(
            reply.rgb8.len(),
            (reply.width as usize) * (reply.height as usize) * 3
        );
    }

    #[test]
    fn staged_encoding_releases_the_single_worker_and_matches_synchronous_assembly() {
        let dir = write_synthetic_checkpoint();
        let model = Arc::new(DeepseekV41::load(&dir, Policy::default()).unwrap());
        let _ = fs::remove_dir_all(&dir);
        let pool = Pool::new(PoolConfig {
            threads: 1,
            lanes: vec![LaneConfig::new("preprocess")],
            ..PoolConfig::default()
        })
        .unwrap();
        let lane = pool.lane("preprocess").unwrap();
        let group = pool.group(&lane);
        let handler = DeepSeekV41PreprocessHandler::new(
            model,
            deepseek_v41_cache_domain(0x41, 8),
            "worker".into(),
            pool.clone(),
            lane,
        );
        let mut input = PreprocessInput {
            trace_id: 0,
            key_hints: Default::default(),
            req_id: ReqId(42),
            surface: Surface::CountTokens,
            headers: Vec::new(),
            body: br#"{"messages":[{"role":"user","content":"hello"}]}"#.to_vec(),
            tier: TierId::new("default"),
            priority: 0,
            tenant: Vec::new(),
            billing: Default::default(),
            ingress: IngressReturn {
                proc_name: "gw".into(),
                ep_id: 1,
                link_addr: None,
            },
        };

        input.body = json!({
            "messages": [{"role":"user","content":"hello world ".repeat(4000)}]
        })
        .to_string()
        .into_bytes();
        let handler = Arc::new(handler);
        let stash = Arc::new(MediaStash::new(1024));
        let expected = handler.preprocess(input.clone(), &stash, "worker").unwrap();
        let PreprocessOutcome::CountTokens {
            input_tokens: expected,
        } = expected
        else {
            panic!()
        };
        let rt = keel_runtime::Runtime::current_thread().unwrap();
        let result = rt
            .block_on(keel_runtime::LoopId(0), async {
                let step = group
                    .spawn(move || {
                        handler.start_preprocess(
                            input,
                            stash,
                            Arc::new("worker".into()),
                            Arc::new("ep".into()),
                            None,
                        )
                    })
                    .await
                    .unwrap()
                    .unwrap();
                let PreprocessStep::Wait(wait) = step else {
                    panic!("expected an encode batch")
                };
                let finish = wait.await;
                group.spawn(finish).await.unwrap().unwrap()
            })
            .unwrap();
        let PreprocessOutcome::CountTokens { input_tokens } = result else {
            panic!()
        };
        assert_eq!(input_tokens, expected);
    }

    #[test]
    fn tokenization_observes_cancellation_of_the_preprocess_group() {
        let dir = write_synthetic_checkpoint();
        let model = Arc::new(DeepseekV41::load(&dir, Policy::default()).unwrap());
        let _ = fs::remove_dir_all(&dir);
        let pool = Pool::new(PoolConfig {
            threads: 1,
            lanes: vec![LaneConfig::new("preprocess")],
            ..PoolConfig::default()
        })
        .unwrap();
        let lane = pool.lane("preprocess").unwrap();
        let group = pool.group(&lane);
        let handler = DeepSeekV41PreprocessHandler::new(
            model,
            deepseek_v41_cache_domain(0x41, 8),
            "worker".into(),
            pool.clone(),
            lane,
        );
        let input = PreprocessInput {
            trace_id: 0,
            key_hints: Default::default(),
            req_id: ReqId(42),
            surface: Surface::CountTokens,
            headers: Vec::new(),
            body: br#"{"messages":[{"role":"user","content":"hello"}]}"#.to_vec(),
            tier: TierId::new("default"),
            priority: 0,
            tenant: Vec::new(),
            billing: Default::default(),
            ingress: IngressReturn {
                proc_name: "gw".into(),
                ep_id: 1,
                link_addr: None,
            },
        };
        let error = group
            .spawn(move || {
                Group::current().unwrap().cancel();
                handler
                    .preprocess(input, &MediaStash::new(1024), "worker")
                    .unwrap_err()
            })
            .join()
            .unwrap();
        assert_eq!(error.kind, keel_protocol::ErrorKind::Cancelled);
    }

    #[test]
    fn preprocess_handler_runs_chat_multimodal_count_tokens_and_cleans_up_on_error() {
        let dir = write_synthetic_checkpoint();
        let model = Arc::new(DeepseekV41::load(&dir, Policy::default()).unwrap());
        let _ = fs::remove_dir_all(&dir);

        let pool = Pool::new(PoolConfig {
            threads: 2,
            lanes: vec![LaneConfig::new("preprocess")],
            ..PoolConfig::default()
        })
        .unwrap();
        let lane = pool.lane("preprocess").unwrap();
        let domain = deepseek_v41_cache_domain(0x1234_5678, 8);
        let handler =
            DeepSeekV41PreprocessHandler::new(model.clone(), domain, "worker-0".into(), pool, lane);
        let stash = MediaStash::new(1 << 20);

        // 1. Multimodal Chat request: stashes compressed PNG with DeepSeekV41MediaMeta, builds job & page_keys.
        let png = tiny_png_rgb(14, 14, [10, 20, 30]);
        let data_url = format!("data:image/png;base64,{}", base64_encode(&png));
        let body = json!({
            "model": "deepseek-flash",
            "stream": true,
            "stream_options": {"include_usage": true},
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe this image"},
                    {"type": "image_url", "image_url": {"url": data_url}}
                ]
            }]
        })
        .to_string()
        .into_bytes();

        let outcome = handler
            .preprocess(
                PreprocessInput {
                    trace_id: 0,
                    key_hints: Default::default(),
                    req_id: ReqId(101),
                    surface: Surface::Chat,
                    headers: Vec::new(),
                    body: body.clone(),
                    tier: TierId::new("fast"),
                    priority: 5,
                    tenant: b"tenant-a".to_vec(),
                    billing: Default::default(),
                    ingress: IngressReturn {
                        proc_name: "gw-0".into(),
                        ep_id: 1,
                        link_addr: None,
                    },
                },
                &stash,
                "worker-1",
            )
            .unwrap();

        let PreprocessOutcome::Job(job) = outcome else {
            panic!("expected PreprocessOutcome::Job");
        };
        assert_eq!(job.req_id, ReqId(101));
        assert!(job.stream);
        assert!(job.include_usage);
        assert_eq!(job.media_blobs.len(), 1);
        assert_eq!(job.media_spans.len(), 1);
        assert_eq!(job.media_blobs[0].worker_proc, "worker-1");
        assert!(!job.tokens.is_empty());
        assert_eq!(job.page_keys.len(), job.tokens.len() / 8);
        assert_eq!(job.sampling.eos_token, Some(model.controls().eos));
        assert!(job.sampling.stop_token_ids.contains(&model.controls().eos));
        let parsed_init = DeepSeekV41OutputInit::from_bytes(&job.output_init).unwrap();
        assert!(parsed_init.thinking);

        // Both stash-meta decode and trait decode_media must produce identical RGB8 pixels.
        let blob = &job.media_blobs[0];
        let dreq = DecodeMediaReq {
            req_id: ReqId(101),
            blob_id: blob.blob_id,
            target_width: blob.target_width,
            target_height: blob.target_height,
            grid_h: blob.grid_h,
            grid_w: blob.grid_w,
        };
        let from_stash = handler.decode_stashed_media(&dreq, &stash).unwrap();
        let (mid, bytes) = stash.get(blob.blob_id).unwrap();
        let from_trait = handler.decode_media(mid, &bytes, &dreq).unwrap();
        assert_eq!(from_stash, from_trait);
        assert_eq!(
            from_stash.rgb8.len(),
            (blob.target_width as usize) * (blob.target_height as usize) * 3
        );
        stash.remove_req(ReqId(101));
        assert_eq!(stash.used_bytes(), 0);

        // Counting needs the vision plan even when the compressed stash has no free space.
        let count_body = json!({
            "model": "deepseek-flash",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "count these tokens"},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": base64_encode(&png)
                        }
                    }
                ]
            }]
        })
        .to_string()
        .into_bytes();

        let count_outcome = handler
            .preprocess(
                PreprocessInput {
                    trace_id: 0,
                    key_hints: Default::default(),
                    req_id: ReqId(102),
                    surface: Surface::CountTokens,
                    headers: Vec::new(),
                    body: count_body,
                    tier: TierId::new("fast"),
                    priority: 0,
                    tenant: Vec::new(),
                    billing: Default::default(),
                    ingress: IngressReturn {
                        proc_name: "gw-0".into(),
                        ep_id: 1,
                        link_addr: None,
                    },
                },
                &MediaStash::new(0),
                "worker-1",
            )
            .unwrap();
        let PreprocessOutcome::CountTokens { input_tokens } = count_outcome else {
            panic!("expected CountTokens");
        };
        assert!(input_tokens > 0);
        assert_eq!(
            stash.used_bytes(),
            0,
            "CountTokens must not leak stashed blobs"
        );

        // Rejected prompts must not occupy compressed media capacity.
        let bad_body = json!({
            "messages": [{
                "role": "system",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}}
                ]
            }]
        })
        .to_string()
        .into_bytes();
        let err = handler
            .preprocess(
                PreprocessInput {
                    trace_id: 0,
                    key_hints: Default::default(),
                    req_id: ReqId(103),
                    surface: Surface::Chat,
                    headers: Vec::new(),
                    body: bad_body,
                    tier: TierId::new("fast"),
                    priority: 0,
                    tenant: Vec::new(),
                    billing: Default::default(),
                    ingress: IngressReturn {
                        proc_name: "gw-0".into(),
                        ep_id: 1,
                        link_addr: None,
                    },
                },
                &stash,
                "worker-1",
            )
            .unwrap_err();
        assert_eq!(err.http_status(), 400);
        assert_eq!(
            stash.used_bytes(),
            0,
            "preprocess failure must release stashed blobs"
        );
    }

    #[test]
    fn router_policy_handles_preprocess_prefill_tier_decode_and_multilevel_reclaim() {
        let mut policy = QosPolicy {
            selection: keel_qos::SelectionConfig {
                offload_wait_ms: 100,
                ..Default::default()
            },
            ..QosPolicy::default()
        };

        // 1. Preprocess selection prefers media stash headroom and lower normalized load.
        let w1 = PreprocessWorkerState {
            node_id: NodeId(1),
            proc_name: "gw-0".into(),
            ep_name: "pp".into(),
            models: vec!["deepseek_v41".into()],
            cpu_cores: 8,
            stash_capacity_bytes: 1000,
            dispatch: Default::default(),
            load: PreprocessLoadReport {
                headroom: vec![],
                inflight: 1,
                queued_bytes: 100,
                stash_used_bytes: 950,
                pressure: Default::default(),
            },
            healthy: true,
            draining: false,
        };
        let w2 = PreprocessWorkerState {
            node_id: NodeId(2),
            proc_name: "host-2".into(),
            ep_name: "pp".into(),
            models: vec!["deepseek_v41".into()],
            cpu_cores: 16,
            stash_capacity_bytes: 10_000,
            dispatch: Default::default(),
            load: PreprocessLoadReport {
                headroom: vec![],
                inflight: 2,
                queued_bytes: 200,
                stash_used_bytes: 100,
                pressure: Default::default(),
            },
            healthy: true,
            draining: false,
        };
        let decision = policy.pick_preprocess(
            &PreprocessHint {
                tier: &Default::default(),
                model_id: Some("deepseek_v41"),
                body_bytes: 500,
                has_media_hint: true,
                affinity_key: None,
                gateway_proc: "gw-0",
            },
            &PreprocessClusterView {
                workers: &[&w1, &w2],
            },
        );
        assert_eq!(decision, PreprocessDecision::UseWorker(NodeId(2)));

        // 2. Shared Prefill prioritizes priority + wait_time + usable prefix locality and chooses
        // matching replica with headroom.
        let p1 = make_replica(
            1,
            1,
            ReplicaRole::Prefill,
            None,
            "deepseek_v41",
            TestReplicaLoad {
                max_seqs: 2,
                active_seqs: 1,
                queued_tokens: 2048,
                free_kv_slots: 4,
            },
        );
        let p2 = make_replica(
            2,
            2,
            ReplicaRole::Prefill,
            None,
            "deepseek_v41",
            TestReplicaLoad {
                max_seqs: 2,
                active_seqs: 0,
                queued_tokens: 0,
                free_kv_slots: 128,
            },
        );
        let p_other = make_replica(
            3,
            3,
            ReplicaRole::Prefill,
            None,
            "other",
            TestReplicaLoad {
                max_seqs: 4,
                active_seqs: 0,
                queued_tokens: 0,
                free_kv_slots: 256,
            },
        );
        let tier_fast = TierId::new("fast");
        let q_low = QueuedPrefillView {
            domain: None,
            placed: None,
            req_id: ReqId(1),
            model_id: "deepseek_v41",
            tier: &tier_fast,
            priority: 0,
            prompt_tokens: 512,
            page_count: 8,
            has_media: false,
            prefix_hit: PrefixQueryResult {
                deepest_pages: 2,
                usable_pages: 2,
                local_pages: 0,
            },
            wait_time: Duration::from_millis(50),
            policy_meta: &[],
        };
        let q_high = QueuedPrefillView {
            domain: None,
            placed: None,
            req_id: ReqId(2),
            model_id: "deepseek_v41",
            tier: &tier_fast,
            priority: 10,
            prompt_tokens: 512,
            page_count: 8,
            has_media: false,
            prefix_hit: PrefixQueryResult {
                deepest_pages: 6,
                usable_pages: 6,
                local_pages: 4,
            },
            wait_time: Duration::from_millis(10),
            policy_meta: &[],
        };
        let dispatches = policy.schedule_prefill(&PrefillSchedView {
            queued: &[q_low, q_high],
            replicas: &[&p1, &p2, &p_other],
            decode_tiers: &[],
        });
        assert_eq!(dispatches.len(), 2);
        assert_eq!(dispatches[0].req_id, ReqId(2));
        assert_eq!(dispatches[0].replica_id, ReplicaId(2));
        assert!(dispatches[0].need_boundary.is_empty());
        assert_eq!(
            dispatches[0].directive,
            PrefillRequestDirective {
                cost: policy.cost.profile(&p2).curve(),
                cost_permille: 1000,
                ..Default::default()
            }
        );

        // 3. Tier-scoped Decode routes strictly within job.tier to least-loaded healthy replica
        // and triggers P->Host offload when saturated past threshold.
        let tier_batch = TierId::new("batch");
        let d_fast_busy = make_replica(
            10,
            1,
            ReplicaRole::Decode,
            Some("fast"),
            "deepseek_v41",
            TestReplicaLoad {
                max_seqs: 4,
                active_seqs: 3,
                queued_tokens: 300,
                free_kv_slots: 64,
            },
        );
        let d_fast_idle = make_replica(
            11,
            2,
            ReplicaRole::Decode,
            Some("fast"),
            "deepseek_v41",
            TestReplicaLoad {
                max_seqs: 4,
                active_seqs: 1,
                queued_tokens: 100,
                free_kv_slots: 128,
            },
        );
        let d_batch_empty = make_replica(
            12,
            1,
            ReplicaRole::Decode,
            Some("batch"),
            "deepseek_v41",
            TestReplicaLoad {
                max_seqs: 4,
                active_seqs: 0,
                queued_tokens: 0,
                free_kv_slots: 256,
            },
        );
        let job_fast = DecodeJobView {
            req_id: ReqId(20),
            model_id: "deepseek_v41",
            tier: &tier_fast,
            priority: 0,
            prompt_tokens: 256,
            max_new_tokens: 128,
            prefill_replica: None,
            prefill_node: NodeId(1),
            location: HandoffLocation::OnPrefillGpu,
            wait_time: Duration::from_millis(20),
            policy_meta: &[],
        };
        let dec = policy.schedule_decode(
            &job_fast,
            &DecodeTierView {
                tier: &tier_fast,
                replicas: &[&d_fast_busy, &d_fast_idle, &d_batch_empty],
                replica_local_prefix_pages: &[],
            },
        );
        assert_eq!(
            dec,
            DecodeDecision::Dispatch {
                replica_id: ReplicaId(11),
                decode_pages: policy.selection.decode_extra_pages,
            }
        );

        // Saturated fast tier: short wait keeps KV on Prefill GPU; long wait offloads to Host.
        let d_fast_full = make_replica(
            13,
            1,
            ReplicaRole::Decode,
            Some("fast"),
            "deepseek_v41",
            TestReplicaLoad {
                max_seqs: 4,
                active_seqs: 4,
                queued_tokens: 400,
                free_kv_slots: 16,
            },
        );
        let short_wait = policy.schedule_decode(
            &job_fast,
            &DecodeTierView {
                tier: &tier_fast,
                replicas: &[&d_fast_full, &d_batch_empty],
                replica_local_prefix_pages: &[],
            },
        );
        assert_eq!(
            short_wait,
            DecodeDecision::Wait {
                offload_p_to_host: false
            }
        );

        let long_job = DecodeJobView {
            wait_time: Duration::from_millis(150),
            ..job_fast
        };
        let long_wait = policy.schedule_decode(
            &long_job,
            &DecodeTierView {
                tier: &tier_fast,
                replicas: &[&d_fast_full],
                replica_local_prefix_pages: &[],
            },
        );
        assert_eq!(
            long_wait,
            DecodeDecision::Wait {
                offload_p_to_host: true
            }
        );

        // Already offloaded job does not request a second offload; mismatched tier never dispatches.
        let already_offloaded = DecodeJobView {
            location: HandoffLocation::OffloadedToHost,
            ..long_job
        };
        assert_eq!(
            policy.schedule_decode(
                &already_offloaded,
                &DecodeTierView {
                    tier: &tier_batch,
                    replicas: &[&d_batch_empty],
                    replica_local_prefix_pages: &[],
                },
            ),
            DecodeDecision::Wait {
                offload_p_to_host: false
            }
        );

        // 4. Multi-level reclaim plans cover both EveryPage kinds (mla_latent & index_k) across pools.
        let pools = [
            PoolOccupancy {
                pool: PoolId(1), // GPU workspace
                kind: KindId(0), // mla_latent
                quota: 100,
                used: 92,
                available: 8,
                evacuating: 0,
                nodes: 40,
                parked: 20,
            },
            PoolOccupancy {
                pool: PoolId(1), // GPU workspace
                kind: KindId(1), // index_k
                quota: 100,
                used: 90,
                available: 10,
                evacuating: 0,
                nodes: 40,
                parked: 20,
            },
            PoolOccupancy {
                pool: PoolId(2), // LocalWarm Host
                kind: KindId(0), // mla_latent
                quota: 1000,
                used: 400,
                available: 600,
                evacuating: 0,
                nodes: 200,
                parked: 200,
            },
            PoolOccupancy {
                pool: PoolId(3), // ClusterCold Host
                kind: KindId(1), // index_k
                quota: 1000,
                used: 950,
                available: 50,
                evacuating: 0,
                nodes: 500,
                parked: 500,
            },
        ];
        let plans = policy.plan_reclaim(&CachePoolView { pools: &pools });
        assert_eq!(plans.len(), 3);
        assert!(
            plans
                .iter()
                .any(|p| p.pool == PoolId(1) && p.kind == KindId(0))
        );
        assert!(
            plans
                .iter()
                .any(|p| p.pool == PoolId(1) && p.kind == KindId(1))
        );
        assert!(
            plans
                .iter()
                .any(|p| p.pool == PoolId(3) && p.kind == KindId(1))
        );

        // Tier-ordered load source preference: L1 GPU -> L2 HostLocal -> L2 HostPool -> L3 Storage,
        // preferring same-node copies within the same tier.
        let chosen = policy.select_load_source(
            NodeId(1),
            &[
                SlotLocation {
                    slot: SlotRef {
                        span: None,
                        region: RegionId(10),
                        index: 1,
                    },
                    node: NodeId(2),
                    tier: keel_router::CacheTier::Storage { priority: 0 },
                    same_node_as_dst: false,
                },
                SlotLocation {
                    slot: SlotRef {
                        span: None,
                        region: RegionId(11),
                        index: 2,
                    },
                    node: NodeId(2),
                    tier: keel_router::CacheTier::HostPool,
                    same_node_as_dst: false,
                },
                SlotLocation {
                    slot: SlotRef {
                        span: None,
                        region: RegionId(12),
                        index: 3,
                    },
                    node: NodeId(1),
                    tier: keel_router::CacheTier::HostLocal,
                    same_node_as_dst: true,
                },
            ],
        );
        assert_eq!(
            chosen,
            Some(SlotRef {
                span: None,
                region: RegionId(12),
                index: 3
            })
        );
    }

    #[test]
    fn deepseek_v41_full_cache_domain_includes_mla_index_k_and_swa_handoff() {
        let domain = deepseek_v41_full_cache_domain(0xdead_beef, 64);
        assert_eq!(domain.cache_compat, 0xdead_beef);
        assert_eq!(domain.page_tokens, 64);
        assert_eq!(
            domain.kinds,
            vec![
                (MLA_LATENT_KIND_NAME.to_owned(), Coverage::EveryPage),
                (INDEX_K_KIND_NAME.to_owned(), Coverage::EveryPage),
                (SWA_STATE_KIND_NAME.to_owned(), Coverage::Handoff),
            ]
        );
    }

    #[test]
    fn engine_extra_rejects_unrepresentable_controls() {
        use keel_engine_protocol::{
            ConstraintActivation, ConstraintFormat, StdConstraint, generation::GenerationOptions,
        };
        let mut options = GenerationOptions {
            constraint: Some(StdConstraint {
                format: ConstraintFormat::JsonObject,
                payload: String::new(),
                activation: ConstraintActivation::AfterReasoning,
                trigger_token_ids: vec![],
                bound_token_id: None,
                fallback: None,
                digest: [0; 16],
            }),
            ..Default::default()
        };
        assert!(DeepSeekV41EngineExtra::from_bytes(&options.encode().unwrap()).is_err());
        let extra = DeepSeekV41EngineExtra {
            starts_in_reasoning: true,
            thinking_end_token_id: Some(9),
            ..Default::default()
        };
        options.vendor = GenerationOptions::decode(&extra.to_bytes().unwrap())
            .unwrap()
            .vendor;
        assert!(
            DeepSeekV41EngineExtra::from_bytes(&options.encode().unwrap())
                .unwrap()
                .starts_in_reasoning
        );
        options.vendor[0].3[0] = 2;
        assert!(DeepSeekV41EngineExtra::from_bytes(&options.encode().unwrap()).is_err());
        options.vendor.clear();
        options.constraint = None;
        options.filter = Some(keel_engine_protocol::StdTokenFilter {
            banned_ids: vec![],
            logit_biases: vec![(7, 1.)],
        });
        assert!(DeepSeekV41EngineExtra::from_bytes(&options.encode().unwrap()).is_err());
        assert!(
            DeepSeekV41EngineExtra {
                thinking_budget: Some(u32::MAX),
                ..extra
            }
            .to_bytes()
            .is_err()
        );
    }

    #[test]
    fn engine_extra_round_trip_and_empty_omission() {
        let empty = DeepSeekV41EngineExtra::default();
        assert!(empty.is_empty());
        assert!(empty.to_bytes().unwrap().is_empty());
        assert_eq!(DeepSeekV41EngineExtra::from_bytes(&[]).unwrap(), empty);

        let schema: Json = serde_json::from_str(r#"{"type":"object","required":["ok"]}"#).unwrap();
        let generation = Generation {
            max_tokens: 512,
            temperature: 0.8,
            top_p: 0.9,
            top_k: Some(32),
            min_p: Some(0.05),
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: None,
            seed: None,
            stop: Vec::new(),
            logprobs: Some(5),
            thinking_budget: Some(128),
            banned_tokens: Arc::from([260u32, 261u32]),
            constraint: Some(Constraint::JsonSchema(schema.clone())),
            control_gate: None,
        };

        let mut extra = DeepSeekV41EngineExtra::from_generation(&generation);
        extra.thinking_end_token_id = Some(77);
        assert!(!extra.is_empty());
        let bytes = extra.to_bytes().unwrap();
        assert!(!bytes.is_empty());

        // Empty input is the canonical omission for an unconstrained job.
        for end in 1..bytes.len() {
            assert!(
                DeepSeekV41EngineExtra::from_bytes(&bytes[..end]).is_err(),
                "{end}"
            );
        }
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(DeepSeekV41EngineExtra::from_bytes(&trailing).is_err());
        let decoded = DeepSeekV41EngineExtra::from_bytes(&bytes).unwrap();
        assert_eq!(decoded.to_bytes().unwrap(), bytes);
        assert_eq!(decoded.min_p, Some(0.05));
        assert_eq!(decoded.thinking_end_token_id, Some(77));
        assert_eq!(decoded.thinking_budget, Some(128));
        assert_eq!(decoded.banned_tokens, vec![260, 261]);
        assert_eq!(
            decoded.into_constraint().unwrap(),
            Some(Constraint::JsonSchema(schema))
        );
    }

    struct StaticRemoteFetcher {
        url: String,
        payload: Bytes,
    }

    impl Fetcher for StaticRemoteFetcher {
        fn fetch<'a>(
            &'a self,
            source: &'a Remote,
        ) -> keel_media::BoxFuture<'a, Result<Bytes, keel_media::FetchError>> {
            let expected = self.url.clone();
            let payload = self.payload.clone();
            Box::pin(async move {
                match source {
                    Remote::Url(u) if u == &expected => Ok(payload),
                    _ => Err(keel_media::FetchError),
                }
            })
        }
    }

    #[test]
    fn url_text_fallback_matches_explicit_text_and_keeps_completed_images_on_timeout() {
        struct PartialFetch;
        impl Fetcher for PartialFetch {
            fn fetch<'a>(
                &'a self,
                source: &'a Remote,
            ) -> keel_media::BoxFuture<'a, Result<Bytes, keel_media::FetchError>> {
                Box::pin(async move {
                    match source {
                        Remote::Url(url) if url.ends_with("/ok") => {
                            Ok(tiny_png_rgb(18, 14, [60, 140, 220]).into())
                        }
                        Remote::Url(url) if url.ends_with("/slow") => std::future::pending().await,
                        _ => Err(keel_media::FetchError),
                    }
                })
            }
        }
        let dir = write_synthetic_checkpoint();
        let model = Arc::new(DeepseekV41::load(&dir, Policy::default()).unwrap());
        let _ = fs::remove_dir_all(&dir);
        let pool = Pool::new(PoolConfig {
            threads: 1,
            lanes: vec![LaneConfig::new("pp")],
            ..PoolConfig::default()
        })
        .unwrap();
        let lane = pool.lane("pp").unwrap();
        let handler = DeepSeekV41PreprocessHandler::new(
            model.clone(),
            deepseek_v41_full_cache_domain(1, 8),
            "worker".into(),
            pool,
            lane,
        )
        .with_media_url_text_fallback(true);
        let stash = MediaStash::new(1 << 20);
        let run = |handler: &DeepSeekV41PreprocessHandler, id, content: serde_json::Value| {
            let input = PreprocessInput {
                trace_id: 0,
                key_hints: Default::default(),
                req_id: ReqId(id),
                surface: Surface::Chat,
                headers: Vec::new(),
                body: json!({"model":model.id(),"messages":[{"role":"user","content":content}]})
                    .to_string()
                    .into_bytes(),
                tier: TierId::new("default"),
                priority: 0,
                tenant: Vec::new(),
                billing: Default::default(),
                ingress: IngressReturn {
                    proc_name: "gw".into(),
                    ep_id: 1,
                    link_addr: None,
                },
            };
            let PreprocessOutcome::Job(job) = handler.preprocess(input, &stash, "worker").unwrap()
            else {
                panic!("expected a job")
            };
            job
        };
        let image = |path: &str| json!({"type":"image_url","image_url":format!("https://example.org/{path}")});
        let link = |path: &str| json!({"type":"text","text":format!("[Image unavailable. URL provided.](https://example.org/{path})")});
        let unavailable = run(&handler, 1, json!([image("absent")]));
        let text = run(&handler, 2, json!([link("absent")]));
        assert_eq!(unavailable.tokens, text.tokens);
        assert_eq!(unavailable.page_keys, text.page_keys);
        assert!(unavailable.media_blobs.is_empty() && unavailable.media_spans.is_empty());

        let handler = handler
            .with_media_fetcher(Arc::new(PartialFetch))
            .with_media_fetch_timeout(Duration::from_millis(50));
        let mixed = run(
            &handler,
            3,
            json!([image("slow"), image("ok"), image("failed")]),
        );
        let expected = run(
            &handler,
            4,
            json!([link("slow"), image("ok"), link("failed")]),
        );
        assert_eq!(mixed.media_blobs.len(), 1);
        assert_eq!(mixed.media_spans.len(), 1);
        assert_eq!(mixed.tokens, expected.tokens);
        assert_eq!(mixed.page_keys, expected.page_keys);
    }

    #[test]
    fn preprocess_with_ep_decode_media_with_meta_and_remote_fetcher() {
        let dir = write_synthetic_checkpoint();
        let model = Arc::new(DeepseekV41::load(&dir, Policy::default()).unwrap());
        let _ = fs::remove_dir_all(&dir);

        let png = tiny_png_rgb(18, 14, [60, 140, 220]);
        let remote_url = "https://example.invalid/sample.png".to_owned();
        let fetcher = Arc::new(StaticRemoteFetcher {
            url: remote_url.clone(),
            payload: Bytes::from(png.clone()),
        });

        let pool = Pool::new(PoolConfig {
            threads: 2,
            lanes: vec![LaneConfig::new("preprocess")],
            ..PoolConfig::default()
        })
        .unwrap();
        let lane = pool.lane("preprocess").unwrap();
        let handler = DeepSeekV41PreprocessHandler::new(
            model.clone(),
            deepseek_v41_full_cache_domain(0x99, 8),
            "worker-0".into(),
            pool,
            lane,
        )
        .with_media_fetcher(fetcher);
        let stash = MediaStash::new(1 << 20);

        let body = json!({
            "model": model.id(),
            "max_tokens": 256,
            "min_p": 0.1,
            "thinking": {"type": "enabled"},
            "thinking_token_budget": 64,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "inspect remote image"},
                    {"type": "image_url", "image_url": {"url": remote_url, "detail": "high"}}
                ]
            }]
        })
        .to_string()
        .into_bytes();

        let outcome = handler
            .preprocess_with_ep(
                PreprocessInput {
                    trace_id: 0,
                    key_hints: Default::default(),
                    req_id: ReqId(201),
                    surface: Surface::Chat,
                    headers: Vec::new(),
                    body,
                    tier: TierId::new("fast"),
                    priority: 0,
                    tenant: Vec::new(),
                    billing: Default::default(),
                    ingress: IngressReturn {
                        proc_name: "gw-0".into(),
                        ep_id: 2,
                        link_addr: None,
                    },
                },
                &stash,
                "worker-2",
                "pp-custom",
            )
            .unwrap();

        let PreprocessOutcome::Job(job) = outcome else {
            panic!("expected PreprocessOutcome::Job");
        };
        assert_eq!(job.media_blobs.len(), 1);
        let blob = &job.media_blobs[0];
        assert_eq!(blob.worker_proc, "worker-2");
        assert_eq!(blob.worker_ep, "pp-custom");

        // Verify extended generation fields were encoded into engine_extra.
        let extra = DeepSeekV41EngineExtra::from_bytes(&job.engine_extra).unwrap();
        assert_eq!(extra.min_p, Some(0.1));
        assert_eq!(extra.thinking_budget, Some(64));

        // Verify decode_media_with_meta produces identical output using stored DeepSeekV41MediaMeta
        // and falls back cleanly when meta is empty.
        let (mid, compressed, meta) = stash.get_with_meta(blob.blob_id).unwrap();
        assert!(!meta.is_empty());
        let dreq = DecodeMediaReq {
            req_id: ReqId(201),
            blob_id: blob.blob_id,
            target_width: blob.target_width,
            target_height: blob.target_height,
            grid_h: blob.grid_h,
            grid_w: blob.grid_w,
        };
        let with_meta = handler
            .decode_media_with_meta(mid, &compressed, &meta, &dreq)
            .unwrap();
        let without_meta = handler
            .decode_media_with_meta(mid, &compressed, &[], &dreq)
            .unwrap();
        assert_eq!(with_meta, without_meta);
        assert_eq!(with_meta.media_id, mid);
        assert_eq!(with_meta.width, blob.target_width);
        assert_eq!(with_meta.height, blob.target_height);
        assert_eq!(
            with_meta.rgb8.len(),
            (blob.target_width as usize) * (blob.target_height as usize) * 3
        );
    }

    #[test]
    fn preprocess_validates_context_length_and_clamps_default_max_tokens() {
        let dir = write_synthetic_checkpoint();
        let model = Arc::new(
            DeepseekV41::load(
                &dir,
                Policy {
                    id: "deepseek-flash".into(),
                    ..Policy::default()
                },
            )
            .unwrap(),
        );
        let _ = fs::remove_dir_all(&dir);
        let pool = Pool::new(PoolConfig {
            threads: 1,
            lanes: vec![LaneConfig::new("pp")],
            ..PoolConfig::default()
        })
        .unwrap();
        let lane = pool.lane("pp").unwrap();
        let domain = deepseek_v41_cache_domain(0x41, 4);
        let stash = MediaStash::new(1 << 20);
        let ingress = IngressReturn {
            proc_name: "gw".into(),
            ep_id: 1,
            link_addr: None,
        };

        let make_input = |req_id: u64, surface: Surface, body: serde_json::Value| PreprocessInput {
            trace_id: 0,
            key_hints: Default::default(),
            req_id: ReqId(req_id),
            surface,
            headers: Vec::new(),
            body: serde_json::to_vec(&body).unwrap(),
            tier: TierId::new("default"),
            priority: 0,
            tenant: Vec::new(),
            billing: Default::default(),
            ingress: ingress.clone(),
        };

        // Measure token count of a small prompt first via CountTokens.
        let handler_unbounded = DeepSeekV41PreprocessHandler::new(
            model.clone(),
            domain.clone(),
            "worker-ctx".into(),
            pool.clone(),
            lane.clone(),
        );
        let base_body = serde_json::json!({
            "model": "deepseek-flash",
            "messages": [{"role": "user", "content": "hello world from keel"}]
        });
        let PreprocessOutcome::CountTokens { input_tokens } = handler_unbounded
            .preprocess(
                make_input(1, Surface::CountTokens, base_body.clone()),
                &stash,
                "worker-ctx",
            )
            .unwrap()
        else {
            panic!("expected CountTokens");
        };
        assert!(input_tokens >= 3);

        // 1. Prompt >= max_context -> 400 context_length_exceeded with param="messages".
        let handler_small = handler_unbounded.with_max_context_length(input_tokens);
        let err = handler_small
            .preprocess(
                make_input(2, Surface::Chat, base_body.clone()),
                &stash,
                "worker-ctx",
            )
            .unwrap_err();
        assert_eq!(err.http_status(), 400);
        assert_eq!(err.code, "context_length_exceeded");
        assert_eq!(err.param.as_deref(), Some("messages"));

        // 2. CountTokens still succeeds even when input_tokens >= max_context.
        let count_ok = handler_small
            .preprocess(
                make_input(3, Surface::CountTokens, base_body.clone()),
                &stash,
                "worker-ctx",
            )
            .unwrap();
        assert!(matches!(
            count_ok,
            PreprocessOutcome::CountTokens { input_tokens: n } if n == input_tokens
        ));

        // 3. Explicit max_tokens exceeding remaining window clamps to remaining budget and flags context_window_capped.
        let handler_tight =
            DeepSeekV41PreprocessHandler::new(model, domain, "worker-ctx".into(), pool, lane)
                .with_max_context_length(input_tokens + 10);
        let explicit_overflow = serde_json::json!({
            "model": "deepseek-flash",
            "max_tokens": 20,
            "messages": [{"role": "user", "content": "hello world from keel"}]
        });
        let PreprocessOutcome::Job(clamped_job) = handler_tight
            .preprocess(
                make_input(4, Surface::Messages, explicit_overflow),
                &stash,
                "worker-ctx",
            )
            .unwrap()
        else {
            panic!("expected Job");
        };
        assert_eq!(clamped_job.max_new_tokens, 10);
        assert!(clamped_job.envelope.context_window_capped);

        // 3b. Explicit max_tokens within remaining window is preserved without context_window_capped.
        let explicit_within = serde_json::json!({
            "model": "deepseek-flash",
            "max_tokens": 5,
            "messages": [{"role": "user", "content": "hello world from keel"}]
        });
        let PreprocessOutcome::Job(within_job) = handler_tight
            .preprocess(
                make_input(40, Surface::Messages, explicit_within),
                &stash,
                "worker-ctx",
            )
            .unwrap()
        else {
            panic!("expected Job");
        };
        assert_eq!(within_job.max_new_tokens, 5);
        assert!(!within_job.envelope.context_window_capped);

        // 4. Omitted max_tokens (large Policy default) clamps smoothly to remaining budget (10).
        let PreprocessOutcome::Job(job) = handler_tight
            .preprocess(
                make_input(5, Surface::Chat, base_body),
                &stash,
                "worker-ctx",
            )
            .unwrap()
        else {
            panic!("expected Job");
        };
        assert_eq!(job.max_new_tokens, 10);
        assert!(job.envelope.context_window_capped);

        // 5. Remote image URL is rejected by the default model handler with 400 remote_image.
        let remote_img_body = serde_json::json!({
            "model": "deepseek-flash",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "https://example.invalid/cat.png"}},
                    {"type": "text", "text": "describe"}
                ]
            }]
        });
        let remote_err = handler_tight
            .preprocess(
                make_input(6, Surface::Chat, remote_img_body),
                &stash,
                "worker-ctx",
            )
            .unwrap_err();
        assert_eq!(remote_err.http_status(), 400);
        assert_eq!(remote_err.code, "remote_image");
    }

    struct HangingRemoteFetcher;

    impl Fetcher for HangingRemoteFetcher {
        fn fetch<'a>(
            &'a self,
            _source: &'a Remote,
        ) -> keel_media::BoxFuture<'a, Result<Bytes, keel_media::FetchError>> {
            Box::pin(std::future::pending())
        }
    }

    #[test]
    fn preprocess_target_cache_compat_salt_config_and_fetch_timeout() {
        let dir = write_synthetic_checkpoint();
        let model = Arc::new(DeepseekV41::load(&dir, Policy::default()).unwrap());
        let _ = fs::remove_dir_all(&dir);

        let pool = Pool::new(PoolConfig {
            threads: 1,
            lanes: vec![LaneConfig::new("pp")],
            ..PoolConfig::default()
        })
        .unwrap();
        let lane = pool.lane("pp").unwrap();
        let stash = MediaStash::new(1 << 20);
        let ingress = IngressReturn {
            proc_name: "gw".into(),
            ep_id: 1,
            link_addr: Some("tcp:127.0.0.1:19001".into()),
        };

        // 1. Dynamic cache_compat updates page_keys, and preprocess_with_target records worker_link_addr.
        let png = tiny_png_rgb(14, 14, [15, 25, 35]);
        let data_url = format!("data:image/png;base64,{}", base64_encode(&png));
        let body = json!({
            "model": model.id(),
            "cache_salt": "body-cache-salt",
            "user": "user1",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "hello prefix cache"},
                    {"type": "image_url", "image_url": {"url": data_url}}
                ]
            }]
        })
        .to_string()
        .into_bytes();

        let handler = DeepSeekV41PreprocessHandler::new(
            model.clone(),
            deepseek_v41_full_cache_domain(0x1111, 4),
            "worker-0".into(),
            pool.clone(),
            lane.clone(),
        )
        .with_salt_config(keel_protocol::SaltConfig {
            physical: vec![keel_protocol::SaltSource::CacheSalt],
            billing: vec![keel_protocol::SaltSource::User],
        });

        let PreprocessOutcome::Job(job_a) = handler
            .preprocess_with_target(
                PreprocessInput {
                    trace_id: 0,
                    key_hints: Default::default(),
                    req_id: ReqId(301),
                    surface: Surface::Chat,
                    headers: Vec::new(),
                    body: body.clone(),
                    tier: TierId::new("fast"),
                    priority: 0,
                    tenant: Vec::new(),
                    billing: Default::default(),
                    ingress: ingress.clone(),
                },
                &stash,
                "worker-9",
                "pp-9",
                Some("tcp:192.0.2.9:7009"),
            )
            .unwrap()
        else {
            panic!("expected Job");
        };
        assert_eq!(
            job_a.media_blobs[0].worker_link_addr.as_deref(),
            Some("tcp:192.0.2.9:7009")
        );
        assert!(
            !job_a.tenant.is_empty(),
            "expected physical tenant derived from cache_salt"
        );
        assert!(
            matches!(job_a.billing, keel_router::BillingIdentity::Explicit(_)),
            "expected billing salt derived from user"
        );
        stash.remove_req(ReqId(301));

        // Explicit header tenant/bill_salt take precedence over body-derived salts.
        let PreprocessOutcome::Job(job_hdr) = handler
            .preprocess_with_target(
                PreprocessInput {
                    trace_id: 0,
                    key_hints: Default::default(),
                    req_id: ReqId(302),
                    surface: Surface::Chat,
                    headers: Vec::new(),
                    body: body.clone(),
                    tier: TierId::new("fast"),
                    priority: 0,
                    tenant: b"explicit-header-tenant".to_vec(),
                    billing: keel_router::BillingIdentity::Explicit(BillSalt(0xdead_beef)),
                    ingress: ingress.clone(),
                },
                &stash,
                "worker-9",
                "pp-9",
                None,
            )
            .unwrap()
        else {
            panic!("expected Job");
        };
        assert_eq!(job_hdr.tenant, b"explicit-header-tenant");
        assert_eq!(
            job_hdr.billing,
            keel_router::BillingIdentity::Explicit(BillSalt(0xdead_beef))
        );
        assert_eq!(job_hdr.media_blobs[0].worker_link_addr, None);
        stash.remove_req(ReqId(302));

        // Updating cache_compat dynamically changes computed page_keys.
        assert_eq!(handler.cache_compat(), 0x1111);
        handler.set_cache_compat(0x2222);
        assert_eq!(handler.cache_compat(), 0x2222);
        let PreprocessOutcome::Job(job_b) = handler
            .preprocess_with_target(
                PreprocessInput {
                    trace_id: 0,
                    key_hints: Default::default(),
                    req_id: ReqId(303),
                    surface: Surface::Chat,
                    headers: Vec::new(),
                    body,
                    tier: TierId::new("fast"),
                    priority: 0,
                    tenant: Vec::new(),
                    billing: Default::default(),
                    ingress: ingress.clone(),
                },
                &stash,
                "worker-9",
                "pp-9",
                None,
            )
            .unwrap()
        else {
            panic!("expected Job");
        };
        assert!(!job_a.page_keys.is_empty());
        assert_ne!(job_a.page_keys, job_b.page_keys);
        stash.remove_req(ReqId(303));

        // 2. Remote media fetch timeout returns 504 media_fetch_timeout instead of hanging forever.
        let timeout_handler = DeepSeekV41PreprocessHandler::new(
            model.clone(),
            deepseek_v41_full_cache_domain(0x1111, 4),
            "worker-0".into(),
            pool.clone(),
            lane.clone(),
        )
        .with_media_fetcher(Arc::new(HangingRemoteFetcher))
        .with_media_fetch_timeout(Duration::from_millis(40));
        let remote_body = json!({
            "model": model.id(),
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "https://example.invalid/slow.png"}}
                ]
            }]
        })
        .to_string()
        .into_bytes();
        let timeout_err = timeout_handler
            .preprocess(
                PreprocessInput {
                    trace_id: 0,
                    key_hints: Default::default(),
                    req_id: ReqId(304),
                    surface: Surface::Chat,
                    headers: Vec::new(),
                    body: remote_body,
                    tier: TierId::new("fast"),
                    priority: 0,
                    tenant: Vec::new(),
                    billing: Default::default(),
                    ingress: ingress.clone(),
                },
                &stash,
                "worker-0",
            )
            .unwrap_err();
        assert_eq!(timeout_err.http_status(), 504);
        assert_eq!(timeout_err.code, "media_fetch_timeout");

        // 3. Loopback URL is blocked by default FetchOptions and allowed when explicitly enabled.
        let loopback_url = "http://127.0.0.1:18080/local.png".to_owned();
        let loopback_fetcher = Arc::new(StaticRemoteFetcher {
            url: loopback_url.clone(),
            payload: Bytes::from(png),
        });
        let loopback_body = json!({
            "model": model.id(),
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": loopback_url}}
                ]
            }]
        })
        .to_string()
        .into_bytes();
        let strict_handler = DeepSeekV41PreprocessHandler::new(
            model.clone(),
            deepseek_v41_full_cache_domain(0x1111, 4),
            "worker-0".into(),
            pool.clone(),
            lane.clone(),
        )
        .with_media_fetcher(loopback_fetcher.clone());
        let blocked = strict_handler
            .preprocess(
                PreprocessInput {
                    trace_id: 0,
                    key_hints: Default::default(),
                    req_id: ReqId(305),
                    surface: Surface::Chat,
                    headers: Vec::new(),
                    body: loopback_body.clone(),
                    tier: TierId::new("fast"),
                    priority: 0,
                    tenant: Vec::new(),
                    billing: Default::default(),
                    ingress: ingress.clone(),
                },
                &stash,
                "worker-0",
            )
            .unwrap_err();
        assert_eq!(blocked.code, "remote_image");

        let allow_loopback_handler = DeepSeekV41PreprocessHandler::new(
            model,
            deepseek_v41_full_cache_domain(0x1111, 4),
            "worker-0".into(),
            pool,
            lane,
        )
        .with_media_fetcher(loopback_fetcher)
        .with_fetch_options(FetchOptions {
            allow_loopback: true,
            ..FetchOptions::default()
        });
        let ok = allow_loopback_handler
            .preprocess(
                PreprocessInput {
                    trace_id: 0,
                    key_hints: Default::default(),
                    req_id: ReqId(306),
                    surface: Surface::Chat,
                    headers: Vec::new(),
                    body: loopback_body,
                    tier: TierId::new("fast"),
                    priority: 0,
                    tenant: Vec::new(),
                    billing: Default::default(),
                    ingress,
                },
                &stash,
                "worker-0",
            )
            .unwrap();
        assert!(matches!(ok, PreprocessOutcome::Job(_)));
        stash.remove_req(ReqId(306));
    }

    #[test]
    fn engine_extra_carries_reasoning_state_and_logprobs_via_preprocess_config() {
        let dir = write_synthetic_checkpoint();
        let model = Arc::new(DeepseekV41::load(&dir, Policy::default()).unwrap());
        let _ = fs::remove_dir_all(&dir);

        let pool = Pool::new(PoolConfig {
            threads: 1,
            lanes: vec![LaneConfig::new("pp")],
            ..PoolConfig::default()
        })
        .unwrap();
        let lane = pool.lane("pp").unwrap();
        let cfg = crate::deepseek_v41::serving::DeepSeekV41PreprocessConfig {
            media_fetch_timeout: Duration::from_secs(3),
            ..Default::default()
        };
        let handler = crate::deepseek_v41::serving::build_deepseek_v41_preprocess_handler(
            model.clone(),
            deepseek_v41_full_cache_domain(0x2222, 4),
            "worker-0".into(),
            pool,
            lane,
            cfg,
            None,
        )
        .expect("build handler");
        let stash = MediaStash::new(1 << 20);
        let body = serde_json::json!({
            "model": model.id(),
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": {"type": "enabled"},
            "thinking_budget": 12,
            "logprobs": true,
            "top_logprobs": 4,
            "response_format": {"type": "json_object"}
        })
        .to_string()
        .into_bytes();
        let outcome = handler
            .preprocess(
                PreprocessInput {
                    trace_id: 0,
                    key_hints: Default::default(),
                    req_id: ReqId(401),
                    surface: Surface::Chat,
                    headers: Vec::new(),
                    body,
                    tier: TierId::new("fast"),
                    priority: 0,
                    tenant: Vec::new(),
                    billing: Default::default(),
                    ingress: IngressReturn {
                        proc_name: "gw-0".into(),
                        ep_id: 1,
                        link_addr: None,
                    },
                },
                &stash,
                "worker-0",
            )
            .expect("preprocess ok");
        let PreprocessOutcome::Job(job) = outcome else {
            panic!("expected Job");
        };
        assert_eq!(job.logprobs, Some(4));
        let extra: DeepSeekV41EngineExtra = DeepSeekV41EngineExtra::from_bytes(&job.engine_extra)
            .expect("decode DeepSeekV41EngineExtra");
        assert_eq!(extra.thinking_budget, Some(12));
        assert!(extra.starts_in_reasoning);
        assert_eq!(
            extra.thinking_end_token_id,
            Some(model.controls().thinking_end)
        );
        assert_eq!(extra.min_p, None);
        assert!(extra.constraint.is_some());
    }

    #[test]
    fn deepseek_v41_decode_policy_weights_local_prefix_above_small_kv_token_load_diff() {
        let mut policy = QosPolicy::default();
        let tier = TierId::new("fast");
        let mut d_cached = make_replica(
            21,
            2,
            ReplicaRole::Decode,
            Some("fast"),
            "deepseek_v41",
            TestReplicaLoad {
                max_seqs: 8,
                active_seqs: 1,
                queued_tokens: 0,
                free_kv_slots: 128,
            },
        );
        d_cached.load.active_kv_tokens = 100;
        let mut d_lighter = make_replica(
            22,
            1,
            ReplicaRole::Decode,
            Some("fast"),
            "deepseek_v41",
            TestReplicaLoad {
                max_seqs: 8,
                active_seqs: 1,
                queued_tokens: 0,
                free_kv_slots: 128,
            },
        );
        d_lighter.load.active_kv_tokens = 99;

        let job = DecodeJobView {
            req_id: ReqId(99),
            model_id: "deepseek_v41",
            tier: &tier,
            priority: 0,
            prompt_tokens: 10_240,
            max_new_tokens: 128,
            prefill_replica: None,
            prefill_node: NodeId(1),
            location: HandoffLocation::OnPrefillGpu,
            wait_time: Duration::ZERO,
            policy_meta: &[],
        };
        let decision = policy.schedule_decode(
            &job,
            &DecodeTierView {
                tier: &tier,
                replicas: &[&d_lighter, &d_cached],
                replica_local_prefix_pages: &[(ReplicaId(21), 160), (ReplicaId(22), 0)],
            },
        );
        assert_eq!(
            decision,
            DecodeDecision::Dispatch {
                replica_id: ReplicaId(21),
                decode_pages: policy.selection.decode_extra_pages,
            }
        );
    }
}
