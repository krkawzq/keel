use keel_engine_protocol::{
    Capabilities, Coverage, ExecMode, KindId, KvKindSpec, KvLayout, KvRankSpec, PROTOCOL_VERSION,
    PartSpec, SamplingParams,
};
use keel_protocol::{Envelope, Surface};
use keel_router::wire::{
    HostPoolRegistration, PreprocessWorkerInfo, RegisterNodeReq, ReplicaRegistration,
};
use keel_router::{IncarnationId, IngressReturn, PageKey, PreprocessedJob, ReqId, TierId};

pub fn test_caps(model_id: &str, max_seqs: u32) -> Capabilities {
    Capabilities {
        scheduling: Default::default(),
        replay: None,
        protocol_version: PROTOCOL_VERSION,
        engine_name: "test-engine".into(),
        build_id: "test".into(),
        model_id: model_id.into(),
        cache_compat: format!("{:032x}", 0x1234u128),
        page_tokens: 16,
        vocab_size: 32000,
        max_seqs,
        max_batch_tokens: 512,
        max_queue_depth: 4,
        modes: vec![ExecMode::Prefill, ExecMode::Decode, ExecMode::Mixed],
        features: Vec::new(),
        kv_kinds: vec![KvKindSpec {
            schema: Default::default(),
            id: KindId(0),
            name: "kv".into(),
            coverage: Coverage::EveryPage,
            ranks: vec![KvRankSpec {
                rank: 0,
                gpu_uuid: None,
                gpu_ordinal: Some(0),
                numa: Some(0),
                slot_bytes: 1024,
                parts: vec![PartSpec {
                    offset: 0,
                    len: 1024,
                }],
                layout: KvLayout::LayerMajor,
                part_ids: vec![],
                dtype: "u8".into(),
                packing: "plain".into(),
            }],
        }],
        buckets: Vec::new(),
        extensions: serde_json::Value::Null,
    }
}

pub fn make_job(req_id: u64, model_id: &str, tokens: Vec<u32>, keys: Vec<u128>) -> PreprocessedJob {
    PreprocessedJob {
        trace_id: 0,
        tokenizer_id: None,
        cache_domain: None,
        req_id: ReqId(req_id),
        model_id: model_id.into(),
        tier: TierId::new("fast"),
        priority: 0,
        tenant: b"t1".to_vec(),
        billing: Default::default(),
        usage_keys: Vec::new(),
        usage_seed: None,
        shared_page_keys: false,
        tokens,
        page_keys: keys.into_iter().map(PageKey).collect(),
        media_spans: Vec::new(),
        media_blobs: Vec::new(),
        sampling: SamplingParams::default(),
        max_new_tokens: 16,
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
        ingress: IngressReturn {
            proc_name: "gw-0".into(),
            ep_id: 1,
            link_addr: None,
        },
    }
}

pub fn register_req(
    proc_name: &str,
    preprocess: Option<PreprocessWorkerInfo>,
    host_pools: Vec<HostPoolRegistration>,
    replicas: Vec<ReplicaRegistration>,
) -> RegisterNodeReq {
    RegisterNodeReq {
        proc_name: proc_name.into(),
        control_ep: "node".into(),
        link_addr: None,
        transport_peer_addr: format!("192.0.2.1:{}", proc_name.len() + 9000),
        host_mem_bytes: 64 << 30,
        preprocess,
        host_pools,
        replicas,
        node_id: None,
        incarnation: IncarnationId::default(),
        assignment_generation: 0,
        frontier_pools: Vec::new(),
    }
}
