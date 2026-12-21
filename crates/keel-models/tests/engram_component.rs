use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use keel_engine::{
    AuxBuffer, AuxBufferHandle, ComponentError, ComponentHost, DefaultPolicy, Domain, ExtSink,
    IoCx, KvPool, KvPoolSpec, Layouts, LocalCache, MemberView, Notice, Output, Phase, Replica,
    ReplicaComponent, ReplicaConfig, ReplicaError, Request, SeqFacts, StepCx, StepFill,
    SubmittedStep,
};
use keel_engine_mock::{MockConfig, mock_binary_path};
use keel_engine_protocol::{
    BufferId, BufferPurpose, Capabilities, ExecMode, SamplingParams, SharedMapping, Ticket,
};
use keel_models::deepseek_v41::engram::{
    EngramComponent, EngramHasher, EngramHostClient, EngramHostServer, EngramLayoutConfig,
    EngramRowFormat, EngramTableStore, StepEngramRef,
};
use keel_render::FinishReason as StreamFinish;
use keel_transport::{Fabric, FabricConfig};
use parking_lot::Mutex;

#[derive(Default)]
struct TestOutput {
    tokens: Mutex<Vec<u32>>,
}

impl Output for TestOutput {
    fn append(&self, _epoch: u32, tokens: &[u32]) -> bool {
        self.tokens.lock().extend_from_slice(tokens);
        true
    }

    fn finish(&self, _epoch: u32, _reason: StreamFinish) -> bool {
        true
    }
}

struct FakeHost {
    caps: Capabilities,
    buffers: HashMap<BufferId, (BufferPurpose, AuxBufferHandle)>,
    external_buffers: HashMap<BufferId, (BufferPurpose, usize, std::os::fd::OwnedFd)>,
    next_id: u32,
    prefill_held: bool,
}

impl FakeHost {
    fn new(max_queue_depth: u32, declared_features: &[&str]) -> Self {
        Self {
            caps: Capabilities {
                scheduling: Default::default(),
                replay: None,
                protocol_version: 0,
                engine_name: "fake".into(),
                build_id: "fake".into(),
                model_id: "fake".into(),
                cache_compat: "0".repeat(32),
                page_tokens: 4,
                vocab_size: 256,
                max_seqs: 8,
                max_batch_tokens: 256,
                max_queue_depth,
                modes: vec![
                    ExecMode::Prefill,
                    ExecMode::ChunkedPrefill,
                    ExecMode::Decode,
                    ExecMode::Mixed,
                    ExecMode::SpecDraft,
                    ExecMode::SpecVerify,
                ],
                features: declared_features.iter().map(|s| (*s).to_string()).collect(),
                kv_kinds: Vec::new(),
                buckets: Vec::new(),
                extensions: serde_json::Value::Null,
            },
            buffers: HashMap::new(),
            external_buffers: HashMap::new(),
            next_id: 1,
            prefill_held: false,
        }
    }
}

use keel_engine::planning::InputSource;
impl ComponentHost for FakeHost {
    fn prefill_submission_held(&self) -> bool {
        self.prefill_held
    }
    fn schema_id(&self, d: &keel_engine_protocol::ExtensionDescriptor) -> Option<u16> {
        match d.name.as_str() {
            "engram" => Some(31),
            "engram_async_worker" => Some(32),
            "engram_async_decode" => Some(33),
            _ => None,
        }
    }
    fn caps(&self) -> &Capabilities {
        &self.caps
    }

    fn alloc_buffer(
        &mut self,
        purpose: BufferPurpose,
        byte_len: usize,
    ) -> Result<AuxBuffer, ComponentError> {
        let buf_id = self.next_buffer_id();
        let (mapping, fd) =
            SharedMapping::create(c"keel-engram-test-buf", byte_len).map_err(|e| {
                ComponentError::Host {
                    reason: e.to_string(),
                }
            })?;
        self.buffers.insert(
            buf_id,
            (
                purpose,
                AuxBufferHandle {
                    mapping: Arc::new(mapping),
                    fd: Arc::new(fd),
                },
            ),
        );
        Ok(AuxBuffer {
            buf_id,
            len: byte_len,
        })
    }

    fn attach_external_buffer(
        &mut self,
        purpose: BufferPurpose,
        byte_len: usize,
        fd: std::os::fd::OwnedFd,
    ) -> Result<AuxBuffer, ComponentError> {
        let buf_id = self.next_buffer_id();
        self.external_buffers
            .insert(buf_id, (purpose, byte_len, fd));
        Ok(AuxBuffer {
            buf_id,
            len: byte_len,
        })
    }

    fn detach_buffer(&mut self, buf_id: BufferId) {
        self.buffers.remove(&buf_id);
        self.external_buffers.remove(&buf_id);
    }

    fn next_buffer_id(&mut self) -> BufferId {
        let id = BufferId(self.next_id);
        self.next_id += 1;
        id
    }

    fn aux_buffer(&self, buf_id: BufferId) -> Option<AuxBufferHandle> {
        self.buffers.get(&buf_id).map(|(_, h)| h.clone())
    }
}

#[derive(Default)]
struct CaptureSink {
    step_records: Vec<(u16, Vec<u8>)>,
}

impl ExtSink for CaptureSink {
    fn push_step_record(&mut self, magic: u16, payload: &[u8]) -> Result<u32, ComponentError> {
        let off = self
            .step_records
            .iter()
            .map(|(_, p)| p.len())
            .sum::<usize>();
        self.step_records.push((magic, payload.to_vec()));
        Ok(off as u32)
    }

    fn push_member_record(
        &mut self,
        _slot: u32,
        _magic: u16,
        _payload: &[u8],
    ) -> Result<(u32, u32), ComponentError> {
        Ok((0, 0))
    }
}

fn drive_replica_until<T>(
    replica: &mut Replica,
    timeout: Duration,
    mut check: impl FnMut(Vec<Notice>) -> Option<T>,
) -> T {
    let start = Instant::now();
    loop {
        replica.poll();
        let notices = replica.take_notices();
        if let Some(v) = check(notices) {
            return v;
        }
        assert!(start.elapsed() < timeout, "replica timed out");
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn open_replica_with_engram(
    cfg: MockConfig,
    policy: DefaultPolicy,
    engram_client: EngramHostClient,
    format: EngramRowFormat,
    staging_bytes: usize,
) -> Replica {
    let mut cfg = cfg;
    cfg.extensions = keel_models::deepseek_v41::engram::schemas(false);
    let mut client =
        keel_engine::SessionDriver::step(cfg.spawn(mock_binary_path()).expect("spawn mock engine"))
            .unwrap();
    let fabric = Fabric::new(FabricConfig::default()).expect("fabric");
    let cache = Arc::new(LocalCache::new(Domain::of(client.capabilities())));
    let layouts = Arc::new(Layouts::default());
    let kv_pool = KvPool::alloc_and_attach(
        &fabric,
        cache.as_ref(),
        &layouts,
        &mut client,
        &KvPoolSpec {
            every_page_slots: 64,
            handoff_slots: if cfg.has_handoff { 8 } else { 0 },
            ..KvPoolSpec::default()
        },
    )
    .expect("alloc kv pool");
    Replica::builder(
        client,
        kv_pool,
        cache,
        fabric,
        layouts,
        Box::new(policy),
        ReplicaConfig::default(),
    )
    .component(EngramComponent::new(engram_client, format, staging_bytes))
    .build()
    .expect("build replica with engram component")
}

#[test]
fn engram_component_skips_use_draft_buffer_without_draft_tokens_and_uses_replayed_offset() {
    let cfg = EngramLayoutConfig {
        layer_ids: vec![1],
        num_embeddings: vec![2048],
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
        "keel-models-engram-unit-{}.sock",
        std::process::id()
    ));
    let server = EngramHostServer::start(&uds, store.clone()).expect("start engram server");
    let client = EngramHostClient::connect(&uds).expect("connect engram client");

    let mut host = FakeHost::new(4, &["vendor.deepseek_v41.engram_async_worker"]);
    let mut comp = EngramComponent::new(client, EngramRowFormat::PackedFp8E8m0, 256 * 1024);
    comp.attach(&mut host).expect("attach engram component");
    assert!(comp.requires_host_draft(host.caps()));

    let (purpose, staging) = host
        .buffers
        .get(&BufferId(1))
        .expect("engram staging buffer allocated");
    assert_eq!(purpose, &BufferPurpose::new("engram-staging"));
    let staging = staging.clone();

    // Replayed prompt: original 4 tokens + 2 replayed emitted tokens [50, 51] in req.tokens,
    // plus 1 newly emitted token [52] after re-prefill.
    let prompt = [10, 11, 12, 13, 50, 51];
    let emitted = [50, 51, 52];
    let seqs = [SeqFacts {
        epoch: 0,
        req: 7,
        phase: Phase::Running,
        committed: 7,
        upper: 7,
        in_flight: 0,
        prompt: &prompt,
        emitted: &emitted,
        replayed_emitted_len: 2,
        draft_tokens: &[],
        media: &[],
        last_prefill_chunk: 0,
        has_handoff_resume: false,
        lookahead_blocked: false,
        queued: false,
    }];

    // SpecVerify with UseDraftBuffer and empty draft_tokens must skip host Engram cleanly.
    let verify_members = [MemberView {
        slot: 0,
        req: 7,
        position: 7,
        tokens_offset: 0,
        tokens_len: 0,
        input_source: InputSource::UseDraftBuffer,
        spec_width: 2,
    }];
    let mut verify_sink = CaptureSink::default();
    let mut verify_cx = StepCx {
        host: &host,
        ext: &mut verify_sink,
        mode: ExecMode::SpecVerify,
        members: &verify_members,
        tokens: &[],
        seqs: &seqs,
    };
    assert_eq!(
        comp.fill_step(&mut verify_cx).expect("skip verify"),
        StepFill::Ready
    );
    assert!(verify_sink.step_records.is_empty());

    // Decode at position 7 (prompt_len=6, replayed_emitted_len=2, emitted=[50, 51, 52]):
    // lookback must be [pos6=52, pos5=51, pos4=50] (NOT [50, 51, 50]).
    // Async path: first fill_step submits over UDS and returns Pending; after the component fd
    // becomes readable and on_ready drains the reply, the retry returns Ready and emits KENG.
    let decode_members = [MemberView {
        slot: 0,
        req: 7,
        position: 7,
        tokens_offset: 0,
        tokens_len: 0,
        input_source: InputSource::UseLastSampled,
        spec_width: 0,
    }];
    let fill_async = |comp: &mut EngramComponent, host: &mut FakeHost| -> CaptureSink {
        let mut sink = CaptureSink::default();
        let first = {
            let mut cx = StepCx {
                host: &*host,
                ext: &mut sink,
                mode: ExecMode::Decode,
                members: &decode_members,
                tokens: &[],
                seqs: &seqs,
            };
            comp.fill_step(&mut cx).expect("submit async decode")
        };
        assert_eq!(first, StepFill::Pending);
        assert!(sink.step_records.is_empty());

        let fds = comp.fds();
        assert_eq!(fds.len(), 1);
        let start = Instant::now();
        loop {
            let mut pfd = libc::pollfd {
                fd: fds[0],
                events: libc::POLLIN,
                revents: 0,
            };
            // SAFETY: poll live engram UDS fd.
            let _ = unsafe { libc::poll(&mut pfd, 1, 50) };
            comp.on_ready(&mut IoCx { host });
            let status = {
                let mut cx = StepCx {
                    host: &*host,
                    ext: &mut sink,
                    mode: ExecMode::Decode,
                    members: &decode_members,
                    tokens: &[],
                    seqs: &seqs,
                };
                comp.fill_step(&mut cx).expect("retry async decode")
            };
            if status == StepFill::Ready {
                return sink;
            }
            assert!(
                start.elapsed() < Duration::from_secs(3),
                "timed out waiting for async engram reply"
            );
        }
    };

    let decode_sink = fill_async(&mut comp, &mut host);
    assert_eq!(decode_sink.step_records.len(), 1);
    let engram_ref =
        StepEngramRef::decode_payload(&decode_sink.step_records[0].1).expect("decode KENG");
    let actual_rows = unsafe {
        std::slice::from_raw_parts(
            staging
                .mapping
                .ptr()
                .as_ptr()
                .add(engram_ref.rows_offset as usize),
            engram_ref.rows_byte_len as usize,
        )
    };
    let mut expected_rows = vec![0u8; engram_ref.rows_byte_len as usize];
    let mut expected_mask = vec![0u8; 1];
    store
        .gather_batch_into(
            EngramRowFormat::PackedFp8E8m0,
            &[0, 1],
            &[7],
            &[52, 51, 50],
            &[52],
            &mut expected_rows,
            &mut expected_mask,
        )
        .expect("expected gather");
    assert_eq!(actual_rows, expected_rows.as_slice());

    // Verify `on_not_submitted` retains the completed lookup slot for immediate zero-overhead
    // reuse on the next `fill_step` without re-issuing a UDS lookup.
    comp.on_not_submitted();
    let mut second_sink = CaptureSink::default();
    let second_status = {
        let mut cx = StepCx {
            host: &host,
            ext: &mut second_sink,
            mode: ExecMode::Decode,
            members: &decode_members,
            tokens: &[],
            seqs: &seqs,
        };
        comp.fill_step(&mut cx)
            .expect("reuse after on_not_submitted")
    };
    assert_eq!(second_status, StepFill::Ready);
    let second_ref =
        StepEngramRef::decode_payload(&second_sink.step_records[0].1).expect("decode KENG");
    assert_eq!(
        second_ref.rows_offset, engram_ref.rows_offset,
        "on_not_submitted must keep ring slot cursor at slot 0"
    );
    comp.on_submitted(&SubmittedStep {
        ticket: Ticket(1),
        members: &decode_members,
    });

    let mut seqs = seqs;
    seqs[0].draft_tokens = &[53, 54];
    let mut verify_sink = CaptureSink::default();
    assert_eq!(
        comp.fill_step(&mut StepCx {
            host: &host,
            ext: &mut verify_sink,
            mode: ExecMode::SpecVerify,
            members: &verify_members,
            tokens: &[],
            seqs: &seqs,
        })
        .expect("stage Verify without exported tables"),
        StepFill::Pending
    );

    comp.detach(&mut host);
    server.stop();
}

#[test]
fn engram_slot_overflow_fails_only_affected_seq_and_keeps_replica_alive() {
    let ecfg = EngramLayoutConfig {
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
    let hasher = EngramHasher::from_config(ecfg).expect("hasher");
    let store = Arc::new(EngramTableStore::synthetic(hasher, 1));
    let uds = std::env::temp_dir().join(format!(
        "keel-models-engram-overflow-{}.sock",
        std::process::id()
    ));
    let server = EngramHostServer::start(&uds, store).expect("start engram server");
    let engram_client = EngramHostClient::connect(&uds).expect("connect engram client");

    // Allocate exactly 4096 bytes per ring slot:
    // Per token = 2 layers * 6 cols * 66 bytes = 792 bytes:
    // - 10 tokens -> 7920 bytes > 4096 (must fail ONLY req 80, keeping replica alive!)
    // - 4 tokens  -> 3168 bytes + 64 mask <= 4096 (must succeed right after!)
    let cfg = MockConfig {
        page_tokens: 4,
        has_boundary: false,
        has_handoff: false,
        ..MockConfig::default()
    };
    let ring_slots = (cfg.max_queue_depth as usize).max(1) + 1;
    let mut replica = open_replica_with_engram(
        cfg,
        DefaultPolicy::default(),
        engram_client,
        EngramRowFormat::PackedFp8E8m0,
        ring_slots * 4096,
    );
    assert!(replica.sched_metrics().host_draft_required);

    let big_out = Arc::new(TestOutput::default());
    replica
        .submit(Request {
            id: 80,
            tokens: vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            media: Vec::new(),
            sampling: SamplingParams::default(),
            max_new_tokens: 2,
            priority: 0,
            tenant: b"t".to_vec(),
            extra: Vec::new(),
            top_logprobs: None,
            output: big_out,
        })
        .expect("submit big_req");

    let err = drive_replica_until(&mut replica, Duration::from_secs(3), |notices| {
        for n in notices {
            match n {
                Notice::Failed { id: 80, error, .. } => return Some(error),
                Notice::Dead { reason, .. } => {
                    panic!("engram slot overflow must not kill replica: {reason}")
                }
                _ => {}
            }
        }
        None
    });
    assert!(
        matches!(err, ReplicaError::Aux(_)),
        "unexpected error: {err}"
    );

    // Replica remains healthy and completes a smaller request normally.
    let ok_out = Arc::new(TestOutput::default());
    replica
        .submit(Request {
            id: 81,
            tokens: vec![1, 2, 3, 4],
            media: Vec::new(),
            sampling: SamplingParams::default(),
            max_new_tokens: 2,
            priority: 0,
            tenant: b"t".to_vec(),
            extra: Vec::new(),
            top_logprobs: None,
            output: ok_out.clone(),
        })
        .expect("submit ok_req");

    drive_replica_until(&mut replica, Duration::from_secs(3), |notices| {
        for n in notices {
            match n {
                Notice::Finished { id: 81, .. } => return Some(()),
                Notice::Failed { id: 81, error, .. } => panic!("ok_req failed: {error}"),
                Notice::Dead { reason, .. } => panic!("replica died unexpectedly: {reason}"),
                _ => {}
            }
        }
        None
    });
    assert_eq!(ok_out.tokens.lock().len(), 2);

    replica.shutdown(false);
    server.stop();
}

#[test]
fn engram_prefill_prefetch_and_chunked_lookahead_run_with_engram_attached() {
    let ecfg = EngramLayoutConfig {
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
    let hasher = EngramHasher::from_config(ecfg).expect("hasher");
    let store = Arc::new(EngramTableStore::synthetic(hasher, 2));
    let uds = std::env::temp_dir().join(format!(
        "keel-models-engram-prefetch-{}.sock",
        std::process::id()
    ));
    let server = EngramHostServer::start(&uds, store).expect("start engram server");
    let engram_client = EngramHostClient::connect(&uds).expect("connect engram client");

    let cfg = MockConfig {
        page_tokens: 4,
        max_queue_depth: 4,
        has_boundary: false,
        has_handoff: false,
        ..MockConfig::default()
    };
    let policy = DefaultPolicy {
        prefill_chunk: 4,
        lookahead: true,
        ..Default::default()
    };
    let mut replica = open_replica_with_engram(
        cfg,
        policy,
        engram_client,
        EngramRowFormat::PackedFp8E8m0,
        256 * 1024,
    );

    let out = Arc::new(TestOutput::default());
    replica
        .submit(Request {
            id: 700,
            tokens: (1..=12).collect(), // 3 prefill chunks of 4 tokens
            media: Vec::new(),
            sampling: SamplingParams::default(),
            max_new_tokens: 3,
            priority: 0,
            tenant: b"t".to_vec(),
            extra: Vec::new(),
            top_logprobs: None,
            output: out.clone(),
        })
        .expect("submit chunked req");

    drive_replica_until(&mut replica, Duration::from_secs(5), |notices| {
        notices
            .into_iter()
            .find(|n| matches!(n, Notice::Finished { id: 700, .. }))
    });
    assert_eq!(out.tokens.lock().len(), 3);

    replica.shutdown(false);
    server.stop();
}

#[test]
fn engram_component_on_not_submitted_preserves_prefetched_and_step_slots() {
    use keel_engine::IdleCx;

    let cfg = EngramLayoutConfig {
        layer_ids: vec![1],
        num_embeddings: vec![2048],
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
        "keel-models-engram-not-submitted-{}.sock",
        std::process::id()
    ));
    let server = EngramHostServer::start(&uds, store).expect("start engram server");
    let client = EngramHostClient::connect(&uds).expect("connect engram client");

    let mut host = FakeHost::new(4, &[]);
    let mut comp = EngramComponent::new(client, EngramRowFormat::PackedFp8E8m0, 256 * 1024);
    comp.attach(&mut host).expect("attach");

    let prompt = [10u32, 11, 12, 13];
    let seqs = [SeqFacts {
        epoch: 0,
        req: 42,
        phase: Phase::Prefill { next: 0 },
        committed: 0,
        upper: 0,
        in_flight: 0,
        prompt: &prompt,
        emitted: &[],
        replayed_emitted_len: 0,
        draft_tokens: &[],
        media: &[],
        last_prefill_chunk: 4,
        has_handoff_resume: false,
        lookahead_blocked: false,
        queued: false,
    }];

    // 1. Trigger idle prefetch for the upcoming prefill chunk, then wait until reply arrives.
    comp.on_idle(&IdleCx {
        host: &host,
        seqs: &seqs,
    });
    let members = [MemberView {
        req: 42,
        slot: 0,
        input_source: InputSource::Tokens,
        spec_width: 0,
        position: 0,
        tokens_offset: 0,
        tokens_len: 4,
    }];

    let deadline = Instant::now() + Duration::from_secs(3);
    let first_ref = loop {
        comp.on_ready(&mut IoCx { host: &mut host });
        let mut sink = CaptureSink::default();
        let mut cx = StepCx {
            host: &host,
            ext: &mut sink,
            mode: ExecMode::Prefill,
            members: &members,
            tokens: &prompt,
            seqs: &seqs,
        };
        if comp.fill_step(&mut cx).expect("fill_step") == StepFill::Ready {
            assert_eq!(sink.step_records.len(), 1);
            assert_eq!(sink.step_records[0].0, 31);
            break StepEngramRef::decode_payload(&sink.step_records[0].1).expect("decode ref");
        }
        assert!(Instant::now() < deadline, "timed out waiting for prefetch");
        std::thread::sleep(Duration::from_millis(2));
    };

    // Simulate backpressure / unsubmitted batch: `on_not_submitted` must preserve the
    // prefetched entry so the very next `fill_step` returns Ready immediately with the
    // exact same staging offsets and zero re-lookup!
    comp.on_not_submitted();
    let mut sink2 = CaptureSink::default();
    let mut cx2 = StepCx {
        host: &host,
        ext: &mut sink2,
        mode: ExecMode::Prefill,
        members: &members,
        tokens: &prompt,
        seqs: &seqs,
    };
    assert_eq!(
        comp.fill_step(&mut cx2)
            .expect("reuse after on_not_submitted"),
        StepFill::Ready
    );
    let reused_ref =
        StepEngramRef::decode_payload(&sink2.step_records[0].1).expect("decode reused ref");
    assert_eq!(reused_ref, first_ref);

    // Once `on_submitted` confirms delivery, the prefetched entry is consumed into `flights`.
    comp.on_submitted(&SubmittedStep {
        ticket: Ticket(1),
        members: &members,
    });

    // 2. Same guarantee for `pending_step` (decode path):
    let mut decode_seqs = [SeqFacts {
        epoch: 0,
        req: 42,
        phase: Phase::Running,
        committed: 4,
        upper: 4,
        in_flight: 0,
        prompt: &prompt,
        emitted: &[55],
        replayed_emitted_len: 0,
        draft_tokens: &[],
        media: &[],
        last_prefill_chunk: 0,
        has_handoff_resume: false,
        lookahead_blocked: false,
        queued: false,
    }];
    let decode_members = [MemberView {
        req: 42,
        slot: 0,
        input_source: InputSource::UseLastSampled,
        spec_width: 0,
        position: 4,
        tokens_offset: 0,
        tokens_len: 0,
    }];
    let deadline2 = Instant::now() + Duration::from_secs(3);
    let decode_ref = loop {
        comp.on_ready(&mut IoCx { host: &mut host });
        let mut sink = CaptureSink::default();
        let mut cx = StepCx {
            host: &host,
            ext: &mut sink,
            mode: ExecMode::Decode,
            members: &decode_members,
            tokens: &[],
            seqs: &decode_seqs,
        };
        if comp.fill_step(&mut cx).expect("decode fill_step") == StepFill::Ready {
            break StepEngramRef::decode_payload(&sink.step_records[0].1).expect("decode step ref");
        }
        assert!(
            Instant::now() < deadline2,
            "timed out waiting for step lookup"
        );
        std::thread::sleep(Duration::from_millis(2));
    };
    comp.on_not_submitted();
    let mut sink3 = CaptureSink::default();
    let mut cx3 = StepCx {
        host: &host,
        ext: &mut sink3,
        mode: ExecMode::Decode,
        members: &decode_members,
        tokens: &[],
        seqs: &decode_seqs,
    };
    assert_eq!(
        comp.fill_step(&mut cx3).expect("reuse pending_step"),
        StepFill::Ready
    );
    assert_eq!(
        StepEngramRef::decode_payload(&sink3.step_records[0].1).expect("decode reused step ref"),
        decode_ref
    );

    comp.on_not_submitted();
    decode_seqs[0].epoch += 1;
    let mut retry = CaptureSink::default();
    let mut cx = StepCx {
        host: &host,
        ext: &mut retry,
        mode: ExecMode::Decode,
        members: &decode_members,
        tokens: &[],
        seqs: &decode_seqs,
    };
    assert_eq!(comp.fill_step(&mut cx).unwrap(), StepFill::Pending);
    assert!(retry.step_records.is_empty());

    // Detach cleanly releases staging on both host and EngramHostServer.
    comp.detach(&mut host);
    assert!(host.buffers.is_empty());
    server.stop();
}

#[test]
fn engram_table_store_loads_model_layers_prefix_from_safetensors() {
    use std::io::Write;

    let head_dim = 64usize;
    let num_emb = 2048usize;
    let scale_cols = head_dim / 32;
    let w_bytes = num_emb * head_dim;
    let s_bytes = num_emb * scale_cols;

    let dir = std::env::temp_dir().join(format!("keel-engram-model-prefix-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp model dir");

    let header = serde_json::json!({
        "model.layers.1.engram.embed.weight": {
            "dtype": "F8_E4M3",
            "shape": [num_emb, head_dim],
            "data_offsets": [0, w_bytes],
        },
        "model.layers.1.engram.embed.scale": {
            "dtype": "U8",
            "shape": [num_emb, scale_cols],
            "data_offsets": [w_bytes, w_bytes + s_bytes],
        }
    });
    let hdr_bytes = serde_json::to_vec(&header).expect("serialize header");
    let shard_path = dir.join("model-00001-of-00001.safetensors");
    let mut file = std::fs::File::create(&shard_path).expect("create safetensors shard");
    file.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
        .expect("write hdr len");
    file.write_all(&hdr_bytes).expect("write hdr");
    file.write_all(&vec![0x3Cu8; w_bytes])
        .expect("write weight");
    file.write_all(&vec![0x7Fu8; s_bytes]).expect("write scale");
    file.flush().expect("flush shard");

    let cfg = EngramLayoutConfig {
        layer_ids: vec![1],
        num_embeddings: vec![num_emb],
        max_ngram_size: 4,
        n_heads: 2,
        head_dim,
        engram_vocab_size: 200,
        compressed_vocab_size: 128,
        pad_token_id: 0,
        dead_token_ids: Vec::new(),
        token_map: (0..256).map(|i| i % 128).collect(),
        multipliers: Vec::new(),
    };
    let hasher = EngramHasher::from_config(cfg).expect("hasher");
    let resident = EngramTableStore::resident_for_checkpoint(hasher.clone(), &dir, &dir, 1)
        .expect("load Engram tables into host memory");
    let store = EngramTableStore::from_safetensors_dir(hasher, &dir, 1)
        .expect("load model.layers.* safetensors shard");
    assert_eq!(store.total_table_bytes(), (w_bytes + s_bytes) as u64);
    assert_eq!(resident.total_table_bytes(), store.total_table_bytes());
    drop(store);
    file.set_len(0).expect("release source payload");
    assert_eq!(resident.layers[0].weight_row(num_emb - 1), &[0x3C; 64]);
    assert_eq!(resident.layers[0].scale_row(num_emb - 1), &[0x7F; 2]);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn engram_coalescing_issues_only_the_final_multi_member_prefetch_and_exports_record272() {
    let cfg = EngramLayoutConfig {
        layer_ids: vec![1, 14],
        num_embeddings: vec![2048, 2048],
        max_ngram_size: 4,
        n_heads: 2,
        head_dim: 256,
        engram_vocab_size: 200,
        compressed_vocab_size: 128,
        pad_token_id: 0,
        dead_token_ids: Vec::new(),
        token_map: (0..256).map(|i| i % 128).collect(),
        multipliers: Vec::new(),
    };
    let hasher = EngramHasher::from_config(cfg).expect("hasher");
    let store = Arc::new(EngramTableStore::synthetic(hasher, 2));
    let uds = std::env::temp_dir().join(format!(
        "keel-models-engram-rec272-multi-{}.sock",
        std::process::id()
    ));
    let server = EngramHostServer::start(&uds, store).expect("start engram server");
    let client = EngramHostClient::connect(&uds).expect("connect engram client");

    // 1. Declaring `engram_async_worker` with `head_dim == 256` auto-exports read-only sealed
    //    Record272 SHM layer tables (`engram-table-record272-l{layer_id}`) and sets
    //    `requires_host_draft == false` for SpecDraft -> SpecVerify pipelining.
    let mut host = FakeHost::new(4, &["vendor.deepseek_v41.engram_async_worker"]);
    let mut comp = EngramComponent::new(client, EngramRowFormat::PackedFp8E8m0, 2 << 20);
    comp.attach(&mut host)
        .expect("attach with Record272 export");
    assert!(
        !comp.requires_host_draft(host.caps()),
        "engram_async_worker must disable host-draft stall"
    );
    let mut purposes: Vec<String> = host
        .external_buffers
        .values()
        .map(|(p, _, _)| p.as_str().to_owned())
        .collect();
    purposes.sort();
    assert_eq!(
        purposes,
        vec![
            "engram-table-record272-l1".to_string(),
            "engram-table-record272-l14".to_string(),
        ]
    );

    // 2. Multi-member prefill batch prefetch: two active prefill sequences (4 + 6 = 10 tokens)
    //    are prefetched together during `on_idle` and consumed immediately by `fill_step`.
    let prompt_a = [10u32, 11, 12, 13];
    let prompt_b = [20u32, 21, 22, 23, 24, 25];
    let seqs = [
        SeqFacts {
            epoch: 0,
            req: 101,
            phase: Phase::Prefill { next: 0 },
            committed: 0,
            upper: 0,
            in_flight: 0,
            prompt: &prompt_a,
            emitted: &[],
            replayed_emitted_len: 0,
            draft_tokens: &[],
            media: &[],
            last_prefill_chunk: 0,
            has_handoff_resume: false,
            lookahead_blocked: false,
            queued: false,
        },
        SeqFacts {
            epoch: 0,
            req: 102,
            phase: Phase::Prefill { next: 0 },
            committed: 0,
            upper: 0,
            in_flight: 0,
            prompt: &prompt_b,
            emitted: &[],
            replayed_emitted_len: 0,
            draft_tokens: &[],
            media: &[],
            last_prefill_chunk: 0,
            has_handoff_resume: false,
            lookahead_blocked: false,
            queued: false,
        },
    ];
    host.prefill_held = true;
    for count in 1..=seqs.len() {
        comp.on_idle(&keel_engine::IdleCx {
            host: &host,
            seqs: &seqs[..count],
        });
        assert!(
            comp.next_deadline().is_none(),
            "held wave must not issue a UDS lookup"
        );
    }
    host.prefill_held = false;
    comp.on_idle(&keel_engine::IdleCx {
        host: &host,
        seqs: &seqs,
    });
    assert!(comp.next_deadline().is_some());
    let mut combined_tokens = Vec::new();
    combined_tokens.extend_from_slice(&prompt_a);
    combined_tokens.extend_from_slice(&prompt_b);
    let members = [
        MemberView {
            req: 101,
            slot: 0,
            input_source: InputSource::Tokens,
            spec_width: 0,
            position: 0,
            tokens_offset: 0,
            tokens_len: 4,
        },
        MemberView {
            req: 102,
            slot: 1,
            input_source: InputSource::Tokens,
            spec_width: 0,
            position: 0,
            tokens_offset: 4,
            tokens_len: 6,
        },
    ];

    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        comp.on_ready(&mut IoCx { host: &mut host });
        let mut sink = CaptureSink::default();
        let mut cx = StepCx {
            host: &host,
            ext: &mut sink,
            mode: ExecMode::Prefill,
            members: &members,
            tokens: &combined_tokens,
            seqs: &seqs,
        };
        if comp.fill_step(&mut cx).expect("multi-member fill_step") == StepFill::Ready {
            assert_eq!(sink.step_records.len(), 1);
            let r = StepEngramRef::decode_payload(&sink.step_records[0].1).expect("decode ref");
            assert_eq!(r.num_tokens, 10);
            break;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for multi-member prefetch"
        );
        std::thread::sleep(Duration::from_millis(2));
    }

    comp.detach(&mut host);
    assert!(
        host.external_buffers.is_empty(),
        "detach must release exported Record272 buffers"
    );
    server.stop();
}

#[test]
fn engram_async_worker_pipelines_spec_draft_verify_with_zero_uds_and_clean_cancel() {
    let cfg = EngramLayoutConfig {
        layer_ids: vec![1, 14],
        num_embeddings: vec![2048, 2048],
        max_ngram_size: 4,
        n_heads: 2,
        head_dim: 256,
        engram_vocab_size: 200,
        compressed_vocab_size: 128,
        pad_token_id: 0,
        dead_token_ids: Vec::new(),
        token_map: (0..256).map(|i| i % 128).collect(),
        multipliers: Vec::new(),
    };
    let hasher = EngramHasher::from_config(cfg).expect("hasher");
    let store = Arc::new(EngramTableStore::synthetic(hasher, 2));
    let uds = std::env::temp_dir().join(format!(
        "keel-models-engram-async-spec-{}.sock",
        std::process::id()
    ));
    let server = EngramHostServer::start(&uds, store).expect("start engram server");

    // 1. Unit check: under `engram_async_worker`, `fill_step` for `SpecVerify` returns `Ready`
    //    immediately with ZERO UDS lookup and ZERO `KENG` record even when `draft_tokens` are
    //    already populated on the host.
    let client = EngramHostClient::connect(&uds).expect("connect engram client");
    let mut host = FakeHost::new(4, &["vendor.deepseek_v41.engram_async_worker"]);
    let mut comp = EngramComponent::new(client, EngramRowFormat::PackedFp8E8m0, 2 << 20);
    comp.attach(&mut host).expect("attach");

    let prompt = [10u32, 11, 12, 13];
    let emitted = [42u32];
    let draft = [43u32, 44, 45];
    let seqs = [SeqFacts {
        epoch: 0,
        req: 1,
        phase: Phase::Running,
        committed: 5,
        upper: 5,
        in_flight: 1,
        prompt: &prompt,
        emitted: &emitted,
        replayed_emitted_len: 0,
        draft_tokens: &draft,
        media: &[],
        last_prefill_chunk: 0,
        has_handoff_resume: false,
        lookahead_blocked: false,
        queued: false,
    }];
    let members = [MemberView {
        req: 1,
        slot: 0,
        input_source: InputSource::UseDraftBuffer,
        spec_width: 3,
        position: 5,
        tokens_offset: 0,
        tokens_len: 0,
    }];
    let mut sink = CaptureSink::default();
    let mut orphan = StepCx {
        host: &host,
        ext: &mut sink,
        mode: ExecMode::SpecVerify,
        members: &members,
        tokens: &[],
        seqs: &[],
    };
    assert!(comp.fill_step(&mut orphan).is_err());
    assert!(sink.step_records.is_empty());
    let fill = comp
        .fill_step(&mut StepCx {
            host: &host,
            ext: &mut sink,
            mode: ExecMode::SpecVerify,
            members: &members,
            tokens: &[],
            seqs: &seqs,
        })
        .expect("async worker SpecVerify fill_step");
    assert_eq!(fill, StepFill::Ready);
    assert!(
        sink.step_records.iter().all(|(magic, _)| *magic != 31),
        "engram_async_worker SpecVerify must bypass UDS staging and emit zero KENG records"
    );
    assert!(
        sink.step_records.iter().any(|(magic, _)| *magic == 32),
        "engram_async_worker SpecVerify with exported Record272 tables must emit KELB lookback record"
    );
    let mut seqs = seqs;
    seqs[0].in_flight = 0;
    seqs[0].committed = 4;
    seqs[0].upper = 4;
    let decode_members = [MemberView {
        req: 1,
        slot: 0,
        input_source: InputSource::UseLastSampled,
        spec_width: 0,
        position: 4,
        tokens_offset: 0,
        tokens_len: 0,
    }];
    let mut decode_sink = CaptureSink::default();
    let mut decode = |host: &FakeHost| {
        comp.fill_step(&mut StepCx {
            host,
            ext: &mut decode_sink,
            mode: ExecMode::Decode,
            members: &decode_members,
            tokens: &[],
            seqs: &seqs,
        })
        .unwrap()
    };
    host.caps
        .features
        .push("vendor.deepseek_v41.engram_async_decode".into());
    assert_eq!(decode(&host), StepFill::Ready);
    host.caps.features.pop();
    assert_eq!(decode(&host), StepFill::Pending);
    let expected: Vec<_> = [3i32, 1, 13, 12, 11, 42]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();
    assert_eq!(decode_sink.step_records, [(32, expected)]);
    comp.detach(&mut host);

    // 2. End-to-end Replica + MockEngine with `engram_async_worker`: verify Depth-2 back-to-back
    //    SpecDraft -> SpecVerify pipelining (gap_d2v_ema_us == 0, spec_pipeline_depth_max >= 2)
    //    and clean mid-batch cancellation without slot leaks or deadlocks.
    let mock_cfg = MockConfig {
        page_tokens: 4,
        max_seqs: 8,
        max_batch_tokens: 128,
        max_queue_depth: 4,
        has_boundary: false,
        has_handoff: false,
        extra_features: vec!["engram_async_worker".into()],
        ..MockConfig::default()
    };

    let mut mock_cfg = mock_cfg;
    mock_cfg.extensions = keel_models::deepseek_v41::engram::schemas(true);
    let mut engine_client =
        keel_engine::SessionDriver::step(mock_cfg.spawn(mock_binary_path()).unwrap()).unwrap();
    let fabric = Fabric::new(FabricConfig::default()).expect("fabric");
    let cache = Arc::new(LocalCache::new(Domain::of(engine_client.capabilities())));
    let layouts = Arc::new(Layouts::default());
    let kv_pool = KvPool::alloc_and_attach(
        &fabric,
        cache.as_ref(),
        &layouts,
        &mut engine_client,
        &KvPoolSpec {
            every_page_slots: 64,
            boundary_slots: 0,
            handoff_slots: 0,
            ..KvPoolSpec::default()
        },
    )
    .expect("kv pool");

    let engram_client = EngramHostClient::connect(&uds).expect("connect engram client 2");
    let engram_comp = EngramComponent::new(engram_client, EngramRowFormat::PackedFp8E8m0, 2 << 20);
    let policy = DefaultPolicy {
        spec_width: 3,
        lookahead: true,
        ..Default::default()
    };
    let mut replica = Replica::builder(
        engine_client,
        kv_pool,
        cache,
        fabric,
        layouts,
        Box::new(policy),
        ReplicaConfig::default(),
    )
    .component(engram_comp)
    .build()
    .expect("build replica");
    let initial_free = replica.free_seq_slots();

    let out1 = Arc::new(TestOutput::default());
    let out2 = Arc::new(TestOutput::default());
    for (id, out) in [(101u64, out1.clone()), (102u64, out2.clone())] {
        replica
            .submit(Request {
                id,
                tokens: vec![1, 2, 3, 4],
                media: Vec::new(),
                sampling: SamplingParams::default(),
                max_new_tokens: 12,
                priority: 0,
                tenant: b"t".to_vec(),
                top_logprobs: None,
                extra: Vec::new(),
                output: out,
            })
            .expect("submit");
    }

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut cancelled_102 = false;
    let mut finished_ids = Vec::new();
    while finished_ids.len() < 2 {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for async spec pipeline"
        );
        replica.poll();
        for n in replica.take_notices() {
            match n {
                Notice::Finished { id, .. } => finished_ids.push(id),
                Notice::Failed { id, error, .. } => panic!("unexpected failure for {id}: {error}"),
                _ => {}
            }
        }
        if !cancelled_102 && replica.sched_metrics().spec_pipeline_depth_max >= 2 {
            replica.cancel(102);
            cancelled_102 = true;
        }
        std::thread::sleep(Duration::from_millis(1));
    }

    let metrics = replica.sched_metrics();
    assert!(
        replica
            .capabilities()
            .has_feature("vendor.deepseek_v41.engram_async_worker")
    );
    assert!(!metrics.host_draft_required);
    assert!(
        metrics.spec_pipeline_depth_max >= 2,
        "engram_async_worker must pipeline SpecDraft + SpecVerify back-to-back (depth >= 2), got {metrics:?}"
    );
    assert_eq!(
        metrics.gap_d2v_ema_us, 0,
        "pipelined SpecDraft -> SpecVerify must report 0 us host gap, got {metrics:?}"
    );
    assert!(
        cancelled_102,
        "mid-batch cancel must have fired during depth-2 pipeline"
    );
    assert_eq!(
        replica.free_seq_slots(),
        initial_free,
        "all sequence slots must be cleanly reclaimed after mid-batch cancel and EOS"
    );
    assert_eq!(out1.tokens.lock().len(), 12);

    replica.shutdown(false);
    server.stop();
}
