//! A checkpoint can exceed the JSON control frame in both raw state and metadata.
use keel_engine_protocol::elastic::{self, bulk};
use keel_engine_protocol::ipc::{ControlReader, send_frame};
use keel_engine_protocol::*;
use std::os::fd::{AsRawFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn cut() -> elastic::SlotControl {
    let state = vec![0x97; (1 << 20) + 7];
    let model = ModelIdentity {
        engine_name: "test".into(),
        build_id: "test".into(),
        model_id: "model".into(),
        model_revision: "m".into(),
        weights_fingerprint: "0123456789abcdef".repeat(2),
        tokenizer_id: "v".into(),
        control_tokens_digest: "0".repeat(32),
        numerical_config: "bf16".into(),
        active_adapter: None,
        world_size: 4,
        tp_size: 4,
        pp_size: 1,
        synthetic: true,
        vocab_size: 129280,
        prefix_fingerprint: "a".repeat(32),
        handoff_fingerprint: "b".repeat(32),
    };
    let generated = 200_000;
    let receipt = CutReceipt {
        attempt: AttemptId {
            request_id: 17,
            ..Default::default()
        },
        owner_epoch: 1,
        cut: CutSummary {
            prompt_len: 1,
            generated_count: generated,
            kv_cursor: generated.into(),
            protected_end: 0,
            pending_sample: Some(PendingSample {
                token: 123456,
                score: None,
            }),
            phase: CutPhase::Generation,
            state_digest: sha256(&state),
        },
        rng_algo: "test".into(),
        rng_state: 32,
        lookback_includes_pending: false,
    };
    let mut manifest = CheckpointManifest {
        version: 1,
        logical: elastic::Logical {
            job: 17,
            ..Default::default()
        },
        execution: elastic::Execution {
            receipt,
            model,
            prompt_digest: [1; 32],
            retained: vec![123456; generated as usize],
            original_budget: generated + 1,
            seed: 0,
            codec: StateCodec {
                name: "vllm.keel.test".into(),
                version: 1,
                schema_digest: sha256(b"vllm.keel.test:state-v1"),
                max_bytes: elastic::STATE_LIMIT as u64,
            },
        },
        memory: elastic::Memory {
            page_tokens: 16,
            kinds: vec![KindId(0)],
            pages_per_kind: generated / 16,
            tail_tokens: 0,
            ranks: 4,
        },
        components: vec![],
        output: elastic::Output {
            sealed: true,
            retained: generated,
            committed: generated,
            ..Default::default()
        },
        integrity: Default::default(),
    };
    manifest.seal(&state).unwrap();
    elastic::SlotControl::ImportSlotInactive {
        slot: SlotRef {
            slot: 2,
            generation: 5,
        },
        owner_epoch: 2,
        spec: GenerationSpec::greedy(1, generated + 1),
        maps: vec![elastic::LocalMap {
            kind: KindId(0),
            region: RegionId(1),
            pages: (0..generated / 16).collect(),
        }],
        manifest: Box::new(manifest),
        state,
        media: vec![("a".repeat(32), 8)],
    }
}

#[test]
fn long_history_and_large_state_have_independent_budgets() {
    let op = cut();
    assert!(elastic::check_slot_size(&op) && !elastic::check_size(&op));
    let (header, fd) = bulk::encode_import(&op).unwrap();
    assert!(
        header["import_fd"]["metadata_bytes"].as_u64().unwrap() > elastic::CONTROL_LIMIT as u64
    );
    assert!(serde_json::to_vec(&header).unwrap().len() < 128);
    let mut wrong = header.clone();
    wrong["import_fd"]["state_bytes"] = serde_json::json!(elastic::STATE_LIMIT + 1);
    assert!(bulk::decode_import(wrong, fd.try_clone().unwrap()).is_err());
    let elastic::SlotControl::ImportSlotInactive {
        state,
        manifest,
        media,
        ..
    } = bulk::decode_import(header, fd).unwrap()
    else {
        panic!()
    };
    assert_eq!(media, [("a".repeat(32), 8)]);
    assert_eq!(manifest.execution.retained.len(), 200_000);
    assert_eq!(state, vec![0x97; (1 << 20) + 7]);
}

#[test]
fn only_exact_immutable_descriptors_can_back_an_export() {
    let slot = SlotRef {
        slot: 7,
        generation: 3,
    };
    let (header, fd) = bulk::encode_export(slot, &[1, 2, 3]).unwrap();
    let (_map, writable) = SharedMapping::create(c"writable", 3).unwrap();
    assert!(bulk::decode_export(header.clone(), writable).is_err());
    let mut wrong = header.clone();
    wrong["exported_fd"]["state_bytes"] = serde_json::json!(2);
    assert!(bulk::decode_export(wrong, fd.try_clone().unwrap()).is_err());
    assert!(matches!(bulk::decode_export(header,fd).unwrap(),
        elastic::SlotReply::Exported{slot:actual,state} if slot==actual && state==[1,2,3]));
}

// Exercise both SCM_RIGHTS directions using the actual frame reader on each side.
#[test]
fn python_consumes_rust_cut_and_returns_a_fresh_attachment() {
    let (repo, python) = match (
        std::env::var_os("KEEL_VLLM_REPO"),
        std::env::var_os("KEEL_VLLM_PYTHON"),
    ) {
        (None, None) => return,
        (Some(repo), Some(python)) => (repo, python),
        _ => panic!("set both KEEL_VLLM_REPO and KEEL_VLLM_PYTHON"),
    };
    let (client, peer) = UnixStream::pair().unwrap();
    let (header, fd) = bulk::encode_import(&cut()).unwrap();
    let mut proc = Command::new(python)
        .current_dir(repo)
        .stdin(Stdio::from(OwnedFd::from(peer)))
        .args([
            "-c",
            r#"
import hashlib, os, socket
from vllm.keel.ipc import protocol as p
from vllm.keel.runtime import elastic_bulk as bulk
from vllm.keel.runtime.elastic_wire import DESCRIPTORS, validate_manifest
from types import SimpleNamespace
sock = socket.socket(fileno=0)
sock.setblocking(False)
rpc, msg, fds = p.ControlFrameReader(p.CTRL_KIND_REQUEST).recv_frame(sock, 20)
assert msg["descriptors"] == [DESCRIPTORS[k] for k in ("cut_receipt_fd","resume_manifest_fd")]
[fd] = fds
body = bulk.decode_import(msg["params"],fd)["import_slot_inactive"]
os.close(fd)
state = body["state"]
assert body["media"] == [["a"*32,8]]
execution = body["manifest"]["execution"]
assert len(execution["retained"]) == 200_000
assert list(hashlib.sha256(state).digest()) == execution["receipt"]["cut"]["state_digest"]
engine = SimpleNamespace(page_tokens=16, page_kinds={0}, tp_size=4, _vocab_size=129280,
                         plan=dict(identity=execution["model"], generation=dict(rng_algo="test")))
validate_manifest(engine, body["manifest"], state)
reply, out = bulk.encode_export({"exported": {"slot":body["slot"],"state":state}})
p.send_frame(sock,p.CTRL_KIND_REPLY,rpc,reply,out,20)
p.close_fds(out)
"#,
        ])
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(45);
    let descriptors = ext::elastic_descriptors()
        .into_iter()
        .filter(|d| d.name.ends_with("_fd"))
        .collect::<Vec<_>>();
    let request = serde_json::json!({"params":header,"descriptors":descriptors});
    send_frame(
        &client,
        CTRL_KIND_REQUEST,
        9,
        &request,
        &[fd.as_raw_fd()],
        deadline,
    )
    .unwrap();
    drop(fd);
    let reply = ControlReader::new(CTRL_KIND_REPLY).recv_frame(&client, deadline);
    assert!(proc.wait().unwrap().success());
    let (id, body, fds) = reply.unwrap();
    assert_eq!(id, 9);
    let [fd]: [OwnedFd; 1] = fds.try_into().unwrap();
    assert!(matches!(bulk::decode_export(body,fd).unwrap(),
        elastic::SlotReply::Exported{slot:SlotRef{slot:2,generation:5},state} if state == vec![0x97;(1<<20)+7]));
}
