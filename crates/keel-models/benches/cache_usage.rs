//! Isolate worker key generation and router accounting from model execution.
use keel_engine_protocol::SamplingParams;
use keel_models::deepseek_v41::billing::prepare_keys;
use keel_models::deepseek_v41::billing::{Billing, BillingConfig};
use keel_protocol::{Envelope, Surface};
use keel_router::{
    BillSalt, CacheDomain, IngressReturn, PageKey, PreprocessedJob, ReqId, TierId, UsagePolicy,
};
use std::time::Instant;
fn job() -> PreprocessedJob {
    PreprocessedJob {
        trace_id: 0,
        tokenizer_id: None,
        cache_domain: None,
        usage_seed: None,
        shared_page_keys: false,
        usage_keys: Vec::new(),
        req_id: ReqId(1),
        model_id: "m".into(),
        tier: TierId::new("fast"),
        priority: 0,
        tenant: vec![],
        billing: Default::default(),
        tokens: vec![42; 1024],
        page_keys: (0..16).map(PageKey).collect(),
        media_spans: Vec::new(),
        media_blobs: Vec::new(),
        sampling: SamplingParams::default(),
        max_new_tokens: 16,
        stop_strings: Vec::new(),
        stream: true,
        include_usage: true,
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
            proc_name: "gw".into(),
            ep_id: 1,
            link_addr: None,
        },
    }
}

#[derive(clap::Parser)]
struct Args {
    /// Measure router fallback without keys from preprocessing.
    #[arg(long)]
    local: bool,
    /// Measure postcard encode/decode of a complete worker reply.
    #[arg(long)]
    wire: bool,
    /// Generate a different last block per request to measure branching.
    #[arg(long)]
    branch: bool,
}

fn wire(job: &PreprocessedJob) {
    let mut encode = Vec::new();
    let mut decode = Vec::new();
    let mut bytes = 0;
    for i in 0..40 {
        let now = Instant::now();
        let data = postcard::to_stdvec(std::hint::black_box(job)).unwrap();
        let encoded = Instant::now();
        let recovered: PreprocessedJob = postcard::from_bytes(&data).unwrap();
        let decoded = Instant::now();
        assert_eq!(recovered.usage_keys, job.usage_keys);
        assert_eq!(recovered.page_keys, job.page_keys);
        bytes = data.len();
        if i >= 8 {
            encode.push(encoded.duration_since(now).as_nanos());
            decode.push(decoded.duration_since(encoded).as_nanos());
        }
    }
    encode.sort_unstable();
    decode.sort_unstable();
    println!(
        "tokens={} keys={} bytes={bytes} encode_ns={} decode_ns={}",
        job.tokens.len(),
        job.usage_keys.len(),
        encode[15],
        decode[15]
    );
}

fn main() {
    let args: Args = keel_bench::parse(env!("CARGO_CRATE_NAME"));
    for size in [8192usize, 131072, 1048576] {
        let mut b = Billing::open(
            keel_models::deepseek_v41::billing::NAMESPACE,
            "m",
            keel_router::PhysicalNamespace::Request,
            BillingConfig::default(),
        )
        .unwrap();
        let hint = b.preprocess_hint();
        let mut j = job();
        j.tokens = vec![42; size];
        j.page_keys = (0..size / 64).map(|i| PageKey(i as u128)).collect();
        j.cache_domain = Some(CacheDomain {
            page_tokens: 64,
            cache_compat: 1,
            kinds: vec![],
        });
        j.max_new_tokens = 1024;
        if args.wire {
            j.tokens
                .iter_mut()
                .enumerate()
                .for_each(|(i, t)| *t = (i % 100_000) as u32);
            j.billing = keel_router::BillingIdentity::Explicit(BillSalt(7));
            keel_pages::chain(
                keel_pages::Salt(5),
                &j.tokens,
                64,
                &|_| None,
                &mut j.page_keys,
            );
            if !args.local {
                let (seed, keys) = prepare_keys(&j, &hint).unwrap();
                j.usage_seed = Some(seed);
                j.usage_keys = keys;
            }
            wire(&j);
            continue;
        }
        let mut samples = Vec::new();
        let mut prep = Vec::new();
        let mut hit = 0;
        let mut live = std::collections::VecDeque::new();
        for i in 0..320u64 {
            j.req_id = ReqId(i);
            j.billing = keel_router::BillingIdentity::Explicit(BillSalt((i % 16) as u128));
            if args.branch {
                j.tokens[size - 1] = i as u32;
            }
            let before = Instant::now();
            if !args.local {
                let (seed, keys) = prepare_keys(&j, &hint).unwrap();
                j.usage_seed = Some(seed);
                j.usage_keys = keys;
            }
            std::hint::black_box(&mut j);
            let now = Instant::now();
            let keys = std::mem::take(&mut j.usage_keys);
            b.stage(&j, keys);
            let o = b.observe(&j);
            b.commit(j.req_id);
            hit += o.history_tokens.unwrap() as u64;
            live.push_back(j.req_id);
            if live.len() > 64 {
                b.finish(live.pop_front().unwrap(), Some(&[]));
            }
            if i >= 64 {
                samples.push(now.elapsed().as_nanos());
                prep.push(now.duration_since(before).as_nanos());
            }
        }
        samples.sort_unstable();
        prep.sort_unstable();
        assert_eq!(
            hit,
            if args.branch {
                304 * (size as u64 - 64)
            } else {
                304 * size as u64
            }
        );
        let stats = b.history_stats();
        let pending = stats[0].pending_bytes;
        for id in live {
            b.finish(id, None);
        }
        assert_eq!(b.history_stats()[0].pending_bytes, 0);
        println!(
            "pending_bytes={pending} size={size} hit={hit} prepare_ns={} router_ns={} p99_ns={}",
            prep[127], samples[127], samples[253]
        );
    }
}
