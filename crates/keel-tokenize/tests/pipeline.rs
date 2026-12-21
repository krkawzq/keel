use std::{
    collections::{HashMap, HashSet},
    env, fs,
    path::PathBuf,
    sync::{
        Arc, Barrier,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
    time::Duration,
};

use keel_multithread::{JoinError, LaneConfig, Pool, PoolConfig, Shutdown};
use keel_tokenize::{
    Chunk, ChunkClass, ChunkEntry, ChunkKey, ChunkPolicy, ChunkStore, Cut, CutChunks, Error,
    Holder, Inflight, LookupItem, MapStore, MediaExpander, MediaSlot, Parts, PendingLookup,
    PieceKind, Rendered, Result, Scan, SharedChunkStore, Tokenizer, assemble, encode_unit, plan,
    tokenize,
};
use keel_transport::{Fabric, FabricConfig};
use serde_json::json;

fn pool(threads: usize) -> Pool {
    Pool::new(PoolConfig {
        threads,
        lanes: vec![LaneConfig::new("request")],
        ..PoolConfig::default()
    })
    .unwrap()
}

fn miniature(lstrip: bool) -> String {
    json!({
        "version": "1.0",
        "model": {"type": "WordLevel", "unk_token": "<unk>", "vocab": {
            "<unk>": 0, "alpha": 1, "beta": 2, "<s>": 3, "<n>": 4, "<pic>": 5, "i": 6
        }},
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "normalizer": {"type": "Lowercase"},
        "added_tokens": [
            {"id":3,"content":"<s>","special":true,"normalized":false,"single_word":false,"lstrip":lstrip,"rstrip":false},
            {"id":4,"content":"<n>","special":false,"normalized":true,"single_word":false,"lstrip":false,"rstrip":false},
            {"id":5,"content":"<pic>","special":true,"normalized":false,"single_word":false,"lstrip":false,"rstrip":false},
            {"id":6,"content":"i","special":false,"normalized":true,"single_word":false,"lstrip":false,"rstrip":false}
        ]
    }).to_string()
}

struct Media;

impl MediaExpander for Media {
    fn expand(&self, item: usize, out: &mut Vec<u32>) -> Result<()> {
        out.extend(std::iter::repeat_n(12_001, item + 1));
        Ok(())
    }
}

struct EveryByte;

impl ChunkPolicy for EveryByte {
    fn chunks(&self, rendered: &Rendered, _: &Scan, out: &mut Vec<Chunk>) {
        for offset in 0..rendered.text.len() {
            let class = [
                ChunkClass::Shared,
                ChunkClass::Session,
                ChunkClass::Volatile,
            ][offset % 3];
            out.push(Chunk {
                range: offset..offset + 1,
                class,
            });
        }
    }

    fn min_cached_bytes(&self) -> usize {
        1
    }
}

const POLICY: CutChunks = CutChunks {
    min_cached_bytes: 1,
    max_chunk_bytes: 256,
    target_bytes: 128,
    open_tail: false,
};

fn reference(json: &str) -> (tokenizers::Tokenizer, tokenizers::Tokenizer) {
    let tokenizer: tokenizers::Tokenizer = json.parse().unwrap();
    let mut plain = tokenizer.clone();
    plain
        .add_special_tokens(
            tokenizer
                .get_added_tokens_decoder()
                .into_values()
                .map(|token| tokenizers::AddedToken::from(token.content, true).normalized(false)),
        )
        .unwrap();
    plain.set_encode_special_tokens(true);
    (tokenizer, plain)
}

fn expected(
    encoders: &(tokenizers::Tokenizer, tokenizers::Tokenizer),
    rendered: &Rendered,
) -> Vec<u32> {
    let guards = rendered
        .literals
        .iter()
        .cloned()
        .map(|range| (range, None))
        .chain(
            rendered
                .media
                .iter()
                .map(|slot| (slot.offset..slot.offset + slot.len, Some(slot.item))),
        );
    let mut guards: Vec<_> = guards.collect();
    guards.sort_by_key(|(range, _)| range.start);
    let mut output = Vec::new();
    let mut cursor = 0;
    for (range, item) in guards {
        if cursor < range.start {
            output.extend_from_slice(
                encoders
                    .0
                    .encode(&rendered.text[cursor..range.start], false)
                    .unwrap()
                    .get_ids(),
            );
        }
        cursor = range.end;
        if let Some(item) = item {
            Media.expand(item, &mut output).unwrap();
        } else {
            output.extend_from_slice(
                encoders
                    .1
                    .encode(&rendered.text[range], false)
                    .unwrap()
                    .get_ids(),
            );
        }
    }
    if cursor < rendered.text.len() {
        output.extend_from_slice(
            encoders
                .0
                .encode(&rendered.text[cursor..], false)
                .unwrap()
                .get_ids(),
        );
    }
    output
}

#[test]
fn scan_literals_media_and_normalized_matches() {
    let json = miniature(false);
    let tokenizer = Tokenizer::from_json(&json).unwrap();
    let text = "alpha<s>bEtA<N>alpha<piC><s><pic>İ";
    let literal = text.find("<piC>").unwrap();
    let media = text.find("<pic>").unwrap();
    let rendered = Rendered {
        text: text.into(),
        literals: std::iter::once(literal..literal + 5).collect(),
        media: vec![MediaSlot {
            offset: media,
            len: 5,
            item: 2,
        }],
        cuts: vec![],
    };
    let scan = tokenizer.scan(&rendered).unwrap();
    assert_eq!(
        scan.pieces().iter().map(|p| p.kind).collect::<Vec<_>>(),
        [
            PieceKind::Text,
            PieceKind::Special(3),
            PieceKind::Text,
            PieceKind::Special(4),
            PieceKind::Text,
            PieceKind::Literal,
            PieceKind::Special(3),
            PieceKind::Media(0),
            PieceKind::Text,
        ]
    );
    let pool = pool(1);
    let group = pool.group(&pool.lane("request").unwrap());
    let store = MapStore::default();
    let parts = Parts {
        tokenizer: &tokenizer,
        policy: &EveryByte,
        store: Some(&store),
        inflight: None,
        encode_per_kib: None,
    };
    let result = tokenize(&rendered, &parts, &Media, &group).unwrap();
    assert_eq!(result.ids, expected(&reference(&json), &rendered));
    assert_eq!(result.media[0].item, 2);
    assert_eq!(result.media[0].tokens.len(), 3);
    assert!(
        result
            .chunks
            .iter()
            .all(|chunk| scan.is_safe_boundary(text, chunk.bytes.end))
    );
    assert!(
        result
            .chunks
            .iter()
            .any(|chunk| chunk.class == ChunkClass::Volatile && chunk.key.is_none())
    );
}

#[test]
fn ineligible_profiles_still_honor_isolated_ranges() {
    let json = miniature(true);
    let tokenizer = Tokenizer::from_json(&json).unwrap();
    assert!(!tokenizer.profile().eligible());
    let mut rendered = Rendered {
        text: "alpha <s> beta<n><pic>".into(),
        literals: std::iter::once(14..17).collect(),
        media: vec![MediaSlot {
            offset: 17,
            len: 5,
            item: 0,
        }],
        cuts: vec![Cut {
            offset: 8,
            class: ChunkClass::Shared,
        }],
    };
    let pool = pool(1);
    let group = pool.group(&pool.lane("request").unwrap());
    let store = MapStore::default();
    let parts = Parts {
        tokenizer: &tokenizer,
        policy: &POLICY,
        store: Some(&store),
        inflight: None,
        encode_per_kib: None,
    };
    let result = tokenize(&rendered, &parts, &Media, &group).unwrap();
    assert_eq!(result.ids, expected(&reference(&json), &rendered));
    assert_eq!(result.chunks.len(), 1);
    assert_eq!(result.chunks[0].key, None);
    assert_eq!(result.stats.misses, 0);
    rendered.media[0].offset -= 1;
    assert!(matches!(
        tokenize(&rendered, &parts, &Media, &group),
        Err(Error::Range(_))
    ));
    assert!(matches!(
        tokenizer.detokenizer(|_| keel_tokenize::TokenRole::Text),
        Err(Error::Decoder)
    ));
}

#[test]
fn warm_and_partial_cache_expand_using_current_media() {
    let tokenizer = Tokenizer::from_json(&miniature(false)).unwrap();
    let pool = pool(1);
    let group = pool.group(&pool.lane("request").unwrap());
    let store = MapStore::default();
    let parts = Parts {
        tokenizer: &tokenizer,
        policy: &POLICY,
        store: Some(&store),
        inflight: None,
        encode_per_kib: None,
    };
    let mut rendered = Rendered {
        text: "alpha<pic><s>beta".into(),
        media: vec![MediaSlot {
            offset: 5,
            len: 5,
            item: 0,
        }],
        cuts: vec![Cut {
            offset: 10,
            class: ChunkClass::Shared,
        }],
        ..Rendered::default()
    };
    let cold = tokenize(&rendered, &parts, &Media, &group).unwrap();
    assert_eq!(cold.stats.misses, 2);
    assert_eq!(cold.stats.encoded_bytes, rendered.text.len());
    let warm = tokenize(&rendered, &parts, &Media, &group).unwrap();
    assert_eq!(cold.ids, warm.ids);
    assert_eq!(warm.stats.hits, 2);
    assert_eq!(warm.stats.encoded_bytes, 0);

    rendered.text.replace_range(13.., "alpha");
    rendered.media[0].item = 3;
    let partial = tokenize(&rendered, &parts, &Media, &group).unwrap();
    let uncached = tokenize(
        &rendered,
        &Parts {
            store: None,
            ..parts
        },
        &Media,
        &group,
    )
    .unwrap();
    assert_eq!(partial.chunks[0].key, cold.chunks[0].key);
    assert_eq!(partial.stats.hits, 1);
    assert_eq!(partial.stats.misses, 1);
    assert_eq!(partial.ids, uncached.ids);
    assert_eq!(partial.media[0].tokens.len(), 4);
}

#[test]
fn reports_pool_shutdown_and_cooperative_cancellation() {
    let pool = pool(1);
    let tokenizer = Tokenizer::from_json(&miniature(false)).unwrap();
    let prompt = Rendered {
        text: "alpha<s>beta ".repeat(900),
        ..Rendered::default()
    };
    let parts = Parts {
        tokenizer: &tokenizer,
        policy: &POLICY,
        store: None,
        inflight: None,
        encode_per_kib: None,
    };
    pool.shutdown(Shutdown::Drain);
    // A group created while draining is refused.
    let group = pool.group(&pool.lane("request").unwrap());
    assert!(matches!(
        tokenize(&prompt, &parts, &Media, &group),
        Err(Error::Join(JoinError::Shutdown))
    ));

    pool.shutdown(Shutdown::Cancel);
    assert!(matches!(
        tokenize(&prompt, &parts, &Media, &group),
        Err(Error::Cancelled)
    ));
}

struct ConcurrentStore {
    first: Barrier,
    calls: AtomicUsize,
    store: MapStore,
}

impl ChunkStore for ConcurrentStore {
    fn get(&self, keys: &[ChunkKey], out: &mut Vec<Option<Arc<ChunkEntry>>>) {
        let first = self.calls.fetch_add(1, Ordering::Relaxed) < 3;
        self.store.get(keys, out);
        if first {
            self.first.wait();
        }
    }

    fn put(&self, entries: &[(ChunkKey, Arc<ChunkEntry>)]) {
        self.store.put(entries);
    }
}

#[test]
fn concurrent_misses_encode_each_fragment_once_with_one_or_four_workers() {
    let tokenizer = Tokenizer::from_json(&miniature(false)).unwrap();
    let rendered = Rendered {
        text: "alpha <s> beta <N>".repeat(7_000),
        ..Rendered::default()
    };
    let policy = CutChunks {
        max_chunk_bytes: usize::MAX,
        ..POLICY
    };
    for threads in [1, 4] {
        let pool = pool(threads);
        let store = ConcurrentStore {
            first: Barrier::new(3),
            calls: AtomicUsize::new(0),
            store: MapStore::default(),
        };
        let inflight = Inflight::default();
        let parts = Parts {
            tokenizer: &tokenizer,
            policy: &policy,
            store: Some(&store),
            inflight: Some(&inflight),
            encode_per_kib: None,
        };
        let outputs = thread::scope(|scope| {
            let requests: Vec<_> = (0..3)
                .map(|_| {
                    scope.spawn(|| {
                        tokenize(
                            &rendered,
                            &parts,
                            &Media,
                            &pool.group(&pool.lane("request").unwrap()),
                        )
                        .unwrap()
                    })
                })
                .collect();
            requests
                .into_iter()
                .map(|task| task.join().unwrap())
                .collect::<Vec<_>>()
        });
        assert!(outputs.iter().all(|result| result.ids == outputs[0].ids));
        assert_eq!(
            outputs
                .iter()
                .map(|result| result.stats.encoded_bytes)
                .sum::<usize>(),
            rendered.text.len()
        );
        assert!(
            outputs
                .iter()
                .filter(|result| result.stats.waited > 0 || result.stats.hits > 0)
                .count()
                >= 2
        );
    }
}

struct Random(u64);

impl Random {
    fn pick(&mut self, count: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 as usize) % count
    }
}

fn random_prompt(rng: &mut Random, size: usize, added: &[String]) -> Rendered {
    let mut rendered = Rendered::default();
    let fragments = [
        "  ",
        "  q",
        "  \n",
        "\r\n",
        "١٨²",
        "123456",
        "\u{ff1a}789",
        "\u{4e00}\u{9fa5}",
        "\u{30a0}\u{30ff}",
        "🙂",
        "e\u{301}",
        "'t",
        "<｜",
        "|>",
    ];
    for _ in 0..size {
        let offset = rendered.text.len();
        match rng.pick(12) {
            0..=6 => rendered.text.push_str(fragments[rng.pick(fragments.len())]),
            7..=9 if !added.is_empty() => rendered.text.push_str(&added[rng.pick(added.len())]),
            10 if !added.is_empty() => {
                rendered.text.push_str(&added[rng.pick(added.len())]);
                rendered.literals.push(offset..rendered.text.len());
            }
            _ => {
                let spelling = "<media>";
                rendered.media.push(MediaSlot {
                    offset,
                    len: spelling.len(),
                    item: rng.pick(3),
                });
                rendered.text.push_str(spelling);
            }
        }
        if rng.pick(9) == 0 {
            let class = [
                ChunkClass::Shared,
                ChunkClass::Session,
                ChunkClass::Volatile,
            ][rng.pick(3)];
            rendered.cuts.push(Cut { offset, class });
        }
    }
    rendered
}

#[test]
fn checkpoint_identity_matches_v1_in_vocabulary_order() {
    use keel_tokenize::{TokenRole, byte_level_value};
    use tokenizers::Model;

    let Some(checkpoint) = env::var_os("KEEL_TOKENIZER_CHECKPOINT").map(PathBuf::from) else {
        return;
    };
    let json = fs::read_to_string(checkpoint.join("tokenizer.json")).unwrap();
    let hf: tokenizers::Tokenizer = json.parse().unwrap();
    let mut controls: Vec<u32> = hf
        .get_added_tokens_decoder()
        .into_iter()
        .filter_map(|(id, token)| token.special.then_some(id))
        .collect();
    controls.sort_unstable();
    controls.truncate(5);
    let control_ids = controls.clone();
    let tokenizer = Tokenizer::from_json(&json).unwrap();
    let decoder = tokenizer
        .detokenizer(move |id| {
            if control_ids.contains(&id) {
                TokenRole::Control
            } else {
                TokenRole::Text
            }
        })
        .unwrap();

    let model = hf.get_model();
    let added = hf.get_added_vocabulary();
    let mut ids: Vec<_> = hf.get_vocab(true).into_values().collect();
    ids.sort_unstable();
    ids.dedup();
    let mut hash = blake3::Hasher::new();
    hash.update(b"keel.byte-level.v1");
    for id in ids {
        let spelling = added
            .simple_id_to_token(id)
            .or_else(|| model.id_to_token(id))
            .unwrap();
        let bytes = spelling
            .chars()
            .map(byte_level_value)
            .collect::<Option<Vec<_>>>()
            .unwrap_or_else(|| spelling.into_bytes());
        assert_eq!(decoder.token_bytes(id), Some(bytes.as_slice()));
        hash.update(&u64::from(id).to_le_bytes());
        hash.update(&[if controls.contains(&id) { 2 } else { 1 }]);
        hash.update(&(bytes.len() as u64).to_le_bytes());
        hash.update(&bytes);
    }
    let state = serde_json::to_value(decoder.export_portable()).unwrap();
    assert_eq!(state["identity"], json!(hash.finalize().as_bytes()));
}

#[test]
fn checkpoint_prompt_partitions_match_unsplit_reference() {
    let Some(checkpoint) = env::var_os("KEEL_TOKENIZER_CHECKPOINT").map(PathBuf::from) else {
        return;
    };
    let json = fs::read_to_string(checkpoint.join("tokenizer.json")).unwrap();
    // Exercise the exact checkpoint splits against the unsplit tokenizer.
    let spec: serde_json::Value = serde_json::from_str(&json).unwrap();
    let splits: Vec<_> = spec["pre_tokenizer"]["pretokenizers"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|stage| stage["pattern"]["Regex"].as_str())
        .collect();
    let tokenizer = Tokenizer::from_json_with_splits(&json, &[&splits]).unwrap();
    assert!(tokenizer.profile().eligible() && tokenizer.profile().soft_cuts);
    let encoders = reference(&json);
    let mut added: Vec<_> = encoders
        .0
        .get_added_tokens_decoder()
        .into_values()
        .map(|token| token.content)
        .collect();
    added.sort_unstable();
    let mut rng = Random(0xc739_77db_bca3_43d0);
    let pool = pool(4);
    let group = pool.group(&pool.lane("request").unwrap());
    for index in 0..256 {
        let size = 1 + rng.pick(200);
        let rendered = random_prompt(&mut rng, size, &added);
        let expected = expected(&encoders, &rendered);
        for policy in [&POLICY as &dyn ChunkPolicy, &EveryByte] {
            let parts = Parts {
                tokenizer: &tokenizer,
                policy,
                store: None,
                inflight: None,
                encode_per_kib: None,
            };
            let result = tokenize(&rendered, &parts, &Media, &group).unwrap();
            assert_eq!(result.ids, expected, "random prompt #{index}");
        }
    }
    let rendered = random_prompt(&mut rng, 20_000, &added);
    assert!(rendered.text.len() > 64 << 10);
    let parts = Parts {
        tokenizer: &tokenizer,
        policy: &POLICY,
        store: None,
        inflight: None,
        encode_per_kib: None,
    };
    let result = tokenize(&rendered, &parts, &Media, &group).unwrap();
    assert_eq!(result.ids, expected(&encoders, &rendered));
}

#[test]
fn sealed_chunk_keys_survive_appending_messages() {
    let tokenizer = Tokenizer::from_json(&miniature(false)).unwrap();
    let policy = CutChunks {
        min_cached_bytes: 12,
        max_chunk_bytes: 27,
        target_bytes: 16,
        open_tail: false,
    };
    let store = MapStore::default();
    let parts = Parts {
        tokenizer: &tokenizer,
        policy: &policy,
        store: Some(&store),
        inflight: None,
        encode_per_kib: None,
    };
    let pool = pool(1);
    let group = pool.group(&pool.lane("request").unwrap());
    let mut prompt = Rendered::default();
    let append = |prompt: &mut Rendered, message: &str| {
        prompt.cuts.push(Cut {
            offset: prompt.text.len(),
            class: ChunkClass::Session,
        });
        prompt.text.push_str(message);
    };
    for message in ["<s>alpha", "<s>beta", "<s>beta", "<s>alpha", "<s>alpha"] {
        append(&mut prompt, message);
    }
    let before = tokenize(&prompt, &parts, &Media, &group).unwrap();
    assert_eq!(
        before
            .chunks
            .iter()
            .map(|block| block.bytes.clone())
            .collect::<Vec<_>>(),
        [0..15, 15..30, 30..38]
    );
    assert!(before.chunks[2].key.is_none());

    append(&mut prompt, "<s>alpha");
    append(&mut prompt, "<s>alpha");
    let after = tokenize(&prompt, &parts, &Media, &group).unwrap();
    assert_eq!(&after.chunks[..2], &before.chunks[..2]);
    assert!(after.chunks[2].key.is_some());
    assert_eq!(after.stats.hits, 2);
}

#[test]
fn cut_groups_respect_class_and_maximum_size() {
    let tokenizer = Tokenizer::from_json(&miniature(false)).unwrap();
    let mut prompt = Rendered::default();
    for (class, spelling) in [
        (ChunkClass::Shared, "<s>alpha"),
        (ChunkClass::Shared, "<s>alpha"),
        (ChunkClass::Shared, "<s>beta"),
        (ChunkClass::Session, "<s>beta"),
        (ChunkClass::Session, "<s>beta"),
        (ChunkClass::Volatile, "<s>beta"),
        (ChunkClass::Volatile, "<s>beta"),
    ] {
        prompt.cuts.push(Cut {
            offset: prompt.text.len(),
            class,
        });
        prompt.text.push_str(spelling);
    }
    let policy = CutChunks {
        min_cached_bytes: 13,
        max_chunk_bytes: 14,
        target_bytes: 14,
        open_tail: false,
    };
    let mut chunks = Vec::new();
    policy.chunks(&prompt, &tokenizer.scan(&prompt).unwrap(), &mut chunks);
    assert_eq!(
        chunks
            .into_iter()
            .map(|chunk| (chunk.range, chunk.class))
            .collect::<Vec<_>>(),
        [
            (0..8, ChunkClass::Shared),
            (8..16, ChunkClass::Shared),
            (16..23, ChunkClass::Shared),
            (23..37, ChunkClass::Session),
            (37..44, ChunkClass::Volatile),
            (44..51, ChunkClass::Volatile),
        ],
    );
}

#[test]
fn stages_run_as_separate_tasks_match_inline_tokenization() {
    let tokenizer = Arc::new(Tokenizer::from_json(&miniature(false)).unwrap());
    let rendered = Arc::new(Rendered {
        text: "alpha <s> beta <N>\n".repeat(2_000),
        ..Rendered::default()
    });
    let pool = pool(4);
    let group = pool.group(&pool.lane("request").unwrap());
    // Estimates only order the work; they do not change its result.
    let per_kib = Duration::from_micros(300);
    let parts = |store| Parts {
        tokenizer: &tokenizer,
        policy: &POLICY,
        store,
        inflight: None,
        encode_per_kib: Some(per_kib),
    };
    let inline = tokenize(&rendered, &parts(None), &Media, &group).unwrap();

    let store = Arc::new(MapStore::default());
    // Each stage is its own task; nothing waits on a worker in between.
    let (staged, inputs) = (tokenizer.clone(), rendered.clone());
    let cache = store.clone();
    let planned = group
        .spawn(move || {
            let group = keel_multithread::Group::current().unwrap();
            let parts = Parts {
                tokenizer: &staged,
                policy: &POLICY,
                store: Some(cache.as_ref()),
                inflight: None,
                encode_per_kib: None,
            };
            plan(&inputs, &parts, &group).unwrap()
        })
        .join()
        .unwrap();
    assert!(planned.units() > 1);
    let estimate = planned.estimate(per_kib);
    assert_eq!(
        estimate.as_nanos(),
        per_kib.as_nanos() * planned.unit_bytes() as u128 / 1024
    );
    let planned = Arc::new(planned);
    let (staged, inputs, units) = (tokenizer.clone(), rendered.clone(), planned.clone());
    let encoded = group
        .spawn_batch_estimated(0..planned.units(), estimate, move |unit| {
            let group = keel_multithread::Group::current().unwrap();
            encode_unit(&units, unit, &staged, &inputs, &group)
        })
        .join()
        .unwrap()
        .into_iter()
        .collect::<Result<Vec<_>>>()
        .unwrap();
    let (staged, inputs, cache) = (tokenizer.clone(), rendered.clone(), store.clone());
    let tokens = group
        .spawn(move || {
            let group = keel_multithread::Group::current().unwrap();
            let parts = Parts {
                tokenizer: &staged,
                policy: &POLICY,
                store: Some(cache.as_ref()),
                inflight: None,
                encode_per_kib: None,
            };
            assemble(&planned, encoded, &inputs, &parts, &Media, &group).unwrap()
        })
        .join()
        .unwrap();
    assert_eq!(tokens.ids, inline.ids);
    assert_eq!(tokens.stats.encoded_bytes, rendered.text.len());
    let warm = tokenize(&rendered, &parts(Some(store.as_ref())), &Media, &group).unwrap();
    assert_eq!((warm.ids, warm.stats.misses), (inline.ids, 0));
}

struct AsyncPending {
    expired: bool,
    resolved: Vec<(usize, Option<Arc<ChunkEntry>>)>,
    finished: Arc<AtomicBool>,
}

impl PendingLookup for AsyncPending {
    fn readiness(&self) -> Option<(std::time::Instant, keel_tokenize::LookupReady)> {
        Some((
            std::time::Instant::now() + Duration::from_secs(30),
            Box::pin(std::future::pending()),
        ))
    }

    fn expire(&mut self) {
        assert!(!self.expired);
        self.expired = true;
    }

    fn finish(self: Box<Self>) -> Vec<(usize, Option<Arc<ChunkEntry>>)> {
        assert!(self.expired);
        self.finished.store(true, Ordering::SeqCst);
        self.resolved
    }
}

struct AsyncOverlapStore {
    remote_hits: HashMap<ChunkKey, Arc<ChunkEntry>>,
    stale_pending: HashSet<ChunkKey>,
    finished: Arc<AtomicBool>,
    stored: MapStore,
}

impl ChunkStore for AsyncOverlapStore {
    fn get(&self, keys: &[ChunkKey], out: &mut Vec<Option<Arc<ChunkEntry>>>) {
        self.stored.get(keys, out);
    }

    fn begin_lookup(&self, keys: &[ChunkKey]) -> (Vec<LookupItem>, Option<Box<dyn PendingLookup>>) {
        let mut items = Vec::with_capacity(keys.len());
        let mut resolved = Vec::new();
        for (i, key) in keys.iter().enumerate() {
            if let Some(entry) = self.remote_hits.get(key) {
                items.push(LookupItem::Pending);
                resolved.push((i, Some(entry.clone())));
            } else if self.stale_pending.contains(key) {
                items.push(LookupItem::Pending);
                resolved.push((i, None));
            } else {
                items.push(LookupItem::Miss);
            }
        }
        let pending = (!resolved.is_empty()).then(|| {
            Box::new(AsyncPending {
                expired: false,
                resolved,
                finished: self.finished.clone(),
            }) as Box<dyn PendingLookup>
        });
        (items, pending)
    }

    fn put(&self, entries: &[(ChunkKey, Arc<ChunkEntry>)]) {
        self.stored.put(entries);
    }
}

#[test]
fn remote_gather_overlaps_with_miss_encoding_and_recovers_fallback_misses() {
    let tokenizer = Tokenizer::from_json(&miniature(false)).unwrap();
    let policy = CutChunks {
        min_cached_bytes: 1,
        max_chunk_bytes: 64 << 10,
        target_bytes: 32 << 10,
        open_tail: false,
    };
    let pool = pool(4);
    let group = pool.group(&pool.lane("request").unwrap());

    // Build a 3-chunk prompt: chunk 0 = remote hit, chunk 1 = stale pending (fallback encode),
    // chunk 2 = large definite miss (> 1 KiB, multiple work units).
    // Each chunk begins on a special token (`<s>`) so cut boundaries are safe.
    let mut rendered = Rendered::default();
    let c0 = "<s>alpha beta ".repeat(150);
    let c1 = "<s>beta alpha ".repeat(120);
    let c2 = "<s>alpha <N> beta ".repeat(1200);
    rendered.text.push_str(&c0);
    rendered.cuts.push(Cut {
        offset: rendered.text.len(),
        class: ChunkClass::Shared,
    });
    rendered.text.push_str(&c1);
    rendered.cuts.push(Cut {
        offset: rendered.text.len(),
        class: ChunkClass::Shared,
    });
    rendered.text.push_str(&c2);

    // Seed a reference store to obtain exact chunk keys and cached ChunkEntry for chunk 0.
    let seed_store = MapStore::default();
    let seed_parts = Parts {
        tokenizer: &tokenizer,
        policy: &policy,
        store: Some(&seed_store),
        inflight: None,
        encode_per_kib: None,
    };
    let reference = tokenize(&rendered, &seed_parts, &Media, &group).unwrap();
    assert_eq!(reference.chunks.len(), 3);
    let k0 = reference.chunks[0].key.unwrap();
    let k1 = reference.chunks[1].key.unwrap();
    let k2 = reference.chunks[2].key.unwrap();
    let mut seeded = Vec::new();
    seed_store.get(&[k0], &mut seeded);
    let e0 = seeded.pop().unwrap().unwrap();

    let finished = Arc::new(AtomicBool::new(false));
    let overlap_store = AsyncOverlapStore {
        remote_hits: HashMap::from([(k0, e0)]),
        stale_pending: HashSet::from([k1]),
        finished: finished.clone(),
        stored: MapStore::default(),
    };
    let parts = Parts {
        tokenizer: &tokenizer,
        policy: &policy,
        store: Some(&overlap_store),
        inflight: None,
        encode_per_kib: None,
    };

    // Plan must return without awaiting PendingLookup::finish, scheduling only definite miss c2.
    let planned = plan(&rendered, &parts, &group).unwrap();
    assert!(!finished.load(Ordering::SeqCst));
    assert!(planned.has_pending());
    assert!(planned.units() > 1);
    assert_eq!(planned.unit_bytes(), c2.len());

    // Local parallel encoding of c2 finishes before PendingLookup::finish is invoked.
    let encoded: Vec<_> = (0..planned.units())
        .map(|u| encode_unit(&planned, u, &tokenizer, &rendered, &group).unwrap())
        .collect();
    assert!(!finished.load(Ordering::SeqCst));

    // Dropping the orchestration future must leave staging owned by the plan.
    // A fresh waiter can then reach the timer without doing any decoding.
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    let mut first = Box::pin(planned.wait_pending(|_| std::future::pending()));
    assert!(first.as_mut().poll(&mut cx).is_pending());
    drop(first);
    let mut next = Box::pin(planned.wait_pending(|_| std::future::ready(())));
    assert!(next.as_mut().poll(&mut cx).is_ready());
    assert!(!finished.load(Ordering::SeqCst));

    // Assemble resolves pending lookups, fallback-encodes stale k1, and stores both k1 and k2.
    let tokens = assemble(&planned, encoded, &rendered, &parts, &Media, &group).unwrap();
    assert!(finished.load(Ordering::SeqCst));
    assert!(!planned.has_pending());
    assert_eq!(tokens.ids, reference.ids);
    assert_eq!(tokens.stats.hits, 1);
    assert_eq!(tokens.stats.misses, 2);
    assert_eq!(tokens.stats.encoded_bytes, c1.len() + c2.len());

    let mut persisted = Vec::new();
    overlap_store.stored.get(&[k0, k1, k2], &mut persisted);
    assert!(persisted[0].is_none());
    assert!(persisted[1].is_some());
    assert!(persisted[2].is_some());
}

#[test]
fn shared_chunk_store_pipeline_overlaps_remote_hits_stale_fallback_and_misses() {
    let tokenizer = Tokenizer::from_json(&miniature(false)).unwrap();
    let policy = CutChunks {
        min_cached_bytes: 1,
        max_chunk_bytes: 64 << 10,
        target_bytes: 32 << 10,
        open_tail: false,
    };
    let pool = pool(4);
    let group = pool.group(&pool.lane("request").unwrap());

    let mut rendered = Rendered::default();
    let c0 = "<s>alpha beta ".repeat(200);
    let c1 = "<s>beta alpha ".repeat(200);
    let c2 = "<s>alpha <N> beta ".repeat(900);
    rendered.text.push_str(&c0);
    rendered.cuts.push(Cut {
        offset: rendered.text.len(),
        class: ChunkClass::Shared,
    });
    rendered.text.push_str(&c1);
    rendered.cuts.push(Cut {
        offset: rendered.text.len(),
        class: ChunkClass::Shared,
    });
    rendered.text.push_str(&c2);

    let fa = Fabric::new(FabricConfig {
        name: "pipeline-overlap-holder".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let fb = Fabric::new(FabricConfig {
        name: "pipeline-overlap-requester".into(),
        ..FabricConfig::default()
    })
    .unwrap();
    let holder = SharedChunkStore::new(
        fa.clone(),
        "holder".into(),
        format!("loopback:{}", fa.name()),
        8 << 20,
        Duration::from_secs(5),
    )
    .unwrap();
    let requester = SharedChunkStore::new(
        fb.clone(),
        "requester".into(),
        format!("loopback:{}", fb.name()),
        8 << 20,
        Duration::from_secs(5),
    )
    .unwrap();

    // Populate `holder` with chunk 0 (and obtain reference tokenization).
    let reference = tokenize(
        &rendered,
        &Parts {
            tokenizer: &tokenizer,
            policy: &policy,
            store: Some(&holder),
            inflight: None,
            encode_per_kib: None,
        },
        &Media,
        &group,
    )
    .unwrap();
    assert_eq!(reference.chunks.len(), 3);
    let k0 = reference.chunks[0].key.unwrap();
    let k1 = reference.chunks[1].key.unwrap();
    let k2 = reference.chunks[2].key.unwrap();

    let slot = holder.arena().locate(&k0).unwrap();
    // Point k0 at its real slot on `holder`, and point k1 at k0's slot (stale mirror).
    requester.apply_peers(&[holder.peer_info()]);
    requester.apply_delta(
        true,
        vec![
            (
                k0,
                Holder {
                    proc: "holder".into(),
                    offset: slot.offset,
                    len: slot.len,
                    generation: slot.generation,
                    arena_epoch: holder.arena_epoch(),
                },
            ),
            (
                k1,
                Holder {
                    proc: "holder".into(),
                    offset: slot.offset,
                    len: slot.len,
                    generation: slot.generation,
                    arena_epoch: holder.arena_epoch(),
                },
            ),
        ],
        &[],
    );

    let parts = Parts {
        tokenizer: &tokenizer,
        policy: &policy,
        store: Some(&requester),
        inflight: None,
        encode_per_kib: None,
    };
    let planned = plan(&rendered, &parts, &group).unwrap();
    let encoded = (0..planned.units())
        .map(|unit| encode_unit(&planned, unit, &tokenizer, &rendered, &group).unwrap())
        .collect();

    struct Wake(std::sync::mpsc::Sender<()>);
    impl std::task::Wake for Wake {
        fn wake(self: Arc<Self>) {
            let _ = self.0.send(());
        }
    }
    let (tx, rx) = std::sync::mpsc::channel();
    let waker = std::task::Waker::from(Arc::new(Wake(tx)));
    let mut cx = std::task::Context::from_waker(&waker);
    let mut alarms = 0;
    let mut ready = Box::pin(planned.wait_pending(|_| {
        alarms += 1;
        std::future::pending()
    }));
    while ready.as_mut().poll(&mut cx).is_pending() {
        rx.recv_timeout(Duration::from_secs(3)).unwrap();
    }
    drop(ready);
    assert!(alarms > 0);
    let tokens = assemble(&planned, encoded, &rendered, &parts, &Media, &group).unwrap();

    assert_eq!(tokens.ids, reference.ids);
    assert_eq!(tokens.stats.hits, 1);
    assert_eq!(tokens.stats.misses, 2);
    assert_eq!(requester.stats().remote_hits, 1);
    assert_eq!(requester.stats().remote_misses, 1);
    // Remote hit k0 stays out of requester's arena, while fallback k1 and miss k2 are stored.
    assert!(requester.arena().locate(&k0).is_none());
    assert!(requester.arena().locate(&k1).is_some());
    assert!(requester.arena().locate(&k2).is_some());
}

#[test]
fn cancelled_unit_cannot_reuse_ready_inflight_fragment() {
    let pool = pool(1);
    let lane = pool.lane("request").unwrap();
    let group = pool.group(&lane);
    let tokenizer = Tokenizer::from_json(&miniature(false)).unwrap();
    let prompt = Rendered {
        text: "alpha<s>beta ".repeat(100),
        ..Rendered::default()
    };
    let parts = Parts {
        tokenizer: &tokenizer,
        policy: &POLICY,
        store: Some(&MapStore::default()),
        inflight: Some(&Inflight::default()),
        encode_per_kib: None,
    };
    let owner = plan(&prompt, &parts, &group).unwrap();
    let waiter = pool.group(&lane);
    let waiting = plan(&prompt, &parts, &waiter).unwrap();
    assert!(owner.units() > 1);
    encode_unit(&owner, 0, &tokenizer, &prompt, &group).unwrap();
    waiter.cancel();
    assert!(matches!(
        encode_unit(&waiting, 0, &tokenizer, &prompt, &waiter),
        Err(Error::Cancelled)
    ));
}
