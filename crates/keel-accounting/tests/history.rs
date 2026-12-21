use keel_accounting::{
    DomainLimits, HistoryConfig, HistoryLimits, HistorySession, HistoryStore, IndexSize, PageKey,
    PromptChain, Stage, UnknownDomain,
};
use std::cell::Cell;
use std::io::{self, Read};

fn config() -> HistoryConfig {
    HistoryConfig {
        key_namespace: "text-entries".into(),
        domains: [
            ("public".into(), DomainLimits::default()),
            (
                "archive".into(),
                DomainLimits {
                    ttl_seconds: Some(4),
                    retention_seconds: Some(9),
                    ..Default::default()
                },
            ),
        ]
        .into(),
        limits: HistoryLimits {
            ttl_seconds: 2,
            retention_seconds: 5,
            ..Default::default()
        },
    }
}

const KEYS: [PageKey; 3] = [PageKey(10), PageKey(11), PageKey(12)];

#[test]
fn independent_partitions_and_retention_without_transactions() {
    #[derive(Clone, Copy, PartialEq, Eq, Hash)]
    struct Partition(u16, u8);
    let now = Cell::new(100_000u64);
    let mut store = HistoryStore::with_clock(config(), || now.get()).unwrap();
    let key = Partition(1, 3);
    let archive = Some("archive");
    for name in [None, Some("public"), archive] {
        assert_eq!(store.observe(name, key, &KEYS[..2]), Ok((0, true)));
        assert_eq!(store.observe(name, key, &KEYS[..2]), Ok((2, true)));
        assert_eq!(store.lookup(name, Partition(2, 3), &KEYS), Ok(0));
        assert!(store.extend(name, key, &KEYS[..2], &KEYS[2..]).unwrap());
    }
    assert_eq!(store.lookup(Some("absent"), key, &KEYS), Err(UnknownDomain));
    now.set(102_000);
    assert_eq!(store.lookup(None, key, &KEYS), Ok(3));
    now.set(102_001);
    assert_eq!(store.lookup(None, key, &KEYS), Ok(0));
    assert_eq!(store.lookup(archive, key, &KEYS), Ok(3));
    assert_eq!(
        store
            .trim(Some("public"), key, IndexSize::default(), None)
            .unwrap()
            .pages,
        3
    );
    assert!(
        !store
            .extend(Some("public"), key, &KEYS[..2], &KEYS[2..])
            .unwrap()
    );
    now.set(106_000);
    store.maintain();
    let rows = store.stats();
    assert_eq!(rows[0].expired_pages, 3);
    assert_eq!(rows[1].pages, 3);
    assert_eq!(rows[1].expired_pages, 0);
    assert_eq!(rows[2].trimmed_pages, 3);
    assert_eq!(store.trim_all(key, IndexSize::default(), None).pages, 3);
}

fn chain() -> PromptChain {
    PromptChain {
        seed: PageKey(0),
        keys: KEYS[..2].to_vec(),
        prepared: true,
        max_extension_pages: 1,
    }
}

#[test]
fn shared_buffers_have_independent_commits_and_extensions() {
    let store = HistoryStore::<[u8; 2]>::new(config()).unwrap();
    let mut session = HistorySession::<(u64, u16), _>::new(store, 32);
    let a = (1, 0);
    let b = (2, 0);
    assert_eq!(session.stage(a, None, [1, 2], chain()), Ok(Stage::Staged));
    assert_eq!(
        session.stage(a, None, [3, 4], chain()),
        Ok(Stage::Duplicate)
    );
    assert!(session.drained().is_none());
    session.finish(a, Some(&KEYS[2..]));
    assert_eq!(session.stats()[0].pending_requests, 0);
    assert_eq!(session.stats()[0].pages, 0);
    session.stage(a, None, [1, 2], chain()).unwrap();
    session.stage(b, None, [3, 4], chain()).unwrap();
    assert_eq!(session.stats()[0].pending_bytes, 32);
    session.commit(a);
    session.commit(a);
    session.finish(a, Some(&KEYS[2..]));
    assert_eq!(session.observe(b).unwrap().pages, 0);
    assert_eq!(session.store().lookup(None, [1, 2], &KEYS), Ok(3));
    session.commit(b);
    session.cancel(b);
    assert_eq!(session.stats()[0].pending_bytes, 0);
    assert_eq!(
        session.drained().unwrap().lookup(None, [3, 4], &KEYS),
        Ok(2)
    );
}

#[test]
fn read_only_stage_keeps_prior_hit_without_a_continuation() {
    let mut store = HistoryStore::<()>::new(config()).unwrap();
    store.publish(None, (), &KEYS[..1]).unwrap();
    let mut session = HistorySession::new(store, 0);
    assert_eq!(
        session.stage("work", None, (), chain()),
        Ok(Stage::ReadOnly)
    );
    let hit = session.observe("work").unwrap();
    assert_eq!(hit.pages, 1);
    assert!(hit.continuation.is_none());
    assert_eq!(session.stats()[0].pending_bytes, 0);
    session.commit("work");
    session.finish("work", Some(&KEYS[2..]));
    assert_eq!(session.store().lookup(None, (), &KEYS), Ok(1));
}

struct Chunked<'a>(&'a [u8]);

impl Read for Chunked<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let len = buf.len().min(3);
        self.0.read(&mut buf[..len])
    }
}

#[test]
fn filtered_stream_remaps_domain_names_and_preserves_age() {
    let now = Cell::new(100_000);
    let mut store = HistoryStore::<Option<u128>, _>::with_clock(config(), || now.get()).unwrap();
    let name = Some("public");
    store.publish(name, Some(0), &KEYS).unwrap();
    store.publish(None, None, &KEYS).unwrap();
    store.publish(Some("archive"), Some(0), &KEYS).unwrap();
    now.set(103_000);
    store.publish(name, Some(0), &KEYS[..1]).unwrap();
    let mut bytes = vec![];
    assert_eq!(
        store
            .write_snapshot(&mut bytes, Some(&["public".into()]))
            .unwrap()
            .pages,
        3
    );
    let mut cfg = config();
    cfg.domains.insert("alpha".into(), DomainLimits::default());
    let mut target =
        HistoryStore::<Option<u128>, _>::with_clock(cfg.clone(), || now.get()).unwrap();
    assert_eq!(target.read_snapshot(Chunked(&bytes)).unwrap().pages, 3);
    assert_eq!(target.lookup(name, Some(0), &KEYS), Ok(1));
    assert_eq!(target.lookup(name, None, &KEYS), Ok(0));
    assert_eq!(
        target.stats().iter().map(|s| s.pages).collect::<Vec<_>>(),
        vec![0, 0, 0, 3]
    );
    assert!(target.read_snapshot(&bytes[..]).is_err());
    cfg.limits.retention_seconds = 2;
    let mut target = HistoryStore::<Option<u128>, _>::with_clock(cfg, || now.get()).unwrap();
    assert_eq!(target.read_snapshot(&bytes[..]).unwrap().pages, 1);
}

#[test]
fn malformed_or_out_of_budget_streams_cannot_partially_commit() {
    let mut store = HistoryStore::<u32, _>::with_clock(config(), || 1000).unwrap();
    store.publish(None, 1, &KEYS).unwrap();
    store.publish(Some("public"), 2, &KEYS).unwrap();
    let mut bytes = vec![];
    store.write_snapshot(&mut bytes, None).unwrap();
    let reject = |cfg, now, data: &[u8]| {
        let mut target = HistoryStore::<u32, _>::with_clock(cfg, || now).unwrap();
        assert!(target.read_snapshot(data).is_err());
        assert!(
            target
                .stats()
                .iter()
                .all(|s| s.records == 0 && s.restored_pages == 0)
        );
    };
    let version = b"KEEL-HISTORY\0".len();
    assert_eq!(&bytes[version..version + 4], &1u32.to_le_bytes());
    let mut incompatible = bytes.clone();
    incompatible[version] = 2;
    reject(config(), 1001, &incompatible);
    reject(config(), 999, &bytes);
    let mut mismatch = config();
    mismatch.key_namespace = "another".into();
    reject(mismatch, 1001, &bytes);
    let mut tiny = config();
    tiny.limits.max_bytes = Some(64);
    reject(tiny, 1001, &bytes);
    let mut small = config();
    small.limits.max_pages = 4;
    reject(small, 1001, &bytes);
    let mut wrong = HistoryStore::<[u8; 4], _>::with_clock(config(), || 1001).unwrap();
    assert!(wrong.read_snapshot(&bytes[..]).is_err());
    for i in [0, bytes.len() - 40, bytes.len() - 1] {
        let mut bad = bytes.clone();
        bad[i] ^= 1;
        reject(config(), 1001, &bad);
    }
    reject(config(), 1001, &bytes[..bytes.len() - 1]);
    bytes.push(1);
    reject(config(), 1001, &bytes);
}

#[test]
fn file_publication_preserves_existing_snapshot_on_failure() {
    let path =
        std::env::temp_dir().join(format!("keel-bounded-history-{}.bin", std::process::id()));
    let mut store = HistoryStore::<u64>::new(config()).unwrap();
    assert!(store.load_file(&path).is_err());
    store.publish(None, 1, &KEYS).unwrap();
    store.save_file(&path, None).unwrap();
    let mut session = HistorySession::new(store, 128);
    session.stage(1, None, 2, chain()).unwrap();
    assert!(session.drained().is_none());
    session.cancel(1);
    assert!(
        session
            .drained()
            .unwrap()
            .save_file(&path, Some(&["invalid".into()]))
            .is_err()
    );
    let mut restored = HistoryStore::<u64>::new(config()).unwrap();
    assert_eq!(restored.load_file(&path).unwrap().pages, 3);
    assert_eq!(restored.lookup(None, 1, &KEYS), Ok(3));
    std::fs::remove_file(path).unwrap();
}

#[test]
fn global_pressure_survives_domain_turnover_and_restore() {
    let now = Cell::new(0u64);
    let mut cfg = config();
    cfg.limits.max_pages = 6;
    cfg.limits.reclaim_budget = 1;
    for i in 0..100 {
        cfg.domains
            .insert(format!("archive-{i}"), DomainLimits::default());
    }
    let mut store = HistoryStore::<u32, _>::with_clock(cfg.clone(), || now.get()).unwrap();
    for i in 0..100 {
        now.set(i);
        let name = format!("archive-{i}");
        assert!(store.publish(Some(&name), 1, &KEYS).unwrap());
    }
    assert_eq!(store.lookup(Some("archive-97"), 1, &KEYS), Ok(0));
    assert_eq!(store.lookup(Some("archive-98"), 1, &KEYS), Ok(3));
    let mut bytes = vec![];
    assert_eq!(store.write_snapshot(&mut bytes, None).unwrap().pages, 6);
    let mut restored = HistoryStore::<u32, _>::with_clock(cfg, || now.get()).unwrap();
    restored.read_snapshot(&bytes[..]).unwrap();
    now.set(100);
    restored.publish(None, 1, &KEYS).unwrap();
    assert_eq!(restored.lookup(Some("archive-98"), 1, &KEYS), Ok(0));
    assert_eq!(restored.lookup(Some("archive-99"), 1, &KEYS), Ok(3));
    assert_eq!(restored.trim_all(1, IndexSize::default(), None).pages, 6);
    restored.publish(None, 2, &KEYS).unwrap();
    assert_eq!(restored.lookup(None, 2, &KEYS), Ok(3));
}
