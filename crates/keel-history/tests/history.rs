use keel_history::{Backend, BackendError, ClickHouse, ClickHouseConfig, History, Options};
use keel_observability::{Page, Query, Record, View};
use std::{
    fs,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_micros() as u64
}
fn record(sequence: u64) -> Record {
    Record {
        request_id: format!("{:032x}", 1),
        timestamp_us: now(),
        instance: format!("test-{}", std::process::id()),
        source: "server".into(),
        component: "gateway".into(),
        event: "request.completed".into(),
        sequence,
        level: "info".into(),
        req_id: u64::MAX.to_string(),
        fields: serde_json::Map::from_iter([
            ("tier".into(), "a\n'b\\c 中文".into()),
            ("outcome".into(), "success".into()),
            ("tokens".into(), u64::MAX.into()),
        ]),
    }
}
#[test]
fn validates_destination_and_worker_limits() {
    for endpoint in [
        "file:///tmp/db",
        "http://user:pass@localhost",
        "https://localhost/?query=sql",
        "http://db/path",
        "#",
    ] {
        assert!(
            ClickHouse::new(ClickHouseConfig {
                endpoint: endpoint.into(),
                ..Default::default()
            })
            .is_err()
        );
    }
    assert!(
        ClickHouse::new(ClickHouseConfig {
            table: "a.b".into(),
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        Options {
            batch_size: 0,
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        Options {
            flush_ms: 0,
            ..Default::default()
        }
        .validate()
        .is_err()
    );
}

#[test]
#[ignore = "requires isolated ClickHouse; creates a uniquely named table with TTL"]
fn clickhouse_live() {
    let cfg = ClickHouseConfig {
        endpoint: std::env::var("KEEL_TEST_CLICKHOUSE").unwrap(),
        table: format!("keel_test_{}", now()),
        ..Default::default()
    };
    let db = ClickHouse::new(cfg).unwrap();
    let first = record(0);
    let mut second = record(1);
    second.component = "engine".into();
    second.event = "engine.failed".into();
    second.level = "error".into();
    second.timestamp_us = first.timestamp_us + 10;
    let mut third = record(2);
    third.timestamp_us = second.timestamp_us + 10;
    third.request_id = format!("{:032x}", 2);
    third.fields.insert("slow".into(), true.into());
    let mut expired = record(3);
    expired.timestamp_us = 1;
    let batch = vec![first.clone(), second, third, expired];
    db.insert(&batch).unwrap();
    db.insert(&batch).unwrap();
    let mut q = Query {
        view: View::Requests,
        limit: 1,
        ..Default::default()
    };
    let page = db.query(&q).unwrap();
    assert!(page.truncated);
    assert_eq!(page.records[0].sequence, 2);
    q.limit = 100;
    q.view = View::Incidents;
    let page = db.query(&q).unwrap();
    assert!(!page.truncated);
    assert_eq!(
        page.records.iter().map(|r| r.sequence).collect::<Vec<_>>(),
        [2, 1]
    );
    q.view = View::Detail;
    q.request_id = first.request_id.clone();
    q.tier = first.fields["tier"].as_str().unwrap().to_owned();
    let page = db.query(&q).unwrap();
    assert_eq!(
        page.records.iter().map(|r| r.sequence).collect::<Vec<_>>(),
        [0, 1]
    );
    assert_eq!(page.records[0].fields, first.fields);
    q.before_us = first.timestamp_us + 10;
    q.since_us = first.timestamp_us;
    assert_eq!(db.query(&q).unwrap().records.len(), 1);
    q.tier = "unmatched".into();
    assert!(db.query(&q).unwrap().records.is_empty());
    db.insert(&(4..256).map(record).collect::<Vec<_>>())
        .unwrap();
    let all = db
        .query(&Query {
            limit: 500,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(all.records.len(), 255);
    let latest = db.query(&Query::default()).unwrap();
    assert_eq!(latest.records.len(), 100);
    assert!(latest.truncated);
    assert_eq!(
        db.query(&Query {
            active: true,
            ..Default::default()
        })
        .unwrap_err(),
        BackendError::InvalidQuery
    );
}

#[derive(Default)]
struct Mock {
    healthy: AtomicBool,
    written: Mutex<Vec<u64>>,
    attempts: AtomicU64,
}
impl Backend for Mock {
    fn destination(&self) -> String {
        "local".into()
    }
    fn insert(&self, r: &[Record]) -> Result<(), BackendError> {
        self.attempts.fetch_add(1, Ordering::SeqCst);
        if !self.healthy.load(Ordering::SeqCst) {
            return Err(BackendError::Unauthorized);
        }
        self.written
            .lock()
            .unwrap()
            .extend(r.iter().map(|v| v.sequence));
        Ok(())
    }
    fn query(&self, _: &Query) -> Result<Page, BackendError> {
        Err(BackendError::Unauthorized)
    }
}
fn wait(mut f: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !f() {
        assert!(Instant::now() < deadline, "worker did not finish");
        thread::sleep(Duration::from_millis(10));
    }
}
fn dir() -> PathBuf {
    std::env::temp_dir().join(format!("keel-spool-{}-{}", std::process::id(), now()))
}

#[test]
fn spool_replays_across_restart_in_order_and_excludes_other_masters() {
    let path = dir();
    let mock = Arc::new(Mock::default());
    let opt = Options {
        spool_dir: Some(path.clone()),
        batch_size: 2,
        ..Default::default()
    };
    {
        let h = History::start(mock.clone(), opt.clone()).unwrap();
        assert!(History::start(mock.clone(), opt.clone()).is_err());
        h.submit(&[record(1), record(2), record(3)]);
        wait(|| h.stats()["pending_disk_bytes"].as_u64().unwrap() > 0);
        let reply = h
            .query(Query::default())
            .unwrap()
            .recv_timeout(Duration::from_secs(1))
            .unwrap();
        assert_eq!(reply.unwrap_err(), "history query failed");
        assert_eq!(h.stats()["last_read_error"], "unauthorized");
        assert_eq!(h.stats()["last_write_error"], "unauthorized");
    }
    mock.healthy.store(true, Ordering::SeqCst);
    let h = History::start(mock.clone(), opt.clone()).unwrap();
    wait(|| h.stats()["written"] == 3 && h.stats()["pending_disk_bytes"] == 0);
    h.submit(&[record(4)]);
    wait(|| h.stats()["written"] == 4);
    drop(h);
    assert_eq!(*mock.written.lock().unwrap(), [1, 2, 3, 4]);
    fs::write(path.join("destination"), "another").unwrap();
    assert!(History::start(mock, opt).is_err());
    fs::remove_dir_all(path).unwrap();
}
#[test]
fn spool_bounds_and_quarantines_corrupt_packets() {
    let path = dir();
    let mock = Arc::new(Mock::default());
    let opt = Options {
        spool_dir: Some(path.clone()),
        batch_size: 1,
        spool_bytes: 4096,
        ..Default::default()
    };
    {
        let h = History::start(mock.clone(), opt.clone()).unwrap();
        h.submit(&(0..30).map(record).collect::<Vec<_>>());
        wait(|| h.stats()["dropped"].as_u64().unwrap() > 0);
        assert!(h.stats()["pending_disk_bytes"].as_u64().unwrap() <= 4096);
    }
    fs::write(path.join("00000000000000000001.batch"), b"invalid").unwrap();
    mock.healthy.store(true, Ordering::SeqCst);
    let h = History::start(mock.clone(), opt.clone()).unwrap();
    wait(|| h.stats()["written"].as_u64().unwrap() > 0);
    assert!(h.stats()["spool_errors"].as_u64().unwrap() > 0);
    assert_eq!(mock.written.lock().unwrap()[0], 1);
    assert!(path.join("00000000000000000001.bad").exists());
    drop(h);
    fs::remove_dir_all(path).unwrap();
}
#[test]
fn transient_failure_recovers_without_disk() {
    let mock = Arc::new(Mock::default());
    let h = History::start(
        mock.clone(),
        Options {
            batch_size: 1,
            ..Default::default()
        },
    )
    .unwrap();
    h.submit(&[record(1)]);
    wait(|| h.stats()["write_errors"] == 1);
    mock.healthy.store(true, Ordering::SeqCst);
    wait(|| h.stats()["written"] == 1);
    assert_eq!(mock.written.lock().unwrap().as_slice(), [1]);
}

struct Blocked {
    entered: mpsc::SyncSender<()>,
    release: Mutex<mpsc::Receiver<()>>,
}
impl Backend for Blocked {
    fn destination(&self) -> String {
        "blocked".into()
    }
    fn insert(&self, _: &[Record]) -> Result<(), BackendError> {
        self.entered.try_send(()).ok();
        self.release
            .lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(4))
            .ok();
        Ok(())
    }
    fn query(&self, _: &Query) -> Result<Page, BackendError> {
        Ok(Page {
            records: vec![],
            truncated: false,
            source: "history".into(),
        })
    }
}
#[test]
fn stalled_inserts_do_not_block_readers_or_producers() {
    let (tx, rx) = mpsc::sync_channel(1);
    let (release, block) = mpsc::channel();
    let h = History::start(
        Arc::new(Blocked {
            entered: tx,
            release: Mutex::new(block),
        }),
        Options {
            batch_size: 1,
            queue_batches: 1,
            ..Default::default()
        },
    )
    .unwrap();
    h.submit(&[record(0)]);
    rx.recv_timeout(Duration::from_secs(2)).unwrap();
    h.submit(&[record(1)]);
    let backlog = h.stats()["queued_bytes"].as_u64().unwrap();
    assert!(backlog > 0);
    let burst: Vec<_> = (2..2051).map(record).collect();
    thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| h.submit(&burst));
        }
    });
    assert_eq!(h.stats()["dropped"], 8 * burst.len());
    assert_eq!(h.stats()["queued_bytes"], backlog);
    assert!(
        h.query(Query::default())
            .unwrap()
            .recv_timeout(Duration::from_secs(1))
            .unwrap()
            .is_ok()
    );
    drop(release);
    wait(|| h.stats()["written"] == 2);
    assert_eq!(h.stats()["queued_bytes"], 0);
    h.submit(&[record(2051)]);
    wait(|| h.stats()["written"] == 3);
    assert_eq!(h.stats()["dropped"], 8 * burst.len());
}

#[test]
fn query_pressure_isolated_from_inserts() {
    struct SlowQuery {
        entered: mpsc::SyncSender<()>,
        release: Mutex<mpsc::Receiver<()>>,
    }
    impl Backend for SlowQuery {
        fn destination(&self) -> String {
            "slow-reader".into()
        }
        fn insert(&self, _: &[Record]) -> Result<(), BackendError> {
            Ok(())
        }
        fn query(&self, _: &Query) -> Result<Page, BackendError> {
            self.entered.try_send(()).ok();
            self.release
                .lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(4))
                .ok();
            Err(BackendError::Transport)
        }
    }
    let (entered, rx) = mpsc::sync_channel(1);
    let (release, block) = mpsc::channel();
    let h = History::start(
        Arc::new(SlowQuery {
            entered,
            release: Mutex::new(block),
        }),
        Options {
            batch_size: 1,
            query_capacity: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let one = h.query(Query::default()).unwrap();
    rx.recv_timeout(Duration::from_secs(2)).unwrap();
    let _two = h.query(Query::default()).unwrap();
    assert!(h.query(Query::default()).is_err());
    assert_eq!(h.stats()["read_rejections"], 1);
    h.submit(&[record(42)]);
    wait(|| h.stats()["written"] == 1);
    drop(release);
    assert!(one.recv_timeout(Duration::from_secs(1)).unwrap().is_err());
}
