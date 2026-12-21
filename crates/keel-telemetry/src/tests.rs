use super::*;
use keel_link::{DialSpec, LinkAddr, LinkConfig, Retry};
use serde_json::json;

struct Links {
    receiver: Link,
    sender: Link,
    addr: Addr,
}

impl Links {
    fn new() -> Self {
        Self::with_limits(keel_link::Limits::default())
    }
    fn with_limits(limits: keel_link::Limits) -> Self {
        let receiver = Link::new(LinkConfig {
            name: "cluster-east".into(),
            listen: Some(LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
            ..LinkConfig::default()
        })
        .unwrap();
        let sender = Link::new(LinkConfig {
            name: "worker".into(),
            limits,
            ..LinkConfig::default()
        })
        .unwrap();
        let addr = Addr {
            peer: sender.peer(receiver.name()),
            ep: EpId::of("router"),
        };
        Self {
            receiver,
            sender,
            addr,
        }
    }

    fn connect(&self) {
        self.sender
            .dial(DialSpec {
                name: self.receiver.name().into(),
                addr: self.receiver.local_addr().unwrap(),
                retry: Retry::Never,
            })
            .unwrap();
        self.until(|| {
            self.sender.session(self.addr.peer).is_some()
                && self
                    .receiver
                    .session(self.receiver.peer(self.sender.name()))
                    .is_some()
        });
    }

    fn until(&self, mut check: impl FnMut() -> bool) {
        let start = Instant::now();
        loop {
            self.sender.poll();
            self.receiver.poll();
            if check() {
                return;
            }
            assert!(start.elapsed() < Duration::from_secs(5));
            thread::sleep(Duration::from_micros(100));
        }
    }
}

fn record(id: u64) -> Record {
    Record {
        instance: "test-worker".into(),
        source: "worker".into(),
        component: "gateway".into(),
        event: "request.completed".into(),
        level: "info".into(),
        sequence: id,
        request_id: format!("{id:032x}"),
        req_id: id.to_string(),
        fields: serde_json::Map::from_iter([
            ("delivery_tps".into(), json!(24.5)),
            ("tokens".into(), json!(128)),
            ("stream".into(), json!(true)),
            ("model".into(), json!("test\nmodel")),
        ]),
        ..Default::default()
    }
}

#[test]
fn ordered_batches_across_delayed_tcp_dial() {
    let links = Links::new();
    let (tx, rx) = mpsc::channel();
    let master = collect(&links.receiver, move |records| tx.send(records).is_ok()).unwrap();
    let client = forward(&links.sender, links.addr).unwrap();
    let records: Vec<_> = (1..=257).map(record).collect();
    client.submit(&records);
    // Master-local observations go directly to its recorder.
    master.submit(&records);
    links.connect();
    let mut received = Vec::new();
    links.until(|| {
        for batch in rx.try_iter() {
            received.extend(batch);
        }
        received.len() >= records.len()
    });
    assert_eq!(
        serde_json::to_value(&received).unwrap(),
        serde_json::to_value(&records).unwrap()
    );
    assert!(links.sender.session(links.addr.peer).is_some());
}

#[test]
fn handoff_retargets_unsent_batches_without_replaying_admitted_records() {
    let links = Links::new();
    let mut old = links.receiver.endpoint(MASTER, Default::default()).unwrap();
    links.connect();
    let next = Link::new(LinkConfig {
        name: "cluster-west".into(),
        listen: Some(LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
        ..Default::default()
    })
    .unwrap();
    let peer = links
        .sender
        .dial(DialSpec {
            name: next.name().into(),
            addr: next.local_addr().unwrap(),
            retry: Retry::Never,
        })
        .unwrap();
    let mut new = next.endpoint(MASTER, Default::default()).unwrap();
    let route = CollectorRoute::from(links.addr);
    let client = route.clone().forward(&links.sender).unwrap();
    let read = |ep: &mut Endpoint| {
        links.until(|| {
            next.poll();
            ep.pending() != 0
        });
        let Some(Incoming::Message(msg)) = ep.poll() else {
            panic!("expected batch")
        };
        let (_, data) = msg.take(&BATCH).unwrap();
        data.decode("worker")
            .unwrap()
            .into_iter()
            .map(|r| r.sequence)
            .collect::<Vec<_>>()
    };
    client.submit(&[record(1)]);
    assert_eq!(read(&mut old), [1]);

    // Withhold both receipts. Both sessions remain live throughout.
    route.redirect(Addr { peer, ..links.addr });
    client.submit(&[record(2)]);
    assert_eq!(read(&mut new), [2]);
    route.redirect(links.addr);
    client.submit(&[record(3)]);
    assert_eq!(read(&mut old), [3]);

    // Lose the current route before local admission. The queued batch can
    // still reach the other collector within its original age budget.
    links.sender.close_session(links.addr.peer);
    client.submit(&[record(4)]);
    thread::sleep(TICK * 2);
    route.redirect(Addr { peer, ..links.addr });
    assert_eq!(read(&mut new), [4]);
}

#[test]
fn rejects_mismatched_source_and_recorder_pressure_without_closing_the_session() {
    let links = Links::new();
    let (tx, rx) = mpsc::channel();
    let _master = collect(&links.receiver, move |records| {
        records[0].sequence != 3 && tx.send(records).is_ok()
    })
    .unwrap();
    let mut ep = links.sender.endpoint(EXPORTER, Default::default()).unwrap();
    links.connect();
    let target = Addr {
        peer: links.addr.peer,
        ep: EpId::of(MASTER),
    };
    let mut wrong = record(1);
    wrong.source = "cluster-east".into();
    for (id, r) in [(1, wrong), (3, record(3)), (2, record(2))] {
        let (tx, batch) = mpsc::sync_channel(1);
        batch::submit(&tx, &[r]);
        ep.send(
            target,
            &BATCH,
            (id, batch.recv().unwrap().payload),
            Default::default(),
        )
        .unwrap();
        links.until(|| ep.pending() != 0);
        let Some(Incoming::Message(ack)) = ep.poll() else {
            panic!()
        };
        let (correlation, accepted, _) = ack.take(&RECEIPT).unwrap();
        assert_eq!((correlation, accepted), (id, id == 2));
    }
    assert_eq!(rx.try_recv().unwrap()[0].sequence, 2);
    assert!(rx.try_recv().is_err());
}

#[test]
fn receipt_must_match_the_senders_current_batch() {
    let links = Links::new();
    let mut collector = links.receiver.endpoint(MASTER, Default::default()).unwrap();
    let mut sender = links.sender.endpoint(EXPORTER, Default::default()).unwrap();
    links.connect();
    let route = CollectorRoute::from(links.addr);
    let (tx, rx) = mpsc::sync_channel(1);
    batch::submit(&tx, &[record(1)]);
    let batch = rx.recv().unwrap();
    thread::scope(|scope| {
        let out =
            scope.spawn(|| deliver(&links.sender, &mut sender, &route, &batch, &OnceLock::new()));
        links.until(|| collector.pending() != 0);
        let Some(Incoming::Message(data)) = collector.poll() else {
            panic!()
        };
        let from = data.from();
        let (id, _) = data.take(&BATCH).unwrap();
        let tuning = Tuning {
            level: Some("debug".into()),
            sample_ratio: Some(0.5),
            ..Default::default()
        };
        collector
            .send(from, &RECEIPT, (id + 1, false, None), Default::default())
            .unwrap();
        collector
            .send(
                from,
                &RECEIPT,
                (id, true, Some((tuning, u64::MAX))),
                Default::default(),
            )
            .unwrap();
        links.until(|| out.is_finished());
        assert_eq!(out.join().unwrap(), "keel_telemetry_acknowledged_total");
    });
    batch::submit(&tx, &[record(2)]);
    let batch = rx.recv().unwrap();
    thread::scope(|scope| {
        let out =
            scope.spawn(|| deliver(&links.sender, &mut sender, &route, &batch, &OnceLock::new()));
        links.until(|| collector.pending() != 0);
        let Some(Incoming::Message(data)) = collector.poll() else {
            panic!()
        };
        let from = data.from();
        let (id, _) = data.take(&BATCH).unwrap();
        // Returning to the same session does not restore an old receipt's authority.
        route.redirect(Addr {
            peer: links.sender.peer("other"),
            ..links.addr
        });
        route.redirect(links.addr);
        collector
            .send(from, &RECEIPT, (id, true, None), Default::default())
            .unwrap();
        links.until(|| out.is_finished());
        assert_eq!(out.join().unwrap(), "keel_telemetry_unconfirmed_total");
    });
}

#[test]
fn bounded_queue_splits_by_bytes_and_skips_invalid_records() {
    let mut large = record(1);
    large
        .fields
        .insert("value".into(), json!("k".repeat(40_000)));
    let mut oversized = record(2);
    oversized
        .fields
        .insert("value".into(), json!("t".repeat(70_000)));
    let mut nested = record(3);
    nested.fields.insert("value".into(), json!({"bad":true}));
    let (tx, rx) = mpsc::sync_channel(2);
    batch::submit(&tx, &[large.clone(), oversized, nested, large, record(4)]);
    batch::submit(&tx, &[record(5)]);
    let delivered = rx
        .try_iter()
        .flat_map(|batch| batch.payload.decode("worker").unwrap())
        .map(|r| r.sequence)
        .collect::<Vec<_>>();
    assert_eq!(delivered, [1, 1, 4]);
    batch::submit(&tx, &[record(6)]);
    assert_eq!(rx.try_recv().unwrap().count, 1);
}

#[test]
fn shutdown_is_bounded_and_releases_the_endpoint_without_a_peer() {
    let links = Links::new();
    assert!(
        forward(
            &links.sender,
            Addr {
                peer: Peer::LOCAL,
                ep: links.addr.ep
            }
        )
        .is_err()
    );
    let client = forward(&links.sender, links.addr).unwrap();
    let rows = (0..3000).map(record).collect::<Vec<_>>();
    client.submit(&rows);
    let started = Instant::now();
    drop(client);
    assert!(started.elapsed() < MAX_AGE);
    drop(forward(&links.sender, links.addr).unwrap());
}

#[test]
fn sender_handles_oversized_frames_and_lost_receipts_without_replay() {
    let links = Links::with_limits(keel_link::Limits {
        send_high_water: 1024,
        ..Default::default()
    });
    let mut ep = links.sender.endpoint(EXPORTER, Default::default()).unwrap();
    let mut receiver = links.receiver.endpoint(MASTER, Default::default()).unwrap();
    let route = CollectorRoute::from(links.addr);
    links.connect();
    let (tx, rx) = mpsc::sync_channel(1);
    let mut large = record(1);
    large.fields.insert("field".into(), json!("x".repeat(2048)));
    batch::submit(&tx, &[large]);
    assert_eq!(
        deliver(
            &links.sender,
            &mut ep,
            &route,
            &rx.recv().unwrap(),
            &OnceLock::new()
        ),
        "keel_telemetry_send_failures_total"
    );
    assert!(links.sender.session(links.addr.peer).is_some());

    batch::submit(&tx, &[record(2)]);
    let batch = rx.recv().unwrap();
    thread::scope(|scope| {
        let out = scope.spawn(|| deliver(&links.sender, &mut ep, &route, &batch, &OnceLock::new()));
        links.until(|| receiver.pending() != 0);
        let Some(Incoming::Message(msg)) = receiver.poll() else {
            panic!()
        };
        let (_, data) = msg.take(&BATCH).unwrap();
        assert_eq!(data.decode("worker").unwrap()[0].sequence, 2);
        links.receiver.close();
        links.until(|| out.is_finished());
        assert_eq!(out.join().unwrap(), "keel_telemetry_unconfirmed_total");
    });
}
