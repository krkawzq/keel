use keel_multithread::{LaneConfig, Pool, PoolConfig};
use keel_observability::{Config, Query};
use keel_render::{FinishReason, OutputError, OutputEvent, OutputParser, ParseRecovery, Usage};
use keel_stream::{ChunkSink, Feedback, StreamConfig, StreamEvent, StreamInit, StreamTable};
use keel_tokenize::{TokenRole, Tokenizer};
use std::{
    sync::{Arc, mpsc},
    time::Duration,
};

#[derive(Clone, Default)]
struct Recovering {
    pending: Vec<ParseRecovery>,
    holding: bool,
}

impl OutputParser for Recovering {
    fn recovery_codes(&self) -> &'static [&'static str] {
        &["unexpected_marker"]
    }

    fn drain_recoveries(&mut self, out: &mut Vec<ParseRecovery>) {
        out.append(&mut self.pending);
    }

    fn push(
        &mut self,
        token: u32,
        text: &str,
        events: &mut Vec<OutputEvent>,
    ) -> Result<(), OutputError> {
        if token == 1 {
            self.holding = true;
            return Err(OutputError {
                code: "bad_group",
                message: "invalid group",
                internal: false,
            });
        }
        self.pending.push(ParseRecovery {
            code: "unexpected_marker",
            count: 2,
        });
        events.push(OutputEvent::Content(text.to_owned()));
        Ok(())
    }

    fn finish(
        &mut self,
        reason: FinishReason,
        _: &mut Vec<OutputEvent>,
    ) -> Result<(), OutputError> {
        if reason == FinishReason::Stop {
            return Err(OutputError {
                code: "invalid_stop",
                message: "incomplete output",
                internal: false,
            });
        }
        self.pending.push(ParseRecovery {
            code: "undeclared",
            count: 1,
        });
        Ok(())
    }

    fn snapshot(&self) -> Box<dyn OutputParser> {
        Box::new(self.clone())
    }
    fn holding(&self) -> bool {
        self.holding
    }
    fn usage(&self) -> Usage {
        Usage::default()
    }
}

struct Sink(mpsc::Sender<Vec<StreamEvent>>);

impl ChunkSink for Sink {
    fn send(&self, _: u64, events: Vec<StreamEvent>) {
        self.0.send(events).unwrap();
    }
}

#[test]
fn recoveries_are_reported_once_per_batch_and_at_finish_without_blocking_output() {
    let guard = keel_observability::start(
        Config {
            stderr: false,
            sample_ratio: 1.,
            ..Default::default()
        },
        "test",
        None,
    )
    .unwrap();
    let pool = Pool::new(PoolConfig {
        threads: 1,
        lanes: vec![LaneConfig::new("output")],
        ..Default::default()
    })
    .unwrap();
    let mut table = StreamTable::new(&pool, pool.lane("output").unwrap());
    let tokenizer = Tokenizer::from_json(r#"{
        "version":"1.0",
        "model":{"type":"WordLevel","unk_token":"x","vocab":{"x":0,"y":1}},
        "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}
    }"#).unwrap();
    let init = || StreamInit {
        parser: Box::new(Recovering::default()),
        detokenizer: tokenizer.detokenizer(|_| TokenRole::Text).unwrap(),
        stop: vec![],
    };
    let (tx, rx) = mpsc::channel();
    let sink = Arc::new(Sink(tx));
    let slot = table.admit(7, init(), StreamConfig::default(), sink.clone());
    assert!(slot.append(0, &[0]));
    table.schedule();
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        [StreamEvent::Output(OutputEvent::Content("x".into()))]
    );
    assert!(slot.finish(0, FinishReason::Eos));
    table.schedule();
    let last = rx.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(last.last(), Some(&StreamEvent::Finish(FinishReason::Eos)));
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while !table.is_empty() {
        table.drain_feedback(|f| assert!(matches!(f, Feedback::Done { req: 7 })));
        assert!(std::time::Instant::now() < deadline);
        std::thread::yield_now();
    }

    guard.flush();
    let mut records = keel_observability::query(Query {
        event: "stream.parse_recovered".into(),
        limit: 8,
        ..Default::default()
    })
    .unwrap()
    .records;
    records.sort_by_key(|r| r.sequence);
    assert_eq!(records.len(), 2);
    assert!(
        records
            .iter()
            .all(|r| r.req_id == "7" && r.component == "stream")
    );
    assert_eq!(records[0].fields["recovery_code"], "unexpected_marker");
    assert_eq!(records[0].fields["count"], 2);
    assert_eq!(records[1].fields["recovery_code"], "other");
    assert_eq!(records[1].fields["count"], 1);

    // Replay of the prefix while reconstructing an atomic checkpoint is invisible.
    let slot = table.admit(8, init(), StreamConfig::default(), sink.clone());
    assert!(slot.append(0, &[0, 1]));
    table.schedule();
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        [StreamEvent::Output(OutputEvent::Content("x".into()))]
    );
    let mut retry = None;
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while retry.is_none() {
        table.drain_feedback(|f| retry = Some(f));
        assert!(std::time::Instant::now() < deadline);
        std::thread::yield_now();
    }
    assert_eq!(
        retry,
        Some(Feedback::Retry {
            req: 8,
            from: 1,
            epoch: 1
        })
    );
    assert!(!slot.append(0, &[0]));
    assert!(slot.finish_batch(1, &[0], &[], FinishReason::Eos));
    table.schedule();
    let last = rx.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(last.last(), Some(&StreamEvent::Finish(FinishReason::Eos)));
    guard.flush();
    let mut events: Vec<_> = keel_observability::query(Query {
        event: "stream.parse_recovered".into(),
        limit: 16,
        ..Default::default()
    })
    .unwrap()
    .records
    .into_iter()
    .filter(|r| r.req_id == "8")
    .collect();
    events.sort_by_key(|r| r.sequence);
    assert_eq!(events.len(), 3);
    assert_eq!(events[0].fields["output_epoch"], 0);
    assert_eq!(events[1].fields["output_epoch"], 1);
    assert_eq!(events[2].fields["recovery_code"], "other");

    // A matched stop still runs finish-time validation.
    let mut stop = init();
    stop.stop.push("x".into());
    let slot = table.admit(
        9,
        stop,
        StreamConfig {
            max_retries: 0,
            ..Default::default()
        },
        sink,
    );
    assert!(slot.append(0, &[0]));
    table.schedule();
    assert!(matches!(
        rx.recv_timeout(Duration::from_secs(5)).unwrap().as_slice(),
        [StreamEvent::Error(OutputError {
            code: "invalid_stop",
            ..
        })]
    ));
}
