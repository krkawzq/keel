use std::collections::HashMap;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use keel_multithread::{LaneConfig, Pool, PoolConfig};
use keel_protocol::ToolType;
use keel_render::{
    FinishReason, OutputEvent, OutputSpec, OutputTool, PublishMode, ToolChoiceSpec, ToolIdentity,
    Usage, assemble,
};
use keel_stream::{
    ChunkSink, Feedback, RequestId, StreamConfig, StreamEvent, StreamInit, StreamSlot, StreamTable,
};
use parking_lot::Mutex;

pub const MODES: [PublishMode; 2] = [PublishMode::Incremental, PublishMode::Atomic];

pub fn pool(threads: usize, cpus: Option<Vec<usize>>) -> Pool {
    Pool::new(PoolConfig {
        threads,
        cpus,
        lanes: vec![LaneConfig::new("output")],
        ..PoolConfig::default()
    })
    .unwrap()
}

#[derive(Default)]
struct SinkState {
    events: HashMap<RequestId, Vec<StreamEvent>>,
    sends: usize,
}

#[derive(Default)]
pub struct Collected(Mutex<SinkState>);

impl Collected {
    pub fn take(&self, req: RequestId) -> Vec<StreamEvent> {
        self.0.lock().events.remove(&req).unwrap_or_default()
    }

    pub fn sends(&self) -> usize {
        self.0.lock().sends
    }
}

impl ChunkSink for Collected {
    fn send(&self, req: RequestId, events: Vec<StreamEvent>) {
        let mut state = self.0.lock();
        state.sends += 1;
        state.events.entry(req).or_default().extend(events);
    }
}

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn below(&mut self, limit: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (self.0 >> 32) as usize % limit
    }
}

struct Request {
    slot: Arc<StreamSlot>,
    scripts: Vec<Arc<[u32]>>,
    epoch: u32,
    pos: usize,
    finish: FinishReason,
    finish_sent: bool,
    active: bool,
}

pub struct MockHost {
    table: StreamTable,
    requests: Vec<Request>,
    pub sink: Arc<Collected>,
    pub feedback: Vec<Feedback>,
}

impl MockHost {
    pub fn new(pool: &Pool) -> Self {
        Self {
            table: StreamTable::new(pool, pool.lane("output").unwrap()),
            requests: Vec::new(),
            sink: Arc::default(),
            feedback: Vec::new(),
        }
    }

    pub fn admit(
        &mut self,
        init: StreamInit,
        config: StreamConfig,
        scripts: Vec<Arc<[u32]>>,
        finish: FinishReason,
    ) -> RequestId {
        let req = self.requests.len() as RequestId;
        let slot = self.table.admit(req, init, config, self.sink.clone());
        self.requests.push(Request {
            slot,
            scripts,
            epoch: 0,
            pos: 0,
            finish,
            finish_sent: false,
            active: true,
        });
        req
    }

    fn step(&mut self, rng: &mut Rng) {
        for request in self.requests.iter_mut().filter(|request| request.active) {
            let script = &request.scripts[request.epoch as usize];
            if request.pos < script.len() {
                let end = (request.pos + 1 + rng.below(4)).min(script.len());
                if request
                    .slot
                    .append(request.epoch, &script[request.pos..end])
                {
                    request.pos = end;
                }
            }
            if request.pos == script.len() && !request.finish_sent {
                request.finish_sent = request.slot.finish(request.epoch, request.finish);
            }
        }
        self.table.schedule();
    }

    fn drain(&mut self) {
        self.table.drain_feedback(|feedback| {
            match feedback {
                Feedback::Retry { req, epoch, from } => {
                    let request = &mut self.requests[req as usize];
                    assert_eq!(epoch, request.epoch + 1);
                    assert_eq!(request.slot.epoch(), epoch);
                    assert!(!request.slot.append(request.epoch, &[0]));
                    assert!(!request.slot.finish(request.epoch, FinishReason::Abort));
                    assert!(from <= request.pos);
                    let previous = &request.scripts[request.epoch as usize];
                    let next = &request.scripts[epoch as usize];
                    assert_eq!(&previous[..from], &next[..from]);
                    request.epoch = epoch;
                    request.pos = from;
                    request.finish_sent = false;
                }
                Feedback::Stop { req, at } => {
                    let request = &mut self.requests[req as usize];
                    assert!(at <= request.pos);
                    request.pos = at;
                    request.active = false;
                }
                Feedback::Done { req } | Feedback::Fail { req, .. } => {
                    let request = &mut self.requests[req as usize];
                    request.active = false;
                    let epoch = request.slot.epoch();
                    assert!(!request.slot.append(epoch, &[0]));
                    assert!(!request.slot.finish(epoch, FinishReason::Abort));
                }
            }
            self.feedback.push(feedback);
        });
    }

    pub fn run(&mut self, seed: u64, max_feedback_delay: usize) {
        self.run_steps(seed, max_feedback_delay, None);
    }

    pub fn run_steps(
        &mut self,
        seed: u64,
        max_feedback_delay: usize,
        step_interval: Option<Duration>,
    ) {
        let mut rng = Rng::new(seed);
        let mut steps_until_drain = 0;
        let deadline = Instant::now() + Duration::from_secs(10);
        while !self.table.is_empty() {
            assert!(
                Instant::now() < deadline,
                "mock host did not reach terminal feedback"
            );
            self.step(&mut rng);
            if steps_until_drain == 0 {
                self.drain();
                steps_until_drain = rng.below(max_feedback_delay + 1);
            } else {
                steps_until_drain -= 1;
            }
            if self.table.is_empty() {
                break;
            }
            if let Some(interval) = step_interval {
                thread::sleep(interval);
            } else if self
                .requests
                .iter()
                .all(|req| !req.active || req.finish_sent)
            {
                thread::yield_now();
            }
        }
    }
}

pub fn observed(events: Vec<StreamEvent>, reason: FinishReason) -> (Vec<OutputEvent>, Usage) {
    let mut events = events;
    assert_eq!(events.pop(), Some(StreamEvent::Finish(reason)));
    if matches!(events.last(), Some(StreamEvent::StopSequence(_))) {
        let _ = events.pop();
    }
    let Some(StreamEvent::Usage(usage)) = events.pop() else {
        panic!("missing final usage");
    };
    let output = events.into_iter().map(|event| {
        let StreamEvent::Output(event) = event else {
            panic!("unexpected output event: {event:?}");
        };
        event
    });
    (assemble(output), usage)
}

pub fn tool_spec(mode: PublishMode) -> OutputSpec {
    OutputSpec {
        tool_choice: ToolChoiceSpec::Auto,
        effective_tools: vec![OutputTool {
            model_name: "f".into(),
            identity: ToolIdentity {
                kind: ToolType::Function,
                name: "f".into(),
                namespace: None,
            },
            validator: None,
            closed_keys: None,
        }],
        parallel_tool_calls: true,
        publish: mode,
        ..OutputSpec::default()
    }
}

pub fn once(
    mut init: StreamInit,
    tokens: &[u32],
    finish: FinishReason,
) -> (Vec<OutputEvent>, Usage) {
    let mut events = Vec::new();
    for &token in tokens {
        init.parser
            .push(token, init.detokenizer.push(token), &mut events)
            .unwrap();
    }
    init.parser.finish(finish, &mut events).unwrap();
    (assemble(events), init.parser.usage())
}

pub fn wait_idle(pool: &Pool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let stats = pool.stats();
        let lane = stats.lane("output").unwrap();
        if lane.running == 0 && lane.queued == 0 {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "stream tasks did not become idle"
        );
        thread::yield_now();
    }
}

pub fn setup(
    pool: &Pool,
    init: StreamInit,
    config: StreamConfig,
) -> (StreamTable, Arc<StreamSlot>, Arc<Collected>) {
    let mut table = StreamTable::new(pool, pool.lane("output").unwrap());
    let sink = Arc::new(Collected::default());
    let slot = table.admit(7, init, config, sink.clone());
    (table, slot, sink)
}

pub fn drain(table: &mut StreamTable, pool: &Pool) -> Vec<Feedback> {
    wait_idle(pool);
    let mut feedback = Vec::new();
    table.drain_feedback(|item| feedback.push(item));
    feedback
}

pub fn hold_boundary(mut init: StreamInit, tokens: &[u32]) -> usize {
    for (pos, &token) in tokens.iter().enumerate() {
        init.parser
            .push(token, init.detokenizer.push(token), &mut Vec::new())
            .unwrap();
        if init.parser.holding() {
            return pos;
        }
    }
    panic!("atomic parser never held a tool group");
}
