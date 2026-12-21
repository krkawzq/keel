//! One timer follows the prepared input across token workers and cache waits.
use crate::PreprocessInput;
use keel_observability as obs;
use std::time::Instant;

pub(super) struct Preparation {
    trace: u128,
    req: u64,
    start: Instant,
    last: Instant,
    elapsed: [u64; 5],
    phase: usize,
}

const PHASES: [(&str, &str, &str); 5] = [
    ("normalize", "normalize_us", "normalize_duration_seconds"),
    ("media", "media_us", "media_plan_duration_seconds"),
    ("render", "render_us", "render_duration_seconds"),
    ("tokenize", "tokenize_us", "tokenize_duration_seconds"),
    (
        "assemble",
        "assemble_us",
        "preprocess_assembly_duration_seconds",
    ),
];

impl Preparation {
    pub fn begin(input: &PreprocessInput) -> Self {
        let start = Instant::now();
        obs::bind(input.req_id.0, input.trace_id);
        Self {
            trace: input.trace_id,
            req: input.req_id.0,
            start,
            last: start,
            elapsed: [0; 5],
            phase: 0,
        }
    }
    pub fn next(&mut self) {
        let now = Instant::now();
        let duration = now.saturating_duration_since(self.last);
        self.elapsed[self.phase] = duration.as_micros() as u64;
        obs::observe(PHASES[self.phase].2, duration.as_secs_f64());
        self.last = now;
        self.phase += 1;
    }
    pub fn finish(mut self) {
        self.next();
    }
}
impl Drop for Preparation {
    fn drop(&mut self) {
        if !obs::trace_progress(self.trace) && self.phase == PHASES.len() {
            return;
        }
        let duration = self.start.elapsed();
        obs::observe("preprocess_duration_seconds", duration.as_secs_f64());
        let event = if self.phase == PHASES.len() {
            obs::Event::new("preprocess", "preprocess.completed").label("stage", "preprocess")
        } else {
            obs::Event::new("preprocess", "preprocess.interrupted")
                .label("stage", PHASES[self.phase].0)
                .duration("partial_us", self.last.elapsed())
        };
        let mut event = event
            .trace(self.trace)
            .req(self.req)
            .duration("duration_us", duration);
        for (timing, (_, key, _)) in self.elapsed.iter().zip(PHASES).take(self.phase) {
            event = event.num(key, *timing);
        }
        event.emit();
    }
}
