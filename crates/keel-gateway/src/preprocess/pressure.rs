//! Worker-local measurements. Heartbeats never need to inspect request tables.
use super::CompilerPressure;
use keel_multithread::PoolPressure;
use keel_router::wire::PreprocessPressure;
use std::time::{Duration, Instant};

const EXPIRE: Duration = Duration::from_secs(1);

#[derive(Default)]
pub(super) struct Window {
    pool: Option<(Instant, PoolPressure)>,
    compiler: Option<(Instant, CompilerPressure)>,
    timing: Option<(Instant, u32, u32)>,
    busy: u32,
    queued: u32,
}

fn micros(d: Duration) -> u32 {
    d.as_micros().min(u128::from(u32::MAX)) as u32
}

fn smooth(old: u32, sample: u32) -> u32 {
    ((u64::from(old) * 7 + u64::from(sample) + 4) / 8) as u32
}

impl Window {
    pub(super) fn completed(&mut self, now: Instant, queue: Duration, service: Duration) {
        let (mut wait, mut cost) = (micros(queue), micros(service));
        if let Some((last, previous_wait, previous_cost)) = self.timing
            && now.saturating_duration_since(last) < EXPIRE
        {
            wait = smooth(previous_wait, wait);
            cost = smooth(previous_cost, cost);
        }
        self.timing = Some((now, wait, cost));
    }

    pub(super) fn compiler_busy(&self, now: Instant) -> bool {
        self.compiler.is_some_and(|(at, c)| {
            now.saturating_duration_since(at) < EXPIRE
                && c.workers > 0
                && (c.queued > 0 || c.recovering >= c.workers)
        })
    }

    pub(super) fn sample(
        &mut self,
        now: Instant,
        parallelism: usize,
        pool: Option<PoolPressure>,
        compiler: Option<CompilerPressure>,
    ) -> PreprocessPressure {
        let slots = parallelism.max(1) as u128;
        if let Some(current) = pool {
            // Account for short bursts between heartbeats as well as newly
            // saturated pools. External permits already include compiler CPU.
            let running = current
                .computing_workers
                .saturating_add(current.external_running);
            let mut busy = running as u128 * 1000 / slots;
            if let Some((at, previous)) = self.pool {
                let elapsed = now.saturating_duration_since(at);
                if !elapsed.is_zero() {
                    let work = current
                        .compute_duration
                        .saturating_sub(previous.compute_duration);
                    busy = busy.max(work.as_nanos() * 1000 / elapsed.as_nanos() / slots);
                }
            }
            self.busy = busy.min(1000) as u32;
            self.queued = current
                .queued_tasks
                .saturating_add(current.external_waiting)
                .min(u32::MAX as usize) as u32;
            self.pool = Some((now, current));
        } else if self
            .pool
            .is_some_and(|(at, _)| now.saturating_duration_since(at) >= EXPIRE)
        {
            self.pool = None;
            self.busy = 0;
            self.queued = 0;
        }
        if let Some(c) = compiler {
            self.compiler = Some((now, c));
        }
        let (_, c) = self
            .compiler
            .filter(|(t, _)| now.saturating_duration_since(*t) < EXPIRE)
            .unwrap_or((now, CompilerPressure::default()));
        let (_, queue_wait_us, service_us) = self
            .timing
            .filter(|(t, _, _)| now.saturating_duration_since(*t) < EXPIRE)
            .unwrap_or((now, 0, 0));
        PreprocessPressure {
            cpu_busy_permille: self.busy,
            queued_tasks: self.queued,
            queue_wait_us,
            service_us,
            compiler_workers: c.workers,
            compiler_running: c.running,
            compiler_queued: c.queued,
            compiler_recovering: c.recovering,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_bursts_external_slots_and_missing_samples_age_out() {
        let mut w = Window::default();
        let start = Instant::now();
        let now = start + Duration::from_millis(100);
        w.sample(start, 3, Some(PoolPressure::default()), None);
        let mut p = PoolPressure {
            compute_duration: Duration::from_millis(150),
            ..Default::default()
        };
        assert_eq!(w.sample(now, 3, Some(p), None).cpu_busy_permille, 500);
        p.computing_workers = 1;
        p.external_running = 2;
        p.external_waiting = 4;
        p.queued_tasks = usize::MAX;
        let compiler = CompilerPressure {
            workers: 4,
            running: 2,
            queued: 6,
            recovering: 2,
        };
        let busy = w.sample(now, 3, Some(p), Some(compiler));
        assert_eq!(busy.cpu_busy_permille, 1000);
        assert_eq!(busy.queued_tasks, u32::MAX);
        assert_eq!(busy.compiler_queued, 6);
        assert_eq!(busy.compiler_recovering, 2);
        assert!(w.compiler_busy(now));
        assert_eq!(w.sample(now + EXPIRE / 2, 3, None, None), busy);
        assert_eq!(
            w.sample(now + EXPIRE, 3, None, None),
            PreprocessPressure::default()
        );
        assert!(!w.compiler_busy(now + EXPIRE));
    }

    #[test]
    fn wait_and_service_are_independent_recent_samples() {
        let start = Instant::now();
        let mut w = Window::default();
        w.completed(start, Duration::from_micros(800), Duration::from_micros(80));
        w.completed(start, Duration::ZERO, Duration::from_micros(160));
        let report = w.sample(start, 1, None, None);
        assert_eq!((report.queue_wait_us, report.service_us), (700, 90));
        let next = start + EXPIRE;
        assert_eq!(w.sample(next, 1, None, None), PreprocessPressure::default());
        for _ in 0..100_000 {
            w.completed(next, Duration::ZERO, Duration::MAX);
        }
        let report = w.sample(next, 1, None, None);
        assert_eq!((report.queue_wait_us, report.service_us), (0, u32::MAX));
    }
}
