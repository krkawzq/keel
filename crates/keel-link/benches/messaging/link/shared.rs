use std::hint::black_box;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use keel_link::{Addr, CallOpts, Endpoint, EndpointOpts, Incoming};

use super::{Body, FINISH, PayloadStorage, Phase, RemoteClient, START};
use crate::support::{self, Allocations, Config, CpuSnapshot};
use crate::{Result, TIMEOUT, fail};

pub(super) fn run(config: &Config, cpus: &[usize]) -> Result<()> {
    with_body!(config, run_body(cpus))
}

struct Batch {
    remaining: AtomicUsize,
    finished: AtomicBool,
    failed: AtomicBool,
    completed_at: Mutex<Option<Instant>>,
}

impl Batch {
    fn new() -> Self {
        Self {
            remaining: AtomicUsize::new(0),
            finished: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            completed_at: Mutex::new(None),
        }
    }

    fn begin(&self, clients: usize) {
        self.remaining.store(clients, Ordering::Relaxed);
        self.finished.store(false, Ordering::Relaxed);
    }

    fn complete(&self, succeeded: bool) {
        if !succeeded {
            self.failed.store(true, Ordering::Release);
        }
        if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            *self.completed_at.lock().unwrap() = Some(Instant::now());
            self.finished.store(true, Ordering::Release);
        }
    }

    fn drive(&self, client: &RemoteClient) -> Result<Instant> {
        const CHECK_INTERVAL: Duration = Duration::from_millis(1);
        let mut idle = Duration::ZERO;
        while !self.finished.load(Ordering::Acquire) {
            if client.driver.link.poll_wait(Some(CHECK_INTERVAL)) == 0 {
                idle += CHECK_INTERVAL;
                if idle >= TIMEOUT {
                    return Err(fail("shared client driver timed out"));
                }
            } else {
                idle = Duration::ZERO;
            }
        }
        if self.failed.load(Ordering::Acquire) {
            return Err(fail("shared RPC caller failed"));
        }
        // Exclude the driver's final bounded wait from the completed round trips.
        self.completed_at
            .lock()
            .unwrap()
            .take()
            .ok_or_else(|| fail("shared client batch has no completion time"))
    }
}

fn calls<const N: usize, S: PayloadStorage<N>>(
    endpoint: &mut Endpoint,
    target: Addr,
    index: usize,
    count: usize,
    samples: Option<&mut Vec<u64>>,
) -> Result<()> {
    let mut samples = samples;
    for sequence in 0..count {
        let body = Body::<N, S>::new(sequence, index, false);
        let tick = samples.is_some().then(Instant::now);
        let id = endpoint.call(target, &Body::RPC, body, CallOpts::default())?;
        let event = endpoint
            .poll_timeout(Some(TIMEOUT))
            .ok_or_else(|| fail("shared RPC caller timed out"))?;
        let Incoming::Reply { call, result } = event else {
            return Err(fail(format!("expected shared RPC reply, got {event:?}")));
        };
        if call != id {
            return Err(fail("mismatched shared RPC call ID"));
        }
        let body = result?.take(&Body::<N, S>::RPC)?;
        if let (Some(tick), Some(samples)) = (tick, &mut samples) {
            samples.push(tick.elapsed().as_nanos() as u64);
        }
        black_box(body.validate_from(sequence, index)?);
    }
    Ok(())
}

fn run_body<const N: usize, S: PayloadStorage<N>>(config: &Config, cpus: &[usize]) -> Result<()> {
    support::pin(cpus[0])?;
    let drivers = 2 + usize::from(config.threaded);
    let mut client = RemoteClient::connect(config, 0, &cpus[..drivers])?;
    let batch = &Batch::new();
    let target = client.target;
    let caller_cpus = &cpus[drivers..];
    let callers = caller_cpus
        .iter()
        .copied()
        .cycle()
        .take(config.client_threads.unwrap())
        .enumerate()
        .map(|(index, cpu)| {
            let endpoint = client.driver.link.endpoint(
                &format!("caller-{index}"),
                EndpointOpts {
                    spin: config.spin.resolve(EndpointOpts::default().spin),
                    ..EndpointOpts::default()
                },
            )?;
            Ok((index, cpu, endpoint))
        })
        .collect::<Result<Vec<_>>>()?;

    let (elapsed, client_allocs, server_allocs, mut samples) = thread::scope(|scope| {
        let mut senders = Vec::with_capacity(callers.len());
        let workers = callers
            .into_iter()
            .map(|(index, cpu, mut endpoint)| {
                let (tx, rx) = mpsc::sync_channel(1);
                senders.push(tx);
                scope.spawn(move || -> Result<Vec<u64>> {
                    // Keep the same caller, its encoder scratch, and its endpoint across phases.
                    let affinity = support::pin(cpu);
                    let mut samples = Vec::with_capacity(config.samples);
                    let mut work = affinity;
                    while let Ok(phase) = rx.recv() {
                        let phase: Phase = phase;
                        work = work.and_then(|()| {
                            calls::<N, S>(
                                &mut endpoint,
                                target,
                                index,
                                phase.count(config),
                                (phase == Phase::Latency).then_some(&mut samples),
                            )
                        });
                        batch.complete(work.is_ok());
                        if work.is_err() {
                            break;
                        }
                    }
                    work?;
                    Ok(samples)
                })
            })
            .collect::<Vec<_>>();

        let phases = (|| {
            let mut elapsed = Duration::ZERO;
            let mut client_allocs = 0;
            let mut server_allocs = 0;
            for phase in Phase::ALL {
                client.control(&START, phase)?;
                let cpus = if phase == Phase::Latency {
                    CpuSnapshot::start(config, cpus)?
                } else {
                    None
                };
                batch.begin(workers.len());
                if phase == Phase::Allocations {
                    support::start_counting();
                }
                let start = Instant::now();
                let work = (|| {
                    for sender in &senders {
                        sender.send(phase)?;
                    }
                    batch.drive(&client)
                })();
                if phase == Phase::Latency {
                    CpuSnapshot::finish(cpus)?;
                }
                if phase == Phase::Allocations {
                    client_allocs = support::finish_counting();
                }
                let completed_at = work?;
                if phase == Phase::Latency {
                    elapsed = completed_at - start;
                }
                let count = client.control(&FINISH, ())?;
                if phase == Phase::Allocations {
                    server_allocs = count;
                }
            }
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>((
                elapsed,
                client_allocs,
                server_allocs,
            ))
        })();
        senders.clear();
        let mut samples = Vec::with_capacity(config.samples * workers.len());
        for worker in workers {
            samples.extend(
                worker
                    .join()
                    .map_err(|_| fail("shared RPC caller panicked"))??,
            );
        }
        let (elapsed, client_allocs, server_allocs) = phases?;
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>((
            elapsed,
            client_allocs,
            server_allocs,
            samples,
        ))
    })?;
    client.driver.link.close();
    client.server.wait()?;
    let count = samples.len();
    support::print_results(
        &mut samples,
        elapsed,
        count,
        Some(Allocations::Remote {
            client: client_allocs,
            server: server_allocs,
        }),
    );
    Ok(())
}
