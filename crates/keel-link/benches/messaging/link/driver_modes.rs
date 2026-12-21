use std::fs;
use std::hint::black_box;
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use keel_link::{CallId, CallOpts, Endpoint, EndpointOpts, Incoming, Link, LinkConfig, PeerEvent};
use keel_runtime::sync::oneshot;
use keel_runtime::{FdSource, Flow, LoopId, Runtime, Step};

use super::{Body, Driver, RemoteClient};
use crate::support::{self, Config, CpuSnapshot, DriverMode};
use crate::{Result, TIMEOUT, fail};

type Payload = Body<63>;

fn direct_runtime() -> bool {
    cfg!(feature = "runtime") && std::env::var("KEEL_LINK_DIRECT_REACTOR").as_deref() == Ok("1")
}

pub(super) fn new_remote(config: &Config, link: LinkConfig) -> Result<Link> {
    #[cfg(feature = "runtime")]
    if (config.runtime || config.period_us.is_some()) && direct_runtime() {
        return Ok(Link::new_runtime(link)?);
    }
    #[cfg(not(feature = "runtime"))]
    let _ = config;
    Ok(Link::new(link)?)
}

pub(super) fn run(config: &Config, cpus: &[usize], mode: DriverMode) -> Result<()> {
    support::pin(cpus[0])?;
    let mut client = RemoteClient::connect(config, 0, &cpus[..2])?;
    match mode {
        DriverMode::Runtime => runtime_client(config, cpus, &mut client)?,
        DriverMode::Cpu { period, duration } => {
            cpu_client(config, cpus, &client, period, duration)?
        }
    }
    client.driver.link.close();
    client.server.wait()
}

pub(super) fn serve(
    config: &Config,
    mode: DriverMode,
    link: Link,
    mut endpoint: Endpoint,
) -> Result<()> {
    let mut sequence = 0;
    match mode {
        DriverMode::Runtime => serve_runtime(link, endpoint),
        DriverMode::Cpu { .. } if direct_runtime() => serve_runtime(link, endpoint),
        DriverMode::Cpu { .. } => {
            let mut driver = Driver::new(link, &endpoint, config)?;
            loop {
                let (event, _) = driver.receive(&mut endpoint, false)?;
                if echo(event, &mut sequence)? {
                    return Ok(());
                }
            }
        }
    }
}

fn serve_runtime(link: Link, mut endpoint: Endpoint) -> Result<()> {
    let mut sequence = 0;
    drive_runtime(link, move |_| {
        while let Some(event) = endpoint.poll() {
            if echo(event, &mut sequence)? {
                return Ok(Some(()));
            }
        }
        Ok(None)
    })
}

fn echo(event: Incoming, sequence: &mut usize) -> Result<bool> {
    match event {
        Incoming::Peer(PeerEvent::Up { .. }) => Ok(false),
        Incoming::Peer(PeerEvent::Down { .. }) => Ok(true),
        Incoming::Request(request) => {
            let (body, responder) = request.take(&Payload::RPC)?;
            black_box(body.validate(*sequence)?);
            *sequence += 1;
            responder.reply(body)?;
            Ok(false)
        }
        _ => Err(fail(format!("unexpected echo server event {event:?}"))),
    }
}

fn drive_runtime<T: Send + 'static>(
    link: Link,
    mut work: impl FnMut(&Link) -> Result<Option<T>> + Send + 'static,
) -> Result<T> {
    let runtime = Runtime::current_thread()?;
    let (done, result) = oneshot::channel();
    let mut done = Some(done);
    let dispatch = move |link: &Link, ready: std::io::Result<()>| {
        let result = match ready.map_err(Into::into).and_then(|()| work(link)) {
            Ok(None) => return Flow::Idle,
            Ok(Some(value)) => Ok(value),
            Err(error) => Err(error),
        };
        let _ = done.take().unwrap().send(result);
        Flow::Done
    };
    let loop_handle = runtime.loop_handle(LoopId(0));
    #[cfg(feature = "runtime")]
    let handle = if direct_runtime() {
        loop_handle.attach(link.runtime_source(dispatch)?)
    } else {
        attach_nested(&loop_handle, link, dispatch)
    };
    #[cfg(not(feature = "runtime"))]
    let handle = attach_nested(&loop_handle, link, dispatch);
    let result = runtime.block_on(LoopId(0), keel_runtime::timeout(TIMEOUT, result))?;
    if let Some(error) = handle.error() {
        return Err(fail(format!("registering the Link wait fd: {error}")));
    }
    result??
}

fn attach_nested(
    loop_handle: &keel_runtime::LoopHandle,
    link: Link,
    mut dispatch: impl FnMut(&Link, std::io::Result<()>) -> Flow + Send + 'static,
) -> keel_runtime::SourceHandle {
    let source = FdSource::new("bench.link", link.wait_fd().as_raw_fd(), move |_| {
        link.poll();
        match dispatch(&link, Ok(())) {
            Flow::Idle => Step::idle(),
            Flow::Done => Step::done(),
            Flow::Again => Step::again(),
        }
    });
    loop_handle.attach(source)
}

fn runtime_client(config: &Config, cpus: &[usize], client: &mut RemoteClient) -> Result<()> {
    let cpu = CpuSnapshot::start(config, cpus)?;
    let warmup = config.warmup;
    let count = config.samples;
    let total = warmup
        .checked_add(count)
        .ok_or_else(|| fail("RPC count overflow"))?;
    let link = client.driver.link.clone();
    let target = client.target;
    let mut endpoint = link.endpoint(
        "runtime-caller",
        EndpointOpts {
            inline: true,
            ..EndpointOpts::default()
        },
    )?;
    let mut samples = Vec::with_capacity(count);
    let mut sequence = 0;
    let mut pending: Option<(CallId, Option<Instant>)> = None;
    let mut start = None;
    let (mut samples, elapsed) = drive_runtime(link, move |_| {
        if let Some((call, tick)) = pending {
            let Some(event) = endpoint.poll() else {
                return Ok(None);
            };
            let body = take_reply(event, call)?;
            let end = Instant::now();
            if let Some(tick) = tick {
                samples.push((end - tick).as_nanos() as u64);
            }
            black_box(body.validate(sequence)?);
            sequence += 1;
            if sequence == total {
                return Ok(Some((std::mem::take(&mut samples), end - start.unwrap())));
            }
        }
        if sequence == warmup {
            start = Some(Instant::now());
        }
        let body = Payload::new(sequence, 0, false);
        let tick = (sequence >= warmup).then(Instant::now);
        let call = endpoint.call(target, &Payload::RPC, body, CallOpts::default())?;
        pending = Some((call, tick));
        Ok(None)
    })?;
    CpuSnapshot::finish(cpu)?;
    support::print_results(&mut samples, elapsed, count, None);
    Ok(())
}

fn take_reply(event: Incoming, expected: CallId) -> Result<Payload> {
    match event {
        Incoming::Reply { call, result } if call == expected => Ok(result?.take(&Payload::RPC)?),
        _ => Err(fail(format!("unexpected echo client event {event:?}"))),
    }
}

fn cpu_client(
    config: &Config,
    cpus: &[usize],
    client: &RemoteClient,
    period: Duration,
    duration: Duration,
) -> Result<()> {
    let link = &client.driver.link;
    let mut caller = link.endpoint(
        "cpu-caller",
        EndpointOpts {
            spin: config.spin.resolve(EndpointOpts::default().spin),
            ..EndpointOpts::default()
        },
    )?;
    let done = std::sync::Arc::new(AtomicBool::new(false));
    let (id, thread_id) = mpsc::sync_channel(1);
    thread::scope(|scope| {
        let driver_done = done.clone();
        let driver = scope.spawn(move || {
            support::pin(cpus[0])?;
            id.send(unsafe { libc::gettid() })?;
            if direct_runtime() {
                return drive_runtime(link.clone(), move |_| {
                    Ok(driver_done.load(Ordering::Acquire).then_some(()))
                });
            }
            while !driver_done.load(Ordering::Acquire) {
                link.poll_wait(None);
            }
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>(())
        });
        let window = (|| {
            support::pin(cpus[2])?;
            // Keep sleep coalescing below the shortest supported measurement period.
            if unsafe { libc::prctl(libc::PR_SET_TIMERSLACK, 1 as libc::c_ulong, 0, 0, 0) } < 0 {
                return Err(std::io::Error::last_os_error().into());
            }
            let driver_tid = thread_id.recv()?;
            let server_pid = client.server.pid();
            let client_pid = std::process::id();
            let cpu = CpuSnapshot::start(config, cpus)?;
            let before = [
                task_ticks(client_pid, driver_tid)?,
                task_ticks(server_pid, server_pid)?,
            ];
            let start = Instant::now();
            let end = start + duration;
            let mut count = 0;
            let mut next = start;
            if period.is_zero() {
                thread::sleep(duration);
            } else {
                while next < end {
                    thread::sleep(next.saturating_duration_since(Instant::now()));
                    if Instant::now() >= end {
                        break;
                    }
                    let call = caller.call(
                        client.target,
                        &Payload::RPC,
                        Payload::new(count, 0, false),
                        CallOpts::default(),
                    )?;
                    let event = caller
                        .poll_timeout(Some(TIMEOUT))
                        .ok_or_else(|| fail("periodic RPC timed out"))?;
                    black_box(take_reply(event, call)?.validate(count)?);
                    count += 1;
                    next += period;
                    let now = Instant::now();
                    while next < now {
                        next += period;
                    }
                }
                thread::sleep(end.saturating_duration_since(Instant::now()));
            }
            let elapsed = start.elapsed();
            let after = [
                task_ticks(client_pid, driver_tid)?,
                task_ticks(server_pid, server_pid)?,
            ];
            CpuSnapshot::finish(cpu)?;
            let ticks_per_second = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
            if ticks_per_second <= 0 {
                return Err(fail("failed to read the kernel clock tick rate"));
            }
            println!(
                "driver_cpu period_us={} elapsed_ns={} count={count} client_pct={:.3} server_pct={:.3} hz={ticks_per_second}",
                period.as_micros(),
                elapsed.as_nanos(),
                100.0 * (after[0] - before[0]) as f64
                    / (ticks_per_second as f64 * elapsed.as_secs_f64()),
                100.0 * (after[1] - before[1]) as f64
                    / (ticks_per_second as f64 * elapsed.as_secs_f64()),
            );
            Ok(())
        })();
        // Closing the Link wakes the driver's epoll even with no heartbeat.
        done.store(true, Ordering::Release);
        link.close();
        driver.join().map_err(|_| fail("Link driver panicked"))??;
        window
    })
}

fn task_ticks(pid: u32, tid: impl std::fmt::Display) -> Result<u64> {
    let stat = fs::read_to_string(format!("/proc/{pid}/task/{tid}/stat"))?;
    let (_, tail) = stat
        .rsplit_once(')')
        .ok_or_else(|| fail("missing task stat fields"))?;
    let mut cpu = tail.split_whitespace().skip(11);
    let mut ticks = 0;
    for _ in 0..2 {
        ticks += cpu
            .next()
            .ok_or_else(|| fail("missing task CPU time"))?
            .parse::<u64>()?;
    }
    Ok(ticks)
}
