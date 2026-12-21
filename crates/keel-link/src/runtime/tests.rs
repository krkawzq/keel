use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use keel_runtime::{FdSource, LoopConfig, LoopHandle, LoopId, Runtime, Step};

use crate::{CallOpts, EndpointOpts, Error, Incoming, LinkConfig, Method};

use super::*;

const TIMEOUT: Duration = Duration::from_secs(3);

fn run() -> (Runtime, LoopHandle) {
    let runtime = Runtime::builder()
        .add_loop(LoopConfig::thread("link"))
        .build()
        .unwrap();
    let handle = runtime.loop_handle(LoopId(0));
    (runtime, handle)
}

fn wait_until(mut f: impl FnMut() -> bool) {
    let deadline = Instant::now() + TIMEOUT;
    while !f() {
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn registration_failure_releases_exclusive_binding() {
    let (_runtime, handle) = run();
    let link = Link::new_runtime(LinkConfig::default()).unwrap();
    let registrations = link.runtime_registrations().unwrap();
    let duplicate = registrations
        .registry
        .lock()
        .fds
        .values()
        .next()
        .unwrap()
        .fd
        .clone();
    let (started, running) = mpsc::sync_channel(1);
    let mut started = Some(started);
    let blocker = handle.attach(FdSource::new(
        "overlapping-registration",
        duplicate.as_raw_fd(),
        move |_| {
            if let Some(started) = started.take() {
                started.send(()).unwrap();
            }
            Step::idle()
        },
    ));
    running.recv_timeout(TIMEOUT).unwrap();

    let failed = handle.attach(link.runtime_source(|_, _| Flow::Idle).unwrap());
    wait_until(|| failed.is_finished() && !registrations.is_active());
    assert_eq!(failed.error().unwrap().raw_os_error(), Some(libc::EEXIST));

    blocker.detach();
    wait_until(|| blocker.is_finished());
    let source = handle.attach(link.runtime_source(|_, _| Flow::Idle).unwrap());
    wait_until(|| registrations.is_active());
    assert!(source.error().is_none());
}

#[test]
fn one_driver_owns_progress_and_observes_call_failure_on_close() {
    const RPC: Method<u32, u32> = Method::new("pending", 1);
    let (_runtime, handle) = run();
    let link = Link::new_runtime(LinkConfig::default()).unwrap();
    let mut caller = link
        .endpoint(
            "caller",
            EndpointOpts {
                inline: true,
                ..EndpointOpts::default()
            },
        )
        .unwrap();
    let callee = link.endpoint("callee", EndpointOpts::default()).unwrap();
    let call = caller
        .call(callee.addr(), &RPC, 1, CallOpts::default())
        .unwrap();
    let (result, completed) = mpsc::sync_channel(1);
    let first = handle.attach(
        link.runtime_source(move |_, ready| {
            ready.unwrap();
            if let Some(Incoming::Reply {
                call: id,
                result: reply,
            }) = caller.poll()
            {
                assert_eq!(id, call);
                assert!(matches!(reply, Err(Error::PeerLost)));
                result.send(()).unwrap();
            }
            Flow::Idle
        })
        .unwrap(),
    );
    let second = handle.attach(link.runtime_source(|_, _| Flow::Idle).unwrap());
    wait_until(|| second.is_finished());
    assert_eq!(second.error().unwrap().kind(), io::ErrorKind::AlreadyExists);
    assert_eq!(link.poll(), 0);
    link.close();
    completed.recv_timeout(TIMEOUT).unwrap();
    wait_until(|| first.is_finished() && !link.runtime_registrations().unwrap().is_active());
}

#[test]
fn inline_endpoint_replacement_wakes_the_driver() {
    const NOTICE: crate::Message<u32> = crate::Message::new("notice", 1);
    let (_runtime, handle) = run();
    let link = Link::new_runtime(LinkConfig::default()).unwrap();
    let opts = EndpointOpts {
        inline: true,
        ..EndpointOpts::default()
    };
    let sender = link.endpoint("sender", EndpointOpts::default()).unwrap();
    let mut receiver = link.endpoint("sink", opts).unwrap();
    let (done, completed) = mpsc::sync_channel(1);
    let mut round = 0;
    let source = handle.attach(
        link.runtime_source(move |link, result| {
            result.unwrap();
            round += 1;
            match round {
                1 => {
                    // Remove and replace the registration before the driver
                    // can collect either change.
                    let temporary = link.endpoint("temporary", opts).unwrap();
                    drop(std::mem::replace(&mut receiver, temporary));
                    receiver = link.endpoint("sink", opts).unwrap();
                }
                2 => {
                    sender
                        .send(receiver.addr(), &NOTICE, 7, crate::SendOpts::default())
                        .unwrap();
                }
                _ => {
                    let Some(Incoming::Message(msg)) = receiver.poll() else {
                        panic!()
                    };
                    done.send(msg.take(&NOTICE).unwrap()).unwrap();
                    return Flow::Done;
                }
            }
            Flow::Idle
        })
        .unwrap(),
    );
    assert_eq!(completed.recv_timeout(TIMEOUT).unwrap(), 7);
    wait_until(|| source.is_finished());
    assert!(source.error().is_none());
}
