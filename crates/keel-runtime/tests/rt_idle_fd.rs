use std::io::{self, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;
use std::thread;
use std::time::{Duration, Instant};

use keel_runtime::spin::{AdaptiveSpin, SpinPolicy};
use keel_runtime::{AsyncFd, Interest, LoopConfig, LoopId, Runtime, timeout};

#[test]
fn idle_fd_round_trips_independent_of_busy_poll_interval() {
    const TRIPS: u8 = 50;
    const LIMIT: Duration = Duration::from_secs(2);
    const BUSY_INTERVAL: Duration = Duration::from_millis(500);
    const SPIN_WINDOW: Duration = Duration::from_millis(200);

    for policy in [
        SpinPolicy::Off,
        SpinPolicy::Fixed(SPIN_WINDOW),
        SpinPolicy::Adaptive(AdaptiveSpin {
            start: SPIN_WINDOW,
            max: SPIN_WINDOW,
            ..AdaptiveSpin::default()
        }),
    ] {
        let runtime = Runtime::builder()
            .add_loop(
                LoopConfig::current("idle-fd")
                    .io_interval(BUSY_INTERVAL)
                    .spin(policy),
            )
            .build()
            .unwrap();
        let (mut client, mut server) = UnixStream::pair().unwrap();
        client.set_nonblocking(true).unwrap();
        server.set_read_timeout(Some(LIMIT)).unwrap();
        server.set_write_timeout(Some(LIMIT)).unwrap();
        let peer = thread::spawn(move || -> io::Result<()> {
            let mut byte = [0];
            for _ in 0..TRIPS {
                server.read_exact(&mut byte)?;
                // Leave enough time for the loop to enter its idle path.
                thread::sleep(Duration::from_millis(1));
                server.write_all(&byte)?;
            }
            Ok(())
        });

        let began = Instant::now();
        let finished = runtime
            .block_on(
                LoopId(0),
                timeout(LIMIT, async move {
                    let registration = AsyncFd::new(client.as_raw_fd(), Interest::READABLE)?;
                    for sequence in 0..TRIPS {
                        client.write_all(&[sequence])?;
                        let mut echoed = [0];
                        loop {
                            let mut ready = registration.readable().await?;
                            match client.read_exact(&mut echoed) {
                                Ok(()) => {
                                    ready.clear_ready();
                                    break;
                                }
                                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                                    ready.clear_ready();
                                }
                                Err(error) => return Err(error),
                            }
                        }
                        assert_eq!(echoed, [sequence]);
                    }
                    Ok::<_, io::Error>(())
                }),
            )
            .unwrap();
        let elapsed = began.elapsed();
        let echoed = peer.join().unwrap();
        assert!(
            finished.is_ok() && elapsed < LIMIT,
            "{policy:?} took {elapsed:?} for {TRIPS} fd round trips"
        );
        finished.unwrap().unwrap();
        echoed.unwrap();
    }
}
