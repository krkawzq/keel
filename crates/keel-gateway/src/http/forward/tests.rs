use super::super::tests::tcp_pair;
use super::*;
use keel_runtime::{LoopConfig, Runtime};
use std::sync::mpsc as sync;

const WAIT: Duration = Duration::from_secs(4);

fn spawn_duplex(
    rt: &Runtime,
    initial: Initial,
    timeout: Duration,
) -> (TcpStream, TcpStream, sync::Receiver<io::Result<()>>) {
    let (client, source) = tcp_pair();
    let (target, upstream) = tcp_pair();
    for socket in [&client, &target] {
        socket.set_read_timeout(Some(WAIT)).unwrap();
        socket.set_write_timeout(Some(WAIT)).unwrap();
    }
    let (tx, rx) = sync::channel();
    let lp = rt.loops().next().unwrap().clone();
    drop(lp.spawn_local(move || async move {
        let fd = AsyncFd::new(source.as_raw_fd(), Interest::READABLE | Interest::WRITABLE).unwrap();
        let remote_fd = AsyncFd::new(
            upstream.as_raw_fd(),
            Interest::READABLE | Interest::WRITABLE,
        )
        .unwrap();
        tx.send(duplex(&source, &fd, &upstream, &remote_fd, initial, timeout).await)
            .unwrap();
    }));
    (client, target, rx)
}

fn runtime() -> Runtime {
    Runtime::builder()
        .add_loop(LoopConfig::thread("relay"))
        .build()
        .unwrap()
}

fn first() -> Initial {
    (b"req".to_vec(), None, Vec::new())
}

#[test]
fn upload_fin_cancels_upstream_and_drains_its_last_response() {
    let rt = runtime();
    let (mut client, mut target, done) = spawn_duplex(&rt, first(), WAIT);
    let mut request = [0; 3];
    target.read_exact(&mut request).unwrap();
    assert_eq!(&request, b"req");
    client.shutdown(std::net::Shutdown::Write).unwrap();
    assert_eq!(target.read(&mut request).unwrap(), 0);
    target.write_all(b"final").unwrap();
    target.shutdown(std::net::Shutdown::Write).unwrap();
    let mut output = Vec::new();
    client.read_to_end(&mut output).unwrap();
    assert_eq!(output, b"final");
    done.recv_timeout(WAIT).unwrap().unwrap();
    rt.shutdown();
}

#[test]
fn blocked_upload_keeps_memory_charged_and_client_close_still_cancels() {
    let rt = runtime();
    let state = Arc::new(ServerState {
        admission: RequestLimits {
            max_requests: Some(1),
            ..Default::default()
        }
        .budget(Some(1))
        .unwrap(),
        sse_extension: None,
        inflight: Arc::new(AtomicUsize::new(1)),
        connections: Default::default(),
        active_connections: Default::default(),
        shutdown: Default::default(),
        force_close: Default::default(),
        drain: Default::default(),
        readiness: None,
    });
    let bytes = 16 << 20;
    let permit = state.admission.acquire("fast", [1, bytes]).unwrap();
    let first = (
        b"req".to_vec(),
        Some((
            vec![7; bytes as usize],
            permit,
            InflightGuard(state.clone()),
        )),
        Vec::new(),
    );
    let (mut client, mut target, done) = spawn_duplex(&rt, first, Duration::ZERO);
    let mut head = [0; 3];
    target.read_exact(&mut head).unwrap();
    target.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").unwrap();
    let mut interim = [0; 25];
    client.read_exact(&mut interim).unwrap();
    assert_eq!(&interim, b"HTTP/1.1 100 Continue\r\n\r\n");
    assert!(state.admission.acquire("fast", [1, 1]).is_err());
    assert_eq!(state.inflight.load(Ordering::Acquire), 1);
    drop(client);
    done.recv_timeout(WAIT).unwrap().unwrap();
    assert_eq!(state.inflight.load(Ordering::Acquire), 0);
    assert!(state.admission.acquire("fast", [1, 1]).is_ok());
    rt.shutdown();
}

#[test]
fn stalled_sse_reader_cannot_starve_an_independent_connection() {
    let rt = runtime();
    let (_slow, mut target, timed) = spawn_duplex(&rt, first(), Duration::from_millis(150));
    let mut request = [0; 3];
    target.read_exact(&mut request).unwrap();
    let writer = std::thread::spawn(move || {
        let piece = b"data: hello\n\n".repeat(4096);
        for _ in 0..1024 {
            if target.write_all(&piece).is_err() {
                return;
            }
        }
    });
    let (mut client, mut other, done) = spawn_duplex(&rt, first(), WAIT);
    other.read_exact(&mut request).unwrap();
    let frame = b"data: hello\n\n";
    for _ in 0..256 {
        other.write_all(frame).unwrap();
        let mut data = [0; 13];
        client.read_exact(&mut data).unwrap();
        assert_eq!(&data, frame);
    }
    drop(client);
    assert_eq!(other.read(&mut request).unwrap(), 0);
    drop(other);
    done.recv_timeout(WAIT).unwrap().unwrap();
    assert_eq!(
        timed.recv_timeout(WAIT).unwrap().unwrap_err().kind(),
        io::ErrorKind::TimedOut
    );
    writer.join().unwrap();
    rt.shutdown();
}

#[test]
fn service_drain_cancels_hung_connections_without_stopping_shared_loop() {
    struct Hung(sync::Sender<()>);
    impl GatewayHandler for Hung {
        fn models(&self) -> Vec<String> {
            Vec::new()
        }
        fn handle<'a>(&'a self, _req: HttpApiRequest) -> BoxFuture<'a, GatewayResponse> {
            Box::pin(async move {
                self.0.send(()).unwrap();
                std::future::pending().await
            })
        }
    }
    let rt = runtime();
    let lp = rt.loops().next().unwrap().clone();
    let server = HttpServer::bind(HttpConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        shutdown_drain_timeout: Duration::from_millis(30),
        ..Default::default()
    })
    .unwrap();
    let addr = server.local_addr();
    let connections = server.connections.clone();
    let (stop, stopped) = keel_runtime::sync::oneshot::channel();
    let (started, start) = sync::channel();
    let (finish, done) = sync::channel();
    let task = lp.spawn_local(move || async move {
        server
            .serve(
                Arc::new(Hung(started)),
                Box::pin(async move {
                    let _ = stopped.await;
                }),
            )
            .await
            .unwrap();
        finish.send(()).unwrap();
    });
    let mut client = TcpStream::connect(addr).unwrap();
    client.set_read_timeout(Some(WAIT)).unwrap();
    client
        .write_all(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
        )
        .unwrap();
    start.recv_timeout(WAIT).unwrap();
    stop.send(()).unwrap();
    done.recv_timeout(WAIT).unwrap();
    assert_eq!(client.read(&mut [0]).unwrap(), 0);
    let until = Instant::now() + WAIT;
    while connections.load(Ordering::Acquire) != 0 {
        assert!(Instant::now() < until);
        std::thread::yield_now();
    }
    drop(task);
    rt.shutdown();
}
