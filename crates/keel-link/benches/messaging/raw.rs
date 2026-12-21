use std::hint::spin_loop;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd};
use std::os::unix::net::{UnixListener, UnixStream};
use std::time::{Duration, Instant};

use super::support::{
    self, Config, CpuSnapshot, Epoll, Mode, PerfControl, ServerChild, SocketMimic, ThreadCpu,
    Transport,
};
use super::{Result, TIMEOUT, fail};

enum Socket {
    Tcp(TcpStream),
    Unix(UnixStream),
}

impl Read for Socket {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Tcp(socket) => socket.read(buf),
            Self::Unix(socket) => socket.read(buf),
        }
    }
}

impl Write for Socket {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Tcp(socket) => socket.write(buf),
            Self::Unix(socket) => socket.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Socket {
    fn fd(&self) -> BorrowedFd<'_> {
        match self {
            Self::Tcp(socket) => socket.as_fd(),
            Self::Unix(socket) => socket.as_fd(),
        }
    }

    fn setup(&self, nonblock: bool) -> Result<()> {
        match self {
            Self::Tcp(socket) => {
                socket.set_nodelay(true)?;
                socket.set_nonblocking(nonblock)?;
                if !nonblock {
                    socket.set_read_timeout(Some(TIMEOUT))?;
                    socket.set_write_timeout(Some(TIMEOUT))?;
                }
            }
            Self::Unix(socket) => {
                socket.set_nonblocking(nonblock)?;
                if !nonblock {
                    socket.set_read_timeout(Some(TIMEOUT))?;
                    socket.set_write_timeout(Some(TIMEOUT))?;
                }
            }
        }
        Ok(())
    }

    fn send_iov(&mut self, buf: &[u8], head: usize) -> io::Result<usize> {
        let (header, body) = buf.split_at(head);
        let mut parts = [header, body].map(|slice| libc::iovec {
            iov_base: slice.as_ptr().cast_mut().cast(),
            iov_len: slice.len(),
        });
        let mut message = unsafe { std::mem::zeroed::<libc::msghdr>() };
        message.msg_iov = parts.as_mut_ptr();
        message.msg_iovlen = parts.len();
        let sent = unsafe { libc::sendmsg(self.fd().as_raw_fd(), &message, libc::MSG_NOSIGNAL) };
        if sent < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(sent as usize)
    }
}

const HEADER_LEN: usize = 56;
const READ_16K: usize = 16 * 1024;

struct ExtraWakes {
    event: OwnedFd,
    timer: OwnedFd,
    timer_wakes: u64,
}

impl ExtraWakes {
    fn new(epoll: &Epoll) -> Result<Self> {
        let event = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
        if event < 0 {
            return Err(io::Error::last_os_error().into());
        }
        let event = unsafe { OwnedFd::from_raw_fd(event) };
        let timer = unsafe {
            libc::timerfd_create(
                libc::CLOCK_MONOTONIC,
                libc::TFD_CLOEXEC | libc::TFD_NONBLOCK,
            )
        };
        if timer < 0 {
            return Err(io::Error::last_os_error().into());
        }
        let timer = unsafe { OwnedFd::from_raw_fd(timer) };
        let period = libc::timespec {
            tv_sec: 0,
            tv_nsec: 500_000_000,
        };
        let spec = libc::itimerspec {
            it_interval: period,
            it_value: period,
        };
        if unsafe { libc::timerfd_settime(timer.as_raw_fd(), 0, &spec, std::ptr::null_mut()) } == -1
        {
            return Err(io::Error::last_os_error().into());
        }
        epoll.edge(event.as_fd(), libc::EPOLLIN, 1)?;
        epoll.edge(timer.as_fd(), libc::EPOLLIN, 2)?;
        Ok(Self {
            event,
            timer,
            timer_wakes: 0,
        })
    }

    fn drain(&mut self, token: u64) -> Result<()> {
        let fd = if token == 1 { &self.event } else { &self.timer };
        let mut count = 0u64;
        let n = unsafe { libc::read(fd.as_raw_fd(), (&mut count as *mut u64).cast(), 8) };
        if n != 8 {
            return Err(io::Error::last_os_error().into());
        }
        if token == 2 {
            self.timer_wakes += count;
        }
        Ok(())
    }
}

enum SocketWait {
    Blocking,
    Busy,
    Epoll {
        epoll: Epoll,
        extra: Option<ExtraWakes>,
        timeout_ms: libc::c_int,
    },
}

impl SocketWait {
    fn new(socket: &Socket, config: &Config) -> Result<Self> {
        socket.setup(config.mode == Mode::RawEpoll)?;
        if config.mode == Mode::RawBlock {
            return Ok(Self::Blocking);
        }
        if config.busy {
            return Ok(Self::Busy);
        }
        let epoll = Epoll::new()?;
        epoll.edge(socket.fd(), libc::EPOLLIN | libc::EPOLLOUT, 0)?;
        let extra = (config.socket_mimic >= SocketMimic::EventFds)
            .then(|| ExtraWakes::new(&epoll))
            .transpose()?;
        let timeout_ms = if config.socket_mimic >= SocketMimic::Infinite {
            -1
        } else {
            TIMEOUT.as_millis() as libc::c_int
        };
        Ok(Self::Epoll {
            epoll,
            extra,
            timeout_ms,
        })
    }

    fn wait(&mut self) -> Result<()> {
        match self {
            Self::Blocking => unreachable!("blocking sockets use read_exact and write_all"),
            Self::Busy => spin_loop(),
            Self::Epoll {
                epoll,
                extra,
                timeout_ms,
            } => {
                let token = epoll.wait(*timeout_ms)?;
                if token != 0
                    && let Some(extra) = extra
                {
                    extra.drain(token)?;
                }
            }
        }
        Ok(())
    }

    fn timer_wakes(&self) -> Option<u64> {
        match self {
            Self::Epoll {
                extra: Some(extra), ..
            } => Some(extra.timer_wakes),
            _ => None,
        }
    }
}

struct Wire {
    socket: Socket,
    wait: SocketWait,
    frame_len: usize,
    mimic: SocketMimic,
    receive_spin: Duration,
}

impl Wire {
    fn new(socket: Socket, config: &Config) -> Result<Self> {
        let wait = SocketWait::new(&socket, config)?;
        // Match the body and header bytes sent by a single keel-link RPC frame.
        let frame_len = config.body + if config.frame_header { HEADER_LEN } else { 0 };
        Ok(Self {
            socket,
            wait,
            frame_len,
            mimic: config.socket_mimic,
            receive_spin: config.receive_spin,
        })
    }

    fn read_buffer(&self) -> Vec<u8> {
        let slack = if self.mimic >= SocketMimic::Read16K {
            READ_16K
        } else {
            0
        };
        vec![0; self.frame_len + slack]
    }

    fn read(&mut self, buf: &mut [u8], segments: bool) -> Result<Option<Instant>> {
        if matches!(self.wait, SocketWait::Blocking) {
            self.socket.read_exact(&mut buf[..self.frame_len])?;
            return Ok(None);
        }
        let mut after_wait = None;
        let mut received = 0;
        while received < self.frame_len {
            let end = if self.mimic >= SocketMimic::Read16K {
                received + READ_16K
            } else {
                self.frame_len
            };
            match self.socket.read(&mut buf[received..end]) {
                Ok(0) => return Err(fail("unexpected EOF in raw frame")),
                Ok(n) => received += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    self.wait.wait()?;
                    after_wait = segments.then(Instant::now);
                }
                Err(e) => return Err(e.into()),
            }
        }
        if received != self.frame_len {
            return Err(fail("additional socket data with one frame in flight"));
        }
        if !self.receive_spin.is_zero() {
            let until = Instant::now() + self.receive_spin;
            while Instant::now() < until {
                spin_loop();
            }
        }
        Ok(after_wait)
    }

    fn write(&mut self, buf: &[u8]) -> Result<()> {
        let buf = &buf[..self.frame_len];
        if matches!(self.wait, SocketWait::Blocking) {
            self.socket.write_all(buf)?;
            return Ok(());
        }
        let mut sent = 0;
        while sent < buf.len() {
            let data = &buf[sent..];
            let result = if self.mimic >= SocketMimic::Vectored {
                self.socket.send_iov(data, HEADER_LEN.saturating_sub(sent))
            } else {
                self.socket.write(data)
            };
            match result {
                Ok(0) => return Err(fail("zero-length write in raw frame")),
                Ok(n) => sent += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => self.wait.wait()?,
                Err(e) => return Err(e.into()),
            }
        }
        Ok(())
    }

    fn print_aux_wakes(&self, role: &str) {
        if let Some(wakes) = self.wait.timer_wakes() {
            let line = format!("raw_wakes role={role} timer={wakes}\n");
            let _ = io::stderr().lock().write_all(line.as_bytes());
        }
    }
}

pub fn serve(config: &Config) -> Result<()> {
    let mut perf = PerfControl::open(config, "server")?;
    let socket = match config.transport {
        Transport::Tcp => {
            let listener = TcpListener::bind("127.0.0.1:0")?;
            println!("{}", listener.local_addr()?);
            Socket::Tcp(listener.accept()?.0)
        }
        Transport::Unix => {
            let path = config
                .socket_path
                .as_ref()
                .ok_or_else(|| fail("missing Unix socket path"))?;
            let listener = UnixListener::bind(path)?;
            println!("{}", path.display());
            Socket::Unix(listener.accept()?.0)
        }
    };

    let mut wire = Wire::new(socket, config)?;
    let mut buf = wire.read_buffer();
    for _ in 0..config.warmup {
        wire.read(&mut buf, false)?;
        wire.write(&buf)?;
    }
    let mut samples = Vec::with_capacity(if config.segments { config.samples } else { 0 });
    PerfControl::change(&mut perf, b"enable\n")?;
    let usage = ThreadCpu::start(config.diagnose())?;
    for _ in 0..config.samples {
        let stamp = wire.read(&mut buf, config.segments)?;
        wire.write(&buf)?;
        if let Some(stamp) = stamp {
            samples.push(stamp.elapsed().as_nanos() as u64);
        }
    }
    let usage = ThreadCpu::stop(usage)?;
    PerfControl::change(&mut perf, b"disable\n")?;
    ThreadCpu::print("server", usage);
    wire.print_aux_wakes("server");
    if config.segments {
        support::write_samples(&samples)?;
    }
    Ok(())
}

pub fn run(config: &Config, cpus: &[usize]) -> Result<()> {
    support::pin(cpus[0])?;
    let mut perf = PerfControl::open(config, "client")?;
    let mut server = ServerChild::spawn(config, 0, &cpus[1..])?;
    let addr = server.address()?;
    let socket = match config.transport {
        Transport::Tcp => Socket::Tcp(TcpStream::connect_timeout(&addr.parse()?, TIMEOUT)?),
        Transport::Unix => Socket::Unix(UnixStream::connect(addr)?),
    };

    let mut wire = Wire::new(socket, config)?;
    let mut sent = vec![0x5a; wire.frame_len];
    let mut received = wire.read_buffer();
    let mut samples = Vec::with_capacity(config.samples);
    let mut segments = Vec::with_capacity(if config.segments { config.samples } else { 0 });
    for _ in 0..config.warmup {
        wire.write(&sent)?;
        wire.read(&mut received, false)?;
    }
    let cpu = CpuSnapshot::start(config, cpus)?;
    PerfControl::change(&mut perf, b"enable\n")?;
    let usage = ThreadCpu::start(config.diagnose())?;
    let start = Instant::now();
    for n in 0..config.samples {
        sent[..8].copy_from_slice(&(n as u64).to_le_bytes());
        let now = Instant::now();
        wire.write(&sent)?;
        let stamp = wire.read(&mut received, config.segments)?;
        let end = Instant::now();
        samples.push((end - now).as_nanos() as u64);
        if let Some(stamp) = stamp {
            segments.push((end - stamp).as_nanos() as u64);
        }
        if received[..8] != sent[..8] {
            return Err(fail("raw socket echoed a different sequence"));
        }
    }
    let elapsed = start.elapsed();
    let usage = ThreadCpu::stop(usage)?;
    PerfControl::change(&mut perf, b"disable\n")?;
    ThreadCpu::print("client", usage);
    CpuSnapshot::finish(cpu)?;
    wire.print_aux_wakes("client");
    if received[..wire.frame_len] != sent {
        return Err(fail("raw socket echoed a different payload"));
    }
    if config.segments {
        let mut received = server.samples(config.samples)?;
        support::print_latency("segment role=client", &mut segments);
        support::print_latency("segment role=server", &mut received);
    }
    server.wait()?;
    support::print_results(&mut samples, elapsed, config.samples, None);
    Ok(())
}
