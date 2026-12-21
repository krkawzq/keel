//! Blocking master-to-master state transfer for a dedicated host thread.
//!
//! Use one high-entropy, out-of-band secret shared only by the intended pair.
//! Bind the cluster with `session`, then authenticate the offer and attempt
//! inside the channel. Arrange one sender and one receiver for each message.
//! A successful send confirms receipt of bytes only. Require separate host
//! evidence for application, preparation, durable decisions and activation.
//!
//! See docs/protocols/migration-transport.md for the recovery contract.

mod records;

use records::{Kind, Records, Role};
use ring::{digest, hkdf};
use std::{
    io,
    net::{SocketAddr, TcpStream},
    time::{Duration, Instant},
};

const CHUNK: usize = 256 * 1024;
const HEADER: usize = 8 + 8 + 32;
type Header = [u8; HEADER];

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Maximum plaintext bytes per message. Both peers use the smaller cap.
    pub max_bytes: usize,
    /// Wall time budget per handshake or complete message, including receipt.
    pub timeout: Duration,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_bytes: 64 * 1024 * 1024,
            timeout: Duration::from_secs(30),
        }
    }
}

impl Limits {
    fn deadline(self) -> io::Result<Instant> {
        if self.max_bytes == 0 || self.max_bytes > isize::MAX as usize || self.timeout.is_zero() {
            return Err(input("invalid migration limits"));
        }
        Instant::now()
            .checked_add(self.timeout)
            .ok_or_else(|| input("invalid migration timeout"))
    }
}

/// Recovery applies only to the same pair of in-memory channels. Hosts retain
/// each unacknowledged payload until send succeeds or recovery confirms it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Resume {
    /// No outstanding local send. Retry any interrupted receive.
    Continue,
    /// Send the identical payload again before doing anything else.
    Resend,
    /// The peer received the outstanding send before the connection broke.
    Delivered,
}

/// Interrupt blocking I/O on one authenticated connection. Keeping this
/// handle does not keep a disconnected session alive or affect a reconnect.
#[derive(Clone)]
pub struct Cancellation(std::sync::Weak<TcpStream>);

impl Cancellation {
    /// Wake the owner thread. No delivery or authority decision follows
    /// from a cancellation, even when the socket was already closed.
    pub fn cancel(&self) -> io::Result<()> {
        if let Some(stream) = self.0.upgrade() {
            match stream.shutdown(std::net::Shutdown::Both) {
                Err(e) if e.kind() == io::ErrorKind::NotConnected => (),
                result => return result,
            }
        }
        Ok(())
    }
}

pub struct Channel {
    role: Role,
    deadline: Option<Instant>,
    limits: Limits,
    key: hkdf::Prk,
    binding: Option<[u8; 32]>,
    wire: Option<Records>,
    received: Header,
    sent: Header,
    pending: Option<Header>,
}

fn input(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn number(bytes: &[u8]) -> u64 {
    u64::from_be_bytes(bytes.try_into().unwrap())
}

fn next(header: &Header) -> io::Result<u64> {
    number(&header[..8])
        .checked_add(1)
        .ok_or_else(|| invalid("migration sequence exhausted"))
}

fn header(seq: u64, payload: &[u8]) -> Header {
    let mut bytes = [0; HEADER];
    bytes[..8].copy_from_slice(&seq.to_be_bytes());
    bytes[8..16].copy_from_slice(&(payload.len() as u64).to_be_bytes());
    bytes[16..].copy_from_slice(digest::digest(&digest::SHA256, payload).as_ref());
    bytes
}

impl Channel {
    pub fn connect(
        addr: SocketAddr,
        session: u128,
        secret: &[u8; 32],
        limits: Limits,
    ) -> io::Result<Self> {
        let mut channel = Self::new(Role::Client, session, secret, limits)?;
        channel.reconnect(addr)?;
        Ok(channel)
    }

    /// The host owns listener admission and the wait for an incoming socket.
    pub fn accept(
        stream: TcpStream,
        session: u128,
        secret: &[u8; 32],
        limits: Limits,
    ) -> io::Result<Self> {
        let mut channel = Self::new(Role::Server, session, secret, limits)?;
        channel.reaccept(stream)?;
        Ok(channel)
    }

    fn new(role: Role, session: u128, secret: &[u8; 32], limits: Limits) -> io::Result<Self> {
        if session == 0 || *secret == [0; 32] {
            return Err(input("missing migration session or key"));
        }
        Ok(Self {
            role,
            deadline: None,
            limits,
            key: records::session_key(session, secret),
            binding: None,
            wire: None,
            received: [0; HEADER],
            sent: [0; HEADER],
            pending: None,
        })
    }

    /// Reconnect after an I/O error, retaining both message cursors.
    pub fn reconnect(&mut self, addr: SocketAddr) -> io::Result<Resume> {
        if !matches!(self.role, Role::Client) || self.wire.is_some() {
            return Err(input("expected a disconnected migration client"));
        }
        let deadline = self.deadline()?;
        let remaining = deadline
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
            .ok_or(io::ErrorKind::TimedOut)?;
        let stream = TcpStream::connect_timeout(&addr, remaining)?;
        self.handshake(stream, deadline)
    }

    /// Recover the server side of a disconnected channel.
    pub fn reaccept(&mut self, stream: TcpStream) -> io::Result<Resume> {
        if !matches!(self.role, Role::Server) || self.wire.is_some() {
            return Err(input("expected a disconnected migration server"));
        }
        self.handshake(stream, self.deadline()?)
    }

    fn handshake(&mut self, stream: TcpStream, deadline: Instant) -> io::Result<Resume> {
        let (mut wire, binding) = Records::start(
            stream,
            deadline,
            self.role,
            &self.key,
            self.binding.as_ref().unwrap_or(&[0; 32]),
        )?;
        let mut hello = [0; 8 + HEADER];
        hello[..8].copy_from_slice(&(self.limits.max_bytes as u64).to_be_bytes());
        hello[8..].copy_from_slice(&self.received);
        wire.write(Kind::Hello, &hello)?;
        let peer = wire.read(Kind::Hello, hello.len())?;
        let max_bytes = number(&peer[..8]).min(self.limits.max_bytes as u64) as usize;
        if max_bytes == 0 || (self.binding.is_some() && max_bytes != self.limits.max_bytes) {
            return Err(invalid("inconsistent migration limits"));
        }
        let acknowledged: Header = peer[8..].try_into().unwrap();
        let recovery = match self.pending {
            Some(pending) if pending == acknowledged => {
                self.sent = pending;
                self.pending = None;
                Resume::Delivered
            }
            Some(_) if self.sent == acknowledged => Resume::Resend,
            None if self.sent == acknowledged => Resume::Continue,
            _ => return Err(invalid("inconsistent migration cursor")),
        };
        self.limits.max_bytes = max_bytes;
        self.binding.get_or_insert(binding);
        self.wire = Some(wire);
        Ok(recovery)
    }

    pub fn max_bytes(&self) -> usize {
        self.limits.max_bytes
    }

    /// Change the per-message timeout for future operations, including
    /// recovery. The current phase deadline still caps each operation.
    pub fn set_message_timeout(&mut self, timeout: Duration) -> io::Result<()> {
        let limits = Limits {
            timeout,
            ..self.limits
        };
        limits.deadline()?;
        self.limits = limits;
        Ok(())
    }

    /// Obtain a shutdown-only handle for this socket, valid across calls
    /// to send and receive. Reacquire after a successful reconnection.
    pub fn cancellation_handle(&self) -> io::Result<Cancellation> {
        self.wire
            .as_ref()
            .map(Records::cancellation)
            .ok_or(io::ErrorKind::NotConnected.into())
    }

    fn deadline(&self) -> io::Result<Instant> {
        let message = self.limits.deadline()?;
        Ok(self.deadline.map_or(message, |cap| cap.min(message)))
    }

    /// Cap all subsequent message and reconnect waits by a common phase deadline.
    pub fn limit_until(&mut self, deadline: Instant) {
        self.deadline = Some(deadline);
    }

    // Taking the wire before any I/O drops the connection on partial reads,
    // timeouts and protocol errors. No subsequent call can reuse that stream.
    fn begin(&mut self, deadline: Instant) -> io::Result<Records> {
        let mut wire = self.wire.take().ok_or(io::ErrorKind::NotConnected)?;
        if Instant::now() >= deadline {
            return Err(io::ErrorKind::TimedOut.into());
        }
        wire.deadline(deadline);
        Ok(wire)
    }

    /// Send one ordered message and wait for its authenticated byte receipt.
    pub fn send(&mut self, payload: &[u8]) -> io::Result<()> {
        if payload.len() > self.max_bytes() {
            return Err(input("migration message exceeds peer limit"));
        }
        let deadline = self.deadline()?;
        let header = header(next(&self.sent)?, payload);
        if self.pending.is_some_and(|previous| previous != header) {
            return Err(input("conflicting migration retry"));
        }
        let mut wire = self.begin(deadline)?;
        self.pending = Some(header);
        wire.write(Kind::Header, &header)?;
        for chunk in payload.chunks(CHUNK) {
            wire.write(Kind::Chunk, chunk)?;
        }
        if wire.read(Kind::Ack, HEADER)? != header {
            return Err(invalid("incorrect migration receipt"));
        }
        self.sent = header;
        self.pending = None;
        self.wire = Some(wire);
        Ok(())
    }

    /// Receive and acknowledge a complete message. Partial data never escapes.
    pub fn recv(&mut self) -> io::Result<Vec<u8>> {
        if self.pending.is_some() {
            return Err(input("migration send requires recovery"));
        }
        let mut wire = self.begin(self.deadline()?)?;
        let header: Header = wire.read(Kind::Header, HEADER)?.try_into().unwrap();
        let len = number(&header[8..16]);
        if number(&header[..8]) != next(&self.received)? || len > self.max_bytes() as u64 {
            return Err(invalid("invalid migration sequence or length"));
        }
        let len = len as usize;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(len)
            .map_err(|_| io::ErrorKind::OutOfMemory)?;
        let mut hash = digest::Context::new(&digest::SHA256);
        while bytes.len() < len {
            let chunk = wire.read(Kind::Chunk, CHUNK.min(len - bytes.len()))?;
            hash.update(chunk);
            bytes.extend_from_slice(chunk);
        }
        if hash.finish().as_ref() != &header[16..] {
            return Err(invalid("invalid migration message digest"));
        }
        wire.write(Kind::Ack, &header)?;
        self.received = header;
        self.wire = Some(wire);
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests;
