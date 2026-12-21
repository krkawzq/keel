//! Authenticated, fixed-size records. The caller knows the next type and
//! plaintext size from its local protocol state, including the last chunk.
use super::{CHUNK, invalid};
use ring::{
    aead::{self, BoundKey},
    digest, hkdf,
    rand::{SecureRandom, SystemRandom},
};
use std::{
    io::{self, Read, Write},
    net::TcpStream,
    sync::Arc,
    time::{Duration, Instant},
};

const MAGIC: &[u8] = b"keel-migrate/tcp/1";
const TAG: usize = 16;

#[derive(Copy, Clone)]
pub(super) enum Role {
    Client,
    Server,
}

#[repr(u8)]
pub(super) enum Kind {
    Hello = 1,
    Header = 2,
    Chunk = 3,
    Ack = 4,
}

struct Counter(u64);

impl aead::NonceSequence for Counter {
    fn advance(&mut self) -> Result<aead::Nonce, ring::error::Unspecified> {
        self.0 = self.0.checked_add(1).ok_or(ring::error::Unspecified)?;
        let mut bytes = [0; 12];
        bytes[4..].copy_from_slice(&self.0.to_be_bytes());
        Ok(aead::Nonce::assume_unique_for_key(bytes))
    }
}

// A per-syscall timeout alone would let a slow peer hold the cut indefinitely.
struct Socket {
    stream: Arc<TcpStream>,
    deadline: Instant,
}

impl Socket {
    fn remaining(&self) -> io::Result<Duration> {
        self.deadline
            .checked_duration_since(Instant::now())
            .filter(|remaining| !remaining.is_zero())
            .ok_or(io::ErrorKind::TimedOut.into())
    }
}

impl Read for Socket {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.stream.set_read_timeout(Some(self.remaining()?))?;
        self.stream.as_ref().read(buf).map_err(timeout)
    }
}

impl Write for Socket {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.stream.set_write_timeout(Some(self.remaining()?))?;
        self.stream.as_ref().write(buf).map_err(timeout)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.stream.as_ref().flush()
    }
}

fn timeout(err: io::Error) -> io::Error {
    if err.kind() == io::ErrorKind::WouldBlock {
        io::ErrorKind::TimedOut.into()
    } else {
        err
    }
}

pub(super) struct Records {
    socket: Socket,
    writer: aead::SealingKey<Counter>,
    reader: aead::OpeningKey<Counter>,
    scratch: Vec<u8>,
}

pub(super) fn session_key(session: u128, secret: &[u8; 32]) -> hkdf::Prk {
    hkdf::Salt::new(hkdf::HKDF_SHA256, &session.to_be_bytes()).extract(secret)
}

impl Records {
    pub(super) fn start(
        stream: TcpStream,
        deadline: Instant,
        role: Role,
        key: &hkdf::Prk,
        binding: &[u8; 32],
    ) -> io::Result<(Self, [u8; 32])> {
        stream.set_nonblocking(false)?;
        stream.set_nodelay(true)?;
        let mut socket = Socket {
            stream: Arc::new(stream),
            deadline,
        };
        let mut local = [0; 32];
        SystemRandom::new()
            .fill(&mut local)
            .map_err(|_| io::Error::other("migration randomness unavailable"))?;
        let mut remote = [0; 32];
        socket.write_all(&local)?;
        socket.read_exact(&mut remote)?;
        let (client, server) = match role {
            Role::Client => (local, remote),
            Role::Server => (remote, local),
        };

        // The initial transcript identifies the in-memory channel across
        // reconnects. Every socket gets fresh keys even when cursors coincide.
        let mut hash = digest::Context::new(&digest::SHA256);
        hash.update(MAGIC);
        hash.update(binding);
        hash.update(&client);
        hash.update(&server);
        let transcript = hash.finish();
        let derive = |direction: &[u8]| -> io::Result<aead::UnboundKey> {
            let info = [transcript.as_ref(), direction];
            let okm = key
                .expand(&info, &aead::CHACHA20_POLY1305)
                .map_err(|_| io::Error::other("migration key derivation failed"))?;
            Ok(okm.into())
        };
        let c2s = derive(b"client to server")?;
        let s2c = derive(b"server to client")?;
        let (tx, rx) = match role {
            Role::Client => (c2s, s2c),
            Role::Server => (s2c, c2s),
        };
        let records = Self {
            socket,
            writer: aead::SealingKey::new(tx, Counter(0)),
            reader: aead::OpeningKey::new(rx, Counter(0)),
            scratch: Vec::with_capacity(CHUNK + TAG),
        };
        Ok((records, transcript.as_ref().try_into().unwrap()))
    }

    pub(super) fn cancellation(&self) -> super::Cancellation {
        super::Cancellation(Arc::downgrade(&self.socket.stream))
    }

    pub(super) fn deadline(&mut self, deadline: Instant) {
        self.socket.deadline = deadline;
    }

    pub(super) fn write(&mut self, kind: Kind, bytes: &[u8]) -> io::Result<()> {
        self.scratch.clear();
        self.scratch.extend_from_slice(bytes);
        self.writer
            .seal_in_place_append_tag(aead::Aad::from([kind as u8]), &mut self.scratch)
            .map_err(|_| invalid("migration record encryption failed"))?;
        self.socket.write_all(&self.scratch)
    }

    pub(super) fn read(&mut self, kind: Kind, size: usize) -> io::Result<&[u8]> {
        self.scratch.resize(size + TAG, 0);
        self.socket.read_exact(&mut self.scratch)?;
        let bytes = self
            .reader
            .open_in_place(aead::Aad::from([kind as u8]), &mut self.scratch)
            .map_err(|_| invalid("migration record authentication failed"))?;
        Ok(bytes)
    }
}
