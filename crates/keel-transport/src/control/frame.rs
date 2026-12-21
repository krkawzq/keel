//! Framing: `[u32 length][u32 flags][u64 request id][msgpack body]`, little
//! endian, the length counting body bytes only.
//!
//! Both ends send requests; a reply carries the request's id and the `REPLY`
//! flag. Unknown flag bits and oversized bodies are protocol errors, which
//! close the connection.

use std::io::{self, Read};

pub const HEADER: usize = 16;
/// Largest body accepted or sent. Control messages are small; a `Copy` with
/// many pages is the largest.
pub const MAX_BODY: usize = 64 << 20;
pub const REPLY: u32 = 1;
pub const FDS: u32 = 2;
const KNOWN: u32 = REPLY | FDS;

#[derive(Debug, PartialEq, Eq)]
pub struct Frame {
    pub flags: u32,
    pub id: u64,
    pub body: Vec<u8>,
}

/// Encode directly into the frame and stop at the size limit even if the
/// message contains many repeated page lists.
pub fn message(flags: u32, id: u64, value: &impl serde::Serialize) -> io::Result<Vec<u8>> {
    struct Buffer(Vec<u8>);
    impl io::Write for Buffer {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if buf.len() > MAX_BODY + HEADER - self.0.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "control message exceeds the limit",
                ));
            }
            self.0.extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut out = Buffer(vec![0; HEADER]);
    rmp_serde::encode::write(&mut out, value).map_err(io::Error::other)?;
    let len = (out.0.len() - HEADER) as u32;
    out.0[..4].copy_from_slice(&len.to_le_bytes());
    out.0[4..8].copy_from_slice(&flags.to_le_bytes());
    out.0[8..HEADER].copy_from_slice(&id.to_le_bytes());
    Ok(out.0)
}

#[cfg(test)]
pub fn encode(flags: u32, id: u64, body: &[u8]) -> io::Result<Vec<u8>> {
    if body.len() > MAX_BODY {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("control message of {} bytes exceeds the limit", body.len()),
        ));
    }
    let mut out = Vec::with_capacity(HEADER + body.len());
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&id.to_le_bytes());
    out.extend_from_slice(body);
    Ok(out)
}

#[cfg(test)]
pub fn write(w: &mut impl std::io::Write, flags: u32, id: u64, body: &[u8]) -> io::Result<()> {
    w.write_all(&encode(flags, id, body)?)
}

/// The next frame; `None` at a clean end of stream between frames.
pub fn read(r: &mut impl Read) -> io::Result<Option<Frame>> {
    let mut h = [0u8; HEADER];
    let mut got = 0;
    while got < HEADER {
        match r.read(&mut h[got..]) {
            Ok(0) if got == 0 => return Ok(None),
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => got += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    let len = u32::from_le_bytes(h[0..4].try_into().unwrap()) as usize;
    let flags = u32::from_le_bytes(h[4..8].try_into().unwrap());
    let id = u64::from_le_bytes(h[8..16].try_into().unwrap());
    if len > MAX_BODY {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("control frame of {len} bytes exceeds the limit"),
        ));
    }
    if flags & !KNOWN != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unknown control frame flags {flags:#x}"),
        ));
    }
    let mut body = vec![0u8; len];
    r.read_exact(&mut body)?;
    Ok(Some(Frame { flags, id, body }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_round_trip_and_reject_garbage() {
        let mut buf = Vec::new();
        write(&mut buf, REPLY, 42, b"hello").unwrap();
        write(&mut buf, 0, u64::MAX, b"").unwrap();
        assert_eq!(&buf[..4], &5u32.to_le_bytes());
        let mut r = &buf[..];
        assert_eq!(
            read(&mut r).unwrap(),
            Some(Frame {
                flags: REPLY,
                id: 42,
                body: b"hello".to_vec()
            })
        );
        assert_eq!(
            read(&mut r).unwrap(),
            Some(Frame {
                flags: 0,
                id: u64::MAX,
                body: Vec::new()
            })
        );
        assert_eq!(read(&mut r).unwrap(), None);
        // Truncated header and body.
        assert!(read(&mut &buf[..7]).is_err());
        assert!(read(&mut &buf[..HEADER + 2]).is_err());
        let mut bad = encode(0, 1, b"x").unwrap();
        bad[4] = 0x80;
        assert!(read(&mut &bad[..]).is_err());
        let mut huge = encode(0, 1, b"").unwrap();
        huge[..4].copy_from_slice(&(MAX_BODY as u32 + 1).to_le_bytes());
        assert!(read(&mut &huge[..]).is_err());
    }
}
