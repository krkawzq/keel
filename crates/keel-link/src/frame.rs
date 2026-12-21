use serde::{Deserialize, Serialize};

use crate::{EpId, Error, MethodId, Prio, RejectReason};

pub(crate) const HEADER_LEN: usize = 56;
pub(crate) const MAGIC: u64 = u64::from_le_bytes(*b"KEEL-L01");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Kind {
    Send = 1,
    Call,
    Reply,
    ReplyErr,
    Cancel,
    StreamOpen,
    StreamItem,
    StreamEnd,
    StreamClose,
    Credit,
    Ping,
    Pong,
    Ctrl,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Header {
    pub len: usize,
    pub kind: Kind,
    pub prio: Prio,
    pub src: EpId,
    pub dst: EpId,
    pub method: MethodId,
    pub corr: u64,
    pub epoch: u64,
    pub send_ts: u64,
}

impl Header {
    pub(crate) fn new(kind: Kind) -> Self {
        Self {
            len: 0,
            kind,
            prio: Prio::Urgent,
            src: EpId(0),
            dst: EpId(0),
            method: MethodId(0),
            corr: 0,
            epoch: 0,
            send_ts: 0,
        }
    }

    pub(crate) fn encode(self) -> [u8; HEADER_LEN] {
        let mut buf = [0; HEADER_LEN];
        buf[..4].copy_from_slice(&(self.len as u32).to_le_bytes());
        buf[4] = self.kind as u8;
        buf[6] = u8::from(self.prio == Prio::Urgent);
        for (chunk, field) in buf[8..].chunks_exact_mut(8).zip([
            self.src.0,
            self.dst.0,
            self.method.0,
            self.corr,
            self.epoch,
            self.send_ts,
        ]) {
            chunk.copy_from_slice(&field.to_le_bytes());
        }
        buf
    }

    pub(crate) fn decode(buf: &[u8; HEADER_LEN], max_body: usize) -> Option<Self> {
        let len = u32::from_le_bytes(*buf.first_chunk()?) as usize;
        if len > max_body || buf[5] != 0 || buf[7] != 0 {
            return None;
        }
        let prio = match buf[6] {
            0 => Prio::Normal,
            1 => Prio::Urgent,
            _ => return None,
        };
        let kind = match buf[4] {
            1 => Kind::Send,
            2 => Kind::Call,
            3 => Kind::Reply,
            4 => Kind::ReplyErr,
            5 => Kind::Cancel,
            6 => Kind::StreamOpen,
            7 => Kind::StreamItem,
            8 => Kind::StreamEnd,
            9 => Kind::StreamClose,
            10 => Kind::Credit,
            11 => Kind::Ping,
            12 => Kind::Pong,
            13 => Kind::Ctrl,
            _ => return None,
        };
        let field = |i: usize| buf.get(i..)?.first_chunk().copied().map(u64::from_le_bytes);
        let method = MethodId(field(24)?);
        match kind {
            Kind::StreamOpen if len < 4 => return None,
            Kind::Credit if len != 4 => return None,
            Kind::Cancel | Kind::Ping | Kind::Pong if len != 0 => return None,
            Kind::Ctrl if method == BYE && len != 0 => return None,
            _ => {}
        }
        Some(Self {
            len,
            kind,
            prio,
            src: EpId(field(8)?),
            dst: EpId(field(16)?),
            method,
            corr: field(32)?,
            epoch: field(40)?,
            send_ts: field(48)?,
        })
    }

    pub(crate) fn reversed(self, kind: Kind) -> Self {
        Self {
            kind,
            src: self.dst,
            dst: self.src,
            len: 0,
            ..self
        }
    }
}

pub(crate) const HELLO: MethodId = MethodId(1);
pub(crate) const ACCEPT: MethodId = MethodId(2);
pub(crate) const REJECT: MethodId = MethodId(3);
pub(crate) const ANNOUNCE: MethodId = MethodId(4);
pub(crate) const BYE: MethodId = MethodId(5);

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct Hello {
    pub magic: u64,
    pub major: u16,
    pub minor: u16,
    pub name: String,
    pub incarnation: u64,
    pub services: Vec<(String, u64)>,
    pub features: u64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(crate) enum RejectCode {
    Version,
    Duplicate,
    SelfConnect,
    NameMismatch,
    Protocol,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct Announce {
    pub name: String,
    pub epoch: u64,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
pub(crate) enum ErrorCode {
    NoRoute,
    NoEndpoint,
    PeerLost,
    Timeout,
    Cancelled,
    Full,
    Fenced,
    Codec,
    TooLarge,
    Rejected(RejectReason),
    Closed,
    Aborted,
}

impl From<ErrorCode> for Error {
    fn from(value: ErrorCode) -> Self {
        match value {
            ErrorCode::NoRoute => Self::NoRoute,
            ErrorCode::NoEndpoint => Self::NoEndpoint,
            ErrorCode::PeerLost => Self::PeerLost,
            ErrorCode::Timeout => Self::Timeout,
            ErrorCode::Cancelled => Self::Cancelled,
            ErrorCode::Full => Self::Full,
            ErrorCode::Fenced => Self::Fenced,
            ErrorCode::Codec => Self::Codec,
            ErrorCode::TooLarge => Self::TooLarge,
            ErrorCode::Rejected(r) => Self::Rejected(r),
            ErrorCode::Closed => Self::Closed,
            ErrorCode::Aborted => Self::Aborted,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_round_trip_and_validation() {
        let header = Header {
            len: 4,
            kind: Kind::Credit,
            prio: Prio::Normal,
            src: EpId(0x7675_7473_7271_7079),
            dst: EpId(2),
            method: MethodId(3),
            corr: 4,
            epoch: 5,
            send_ts: 6,
        };
        let bytes = header.encode();
        assert_eq!(
            &bytes[..16],
            &[
                4, 0, 0, 0, 10, 0, 0, 0, 0x79, 0x70, 0x71, 0x72, 0x73, 0x74, 0x75, 0x76
            ]
        );
        assert_eq!(Header::decode(&bytes, 4), Some(header));
        assert!(Header::decode(&bytes, 3).is_none());
        for (offset, invalid) in [(4, 0), (5, 1), (6, 2), (7, 1), (0, 3)] {
            let mut corrupt = bytes;
            corrupt[offset] = invalid;
            assert!(Header::decode(&corrupt, 4).is_none());
        }
    }
}
