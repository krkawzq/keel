//! Control channel messages (msgpack bodies of the frames in
//! [`control::frame`](crate::control)).
//!
//! A connection carries requests both ways; each is answered by one reply
//! frame with the same request id. Region coordinates on the wire are always
//! from the receiver's point of view: `Local` names a region the receiver
//! exported, `Sender` a region of the sender (with its RDMA registration, so
//! the receiver can reach it one-sided).

use serde::{Deserialize, Serialize};

use std::sync::Arc;

use crate::batch::Priority;
use crate::loc::{Ids, Loc, Piece, Source};
use crate::region::{RegionDesc, RegionRef};
use crate::{Error, Result};

/// Version of the control protocol; peers that differ are disconnected at
/// the hello.
pub(crate) const PROTO: u32 = 2;

/// A request.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) enum Msg {
    /// First message of a connection, from the connecting side.
    Hello(Hello),
    OpenRail {
        source: u32,
        target: u32,
        address: keel_rdma::Address,
    },
    #[cfg(feature = "rdma-mock")]
    MockCopy {
        id: u64,
        offsets: Vec<(u64, u64)>,
        write: Option<Blob>,
    },
    /// Is region `id` exported? Answered by `Resolved`.
    Resolve { id: u64 },
    /// Run these transfers as one batch; answered by `Copied`.
    Copy(CopyReq),
    /// Stop starting parts of the `Copy` with this request id (no reply).
    Cancel { req: u64 },
    /// Region `id` is no longer exported (no reply).
    Revoke { id: u64 },
    /// Deliver a notification; answered by `Ack` once queued.
    Notify {
        #[serde(with = "bytes")]
        payload: Vec<u8>,
    },
}

/// A reply.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) enum Reply {
    Hello(Hello),
    RailReady(keel_rdma::Address),
    #[cfg(feature = "rdma-mock")]
    MockDone(Blob),
    Resolved(Resolved),
    /// Failures as `(transfer, destination, error)`, the destination
    /// `None` when the whole transfer failed; empty when every transfer
    /// succeeded.
    Copied {
        failures: Vec<(u32, Option<u32>, WireError)>,
    },
    Ack,
    Err(WireError),
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct Hello {
    /// Fabric name.
    pub name: String,
    /// [`PROTO`] of the sender.
    pub proto: u32,
    /// RDMA rails; `None` when the fabric runs without RDMA.
    pub net: Option<NetHello>,
}

/// What a peer needs to reach this process's rails.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct NetHello {
    pub rails: Vec<RailHello>,
    /// Per GPU ordinal, the indices of the rails closest to it.
    pub gpu_rails: Vec<Vec<u32>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct RailHello {
    pub nic: String,
    pub ethernet: bool,
    pub simulated: bool,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct Resolved {
    pub desc: RegionDesc,
    /// Per rail, the region's RDMA registration (empty without RDMA, or for
    /// regions that are not registered, such as files).
    pub md: Vec<Blob>,
}

/// An opaque byte string, encoded as msgpack binary.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Blob(#[serde(with = "bytes")] pub Vec<u8>);

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct CopyReq {
    pub transfers: Vec<WireTransfer>,
    /// Remaining time to the sender's deadline, in microseconds.
    pub deadline_us: Option<u64>,
    pub prio: u8,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct WireTransfer {
    pub src: WireSource,
    pub dsts: Vec<WireLoc>,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) enum WireSource {
    Loc(WireLoc),
    Inline(#[serde(with = "bytes")] Vec<u8>),
    Fill { byte: u8, len: u64 },
}

/// A location: its region, its pieces and its window.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct WireLoc {
    pub end: WireEnd,
    pub pieces: Vec<WirePiece>,
    pub start: u64,
    pub len: u64,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) enum WireEnd {
    /// A region the receiver exported, by id.
    Local(u64),
    /// A region of the sender.
    Sender { desc: RegionDesc, md: Vec<Blob> },
    SharedHost {
        len: u64,
        numa: Option<u16>,
        fd: u16,
    },
    GuardedLocal {
        id: u64,
        epoch: u64,
        generation: u64,
    },
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) enum WirePiece {
    Span {
        offset: u64,
        len: u64,
    },
    Pages {
        base: u64,
        stride: u64,
        len: u64,
        ids: WireIds,
    },
    Extents(Vec<(u64, u64)>),
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) enum WireIds {
    List(Vec<u32>),
    Range { first: u32, count: u32 },
}

impl WireLoc {
    pub fn new(end: WireEnd, loc: &Loc) -> WireLoc {
        let pieces = loc
            .pieces()
            .iter()
            .map(|p| match p {
                Piece::Span { offset, len } => WirePiece::Span {
                    offset: *offset,
                    len: *len,
                },
                Piece::Pages {
                    base,
                    stride,
                    len,
                    ids,
                } => WirePiece::Pages {
                    base: *base,
                    stride: *stride,
                    len: *len,
                    ids: match ids {
                        Ids::List(l) => WireIds::List(l.to_vec()),
                        Ids::Range { first, count } => WireIds::Range {
                            first: *first,
                            count: *count,
                        },
                    },
                },
                Piece::Extents(l) => WirePiece::Extents(l.to_vec()),
            })
            .collect();
        let (start, len) = loc.window();
        WireLoc {
            end,
            pieces,
            start,
            len,
        }
    }

    /// The location on `region`. Page lists that were one shared list on
    /// the sender arrive as separate copies.
    pub fn loc(self, region: RegionRef) -> Loc {
        let pieces: Arc<[Piece]> = self
            .pieces
            .into_iter()
            .map(|p| match p {
                WirePiece::Span { offset, len } => Piece::Span { offset, len },
                WirePiece::Pages {
                    base,
                    stride,
                    len,
                    ids,
                } => Piece::Pages {
                    base,
                    stride,
                    len,
                    ids: match ids {
                        WireIds::List(l) => Ids::List(l.into()),
                        WireIds::Range { first, count } => Ids::Range { first, count },
                    },
                },
                WirePiece::Extents(l) => Piece::Extents(l.into()),
            })
            .collect();
        let mut loc = Loc::from_parts(region, pieces, self.start, self.len);
        if let WireEnd::GuardedLocal {
            epoch, generation, ..
        } = self.end
        {
            loc.version = Some((epoch, generation));
        }
        loc
    }
}

impl WireSource {
    /// A non-location source; `None` for `Source::Loc`.
    pub fn plain(src: &Source) -> Option<WireSource> {
        match src {
            Source::Loc(_) => None,
            Source::Inline(b) => Some(WireSource::Inline(b.to_vec())),
            Source::Fill { byte, len } => Some(WireSource::Fill {
                byte: *byte,
                len: *len,
            }),
        }
    }
}

/// An [`Error`] on the wire.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct WireError {
    pub kind: String,
    pub msg: String,
}

impl From<&Error> for WireError {
    fn from(e: &Error) -> WireError {
        let msg = match e {
            Error::TimedOut | Error::Cancelled | Error::StaleRead => String::new(),
            Error::PeerUnreachable(m)
            | Error::Io(m)
            | Error::NoSpace(m)
            | Error::RegistrationInvalid(m)
            | Error::Invalid(m)
            | Error::Unsupported(m)
            | Error::Skipped(m) => m.clone(),
        };
        WireError {
            kind: e.kind().to_string(),
            msg,
        }
    }
}

impl WireError {
    /// The error, with `peer` prefixed to messages from it.
    pub fn error(&self, peer: &str) -> Error {
        let m = format!("{peer}: {}", self.msg);
        match self.kind.as_str() {
            "timed_out" => Error::TimedOut,
            "cancelled" => Error::Cancelled,
            "peer_unreachable" => Error::PeerUnreachable(m),
            "io" => Error::Io(m),
            "no_space" => Error::NoSpace(m),
            "registration_invalid" => Error::RegistrationInvalid(m),
            "stale_read" => Error::StaleRead,
            "invalid" => Error::Invalid(m),
            "unsupported" => Error::Unsupported(m),
            "skipped" => Error::Skipped(m),
            other => Error::Io(format!("{peer}: {other}: {}", self.msg)),
        }
    }
}

pub(crate) fn prio_code(p: Priority) -> u8 {
    p.index() as u8
}

pub(crate) fn prio_of(code: u8) -> Priority {
    match code {
        0 => Priority::Expedited,
        2 => Priority::Background,
        _ => Priority::Normal,
    }
}

#[cfg(test)]
pub(crate) fn encode<T: Serialize>(v: &T) -> Vec<u8> {
    rmp_serde::to_vec(v).expect("control messages always serialise")
}

pub(crate) fn decode<'a, T: Deserialize<'a>>(b: &'a [u8]) -> Result<T> {
    rmp_serde::from_slice(b).map_err(|e| Error::Io(format!("malformed control message: {e}")))
}

/// `Vec<u8>` as msgpack binary rather than an array of integers.
mod bytes {
    use serde::de::{Error, SeqAccess, Visitor};
    use serde::{Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &[u8], s: S) -> Result<S::Ok, S::Error> {
        s.serialize_bytes(v)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Vec<u8>;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("bytes")
            }
            fn visit_bytes<E: Error>(self, v: &[u8]) -> Result<Vec<u8>, E> {
                Ok(v.to_vec())
            }
            fn visit_byte_buf<E: Error>(self, v: Vec<u8>) -> Result<Vec<u8>, E> {
                Ok(v)
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> Result<Vec<u8>, A::Error> {
                let mut out = Vec::new();
                while let Some(b) = a.next_element::<u8>()? {
                    out.push(b);
                }
                Ok(out)
            }
        }
        d.deserialize_byte_buf(V)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::region::RegionKind;

    #[test]
    fn queue_addresses_round_trip() {
        let address = keel_rdma::Address::default();
        let request = Msg::OpenRail {
            source: 1,
            target: 7,
            address,
        };
        let Msg::OpenRail {
            source: 1,
            target: 7,
            address,
        } = decode::<Msg>(&encode(&request)).unwrap()
        else {
            panic!("wrong rail")
        };
        let response = Reply::RailReady(address);
        assert!(matches!(
            decode::<Reply>(&encode(&response)).unwrap(),
            Reply::RailReady(_)
        ));
    }

    #[test]
    fn messages_round_trip() {
        let desc = RegionDesc {
            segment_breaks: vec![],
            owner: "a".into(),
            id: 3,
            kind: RegionKind::Device,
            len: 9,
            addr: 77,
            gpu: Some(1),
            align: 1,
        };
        let pages = WirePiece::Pages {
            base: 1,
            stride: 2,
            len: 3,
            ids: WireIds::List(vec![4, 5]),
        };
        let m = Msg::Copy(CopyReq {
            transfers: vec![
                WireTransfer {
                    src: WireSource::Loc(WireLoc {
                        end: WireEnd::Local(5),
                        pieces: vec![pages, WirePiece::Extents(vec![(9, 1)])],
                        start: 1,
                        len: 6,
                    }),
                    dsts: vec![
                        WireLoc {
                            end: WireEnd::Sender {
                                desc: desc.clone(),
                                md: vec![Blob(vec![0, 255, 7])],
                            },
                            pieces: vec![WirePiece::Span { offset: 0, len: 6 }],
                            start: 0,
                            len: 6,
                        },
                        WireLoc {
                            end: WireEnd::Local(6),
                            pieces: vec![WirePiece::Pages {
                                base: 0,
                                stride: 8,
                                len: 2,
                                ids: WireIds::Range { first: 1, count: 3 },
                            }],
                            start: 0,
                            len: 6,
                        },
                    ],
                },
                WireTransfer {
                    src: WireSource::Inline(vec![1, 2, 3]),
                    dsts: vec![],
                },
                WireTransfer {
                    src: WireSource::Fill { byte: 9, len: 4 },
                    dsts: vec![],
                },
            ],
            deadline_us: Some(12),
            prio: 2,
        });
        let b = encode(&m);
        let Msg::Copy(c) = decode::<Msg>(&b).unwrap() else {
            panic!()
        };
        let WireEnd::Sender { desc: d, md } = &c.transfers[0].dsts[0].end else {
            panic!()
        };
        assert_eq!(
            (d, &md[0].0[..], c.deadline_us, c.prio),
            (&desc, &[0u8, 255, 7][..], Some(12), 2)
        );
        let WireSource::Loc(src) = &c.transfers[0].src else {
            panic!()
        };
        assert_eq!((src.start, src.len, src.pieces.len()), (1, 6, 2));
        assert!(matches!(
            &c.transfers[0].dsts[1].pieces[0],
            WirePiece::Pages {
                ids: WireIds::Range { first: 1, count: 3 },
                ..
            }
        ));
        assert!(matches!(&c.transfers[1].src, WireSource::Inline(v) if v == &[1, 2, 3]));
        assert!(matches!(
            c.transfers[2].src,
            WireSource::Fill { byte: 9, len: 4 }
        ));
        let payload: Vec<u8> = (0..=255).collect();
        let b = encode(&Msg::Notify {
            payload: payload.clone(),
        });
        // Binary, not an array of integers.
        assert!(b.len() < payload.len() + 16);
        let Msg::Notify { payload: p } = decode::<Msg>(&b).unwrap() else {
            panic!()
        };
        assert_eq!(p, payload);
        let r = decode::<Reply>(&encode(&Reply::Copied {
            failures: vec![(1, Some(2), WireError::from(&Error::Io("x".into())))],
        }))
        .unwrap();
        assert!(
            matches!(r, Reply::Copied { failures } if failures[0].0 == 1 && failures[0].1 == Some(2))
        );
        for e in [
            Error::TimedOut,
            Error::Cancelled,
            Error::StaleRead,
            Error::Io("x".into()),
            Error::Skipped("y".into()),
            Error::NoSpace("z".into()),
        ] {
            assert_eq!(WireError::from(&e).error("p").kind(), e.kind());
        }
        assert!(decode::<Msg>(&[0xc1]).is_err());
    }
}
