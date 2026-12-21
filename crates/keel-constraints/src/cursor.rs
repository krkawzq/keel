//! Portable scheduler state. The backend separately restores the matcher,
//! immutable program and history at the same committed token boundary.

use keel_engine_protocol::{
    elastic::{ComponentState, StateCodec},
    sha256,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cursor {
    Device,
    Host,
    HostSelfLoop,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum CursorError {
    #[error("unsupported constraint cursor codec")]
    Unsupported,
    #[error("invalid constraint cursor")]
    Invalid,
}

fn codec() -> StateCodec {
    StateCodec {
        name: "std.constraint_cursor".into(),
        version: 1,
        schema_digest: sha256(b"u8:host_cursor=1,in_self_loop=2"),
        max_bytes: 1,
    }
}

impl Cursor {
    pub fn new(host: bool, in_self_loop: bool) -> Result<Self, CursorError> {
        match (host, in_self_loop) {
            (false, false) => Ok(Self::Device),
            (true, false) => Ok(Self::Host),
            (true, true) => Ok(Self::HostSelfLoop),
            (false, true) => Err(CursorError::Invalid),
        }
    }

    pub fn checkpoint(self) -> ComponentState {
        let bytes = vec![match self {
            Self::Device => 0,
            Self::Host => 1,
            Self::HostSelfLoop => 3,
        }];
        ComponentState {
            codec: codec(),
            rebuild: false,
            digest: sha256(&bytes),
            bytes,
        }
    }

    pub fn restore(record: &ComponentState) -> Result<Self, CursorError> {
        if record.codec != codec() || record.rebuild {
            return Err(CursorError::Unsupported);
        }
        if record.bytes.len() != 1 || sha256(&record.bytes) != record.digest {
            return Err(CursorError::Invalid);
        }
        match record.bytes[0] {
            0 => Ok(Self::Device),
            1 => Ok(Self::Host),
            3 => Ok(Self::HostSelfLoop),
            _ => Err(CursorError::Invalid),
        }
    }
}

#[test]
fn cursor_requires_a_host_matcher_before_self_loop_optimization() {
    use CursorError::{Invalid, Unsupported};
    for (host, looping, flags) in [(false, false, 0), (true, false, 1), (true, true, 3)] {
        let cursor = Cursor::new(host, looping).unwrap();
        let mut record = cursor.checkpoint();
        assert_eq!(record.bytes, [flags]);
        assert_eq!(Cursor::restore(&record), Ok(cursor));
        record.codec.version += 1;
        assert_eq!(Cursor::restore(&record), Err(Unsupported));
    }
    assert_eq!(Cursor::new(false, true), Err(Invalid));
    for bytes in [vec![], vec![2], vec![4], vec![1, 0]] {
        let mut record = Cursor::Device.checkpoint();
        record.digest = sha256(&bytes);
        record.bytes = bytes;
        assert_eq!(Cursor::restore(&record), Err(Invalid));
    }
    let mut stale = Cursor::Host.checkpoint();
    stale.bytes[0] = 3;
    assert_eq!(Cursor::restore(&stale), Err(Invalid));
}
