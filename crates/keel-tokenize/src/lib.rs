//! Prompt tokenization and incremental ByteLevel decoding.

mod arena;
mod chunk;
pub mod cuts;
mod detokenize;
mod inflight;
mod mock;
mod pipeline;
mod profile;
mod scan;
mod shared;
mod tokenizer;

pub use arena::{
    ArenaStats, ArenaStore, CapacityReport, ChunkMutation, DEFAULT_HIGH_WATERMARK,
    DEFAULT_QUARANTINE, HEADER_BYTES, MigrationHold, SLOT_CLASSES, SlotRef, TRAILER_BYTES,
};
pub use chunk::{
    Chunk, ChunkClass, ChunkEntry, ChunkKey, ChunkPolicy, ChunkStore, CutChunks, LookupItem,
    LookupReady, MapStore, PendingLookup,
};
pub use detokenize::{Detokenizer, DetokenizerState, TokenRole, byte_level_value};
pub use inflight::Inflight;
pub use mock::mock_tokenizer;
pub use pipeline::{
    ChunkSpan, Encoded, MediaExpander, MediaSpan, Parts, Plan, Stage, Stats, Tokens, assemble,
    encode_unit, plan, tokenize, tokenize_with_observer,
};
pub use profile::Profile;
pub use scan::{Piece, PieceKind, Scan};
pub use shared::{
    ChunkReport, ChunkSpill, DEFAULT_MIN_REMOTE_GATHER_BYTES, Holder, PeerInfo, RemoteCacheLimits,
    SharedChunkStore, SharedStats,
};
pub use tokenizer::Tokenizer;

use std::ops::Range;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Rendered {
    pub text: String,
    /// Sorted, disjoint UTF-8 byte ranges encoded as plain text.
    pub literals: Vec<Range<usize>>,
    /// Sorted by byte offset and disjoint from the literal ranges.
    pub media: Vec<MediaSlot>,
    /// Sorted by unique byte offset. Each cut starts a chunk of its class.
    pub cuts: Vec<Cut>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaSlot {
    pub offset: usize,
    pub len: usize,
    pub item: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cut {
    pub offset: usize,
    pub class: ChunkClass,
}

/// Version of this crate's tokenization semantics, part of every fingerprint.
pub const IMPL_VERSION: &str = "keel-tokenize/1";
/// The pinned `tokenizers` release.
pub const TOKENIZERS_VERSION: &str = "0.23.2";

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("tokenizer: {0}")]
    Tokenizer(String),
    #[error("invalid tokenizer.json: {0}")]
    Spec(String),
    #[error("invalid range: {0}")]
    Range(String),
    #[error("unsupported detokenizer: expected a ByteLevel decoder")]
    Decoder,
    #[error("cannot expand media item {0}: {1}")]
    Media(usize, &'static str),
    #[error("invalid token chunk store response")]
    Store,
    #[error("tokenization was cancelled")]
    Cancelled,
    #[error(transparent)]
    Join(#[from] keel_multithread::JoinError),
}

impl From<tokenizers::Error> for Error {
    fn from(error: tokenizers::Error) -> Self {
        Self::Tokenizer(error.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Error>;
