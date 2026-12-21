//! ByteLevel tokenization with explicit controls and optional repeated media placeholders.
use crate::Tokenization;
use keel_media::MediaItem;
use keel_tokenize::{
    ChunkPolicy, CutChunks, Detokenizer, Error, MediaExpander, Result, TokenRole, Tokenizer,
};
use std::sync::Arc;

pub struct ByteLevel {
    tokenizer: Tokenizer,
    pub chunks: CutChunks,
    decoder: Option<Detokenizer>,
    pub media_token: Option<u32>,
}
impl ByteLevel {
    pub fn new(tokenizer: Tokenizer, controls: impl Into<Arc<[u32]>>) -> Self {
        let controls = controls.into();
        let decoder = tokenizer
            .detokenizer(move |id| {
                if controls.contains(&id) {
                    TokenRole::Control
                } else {
                    TokenRole::Text
                }
            })
            .ok();
        Self {
            tokenizer,
            decoder,
            chunks: DEFAULT_CHUNKS,
            media_token: None,
        }
    }
    pub fn with_media_token(mut self, id: u32) -> Self {
        self.media_token = Some(id);
        self
    }
}
pub const DEFAULT_CHUNKS: CutChunks = CutChunks {
    min_cached_bytes: 1 << 10,
    max_chunk_bytes: 256 << 10,
    target_bytes: 64 << 10,
    open_tail: true,
};

impl Tokenization for ByteLevel {
    fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }
    fn policy(&self) -> &dyn ChunkPolicy {
        &self.chunks
    }
    fn media_expander<'a>(&self, media: &'a [MediaItem]) -> Box<dyn MediaExpander + 'a> {
        Box::new(RepeatedMedia {
            media,
            id: self.media_token,
        })
    }
    fn detokenizer(&self) -> Result<Detokenizer> {
        self.decoder.clone().ok_or(Error::Decoder)
    }
}
struct RepeatedMedia<'a> {
    media: &'a [MediaItem],
    id: Option<u32>,
}

impl MediaExpander for RepeatedMedia<'_> {
    fn expand(&self, item: usize, out: &mut Vec<u32>) -> Result<()> {
        let id = self.id.ok_or(Error::Media(item, "media is disabled"))?;
        let count = self
            .media
            .get(item)
            .ok_or(Error::Media(item, "missing image"))?
            .plan
            .tokens;
        if count == 0 {
            return Err(Error::Media(item, "image plan has no tokens"));
        }
        out.extend(std::iter::repeat_n(id, count as usize));
        Ok(())
    }
}
