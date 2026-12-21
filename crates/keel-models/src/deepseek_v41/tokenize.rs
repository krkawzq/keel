use super::DeepseekV41;
use keel_media::MediaItem;
use keel_render::Tokenization;
use keel_tokenize::{ChunkPolicy, Detokenizer, MediaExpander, Result, Tokenizer};

impl Tokenization for DeepseekV41 {
    fn tokenizer(&self) -> &Tokenizer {
        self.config.tokenization.tokenizer()
    }
    fn policy(&self) -> &dyn ChunkPolicy {
        self.config.tokenization.policy()
    }
    fn media_expander<'a>(&self, media: &'a [MediaItem]) -> Box<dyn MediaExpander + 'a> {
        self.config.tokenization.media_expander(media)
    }
    fn detokenizer(&self) -> Result<Detokenizer> {
        self.config.tokenization.detokenizer()
    }
}
