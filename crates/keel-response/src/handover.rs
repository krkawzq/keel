//! Portable cut and control records for a negotiated movable response.
//! Send the checkpoint over bounded bulk transport. Only control records
//! and frames belong on Link. The digest verifies state, not authorization.

use crate::{ResponseEncoder, ResponseFrame};
use keel_render::CheckpointError as Error;
use keel_stream::StreamCheckpoint;
use serde::{Deserialize, Serialize};

pub const MAX_OUTPUT_BYTES: usize = StreamCheckpoint::MAX_BYTES;
pub const VERSION: u32 = 1;
pub const SEAL_METHOD: &str = "gateway.seal_writer";
pub const ATTACH_STREAM: &str = "gateway.attach_writer";
pub const ATTACHED_MESSAGE: &str = "node.writer_attached";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SealWriter {
    pub req_id: u64,
    pub owner_epoch: u64,
    pub last_encoded_seq: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WriterSealed {
    pub req_id: u64,
    pub owner_epoch: u64,
    pub accepted_seq: u64,
    pub terminal_accepted: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttachWriter {
    pub req_id: u64,
    pub new_owner_epoch: u64,
    pub expected_sealed_seq: u64,
    pub next_seq: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WriterAttached {
    pub binding: AttachWriter,
    pub stream_id: u64,
    pub accepted: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WriterError {
    Fenced,
    Gap,
    Conflict,
    Terminal,
    Cancelled,
    Busy,
}

/// Fingerprint the canonical wire content independently of physical stream ID.
pub fn frame_digest(
    seq: u64,
    payload: &[u8],
    is_final: bool,
    output_tokens: Option<u32>,
    generated_tokens: u32,
    failed: bool,
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(&seq.to_le_bytes());
    h.update(&[is_final as u8, failed as u8, output_tokens.is_some() as u8]);
    h.update(&output_tokens.unwrap_or_default().to_le_bytes());
    h.update(&generated_tokens.to_le_bytes());
    h.update(payload);
    *h.finalize().as_bytes()
}

/// Bind the model and the original serialized factory input, including
/// strict schemas that cannot be recovered from a compiled validator.
pub fn factory_digest(model: &str, output_init: &[u8]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"keel.output.factory.v1");
    h.update(&(model.len() as u64).to_le_bytes());
    h.update(model.as_bytes());
    h.update(output_init);
    *h.finalize().as_bytes()
}

pub(crate) fn bounded_json(value: &impl Serialize) -> Result<String, Error> {
    keel_render::checkpoint_json(value, MAX_OUTPUT_BYTES)
}

#[derive(Serialize, Deserialize)]
struct State {
    codec: String,
    version: u32,
    factory: [u8; 32],
    sealed: WriterSealed,
    stream: StreamCheckpoint,
    encoder: String,
    replay: Vec<ResponseFrame>,
}

#[derive(Clone, Serialize)]
pub struct OutputCheckpoint {
    state: String,
    digest: [u8; 32],
    // Only locally captured, validated state can take the zero-trim path.
    #[serde(skip)]
    local_seal: Option<WriterSealed>,
}

pub struct RestoredOutput {
    pub sealed: WriterSealed,
    pub stream: StreamCheckpoint,
    pub encoder: ResponseEncoder,
    pub replay: Vec<ResponseFrame>,
}

impl OutputCheckpoint {
    pub fn capture(
        factory: [u8; 32],
        sealed: WriterSealed,
        stream: StreamCheckpoint,
        encoder: &ResponseEncoder,
        replay: Vec<ResponseFrame>,
    ) -> Result<Self, Error> {
        validate(sealed, &stream, encoder, &replay)?;
        let state = bounded_json(&State {
            codec: "keel.output".into(),
            version: VERSION,
            factory,
            sealed,
            stream,
            encoder: encoder.export_portable()?,
            replay,
        })?;
        let digest = *blake3::hash(state.as_bytes()).as_bytes();
        let saved = Self {
            state,
            digest,
            local_seal: Some(sealed),
        };
        keel_render::check_checkpoint_size(&saved, MAX_OUTPUT_BYTES)?;
        Ok(saved)
    }

    /// Drop the part of the retained suffix that reached ingress before
    /// the ordered fence. A missing prefix cannot be guessed after Link loss.
    pub fn confirm(self, receipt: WriterSealed) -> Result<Self, Error> {
        if self.local_seal == Some(receipt) {
            return Ok(self);
        }
        let mut state = self.decode()?;
        if receipt.terminal_accepted {
            return Err(Error::Terminal);
        }
        if receipt.req_id != state.sealed.req_id || receipt.owner_epoch != state.sealed.owner_epoch
        {
            return Err(Error::Fenced);
        }
        let skip = receipt
            .accepted_seq
            .checked_sub(state.sealed.accepted_seq)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or(Error::Invalid)?;
        if skip > state.replay.len() {
            return Err(Error::Invalid);
        }
        if skip == 0 {
            return Ok(self);
        }
        state.replay.drain(..skip);
        let encoder = ResponseEncoder::import_portable(&state.encoder)?;
        Self::capture(state.factory, receipt, state.stream, &encoder, state.replay)
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, Error> {
        Ok(bounded_json(self)?.into_bytes())
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        // Keep deserialization private so callers cannot bypass the wire
        // length check with a generic reader or a length-prefixed codec.
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Envelope {
            state: String,
            digest: [u8; 32],
        }
        if bytes.len() > MAX_OUTPUT_BYTES {
            return Err(Error::TooLarge);
        }
        let Envelope { state, digest } =
            serde_json::from_slice(bytes).map_err(|_| Error::Invalid)?;
        let saved = Self {
            state,
            digest,
            local_seal: None,
        };
        saved.verify()?;
        Ok(saved)
    }

    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }

    fn verify(&self) -> Result<(), Error> {
        if self.state.len() > MAX_OUTPUT_BYTES {
            return Err(Error::TooLarge);
        }
        if blake3::hash(self.state.as_bytes()).as_bytes() != &self.digest {
            return Err(Error::Invalid);
        }
        Ok(())
    }

    fn decode(&self) -> Result<State, Error> {
        self.verify()?;
        keel_render::check_checkpoint_json(&self.state, MAX_OUTPUT_BYTES)?;
        let state: State = serde_json::from_str(&self.state).map_err(|_| Error::Invalid)?;
        if state.codec != "keel.output" || state.version != VERSION {
            return Err(Error::Incompatible);
        }
        keel_render::check_checkpoint_encoding(&state, &self.state)?;
        Ok(state)
    }

    pub fn restore(self, factory: [u8; 32]) -> Result<RestoredOutput, Error> {
        let state = self.decode()?;
        if state.factory != factory {
            return Err(Error::Incompatible);
        }
        let encoder = ResponseEncoder::import_portable(&state.encoder)?;
        validate(state.sealed, &state.stream, &encoder, &state.replay)?;
        Ok(RestoredOutput {
            sealed: state.sealed,
            stream: state.stream,
            encoder,
            replay: state.replay,
        })
    }
}

fn validate(
    sealed: WriterSealed,
    stream: &StreamCheckpoint,
    encoder: &ResponseEncoder,
    replay: &[ResponseFrame],
) -> Result<(), Error> {
    if sealed.terminal_accepted || encoder.is_finished() {
        return Err(Error::Terminal);
    }
    if stream.has_pending_retry() {
        return Err(Error::Busy);
    }
    if stream.request_id() != sealed.req_id
        || encoder.request_id() != sealed.req_id
        || (!encoder.is_stream() && encoder.last_encoded_seq() != 0)
        || sealed.accepted_seq.checked_add(replay.len() as u64) != Some(encoder.last_encoded_seq())
        || replay
            .windows(2)
            .any(|pair| pair[0].generated_tokens > pair[1].generated_tokens)
        || replay
            .last()
            .is_some_and(|frame| frame.generated_tokens != encoder.generated_tokens())
        || replay.iter().enumerate().any(|(i, f)| {
            f.seq != sealed.accepted_seq + i as u64 + 1
                || f.is_final
                || f.failed
                || f.head.is_some() != (f.seq == 1)
                || f.head.is_some_and(|h| {
                    !h.is_stream || h.status != 200 || h.content_type != crate::CONTENT_TYPE_SSE
                })
        })
    {
        return Err(Error::Invalid);
    }
    Ok(())
}
