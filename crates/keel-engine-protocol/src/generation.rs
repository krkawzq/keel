//! Typed `GenerationSpec` and transferable `Continuation` cut definitions.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::protocol::{AttemptId, BufferSlice, SnapshotRef};

/// Typed generation parameters carried identically in `RequestStart` and `SlotOp::Acquire`.
///
/// Wire fixed header (48 bytes LE):
/// `prompt_len:u64, seed:u64, max_new_tokens:u32, temperature:f32, top_p:f32, top_k:i32,
///  eos_count:u32, stop_count:u32, ext_bytes:u32, reserved:u32`
/// followed by `u32` EOS IDs, `u32` stop IDs, zero padding to 8 bytes, and 8B-aligned extension records.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerationSpec {
    pub prompt_len: u64,
    pub seed: u64,
    /// Original total output token budget (never mutated on resume/handoff).
    pub max_new_tokens: u32,
    /// Zero means greedy decoding.
    pub temperature: f32,
    pub top_p: f32,
    /// `-1` disables top-k filtering; positive values keep the top-k candidates.
    pub top_k: i32,
    #[serde(default)]
    pub eos_token_ids: Vec<u32>,
    #[serde(default)]
    pub stop_token_ids: Vec<u32>,
    /// 8-byte aligned unified extension envelope container (`std.penalties`, `std.min_p`,
    /// `std.token_filter`, `std.constraint`, `std.control_gate`, `std.scores`, vendor records).
    #[serde(default)]
    pub ext: Vec<u8>,
}

impl GenerationSpec {
    pub fn greedy(prompt_len: u64, max_new_tokens: u32) -> Self {
        Self {
            prompt_len,
            seed: 0,
            max_new_tokens,
            temperature: 0.0,
            top_p: 1.0,
            top_k: -1,
            eos_token_ids: Vec::new(),
            stop_token_ids: Vec::new(),
            ext: Vec::new(),
        }
    }

    pub fn validate(&self, vocab_size: Option<u32>) -> Result<(), &'static str> {
        if self.prompt_len == 0 {
            return Err("GenerationSpec prompt_len must be positive");
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err("GenerationSpec temperature must be finite and >= 0.0");
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err("GenerationSpec top_p must be finite in (0.0, 1.0]");
        }
        if self.top_k < -1 || self.top_k == 0 {
            return Err("GenerationSpec top_k must be -1 or positive");
        }
        if !self.ext.len().is_multiple_of(8) {
            return Err("GenerationSpec ext must be 8-byte aligned");
        }
        let mut eos_seen = HashSet::with_capacity(self.eos_token_ids.len());
        for &tok in &self.eos_token_ids {
            if vocab_size.is_some_and(|v| tok >= v) {
                return Err("GenerationSpec eos_token_id exceeds vocab_size");
            }
            if !eos_seen.insert(tok) {
                return Err("GenerationSpec duplicate eos_token_id");
            }
        }
        let mut stop_seen = HashSet::with_capacity(self.stop_token_ids.len());
        for &tok in &self.stop_token_ids {
            if vocab_size.is_some_and(|v| tok >= v) {
                return Err("GenerationSpec stop_token_id exceeds vocab_size");
            }
            if !stop_seen.insert(tok) {
                return Err("GenerationSpec duplicate stop_token_id");
            }
        }
        Ok(())
    }
}

/// Retained token history storage in a transferable `Continuation`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RetainedHistory {
    Inline(Vec<u32>),
    Slice(BufferSlice),
}

impl Default for RetainedHistory {
    fn default() -> Self {
        Self::Inline(Vec::new())
    }
}

/// Portable, layout-independent state at an execution cut (`P`, `g`, `C`, `R`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Continuation {
    pub attempt: AttemptId,
    /// Prompt length `P`.
    pub prompt_len: u64,
    /// Number of retained generated tokens `g` (including any pending next input).
    pub generated_g: u32,
    /// Next KV write position `C`.
    pub cursor_c: u64,
    /// End of the protected shared prefix `R` (half-open `[0, R)`).
    pub protected_r: u64,
    /// Original generation output budget.
    pub original_budget: u32,
    /// Optional pending token (first P sample or last retained generated token).
    pub pending_token: Option<u32>,
    /// Optional logprob of the pending token.
    pub pending_logprob: Option<f32>,
    /// Effective sampling seed.
    pub seed: u64,
    /// RNG algorithm identifier (e.g. `"philox4x32_10"` or `"chacha20"`).
    pub rng_algo: String,
    /// Opaque RNG draw state / counter at the cut.
    pub rng_state: u64,
    /// SHA-256 digest of the canonical generation policy.
    pub policy_digest: [u8; 32],
    /// Whether model lookback state includes the pending input token (never inferred from padding).
    pub lookback_includes_pending: bool,
    /// Complete snapshot references for all mandatory state kinds at the cut.
    pub snapshots: Vec<SnapshotRef>,
    /// Retained token history containing the pending token at most once.
    pub history: RetainedHistory,
    /// 8-byte aligned required model/standard extension records.
    pub ext: Vec<u8>,
}

impl Continuation {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.prompt_len == 0 {
            return Err("Continuation prompt_len must be positive");
        }
        if self.generated_g > self.original_budget {
            return Err("Continuation generated_g exceeds original_budget");
        }
        if self.pending_logprob.is_some() && self.pending_token.is_none() {
            return Err("Continuation pending_logprob requires pending_token");
        }
        if let Some(lp) = self.pending_logprob
            && !lp.is_finite()
        {
            return Err("Continuation pending_logprob must be finite");
        }
        if self.generated_g > 0 {
            if self.pending_token.is_none() {
                return Err("Continuation with g > 0 requires pending_token");
            }
            let expected_c = self
                .prompt_len
                .checked_add(u64::from(self.generated_g - 1))
                .ok_or("Continuation cursor overflow")?;
            if self.cursor_c != expected_c {
                return Err("Continuation cursor_c must equal P + g - 1 when g > 0");
            }
            if let RetainedHistory::Inline(ref toks) = self.history
                && !toks.is_empty()
                && toks.len() != self.generated_g as usize
            {
                return Err("Continuation inline history length must match generated_g");
            }
        } else if self.cursor_c > self.prompt_len {
            return Err("Continuation cursor_c exceeds prompt_len when g == 0");
        }
        if !self.ext.len().is_multiple_of(8) {
            return Err("Continuation ext must be 8-byte aligned");
        }
        for snap in &self.snapshots {
            snap.validate()?;
        }
        Ok(())
    }
}

/// Negotiated installation of a program published by preprocessing.
pub const COMPILED_CONSTRAINT: &str = "compiled_v1";
pub const MAX_PROGRAM_REFERENCE: usize = 16 * 1024;
pub const MAX_LOCAL_LOCATOR: usize = 4 + 32 + 107;
const PROGRAM_HEADER: &[u8] = b"\xffKCP1";

/// Portable job values. Dense extension IDs belong only to the receiving session.
#[derive(Default, Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerationOptions {
    pub min_p: Option<crate::StdMinP>,
    pub filter: Option<crate::StdTokenFilter>,
    pub constraint: Option<crate::StdConstraint>,
    /// Opaque reference to immutable program bytes, never a local file path.
    pub compiled: Option<Vec<u8>>,
    pub control_gate: Option<crate::StdControlGate>,
    pub vendor: Vec<(String, String, String, Vec<u8>)>,
}

impl GenerationOptions {
    /// The first byte of a plain record can only be a postcard Option tag.
    pub fn is_program_envelope(bytes: &[u8]) -> bool {
        bytes.first() == Some(&PROGRAM_HEADER[0])
    }

    fn validate(&self) -> Result<(), &'static str> {
        if let Some(reference) = &self.compiled {
            if reference.is_empty() || reference.len() > MAX_PROGRAM_REFERENCE {
                return Err("invalid constraint program reference");
            }
            let c = self
                .constraint
                .as_ref()
                .ok_or("program without constraint")?;
            if crate::ext::StdConstraintRef::from(c).encoded_len() > 512 * 1024 - MAX_LOCAL_LOCATOR
            {
                return Err("constraint too large for program locator and replay");
            }
        }
        if let Some(min_p) = self.min_p {
            min_p.validate()?;
        }
        if let Some(filter) = &self.filter {
            filter.validate()?;
        }
        if let Some(c) = &self.constraint {
            c.validate()?;
        }
        if let Some(gate) = &self.control_gate {
            gate.validate()?;
        }
        Ok(())
    }

    /// Resolve token ranges and capability names once per portable payload.
    pub fn requirements(&self) -> GenerationRequirements {
        GenerationRequirements {
            min_p: self.min_p.is_some(),
            filter: self.filter.as_ref().map(|filter| {
                (
                    filter.banned_ids.len(),
                    filter
                        .banned_ids
                        .iter()
                        .chain(filter.logit_biases.iter().map(|x| &x.0))
                        .copied()
                        .max(),
                )
            }),
            compiled: self.compiled.is_some(),
            constraint: self.constraint.as_ref().map(|c| c.format.capability()),
            fallback: self
                .constraint
                .as_ref()
                .and_then(|c| c.fallback.as_ref())
                .map(|fb| fb.format.capability()),
            tokens: self.token_limits(),
            control_gate: self.control_gate.is_some(),
            vendor: !self.vendor.is_empty(),
        }
    }

    fn token_limits(&self) -> TokenLimits {
        TokenLimits {
            constraint: self.constraint.as_ref().and_then(|c| {
                c.trigger_token_ids
                    .iter()
                    .chain(&c.bound_token_id)
                    .copied()
                    .max()
            }),
            gate: self
                .control_gate
                .as_ref()
                .and_then(|gate| gate.token_ids.iter().copied().max()),
        }
    }

    /// Apply the same endpoint checks on placement and on each local submission.
    pub fn check_capabilities(
        &self,
        caps: &crate::GenerationCapabilities,
        vocab_size: u32,
    ) -> Result<(), &'static str> {
        self.requirements().check_capabilities(caps, vocab_size)
    }

    /// Bind portable controls to the selected session's required generation records.
    pub fn write_constraints(
        &self,
        writer: &mut crate::ExtWriter,
        registry: &crate::ExtensionRegistry,
        vocab_size: u32,
    ) -> Result<(), String> {
        self.token_limits().check(vocab_size)?;
        let mut push = |name: &str, payload: &[u8]| {
            let id = registry
                .lookup(
                    "std",
                    name,
                    crate::ExtensionScope::Generation,
                    crate::ExtensionDirection::NodeToEngine,
                )
                .ok_or_else(|| format!("missing std.{name}"))?;
            writer.push(id, true, payload).map_err(|e| e.to_string())?;
            Ok::<(), String>(())
        };
        if let Some(c) = &self.constraint {
            push("constraint", &c.encode()?)?;
        }
        if let Some(gate) = &self.control_gate {
            push("control_gate", &gate.encode()?)?;
        }
        Ok(())
    }

    pub fn encode(&self) -> Result<Vec<u8>, String> {
        if self == &Self::default() {
            return Ok(vec![]);
        }
        self.validate()?;
        // A plain payload starts with the Option tag of min_p (0 or 1).
        // A versioned envelope prevents a legacy reader from dropping a required program.
        let plain = (
            &self.min_p,
            &self.filter,
            &self.constraint,
            &self.control_gate,
            &self.vendor,
        );
        let mut out = Vec::new();
        if let Some(reference) = &self.compiled {
            out.extend_from_slice(PROGRAM_HEADER);
            out.extend_from_slice(&(reference.len() as u16).to_le_bytes());
            out.extend_from_slice(reference);
        }
        postcard::to_io(&plain, &mut out).map_err(|e| e.to_string())?;
        Ok(out)
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.is_empty() {
            return Ok(Self::default());
        }
        let (compiled, bytes) = if let Some(body) = bytes.strip_prefix(PROGRAM_HEADER) {
            let (len, rest) = body
                .split_first_chunk::<2>()
                .ok_or("short program header")?;
            let len = u16::from_le_bytes(*len) as usize;
            if len == 0 || len > MAX_PROGRAM_REFERENCE || len >= rest.len() {
                return Err("invalid program length".into());
            }
            (Some(rest[..len].to_vec()), &rest[len..])
        } else {
            (None, bytes)
        };
        let ((min_p, filter, constraint, control_gate, vendor), tail) =
            postcard::take_from_bytes(bytes).map_err(|e| e.to_string())?;
        let value = Self {
            min_p,
            filter,
            constraint,
            compiled,
            control_gate,
            vendor,
        };
        if !tail.is_empty() {
            return Err("trailing generation bytes".into());
        }
        value.validate()?;
        Ok(value)
    }
}

#[derive(Debug, Clone)]
struct TokenLimits {
    constraint: Option<u32>,
    gate: Option<u32>,
}

impl TokenLimits {
    fn check(&self, vocab_size: u32) -> Result<(), &'static str> {
        if self.constraint.is_some_and(|id| id >= vocab_size) {
            return Err("std.constraint token exceeds vocab_size");
        }
        if self.gate.is_some_and(|id| id >= vocab_size) {
            return Err("std.control_gate token exceeds vocab_size");
        }
        Ok(())
    }
}

/// Endpoint requirements independent of the size of the token lists and grammar.
#[derive(Debug, Clone)]
pub struct GenerationRequirements {
    min_p: bool,
    compiled: bool,
    filter: Option<(usize, Option<u32>)>,
    constraint: Option<std::borrow::Cow<'static, str>>,
    fallback: Option<std::borrow::Cow<'static, str>>,
    tokens: TokenLimits,
    control_gate: bool,
    pub vendor: bool,
}

impl GenerationRequirements {
    pub fn has_constraint(&self) -> bool {
        self.constraint.is_some()
    }

    pub fn has_compiled_constraint(&self) -> bool {
        self.compiled
    }

    pub fn requires_registration(&self) -> bool {
        self.constraint.is_some() || self.control_gate
    }

    pub fn check_capabilities(
        &self,
        caps: &crate::GenerationCapabilities,
        vocab_size: u32,
    ) -> Result<(), &'static str> {
        if self.min_p && !caps.supports_min_p {
            return Err("unsupported min_p");
        }
        if let Some((banned, max_id)) = self.filter
            && (!caps.supports_token_filter
                || banned >= vocab_size as usize
                || max_id.is_some_and(|id| id >= vocab_size))
        {
            return Err("unsupported token filter");
        }
        let unsupported = |format: &str| !caps.supports_constraints.iter().any(|f| f == format);
        if self.compiled && unsupported(COMPILED_CONSTRAINT) {
            return Err("unsupported compiled constraint");
        }
        if self.constraint.as_deref().is_some_and(unsupported) {
            return Err("unsupported constraint");
        }
        if self.fallback.as_deref().is_some_and(unsupported) {
            return Err("unsupported fallback constraint");
        }
        if self.control_gate && !caps.supports_control_gate {
            return Err("unsupported control_gate");
        }
        self.tokens.check(vocab_size)
    }
}
