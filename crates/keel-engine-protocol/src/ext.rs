//! Standard `std.*` extension payload codecs carried inside the unified extension envelope.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::protocol::{
    ArtifactSpan, ExtensionCardinality, ExtensionDescriptor, ExtensionDirection, ExtensionScope,
    KindId, ScoreEntry, SlotRef, WriteReceipt,
};
use crate::schema_constants::*;

/// Optional cold controls outside the core layout. Bind exact descriptors, including
/// mutability, so an older peer cannot silently reinterpret a slot mutation as a probe.
pub fn elastic_descriptors() -> Vec<ExtensionDescriptor> {
    [
        "resume_manifest",
        "cut_receipt",
        "profile_activation",
        "slot_freeze",
        "slot_activate",
        "slot_thaw",
        "kv_extent_unmap",
        "kv_extent_map",
        "cut_receipt_fd",
        "resume_manifest_fd",
    ]
    .into_iter()
    .map(|name| ExtensionDescriptor {
        namespace: "std".into(),
        name: name.into(),
        schema_digest: crate::sha256_hex(format!("std.{name}:elastic-json-v1").as_bytes()),
        scope: ExtensionScope::Control,
        direction: ExtensionDirection::Bidirectional,
        cardinality: ExtensionCardinality::Singleton,
        required: true,
        max_bytes: crate::elastic::CONTROL_LIMIT as u32,
        control_mutating: !matches!(name, "cut_receipt" | "cut_receipt_fd"),
        control_fd_arity: (
            u16::from(matches!(name, "kv_extent_map" | "resume_manifest_fd")),
            u16::from(name == "cut_receipt_fd"),
        ),
    })
    .collect()
}

/// Step capability for Verify members carrying an anchor and K proposals
/// in the explicit token slice. No additional extension payload is sent.
pub fn host_verify_descriptor() -> ExtensionDescriptor {
    ExtensionDescriptor {
        namespace: "vendor.keel".into(),
        name: "host_verify".into(),
        schema_digest: crate::sha256_hex(b"vendor.keel.host_verify:anchor-and-proposals:v1"),
        scope: ExtensionScope::Step,
        direction: ExtensionDirection::NodeToEngine,
        cardinality: ExtensionCardinality::Singleton,
        required: true,
        max_bytes: 0,
        control_mutating: false,
        control_fd_arity: (0, 0),
    }
}

/// Returns the canonical `ExtensionDescriptor` list for all `std.*` extensions defined in `core_v1.json`.
pub fn std_extension_descriptors() -> Vec<ExtensionDescriptor> {
    STD_EXTENSIONS
        .iter()
        .map(|d| ExtensionDescriptor {
            namespace: d.namespace.to_owned(),
            name: d.name.to_owned(),
            schema_digest: d.digest.to_owned(),
            scope: match d.scope {
                "generation" => ExtensionScope::Generation,
                "restore" => ExtensionScope::Restore,
                "operation" => ExtensionScope::Operation,
                "step" => ExtensionScope::Step,
                "member" => ExtensionScope::Member,
                "result" => ExtensionScope::Result,
                "aux" => ExtensionScope::Aux,
                "control" => ExtensionScope::Control,
                other => panic!("unknown std extension scope {other}"),
            },
            direction: match d.direction {
                "node_to_engine" => ExtensionDirection::NodeToEngine,
                "engine_to_node" => ExtensionDirection::EngineToNode,
                "bidirectional" => ExtensionDirection::Bidirectional,
                other => panic!("unknown std extension direction {other}"),
            },
            cardinality: match d.cardinality {
                "singleton" => ExtensionCardinality::Singleton,
                "repeated" => ExtensionCardinality::Repeated,
                other => panic!("unknown std extension cardinality {other}"),
            },
            required: d.required,
            max_bytes: d.max_bytes,
            control_mutating: false,
            control_fd_arity: (0, 0),
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 1. std.penalties (16 bytes)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PenaltyHistoryScope {
    OutputOnly,
    PromptAndOutput,
}

impl PenaltyHistoryScope {
    pub fn to_wire(self) -> u8 {
        match self {
            Self::OutputOnly => penalty_history_scope_wire::OUTPUT_ONLY,
            Self::PromptAndOutput => penalty_history_scope_wire::PROMPT_AND_OUTPUT,
        }
    }

    pub fn from_wire(v: u8) -> Option<Self> {
        match v {
            penalty_history_scope_wire::OUTPUT_ONLY => Some(Self::OutputOnly),
            penalty_history_scope_wire::PROMPT_AND_OUTPUT => Some(Self::PromptAndOutput),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StdPenalties {
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub history_scope: PenaltyHistoryScope,
}

impl StdPenalties {
    pub fn validate(&self) -> Result<(), &'static str> {
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err("std.penalties repetition_penalty must be finite and > 0");
        }
        if !self.presence_penalty.is_finite() || !self.frequency_penalty.is_finite() {
            return Err("std.penalties presence/frequency penalties must be finite");
        }
        Ok(())
    }

    pub fn encode(&self) -> Result<[u8; 16], &'static str> {
        self.validate()?;
        let mut out = [0u8; 16];
        out[0..4].copy_from_slice(&self.repetition_penalty.to_le_bytes());
        out[4..8].copy_from_slice(&self.presence_penalty.to_le_bytes());
        out[8..12].copy_from_slice(&self.frequency_penalty.to_le_bytes());
        out[12] = self.history_scope.to_wire();
        Ok(out)
    }

    pub fn decode(buf: &[u8]) -> Result<Self, &'static str> {
        if buf.len() != wire_sizes::KEEL_STD_PENALTIES {
            return Err("std.penalties invalid byte length");
        }
        if buf[13..16] != [0, 0, 0] {
            return Err("std.penalties non-zero reserved bytes");
        }
        let history_scope =
            PenaltyHistoryScope::from_wire(buf[12]).ok_or("std.penalties invalid history_scope")?;
        let val = Self {
            repetition_penalty: f32::from_le_bytes(buf[0..4].try_into().unwrap()),
            presence_penalty: f32::from_le_bytes(buf[4..8].try_into().unwrap()),
            frequency_penalty: f32::from_le_bytes(buf[8..12].try_into().unwrap()),
            history_scope,
        };
        val.validate()?;
        Ok(val)
    }
}

// ---------------------------------------------------------------------------
// 2. std.min_p (8 bytes)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StdMinP {
    pub min_p: f32,
}

impl StdMinP {
    pub fn validate(&self) -> Result<(), &'static str> {
        if !self.min_p.is_finite() || !(0.0..=1.0).contains(&self.min_p) {
            return Err("std.min_p must be finite in [0.0, 1.0]");
        }
        Ok(())
    }

    pub fn encode(&self) -> Result<[u8; 8], &'static str> {
        self.validate()?;
        let mut out = [0u8; 8];
        out[0..4].copy_from_slice(&self.min_p.to_le_bytes());
        Ok(out)
    }

    pub fn decode(buf: &[u8]) -> Result<Self, &'static str> {
        if buf.len() != wire_sizes::KEEL_STD_MIN_P {
            return Err("std.min_p invalid byte length");
        }
        if buf[4..8] != [0, 0, 0, 0] {
            return Err("std.min_p non-zero reserved bytes");
        }
        let val = Self {
            min_p: f32::from_le_bytes(buf[0..4].try_into().unwrap()),
        };
        val.validate()?;
        Ok(val)
    }
}

// ---------------------------------------------------------------------------
// 3. std.token_filter
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StdTokenFilter {
    pub banned_ids: Vec<u32>,
    pub logit_biases: Vec<(u32, f32)>,
}

impl StdTokenFilter {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.banned_ids.len().div_ceil(2) + self.logit_biases.len() > (65_536 - 8) / 8 {
            return Err("std.token_filter exceeds size limit");
        }
        let mut banned_seen = HashSet::with_capacity(self.banned_ids.len());
        for &id in &self.banned_ids {
            if !banned_seen.insert(id) {
                return Err("std.token_filter duplicate banned token id");
            }
        }
        let mut bias_seen = HashSet::with_capacity(self.logit_biases.len());
        for &(id, bias) in &self.logit_biases {
            if !bias.is_finite() {
                return Err("std.token_filter bias must be finite");
            }
            if !bias_seen.insert(id) {
                return Err("std.token_filter duplicate bias token id");
            }
            if banned_seen.contains(&id) {
                return Err("std.token_filter token cannot be both banned and biased");
            }
        }
        Ok(())
    }

    pub fn encode(&self) -> Result<Vec<u8>, &'static str> {
        self.validate()?;
        let banned_count = u32::try_from(self.banned_ids.len()).map_err(|_| "too many banned")?;
        let bias_count = u32::try_from(self.logit_biases.len()).map_err(|_| "too many biases")?;
        let pad = if self.banned_ids.len() % 2 == 1 { 4 } else { 0 };
        let mut out =
            Vec::with_capacity(8 + self.banned_ids.len() * 4 + pad + self.logit_biases.len() * 8);
        out.extend_from_slice(&banned_count.to_le_bytes());
        out.extend_from_slice(&bias_count.to_le_bytes());
        for &id in &self.banned_ids {
            out.extend_from_slice(&id.to_le_bytes());
        }
        out.extend_from_slice(&[0u8; 4][..pad]);
        for &(id, bias) in &self.logit_biases {
            out.extend_from_slice(&id.to_le_bytes());
            out.extend_from_slice(&bias.to_le_bytes());
        }
        Ok(out)
    }

    pub fn decode(buf: &[u8]) -> Result<Self, &'static str> {
        if buf.len() < wire_sizes::KEEL_STD_TOKEN_FILTER_HDR {
            return Err("std.token_filter truncated header");
        }
        let banned_count = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
        let bias_count = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
        let pad = if banned_count % 2 == 1 { 4 } else { 0 };
        let banned_bytes = banned_count
            .checked_mul(4)
            .ok_or("std.token_filter overflow")?;
        let bias_bytes = bias_count
            .checked_mul(8)
            .ok_or("std.token_filter overflow")?;
        let expected = 8usize
            .checked_add(banned_bytes)
            .and_then(|v| v.checked_add(pad))
            .and_then(|v| v.checked_add(bias_bytes))
            .ok_or("std.token_filter overflow")?;
        if buf.len() != expected {
            return Err("std.token_filter byte length mismatch");
        }
        let mut off = 8;
        let mut banned_ids = Vec::with_capacity(banned_count);
        for _ in 0..banned_count {
            banned_ids.push(u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()));
            off += 4;
        }
        if pad != 0 && buf[off..off + pad] != [0, 0, 0, 0] {
            return Err("std.token_filter non-zero alignment padding");
        }
        off += pad;
        let mut logit_biases = Vec::with_capacity(bias_count);
        for _ in 0..bias_count {
            let id = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
            let bias = f32::from_le_bytes(buf[off + 4..off + 8].try_into().unwrap());
            logit_biases.push((id, bias));
            off += 8;
        }
        let val = Self {
            banned_ids,
            logit_biases,
        };
        val.validate()?;
        Ok(val)
    }
}

// ---------------------------------------------------------------------------
// 4. std.constraint
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConstraintFormat {
    JsonObject,
    JsonSchema,
    Regex,
    Grammar,
    StructuralTag,
    Custom {
        format_id: u32,
        schema_digest: [u8; 32],
        max_bytes: u32,
    },
}

impl ConstraintFormat {
    pub fn capability(self) -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Borrowed(match self {
            Self::JsonObject => "json_object",
            Self::JsonSchema => "json_schema",
            Self::Regex => "regex",
            Self::Grammar => "grammar",
            Self::StructuralTag => "structural_tag",
            Self::Custom {
                format_id,
                schema_digest,
                max_bytes,
            } => {
                return std::borrow::Cow::Owned(format!(
                    "custom:{format_id}:{}:{max_bytes}",
                    crate::sha256::hex_encode(&schema_digest)
                ));
            }
        })
    }

    fn validate_payload(self, payload: &str) -> Result<(), &'static str> {
        if payload.is_empty() != (self == Self::JsonObject) {
            return Err("std.constraint invalid payload length");
        }
        Ok(())
    }

    pub fn to_wire(self) -> u8 {
        match self {
            Self::JsonObject => constraint_format_wire::JSON_OBJECT,
            Self::JsonSchema => constraint_format_wire::JSON_SCHEMA,
            Self::Regex => constraint_format_wire::REGEX,
            Self::Grammar => constraint_format_wire::GRAMMAR,
            Self::StructuralTag => constraint_format_wire::STRUCTURAL_TAG,
            Self::Custom { .. } => constraint_format_wire::CUSTOM,
        }
    }

    pub fn from_wire(v: u8) -> Option<Self> {
        match v {
            constraint_format_wire::JSON_OBJECT => Some(Self::JsonObject),
            constraint_format_wire::JSON_SCHEMA => Some(Self::JsonSchema),
            constraint_format_wire::REGEX => Some(Self::Regex),
            constraint_format_wire::GRAMMAR => Some(Self::Grammar),
            constraint_format_wire::STRUCTURAL_TAG => Some(Self::StructuralTag),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConstraintActivation {
    Immediate,
    AfterReasoning,
    Triggered,
}

impl ConstraintActivation {
    pub fn to_wire(self) -> u8 {
        match self {
            Self::Immediate => constraint_activation_wire::IMMEDIATE,
            Self::AfterReasoning => constraint_activation_wire::AFTER_REASONING,
            Self::Triggered => constraint_activation_wire::TRIGGERED,
        }
    }

    pub fn from_wire(v: u8) -> Option<Self> {
        match v {
            constraint_activation_wire::IMMEDIATE => Some(Self::Immediate),
            constraint_activation_wire::AFTER_REASONING => Some(Self::AfterReasoning),
            constraint_activation_wire::TRIGGERED => Some(Self::Triggered),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StdConstraint {
    pub format: ConstraintFormat,
    pub activation: ConstraintActivation,
    pub payload: String,
    #[serde(default)]
    pub trigger_token_ids: Vec<u32>,
    #[serde(default)]
    pub bound_token_id: Option<u32>,
    #[serde(default)]
    pub fallback: Option<Box<ConstraintFallback>>,
    #[serde(default)]
    pub digest: [u8; 16],
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConstraintFallback {
    pub format: ConstraintFormat,
    pub payload: String,
}

/// Borrowed view of the standard constraint, in the same field order as
/// StdConstraint for portable Postcard jobs. The fallback tuple has the
/// same two fields as ConstraintFallback.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct StdConstraintRef<'a> {
    pub format: ConstraintFormat,
    pub activation: ConstraintActivation,
    pub payload: &'a str,
    pub trigger_token_ids: &'a [u32],
    pub bound_token_id: Option<u32>,
    pub fallback: Option<(ConstraintFormat, &'a str)>,
    pub digest: [u8; 16],
}

impl<'a> From<&'a StdConstraint> for StdConstraintRef<'a> {
    fn from(c: &'a StdConstraint) -> Self {
        Self {
            format: c.format,
            activation: c.activation,
            payload: &c.payload,
            trigger_token_ids: &c.trigger_token_ids,
            bound_token_id: c.bound_token_id,
            fallback: c.fallback.as_ref().map(|f| (f.format, f.payload.as_str())),
            digest: c.digest,
        }
    }
}

impl StdConstraintRef<'_> {
    const MAX_BYTES: usize = 524_288;

    pub fn validate(&self) -> Result<(), &'static str> {
        let triggered = self.activation == ConstraintActivation::Triggered;
        if self.trigger_token_ids.len() > 16 || triggered == self.trigger_token_ids.is_empty() {
            return Err("std.constraint invalid trigger count for activation");
        }
        if self.bound_token_id == Some(u32::MAX) || (!triggered && self.bound_token_id.is_some()) {
            return Err("std.constraint invalid bound token");
        }
        if self.encoded_len() > Self::MAX_BYTES {
            return Err("std.constraint exceeds size limit");
        }
        self.format.validate_payload(self.payload)?;
        if let ConstraintFormat::Custom {
            format_id,
            max_bytes,
            schema_digest,
        } = self.format
            && (format_id == 0
                || schema_digest == [0; 32]
                || max_bytes as usize > Self::MAX_BYTES
                || self.payload.len() > max_bytes as usize)
        {
            return Err("invalid custom constraint descriptor or size");
        }
        if let Some((format, payload)) = self.fallback {
            if matches!(format, ConstraintFormat::Custom { .. }) {
                return Err("fallback requires a standard constraint format");
            }
            format.validate_payload(payload)?;
        }
        Ok(())
    }

    fn payload_len(&self) -> usize {
        self.payload.len()
            + if matches!(self.format, ConstraintFormat::Custom { .. }) {
                wire_sizes::KEEL_CUSTOM_CONSTRAINT
            } else {
                0
            }
    }

    pub fn encoded_len(&self) -> usize {
        wire_sizes::KEEL_STD_CONSTRAINT_HDR
            + 4 * self.trigger_token_ids.len()
            + self.payload_len()
            + self.fallback.map_or(0, |(_, payload)| payload.len())
    }

    /// Append a complete IPC record. A validation failure leaves the destination unchanged.
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), &'static str> {
        self.validate()?;
        out.reserve(self.encoded_len());
        let fallback_payload = self.fallback.map_or("", |(_, payload)| payload);
        out.extend_from_slice(&[
            self.format.to_wire(),
            self.activation.to_wire(),
            self.fallback.map_or(0, |(format, _)| format.to_wire()),
            self.trigger_token_ids.len() as u8,
        ]);
        out.extend_from_slice(&self.bound_token_id.unwrap_or(u32::MAX).to_le_bytes());
        out.extend_from_slice(&(self.payload_len() as u32).to_le_bytes());
        out.extend_from_slice(&(fallback_payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.digest);
        for id in self.trigger_token_ids {
            out.extend_from_slice(&id.to_le_bytes());
        }
        if let ConstraintFormat::Custom {
            format_id,
            max_bytes,
            schema_digest,
        } = self.format
        {
            out.extend_from_slice(&format_id.to_le_bytes());
            out.extend_from_slice(&max_bytes.to_le_bytes());
            out.extend_from_slice(&schema_digest);
        }
        out.extend_from_slice(self.payload.as_bytes());
        out.extend_from_slice(fallback_payload.as_bytes());
        Ok(())
    }
}

impl crate::generation::GenerationOptions {
    /// Encode a portable job using the supplied constraint in place of the owned field.
    pub fn encode_with_constraint(
        &self,
        constraint: StdConstraintRef<'_>,
    ) -> Result<Vec<u8>, String> {
        let Self {
            min_p,
            filter,
            constraint: _,
            compiled,
            control_gate,
            vendor,
        } = self;
        if compiled.is_some() {
            return Err("cannot override a compiled declaration".into());
        }
        if let Some(value) = min_p {
            value.validate()?;
        }
        if let Some(value) = filter {
            value.validate()?;
        }
        constraint.validate()?;
        if let Some(value) = control_gate {
            value.validate()?;
        }
        // Postcard encodes struct fields in declaration order without names.
        let fields = (min_p, filter, Some(constraint), control_gate, vendor);
        // The size pass counts borrowed strings by length. Reserve the trailing
        // gate and vendor records too so they cannot relocate a large grammar.
        let len = postcard::experimental::serialized_size(&fields).map_err(|e| e.to_string())?;
        let mut out = Vec::with_capacity(len);
        postcard::to_io(&fields, &mut out).map_err(|e| e.to_string())?;
        Ok(out)
    }
}

impl StdConstraint {
    pub fn validate(&self) -> Result<(), &'static str> {
        StdConstraintRef::from(self).validate()
    }

    pub fn encode(&self) -> Result<Vec<u8>, &'static str> {
        let mut out = Vec::new();
        StdConstraintRef::from(self).encode_into(&mut out)?;
        Ok(out)
    }

    pub fn decode(buf: &[u8]) -> Result<Self, &'static str> {
        let hdr = wire_sizes::KEEL_STD_CONSTRAINT_HDR;
        if !(hdr..=StdConstraintRef::MAX_BYTES).contains(&buf.len()) {
            return Err("std.constraint invalid record size");
        }
        let activation =
            ConstraintActivation::from_wire(buf[1]).ok_or("std.constraint invalid activation")?;
        let fallback_format = match buf[2] {
            0 => None,
            value => Some(
                ConstraintFormat::from_wire(value)
                    .ok_or("std.constraint invalid fallback format")?,
            ),
        };
        let bound = u32::from_le_bytes(buf[4..8].try_into().unwrap());
        let plen = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
        let flen = u32::from_le_bytes(buf[12..16].try_into().unwrap()) as usize;
        let start = hdr + 4 * usize::from(buf[3]);
        if start.checked_add(plen).and_then(|n| n.checked_add(flen)) != Some(buf.len())
            || (fallback_format.is_none() && flen != 0)
        {
            return Err("std.constraint byte length mismatch");
        }
        let utf8 = |bytes: &[u8]| {
            std::str::from_utf8(bytes)
                .map(str::to_owned)
                .map_err(|_| "std.constraint invalid UTF-8 payload")
        };
        let (format, payload_start) = if buf[0] == constraint_format_wire::CUSTOM {
            if plen < wire_sizes::KEEL_CUSTOM_CONSTRAINT {
                return Err("truncated custom descriptor");
            }
            let descriptor = &buf[start..start + wire_sizes::KEEL_CUSTOM_CONSTRAINT];
            (
                ConstraintFormat::Custom {
                    format_id: u32::from_le_bytes(descriptor[..4].try_into().unwrap()),
                    max_bytes: u32::from_le_bytes(descriptor[4..8].try_into().unwrap()),
                    schema_digest: descriptor[8..].try_into().unwrap(),
                },
                start + descriptor.len(),
            )
        } else {
            (
                ConstraintFormat::from_wire(buf[0]).ok_or("std.constraint invalid format")?,
                start,
            )
        };
        let fallback = if let Some(format) = fallback_format {
            Some(Box::new(ConstraintFallback {
                format,
                payload: utf8(&buf[start + plen..])?,
            }))
        } else {
            None
        };
        let value = Self {
            format,
            activation,
            payload: utf8(&buf[payload_start..start + plen])?,
            trigger_token_ids: decode_token_ids(&buf[hdr..start]),
            bound_token_id: (bound != u32::MAX).then_some(bound),
            fallback,
            digest: buf[16..hdr].try_into().unwrap(),
        };
        value.validate()?;
        Ok(value)
    }
}

fn decode_token_ids(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControlGateEdge {
    pub from_state: u8,
    pub token_idx: u8,
    pub to_state: u8,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StdControlGate {
    pub initial_state: u8,
    pub token_ids: Vec<u32>,
    pub state_ban_masks: Vec<u8>,
    pub transitions: Vec<ControlGateEdge>,
}

impl StdControlGate {
    pub fn validate(&self) -> Result<(), &'static str> {
        let states = self.state_ban_masks.len();
        let tokens = self.token_ids.len();
        if !(1..=16).contains(&states)
            || self.initial_state as usize >= states
            || !(1..=8).contains(&tokens)
            || self.transitions.len() > 64
        {
            return Err("std.control_gate invalid dimensions or initial state");
        }
        for (i, id) in self.token_ids.iter().enumerate() {
            if self.token_ids[..i].contains(id) {
                return Err("std.control_gate duplicate token");
            }
        }
        if self
            .state_ban_masks
            .iter()
            .any(|&mask| u16::from(mask) >> tokens != 0)
        {
            return Err("std.control_gate unused mask bits set");
        }
        let mut seen = [0_u8; 16];
        for edge in &self.transitions {
            if edge.from_state as usize >= states
                || edge.to_state as usize >= states
                || edge.token_idx as usize >= tokens
            {
                return Err("std.control_gate transition out of range");
            }
            let row = &mut seen[edge.from_state as usize];
            let bit = 1 << edge.token_idx;
            if *row & bit != 0 {
                return Err("std.control_gate ambiguous transition");
            }
            *row |= bit;
        }
        Ok(())
    }

    pub fn encode(&self) -> Result<Vec<u8>, &'static str> {
        self.validate()?;
        let states = self.state_ban_masks.len();
        let tokens = self.token_ids.len();
        let edges = self.transitions.len();
        let start = wire_sizes::KEEL_STD_CONTROL_GATE_HDR + 4 * tokens + states.next_multiple_of(4);
        let mut out = Vec::with_capacity(start + edges * wire_sizes::KEEL_STD_CONTROL_GATE_EDGE);
        out.extend_from_slice(&[self.initial_state, states as u8, tokens as u8, edges as u8]);
        out.extend_from_slice(&[0; 4]);
        for id in &self.token_ids {
            out.extend_from_slice(&id.to_le_bytes());
        }
        out.extend_from_slice(&self.state_ban_masks);
        out.resize(start, 0);
        for e in &self.transitions {
            out.extend_from_slice(&[e.from_state, e.token_idx, e.to_state, 0]);
        }
        Ok(out)
    }

    pub fn decode(buf: &[u8]) -> Result<Self, &'static str> {
        let hdr = wire_sizes::KEEL_STD_CONTROL_GATE_HDR;
        if !(hdr..=512).contains(&buf.len()) || buf[4..hdr] != [0; 4] {
            return Err("std.control_gate invalid header");
        }
        let mask_start = hdr + 4 * usize::from(buf[2]);
        let mask_end = mask_start + usize::from(buf[1]);
        let start = mask_end.next_multiple_of(4);
        let edge_size = wire_sizes::KEEL_STD_CONTROL_GATE_EDGE;
        if buf.len() != start + usize::from(buf[3]) * edge_size
            || buf[mask_end..start].iter().any(|&b| b != 0)
        {
            return Err("std.control_gate invalid size or padding");
        }
        let mut transitions = Vec::with_capacity(buf[3].into());
        for edge in buf[start..].chunks_exact(edge_size) {
            if edge[3] != 0 {
                return Err("std.control_gate non-zero edge reserved byte");
            }
            transitions.push(ControlGateEdge {
                from_state: edge[0],
                token_idx: edge[1],
                to_state: edge[2],
            });
        }
        let value = Self {
            initial_state: buf[0],
            token_ids: decode_token_ids(&buf[hdr..mask_start]),
            state_ban_masks: buf[mask_start..mask_end].to_vec(),
            transitions,
        };
        value.validate()?;
        Ok(value)
    }
}

// ---------------------------------------------------------------------------
// 5. std.scores (Request & Result)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScoreSemantics {
    LogProb,
    RawLogit,
}

impl ScoreSemantics {
    pub fn to_wire(self) -> u8 {
        match self {
            Self::LogProb => score_semantics_wire::LOG_PROB,
            Self::RawLogit => score_semantics_wire::RAW_LOGIT,
        }
    }

    pub fn from_wire(v: u8) -> Option<Self> {
        match v {
            score_semantics_wire::LOG_PROB => Some(Self::LogProb),
            score_semantics_wire::RAW_LOGIT => Some(Self::RawLogit),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StdScoresReq {
    pub top_count: u16,
    pub semantics: ScoreSemantics,
    pub include_prompt_first: bool,
}

impl StdScoresReq {
    pub fn encode(&self) -> [u8; 8] {
        let mut out = [0u8; 8];
        out[0..2].copy_from_slice(&self.top_count.to_le_bytes());
        out[2] = self.semantics.to_wire();
        out[3] = if self.include_prompt_first {
            score_req_flags_wire::INCLUDE_PROMPT_FIRST
        } else {
            0
        };
        out
    }

    pub fn decode(buf: &[u8]) -> Result<Self, &'static str> {
        if buf.len() != wire_sizes::KEEL_STD_SCORES_REQ {
            return Err("std.scores request invalid byte length");
        }
        let top_count = u16::from_le_bytes([buf[0], buf[1]]);
        let semantics = ScoreSemantics::from_wire(buf[2]).ok_or("std.scores invalid semantics")?;
        if (buf[3] & !score_req_flags_wire::INCLUDE_PROMPT_FIRST) != 0 || buf[4..8] != [0, 0, 0, 0]
        {
            return Err("std.scores request invalid flags or reserved bytes");
        }
        Ok(Self {
            top_count,
            semantics,
            include_prompt_first: (buf[3] & score_req_flags_wire::INCLUDE_PROMPT_FIRST) != 0,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StdScoresRes {
    pub top_count: u16,
    pub semantics: ScoreSemantics,
    pub entries: Vec<ScoreEntry>,
}

impl StdScoresRes {
    pub fn encode(&self) -> Result<Vec<u8>, &'static str> {
        let count = u32::try_from(self.entries.len()).map_err(|_| "too many score entries")?;
        let tops: usize = self.entries.iter().map(|e| e.top_scores.len()).sum();
        let mut out = Vec::with_capacity(8 + self.entries.len() * 8 + tops * 8);
        out.extend_from_slice(&self.top_count.to_le_bytes());
        out.push(self.semantics.to_wire());
        out.push(0);
        out.extend_from_slice(&count.to_le_bytes());
        for entry in &self.entries {
            entry.validate()?;
            let tc = u16::try_from(entry.top_scores.len()).map_err(|_| "too many top scores")?;
            out.extend_from_slice(&entry.chosen_logprob.to_le_bytes());
            out.extend_from_slice(&tc.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            for &(tok, lp) in &entry.top_scores {
                out.extend_from_slice(&tok.to_le_bytes());
                out.extend_from_slice(&lp.to_le_bytes());
            }
        }
        Ok(out)
    }

    pub fn decode(buf: &[u8]) -> Result<Self, &'static str> {
        if buf.len() < wire_sizes::KEEL_STD_SCORES_RES_HDR {
            return Err("std.scores result truncated header");
        }
        let top_count = u16::from_le_bytes([buf[0], buf[1]]);
        let semantics =
            ScoreSemantics::from_wire(buf[2]).ok_or("std.scores result invalid semantics")?;
        if buf[3] != 0 {
            return Err("std.scores result non-zero reserved byte");
        }
        let count = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
        let mut off = 8;
        let mut entries = Vec::with_capacity(count.min(1024));
        for _ in 0..count {
            if off + 8 > buf.len() {
                return Err("std.scores result truncated entry");
            }
            let chosen_logprob = f32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
            let tc = u16::from_le_bytes([buf[off + 4], buf[off + 5]]) as usize;
            if buf[off + 6..off + 8] != [0, 0] {
                return Err("std.scores entry non-zero reserved bytes");
            }
            off += 8;
            let bytes_needed = tc.checked_mul(8).ok_or("std.scores top overflow")?;
            if off + bytes_needed > buf.len() {
                return Err("std.scores truncated top array");
            }
            let mut top_scores = Vec::with_capacity(tc);
            for _ in 0..tc {
                let tok = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
                let lp = f32::from_le_bytes(buf[off + 4..off + 8].try_into().unwrap());
                top_scores.push((tok, lp));
                off += 8;
            }
            let entry = ScoreEntry {
                chosen_logprob,
                top_scores,
            };
            entry.validate()?;
            entries.push(entry);
        }
        if off != buf.len() {
            return Err("std.scores result trailing bytes");
        }
        Ok(Self {
            top_count,
            semantics,
            entries,
        })
    }
}

// ---------------------------------------------------------------------------
// 6. std.gen_state (40 bytes)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StdGenState {
    pub prompt_len: u64,
    pub generated_g: u32,
    pub original_budget: u32,
    pub rng_seed: u64,
    pub rng_state: u64,
    pub flags: u32,
}

impl StdGenState {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.prompt_len == 0 || self.generated_g > self.original_budget {
            return Err("std.gen_state invalid prompt_len or generated_g > original_budget");
        }
        Ok(())
    }

    pub fn encode(&self) -> Result<[u8; 40], &'static str> {
        self.validate()?;
        let mut out = [0u8; 40];
        out[0..8].copy_from_slice(&self.prompt_len.to_le_bytes());
        out[8..12].copy_from_slice(&self.generated_g.to_le_bytes());
        out[12..16].copy_from_slice(&self.original_budget.to_le_bytes());
        out[16..24].copy_from_slice(&self.rng_seed.to_le_bytes());
        out[24..32].copy_from_slice(&self.rng_state.to_le_bytes());
        out[32..36].copy_from_slice(&self.flags.to_le_bytes());
        Ok(out)
    }

    pub fn decode(buf: &[u8]) -> Result<Self, &'static str> {
        if buf.len() != wire_sizes::KEEL_STD_GEN_STATE {
            return Err("std.gen_state invalid byte length");
        }
        if buf[36..40] != [0, 0, 0, 0] {
            return Err("std.gen_state non-zero reserved bytes");
        }
        let val = Self {
            prompt_len: u64::from_le_bytes(buf[0..8].try_into().unwrap()),
            generated_g: u32::from_le_bytes(buf[8..12].try_into().unwrap()),
            original_budget: u32::from_le_bytes(buf[12..16].try_into().unwrap()),
            rng_seed: u64::from_le_bytes(buf[16..24].try_into().unwrap()),
            rng_state: u64::from_le_bytes(buf[24..32].try_into().unwrap()),
            flags: u32::from_le_bytes(buf[32..36].try_into().unwrap()),
        };
        val.validate()?;
        Ok(val)
    }
}

// ---------------------------------------------------------------------------
// 7. std.artifact_span
// ---------------------------------------------------------------------------

pub fn encode_std_artifact_spans(spans: &[ArtifactSpan]) -> Result<Vec<u8>, &'static str> {
    let count = u32::try_from(spans.len()).map_err(|_| "too many artifact spans")?;
    let mut out = Vec::with_capacity(8 + spans.len() * wire_sizes::KEEL_ARTIFACT_SPAN);
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    for s in spans {
        out.extend_from_slice(&s.artifact_id);
        out.extend_from_slice(&s.token_offset.to_le_bytes());
        out.extend_from_slice(&s.token_len.to_le_bytes());
        out.extend_from_slice(&s.row_offset.to_le_bytes());
        out.extend_from_slice(&s.row_len.to_le_bytes());
    }
    Ok(out)
}

pub fn decode_std_artifact_spans(buf: &[u8]) -> Result<Vec<ArtifactSpan>, &'static str> {
    if buf.len() < wire_sizes::KEEL_STD_ARTIFACT_SPAN_HDR {
        return Err("std.artifact_span truncated header");
    }
    let count = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
    if buf[4..8] != [0, 0, 0, 0] {
        return Err("std.artifact_span non-zero reserved bytes");
    }
    let expected = 8usize
        .checked_add(
            count
                .checked_mul(wire_sizes::KEEL_ARTIFACT_SPAN)
                .ok_or("std.artifact_span overflow")?,
        )
        .ok_or("std.artifact_span overflow")?;
    if buf.len() != expected {
        return Err("std.artifact_span byte length mismatch");
    }
    let mut off = 8;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let artifact_id: [u8; 16] = buf[off..off + 16].try_into().unwrap();
        let token_offset = u32::from_le_bytes(buf[off + 16..off + 20].try_into().unwrap());
        let token_len = u32::from_le_bytes(buf[off + 20..off + 24].try_into().unwrap());
        let row_offset = u32::from_le_bytes(buf[off + 24..off + 28].try_into().unwrap());
        let row_len = u32::from_le_bytes(buf[off + 28..off + 32].try_into().unwrap());
        out.push(ArtifactSpan {
            artifact_id,
            token_offset,
            token_len,
            row_offset,
            row_len,
        });
        off += wire_sizes::KEEL_ARTIFACT_SPAN;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 8. std.write_receipt (byte-arena write receipts from f3d6616)
// ---------------------------------------------------------------------------

pub fn encode_std_write_receipts(receipts: &[WriteReceipt]) -> Result<Vec<u8>, &'static str> {
    let count = u32::try_from(receipts.len()).map_err(|_| "too many write receipts")?;
    let mut out = Vec::with_capacity(8 + receipts.len() * wire_sizes::KEEL_WRITE_RECEIPT);
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    for r in receipts {
        if r.written_bytes == 0 {
            return Err("std.write_receipt written_bytes must be positive");
        }
        out.extend_from_slice(&r.op_index.to_le_bytes());
        out.extend_from_slice(&r.slot_ref.slot.to_le_bytes());
        out.extend_from_slice(&r.slot_ref.generation.to_le_bytes());
        out.extend_from_slice(&r.target_index.to_le_bytes());
        out.extend_from_slice(&r.kind.0.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&r.written_bytes.to_le_bytes());
    }
    Ok(out)
}

pub fn decode_std_write_receipts(buf: &[u8]) -> Result<Vec<WriteReceipt>, &'static str> {
    if buf.len() < wire_sizes::KEEL_STD_WRITE_RECEIPT_HDR {
        return Err("std.write_receipt truncated header");
    }
    let count = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
    if buf[4..8] != [0, 0, 0, 0] {
        return Err("std.write_receipt non-zero reserved bytes");
    }
    let expected = 8usize
        .checked_add(
            count
                .checked_mul(wire_sizes::KEEL_WRITE_RECEIPT)
                .ok_or("std.write_receipt overflow")?,
        )
        .ok_or("std.write_receipt overflow")?;
    if buf.len() != expected {
        return Err("std.write_receipt byte length mismatch");
    }
    let mut off = 8;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let op_index = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
        let slot = u32::from_le_bytes(buf[off + 4..off + 8].try_into().unwrap());
        let generation = u32::from_le_bytes(buf[off + 8..off + 12].try_into().unwrap());
        let target_index = u32::from_le_bytes(buf[off + 12..off + 16].try_into().unwrap());
        let kind = KindId(u16::from_le_bytes(
            buf[off + 16..off + 18].try_into().unwrap(),
        ));
        if buf[off + 18..off + 24] != [0, 0, 0, 0, 0, 0] {
            return Err("std.write_receipt non-zero reserved bytes");
        }
        let written_bytes = u64::from_le_bytes(buf[off + 24..off + 32].try_into().unwrap());
        if written_bytes == 0 {
            return Err("std.write_receipt written_bytes must be positive");
        }
        out.push(WriteReceipt {
            op_index,
            slot_ref: SlotRef { slot, generation },
            target_index,
            kind,
            written_bytes,
        });
        off += wire_sizes::KEEL_WRITE_RECEIPT;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn borrowed_constraint_appends_and_preserves_portable_bytes() {
        use crate::generation::GenerationOptions;
        let constraint = StdConstraint {
            format: ConstraintFormat::Grammar,
            activation: ConstraintActivation::Triggered,
            payload: "文".repeat(65_536),
            trigger_token_ids: vec![7, 257],
            bound_token_id: Some(9),
            fallback: Some(Box::new(ConstraintFallback {
                format: ConstraintFormat::Grammar,
                payload: "fallback".repeat(1024),
            })),
            digest: [31; 16],
        };
        let mut view = StdConstraintRef::from(&constraint);
        let mut buf = vec![99; 5];
        view.encode_into(&mut buf).unwrap();
        assert_eq!(buf.len(), 5 + view.encoded_len());
        assert_eq!(&buf[..5], &[99; 5]);
        assert_eq!(StdConstraint::decode(&buf[5..]).unwrap(), constraint);
        let options = GenerationOptions {
            constraint: Some(constraint.clone()),
            min_p: Some(StdMinP { min_p: 0.2 }),
            vendor: vec![("a".into(), "b".into(), "c".into(), vec![1, 2])],
            ..GenerationOptions::default()
        };
        assert_eq!(
            options.encode_with_constraint(view).unwrap(),
            options.encode().unwrap()
        );
        view.bound_token_id = Some(u32::MAX);
        let len = buf.len();
        assert!(view.encode_into(&mut buf).is_err());
        assert_eq!(buf.len(), len);
    }

    #[test]
    fn all_std_codecs_roundtrip() {
        let pen = StdPenalties {
            repetition_penalty: 1.15,
            presence_penalty: 0.2,
            frequency_penalty: 0.3,
            history_scope: PenaltyHistoryScope::PromptAndOutput,
        };
        assert_eq!(StdPenalties::decode(&pen.encode().unwrap()).unwrap(), pen);

        let mp = StdMinP { min_p: 0.05 };
        assert_eq!(StdMinP::decode(&mp.encode().unwrap()).unwrap(), mp);

        let tf = StdTokenFilter {
            banned_ids: vec![1, 2, 3],
            logit_biases: vec![(10, -2.5), (20, 1.5)],
        };
        assert_eq!(StdTokenFilter::decode(&tf.encode().unwrap()).unwrap(), tf);

        let cs = StdConstraint {
            format: ConstraintFormat::JsonSchema,
            activation: ConstraintActivation::AfterReasoning,
            payload: r#"{"type":"object"}"#.into(),
            trigger_token_ids: vec![],
            bound_token_id: None,
            fallback: None,
            digest: [0; 16],
        };
        assert_eq!(StdConstraint::decode(&cs.encode().unwrap()).unwrap(), cs);

        let sr = StdScoresReq {
            top_count: 5,
            semantics: ScoreSemantics::LogProb,
            include_prompt_first: true,
        };
        assert_eq!(StdScoresReq::decode(&sr.encode()).unwrap(), sr);

        let sres = StdScoresRes {
            top_count: 2,
            semantics: ScoreSemantics::LogProb,
            entries: vec![ScoreEntry {
                chosen_logprob: -0.25,
                top_scores: vec![(10, -0.25), (11, -1.5)],
            }],
        };
        assert_eq!(StdScoresRes::decode(&sres.encode().unwrap()).unwrap(), sres);

        let gs = StdGenState {
            prompt_len: 257,
            generated_g: 3,
            original_budget: 128,
            rng_seed: 42,
            rng_state: 99,
            flags: 1,
        };
        assert_eq!(StdGenState::decode(&gs.encode().unwrap()).unwrap(), gs);

        let spans = vec![ArtifactSpan {
            artifact_id: [0x5a; 16],
            token_offset: 100,
            token_len: 32,
            row_offset: 28,
            row_len: 32,
        }];
        assert_eq!(
            decode_std_artifact_spans(&encode_std_artifact_spans(&spans).unwrap()).unwrap(),
            spans
        );

        let receipts = vec![WriteReceipt::page(
            KindId(0),
            SlotRef {
                slot: 3,
                generation: 2,
            },
            7,
            4096,
        )];
        assert_eq!(
            decode_std_write_receipts(&encode_std_write_receipts(&receipts).unwrap()).unwrap(),
            receipts
        );
    }
}
