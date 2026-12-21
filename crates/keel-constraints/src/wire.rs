//! Translation between model-neutral declarations and the negotiated engine protocol.
use crate::{Constraint, ControlGate};
use keel_engine_protocol::{
    ConstraintActivation, ConstraintFallback, ConstraintFormat, ControlGateEdge, StdConstraint,
    StdControlGate, ext::StdConstraintRef, generation::GenerationOptions, sha256,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SerializedConstraint {
    JsonObject,
    JsonSchema {
        schema_json: String,
    },
    Regex {
        regex: String,
    },
    Grammar {
        grammar: String,
        trigger_token_ids: Vec<u32>,
        bound_token_id: Option<u32>,
        fallback_grammar: Option<String>,
        digest: [u8; 16],
    },
    Custom {
        format_id: u32,
        schema_digest: [u8; 32],
        max_bytes: u32,
        payload: String,
        fallback_grammar: Option<String>,
        trigger_token_ids: Vec<u32>,
        bound_token_id: Option<u32>,
        digest: [u8; 16],
    },
    StructuralTag {
        schema_json: String,
        trigger_token_ids: Vec<u32>,
        bound_token_id: Option<u32>,
        fallback_grammar: Option<String>,
        digest: [u8; 16],
    },
}

impl TryFrom<StdConstraint> for SerializedConstraint {
    type Error = String;
    fn try_from(c: StdConstraint) -> Result<Self, String> {
        c.validate()?;
        let fallback_grammar = match c.fallback {
            None => None,
            Some(f) if f.format == ConstraintFormat::Grammar => Some(f.payload),
            Some(_) => return Err("render constraints require a grammar fallback".into()),
        };
        match c.format {
            ConstraintFormat::Custom {
                format_id,
                schema_digest,
                max_bytes,
            } => Ok(Self::Custom {
                format_id,
                schema_digest,
                max_bytes,
                payload: c.payload,
                fallback_grammar,
                trigger_token_ids: c.trigger_token_ids,
                bound_token_id: c.bound_token_id,
                digest: c.digest,
            }),
            ConstraintFormat::Grammar => Ok(Self::Grammar {
                grammar: c.payload,
                trigger_token_ids: c.trigger_token_ids,
                bound_token_id: c.bound_token_id,
                fallback_grammar,
                digest: c.digest,
            }),
            ConstraintFormat::StructuralTag => Ok(Self::StructuralTag {
                schema_json: c.payload,
                trigger_token_ids: c.trigger_token_ids,
                bound_token_id: c.bound_token_id,
                fallback_grammar,
                digest: c.digest,
            }),
            _ if fallback_grammar.is_some() || !c.trigger_token_ids.is_empty() => {
                Err("render constraint cannot represent triggers or fallback".into())
            }
            ConstraintFormat::JsonObject => Ok(Self::JsonObject),
            ConstraintFormat::JsonSchema => Ok(Self::JsonSchema {
                schema_json: c.payload,
            }),
            ConstraintFormat::Regex => Ok(Self::Regex { regex: c.payload }),
        }
    }
}

impl TryFrom<&SerializedConstraint> for Constraint {
    type Error = String;
    fn try_from(c: &SerializedConstraint) -> Result<Self, String> {
        match c {
            SerializedConstraint::JsonObject => Ok(Self::JsonObject),
            SerializedConstraint::JsonSchema { schema_json } => serde_json::from_str(schema_json)
                .map(Self::JsonSchema)
                .map_err(|e| format!("invalid constraint schema json: {e}")),
            SerializedConstraint::Regex { regex } => Ok(Self::Regex(regex.clone())),
            SerializedConstraint::Grammar {
                grammar,
                trigger_token_ids,
                bound_token_id,
                fallback_grammar,
                digest,
            } => Ok(Self::Grammar {
                grammar: grammar.clone(),
                trigger_token_ids: trigger_token_ids.clone(),
                bound_token_id: *bound_token_id,
                fallback_grammar: fallback_grammar.clone(),
                digest: *digest,
            }),
            SerializedConstraint::Custom {
                format_id,
                schema_digest,
                max_bytes,
                payload,
                fallback_grammar,
                trigger_token_ids,
                bound_token_id,
                digest,
            } => Ok(Self::Custom {
                format_id: *format_id,
                schema_digest: *schema_digest,
                max_bytes: *max_bytes,
                payload: payload.clone(),
                fallback_grammar: fallback_grammar.clone(),
                trigger_token_ids: trigger_token_ids.clone(),
                bound_token_id: *bound_token_id,
                digest: *digest,
            }),
            SerializedConstraint::StructuralTag {
                schema_json,
                trigger_token_ids,
                bound_token_id,
                fallback_grammar,
                digest,
            } => Ok(Self::StructuralTag {
                schema_json: schema_json.clone(),
                trigger_token_ids: trigger_token_ids.clone(),
                bound_token_id: *bound_token_id,
                fallback_grammar: fallback_grammar.clone(),
                digest: *digest,
            }),
        }
    }
}

impl From<&Constraint> for SerializedConstraint {
    fn from(value: &Constraint) -> Self {
        match value {
            Constraint::JsonObject => Self::JsonObject,
            Constraint::JsonSchema(schema) => Self::JsonSchema {
                schema_json: serde_json::to_string(schema).expect("serializable protocol JSON"),
            },
            Constraint::Regex(regex) => Self::Regex {
                regex: regex.clone(),
            },
            Constraint::Grammar {
                grammar,
                trigger_token_ids,
                bound_token_id,
                fallback_grammar,
                digest,
            } => Self::Grammar {
                grammar: grammar.clone(),
                trigger_token_ids: trigger_token_ids.clone(),
                bound_token_id: *bound_token_id,
                fallback_grammar: fallback_grammar.clone(),
                digest: *digest,
            },
            Constraint::Custom {
                format_id,
                schema_digest,
                max_bytes,
                payload,
                fallback_grammar,
                trigger_token_ids,
                bound_token_id,
                digest,
            } => Self::Custom {
                format_id: *format_id,
                schema_digest: *schema_digest,
                max_bytes: *max_bytes,
                payload: payload.clone(),
                fallback_grammar: fallback_grammar.clone(),
                trigger_token_ids: trigger_token_ids.clone(),
                bound_token_id: *bound_token_id,
                digest: *digest,
            },
            Constraint::StructuralTag {
                schema_json,
                trigger_token_ids,
                bound_token_id,
                fallback_grammar,
                digest,
            } => Self::StructuralTag {
                schema_json: schema_json.clone(),
                trigger_token_ids: trigger_token_ids.clone(),
                bound_token_id: *bound_token_id,
                fallback_grammar: fallback_grammar.clone(),
                digest: *digest,
            },
        }
    }
}

impl SerializedConstraint {
    pub fn into_standard(self, activation: ConstraintActivation) -> StdConstraint {
        let mut c = StdConstraint {
            format: ConstraintFormat::JsonObject,
            activation,
            payload: String::new(),
            trigger_token_ids: vec![],
            bound_token_id: None,
            fallback: None,
            digest: [0; 16],
        };
        match self {
            Self::JsonObject => {}
            Self::JsonSchema { schema_json } => {
                c.format = ConstraintFormat::JsonSchema;
                c.payload = schema_json;
            }
            Self::Regex { regex } => {
                c.format = ConstraintFormat::Regex;
                c.payload = regex;
            }
            Self::Custom {
                format_id,
                schema_digest,
                max_bytes,
                payload,
                fallback_grammar,
                trigger_token_ids,
                bound_token_id,
                digest,
            } => {
                c.format = ConstraintFormat::Custom {
                    format_id,
                    schema_digest,
                    max_bytes,
                };
                c.payload = payload;
                c.fallback = fallback_grammar.map(grammar_fallback);
                c.trigger_token_ids = trigger_token_ids;
                c.bound_token_id = bound_token_id;
                c.digest = digest;
            }
            Self::Grammar {
                grammar,
                trigger_token_ids,
                bound_token_id,
                fallback_grammar,
                digest,
            } => {
                c.format = ConstraintFormat::Grammar;
                c.payload = grammar;
                c.trigger_token_ids = trigger_token_ids;
                c.bound_token_id = bound_token_id;
                c.fallback = fallback_grammar.map(grammar_fallback);
                c.digest = digest;
            }
            Self::StructuralTag {
                schema_json,
                trigger_token_ids,
                bound_token_id,
                fallback_grammar,
                digest,
            } => {
                c.format = ConstraintFormat::StructuralTag;
                c.payload = schema_json;
                c.trigger_token_ids = trigger_token_ids;
                c.bound_token_id = bound_token_id;
                c.fallback = fallback_grammar.map(grammar_fallback);
                c.digest = digest;
            }
        }
        if !c.trigger_token_ids.is_empty() {
            c.activation = ConstraintActivation::Triggered;
        }
        fill_digest(&mut c);
        c
    }
}

fn grammar_fallback(payload: String) -> Box<ConstraintFallback> {
    Box::new(ConstraintFallback {
        format: ConstraintFormat::Grammar,
        payload,
    })
}

fn fill_digest(c: &mut StdConstraint) {
    if let Ok(record) = normalized(StdConstraintRef::from(&*c)) {
        c.digest = record.digest;
    }
}

fn normalized(mut record: StdConstraintRef<'_>) -> Result<StdConstraintRef<'_>, &'static str> {
    if record.digest == [0; 16] {
        // The zero-digest IPC record frames both payloads and all activation parameters.
        let mut bytes = Vec::new();
        record.encode_into(&mut bytes)?;
        record.digest.copy_from_slice(&sha256(&bytes)[..16]);
    }
    Ok(record)
}

fn record(
    format: ConstraintFormat,
    activation: ConstraintActivation,
    payload: &str,
) -> StdConstraintRef<'_> {
    StdConstraintRef {
        format,
        activation,
        payload,
        trigger_token_ids: &[],
        bound_token_id: None,
        fallback: None,
        digest: [0; 16],
    }
}

fn triggered<'a>(
    mut value: StdConstraintRef<'a>,
    ids: &'a [u32],
    bound: Option<u32>,
    fallback: Option<&'a str>,
    digest: [u8; 16],
) -> StdConstraintRef<'a> {
    if !ids.is_empty() {
        value.activation = ConstraintActivation::Triggered;
    }
    value.trigger_token_ids = ids;
    value.bound_token_id = bound;
    value.fallback = fallback.map(|text| (ConstraintFormat::Grammar, text));
    value.digest = digest;
    value
}

impl SerializedConstraint {
    /// Borrow already serialized payloads for adapters that retain their own controls.
    pub fn as_standard_ref(&self, activation: ConstraintActivation) -> StdConstraintRef<'_> {
        match self {
            Self::JsonObject => record(ConstraintFormat::JsonObject, activation, ""),
            Self::JsonSchema { schema_json } => {
                record(ConstraintFormat::JsonSchema, activation, schema_json)
            }
            Self::Regex { regex } => record(ConstraintFormat::Regex, activation, regex),
            Self::Custom {
                format_id,
                schema_digest,
                max_bytes,
                payload,
                fallback_grammar,
                trigger_token_ids,
                bound_token_id,
                digest,
            } => triggered(
                record(
                    ConstraintFormat::Custom {
                        format_id: *format_id,
                        schema_digest: *schema_digest,
                        max_bytes: *max_bytes,
                    },
                    activation,
                    payload,
                ),
                trigger_token_ids,
                *bound_token_id,
                fallback_grammar.as_deref(),
                *digest,
            ),
            Self::Grammar {
                grammar: payload,
                trigger_token_ids,
                bound_token_id,
                fallback_grammar,
                digest,
            }
            | Self::StructuralTag {
                schema_json: payload,
                trigger_token_ids,
                bound_token_id,
                fallback_grammar,
                digest,
            } => {
                let format = if matches!(self, Self::Grammar { .. }) {
                    ConstraintFormat::Grammar
                } else {
                    ConstraintFormat::StructuralTag
                };
                triggered(
                    record(format, activation, payload),
                    trigger_token_ids,
                    *bound_token_id,
                    fallback_grammar.as_deref(),
                    *digest,
                )
            }
        }
    }
}

/// The portable job is Postcard. Only the fallback digest uses the IPC framing.
pub fn encode_options(
    options: &GenerationOptions,
    constraint: Option<StdConstraintRef<'_>>,
) -> Result<Vec<u8>, String> {
    match constraint {
        Some(c) => options.encode_with_constraint(normalized(c)?),
        None => options.encode(),
    }
}

/// Encode without cloning grammar or trigger buffers from the declaration.
pub fn encode_declaration(
    options: &GenerationOptions,
    constraint: Option<&Constraint>,
    activation: ConstraintActivation,
) -> Result<Vec<u8>, String> {
    let schema;
    let Some(c) = constraint else {
        return options.encode();
    };
    let view = match c {
        Constraint::JsonObject => record(ConstraintFormat::JsonObject, activation, ""),
        Constraint::Regex(regex) => record(ConstraintFormat::Regex, activation, regex),
        Constraint::JsonSchema(value) => {
            schema = serde_json::to_string(value).map_err(|e| e.to_string())?;
            record(ConstraintFormat::JsonSchema, activation, &schema)
        }
        Constraint::Custom {
            format_id,
            schema_digest,
            max_bytes,
            payload,
            fallback_grammar,
            trigger_token_ids,
            bound_token_id,
            digest,
        } => triggered(
            record(
                ConstraintFormat::Custom {
                    format_id: *format_id,
                    schema_digest: *schema_digest,
                    max_bytes: *max_bytes,
                },
                activation,
                payload,
            ),
            trigger_token_ids,
            *bound_token_id,
            fallback_grammar.as_deref(),
            *digest,
        ),
        Constraint::Grammar {
            grammar: payload,
            trigger_token_ids,
            bound_token_id,
            fallback_grammar,
            digest,
        }
        | Constraint::StructuralTag {
            schema_json: payload,
            trigger_token_ids,
            bound_token_id,
            fallback_grammar,
            digest,
        } => {
            let format = if matches!(c, Constraint::Grammar { .. }) {
                ConstraintFormat::Grammar
            } else {
                ConstraintFormat::StructuralTag
            };
            triggered(
                record(format, activation, payload),
                trigger_token_ids,
                *bound_token_id,
                fallback_grammar.as_deref(),
                *digest,
            )
        }
    };
    encode_options(options, Some(view))
}

pub fn control_gate(gate: &ControlGate) -> StdControlGate {
    StdControlGate {
        initial_state: gate.initial_state,
        token_ids: gate.token_ids.clone(),
        state_ban_masks: gate.state_ban_masks.clone(),
        transitions: gate
            .transitions
            .iter()
            .map(|&(from_state, token_idx, to_state)| ControlGateEdge {
                from_state,
                token_idx,
                to_state,
            })
            .collect(),
    }
}
