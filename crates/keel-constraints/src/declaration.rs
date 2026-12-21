//! Model-neutral output declarations shared by renderers and preprocessors.
use keel_protocol::Json;

#[derive(Debug, Clone, PartialEq)]
pub enum Constraint {
    JsonObject,
    JsonSchema(Json),
    Regex(String),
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ControlGate {
    pub initial_state: u8,
    pub token_ids: Vec<u32>,
    /// Bit i bans token_ids[i] in the corresponding state.
    pub state_ban_masks: Vec<u8>,
    /// (from_state, token_idx, to_state)
    pub transitions: Vec<(u8, u8, u8)>,
}
