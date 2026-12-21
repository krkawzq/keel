//! Native control-token policy. The grammar owns the entire calls block.
use keel_render::{ControlGate, OutputSpec};

use super::{
    config::LoadError,
    tokens::{Controls, TokenizerFile},
};

pub(super) struct OutputControl(Controls);

impl OutputControl {
    pub(super) fn new(
        file: TokenizerFile,
        controls: Controls,
        vocab_size: u32,
    ) -> Result<Self, LoadError> {
        let count = file.model.vocab.len() + file.added_tokens.len();
        if vocab_size as usize > count.saturating_add(256) {
            return Err(LoadError::Invalid(
                "output vocabulary size does not match the tokenizer",
            ));
        }
        if file.model.vocab.values().any(|&id| id >= vocab_size)
            || file
                .added_tokens
                .iter()
                .any(|token| token.id() >= vocab_size)
        {
            return Err(LoadError::Invalid("vocabulary token id is out of range"));
        }
        Ok(Self(controls))
    }

    pub(super) fn gate(&self, spec: &OutputSpec) -> ControlGate {
        let ids = self.0;
        let tools = spec.tools_enabled();
        // The native DSML token is shared by every tag. Keep it unreachable until
        // </think>, then let the grammar own arguments, the closing tag and EOS.
        // Literal reasoning tags are valid argument data in the calls state.
        ControlGate {
            initial_state: if tools && spec.starts_in_tool_calls {
                2
            } else if spec.starts_in_reasoning {
                0
            } else {
                1
            },
            token_ids: if tools {
                vec![ids.eos, ids.thinking_end, ids.dsml, ids.thinking_start]
            } else {
                vec![ids.eos, ids.thinking_end, ids.dsml]
            },
            state_ban_masks: if tools {
                vec![0b1101, 0b1010, 0]
            } else {
                vec![0b101, 0b110]
            },
            transitions: if tools {
                vec![(0, 1, 1), (1, 2, 2)]
            } else {
                vec![(0, 1, 1)]
            },
        }
    }
}
