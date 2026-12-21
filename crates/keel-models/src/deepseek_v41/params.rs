use std::sync::Arc;

use keel_protocol::{
    AllowedToolChoice, AllowedToolMode, Request, ThinkingKind, ToolChoice, ToolChoiceMode,
};
use keel_render::{
    Generation, OutputSpec, ParsePolicy, RenderError,
    compat::{effort, sampling::clamp},
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Effort {
    Low,
    #[default]
    High,
    Max,
}

impl Effort {
    pub(super) fn budget(self) -> u8 {
        match self {
            Self::Low => 50,
            Self::High => 75,
            Self::Max => 100,
        }
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    #[serde(skip)]
    pub id: String,
    pub default_effort: Effort,
    pub default_chat_tokens: u32,
    pub default_thinking_tokens: u32,
    pub default_max_effort_tokens: u32,
    pub max_tokens: u32,
    pub max_stop_strings: usize,
    pub enforce_thinking_sampling: bool,
    #[serde(default)]
    pub official_strict_required_in_thinking: bool,
    #[serde(default)]
    pub parse_policy: ParsePolicy,
    #[serde(default)]
    pub schema_limits: keel_render::tools::SchemaLimits,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            id: "deepseek-flash".into(),
            default_effort: Effort::High,
            default_chat_tokens: 8192,
            default_thinking_tokens: 65536,
            default_max_effort_tokens: 131072,
            max_tokens: 393216,
            max_stop_strings: 16,
            enforce_thinking_sampling: true,
            official_strict_required_in_thinking: false,
            parse_policy: ParsePolicy::Compat,
            schema_limits: keel_render::tools::SchemaLimits::default(),
        }
    }
}

pub(super) struct Params {
    pub thinking: bool,
    pub effort_budget: u8,
    pub generation: Generation,
}

// A content prefix can close reasoning even on a thinking request. Sampling
// follows the requested mode, while the remaining budget follows the prompt.
pub(super) fn finalize_sampling(generation: &mut Generation, output: &OutputSpec) {
    if !output.thinking {
        generation.top_p = 1.0;
    }
    if !output.starts_in_reasoning {
        generation.thinking_budget = None;
    }
}

pub(super) fn requires_tool(request: &Request) -> bool {
    match &request.tool_choice {
        Some(ToolChoice::Named(_) | ToolChoice::Mode(ToolChoiceMode::Required)) => true,
        Some(ToolChoice::Allowed(AllowedToolChoice::AllowedTools { allowed_tools })) => {
            allowed_tools.mode == AllowedToolMode::Required
        }
        _ => false,
    }
}

impl Params {
    pub fn new(
        request: &Request,
        policy: &Policy,
        banned_tokens: Arc<[u32]>,
    ) -> Result<Self, RenderError> {
        use effort::Effort as Level;

        let effort = request.reasoning_effort.as_deref().map(effort::parse);
        let thinking = request
            .thinking
            .map_or(effort != Some(Level::Disabled), |spec| {
                spec.kind != ThinkingKind::Disabled
            });
        if thinking && policy.official_strict_required_in_thinking && requires_tool(request) {
            return Err(RenderError::new(
                "invalid_tool_choice",
                Some("tool_choice".into()),
                "Required or named tool choice is unavailable in thinking mode",
            ));
        }
        let effort_budget = match effort {
            Some(Level::Minimal | Level::Low) => Effort::Low.budget(),
            Some(Level::Max | Level::Other("ultra")) => Effort::Max.budget(),
            Some(Level::Level(n)) => n,
            Some(_) => Effort::High.budget(),
            None => policy.default_effort.budget(),
        };
        let default = if !thinking {
            policy.default_chat_tokens
        } else if effort_budget == 100 {
            policy.default_max_effort_tokens
        } else {
            policy.default_thinking_tokens
        };

        let mut generation = crate::custom::generation::Sampling {
            default_tokens: default,
            max_tokens: policy.max_tokens,
            max_stop_strings: policy.max_stop_strings,
            max_top_logprobs: 20,
            temperature: 1.,
            top_p: 1.,
            banned_tokens,
        }
        .resolve(request)?;
        if thinking && policy.enforce_thinking_sampling {
            generation.temperature = 1.;
            generation.top_p = clamp(request.top_p, 1., 0.95, 1.);
        }
        let max_tokens = generation.max_tokens;
        generation.thinking_budget = (thinking && max_tokens > 1)
            .then(|| {
                request
                    .thinking_token_budget
                    .map(|budget| budget.clamp(1, i64::from(max_tokens) - 1) as u32)
            })
            .flatten();
        Ok(Self {
            thinking,
            effort_budget,
            generation,
        })
    }
}
