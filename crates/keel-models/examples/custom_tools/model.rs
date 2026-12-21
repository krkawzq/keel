use super::{deployment::Chat, output};
use keel_media::{MediaItem, Planner};
use keel_models::custom::{
    billing,
    generation::{self, Sampling},
    tokenize::ByteLevel,
    tools,
};
use keel_preprocess::{JobEncoder, JobParameters};
use keel_protocol::{
    AllowedToolChoice, AllowedToolMode, ApiError, PartKind, Request, Role, ThinkingKind,
    ToolCallKind, ToolChoice, ToolChoiceMode, ToolKind, ToolTable,
};
use keel_render::{
    ChunkClass, LiteralSet, Model, OutputParser, OutputSpec, Prepared, PromptBuilder, RenderError,
    ResponseFormatSpec, Tokenization, ToolChoiceSpec, codec::compile_local_schema, pyjson::PyJson,
};
use keel_tokenize::Tokenizer;
use std::{fs, path::Path};

pub const END: &str = "<end>";

pub fn load_tokenizer(dir: &Path) -> Result<(Tokenizer, u32), String> {
    let json = fs::read_to_string(dir.join("tokenizer.json")).map_err(|e| e.to_string())?;
    let tokenizer = Tokenizer::from_json(&json).map_err(|e| e.to_string())?;
    let eos = tokenizer.special_id(END).ok_or("missing <end> token")?;
    if eos != 256 {
        return Err("expected the example ByteLevel vocabulary followed by <end>".into());
    }
    Ok((tokenizer, eos))
}

pub struct ChatModel {
    id: String,
    tokenizer: ByteLevel,
    literals: LiteralSet,
    eos: u32,
    pub sampling: Sampling,
}

fn invalid(field: &str, message: &str) -> RenderError {
    RenderError::new("invalid_parameters", Some(field.into()), message)
}

impl ChatModel {
    pub fn load(dir: &Path, id: &str) -> Result<Self, String> {
        let (tokenizer, eos) = load_tokenizer(dir)?;
        let tokenizer = ByteLevel::new(tokenizer, [eos]);
        tokenizer.detokenizer().map_err(|e| e.to_string())?;
        Ok(Self {
            id: id.into(),
            tokenizer,
            literals: LiteralSet::new([END], "").map_err(|e| e.to_string())?,
            eos,
            sampling: Sampling::default(),
        })
    }

    pub fn prepare_with(
        &self,
        sampling: &Sampling,
        request: &Request,
        media: &[MediaItem],
    ) -> Result<Prepared, RenderError> {
        if !media.is_empty() || request.logprobs == Some(true) || request.top_logprobs.is_some() {
            return Err(invalid(
                "messages",
                "the mock supports text without logprobs",
            ));
        }
        let mut generation = sampling.clone().resolve(request)?;
        let mut output = OutputSpec {
            thinking: request
                .thinking
                .is_none_or(|t| t.kind != ThinkingKind::Disabled),
            ..Default::default()
        };
        let resolved = tools::resolve(request, |_| {})?;
        resolved.tools.apply(&mut generation, &mut output);
        // The shared resolver can fall back to Auto when no eligible tool exists.
        // A required allowlist must never expand to all declared functions.
        let required = match &request.tool_choice {
            Some(ToolChoice::Named(_) | ToolChoice::Mode(ToolChoiceMode::Required)) => true,
            Some(ToolChoice::Allowed(AllowedToolChoice::AllowedTools { allowed_tools })) => {
                allowed_tools.mode == AllowedToolMode::Required
            }
            _ => false,
        };
        if required && output.tool_choice != ToolChoiceSpec::Required {
            return Err(invalid("tool_choice", "required function is unavailable"));
        }

        let mut prompt = PromptBuilder::new(&self.literals);
        let table = ToolTable::new(request.tools.as_deref().unwrap_or_default());
        for (declaration, tool) in resolved.declarations.iter().zip(&output.effective_tools) {
            let index = table
                .by_model(&tool.model_name)
                .ok_or_else(|| invalid("tools", "unknown tool"))?;
            let ToolKind::Function { function } = &table.tools()[index].kind else {
                return Err(invalid("tools", "only functions are supported"));
            };
            if function.strict() == Some(true) && tool.validator.is_none() {
                return Err(invalid(
                    "tools",
                    "strict functions need a valid local parameters schema",
                ));
            }
            prompt.markup("Function: ");
            prompt.json(declaration, &PyJson::DEFAULT);
            prompt.markup("\n");
        }
        if let Some(format) = resolved.format {
            if let Some(ResponseFormatSpec::JsonSchema { schema, .. }) = &output.response_format {
                let value = serde_json::to_value(schema)
                    .map_err(|_| invalid("response_format", "invalid schema"))?;
                compile_local_schema(&value)
                    .map_err(|_| invalid("response_format", "expected a valid local schema"))?;
            }
            prompt.markup("Return JSON: ");
            prompt.json(&format, &PyJson::DEFAULT);
            prompt.markup("\n");
        }
        for message in &request.messages {
            prompt.markup(match message.role {
                Role::System | Role::Developer => "System: ",
                Role::User => "User: ",
                Role::Assistant => "Assistant: ",
                Role::Tool => "Tool: ",
            });
            if let Some(reasoning) = &message.reasoning_content {
                prompt.markup("<think>");
                prompt.text(reasoning);
                prompt.markup("</think>");
            }
            for part in &message.content {
                let PartKind::Text { text } = &part.kind else {
                    return Err(invalid("messages", "only text parts are supported"));
                };
                prompt.text(text);
            }
            for call in &message.tool_calls {
                let ToolCallKind::Function { function } = &call.kind else {
                    return Err(invalid("messages", "only function calls are supported"));
                };
                let args = keel_render::pyjson::loads_strict(&function.arguments)
                    .map_err(|_| invalid("messages", "invalid function arguments"))?;
                prompt.markup(r#"<tool_call>{"name":"#);
                prompt.text(&serde_json::json!(function.name).to_string());
                prompt.markup(r#","arguments":"#);
                prompt.json(&args, &PyJson::DEFAULT);
                prompt.markup("}</tool_call>");
            }
            prompt.markup("\n");
            prompt.cut(ChunkClass::Session);
        }
        prompt.markup("Assistant: ");
        Ok(Prepared {
            prompt: prompt.finish(),
            generation,
            output,
        })
    }
}

impl Model for ChatModel {
    fn id(&self) -> &str {
        &self.id
    }
    fn planner(&self) -> Option<&dyn Planner> {
        None
    }
    fn tokenization(&self) -> &dyn Tokenization {
        &self.tokenizer
    }
    fn output(&self, spec: &OutputSpec) -> Box<dyn OutputParser> {
        output::parser(spec, self.eos)
    }
    fn prepare(&self, req: &Request, media: &[MediaItem]) -> Result<Prepared, RenderError> {
        self.prepare_with(&self.sampling, req, media)
    }
}

impl JobEncoder for ChatModel {
    fn context_limit(&self) -> u32 {
        4096
    }
    fn billing_identity(&self, request: &Request) -> keel_router::BillingIdentity {
        billing::identity(<Chat as keel_serving::Profile>::NAMESPACE, request)
    }
    fn prepare_usage(
        &self,
        job: &keel_router::PreprocessedJob,
        hint: &[u8],
    ) -> Option<(keel_router::PageKey, Vec<keel_router::PageKey>)> {
        billing::prepare_keys(<Chat as keel_serving::Profile>::NAMESPACE, job, hint)
    }
    fn job_parameters(
        &self,
        request: &Request,
        prepared: &mut Prepared,
        input_tokens: u32,
        max_context: u32,
        extra_stop_ids: &[u32],
    ) -> Result<JobParameters, ApiError> {
        let budget =
            generation::output_budget(prepared.generation.max_tokens, input_tokens, max_context)?;
        // The scripted engine has no constraint decoder. The parser validates its output.
        generation::job_with_options(
            request,
            prepared,
            budget,
            self.eos,
            extra_stop_ids,
            &Default::default(),
        )
    }
}
