//! Text-only model with caller-defined template and common generation controls.
use super::{billing, config::Profile};
use keel_media::{MediaItem, Planner};
use keel_preprocess::generation;
use keel_preprocess::{JobEncoder, JobParameters};
use keel_protocol::{ApiError, Request, ResponseFormat, ThinkingKind};
use keel_render::{
    LiteralSet, Model, OutputParser, OutputSpec, Prepared, PromptBuilder, RenderError, Tokenization,
};
use keel_render::{generation::Sampling, output::TextOutput, tokenize::ByteLevel};
use keel_tokenize::Tokenizer;
use std::{marker::PhantomData, sync::Arc};

pub type Template =
    dyn Fn(&Request, &mut PromptBuilder<'_>) -> Result<(), RenderError> + Send + Sync;

pub struct TextModel<D: Profile> {
    id: String,
    context: u32,
    ends: Arc<[(u32, String)]>,
    end_ids: Vec<u32>,
    literals: LiteralSet,
    pub tokenization: ByteLevel,
    pub sampling: Sampling,
    render: Box<Template>,
    profile: PhantomData<D>,
}
impl<D: Profile> TextModel<D> {
    pub fn prepare_with(
        &self,
        sampling: &Sampling,
        request: &Request,
        media: &[MediaItem],
    ) -> Result<Prepared, RenderError> {
        if !media.is_empty()
            || request.tools.as_ref().is_some_and(|t| !t.is_empty())
            || request.tool_choice.is_some()
            || request
                .thinking
                .is_some_and(|spec| spec.kind != ThinkingKind::Disabled)
            || request.reasoning_effort.is_some()
            || request.thinking_token_budget.is_some()
            || request.min_p.is_some()
            || request.logprobs == Some(true)
            || request.top_logprobs.is_some()
            || !matches!(request.response_format, None | Some(ResponseFormat::Text))
            || !sampling.banned_tokens.is_empty()
        {
            return Err(RenderError::new(
                "unsupported_parameters",
                None,
                "expected plain text and common engine sampling fields",
            ));
        }
        let generation = sampling.clone().resolve(request)?;
        let mut prompt = PromptBuilder::new(&self.literals);
        (self.render)(request, &mut prompt)?;
        Ok(Prepared {
            prompt: prompt.finish(),
            generation,
            output: OutputSpec::default(),
        })
    }
    /// The first terminal is the engine EOS. Further terminals are stop IDs.
    pub fn new(
        id: &str,
        tokenizer: Tokenizer,
        context: u32,
        terminals: &[&str],
        render: impl Fn(&Request, &mut PromptBuilder<'_>) -> Result<(), RenderError>
        + Send
        + Sync
        + 'static,
    ) -> Result<Self, String> {
        if id.is_empty() || context == 0 || terminals.is_empty() || terminals.contains(&"") {
            return Err("text model requires an id, context and terminal spellings".into());
        }
        let ends = terminals
            .iter()
            .map(|&s| {
                let token = tokenizer
                    .special_id(s)
                    .ok_or_else(|| format!("missing terminal token {s:?}"))?;
                Ok((token, s.to_string()))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let end_ids: Vec<_> = ends.iter().map(|(id, _)| *id).collect();
        let tokenization = ByteLevel::new(tokenizer, end_ids.clone());
        tokenization.detokenizer().map_err(|e| e.to_string())?;
        Ok(Self {
            id: id.into(),
            context,
            ends: ends.into(),
            end_ids,
            literals: LiteralSet::new(terminals.iter().copied(), "").map_err(|e| e.to_string())?,
            tokenization,
            sampling: Sampling::default(),
            render: Box::new(render),
            profile: PhantomData,
        })
    }
}
impl<D: Profile> Model for TextModel<D> {
    fn id(&self) -> &str {
        &self.id
    }
    fn prepare(&self, request: &Request, media: &[MediaItem]) -> Result<Prepared, RenderError> {
        self.prepare_with(&self.sampling, request, media)
    }

    fn tokenization(&self) -> &dyn Tokenization {
        &self.tokenization
    }
    fn planner(&self) -> Option<&dyn Planner> {
        None
    }
    fn output(&self, _: &OutputSpec) -> Box<dyn OutputParser> {
        Box::new(TextOutput::new(self.ends.clone()))
    }
}
impl<D: Profile> JobEncoder for TextModel<D> {
    fn context_limit(&self) -> u32 {
        self.context
    }
    fn billing_identity(&self, request: &Request) -> keel_router::BillingIdentity {
        billing::identity(D::NAMESPACE, request)
    }
    fn prepare_usage(
        &self,
        job: &keel_router::PreprocessedJob,
        hint: &[u8],
    ) -> Option<(keel_router::PageKey, Vec<keel_router::PageKey>)> {
        billing::prepare_keys(D::NAMESPACE, job, hint)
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
        let stops = &self.end_ids[1..];
        let combined;
        let ids = if stops.is_empty() {
            extra_stop_ids
        } else if extra_stop_ids.is_empty() {
            stops
        } else {
            combined = [stops, extra_stop_ids].concat();
            &combined[..]
        };
        generation::job(request, prepared, budget, self.end_ids[0], ids)
    }
}
