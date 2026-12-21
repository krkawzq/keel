//! Optional adapter for models using keel-render and the Gateway preprocess pool.
pub mod generation;
pub mod image;
mod observation;
mod program;
pub use keel_constraints::pool::PoolConfig;
pub mod worker;
use bytes::Bytes;
use image::{ImageMetadata, block_on_timeout, decode_stashed_media};
use keel_engine_protocol::SamplingParams;
use keel_gateway::preprocess::{PreprocessFinish, PreprocessStep};
use keel_gateway::{
    DecodeMediaReply, DecodeMediaReq, MediaStash, PreprocessError, PreprocessHandler,
    PreprocessInput, PreprocessOutcome,
};
use keel_link::ProcName;
use keel_media::{FetchOptions, Fetcher, Limits, MediaItem};
use keel_multithread::{Group, JoinError, Lane, Pool};
use keel_protocol::{ApiError, Request, SaltConfig, Surface, convert};
use keel_render::{Generation, Model, Prepared};
use keel_router::{
    BillSalt, BillingIdentity, MediaBlobRef, MediaSpanInput, PreprocessedJob, ReqId,
};
use keel_scheduling::prefix::{CacheDomain as Domain, KeySalt, MediaInput, page_keys};
use keel_tokenize::{ChunkStore, Inflight, Parts, SharedChunkStore, SharedStats, tokenize};
use parking_lot::RwLock;
use std::{sync::Arc, time::Duration};

pub struct JobParameters {
    pub max_new_tokens: u32,
    pub engine_extra: Vec<u8>,
    pub output_init: Vec<u8>,
    pub sampling: SamplingParams,
    pub policy_meta: Vec<u8>,
}

pub trait JobEncoder: Model + 'static {
    fn tokenizer_id(&self) -> Option<String> {
        None
    }
    /// Digest any model-specific identity without exposing it as scheduling metadata.
    fn billing_identity(&self, _request: &Request) -> BillingIdentity {
        BillingIdentity::Missing
    }

    /// Logical keys are optional and must not modify inputs to execution.
    fn prepare_usage(
        &self,
        _job: &PreprocessedJob,
        _hint: &[u8],
    ) -> Option<(keel_router::PageKey, Vec<keel_router::PageKey>)> {
        None
    }

    fn context_limit(&self) -> u32;
    fn job_parameters(
        &self,
        request: &Request,
        prepared: &mut Prepared,
        input_tokens: u32,
        max_context: u32,
        extra_stop_ids: &[u32],
    ) -> Result<JobParameters, ApiError>;
}
/// Converts model-resolved [`Generation`] controls into engine-wire [`SamplingParams`],
/// always including `eos_token_id` and deduplicating all stop token IDs in order.
pub fn generation_to_sampling(
    generation: &Generation,
    eos_token_id: u32,
    extra_stop_ids: &[u32],
) -> SamplingParams {
    let mut stop_token_ids = Vec::with_capacity(1 + extra_stop_ids.len());
    stop_token_ids.push(eos_token_id);
    for &id in extra_stop_ids {
        if !stop_token_ids.contains(&id) {
            stop_token_ids.push(id);
        }
    }

    // `SamplingParams` uses -1 for disabled top-k; extended fields are passed via `JobParameters::engine_extra`.
    let top_k = generation
        .top_k
        .filter(|&k| k > 0)
        .map_or(-1, |k| k.min(i32::MAX as u32) as i32);

    SamplingParams {
        temperature: generation.temperature,
        top_p: generation.top_p,
        top_k,
        repetition_penalty: generation.repetition_penalty.unwrap_or(1.0),
        presence_penalty: generation.presence_penalty,
        frequency_penalty: generation.frequency_penalty,
        seed: generation.seed.unwrap_or(0),
        eos_token: Some(eos_token_id),
        stop_token_ids,
    }
}

const DEFAULT_MEDIA_FETCH_TIMEOUT: Duration = Duration::from_secs(15);

/// A model may capture validated generation settings in a request-local renderer.
pub type PrepareRequest =
    dyn Fn(&Request, &[MediaItem]) -> Result<Prepared, keel_render::RenderError> + Send + Sync;

/// A consistent input policy for the entire request, including staged encoding.
#[derive(Clone)]
pub struct InputPolicy {
    pub prepare: Option<Arc<PrepareRequest>>,
    pub media_limits: Limits,
    pub fetch_options: FetchOptions,
    pub media_fetch_timeout: Duration,
    pub media_url_text_fallback: bool,
    pub max_context_length: u32,
    pub extra_stop_ids: Arc<[u32]>,
}

/// Shared input conversion, chunk encoding, deferred media and prefix key handling.
pub struct ModelPreprocessor<M: JobEncoder> {
    live: RwLock<Option<Arc<InputPolicy>>>,
    programs: Option<Arc<program::Programs>>,
    model: Arc<M>,
    domain: RwLock<Domain>,
    worker_proc: ProcName,
    media_limits: Limits,
    media_fetcher: Option<Arc<dyn Fetcher>>,
    media_fetch_timeout: Duration,
    media_url_text_fallback: bool,
    fetch_options: Option<FetchOptions>,
    salt_config: SaltConfig,
    chunk_store: Option<Arc<SharedChunkStore>>,
    inflight: Arc<Inflight>,
    pool: Pool,
    lane: Lane,
    extra_stop_ids: Vec<u32>,
    max_context_length: Option<u32>,
}

impl<M: JobEncoder> ModelPreprocessor<M> {
    pub fn new(
        model: Arc<M>,
        domain: Domain,
        worker_proc: ProcName,
        pool: Pool,
        lane: Lane,
    ) -> Self {
        Self {
            model,
            domain: RwLock::new(domain),
            live: RwLock::new(None),
            programs: None,
            worker_proc,
            media_limits: Limits::default(),
            media_fetcher: None,
            media_url_text_fallback: false,
            media_fetch_timeout: DEFAULT_MEDIA_FETCH_TIMEOUT,
            fetch_options: None,
            salt_config: SaltConfig::default(),
            chunk_store: None,
            inflight: Arc::new(Inflight::default()),
            pool,
            lane,
            extra_stop_ids: Vec::new(),
            max_context_length: None,
        }
    }

    /// Return compiler pressure without exposing request content.
    pub fn compiler_stats(&self) -> Option<keel_constraints::compiler::CompilerStats> {
        self.programs.as_ref().map(|p| p.pool.stats())
    }

    /// Overrides the effective maximum context length (prompt + completion tokens) used for
    /// admission validation; defaults to `model.context_limit()`.
    pub fn with_max_context_length(mut self, max_context_length: u32) -> Self {
        self.max_context_length = Some(max_context_length);
        self
    }

    pub fn set_input_policy(&self, mut policy: InputPolicy) {
        let limit = self.context_limit();
        if policy.max_context_length == 0 {
            policy.max_context_length = limit;
        } else if limit != 0 {
            policy.max_context_length = policy.max_context_length.min(limit);
        }
        *self.live.write() = Some(Arc::new(policy));
    }

    pub fn chunk_store(&self) -> Option<&SharedChunkStore> {
        self.chunk_store.as_deref()
    }

    pub fn effective_context_length(&self) -> u32 {
        self.live
            .read()
            .as_ref()
            .map_or_else(|| self.context_limit(), |p| p.max_context_length)
    }
    fn context_limit(&self) -> u32 {
        match self.max_context_length {
            Some(limit) if limit > 0 => {
                let model_limit = self.model.context_limit();
                if model_limit > 0 {
                    limit.min(model_limit)
                } else {
                    limit
                }
            }
            _ => self.model.context_limit(),
        }
    }

    pub fn with_media_limits(mut self, media_limits: Limits) -> Self {
        self.media_limits = media_limits;
        self
    }

    /// Installs an async remote media [`Fetcher`] used when requests reference URL or file_id images.
    ///
    /// Note: remote fetch futures are driven synchronously on `keel-multithread` worker threads
    /// without an external Tokio reactor, so fetchers must either complete synchronously or wake
    /// via their own driver threads.
    pub fn with_media_fetcher(mut self, fetcher: Arc<dyn Fetcher>) -> Self {
        self.media_fetcher = Some(fetcher);
        self
    }

    /// Configures the upper bound spent waiting for remote media fetching per request.
    pub fn with_media_fetch_timeout(mut self, timeout: Duration) -> Self {
        self.media_fetch_timeout = timeout;
        self
    }

    /// Render unavailable HTTP(S) images as text links in the prompt.
    pub fn with_media_url_text_fallback(mut self, enabled: bool) -> Self {
        self.media_url_text_fallback = enabled;
        self
    }

    /// Configures remote media fetch policy (concurrency, image cap, and SSRF allowlists).
    pub fn with_fetch_options(mut self, options: FetchOptions) -> Self {
        self.fetch_options = Some(options);
        self
    }

    /// Configures body-field salt derivation used when HTTP headers do not override tenant/billing salt.
    pub fn with_salt_config(mut self, salt_config: SaltConfig) -> Self {
        self.salt_config = salt_config;
        self
    }

    /// Enables the cluster chunk token cache on this worker. The cache is shared by all
    /// requests and is not partitioned by tenant: chunk keys depend only on the tokenizer
    /// fingerprint and chunk content.
    pub fn with_chunk_store(mut self, store: Arc<SharedChunkStore>) -> Self {
        self.chunk_store = Some(store);
        self
    }

    pub fn chunk_cache_stats(&self) -> Option<SharedStats> {
        self.chunk_store.as_ref().map(|s| s.stats())
    }

    pub fn with_extra_stop_ids(mut self, extra_stop_ids: Vec<u32>) -> Self {
        self.extra_stop_ids = extra_stop_ids;
        self
    }

    pub fn model(&self) -> &Arc<M> {
        &self.model
    }

    pub fn domain(&self) -> Domain {
        self.domain.read().clone()
    }

    /// Dynamically updates `cache_compat` in the active cache domain (for example after syncing
    /// engine compatibility tags from Router `CLUSTER_INFO`).
    pub fn set_cache_compat(&self, cache_compat: u128) {
        self.domain.write().cache_compat = cache_compat;
    }

    /// Returns the active cache domain's `cache_compat` tag.
    pub fn cache_compat(&self) -> u128 {
        self.domain.read().cache_compat
    }

    /// Replaces the active cache domain (compat tag, page size, and KV kind list).
    pub fn set_domain(&self, domain: Domain) {
        *self.domain.write() = domain;
    }

    pub fn worker_proc(&self) -> &str {
        &self.worker_proc
    }

    pub fn media_limits(&self) -> Limits {
        self.live
            .read()
            .as_ref()
            .map_or(self.media_limits, |p| p.media_limits)
    }

    pub fn salt_config(&self) -> &SaltConfig {
        &self.salt_config
    }

    fn effective_fetch_options(&self) -> FetchOptions {
        let mut opts = self.fetch_options.unwrap_or_else(|| FetchOptions {
            max_images: self.media_limits.max_images,
            ..FetchOptions::default()
        });
        opts.max_images = opts.max_images.min(self.media_limits.max_images);
        opts
    }

    /// Decodes a stashed image blob directly using its stored [`ImageMetadata`].
    pub fn decode_stashed_media(
        &self,
        req: &DecodeMediaReq,
        stash: &MediaStash,
    ) -> Result<DecodeMediaReply, PreprocessError> {
        decode_stashed_media(req, stash)
    }
}

struct StashCleanupGuard<'a> {
    stash: &'a MediaStash,
    req_id: ReqId,
    armed: bool,
}

impl<'a> StashCleanupGuard<'a> {
    fn new(stash: &'a MediaStash, req_id: ReqId) -> Self {
        Self {
            stash,
            req_id,
            armed: false,
        }
    }

    fn arm(&mut self) {
        self.armed = true;
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for StashCleanupGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.stash.remove_req(self.req_id);
        }
    }
}

struct PreparedInput {
    observation: observation::Preparation,
    policy: Option<Arc<InputPolicy>>,
    input: PreprocessInput,
    incoming: keel_protocol::Incoming,
    media_items: Vec<MediaItem>,
    prepared: keel_render::Prepared,
}

fn tokenize_error(error: keel_tokenize::Error) -> ApiError {
    match error {
        keel_tokenize::Error::Cancelled | keel_tokenize::Error::Join(JoinError::Cancelled) => {
            ApiError::cancelled(error.to_string())
        }
        other => ApiError::internal("tokenize_error", other.to_string()),
    }
}

impl<M: JobEncoder> ModelPreprocessor<M> {
    fn preprocess_inner(
        &self,
        input: PreprocessInput,
        stash: &MediaStash,
        worker_proc: &str,
        worker_ep: &str,
        worker_link_addr: Option<&str>,
    ) -> Result<PreprocessOutcome, PreprocessError> {
        let work = self.prepare_input(input)?;
        let expander = self.model.tokenization().media_expander(&work.media_items);
        let group = Group::current()
            .filter(|group| group.lane() == &self.lane)
            .unwrap_or_else(|| self.pool.group(&self.lane));
        let tokens = tokenize(
            &work.prepared.prompt,
            &self.parts(),
            expander.as_ref(),
            &group,
        )
        .map_err(tokenize_error)?;
        drop(expander);
        let outcome = self.finish_input(
            work,
            tokens,
            stash,
            worker_proc,
            worker_ep,
            worker_link_addr,
        )?;
        match &self.programs {
            Some(programs) => programs.blocking(outcome, stash),
            None => Ok(outcome),
        }
    }

    fn prepare_input(&self, mut input: PreprocessInput) -> Result<PreparedInput, ApiError> {
        let mut observation = observation::Preparation::begin(&input);
        let header_refs: Vec<(&str, &str)> = input
            .headers
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let mut incoming =
            convert(input.surface, &input.body, &header_refs).map_err(ApiError::from)?;
        drop(std::mem::take(&mut input.body));
        drop(std::mem::take(&mut input.headers));
        observation.next();
        let policy = self.live.read().clone();
        let media_items = self.prepare_media(&mut incoming.request, policy.as_deref())?;
        observation.next();
        let prepared = match policy.as_ref().and_then(|p| p.prepare.as_ref()) {
            Some(prepare) => prepare(&incoming.request, &media_items),
            None => self.model.prepare(&incoming.request, &media_items),
        }
        .map_err(|e| ApiError::bad_request(e.code, e.message).with_optional_param(e.path))?;
        if !prepared.prompt.media.is_empty() {
            let context = if input.surface == Surface::CountTokens {
                0
            } else {
                policy
                    .as_ref()
                    .map_or_else(|| self.context_limit(), |p| p.max_context_length)
            };
            image::validate_slots(&prepared.prompt.media, &media_items, context)?;
        }
        observation.next();
        Ok(PreparedInput {
            observation,
            policy,
            input,
            incoming,
            media_items,
            prepared,
        })
    }

    fn parts(&self) -> Parts<'_> {
        let tokenization = self.model.tokenization();
        Parts {
            tokenizer: tokenization.tokenizer(),
            policy: tokenization.policy(),
            store: self.chunk_store.as_deref().map(|s| s as &dyn ChunkStore),
            inflight: Some(self.inflight.as_ref()),
            encode_per_kib: None,
        }
    }

    fn finish_input(
        &self,
        work: PreparedInput,
        tokenized: keel_tokenize::Tokens,
        stash: &MediaStash,
        worker_proc: &str,
        worker_ep: &str,
        worker_link_addr: Option<&str>,
    ) -> Result<PreprocessOutcome, PreprocessError> {
        let PreparedInput {
            mut observation,
            policy,
            input,
            incoming,
            mut prepared,
            media_items,
        } = work;
        observation.next();
        let input_tokens = u32::try_from(tokenized.ids.len()).map_err(|_| {
            ApiError::context_length_exceeded("tokenized prompt length exceeds u32")
        })?;

        if input.surface == Surface::CountTokens {
            observation.finish();
            return Ok(PreprocessOutcome::CountTokens { input_tokens });
        }

        let max_context = policy
            .as_ref()
            .map_or_else(|| self.context_limit(), |p| p.max_context_length);
        let JobParameters {
            max_new_tokens,
            engine_extra,
            output_init,
            sampling,
            policy_meta,
        } = self.model.job_parameters(
            &incoming.request,
            &mut prepared,
            input_tokens,
            max_context,
            policy.as_ref().map_or(self.extra_stop_ids.as_slice(), |p| {
                p.extra_stop_ids.as_ref()
            }),
        )?;
        let mut envelope = incoming.envelope;
        envelope.context_window_capped = max_context > 0
            && input_tokens < max_context
            && prepared.generation.max_tokens > max_context - input_tokens
            && max_new_tokens == max_context - input_tokens;
        let effective_proc = if worker_proc.is_empty() {
            self.worker_proc.clone()
        } else {
            worker_proc.to_owned()
        };
        let effective_ep = worker_ep.to_owned();
        let effective_link_addr = worker_link_addr
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        let mut cleanup = StashCleanupGuard::new(stash, input.req_id);
        let mut media_blobs = Vec::with_capacity(media_items.len());
        for item in &media_items {
            let meta_bytes = ImageMetadata::from_item(item)
                .to_bytes()
                .map_err(|e| ApiError::internal("media_meta_encode", e))?;
            let compressed_bytes = item.bytes.len() as u64;
            let (width, height) = item.plan.transform.target;
            let blob_id = stash.insert_for_tier(
                input.tier.as_str(),
                input.req_id,
                item.id.0,
                item.bytes.clone(),
                meta_bytes,
                u64::from(width) * u64::from(height),
            )?;
            cleanup.arm();
            media_blobs.push(MediaBlobRef {
                worker_proc: effective_proc.clone(),
                worker_ep: effective_ep.clone(),
                worker_link_addr: effective_link_addr.clone(),
                blob_id,
                media_id: item.id.0,
                compressed_bytes,
                target_width: item.plan.transform.target.0,
                target_height: item.plan.transform.target.1,
                grid_h: u16::try_from(item.plan.grid.0).map_err(|_| {
                    ApiError::bad_request("invalid_media_plan", "grid height exceeds u16")
                })?,
                grid_w: u16::try_from(item.plan.grid.1).map_err(|_| {
                    ApiError::bad_request("invalid_media_plan", "grid width exceeds u16")
                })?,
            });
        }

        let mut media_spans = Vec::with_capacity(tokenized.media.len());
        let mut engine_media = Vec::with_capacity(tokenized.media.len());
        for span in &tokenized.media {
            let item = media_items.get(span.item).ok_or_else(|| {
                PreprocessError::internal(
                    "invalid_media_span",
                    format!("tokenized media span references missing item {}", span.item),
                )
            })?;
            let start_token = u32::try_from(span.tokens.start).map_err(|_| {
                PreprocessError::bad_request("prompt_too_long", "media span start exceeds u32")
            })?;
            let end_token = u32::try_from(span.tokens.end).map_err(|_| {
                PreprocessError::bad_request("prompt_too_long", "media span end exceeds u32")
            })?;
            media_spans.push(MediaSpanInput {
                start_token,
                end_token,
                media_id: item.id.0,
            });
            engine_media.push(MediaInput {
                span: (start_token, end_token),
                digest: item.id.0,
            });
        }

        // Preserve explicit HTTP header precedence; fall back to body-derived cache/billing salts.
        let derived_salts = self.salt_config.derive(&incoming.request, &[]);
        let tenant = if !input.tenant.is_empty() {
            input.tenant
        } else if let Some(physical) = derived_salts.physical {
            physical.to_vec()
        } else {
            Vec::new()
        };
        let billing = match input.billing {
            BillingIdentity::Missing => derived_salts
                .billing
                .map(|salt| BillingIdentity::Explicit(BillSalt(salt)))
                .unwrap_or_else(|| self.model.billing_identity(&incoming.request)),
            supplied => supplied,
        };

        let domain = self.domain();
        let shared_page_keys = !tenant.is_empty()
            && input.key_hints.physical == keel_router::PhysicalNamespace::Shared;
        let key_tenant = if shared_page_keys {
            &[][..]
        } else {
            tenant.as_slice()
        };
        let mut keys = Vec::new();
        if domain.page_tokens > 0 {
            page_keys(
                &KeySalt::new(&domain, key_tenant),
                &tokenized.ids,
                &engine_media,
                &mut keys,
            );
        }
        let mut job = PreprocessedJob {
            trace_id: input.trace_id,
            tokenizer_id: self.model.tokenizer_id(),
            usage_keys: Vec::new(),
            usage_seed: None,
            shared_page_keys,
            cache_domain: (domain.page_tokens > 0).then_some(domain),
            req_id: input.req_id,
            model_id: self.model.id().to_owned(),
            tier: input.tier,
            priority: input.priority,
            tenant,
            billing,
            tokens: tokenized.ids,
            page_keys: keys,
            media_spans,
            media_blobs,
            sampling,
            max_new_tokens,
            stop_strings: prepared.generation.stop,
            stream: incoming.request.stream.unwrap_or(false),
            include_usage: incoming
                .request
                .stream_options
                .as_ref()
                .and_then(|o| o.include_usage)
                .unwrap_or(false),
            logprobs: prepared.generation.logprobs,
            envelope,
            engine_extra: engine_extra.into(),
            output_init,
            policy_meta,
            ingress: input.ingress,
        };

        if let Some((seed, keys)) = self.model.prepare_usage(&job, &input.key_hints.usage) {
            job.usage_seed = Some(seed);
            job.usage_keys = keys;
        }
        observation.finish();
        cleanup.disarm();
        Ok(PreprocessOutcome::Job(Box::new(job)))
    }
}

impl<M: JobEncoder> ModelPreprocessor<M> {
    fn assemble_prompt(
        self: Arc<Self>,
        input: PreprocessInput,
        stash: Arc<MediaStash>,
        worker_proc: Arc<String>,
        worker_ep: Arc<String>,
        link_addr: Option<Arc<String>>,
    ) -> Result<PreprocessStep, PreprocessError> {
        let group = Group::current().ok_or_else(|| {
            ApiError::internal("preprocess_worker", "preprocessing requires a pool worker")
        })?;
        let mut work = self.prepare_input(input)?;
        let plan = keel_tokenize::plan(&work.prepared.prompt, &self.parts(), &group)
            .map_err(tokenize_error)?;
        let model = self.model.clone();
        let finish = move |work: PreparedInput, plan: &keel_tokenize::Plan, encoded| {
            let group = Group::current().ok_or_else(|| {
                ApiError::internal("preprocess_worker", "assembly requires a pool worker")
            })?;
            let expander = self.model.tokenization().media_expander(&work.media_items);
            let tokens = keel_tokenize::assemble(
                plan,
                encoded,
                &work.prepared.prompt,
                &self.parts(),
                expander.as_ref(),
                &group,
            )
            .map_err(tokenize_error)?;
            drop(expander);
            self.finish_input(
                work,
                tokens,
                &stash,
                &worker_proc,
                &worker_ep,
                link_addr.as_deref().map(String::as_str),
            )
        };

        // Hot single-unit requests finish without a round trip to the reactor.
        if plan.units() == 0 && !plan.has_pending() {
            return finish(work, &plan, Vec::new()).map(PreprocessStep::Ready);
        }

        let plan = Arc::new(plan);
        let prompt = Arc::new(std::mem::take(&mut work.prepared.prompt));
        let units = plan.clone();
        let text = prompt.clone();
        let batch = group.spawn_batch(0..plan.units(), move |index| {
            let group = Group::current().expect("batch worker");
            keel_tokenize::encode_unit(
                &units,
                index,
                model.tokenization().tokenizer(),
                &text,
                &group,
            )
        });
        Ok(PreprocessStep::Wait(Box::pin(async move {
            let encoded = batch.await;
            if !group.is_cancelled()
                && plan.has_pending()
                && encoded
                    .as_ref()
                    .is_ok_and(|items| items.iter().all(Result::is_ok))
            {
                plan.wait_pending(keel_runtime::sleep_until).await;
            }
            let assemble: PreprocessFinish = Box::new(move || {
                let encoded = encoded
                    .map_err(|e| tokenize_error(e.into()))?
                    .into_iter()
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(tokenize_error)?;
                work.prepared.prompt = Arc::try_unwrap(prompt).map_err(|_| {
                    ApiError::internal("tokenize_error", "encode still holds the prompt")
                })?;
                finish(work, &plan, encoded)
            });
            assemble
        })))
    }
}

impl<M: JobEncoder> PreprocessHandler for ModelPreprocessor<M> {
    fn compiler_pressure(&self) -> Option<keel_gateway::preprocess::CompilerPressure> {
        let stats = self.programs.as_ref()?.pool.try_stats()?;
        Some(keel_gateway::preprocess::CompilerPressure {
            workers: stats.workers as u32,
            running: stats.running as u32,
            queued: stats.queued as u32,
            recovering: stats.recovering as u32,
        })
    }

    fn release_program(&self, req_id: ReqId, trace_id: u128) {
        if let Some(programs) = &self.programs {
            programs.release(req_id, trace_id);
        }
    }

    fn start_preprocess(
        self: Arc<Self>,
        input: PreprocessInput,
        stash: Arc<MediaStash>,
        worker_proc: Arc<String>,
        worker_ep: Arc<String>,
        link_addr: Option<Arc<String>>,
    ) -> Result<PreprocessStep, PreprocessError> {
        let Some(programs) = self.programs.clone() else {
            return self.assemble_prompt(input, stash, worker_proc, worker_ep, link_addr);
        };
        let group = Group::current().ok_or_else(|| {
            ApiError::internal("preprocess_worker", "preprocessing requires a pool worker")
        })?;
        let phase =
            self.assemble_prompt(input, stash.clone(), worker_proc, worker_ep, link_addr)?;
        programs.deferred(phase, stash, group)
    }

    fn preprocess(
        &self,
        input: PreprocessInput,
        stash: &MediaStash,
        worker_proc: &str,
    ) -> Result<PreprocessOutcome, PreprocessError> {
        self.preprocess_with_target(input, stash, worker_proc, "", None)
    }

    fn preprocess_with_ep(
        &self,
        input: PreprocessInput,
        stash: &MediaStash,
        worker_proc: &str,
        worker_ep: &str,
    ) -> Result<PreprocessOutcome, PreprocessError> {
        self.preprocess_with_target(input, stash, worker_proc, worker_ep, None)
    }

    fn preprocess_with_target(
        &self,
        input: PreprocessInput,
        stash: &MediaStash,
        worker_proc: &str,
        worker_ep: &str,
        worker_link_addr: Option<&str>,
    ) -> Result<PreprocessOutcome, PreprocessError> {
        self.preprocess_inner(input, stash, worker_proc, worker_ep, worker_link_addr)
    }

    fn decode_media(
        &self,
        media_id: [u8; 16],
        compressed: &[u8],
        req: &DecodeMediaReq,
    ) -> Result<DecodeMediaReply, PreprocessError> {
        self.decode_media_bytes(media_id, Bytes::copy_from_slice(compressed), &[], req)
    }

    fn decode_media_with_meta(
        &self,
        media_id: [u8; 16],
        compressed: &[u8],
        meta: &[u8],
        req: &DecodeMediaReq,
    ) -> Result<DecodeMediaReply, PreprocessError> {
        self.decode_media_bytes(media_id, Bytes::copy_from_slice(compressed), meta, req)
    }

    fn decode_media_bytes(
        &self,
        media_id: [u8; 16],
        compressed: Bytes,
        meta: &[u8],
        req: &DecodeMediaReq,
    ) -> Result<DecodeMediaReply, PreprocessError> {
        let start = std::time::Instant::now();
        let result = self.decode_image(media_id, compressed, meta, req);
        let elapsed = start.elapsed();
        keel_observability::observe("media_decode_duration_seconds", elapsed.as_secs_f64());
        let event = keel_observability::Event::new("preprocess", "media.decoded")
            .req(req.req_id.0)
            .label("stage", "media")
            .duration("duration_us", elapsed);
        match &result {
            Err(e) => event.warn().label("error_kind", e.kind.default_code()),
            Ok(_) => event.detail(),
        }
        .emit();
        result
    }
}

/// Configuration for assembling a [`ModelPreprocessor`] with an optional remote
/// media [`Fetcher`] implementation.
///
/// With no fetcher, inline images work and remote references fail by default.
/// `media_url_text_fallback` allows HTTP(S) links as text without enabling network access.
#[derive(Clone)]
pub struct PreprocessConfig {
    pub constraint_pool: Option<PoolConfig>,
    pub media_fetcher: Option<Arc<dyn Fetcher>>,
    pub media_fetch_timeout: Duration,
    pub media_url_text_fallback: bool,
    pub fetch_options: FetchOptions,
    pub media_limits: Limits,
    pub max_context_length: Option<u32>,
    pub chunk_store: Option<Arc<SharedChunkStore>>,
}

impl Default for PreprocessConfig {
    fn default() -> Self {
        Self {
            constraint_pool: None,
            media_fetcher: None,
            media_url_text_fallback: false,
            media_fetch_timeout: Duration::from_secs(15),
            fetch_options: FetchOptions::default(),
            media_limits: Limits::default(),
            max_context_length: None,
            chunk_store: None,
        }
    }
}

/// Builds a [`ModelPreprocessor`] applying the pluggable remote media fetcher,
/// fetch limits/options, context cap, and optional cluster chunk token cache.
pub fn build_handler<M: JobEncoder>(
    model: Arc<M>,
    domain: Domain,
    worker_proc: ProcName,
    pool: Pool,
    lane: Lane,
    cfg: PreprocessConfig,
    transport: Option<(&Arc<keel_transport::Fabric>, &str)>,
) -> Result<ModelPreprocessor<M>, String> {
    let mut handler = ModelPreprocessor::new(model, domain, worker_proc, pool, lane)
        .with_media_limits(cfg.media_limits)
        .with_media_fetch_timeout(cfg.media_fetch_timeout)
        .with_media_url_text_fallback(cfg.media_url_text_fallback)
        .with_fetch_options(cfg.fetch_options);
    if let Some(fetcher) = cfg.media_fetcher {
        handler = handler.with_media_fetcher(fetcher);
    }
    if let Some(max_ctx) = cfg.max_context_length {
        handler = handler.with_max_context_length(max_ctx);
    }
    if let Some(chunk_store) = cfg.chunk_store {
        handler = handler.with_chunk_store(chunk_store);
    }
    if let Some(config) = cfg.constraint_pool {
        let (fabric, addr) = transport.ok_or("constraint_pool requires a reachable Fabric")?;
        handler.programs = Some(program::Programs::new(
            &config,
            fabric.clone(),
            addr,
            &handler.pool,
        )?);
    }
    Ok(handler)
}
