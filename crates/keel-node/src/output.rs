//! Decode initialization for models using the portable render codec.
use crate::StreamOutputFactory;
use keel_render::{Model, ParsePolicy, codec::OutputInit};
use keel_stream::StreamInit;
use std::{collections::HashMap, sync::Arc};
/// `keel_node::StreamOutputFactory` reconstructing the model's `OutputParser` and
/// `Detokenizer` on Decode Node Masters from serialized [`OutputInit`] metadata.
pub struct RenderOutputFactory<M: Model> {
    default_model: Arc<M>,
    models: HashMap<String, Arc<M>>,
}

impl<M: Model> RenderOutputFactory<M> {
    /// Creates a factory backed by a single default model instance.
    pub fn new(default_model: Arc<M>) -> Self {
        let mut models = HashMap::new();
        models.insert(default_model.id().to_owned(), default_model.clone());
        Self {
            default_model,
            models,
        }
    }

    /// Registers an additional model variant keyed by its configured `model_id`.
    pub fn with_model(mut self, model: Arc<M>) -> Self {
        self.models.insert(model.id().to_owned(), model);
        self
    }

    /// Creates a factory from one or more model instances, using the first as the fallback default.
    pub fn from_models(models: impl IntoIterator<Item = Arc<M>>) -> Result<Self, String> {
        let mut iter = models.into_iter();
        let Some(first) = iter.next() else {
            return Err("RenderOutputFactory requires at least one model".into());
        };
        let mut factory = Self::new(first);
        for model in iter {
            factory = factory.with_model(model);
        }
        Ok(factory)
    }

    /// Resolves `model_id` to its registered model, falling back to the default model.
    pub fn model_for(&self, model_id: &str) -> &Arc<M> {
        self.models.get(model_id).unwrap_or(&self.default_model)
    }
}

impl<M: Model> StreamOutputFactory for RenderOutputFactory<M> {
    fn build_stream(
        &self,
        model_id: &str,
        output_init: &[u8],
        stop_strings: Vec<String>,
    ) -> Result<StreamInit, String> {
        self.build_stream_for_generation(model_id, output_init, stop_strings, false)
    }

    fn build_stream_for_generation(
        &self,
        model_id: &str,
        output_init: &[u8],
        stop_strings: Vec<String>,
        retryable: bool,
    ) -> Result<StreamInit, String> {
        self.build_stream_for_delivery(model_id, output_init, stop_strings, retryable, false)
    }

    fn build_stream_for_delivery(
        &self,
        model_id: &str,
        output_init: &[u8],
        stop_strings: Vec<String>,
        retryable: bool,
        streaming: bool,
    ) -> Result<StreamInit, String> {
        let model = self.model_for(model_id);
        let mut spec = OutputInit::from_bytes(output_init)?.into_output_spec()?;
        // Only strict parsing can reject an entire call at its closing byte.
        let strict = spec.parse_policy == ParsePolicy::Strict
            && spec.effective_tools.iter().any(|t| t.validator.is_some());
        if spec.tools_enabled() && (strict || (retryable && !streaming)) {
            spec.publish = keel_render::PublishMode::Atomic;
        }
        let mut parser = model.output(&spec);
        parser.set_parse_policy(spec.parse_policy);
        let detokenizer = model
            .tokenization()
            .detokenizer()
            .map_err(|e| e.to_string())?;
        Ok(StreamInit {
            parser,
            detokenizer,
            stop: stop_strings,
        })
    }
}
