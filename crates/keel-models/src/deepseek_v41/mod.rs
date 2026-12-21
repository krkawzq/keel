//! Bundled model prompt encoding, generation controls and vision planning.

mod adapt;
pub mod billing;
mod boundary;
pub mod config;
mod constraint;
mod deployment;
mod encoding;
pub mod engine;
pub mod engram;
pub mod migration;
mod output;
mod params;
pub mod qos;
pub mod replay;
mod schema;
pub mod serving;
pub mod serving_codec;
mod tokenize;
pub mod tokens;
mod tool_plan;
pub mod usage;
mod vision;
pub mod wire;

use std::path::Path;

use keel_media::{MediaItem, Planner};
use keel_protocol::Request;
use keel_render::{
    Model, OutputParser, OutputSpec, Prepared, RenderError, Tokenization, ToolChoiceSpec,
};

pub use config::{
    ByteSize, DeepSeekV41AssignedModelConfig, DeepSeekV41AssignedPreprocessExtra,
    DeepSeekV41AssignedReplicaExtra, DeepSeekV41NodeAssigner, GatewayClusterConfig, GatewayConfig,
    KvMigrationToml, LoadError, MasterClusterConfig, MasterConfig, MasterGatewayConfig,
    MasterRouterConfig, ModelConfig, NodeConfig, NodeHardwareConfig, NodeIdentityConfig,
    NodeStorageConfig, RoleTemplateConfig, RolesConfig, format_cache_tier,
    format_migration_target_policy, parse_cache_tier, parse_migration_target_policy,
    parse_required_cache_tier, parse_storage_scope,
};
pub use deployment::{Deployment, Hardware, ModelOptions, ReplicaOptions};
pub use params::{Effort, Policy};
pub use vision::{DeepseekV41Planner, VisionConfig, VisionConfigError};

/// The output parser for a generation, from control token ids alone.
pub fn output_parser(controls: tokens::Controls, spec: &OutputSpec) -> Box<dyn OutputParser> {
    Box::new(output::CompletionStream::new(controls, spec.clone()))
}

pub struct DeepseekV41 {
    tokenizer_id: String,
    config: config::Config,
    tool_bans: std::sync::Arc<[u32]>,
    policy: Policy,
}

impl DeepseekV41 {
    pub fn load(checkpoint: &Path, policy: Policy) -> Result<Self, LoadError> {
        if policy.id.is_empty() || policy.max_tokens == 0 {
            return Err(LoadError::Invalid(
                "model name and output limit must be nonempty",
            ));
        }
        if policy.schema_limits.validate().is_err() {
            return Err(LoadError::Invalid("schema_limits out of allowed range"));
        }
        let tokenizer_id = crate::custom::checkpoint::digest_files(
            checkpoint,
            &[
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "generation_config.json",
            ],
        )?;
        let config = config::Config::load(checkpoint)?;
        let tool_bans = config
            .tokens
            .banned
            .iter()
            .copied()
            .filter(|&id| id != config.tokens.controls.thinking_start)
            .collect();
        Ok(Self {
            tokenizer_id,
            config,
            tool_bans,
            policy,
        })
    }

    pub fn prepare_with(
        &self,
        policy: &Policy,
        request: &Request,
        media: &[MediaItem],
    ) -> Result<Prepared, RenderError> {
        let params::Params {
            thinking,
            effort_budget,
            mut generation,
        } = params::Params::new(request, policy, self.config.tokens.banned.clone())?;
        let adapt::Adapted {
            mut messages,
            tools,
        } = adapt::adapt(request, media.len(), &policy.schema_limits)?;
        if boundary::plan(&mut messages, thinking)?
            && let Some(last) = messages.last_mut()
        {
            last.continue_reasoning = true;
        }
        let mut output = OutputSpec {
            thinking,
            parse_policy: policy.parse_policy,
            ..Default::default()
        };
        tools.apply(&mut generation, &mut output);
        let required = output.tools_enabled() && output.tool_choice == ToolChoiceSpec::Required;
        if params::requires_tool(request) && !required {
            return Err(RenderError::new(
                "invalid_tool_choice",
                Some("tool_choice".into()),
                "No declared tool matches the required choice",
            ));
        }
        let encoded = encoding::encode(
            &self.config.tokens.literals,
            &self.config.tokens.assistant_literals,
            Vec::new(),
            messages,
            encoding::Options {
                thinking,
                effort: effort_budget,
                drop_thinking: true,
                prefill_tool_calls: required.then_some(output::CALLS),
            },
        )?;
        output.starts_in_reasoning = encoded.starts_in_reasoning;
        output.starts_in_tool_calls = encoded.starts_in_tool_calls;
        params::finalize_sampling(&mut generation, &output);
        generation.control_gate = Some(self.config.control.gate(&output));
        if output.tools_enabled() {
            generation.banned_tokens = self.tool_bans.clone();
            generation.constraint = Some(tool_plan::encode(
                request,
                &output,
                self.controls(),
                self.tokenizer(),
            )?);
        } else {
            if let (
                Some(keel_render::Constraint::JsonSchema(schema)),
                Some(keel_render::ResponseFormatSpec::JsonSchema { strict, .. }),
            ) = (&mut generation.constraint, &output.response_format)
            {
                schema::response(schema, *strict)?;
            }
            let mut banned = generation.banned_tokens.to_vec();
            banned.push(self.controls().dsml);
            if !output.starts_in_reasoning {
                banned.push(self.controls().thinking_end);
            }
            banned.sort_unstable();
            banned.dedup();
            generation.banned_tokens = banned.into();
        }
        Ok(Prepared {
            prompt: encoded.prompt,
            generation,
            output,
        })
    }

    pub fn context_length(&self) -> u32 {
        self.config.context_length
    }

    pub fn controls(&self) -> tokens::Controls {
        self.config.tokens.controls
    }
}

impl Model for DeepseekV41 {
    fn id(&self) -> &str {
        &self.policy.id
    }

    fn prepare(&self, request: &Request, media: &[MediaItem]) -> Result<Prepared, RenderError> {
        self.prepare_with(&self.policy, request, media)
    }

    fn output(&self, spec: &OutputSpec) -> Box<dyn OutputParser> {
        output_parser(self.controls(), spec)
    }

    fn tokenization(&self) -> &dyn Tokenization {
        self
    }

    fn planner(&self) -> Option<&dyn Planner> {
        Some(&self.config.planner)
    }
}

#[cfg(test)]
mod tests;
