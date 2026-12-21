//! Portable output specification for generation on a separate worker.
use crate::{
    OutputParser, OutputSpec, OutputTool, ParsePolicy, PublishMode, ResponseFormatSpec,
    ToolChoiceSpec, ToolIdentity,
};
use keel_protocol::{Json, Request, ToolKind, ToolTable, ToolType};
use serde::{Deserialize, Serialize};
use std::{collections::HashSet, sync::Arc};

pub trait ParserFactory {
    fn parser(self, spec: &OutputSpec) -> Box<dyn OutputParser>;
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SerializedToolChoice {
    #[default]
    None,
    Auto,
    Required,
}

impl From<ToolChoiceSpec> for SerializedToolChoice {
    fn from(value: ToolChoiceSpec) -> Self {
        match value {
            ToolChoiceSpec::None => Self::None,
            ToolChoiceSpec::Auto => Self::Auto,
            ToolChoiceSpec::Required => Self::Required,
        }
    }
}

impl From<SerializedToolChoice> for ToolChoiceSpec {
    fn from(value: SerializedToolChoice) -> Self {
        match value {
            SerializedToolChoice::None => Self::None,
            SerializedToolChoice::Auto => Self::Auto,
            SerializedToolChoice::Required => Self::Required,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SerializedPublishMode {
    #[default]
    Incremental,
    Atomic,
}

impl From<PublishMode> for SerializedPublishMode {
    fn from(value: PublishMode) -> Self {
        match value {
            PublishMode::Incremental => Self::Incremental,
            PublishMode::Atomic => Self::Atomic,
        }
    }
}

impl From<SerializedPublishMode> for PublishMode {
    fn from(value: SerializedPublishMode) -> Self {
        match value {
            SerializedPublishMode::Incremental => Self::Incremental,
            SerializedPublishMode::Atomic => Self::Atomic,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SerializedToolType {
    Function,
    Custom,
}

impl From<ToolType> for SerializedToolType {
    fn from(value: ToolType) -> Self {
        match value {
            ToolType::Function => Self::Function,
            ToolType::Custom => Self::Custom,
        }
    }
}

impl From<SerializedToolType> for ToolType {
    fn from(value: SerializedToolType) -> Self {
        match value {
            SerializedToolType::Function => Self::Function,
            SerializedToolType::Custom => Self::Custom,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SerializedToolIdentity {
    pub kind: SerializedToolType,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub namespace: Option<String>,
}

impl From<&ToolIdentity> for SerializedToolIdentity {
    fn from(value: &ToolIdentity) -> Self {
        Self {
            kind: value.kind.into(),
            name: value.name.clone(),
            namespace: value.namespace.clone(),
        }
    }
}

impl From<SerializedToolIdentity> for ToolIdentity {
    fn from(value: SerializedToolIdentity) -> Self {
        Self {
            kind: value.kind.into(),
            name: value.name,
            namespace: value.namespace,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SerializedResponseFormat {
    JsonObject,
    JsonSchema { schema_json: String, strict: bool },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SerializedOutputTool {
    pub model_name: String,
    pub identity: SerializedToolIdentity,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema_json: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub closed_keys: Option<Vec<String>>,
}

/// Serializable representation of [`OutputSpec`] carried inside `PreprocessedJob.output_init`
/// so Decode Node Masters can reconstruct the model's `OutputParser` without access to the
/// original request body.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputInit {
    pub thinking: bool,
    pub starts_in_reasoning: bool,
    #[serde(default)]
    pub starts_in_tool_calls: bool,
    #[serde(default)]
    pub parse_policy: ParsePolicy,
    pub tool_choice: SerializedToolChoice,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<SerializedResponseFormat>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub effective_tools: Vec<SerializedOutputTool>,
    pub parallel_tool_calls: bool,
    pub publish: SerializedPublishMode,
}

impl OutputInit {
    /// Captures all serializable fields from a prepared [`OutputSpec`], extracting strict tool
    /// JSON schemas from the normalized [`Request`] when a compiled validator was attached.
    pub fn from_prepared(req: &Request, spec: &OutputSpec) -> Self {
        let table = ToolTable::new(req.tools.as_deref().unwrap_or_default());
        let response_format = spec.response_format.as_ref().and_then(|fmt| match fmt {
            ResponseFormatSpec::JsonObject => Some(SerializedResponseFormat::JsonObject),
            ResponseFormatSpec::JsonSchema { schema, strict } => serde_json::to_string(schema)
                .ok()
                .map(|schema_json| SerializedResponseFormat::JsonSchema {
                    schema_json,
                    strict: *strict,
                }),
        });
        let effective_tools = spec
            .effective_tools
            .iter()
            .map(|tool| {
                let schema_json = tool
                    .validator
                    .is_some()
                    .then(|| {
                        let index = table
                            .by_origin(
                                tool.identity.kind,
                                tool.identity.namespace.as_deref(),
                                &tool.identity.name,
                            )
                            .or_else(|| table.by_model(&tool.model_name))?;
                        let ToolKind::Function { function } = &table.tools()[index].kind else {
                            return None;
                        };
                        if function.strict() != Some(true) {
                            return None;
                        }
                        let params = function.parameters()?;
                        serde_json::to_string(params).ok()
                    })
                    .flatten();

                let closed_keys = tool.closed_keys.as_ref().map(|keys| {
                    let mut sorted: Vec<String> = keys.iter().cloned().collect();
                    sorted.sort();
                    sorted
                });

                SerializedOutputTool {
                    model_name: tool.model_name.clone(),
                    identity: SerializedToolIdentity::from(&tool.identity),
                    schema_json,
                    closed_keys,
                }
            })
            .collect();

        Self {
            thinking: spec.thinking,
            starts_in_reasoning: spec.starts_in_reasoning,
            starts_in_tool_calls: spec.starts_in_tool_calls,
            parse_policy: spec.parse_policy,
            tool_choice: spec.tool_choice.into(),
            response_format,
            effective_tools,
            parallel_tool_calls: spec.parallel_tool_calls,
            publish: spec.publish.into(),
        }
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("failed to encode OutputInit: {e}"))
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| format!("failed to decode OutputInit: {e}"))
    }

    /// Rebuilds an [`OutputSpec`], compiling any attached strict tool JSON schemas locally
    /// without external schema fetching.
    pub fn into_output_spec(self) -> Result<OutputSpec, String> {
        let response_format = match self.response_format {
            None => None,
            Some(SerializedResponseFormat::JsonObject) => Some(ResponseFormatSpec::JsonObject),
            Some(SerializedResponseFormat::JsonSchema {
                schema_json,
                strict,
            }) => {
                let schema: Json = serde_json::from_str(&schema_json)
                    .map_err(|e| format!("invalid response_format schema json: {e}"))?;
                Some(ResponseFormatSpec::JsonSchema { schema, strict })
            }
        };

        let mut effective_tools = Vec::with_capacity(self.effective_tools.len());
        for tool in self.effective_tools {
            let validator = match tool.schema_json {
                Some(ref raw) => {
                    let value: serde_json::Value = serde_json::from_str(raw).map_err(|e| {
                        format!(
                            "invalid strict schema json for tool '{}': {e}",
                            tool.model_name
                        )
                    })?;
                    let compiled = compile_local_schema(&value).map_err(|e| {
                        format!(
                            "failed to compile strict schema for tool '{}': {e}",
                            tool.model_name
                        )
                    })?;
                    Some(Arc::new(compiled))
                }
                None => None,
            };
            let closed_keys = tool
                .closed_keys
                .map(|keys| Arc::new(keys.into_iter().collect::<HashSet<String>>()));
            effective_tools.push(OutputTool {
                model_name: tool.model_name,
                identity: tool.identity.into(),
                validator,
                closed_keys,
            });
        }

        Ok(OutputSpec {
            thinking: self.thinking,
            starts_in_reasoning: self.starts_in_reasoning,
            starts_in_tool_calls: self.starts_in_tool_calls,
            parse_policy: self.parse_policy,
            tool_choice: self.tool_choice.into(),
            response_format,
            effective_tools,
            parallel_tool_calls: self.parallel_tool_calls,
            publish: self.publish.into(),
        })
    }
    pub fn build_output_parser(
        factory: impl ParserFactory,
        bytes: &[u8],
    ) -> Result<Box<dyn OutputParser>, String> {
        let spec = Self::from_bytes(bytes)?.into_output_spec()?;
        let mut parser = factory.parser(&spec);
        parser.set_parse_policy(spec.parse_policy);
        Ok(parser)
    }
}

pub use keel_constraints::schema::{compile_local_schema, valid};

#[test]
fn output_parser_initial_state_round_trips() {
    struct Plain;
    impl ParserFactory for Plain {
        fn parser(self, _: &OutputSpec) -> Box<dyn OutputParser> {
            Box::new(crate::TextOutput::new(vec![(1, "!".into())]))
        }
    }
    for spec in [
        OutputSpec::default(),
        OutputSpec {
            starts_in_tool_calls: true,
            parse_policy: ParsePolicy::Strict,
            ..Default::default()
        },
    ] {
        let bytes = OutputInit::from_prepared(&Request::default(), &spec)
            .to_bytes()
            .unwrap();
        assert_eq!(
            OutputInit::from_bytes(&bytes)
                .unwrap()
                .into_output_spec()
                .unwrap(),
            spec
        );
        let mut parser = OutputInit::build_output_parser(Plain, &bytes).unwrap();
        let mut events = Vec::new();
        parser.push(1, "!", &mut events).unwrap();
        assert_eq!(
            parser.push(2, "extra", &mut events).is_err(),
            spec.parse_policy == ParsePolicy::Strict
        );
    }
}
