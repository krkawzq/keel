//! Resolve callable tools and strict output validators independently of prompt placement.

pub use keel_constraints::schema::{SchemaLimits, SchemaSize};
use std::{collections::HashSet, sync::Arc};

use crate::{
    Constraint, OutputTool, ResponseFormatSpec, ToolIdentity,
    compat::{choice, schema},
    pyjson::{self, PyMap, PyValue},
};
use keel_protocol::{FunctionTool, Json, Request, ResponseFormat, Tool, ToolKind, ToolTable};

use crate::{Generation, OutputSpec, RenderError, ToolChoiceSpec};

pub struct Tools {
    pub effective_tools: Vec<OutputTool>,
    pub tool_choice: ToolChoiceSpec,
    pub response_format: Option<ResponseFormatSpec>,
    pub constraint: Option<Constraint>,
    pub parallel_tool_calls: bool,
}

impl Tools {
    /// Carry the same resolved tools into constraint encoding and stream validation.
    pub fn apply(self, generation: &mut Generation, output: &mut OutputSpec) {
        generation.constraint = self.constraint;
        output.tool_choice = self.tool_choice;
        output.response_format = self.response_format;
        output.effective_tools = self.effective_tools;
        output.parallel_tool_calls = self.parallel_tool_calls;
    }
}

pub struct Declarations {
    pub declarations: Vec<PyValue>,
    pub format: Option<PyValue>,
    pub tools: Tools,
}

/// The adapter chooses how names and namespaces are represented in the prompt.
pub fn resolve(
    request: &Request,
    qualify: impl Fn(&mut PyMap),
) -> Result<Declarations, RenderError> {
    resolve_with(request, &SchemaLimits::default(), qualify)
}

/// Resolve tools using explicit declaration validation limits.
pub fn resolve_with(
    request: &Request,
    limits: &SchemaLimits,
    qualify: impl Fn(&mut PyMap),
) -> Result<Declarations, RenderError> {
    keel_constraints::schema::validate_with(request, limits)
        .map_err(|e| RenderError::new("invalid_request", Some(e.field.into()), e.message))?;
    let table = ToolTable::new(request.tools.as_deref().unwrap_or_default());
    let (tool_choice, effective) = choice::resolve(&table, request.tool_choice.as_ref());
    let mut declarations = Vec::with_capacity(effective.len());
    let mut effective_tools = Vec::with_capacity(effective.len());
    for index in effective {
        let (fields, tool) = declaration(&table.tools()[index], &qualify)?;
        declarations.push(fields);
        effective_tools.push(tool);
    }
    let (response_format, constraint, format) = response_format(request.response_format.as_ref());

    Ok(Declarations {
        declarations,
        format,
        tools: Tools {
            effective_tools,
            tool_choice,
            response_format,
            constraint,
            parallel_tool_calls: request.parallel_tool_calls.unwrap_or(true),
        },
    })
}
pub fn response_format(
    format: Option<&ResponseFormat>,
) -> (
    Option<ResponseFormatSpec>,
    Option<Constraint>,
    Option<PyValue>,
) {
    match format {
        Some(ResponseFormat::JsonObject) => (
            Some(ResponseFormatSpec::JsonObject),
            Some(Constraint::JsonObject),
            Some(object_schema()),
        ),
        Some(ResponseFormat::JsonSchema { json_schema }) => (
            Some(ResponseFormatSpec::JsonSchema {
                schema: json_schema.schema.clone(),
                strict: json_schema.strict.unwrap_or_default(),
            }),
            Some(Constraint::JsonSchema(json_schema.schema.clone())),
            Some(schema::clean(pyjson::from_protocol(&json_schema.schema))),
        ),
        Some(ResponseFormat::Text) | None => (None, None, None),
    }
}

pub fn declaration(
    tool: &Tool,
    qualify: &impl Fn(&mut PyMap),
) -> Result<(PyValue, OutputTool), RenderError> {
    let (fields, strict_schema) = match &tool.kind {
        ToolKind::Function { function } => (
            function_fields(function, qualify),
            function
                .strict()
                .filter(|strict| *strict)
                .and_then(|_| function.parameters()),
        ),
        ToolKind::Custom { custom } => {
            let mut fields = PyMap::new();
            fields.insert("name".into(), PyValue::Str(custom.name.clone()));
            if let Some(description) = &custom.description {
                fields.insert("description".into(), PyValue::Str(description.clone()));
            }
            let schema = pyjson::loads(r#"{"type":"object","properties":{"input":{"type":"string"}},"required":["input"]}"#)
                .expect("custom input schema");
            fields.insert("parameters".into(), schema);
            (fields, None)
        }
    };
    let strict_schema = strict_schema.and_then(|schema| serde_json::to_value(schema).ok());
    let validator = strict_schema
        .as_ref()
        .and_then(|schema| crate::codec::compile_local_schema(schema).ok())
        .map(Arc::new);
    let closed_keys = strict_schema
        .as_ref()
        .filter(|_| validator.is_some())
        .and_then(closed_keys);
    let Some(PyValue::Str(model_name)) = fields.get("name") else {
        return Err(RenderError::new(
            "invalid_tool_name",
            Some("tools".into()),
            "tool declaration requires a string name",
        ));
    };
    let (name, namespace) = tool.original_name();
    let output = OutputTool {
        model_name: model_name.clone(),
        identity: ToolIdentity {
            kind: tool.tool_type(),
            name: name.to_owned(),
            namespace: namespace.map(str::to_owned),
        },
        validator,
        closed_keys,
    };
    Ok((PyValue::Object(fields), output))
}

fn closed_keys(schema: &serde_json::Value) -> Option<Arc<HashSet<String>>> {
    let object = schema.as_object()?;
    if object.get("additionalProperties") != Some(&serde_json::Value::Bool(false))
        || object.contains_key("patternProperties")
    {
        return None;
    }
    // These drafts ignore the other keywords in an object containing $ref.
    if object.contains_key("$ref")
        && matches!(
            jsonschema::Draft::default().detect(schema).ok()?,
            jsonschema::Draft::Draft4 | jsonschema::Draft::Draft6 | jsonschema::Draft::Draft7
        )
    {
        return None;
    }
    let keys = object
        .get("properties")
        .and_then(serde_json::Value::as_object)
        .into_iter()
        .flat_map(serde_json::Map::keys)
        .cloned()
        .collect();
    Some(Arc::new(keys))
}

fn function_fields(function: &FunctionTool, qualify: &impl Fn(&mut PyMap)) -> PyMap {
    let mut fields: PyMap = function
        .as_object()
        .iter()
        .filter(|(key, value)| {
            !matches!(*key, "$schema" | "defer_loading") && !matches!(value, Json::Null)
        })
        .map(|(key, value)| {
            let value = if key == "parameters" {
                schema::clean(pyjson::from_protocol(value))
            } else {
                pyjson::from_protocol(value)
            };
            (key.to_owned(), value)
        })
        .collect();
    if !fields.contains_key("parameters") {
        fields.insert("parameters".into(), object_schema());
    }
    qualify(&mut fields);
    fields
}

pub fn object_schema() -> PyValue {
    PyValue::Object(PyMap::from([(
        "type".into(),
        PyValue::Str("object".into()),
    )]))
}

#[cfg(test)]
mod tests {
    use keel_protocol::{Surface, convert};
    use serde_json::json;

    #[test]
    fn large_agent_suite_resolves_with_shared_local_definitions() {
        let tools = (0..150).map(|i| json!({
            "type":"function","function":{
                "name":format!("query_catalog_{i}"),"description":"Search records by location and category.",
                "parameters":{
                    "type":"object","$defs":{"id":{"type":"string","pattern":"^[A-Z]{2}-[0-9]{1,8}$"}},
                    "properties":{
                        "categories":{"type":"array","items":{"enum":(0..if i == 0 {200} else {50}).collect::<Vec<_>>()}},
                        "range":{"type":"object","properties":{
                            "from":{"$ref":"#/$defs/id"},"to":{"$ref":"#/$defs/id"}
                        }},
                        "filter":{"anyOf":[{"type":"string"},{"type":"null"}]}
                    },"required":["categories"]
                }
            }
        })).collect::<Vec<_>>();
        let body = json!({"messages":[{"role":"user","content":"lookup"}], "tools":tools});
        let req = convert(Surface::Chat, &serde_json::to_vec(&body).unwrap(), &[])
            .unwrap()
            .request;
        let resolved = crate::tools::resolve(&req, |_| {}).unwrap();
        assert_eq!(resolved.tools.effective_tools.len(), 150);
    }
}
