use std::collections::HashSet;

use crate::input::{Input, Object};
use crate::tool_names::{ToolNames, native_name, native_namespace};

use crate::*;

fn typed_object<'a, 'b>(outer: &'a Object<'b>, key: &str) -> &'a Object<'b> {
    outer.object(key).unwrap_or(outer)
}

fn non_empty(text: Option<&str>) -> Option<&str> {
    text.filter(|text| !text.is_empty())
}

impl Tool {
    pub fn name(&self) -> &str {
        match &self.kind {
            ToolKind::Function { function } => function.name(),
            ToolKind::Custom { custom } => &custom.name,
        }
    }
    pub fn original_name(&self) -> (&str, Option<&str>) {
        self.origin.as_ref().map_or_else(
            || (self.name(), None),
            |origin| (origin.name.as_str(), origin.namespace.as_deref()),
        )
    }

    pub fn tool_type(&self) -> ToolType {
        match self.kind {
            ToolKind::Function { .. } => ToolType::Function,
            ToolKind::Custom { .. } => ToolType::Custom,
        }
    }
}

impl TryFrom<Json> for Tool {
    type Error = &'static str;

    fn try_from(value: Json) -> Result<Self, Self::Error> {
        let input = Input::from(&value);
        let spec = input.as_object().ok_or("expected a tool declaration")?;
        let mut tool = tool(spec, false).ok_or("expected a tool declaration")?;
        tool.origin = spec.object("origin").and_then(|origin| {
            Some(ToolOrigin {
                name: non_empty(origin.string("name"))?.to_owned(),
                namespace: non_empty(origin.string("namespace")).map(str::to_owned),
            })
        });
        if tool.origin.is_none()
            && let Some(namespace) = native_namespace(&tool).map(str::to_owned)
            && let ToolKind::Function { function } = &mut tool.kind
        {
            let name = function.name().to_owned();
            function.set_name(native_name(&name, Some(&namespace)));
            tool.origin = Some(ToolOrigin {
                name,
                namespace: Some(namespace),
            });
        }
        Ok(tool)
    }
}

fn tool(outer: &Object, anthropic: bool) -> Option<Tool> {
    let kind = match outer.string("type") {
        // Anthropic marks JSON Schema tools as custom, but exposes them as function tools.
        Some("custom") if !anthropic && outer.get("input_schema").is_none() => {
            let spec = typed_object(outer, "custom");
            ToolKind::Custom {
                custom: CustomTool {
                    name: non_empty(spec.string("name"))?.to_owned(),
                    description: spec.text("description"),
                    format: spec.object("format").and_then(custom_format),
                },
            }
        }
        Some("function" | "custom") | None => ToolKind::Function {
            function: declared_function_tool(outer)?,
        },
        _ => return None,
    };
    let spec = match kind {
        ToolKind::Function { .. } => typed_object(outer, "function"),
        ToolKind::Custom { .. } => typed_object(outer, "custom"),
    };
    Some(Tool {
        kind,
        origin: None,
        cache_control: metadata(outer, spec, "cache_control")
            .and_then(Input::as_object)
            .map(Object::owned),
    })
}

fn declared_function_tool(outer: &Object) -> Option<FunctionTool> {
    let spec = typed_object(outer, "function");
    let defer_loading = metadata(outer, spec, "defer_loading").and_then(Input::boolean);
    let object = if outer.object("function").is_some() {
        let has_parameters = spec.get("parameters").is_some();
        let mut object = spec.owned();
        object
            .0
            .retain(|(key, _)| !matches!(key.as_str(), "cache_control" | "defer_loading"));
        if !has_parameters {
            for (key, _) in &mut object.0 {
                if key == "input_schema" {
                    *key = "parameters".to_owned();
                }
            }
        }
        object
    } else {
        let has_input_schema = outer.get("input_schema").is_some();
        JsonObject::from_fields(
            outer
                .iter()
                .filter_map(|(key, value)| {
                    let field = match key {
                        "type" | "cache_control" | "defer_loading" => return None,
                        "parameters" if has_input_schema => return None,
                        "input_schema" => "parameters",
                        field => field,
                    };
                    Some((field.to_owned(), value.owned()))
                })
                .collect(),
        )
    };
    normalized_function_tool(object, defer_loading)
}

fn normalized_function_tool(
    mut object: JsonObject,
    defer_loading: Option<bool>,
) -> Option<FunctionTool> {
    non_empty(object.string("name"))?;
    if let Some(value) = object.get_mut("strict") {
        *value = value.boolean().map_or(Json::Null, Json::Bool);
    }
    if let Some(description) = object.get_mut("description")
        && description.as_str().is_none()
    {
        *description = Json::Null;
    }
    if let Some(parameters) = object.get_mut("parameters")
        && !matches!(parameters, Json::Object(_) | Json::Bool(_))
    {
        *parameters = Json::Null;
    }
    Some(FunctionTool {
        object,
        defer_loading,
    })
}

fn metadata<'a, 'b>(
    outer: &'a Object<'b>,
    spec: &'a Object<'b>,
    field: &str,
) -> Option<&'a Input<'b>> {
    outer.get(field).or_else(|| spec.get(field))
}

fn custom_format(spec: &Object) -> Option<CustomFormat> {
    (spec.string("type") == Some("text")).then_some(CustomFormat::Text)
}

pub(crate) fn request_tools(
    body: &Object,
    surface: Surface,
) -> Result<(Option<Vec<Tool>>, HashSet<String>), Error> {
    let mut names = ToolNames::default();
    let anthropic = matches!(surface, Surface::Messages | Surface::CountTokens);
    let current = body.get("tools").and_then(Input::as_array);
    let mut tools = Vec::new();
    let mut recognized = current.is_some_and(<[_]>::is_empty);
    for spec in current
        .unwrap_or_default()
        .iter()
        .filter_map(Input::as_object)
    {
        match spec.string("type") {
            Some("namespace") => {
                let Some(namespace) = non_empty(spec.string("name")) else {
                    continue;
                };
                for nested in spec.array("tools").iter().filter_map(Input::as_object) {
                    if let Some(mut tool) = tool(nested, anthropic)
                        && matches!(tool.kind, ToolKind::Function { .. })
                        && names.insert(&mut tool, Some(namespace))?
                    {
                        tools.push(tool);
                        recognized = true;
                    }
                }
            }
            Some("function" | "custom") | None => {
                if let Some(mut tool) = tool(spec, anthropic)
                    && names.insert(&mut tool, None)?
                {
                    tools.push(tool);
                    recognized = true;
                }
            }
            _ if anthropic => {
                names.removed_hosted.extend(spec.text("name"));
            }
            _ => {}
        }
    }
    if surface == Surface::Chat
        && let Some(functions) = body.get("functions").and_then(Input::as_array)
    {
        recognized = true;
        for spec in functions.iter().filter_map(Input::as_object) {
            if let Some(function) = declared_function_tool(spec) {
                let mut tool = Tool {
                    kind: ToolKind::Function { function },
                    origin: None,
                    cache_control: spec.object("cache_control").map(Object::owned),
                };
                if names.insert(&mut tool, None)? {
                    tools.push(tool);
                }
            }
        }
    }
    Ok((recognized.then_some(tools), names.removed_hosted))
}

fn choice_mode(name: &str) -> Option<ToolChoiceMode> {
    let name = name.trim();
    if name.eq_ignore_ascii_case("none") {
        Some(ToolChoiceMode::None)
    } else if name.eq_ignore_ascii_case("auto") {
        Some(ToolChoiceMode::Auto)
    } else if name.eq_ignore_ascii_case("required") || name.eq_ignore_ascii_case("any") {
        Some(ToolChoiceMode::Required)
    } else {
        None
    }
}

fn named_tool(
    spec: &Object,
    tools: &ToolTable<'_>,
    removed_hosted: &HashSet<String>,
) -> Option<ToolName> {
    let (field, kind) = match spec.string("type") {
        Some("custom") => ("custom", ToolType::Custom),
        Some("function" | "tool") | None => ("function", ToolType::Function),
        _ => return None,
    };
    let inner = typed_object(spec, field);
    let name = non_empty(inner.string("name"))?;
    if spec.string("type") == Some("tool") && removed_hosted.contains(name) {
        return None;
    }
    let namespace = namespace(spec, inner);
    let tool = if let Some(index) = tools.resolve(kind, namespace, name) {
        NamedTool {
            name: tools.tools()[index].name().to_owned(),
            namespace: None,
        }
    } else {
        NamedTool {
            name: name.to_owned(),
            namespace: namespace.map(str::to_owned),
        }
    };
    Some(match kind {
        ToolType::Custom => ToolName::Custom { custom: tool },
        ToolType::Function => ToolName::Function { function: tool },
    })
}

pub(crate) fn tool_choice(
    value: &Input<'_>,
    tools: &ToolTable<'_>,
    removed_hosted: &HashSet<String>,
) -> Option<ToolChoice> {
    if let Some(mode) = value.as_str() {
        return choice_mode(mode).map(ToolChoice::Mode);
    }
    let spec = value.as_object()?;
    if let Some(mode) = spec.string("type").and_then(choice_mode) {
        return Some(ToolChoice::Mode(mode));
    }
    if spec.string("type") == Some("allowed_tools") {
        let spec = typed_object(spec, "allowed_tools");
        let mode = match spec.string("mode").and_then(choice_mode)? {
            ToolChoiceMode::Auto => AllowedToolMode::Auto,
            ToolChoiceMode::Required => AllowedToolMode::Required,
            ToolChoiceMode::None => return None,
        };
        let tools: Vec<_> = spec
            .array("tools")
            .iter()
            .filter_map(Input::as_object)
            .filter_map(|tool| named_tool(tool, tools, removed_hosted))
            .collect();
        if tools.is_empty() {
            return None;
        }
        return Some(ToolChoice::Allowed(AllowedToolChoice::AllowedTools {
            allowed_tools: AllowedTools { mode, tools },
        }));
    }
    named_tool(spec, tools, removed_hosted).map(ToolChoice::Named)
}

fn namespace<'a>(outer: &'a Object<'_>, inner: &'a Object<'_>) -> Option<&'a str> {
    non_empty(outer.string("namespace")).or_else(|| non_empty(inner.string("namespace")))
}

impl TryFrom<Json> for ResponseFormat {
    type Error = &'static str;

    fn try_from(value: Json) -> Result<Self, Self::Error> {
        Input::from(&value)
            .as_object()
            .and_then(response_format)
            .ok_or("expected a response format")
    }
}

pub(crate) fn response_format(spec: &Object) -> Option<ResponseFormat> {
    match spec.string("type")? {
        "text" => Some(ResponseFormat::Text),
        "json_object" => Some(ResponseFormat::JsonObject),
        "json_schema" => {
            let spec = typed_object(spec, "json_schema");
            Some(ResponseFormat::JsonSchema {
                json_schema: JsonSchema {
                    name: spec.text("name"),
                    description: spec.text("description"),
                    schema: spec.schema("schema")?,
                    strict: spec.boolean("strict"),
                },
            })
        }
        _ => None,
    }
}

pub(crate) fn function_call(spec: &Object, argument_field: &str) -> Option<ToolCallKind> {
    let name = non_empty(spec.string("name"))?.to_owned();
    let arguments = match spec.get(argument_field) {
        None | Some(Input::Null) => "{}".to_owned(),
        Some(Input::String(text)) if text.trim().is_empty() => "{}".to_owned(),
        Some(Input::String(text)) => text.to_string(),
        Some(value) => value.compact(),
    };
    Some(ToolCallKind::Function {
        function: FunctionCall { name, arguments },
    })
}

pub(crate) fn custom_call(spec: &Object) -> Option<ToolCallKind> {
    let name = non_empty(spec.string("name"))?.to_owned();
    let input = spec.text("input")?;
    Some(ToolCallKind::Custom {
        custom: CustomCall { name, input },
    })
}

pub(crate) fn resolve_call(
    mut kind: ToolCallKind,
    outer: &Object<'_>,
    inner: &Object<'_>,
    names: &ToolTable<'_>,
) -> ToolCallKind {
    let (kind_type, name) = match &mut kind {
        ToolCallKind::Function { function } => (ToolType::Function, &mut function.name),
        ToolCallKind::Custom { custom } => (ToolType::Custom, &mut custom.name),
    };
    *name = resolve_call_name(names, kind_type, namespace(outer, inner), name);
    kind
}

pub(crate) fn resolve_call_name(
    tools: &ToolTable<'_>,
    kind: ToolType,
    namespace: Option<&str>,
    name: &str,
) -> String {
    if let Some(index) = tools.resolve(kind, namespace, name) {
        tools.tools()[index].name().to_owned()
    } else {
        namespace.map_or_else(|| name.to_owned(), |ns| format!("{ns}__{name}"))
    }
}

pub(crate) fn block_call(block: &Object, names: &ToolTable<'_>) -> Option<ToolCall> {
    if block.string("type") != Some("tool_use") {
        return None;
    }
    let kind = function_call(block, "input")?;
    let kind = resolve_call(kind, block, block, names);
    Some(crate::dialogue::call(kind, block, "id"))
}

pub(crate) fn chat_call(spec: &Object<'_>, names: &ToolTable<'_>) -> Option<ToolCallKind> {
    let (inner, kind) = match spec.string("type") {
        Some("custom") => {
            let inner = typed_object(spec, "custom");
            (inner, custom_call(inner)?)
        }
        Some("function") | None => {
            let inner = typed_object(spec, "function");
            (inner, function_call(inner, "arguments")?)
        }
        _ => return None,
    };
    Some(resolve_call(kind, spec, inner, names))
}
