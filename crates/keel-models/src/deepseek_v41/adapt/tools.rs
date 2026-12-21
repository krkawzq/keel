use super::super::encoding::{self, Message, Role};
use super::Tools;
use crate::custom::tools::{self, Declarations, SchemaLimits};
use keel_protocol::Request;

pub(super) fn adapt<'a>(
    request: &Request,
    messages: &mut Vec<Message<'a>>,
    limits: &SchemaLimits,
) -> Result<Tools, keel_render::RenderError> {
    let Declarations {
        declarations,
        format,
        tools,
    } = tools::resolve_with(request, limits, |fields| {
        encoding::qualify_tool(fields, None)
    })?;
    if !declarations.is_empty() || format.is_some() {
        if messages
            .first()
            .is_none_or(|message| message.role != Role::System)
        {
            messages.insert(0, Message::new(Role::System, Vec::new()));
        }
        messages[0].tools = declarations;
        messages[0].format = format;
    }
    Ok(tools)
}
#[cfg(test)]
mod tests {
    use keel_protocol::{Surface, convert};

    use keel_render::ToolChoiceSpec;
    use serde_json::json;

    use super::*;
    use crate::custom::tools::object_schema;
    use keel_render::{Constraint, ResponseFormatSpec, pyjson};

    #[test]
    fn injects_tool_declarations_and_response_format_with_output_metadata() {
        let request = convert(
            Surface::Chat,
            br#"{"messages":[{"role":"user","content":"hello"}],
                "tools":[{"type":"function","defer_loading":true,"function":{
                    "name":"lookup","description":null,"namespace":"catalog",
                    "parameters":{"$schema":"http://json-schema.org/draft-07/schema#","type":"object"},"strict":true
                }}],
                "tool_choice":"required","parallel_tool_calls":false,
                "response_format":{"type":"json_schema","json_schema":{
                    "name":"answer","strict":true,"schema":{"$schema":"marker","type":"object"}
                }}
            }"#,
            &[],
        )
        .unwrap()
        .request;
        let mut messages = vec![Message::new(Role::User, Vec::new())];
        let tools = adapt(&request, &mut messages, &SchemaLimits::default()).unwrap();
        assert_eq!(tools.tool_choice, ToolChoiceSpec::Required);
        assert!(!tools.parallel_tool_calls);
        assert_eq!(tools.effective_tools[0].model_name, "catalog::lookup");
        assert!(tools.effective_tools[0].validator.is_some());
        assert!(matches!(
            tools.response_format,
            Some(ResponseFormatSpec::JsonSchema { strict: true, .. })
        ));
        assert!(matches!(tools.constraint, Some(Constraint::JsonSchema(_))));
        assert_eq!(messages[0].role, Role::System);
        assert_eq!(
            messages[0].tools,
            [pyjson::loads(
                r#"{"name":"catalog::lookup","parameters":{"type":"object"},"strict":true}"#
            )
            .unwrap()]
        );
        assert_eq!(messages[0].format, Some(object_schema()));
        assert_eq!(messages[1].role, Role::User);
    }

    #[test]
    fn strict_compiles_the_original_dialect_with_local_references_only() {
        let request = json!({
            "messages": [{"role":"user","content":"hi"}],
            "tools": [
                {"type":"function","name":"draft7","strict":true,"parameters":{
                    "$schema":"http://json-schema.org/draft-07/schema#",
                    "definitions":{"item":{"type":"integer"}},
                    "properties":{"args":{"items":[{"$ref":"#/definitions/item"}]}}
                }},
                {"type":"function","name":"invalid","strict":true,"parameters":{"properties":false}},
                {"type":"function","name":"external","strict":true,"parameters":{"$ref":"https://example.invalid/schema"}},
                {"type":"function","name":"file","strict":true,"parameters":{"$ref":"file:///schema.json"}},
                {"type":"function","name":"missing","strict":true}
            ]
        });
        let request = convert(Surface::Chat, request.to_string().as_bytes(), &[])
            .unwrap()
            .request;
        let tools = adapt(&request, &mut Vec::new(), &SchemaLimits::default())
            .unwrap()
            .effective_tools;
        let validator = tools[0].validator.as_ref().unwrap();
        assert!(validator.is_valid(&json!({"args":[1]})));
        assert!(!validator.is_valid(&json!({"args":[false]})));
        for tool in &tools[1..] {
            assert!(tool.validator.is_none(), "{}", tool.model_name);
        }
    }
}
