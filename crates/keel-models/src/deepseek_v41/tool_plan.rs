//! Encode the effective DSML tool set. The engine owns tokenizer-specific compilation.

use keel_engine_protocol::schema_constants::{STD_EXTENSIONS, wire_sizes};
use keel_protocol::{Request, ToolKind, ToolTable, ToolType};
use keel_render::{Constraint, OutputSpec, RenderError, ToolChoiceSpec, compat::choice};
use keel_tokenize::Tokenizer;
use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::{schema, tokens::Controls};

const TOOL_SCHEMA: &[u8] = b"vendor.deepseek_v41.tools.v1";

#[derive(Serialize)]
struct Tool<'a> {
    name: &'a str,
    custom: bool,
    schema: Option<Value>,
}

#[derive(Serialize)]
struct Plan<'a> {
    tools: Vec<Tool<'a>>,
    parallel: bool,
    prefilled: bool,
}

fn invalid(message: impl Into<String>) -> RenderError {
    RenderError::new("invalid_tool_schema", Some("tools".into()), message)
}

pub(super) fn encode(
    request: &Request,
    output: &OutputSpec,
    controls: Controls,
    tokenizer: &Tokenizer,
) -> Result<Constraint, RenderError> {
    let (trigger, bound) = match output.tool_choice {
        ToolChoiceSpec::Auto => (vec![controls.dsml], None),
        ToolChoiceSpec::Required if output.starts_in_tool_calls => (vec![], None),
        ToolChoiceSpec::Required => {
            let ids = tokenizer
                .encode("\n\n<｜DSML｜")
                .map_err(|e| invalid(format!("cannot encode DSML trigger: {e}")))?;
            (ids, Some(controls.thinking_end))
        }
        ToolChoiceSpec::None => unreachable!("only enabled tools have a plan"),
    };

    let mut tools: Vec<_> = output
        .effective_tools
        .iter()
        .map(|tool| Tool {
            name: &tool.model_name,
            custom: tool.identity.kind == ToolType::Custom,
            schema: None,
        })
        .collect();
    let declarations = request.tools.as_deref().unwrap_or_default();
    // Only strict parameters require the original declaration. Prompt rendering
    // may qualify names and strip schema metadata needed for validation.
    if declarations.iter().any(
        |t| matches!(&t.kind, ToolKind::Function { function } if function.strict() == Some(true)),
    ) {
        let table = ToolTable::new(declarations);
        let (_, indices) = choice::resolve(&table, request.tool_choice.as_ref());
        if indices.len() != tools.len() {
            return Err(invalid("inconsistent DSML tool selection"));
        }
        for (i, index) in indices.into_iter().enumerate() {
            if let ToolKind::Function { function } = &declarations[index].kind
                && function.strict() == Some(true)
            {
                let schema = match function.parameters() {
                    None => Value::Object(Default::default()),
                    Some(params) => {
                        if output.effective_tools[i].validator.is_none() {
                            return Err(invalid("strict tool schema must validate locally"));
                        }
                        serde_json::to_value(params).map_err(|e| invalid(e.to_string()))?
                    }
                };
                tools[i].schema = Some(schema::tool(schema).map_err(invalid)?);
            }
        }
    }
    Plan {
        tools,
        parallel: output.parallel_tool_calls,
        prefilled: output.starts_in_tool_calls,
    }
    .constraint(trigger, bound, controls.dsml, tokenizer.fingerprint())
}

impl Plan<'_> {
    fn constraint(
        mut self,
        trigger_token_ids: Vec<u32>,
        bound_token_id: Option<u32>,
        dsml: u32,
        tokenizer: [u8; 16],
    ) -> Result<Constraint, RenderError> {
        if self.prefilled != trigger_token_ids.is_empty()
            || trigger_token_ids.len() > 16
            || (!self.prefilled && trigger_token_ids.last() != Some(&dsml))
            || bound_token_id == Some(u32::MAX)
            || (self.prefilled && bound_token_id.is_some())
        {
            return Err(invalid("invalid DSML trigger or bound token"));
        }
        if self.tools.is_empty() {
            return Err(invalid("expected at least one callable tool"));
        }
        // Count the plan object, tools array and two flags. Each entry adds
        // an object, name, custom flag and either a schema or a null value.
        let mut size = keel_render::tools::SchemaSize::default();
        size.charge(4).map_err(invalid)?;
        for tool in &self.tools {
            size.charge(3).map_err(invalid)?;
            size.check(tool.schema.as_ref().unwrap_or(&Value::Null), 4)
                .map_err(invalid)?;
            if tool.name.trim().is_empty()
                || tool.name.contains(['<', '>', '\0', '\r', '\n'])
                || super::output::attribute_end(tool.name).is_some()
                || tool.name.matches("::").count() > 1
            {
                return Err(invalid("tool name cannot be represented in DSML"));
            }
        }
        self.tools.sort_unstable_by_key(|tool| tool.name);
        if self
            .tools
            .windows(2)
            .any(|pair| pair[0].name == pair[1].name)
        {
            return Err(invalid("ambiguous DSML tool name"));
        }
        let payload = serde_json::to_string(&self).map_err(|e| invalid(e.to_string()))?;
        let max_bytes = STD_EXTENSIONS
            .iter()
            .find(|def| def.name == "constraint")
            .expect("std.constraint descriptor")
            .max_bytes as usize;
        if payload.len()
            + wire_sizes::KEEL_CUSTOM_CONSTRAINT
            + wire_sizes::KEEL_STD_CONSTRAINT_HDR
            + 4 * trigger_token_ids.len()
            > max_bytes
        {
            return Err(RenderError::new(
                "tool_plan_limit",
                Some("tools".into()),
                "DSML tool plan exceeds the constraint record size limit",
            ));
        }

        let mut hash = Sha256::new();
        hash.update(TOOL_SCHEMA);
        hash.update(tokenizer);
        hash.update(dsml.to_le_bytes());
        hash.update(bound_token_id.unwrap_or(u32::MAX).to_le_bytes());
        hash.update([trigger_token_ids.len() as u8]);
        for id in &trigger_token_ids {
            hash.update(id.to_le_bytes());
        }
        hash.update(payload.as_bytes());
        Ok(Constraint::Custom {
            format_id: 1,
            schema_digest: keel_engine_protocol::sha256(TOOL_SCHEMA),
            max_bytes: max_bytes as u32,
            payload,
            fallback_grammar: None,
            trigger_token_ids,
            bound_token_id,
            digest: hash.finalize()[..16].try_into().unwrap(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn semantic_key_tracks_trigger_checkpoint_and_effective_declarations() {
        let render = |reverse, bound, tokenizer, city| {
            let mut properties = serde_json::Map::new();
            for i in 0..24 {
                let index = if reverse { 23 - i } else { i };
                properties.insert(format!("key{index}"), json!({"type":"integer"}));
            }
            properties.insert("city".into(), json!({"enum":[city]}));
            let mut tools = vec![
                Tool {
                    name: "write",
                    custom: true,
                    schema: None,
                },
                Tool {
                    name: "lookup",
                    custom: false,
                    schema: Some(schema::tool(json!({"properties":properties})).unwrap()),
                },
            ];
            if reverse {
                tools.reverse();
            }
            let plan = Plan {
                tools,
                parallel: true,
                prefilled: false,
            };
            let Constraint::Custom {
                digest, payload, ..
            } = plan.constraint(vec![9], bound, 9, tokenizer).unwrap()
            else {
                panic!()
            };
            let parsed: Value = serde_json::from_str(&payload).unwrap();
            assert_eq!(
                parsed["tools"][1],
                json!({"name":"write","custom":true,"schema":null})
            );
            assert_eq!(
                parsed["tools"][0]["schema"]["properties"]
                    .as_object()
                    .unwrap()
                    .len(),
                25
            );
            digest
        };
        let digest = render(false, None, [1; 16], "Beijing");
        assert_eq!(digest, render(true, None, [1; 16], "Beijing"));
        assert_ne!(digest, render(true, Some(8), [1; 16], "Beijing"));
        assert_ne!(digest, render(false, None, [2; 16], "Beijing"));
        assert_ne!(digest, render(false, None, [1; 16], "Shanghai"));
    }

    #[test]
    fn invocation_names_cannot_start_another_attribute() {
        let check = |name| {
            Plan {
                tools: vec![Tool {
                    name,
                    custom: false,
                    schema: None,
                }],
                parallel: false,
                prefilled: true,
            }
            .constraint(vec![], None, 9, [1; 16])
        };
        for name in ["x\" y", "x\" ", "x\"\tname=\"z", "x\"\u{2003}z"] {
            assert_eq!(check(name).unwrap_err().code, "invalid_tool_schema");
        }
        for name in ["two words", "ns::a\"b", "x\""] {
            check(name).unwrap();
        }
    }

    #[test]
    fn engine_limits_include_the_complete_tool_plan() {
        let encode = |schema| {
            Plan {
                tools: vec![Tool {
                    name: "lookup",
                    custom: false,
                    schema: Some(schema),
                }],
                parallel: false,
                prefilled: true,
            }
            .constraint(vec![], None, 9, [1; 16])
        };
        let nested = (0..60).fold(json!(true), |item, _| json!({"items":item}));
        encode(nested.clone()).unwrap();
        assert!(
            encode(json!({"items":nested}))
                .unwrap_err()
                .message
                .contains("depth")
        );

        let filled = |tail| {
            let mut items = vec![vec![0; 1024]; 15];
            items.push(vec![0; tail]);
            json!({"examples":items})
        };
        encode(filled(999)).unwrap();
        assert!(encode(filled(1000)).unwrap_err().message.contains("16384"));
    }

    #[test]
    fn oversized_strict_plan_fails_as_one_unit() {
        let plan = Plan {
            tools: vec![Tool {
                name: "lookup",
                custom: false,
                schema: Some(json!({"properties":{"key":{"const":"x".repeat(524288)}}})),
            }],
            parallel: false,
            prefilled: true,
        };
        let err = plan.constraint(vec![], None, 9, [1; 16]).unwrap_err();
        assert_eq!(err.code, "tool_plan_limit");
    }
}
