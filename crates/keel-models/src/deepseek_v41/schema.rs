//! Structured sampler limits and DSML parameter rules.
use crate::custom::schema::{SchemaPolicy, for_each_subschema};
use keel_engine_protocol::schema_constants::{STD_EXTENSIONS, wire_sizes};
use keel_protocol::Json;
use keel_render::{OutputSpec, RenderError, ResponseFormatSpec, codec};
use serde_json::Value;
use std::sync::Arc;

fn record_limit() -> usize {
    STD_EXTENSIONS
        .iter()
        .find(|def| def.name == "constraint")
        .expect("std.constraint descriptor")
        .max_bytes as usize
}

fn check_name(name: &str) -> Result<(), String> {
    if name.is_empty() || name.contains(['"', '\r', '\n', '<', '>', '\0']) {
        return Err("parameter name cannot be represented in DSML".into());
    }
    Ok(())
}

pub(super) fn tool(schema: Value) -> Result<Value, String> {
    let policy = SchemaPolicy {
        require_object: true,
        check_root_name: Some(check_name),
        ..SchemaPolicy::new(record_limit())
    };
    let mut schema = policy.project(schema, true)?;
    schema.sort_all_objects();
    Ok(schema)
}

// The sampler can restrict string literals but has no character counter for
// free text. Keep the complete schema in OutputInit for the final check.
fn lower_lengths(value: &mut Value, depth: usize) -> Result<bool, String> {
    if depth > crate::custom::schema::Limits::default().max_depth {
        return Err("schema nesting exceeds the depth limit".into());
    }
    let Some(map) = value.as_object_mut() else {
        return Ok(false);
    };
    let mut check = false;
    if map.contains_key("minLength") || map.contains_key("maxLength") {
        if map.contains_key("$ref") {
            return Err("validation siblings of $ref are unsupported".into());
        }
        let mut bound = |key: &str, default| match map.remove(key) {
            None => Ok(default),
            Some(v) => v
                .as_u64()
                .ok_or_else(|| format!("{key} must be a non-negative integer")),
        };
        let min = bound("minLength", 0)?;
        let max = bound("maxLength", u64::MAX)?;
        if min > max {
            return Err("inconsistent string length bounds".into());
        }
        let allowed = |v: &Value| {
            v.as_str()
                .is_none_or(|s| (min..=max).contains(&(s.chars().count() as u64)))
        };
        if map.get("const").is_some_and(|v| !allowed(v)) {
            return Err("string constant violates length bounds".into());
        }
        if let Some(values) = map.get_mut("enum").and_then(Value::as_array_mut) {
            values.retain(allowed);
        }
        check = min > 0 || max != u64::MAX;
    }
    for_each_subschema(map, |child| {
        check |= lower_lengths(child, depth + 1)?;
        Ok(())
    })?;
    Ok(check)
}

fn response_plan(schema: &Json, strict: bool) -> Result<Json, String> {
    let policy = SchemaPolicy::new(record_limit() - wire_sizes::KEEL_STD_CONSTRAINT_HDR);
    let mut value = serde_json::to_value(schema).map_err(|e| e.to_string())?;
    let check = strict && lower_lengths(&mut value, 0)?;
    let plan = policy.response_value(value, strict)?;
    if check {
        if serde_json::to_vec(schema).map_err(|e| e.to_string())?.len() > policy.max_bytes {
            return Err("response schema exceeds the constraint record size limit".into());
        }
        let original = serde_json::to_value(schema).map_err(|e| e.to_string())?;
        codec::compile_local_schema(&original)?;
    }
    Ok(plan)
}

pub(super) fn response(schema: &mut Json, strict: bool) -> Result<(), RenderError> {
    *schema = response_plan(schema, strict).map_err(|msg| {
        RenderError::new(
            "invalid_response_schema",
            Some("response_format.json_schema.schema".into()),
            msg,
        )
    })?;
    Ok(())
}

pub(super) type ResponseCheck = Arc<dyn Fn(&str) -> bool + Send + Sync>;

pub(super) fn response_check(spec: &OutputSpec) -> Option<ResponseCheck> {
    let Some(ResponseFormatSpec::JsonSchema {
        schema,
        strict: true,
    }) = &spec.response_format
    else {
        return None;
    };
    if spec.tools_enabled() {
        return None;
    }
    // The parser factory is infallible. Fail closed if the received schema
    // cannot be rebuilt on the decode node.
    let validator = match serde_json::to_value(schema) {
        Ok(mut value) => match lower_lengths(&mut value, 0) {
            Ok(false) => return None,
            Ok(true) => serde_json::to_value(schema)
                .ok()
                .and_then(|v| codec::compile_local_schema(&v).ok()),
            Err(_) => None,
        },
        Err(_) => None,
    };
    Some(Arc::new(move |text| {
        validator.as_ref().is_some_and(|compiled| {
            serde_json::from_str(text).is_ok_and(|v| codec::valid(compiled, &v))
        })
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn string_lengths_apply_only_at_schema_positions() {
        let raw = json!({
            "type":"object",
            "properties":{
                "minLength":{"type":"array","items":{"$ref":"#/$defs/word"}},
                "label":{"const":{"minLength":"literal"}}
            },
            "$defs":{"word":{"type":"string","minLength":2,"maxLength":2,"enum":["字","汉字","abc"]}}
        });
        let mut schema: Json = serde_json::from_value(raw.clone()).unwrap();
        response(&mut schema, true).unwrap();
        let plan = serde_json::to_value(schema).unwrap();
        assert_eq!(plan["properties"], raw["properties"]);
        assert_eq!(
            plan["$defs"]["word"],
            json!({"type":"string","enum":["汉字"]})
        );
        for invalid in [
            json!({"minLength":-1}),
            json!({"minLength":1.5}),
            json!({"minLength":"2"}),
            json!({"minLength":2,"maxLength":1}),
            json!({"minLength":1,"const":""}),
            json!({"minLength":2,"enum":["字"]}),
            json!({"minLength":1,"pattern":"^x"}),
        ] {
            let mut schema = serde_json::from_value(invalid.clone()).unwrap();
            assert_eq!(
                response(&mut schema, true).unwrap_err().code,
                "invalid_response_schema"
            );
            assert_eq!(serde_json::to_value(schema).unwrap(), invalid);
        }
    }

    #[test]
    fn response_payload_leaves_room_for_the_constraint_header() {
        let available = record_limit() - wire_sizes::KEEL_STD_CONSTRAINT_HDR;
        let padding = available - r#"{"description":""}"#.len();
        let schema = |n| serde_json::from_value(json!({"description":"x".repeat(n)})).unwrap();
        response(&mut schema(padding), true).unwrap();
        let error = response(&mut schema(padding + 1), true).unwrap_err();
        assert_eq!(error.code, "invalid_response_schema");
    }

    #[test]
    fn dsml_requires_object_arguments_and_representable_root_names() {
        assert!(tool(json!({"type":"string"})).is_err());
        assert!(tool(json!({"properties":{"bad\"name":true}})).is_err());
        assert!(tool(json!({"const":{"bad\"name":1}})).is_err());
        tool(json!({"properties":{"nested":{"properties":{"bad\"name":true}}}})).unwrap();
        assert!(tool(json!({"oneOf":[{"type":"null"},{"required":["x>"]}]})).is_err());
        let mut response_schema =
            serde_json::from_value(json!({"properties":{"x>":true}})).unwrap();
        response(&mut response_schema, true).unwrap();
    }
}
