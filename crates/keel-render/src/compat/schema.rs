use crate::pyjson::PyValue;

pub fn clean(mut value: PyValue) -> PyValue {
    clean_at(&mut value, SchemaPosition::Node);
    value
}

#[derive(Clone, Copy)]
enum SchemaPosition {
    Node,
    Children,
}

fn clean_at(value: &mut PyValue, position: SchemaPosition) {
    match value {
        PyValue::Object(fields) => {
            if matches!(position, SchemaPosition::Node) {
                fields.shift_remove("$schema");
            }
            for (key, value) in fields {
                let nested = match position {
                    SchemaPosition::Children => Some(SchemaPosition::Node),
                    SchemaPosition::Node => match key.as_str() {
                        "properties" | "patternProperties" | "$defs" | "definitions"
                        | "dependentSchemas" => Some(SchemaPosition::Children),
                        "items"
                        | "prefixItems"
                        | "additionalItems"
                        | "additionalProperties"
                        | "unevaluatedProperties"
                        | "unevaluatedItems"
                        | "contains"
                        | "propertyNames"
                        | "contentSchema"
                        | "not"
                        | "if"
                        | "then"
                        | "else"
                        | "allOf"
                        | "anyOf"
                        | "oneOf" => Some(SchemaPosition::Node),
                        _ => None,
                    },
                };
                if let Some(position) = nested {
                    clean_at(value, position);
                }
            }
        }
        PyValue::Array(values) => {
            for value in values {
                clean_at(value, position);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use crate::pyjson::loads;

    use super::*;

    #[test]
    fn removes_dialect_markers_from_schema_nodes_only() {
        let raw = r#"{"$schema":"root","properties":{
            "$schema":{"$schema":"property","type":"string"},
            "array":{"items":[{"$schema":"item","type":"number"},false],
                     "default":{"$schema":"literal"}}
            },"$defs":{"name":{"allOf":[{"$schema":"branch"}]}}}"#;
        let expected = r#"{"properties":{
            "$schema":{"type":"string"},
            "array":{"items":[{"type":"number"},false],"default":{"$schema":"literal"}}
            },"$defs":{"name":{"allOf":[{}]}}}"#;
        assert_eq!(clean(loads(raw).unwrap()), loads(expected).unwrap());
        assert_eq!(clean(PyValue::Bool(false)), PyValue::Bool(false));
    }
}
