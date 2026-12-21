use crate::pyjson::{self, PyMap, PyValue};

/// Recover an argument object from at most two layers of JSON.
pub fn decode(raw: &str) -> Option<PyMap> {
    if matches!(raw.trim(), "" | "null") {
        return Some(PyMap::new());
    }
    let value = match pyjson::loads(raw).ok()? {
        PyValue::Str(inner) => pyjson::loads(&inner).ok()?,
        value => value,
    };
    match value {
        PyValue::Object(fields) => Some(fields),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_objects_and_empty_arguments() {
        for raw in ["", " \t", " null ", "{}"] {
            assert_eq!(decode(raw), Some(PyMap::new()));
        }
        let fields = PyMap::from([("name".into(), PyValue::Str("value".into()))]);
        for raw in [r#"{"name":"value"}"#, r#""{\"name\":\"value\"}""#] {
            assert_eq!(decode(raw), Some(fields.clone()));
        }
    }

    #[test]
    fn rejects_invalid_non_object_and_triple_encoded_arguments() {
        for raw in ["[1]", "7", "{", r#""null""#, r#""\"{}\"" "#] {
            assert_eq!(decode(raw), None);
        }
    }
}
