//! Admit the schema subset implemented by a structured sampler.
//! Walk only schema positions. Property names and literal data are never keywords.

use crate::schema::compile_local_schema;
use keel_protocol::Json;
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};

/// Limits on the work needed to normalize literals and prove a finite result.
#[derive(Clone, Copy)]
pub struct Limits {
    pub max_depth: usize,
    pub max_integer_chars: usize,
    pub max_enum_options: usize,
    pub max_items: u64,
    pub max_one_of: usize,
    pub max_alternatives: usize,
    pub max_expansion: usize,
    pub max_finite_visits: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_depth: 96,
            max_integer_chars: 4096,
            max_enum_options: 4096,
            max_items: 4096,
            max_one_of: 128,
            max_alternatives: 4096,
            max_expansion: 32768,
            max_finite_visits: 65536,
        }
    }
}

/// Checks root property names under the adapter's output rules.
pub type RootNameCheck = fn(&str) -> Result<(), String>;

/// Admission rules for one adapter and output format.
#[derive(Clone, Copy)]
pub struct SchemaPolicy {
    /// Select a subset of the supported keywords at schema positions only.
    pub allow_keyword: fn(&str) -> bool,
    pub limits: Limits,
    /// Maximum encoded response payload, excluding any framing.
    pub max_bytes: usize,
    /// Require a finite object alternative at the root.
    pub require_object: bool,
    /// Check root keys, including keys in literal objects and union branches.
    pub check_root_name: Option<RootNameCheck>,
}

impl SchemaPolicy {
    /// Admit the supported vocabulary and any finite root type.
    pub fn new(max_bytes: usize) -> Self {
        Self {
            allow_keyword: |_| true,
            limits: Limits::default(),
            max_bytes,
            require_object: false,
            check_root_name: None,
        }
    }

    fn allows(&self, key: &str) -> bool {
        known(key) && (self.allow_keyword)(key)
    }

    fn check_depth(&self, depth: usize) -> Result<(), String> {
        if depth > self.limits.max_depth {
            return Err(format!("schema nesting exceeds {}", self.limits.max_depth));
        }
        Ok(())
    }

    /// Project a schema and prove it admits a finite value. Loose projection
    /// drops unsupported assertions and can widen exclusive unions.
    /// The caller owns final framing and size checks for composite plans.
    pub fn project(&self, mut schema: Value, strict: bool) -> Result<Value, String> {
        if schema == true {
            schema = Value::Object(Default::default());
        }
        let mut budget = self.max_bytes;
        project(self, &mut schema, strict, 0, &mut budget)?;
        let mut check = Check::new(self);
        check.visit(&schema, &schema, true, 0)?;
        let allowed = if self.require_object { 1 } else { ANY };
        if !check.finite(&schema, &schema, allowed, 0)? {
            return Err("schema cannot generate a finite result of the required type".into());
        }
        Ok(schema)
    }

    /// Replace the response schema only after projection, size checking and
    /// local compilation all succeed.
    pub fn response(&self, schema: &mut Json, strict: bool) -> Result<(), String> {
        let value = serde_json::to_value(&*schema).map_err(|e| e.to_string())?;
        *schema = self.response_value(value, strict)?;
        Ok(())
    }

    pub fn response_value(&self, value: Value, strict: bool) -> Result<Json, String> {
        let projected = self.project(value, strict)?;
        let encoded = serde_json::to_vec(&projected).map_err(|e| e.to_string())?;
        if encoded.len() > self.max_bytes {
            return Err("response schema exceeds the constraint record size limit".into());
        }
        compile_local_schema(&projected)?;
        serde_json::from_slice(&encoded).map_err(|e| e.to_string())
    }
}

const INTEGER: u8 = 64;
const NUMBER: u8 = 4 | INTEGER;
const ANY: u8 = 127;

const OBJECT: &[&str] = &["properties", "required", "additionalProperties"];
const ARRAY: &[&str] = &[
    "prefixItems",
    "items",
    "additionalItems",
    "minItems",
    "maxItems",
];
const BOUNDS: &[&str] = &["minimum", "exclusiveMinimum", "maximum", "exclusiveMaximum"];

fn metadata(key: &str) -> bool {
    matches!(
        key,
        "$defs"
            | "definitions"
            | "$schema"
            | "$id"
            | "$comment"
            | "title"
            | "description"
            | "default"
            | "examples"
    )
}

fn known(key: &str) -> bool {
    metadata(key)
        || key.starts_with("x-")
        || matches!(
            key,
            "$ref"
                | "type"
                | "const"
                | "enum"
                | "anyOf"
                | "oneOf"
                | "example"
                | "format"
                | "deprecated"
                | "readOnly"
                | "writeOnly"
        )
        || OBJECT.contains(&key)
        || ARRAY.contains(&key)
        || BOUNDS.contains(&key)
}

fn has(schema: &Map<String, Value>, keys: &[&str]) -> bool {
    keys.iter().any(|&k| schema.contains_key(k))
}

fn types(schema: &Value) -> u8 {
    fn bit(kind: &str) -> u8 {
        match kind {
            "object" => 1,
            "array" => 2,
            "number" => NUMBER,
            "integer" => INTEGER,
            "string" => 8,
            "boolean" => 16,
            "null" => 32,
            _ => ANY,
        }
    }
    let Some(map) = schema.as_object() else {
        return ANY;
    };
    match map.get("type") {
        Some(Value::String(name)) => bit(name),
        Some(Value::Array(types)) => types
            .iter()
            .filter_map(Value::as_str)
            .fold(0, |bits, t| bits | bit(t)),
        _ if has(map, OBJECT) => 1,
        _ if has(map, ARRAY) => 2,
        _ => ANY,
    }
}

fn constants(schema: &Value) -> Option<&[Value]> {
    schema
        .get("const")
        .map(std::slice::from_ref)
        .or_else(|| schema.get("enum")?.as_array().map(Vec::as_slice))
}

// Normalize decimal spellings exactly before comparing enum and const. The
// engine reads JSON decimals as binary64, so reject nonintegral literals that
// would be printed as a different decimal by its shortest-roundtrip encoder.
fn decimal(text: &str) -> Result<(String, i32), String> {
    let (digits, exponent) = match text.split_once(['e', 'E']) {
        Some((n, e)) => (n, e.parse::<i32>().map_err(|_| "invalid literal exponent")?),
        None => (text, 0),
    };
    let fraction = digits.split_once('.').map_or(0, |(_, f)| f.len());
    let raw = digits.trim_start_matches('-').replace('.', "");
    let raw = raw.trim_start_matches('0');
    if raw.is_empty() {
        return Ok(("0".into(), 0));
    }
    let significant = raw.trim_end_matches('0');
    let scale = exponent
        .checked_sub(fraction as i32)
        .and_then(|n| n.checked_add((raw.len() - significant.len()) as i32))
        .ok_or("literal exponent out of range")?;
    let sign = if digits.starts_with('-') { "-" } else { "" };
    Ok((format!("{sign}{significant}"), scale))
}

fn normalize_literal(limits: &Limits, value: &mut Value, budget: &mut usize) -> Result<(), String> {
    match value {
        Value::Number(n) if !n.is_i64() && !n.is_u64() => {
            let (mut digits, scale) = decimal(n.as_str())?;
            if scale >= 0 {
                if digits.len() + scale as usize > limits.max_integer_chars {
                    return Err(format!(
                        "integer literal exceeds {} characters",
                        limits.max_integer_chars
                    ));
                }
                *budget = budget
                    .checked_sub(digits.len() + scale as usize)
                    .ok_or("numeric literals exceed the constraint record size limit")?;
                digits.extend(std::iter::repeat_n('0', scale as usize));
                *n = digits.parse().map_err(|_| "invalid integer literal")?;
            } else {
                let float = n
                    .as_f64()
                    .and_then(serde_json::Number::from_f64)
                    .ok_or("nonfinite literal")?;
                if decimal(float.as_str())? != (digits, scale) {
                    return Err("decimal literal would lose precision".into());
                }
                *n = float;
            }
        }
        Value::Array(items) => {
            for item in items {
                normalize_literal(limits, item, budget)?;
            }
        }
        Value::Object(fields) => {
            for item in fields.values_mut() {
                normalize_literal(limits, item, budget)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn literal_types(value: &Value, items: &[Value]) -> u8 {
    let mut kinds = 0;
    for item in items {
        if value.get("const").is_some()
            && value
                .get("enum")
                .and_then(Value::as_array)
                .is_some_and(|vs| !vs.contains(item))
        {
            continue;
        }
        kinds |= match item {
            Value::Object(_) => 1,
            Value::Array(_) => 2,
            Value::Number(n) if n.as_str().contains(['.', 'e', 'E']) => 4,
            Value::Number(n) => {
                // Bounds are 64-bit; an out-of-range integer is beyond all
                // such bounds in the direction of its sign.
                let x = n.as_str().parse::<i128>().unwrap_or_else(|_| {
                    if n.as_str().starts_with('-') {
                        i128::MIN
                    } else {
                        i128::MAX
                    }
                });
                if BOUNDS.iter().any(|&key| {
                    let Some(bound) = value
                        .get(key)
                        .and_then(Value::as_number)
                        .and_then(serde_json::Number::as_i128)
                    else {
                        return false;
                    };
                    match key {
                        "minimum" => x < bound,
                        "maximum" => x > bound,
                        "exclusiveMinimum" => x <= bound,
                        "exclusiveMaximum" => x >= bound,
                        _ => unreachable!(),
                    }
                }) {
                    continue;
                }
                INTEGER
            }
            Value::String(_) => 8,
            Value::Bool(_) => 16,
            Value::Null => 32,
        };
    }
    kinds & types(value)
}

// The sampler compares numeric literals as binary64 and does not prove
// disjointness between two objects or between two arrays.
#[derive(PartialEq, Eq, Hash)]
enum ConstantKey<'a> {
    Null,
    Bool(bool),
    Number(Option<u64>),
    String(&'a str),
    Array,
    Object,
}

fn constant_key(value: &Value) -> ConstantKey<'_> {
    match value {
        Value::Null => ConstantKey::Null,
        Value::Bool(b) => ConstantKey::Bool(*b),
        Value::Number(n) => {
            ConstantKey::Number(n.as_f64().map(|f| if f == 0.0 { 0 } else { f.to_bits() }))
        }
        Value::String(s) => ConstantKey::String(s),
        Value::Array(_) => ConstantKey::Array,
        Value::Object(_) => ConstantKey::Object,
    }
}

fn distinct_constants(left: &Value, right: &Value) -> bool {
    let (Some(a), Some(b)) = (constants(left), constants(right)) else {
        return false;
    };
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    // Keep const and small tag sets allocation-free. Index larger enums so
    // each numeric literal is parsed only once per pair of branches.
    if small.len() <= 4 {
        return small
            .iter()
            .map(constant_key)
            .all(|key| large.iter().all(|item| constant_key(item) != key));
    }
    let keys: HashSet<_> = small.iter().map(constant_key).collect();
    large.iter().all(|item| !keys.contains(&constant_key(item)))
}

fn exclusive(left: &Value, right: &Value) -> bool {
    let (a, b) = (types(left), types(right));
    if a & b == 0 || distinct_constants(left, right) {
        return true;
    }
    if a != 1 || b != 1 {
        return false;
    }
    let Some(required) = left["required"].as_array() else {
        return false;
    };
    let Some(other) = right["required"].as_array() else {
        return false;
    };
    let (small, large) = if required.len() <= other.len() {
        (required, other)
    } else {
        (other, required)
    };
    let distinct =
        |key: &str| distinct_constants(&left["properties"][key], &right["properties"][key]);
    if small.len() <= 4 {
        return small
            .iter()
            .any(|name| large.contains(name) && name.as_str().is_some_and(distinct));
    }
    let names: HashSet<_> = small.iter().filter_map(Value::as_str).collect();
    large
        .iter()
        .filter_map(Value::as_str)
        .any(|key| names.contains(key) && distinct(key))
}

fn project(
    policy: &SchemaPolicy,
    value: &mut Value,
    strict: bool,
    depth: usize,
    budget: &mut usize,
) -> Result<(), String> {
    policy.check_depth(depth)?;
    if value.is_boolean() {
        return Ok(());
    }
    let map = value
        .as_object_mut()
        .ok_or("expected a schema object or boolean")?;
    if strict {
        if let Some(key) = map.keys().find(|k| !policy.allows(k)) {
            return Err(format!("unsupported validation keyword {key}"));
        }
    } else {
        if map.contains_key("patternProperties")
            || (map.contains_key("properties") && !policy.allows("properties"))
        {
            // Dropping key declarations must not close the object to those keys.
            map.remove("additionalProperties");
        }
        map.retain(|key, _| policy.allows(key));
    }
    if map.contains_key("$ref") {
        if strict && map.keys().any(|k| k != "$ref" && !metadata(k)) {
            return Err("validation siblings of $ref are unsupported".into());
        }
        map.retain(|key, _| key == "$ref" || metadata(key));
    }
    if let Some(values) = map.get("enum")
        && values
            .as_array()
            .is_none_or(|v| v.is_empty() || v.len() > policy.limits.max_enum_options)
    {
        return Err(format!(
            "expected 1..{} enum options",
            policy.limits.max_enum_options
        ));
    }
    for key in ["const", "enum"] {
        if let Some(literal) = map.get_mut(key) {
            normalize_literal(&policy.limits, literal, budget)?;
        }
    }
    let compound = map
        .get("const")
        .is_some_and(|x| x.is_object() || x.is_array())
        || map
            .get("enum")
            .and_then(Value::as_array)
            .is_some_and(|items| items.iter().any(|x| x.is_object() || x.is_array()));
    if compound && (has(map, OBJECT) || has(map, ARRAY)) {
        if strict {
            return Err("compound constants cannot carry structural assertions".into());
        }
        map.remove("enum");
        map.remove("const");
    }
    if has(map, &["anyOf", "oneOf"]) {
        if has(map, OBJECT) || has(map, ARRAY) || has(map, BOUNDS) || has(map, &["const", "enum"]) {
            if strict {
                return Err("union with sibling assertions".into());
            }
            map.remove("oneOf");
            map.remove("anyOf");
        } else if map.contains_key("oneOf") && map.contains_key("anyOf") {
            if strict {
                return Err("cannot combine oneOf and anyOf".into());
            }
            map.remove("oneOf");
        }
        if !strict
            && let Some(branches) = map.remove("oneOf")
            && policy.allows("anyOf")
        {
            // Projecting constraints can make formerly exclusive branches overlap.
            map.insert("anyOf".into(), branches);
        }
    }
    if has(map, BOUNDS) {
        let integer = map.get("type").is_some_and(|ty| {
            ty == "integer"
                || ty
                    .as_array()
                    .is_some_and(|v| v.len() == 1 && v[0] == "integer")
        });
        let mut low = i128::MIN;
        let mut high = i128::MAX;
        for &key in BOUNDS {
            let Some(bound) = map.get_mut(key) else {
                continue;
            };
            normalize_literal(&policy.limits, bound, budget)?;
            let n = bound
                .as_i64()
                .map(i128::from)
                .or_else(|| bound.as_u64().map(i128::from));
            let Some(n) = n.filter(|_| integer) else {
                if strict {
                    return Err(format!("{key} needs an integer type and an integer bound"));
                }
                map.remove(key);
                continue;
            };
            match key {
                "minimum" => low = low.max(n),
                "maximum" => high = high.min(n),
                "exclusiveMinimum" => low = low.max(n + 1),
                "exclusiveMaximum" => high = high.min(n - 1),
                _ => unreachable!(),
            }
        }
        if low > high {
            return Err("inconsistent integer bounds".into());
        }
    }
    for key in ["minItems", "maxItems"] {
        if map
            .get(key)
            .is_some_and(|v| v.as_u64().is_none_or(|n| n > policy.limits.max_items))
        {
            if strict {
                return Err(format!("{key} must be in 0..{}", policy.limits.max_items));
            }
            map.remove(key);
        }
    }
    for_each_subschema(map, |child| {
        project(policy, child, strict, depth + 1, budget)
    })
}

/// Only schema positions carry assertions. A property name or literal can itself
/// be spelled like a validation keyword.
pub fn for_each_subschema(
    map: &mut Map<String, Value>,
    mut visit: impl FnMut(&mut Value) -> Result<(), String>,
) -> Result<(), String> {
    for (k, v) in map.iter_mut() {
        match k.as_str() {
            "properties" | "$defs" | "definitions" => {
                for child in v
                    .as_object_mut()
                    .ok_or("expected a map of schemas")?
                    .values_mut()
                {
                    visit(child)?;
                }
            }
            "oneOf" | "anyOf" | "prefixItems" | "items" if v.is_array() => {
                for child in v.as_array_mut().unwrap() {
                    visit(child)?;
                }
            }
            "items" | "additionalItems" | "additionalProperties" => visit(v)?,
            _ => {}
        }
    }
    Ok(())
}

// Keep references symbolic. Check each reachable schema once per context,
// including recursive references reached through definitions.
struct Check<'a> {
    policy: &'a SchemaPolicy,
    // Missing entries are unseen. A pending entry is in the current
    // union-only path. Structural children start independent paths.
    alternatives: HashMap<*const Value, Option<(u8, usize)>>,
    references: HashMap<&'a str, Option<(&'a Value, usize)>>,
    expanded: usize,
    finite_visits: usize,
    visited: HashSet<(*const Value, bool)>,
    active: HashSet<(*const Value, u8)>,
    productive: HashSet<(*const Value, u8)>,
}

impl<'a> Check<'a> {
    fn new(policy: &'a SchemaPolicy) -> Self {
        Self {
            policy,
            alternatives: HashMap::new(),
            references: HashMap::new(),
            expanded: 0,
            finite_visits: 0,
            visited: HashSet::new(),
            active: HashSet::new(),
            productive: HashSet::new(),
        }
    }

    // The projection is immutable. Resolve a shared chain once and charge
    // its full length on a cache hit, including when it is only a suffix.
    fn resolve(&mut self, root: &'a Value, mut value: &'a Value) -> Result<&'a Value, String> {
        let limit = self.policy.limits.max_depth;
        let mut path = Vec::new();
        let mut depth = 0;
        while let Some(reference) = value.get("$ref").and_then(Value::as_str) {
            let Some(pointer) = reference.strip_prefix('#') else {
                return Err("expected a local JSON pointer".into());
            };
            if path.len() >= limit {
                return Err("non-productive schema reference".into());
            }
            if let Some(cached) = self.references.get(pointer) {
                // Only references on this unresolved path are pending.
                let (target, hops) = cached.ok_or("non-productive schema reference")?;
                if hops > limit - path.len() {
                    return Err("non-productive schema reference".into());
                }
                depth = hops;
                value = target;
                break;
            }
            self.references.insert(pointer, None);
            path.push(pointer);
            value = root.pointer(pointer).ok_or("unresolved schema reference")?;
        }
        for pointer in path.into_iter().rev() {
            depth += 1;
            self.references.insert(pointer, Some((value, depth)));
        }
        Ok(value)
    }

    fn expand(
        &mut self,
        root: &'a Value,
        value: &'a Value,
        depth: usize,
    ) -> Result<(u8, usize), String> {
        self.policy.check_depth(depth)?;
        if value == false {
            return Ok((0, 0));
        }
        let key = std::ptr::from_ref(value);
        if let Some(result) = self.alternatives.get(&key) {
            return result.ok_or_else(|| "cyclic schema union".into());
        }
        self.alternatives.insert(key, None);
        let (kinds, count) =
            if let Some(variants) = value.get("oneOf").or_else(|| value.get("anyOf")) {
                let branches = variants.as_array().ok_or("invalid schema union")?;
                let limit = if value.get("oneOf").is_some() {
                    self.policy.limits.max_one_of
                } else {
                    self.policy.limits.max_alternatives
                };
                if branches.len() > limit {
                    return Err("schema union has too many branches".into());
                }
                let mut kinds = 0;
                let mut count = 0;
                for branch in branches {
                    let branch = self.resolve(root, branch)?;
                    let (child, size) = self.expand(root, branch, depth + 1)?;
                    kinds |= child;
                    count += size;
                    self.expanded += size;
                    if count > self.policy.limits.max_alternatives
                        || self.expanded > self.policy.limits.max_expansion
                    {
                        return Err("schema union exceeds expansion budget".into());
                    }
                }
                (kinds & types(value), count)
            } else if let Some(items) = constants(value) {
                (literal_types(value, items), items.len())
            } else {
                let kinds = types(value);
                (kinds, kinds.count_ones() as usize)
            };
        if kinds == 0 {
            return Err("schema admits no values".into());
        }
        self.alternatives.insert(key, Some((kinds, count)));
        Ok((kinds, count))
    }

    fn visit(
        &mut self,
        root: &'a Value,
        value: &'a Value,
        at_root: bool,
        depth: usize,
    ) -> Result<(), String> {
        self.policy.check_depth(depth)?;
        let value = self.resolve(root, value)?;
        if value.is_boolean() || !self.visited.insert((value, at_root)) {
            return Ok(());
        }
        self.expand(root, value, depth)?;
        let map = value
            .as_object()
            .ok_or("expected a schema object or boolean")?;
        if let Some(variants) = map.get("oneOf").or_else(|| map.get("anyOf")) {
            let mut choices = Vec::new();
            for branch in variants.as_array().ok_or("invalid schema union")? {
                let branch = self.resolve(root, branch)?;
                if branch == false {
                    continue;
                }
                if map.contains_key("oneOf")
                    && choices.iter().any(|&other| !exclusive(branch, other))
                {
                    return Err(
                        "oneOf alternatives must have disjoint types or discriminators".into(),
                    );
                }
                self.visit(root, branch, at_root && types(branch) & 1 != 0, depth + 1)?;
                choices.push(branch);
            }
            if choices.is_empty() {
                return Err("union admits no matching branch".into());
            }
            return Ok(());
        }
        let check_name = self.policy.check_root_name.filter(|_| at_root);
        if let Some(check_name) = check_name
            && let Some(items) = constants(value)
        {
            for fields in items.iter().filter_map(Value::as_object) {
                for name in fields.keys() {
                    check_name(name)?;
                }
            }
        }
        if let Some(properties) = value["properties"].as_object() {
            for (name, field) in properties {
                if let Some(check_name) = check_name {
                    check_name(name)?;
                }
                self.visit(root, field, false, depth + 1)?;
            }
        }
        if let Some(required) = value["required"].as_array() {
            for name in required.iter().filter_map(Value::as_str) {
                if let Some(check_name) = check_name {
                    check_name(name)?;
                }
                let child = value["properties"]
                    .get(name)
                    .or_else(|| map.get("additionalProperties"));
                if let Some(child) = child
                    && self.resolve(root, child)? == false
                {
                    return Err("schema forbids a required property".into());
                }
            }
        }
        for key in [
            "items",
            "prefixItems",
            "additionalItems",
            "additionalProperties",
        ] {
            if let Some(child) = map.get(key) {
                for item in child
                    .as_array()
                    .map(Vec::as_slice)
                    .unwrap_or(std::slice::from_ref(child))
                {
                    self.visit(root, item, false, depth + 1)?;
                }
            }
        }
        let min = value["minItems"].as_u64().unwrap_or(0);
        if value["maxItems"].as_u64().is_some_and(|max| min > max) {
            return Err("inconsistent array length constraints".into());
        }
        let (prefix, tail) = array_items(value);
        if min > prefix.len() as u64 && self.resolve(root, tail)? == false {
            return Err("array requires too many items".into());
        }
        for item in prefix.iter().take(min as usize) {
            if self.resolve(root, item)? == false {
                return Err("array forbids a required item".into());
            }
        }
        Ok(())
    }

    // A recursive edge is productive if there is a finite path that can
    // terminate without taking it. Check required children, not optional ones.
    fn finite(
        &mut self,
        root: &'a Value,
        value: &'a Value,
        allowed: u8,
        depth: usize,
    ) -> Result<bool, String> {
        self.policy.check_depth(depth)?;
        // A failed recursive proof depends on its active ancestors. Bound
        // repeated visits instead of memoizing an ancestor-specific failure.
        self.finite_visits += 1;
        if self.finite_visits > self.policy.limits.max_finite_visits {
            return Err("schema exceeds finite-value analysis budget".into());
        }
        let value = self.resolve(root, value)?;
        if value == false || allowed == 0 {
            return Ok(false);
        }
        let applicable = types(value) & allowed;
        let key = (std::ptr::from_ref(value), applicable);
        if self.productive.contains(&key) {
            return Ok(true);
        }
        if applicable == 0 || !self.active.insert(key) {
            return Ok(false);
        }
        let mut finite = false;
        if let Some(branches) = value
            .get("oneOf")
            .or_else(|| value.get("anyOf"))
            .and_then(Value::as_array)
        {
            for branch in branches {
                if self.finite(root, branch, applicable, depth + 1)? {
                    finite = true;
                    break;
                }
            }
        } else if constants(value).is_some() {
            finite = self.expand(root, value, depth)?.0 & applicable != 0;
        } else {
            if applicable & !3 != 0 {
                finite = true;
            }
            if !finite && applicable & 1 != 0 {
                finite = true;
                if let Some(required) = value["required"].as_array() {
                    for name in required.iter().filter_map(Value::as_str) {
                        if let Some(child) = value["properties"]
                            .get(name)
                            .or_else(|| value.get("additionalProperties"))
                            && !self.finite(root, child, ANY, depth + 1)?
                        {
                            finite = false;
                            break;
                        }
                    }
                }
            }
            if !finite && applicable & 2 != 0 {
                let min = value["minItems"].as_u64().unwrap_or(0) as usize;
                let (prefix, tail) = array_items(value);
                finite = min <= prefix.len() || self.finite(root, tail, ANY, depth + 1)?;
                for item in prefix.iter().take(min) {
                    if !self.finite(root, item, ANY, depth + 1)? {
                        finite = false;
                        break;
                    }
                }
            }
        }
        self.active.remove(&key);
        if finite {
            self.productive.insert(key);
        }
        Ok(finite)
    }
}

fn array_items(value: &Value) -> (&[Value], &Value) {
    if let Some(items) = value["items"].as_array() {
        (items.as_slice(), &value["additionalItems"])
    } else {
        (
            value["prefixItems"]
                .as_array()
                .map(Vec::as_slice)
                .unwrap_or_default(),
            &value["items"],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tool(schema: Value) -> Result<Value, String> {
        SchemaPolicy {
            require_object: true,
            ..SchemaPolicy::new(1 << 20)
        }
        .project(schema, true)
    }

    fn response(schema: &mut Json, strict: bool) -> Result<(), String> {
        SchemaPolicy::new(1 << 20).response(schema, strict)
    }

    #[test]
    fn response_budget_counts_projected_utf8_bytes_and_preserves_input_on_error() {
        let input = json!({"const":"海", "pattern":"ignored"});
        let expected = json!({"const":"海"});
        let bytes = serde_json::to_vec(&expected).unwrap().len();
        let mut schema = serde_json::from_value(input.clone()).unwrap();
        assert!(
            SchemaPolicy::new(bytes - 1)
                .response(&mut schema, false)
                .is_err()
        );
        assert_eq!(serde_json::to_value(&schema).unwrap(), input);
        SchemaPolicy::new(bytes)
            .response(&mut schema, false)
            .unwrap();
        assert_eq!(serde_json::to_value(schema).unwrap(), expected);
    }

    #[test]
    fn adapter_selects_keywords_depth_and_reference_limits() {
        let mut policy = SchemaPolicy::new(1024);
        policy.allow_keyword = |key| !matches!(key, "minimum" | "anyOf");
        policy.limits.max_depth = 1;
        let raw = json!({"properties":{"minimum":{"type":"integer","minimum":2}}});
        assert!(policy.project(raw.clone(), true).is_err());
        assert_eq!(
            policy.project(raw, false).unwrap(),
            json!({"properties":{"minimum":{"type":"integer"}}})
        );
        assert_eq!(
            policy.project(json!({"oneOf":[true]}), false).unwrap(),
            json!({})
        );
        let nested = json!({"items":{"items":true}});
        let chained = json!({"$ref":"#/$defs/x","$defs":{"x":{"$ref":"#/$defs/y"},"y":true}});
        for schema in [nested, chained] {
            assert!(policy.project(schema.clone(), true).is_err());
            SchemaPolicy::new(1024).project(schema, true).unwrap();
        }
        assert!(
            policy
                .project(json!({"$ref":"https://example.org/schema"}), true)
                .is_err()
        );
    }

    #[test]
    fn reject_union_cycles_even_when_a_finite_alternative_exists() {
        for key in ["oneOf", "anyOf"] {
            for branches in [
                json!([{"const":1},{"$ref":"#/properties/v"}]),
                json!([{"$ref":"#/properties/v"},{"const":1}]),
            ] {
                let schema = json!({"properties":{"v":{key:branches}}});
                assert!(tool(schema.clone()).is_err());
                let mut response_schema: Json = serde_json::from_value(schema).unwrap();
                assert!(response(&mut response_schema, true).is_err());
            }
        }
        assert!(
            tool(json!({
                "$defs":{"a":{"anyOf":[{"$ref":"#/$defs/b"}]},
                    "b":{"anyOf":[{"const":1},{"$ref":"#/$defs/a"}]}},
                "properties":{"v":{"$ref":"#/$defs/a"}}
            }))
            .is_err()
        );
        tool(json!({"anyOf":[
            {"type":"object","properties":{"v":{"anyOf":[{"$ref":"#"},{"type":"null"}]}}},
            {"type":"null"}
        ]}))
        .unwrap();
        let copies = vec![json!({"$ref":"#/$defs/choices"}); 65];
        let choices = (0..64).collect::<Vec<_>>();
        assert!(
            tool(json!({
                "$defs":{"choices":{"enum":choices}},
                "properties":{"v":{"anyOf":copies}}
            }))
            .unwrap_err()
            .contains("expansion")
        );
    }

    #[test]
    fn finite_literals_intersect_type_range_and_enum() {
        for invalid in [
            json!({"type":"integer","const":1.5}),
            json!({"type":"integer","enum":[true,0,1],"minimum":4}),
            json!({"type":"integer","enum":[1],"exclusiveMaximum":1}),
            json!({"type":"integer","anyOf":[{"const":1.5}]}),
            json!({"const":"c","enum":["a","b"]}),
            json!({"const":true,"enum":[1]}),
            json!({"const":9007199254740993_u64,"enum":[9007199254740992_u64]}),
            serde_json::from_str(r#"{"const":1.000000000000000000001}"#).unwrap(),
        ] {
            let schema = json!({"properties":{"optional":invalid}});
            assert!(tool(schema.clone()).is_err(), "{schema}");
            let mut response_schema: Json = serde_json::from_value(schema).unwrap();
            assert!(response(&mut response_schema, true).is_err());
        }
        let schema: Value = serde_json::from_str(
            r#"{
            "properties":{"v":{"type":"integer","const":1.0,"enum":[1e0,2],"minimum":1.0},
            "x":{"const":[0.5,1.0,{"k":2.0}],"enum":[[0.50,1,{"k":2}]]},
            "y":{"type":"integer","const":9007199254740993.0}}
        }"#,
        )
        .unwrap();
        let projected = tool(schema).unwrap();
        assert_eq!(projected["properties"]["v"]["const"], 1);
        assert_eq!(projected["properties"]["y"]["const"], 9007199254740993_u64);
    }

    #[test]
    fn response_projection_preserves_supported_restrictions_and_literals() {
        let raw = json!({
            "type":"object",
            "required":["pattern"],
            "properties":{
                "pattern":{"type":"string","pattern":"^abc$"},
                "age":{"type":"integer","minimum":1},
                "address":{"const":{"not":"a keyword"}}
            },
            "additionalProperties":false
        });
        let mut parsed: Json = serde_json::from_str(&raw.to_string()).unwrap();
        assert!(response(&mut parsed, true).unwrap_err().contains("pattern"));
        response(&mut parsed, false).unwrap();
        let mut expected = raw;
        expected["properties"]["pattern"]
            .as_object_mut()
            .unwrap()
            .remove("pattern");
        assert_eq!(serde_json::to_value(parsed).unwrap(), expected);
    }

    #[test]
    fn recursive_tools_need_a_finite_invocation() {
        let mut tree = json!({
            "$ref":"#/$defs/node",
            "$defs":{"node":{
                "type":"object",
                "properties":{"name":{"type":"string"},"next":{"$ref":"#/$defs/node"}},
                "required":["name"]
            }}
        });
        tool(tree.clone()).unwrap();
        tree["$defs"]["node"]["required"] = json!(["name", "next"]);
        assert!(tool(tree.clone()).is_err());
        tree["$defs"]["node"]["properties"]["next"] =
            json!({"anyOf":[{"type":"null"},{"$ref":"#/$defs/node"}]});
        tool(tree).unwrap();
        tool(json!({"type":["null","object"], "required":["next"], "properties":{"next":{"$ref":"#"}}})).unwrap();
        assert!(tool(json!({"$ref":"#"})).is_err());
        assert!(tool(json!({"$ref":"#/unknown"})).is_err());
    }

    #[test]
    fn one_of_large_discriminators_require_separate_values() {
        let branch = |start| {
            json!({
                "type":"object",
                "properties":{"kind":{"enum":(start..start+1024).collect::<Vec<_>>()}},
                "required":["kind"]
            })
        };
        let left = branch(0);
        let right = branch(1024);
        tool(json!({"oneOf":[left,right]})).unwrap();
        assert!(tool(json!({"oneOf":[left,branch(1023)]})).is_err());
    }

    #[test]
    fn wide_objects_must_require_the_same_discriminator() {
        let branch = |prefix, count, tag, required| {
            let mut names = (0..count)
                .map(|i| format!("{prefix}{i}"))
                .collect::<Vec<_>>();
            if required {
                names.push("kind".into());
            }
            json!({"type":"object","properties":{"kind":{"const":tag}},"required":names})
        };
        let left = branch("x", 1023, "a", true);
        for (tag, required, expected) in
            [("b", true, true), ("b", false, false), ("a", true, false)]
        {
            let right = branch("y", 511, tag, required);
            assert_eq!(exclusive(&left, &right), expected);
            assert_eq!(exclusive(&right, &left), expected);
        }
    }

    #[test]
    fn one_of_constant_overlap_respects_numeric_and_compound_semantics() {
        for (a, b, distinct) in [
            (json!(-0.0), json!(0), false),
            (json!(1.0), json!(1), false),
            (
                json!(9007199254740992u64),
                json!(9007199254740993u64),
                false,
            ),
            (json!({"a":1}), json!({"b":2}), false),
            (json!([1]), json!([2]), false),
            (json!("1"), json!(1), true),
            (json!(false), json!(0), true),
            (json!([]), json!({}), true),
            (json!(null), json!(false), true),
        ] {
            let left = json!({"enum":[a, "l0","l1","l2","l3","l4","l5","l6","l7"]});
            let right = json!({"enum":[b, "r0","r1","r2","r3","r4","r5","r6","r7"]});
            assert_eq!(distinct_constants(&left, &right), distinct, "{a} vs {b}");
            assert_eq!(distinct_constants(&right, &left), distinct, "{b} vs {a}");
        }
    }

    #[test]
    fn strict_rejects_unsupported_assertions_and_impossible_parameters() {
        for child in [
            json!({"type":"array","uniqueItems":true}),
            json!({"type":"integer","minimum":4,"exclusiveMaximum":4}),
            json!({"type":"number","minimum":1}),
            json!({"type":"array","minItems":2,"items":false}),
            json!({"type":"array","maxItems":4097}),
            json!({"const":[1],"items":true}),
            json!({"oneOf":[{"type":"number"},{"type":"integer"}]}),
            json!({"additionalProperties":false,"required":["unknown"]}),
        ] {
            assert!(
                tool(json!({"properties":{"key":child}})).is_err(),
                "{child}"
            );
        }
        let branch = |kind: &str| {
            json!({
                "type":"object","properties":{"kind":{"const":kind}},"required":["kind"]
            })
        };
        tool(json!({"oneOf":[branch("x"),branch("y")]})).unwrap();
        assert!(tool(json!({"oneOf":[branch("x"),branch("x")]})).is_err());
    }

    #[test]
    fn shared_reference_paths_preserve_the_adapter_depth_limit() {
        let mut policy = SchemaPolicy::new(1 << 20);
        policy.limits.max_depth = 48;
        let mut defs = Map::new();
        for i in 1..=48 {
            defs.insert(i.to_string(), json!({"$ref":format!("#/$defs/{}",i-1)}));
        }
        defs.insert("0".into(), json!({"type":"integer"}));
        let names: Vec<_> = (0..1024).map(|i| format!("field-{i}")).collect();
        let properties: Map<_, _> = names
            .iter()
            .map(|name| (name.clone(), json!({"$ref":"#/$defs/47"})))
            .collect();
        let mut schema =
            json!({"type":"object","properties":properties,"required":names,"$defs":defs});
        schema = policy.project(schema, true).unwrap();
        for name in ["field-0", "field-999"] {
            let mut over = schema.clone();
            over["properties"][name] = json!({"$ref":"#/$defs/48"});
            assert!(policy.project(over, true).is_err());
        }
    }
}
