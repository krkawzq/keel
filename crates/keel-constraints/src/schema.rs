//! Bound declaration work before prompt conversion or local validator compilation.
use keel_protocol::{Json, Request, ResponseFormat, ToolKind};
use serde_json::Value;
use std::{borrow::Cow, collections::HashMap, io};

struct NoExternalReferences;

impl jsonschema::Retrieve for NoExternalReferences {
    fn retrieve(
        &self,
        _: &jsonschema::Uri<String>,
    ) -> Result<serde_json::Value, Box<dyn std::error::Error + Send + Sync>> {
        Err("external schema references are unavailable".into())
    }
}

/// Compile a schema using only references resolved within the document.
pub fn compile_local_schema(schema: &serde_json::Value) -> Result<jsonschema::Validator, String> {
    jsonschema::options()
        .with_retriever(NoExternalReferences)
        .build(schema)
        .map_err(|e| e.to_string())
}

/// An arbitrary-precision number can exceed the validator's representable range.
pub fn valid(validator: &jsonschema::Validator, value: &serde_json::Value) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| validator.is_valid(value)))
        .unwrap_or(false)
}

pub const DEFAULT_MAX_TOOLS: usize = 512;
pub const MAX_TOOLS_CEILING: usize = 1024;
pub const DEFAULT_MAX_DECLARATION_BYTES: usize = 2 * 1024 * 1024;
pub const MAX_DECLARATION_BYTES_CEILING: usize = 4 * 1024 * 1024;
pub const DEFAULT_MAX_DECLARATION_NODES: usize = 65_536;
pub const MAX_DECLARATION_NODES_CEILING: usize = 131_072;

const MAX_EXPANSION: usize = 65_536;
const MAX_CONSTRAINED_BYTES: usize = 512 * 1024;
const MAX_CONSTRAINED_NODES: usize = 16_384;
const MAX_DEPTH: usize = 64;
const MAX_MEMBERS: usize = 1024;
const OBJECT_LIMIT: &str = "schema object exceeds 1024 entries";
const ARRAY_LIMIT: &str = "schema array (including enum and union options) exceeds 1024 items";
const CONSTRAINED_BYTE_LIMIT: &str =
    "constrained tool and response schemas exceed 524288 serialized bytes";

/// Configurable request-level declaration budgets. Constrained schemas
/// (strict tool parameters and JSON response schemas) remain additionally
/// bounded by the fixed compiler and constraint-wire limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SchemaLimits {
    pub max_tools: usize,
    pub max_declaration_bytes: usize,
    pub max_declaration_nodes: usize,
}

impl Default for SchemaLimits {
    fn default() -> Self {
        Self {
            max_tools: DEFAULT_MAX_TOOLS,
            max_declaration_bytes: DEFAULT_MAX_DECLARATION_BYTES,
            max_declaration_nodes: DEFAULT_MAX_DECLARATION_NODES,
        }
    }
}

impl SchemaLimits {
    pub fn validate(&self) -> Result<(), String> {
        if !(1..=MAX_TOOLS_CEILING).contains(&self.max_tools) {
            return Err(format!(
                "schema_limits.max_tools must be in 1..={MAX_TOOLS_CEILING}"
            ));
        }
        if !(1..=MAX_DECLARATION_BYTES_CEILING).contains(&self.max_declaration_bytes) {
            return Err(format!(
                "schema_limits.max_declaration_bytes must be in 1..={MAX_DECLARATION_BYTES_CEILING}"
            ));
        }
        if !(1..=MAX_DECLARATION_NODES_CEILING).contains(&self.max_declaration_nodes) {
            return Err(format!(
                "schema_limits.max_declaration_nodes must be in 1..={MAX_DECLARATION_NODES_CEILING}"
            ));
        }
        Ok(())
    }

    /// Enforce protocol ceilings even when an embedder bypasses [`Self::validate`].
    pub fn effective(&self) -> Self {
        Self {
            max_tools: self.max_tools.min(MAX_TOOLS_CEILING),
            max_declaration_bytes: self
                .max_declaration_bytes
                .min(MAX_DECLARATION_BYTES_CEILING),
            max_declaration_nodes: self
                .max_declaration_nodes
                .min(MAX_DECLARATION_NODES_CEILING),
        }
    }
}

fn declaration_byte_limit(limit: usize) -> Cow<'static, str> {
    Cow::Owned(format!(
        "tools and response schema exceed {limit} serialized bytes"
    ))
}

/// Count JSON values across schemas, including any adapter-specific framing.
pub struct SchemaSize {
    nodes: usize,
    limit: usize,
}

impl Default for SchemaSize {
    fn default() -> Self {
        Self::with_limit(MAX_CONSTRAINED_NODES)
    }
}

impl SchemaSize {
    pub fn with_limit(limit: usize) -> Self {
        Self { nodes: 0, limit }
    }

    pub fn charge(&mut self, nodes: usize) -> Result<(), Cow<'static, str>> {
        self.nodes = self.nodes.saturating_add(nodes);
        if self.nodes > self.limit {
            return Err(if self.limit == MAX_CONSTRAINED_NODES {
                Cow::Borrowed("schema value count exceeds 16384")
            } else {
                Cow::Owned(format!("schema value count exceeds {}", self.limit))
            });
        }
        Ok(())
    }

    /// Check the projected schema at its actual depth in the payload.
    pub fn check(&mut self, value: &Value, depth: usize) -> Result<(), Cow<'static, str>> {
        if depth > MAX_DEPTH {
            return Err(Cow::Borrowed("schema depth exceeds 64"));
        }
        self.charge(1)?;
        match value {
            Value::Object(fields) => {
                if fields.len() > MAX_MEMBERS {
                    return Err(Cow::Borrowed(OBJECT_LIMIT));
                }
                for child in fields.values() {
                    self.check(child, depth + 1)?;
                }
            }
            Value::Array(items) => {
                if items.len() > MAX_MEMBERS {
                    return Err(Cow::Borrowed(ARRAY_LIMIT));
                }
                for child in items {
                    self.check(child, depth + 1)?;
                }
            }
            _ => {}
        }
        Ok(())
    }
}

// Check borrowed lengths before serialization or building a pointer index.
// When `constrained` is present, charge both the total declaration budget and
// the stricter compiler/validator budget in a single pass.
fn inspect_json(
    decl: &mut SchemaSize,
    mut constrained: Option<&mut SchemaSize>,
    value: &Json,
    depth: usize,
    max_declaration_bytes: usize,
) -> Result<bool, Cow<'static, str>> {
    if depth > MAX_DEPTH {
        return Err(Cow::Borrowed("schema depth exceeds 64"));
    }
    decl.charge(1)?;
    if let Some(size) = constrained.as_deref_mut() {
        size.charge(1)?;
    }
    let mut needs_analysis = false;
    match value {
        Json::Object(fields) => {
            for (i, (name, child)) in fields.iter().enumerate() {
                if i >= MAX_MEMBERS {
                    return Err(Cow::Borrowed(OBJECT_LIMIT));
                }
                if name.len() > max_declaration_bytes {
                    return Err(declaration_byte_limit(max_declaration_bytes));
                }
                if constrained.is_some() && name.len() > MAX_CONSTRAINED_BYTES {
                    return Err(Cow::Borrowed(CONSTRAINED_BYTE_LIMIT));
                }
                if constrained.is_some() {
                    needs_analysis |= matches!(
                        name,
                        "$ref"
                            | "$dynamicRef"
                            | "$recursiveRef"
                            | "allOf"
                            | "oneOf"
                            | "pattern"
                            | "patternProperties"
                    );
                }
                needs_analysis |= inspect_json(
                    decl,
                    constrained.as_deref_mut(),
                    child,
                    depth + 1,
                    max_declaration_bytes,
                )?;
            }
        }
        Json::Array(items) => {
            if items.len() > MAX_MEMBERS {
                return Err(Cow::Borrowed(ARRAY_LIMIT));
            }
            for child in items {
                needs_analysis |= inspect_json(
                    decl,
                    constrained.as_deref_mut(),
                    child,
                    depth + 1,
                    max_declaration_bytes,
                )?;
            }
        }
        Json::String(s) if s.len() >= max_declaration_bytes => {
            return Err(declaration_byte_limit(max_declaration_bytes));
        }
        Json::String(s) if constrained.is_some() && s.len() >= MAX_CONSTRAINED_BYTES => {
            return Err(Cow::Borrowed(CONSTRAINED_BYTE_LIMIT));
        }
        // Local numeric validators require a finite binary64 conversion.
        Json::Number(n)
            if constrained.is_some() && !n.as_str().parse::<f64>().is_ok_and(f64::is_finite) =>
        {
            return Err(Cow::Borrowed("schema number exceeds the finite range"));
        }
        _ => {}
    }
    Ok(needs_analysis)
}

// Charge compact JSON including string escapes without allocating an encoded copy.
struct BytesLeft(usize);

impl io::Write for BytesLeft {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0 = self
            .0
            .checked_sub(buf.len())
            .ok_or(io::ErrorKind::WriteZero)?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Identifies the declaration rejected before validator compilation.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{field}: {message}")]
pub struct SchemaError {
    pub field: &'static str,
    pub message: Cow<'static, str>,
}

/// Charge shared request budgets using the default [`SchemaLimits`].
pub fn validate(request: &Request) -> Result<(), SchemaError> {
    validate_with(request, &SchemaLimits::default())
}

/// Charge tiered budgets across declarations and constrained schemas.
///
/// Non-strict tool declarations are bounded structurally (tool count, total
/// declaration bytes and nodes, nesting depth and container width) because they
/// enter prompt rendering only. Strict tool parameters and JSON response
/// schemas additionally share the tighter compiler/validator budgets, finite
/// numeric checks, reference-cycle checks, expansion bounds and regex checks.
pub fn validate_with(request: &Request, limits: &SchemaLimits) -> Result<(), SchemaError> {
    let limits = limits.effective();
    let tools = request.tools.as_deref().unwrap_or_default();
    let error = |field, message: Cow<'static, str>| SchemaError { field, message };
    if tools.len() > limits.max_tools {
        return Err(error(
            "tools",
            Cow::Owned(format!("tool count exceeds {}", limits.max_tools)),
        ));
    }
    let mut decl_size = SchemaSize::with_limit(limits.max_declaration_nodes);
    let mut constrained_size = SchemaSize::default();
    let mut analyses = Vec::new();
    let mut decl_bytes = BytesLeft(limits.max_declaration_bytes);
    let mut constrained_bytes = BytesLeft(MAX_CONSTRAINED_BYTES);

    for tool in tools {
        let description = match &tool.kind {
            ToolKind::Function { function } => {
                let strict = function.strict() == Some(true);
                if let Some(params) = function.parameters() {
                    let needs_analysis = inspect_json(
                        &mut decl_size,
                        strict.then_some(&mut constrained_size),
                        params,
                        1,
                        limits.max_declaration_bytes,
                    )
                    .map_err(|msg| error("tools", msg))?;
                    if needs_analysis {
                        analyses.push((params, "tools"));
                    }
                    if strict {
                        serde_json::to_writer(&mut constrained_bytes, params)
                            .map_err(|_| error("tools", Cow::Borrowed(CONSTRAINED_BYTE_LIMIT)))?;
                    }
                }
                function.description()
            }
            ToolKind::Custom { custom } => custom.description.as_deref(),
        };
        if tool.name().len() >= limits.max_declaration_bytes
            || description.is_some_and(|s| s.len() >= limits.max_declaration_bytes)
        {
            return Err(error(
                "tools",
                declaration_byte_limit(limits.max_declaration_bytes),
            ));
        }
    }
    if !tools.is_empty() {
        serde_json::to_writer(&mut decl_bytes, tools).map_err(|_| {
            error(
                "tools",
                declaration_byte_limit(limits.max_declaration_bytes),
            )
        })?;
    }
    if let Some(ResponseFormat::JsonSchema { json_schema }) = &request.response_format {
        if inspect_json(
            &mut decl_size,
            Some(&mut constrained_size),
            &json_schema.schema,
            1,
            limits.max_declaration_bytes,
        )
        .map_err(|msg| error("response_format", msg))?
        {
            analyses.push((&json_schema.schema, "response_format"));
        }
        serde_json::to_writer(&mut decl_bytes, json_schema).map_err(|_| {
            error(
                "response_format",
                declaration_byte_limit(limits.max_declaration_bytes),
            )
        })?;
        serde_json::to_writer(&mut constrained_bytes, json_schema)
            .map_err(|_| error("response_format", Cow::Borrowed(CONSTRAINED_BYTE_LIMIT)))?;
    }
    let mut remaining = MAX_EXPANSION - constrained_size.nodes;
    for (json, field) in analyses {
        let root = serde_json::to_value(json)
            .map_err(|_| error(field, Cow::Borrowed("invalid JSON schema")))?;
        let cost = Expansion::default()
            .analyze(&root)
            .map_err(|msg| error(field, Cow::Borrowed(msg)))?;
        remaining = remaining
            .checked_sub(cost)
            .ok_or_else(|| error(field, Cow::Borrowed(EXPANSION_LIMIT)))?;
    }
    Ok(())
}

const EXPANSION_LIMIT: &str = "schema expansion exceeds 65536 units";
const DEPTH_LIMIT: &str = "expanded schema depth exceeds 64";

#[derive(Clone, Copy)]
struct Cost {
    units: usize,
    height: usize,
    alternatives: usize,
}

impl Cost {
    fn add(&mut self, child: Self) -> Result<(), &'static str> {
        self.units += child.units;
        self.height = self.height.max(1 + child.height);
        if self.units > MAX_EXPANSION {
            return Err(EXPANSION_LIMIT);
        }
        Ok(())
    }
}

#[derive(Default)]
struct Expansion<'a> {
    definitions: Vec<&'a Value>,
    // None marks the current DFS path. Each reference pays the full cached
    // subtree cost, even when many branches share one definition.
    costs: HashMap<*const Value, Option<Cost>>,
    inline: HashMap<*const Value, Vec<*const Value>>,
    recursive: bool,
    resolved: HashMap<*const Value, &'a Value>,
    comparisons: usize,
}

impl<'a> Expansion<'a> {
    fn analyze(&mut self, root: &'a Value) -> Result<usize, &'static str> {
        let cost = self.visit(root, root, 1)?;
        // Definitions are available to references but do not create expansion
        // edges by themselves. Check unused definitions as independent roots.
        while let Some(definition) = self.definitions.pop() {
            self.visit(root, definition, 1)?;
        }
        if self.recursive {
            self.check_cycles()?;
        }
        Ok(cost.units.saturating_add(self.comparisons))
    }

    // A cycle must consume an object member or array item. Check the graph
    // without those edges, including paths through previously cached nodes.
    fn check_cycles(&mut self) -> Result<(), &'static str> {
        let mut incoming = HashMap::new();
        for children in self.inline.values() {
            for child in children {
                *incoming.entry(*child).or_insert(0usize) += 1;
            }
        }
        let mut ready: Vec<_> = self
            .inline
            .keys()
            .copied()
            .filter(|key| !incoming.contains_key(key))
            .collect();
        while let Some(key) = ready.pop() {
            for child in self.inline.remove(&key).unwrap_or_default() {
                if let Some(count) = incoming.get_mut(&child) {
                    *count -= 1;
                    if *count == 0 {
                        ready.push(child);
                    }
                }
            }
        }
        if !self.inline.is_empty() {
            return Err("cyclic schema $ref without object or array descent");
        }
        Ok(())
    }

    fn inline_child(
        &mut self,
        root: &'a Value,
        parent: &Value,
        child: &'a Value,
        depth: usize,
    ) -> Result<Cost, &'static str> {
        self.inline.entry(parent).or_default().push(child);
        self.visit(root, child, depth + 1)
    }

    // Both the local sampler projection and engine compare constants across
    // oneOf branches, including discriminators shared by required fields.
    fn charge_pairs(&mut self, branches: &'a [Value]) -> Result<(), &'static str> {
        let mut counts: HashMap<_, Vec<(Option<&str>, usize)>> = HashMap::new();
        let mut record = |key, kind: Option<&'a str>, schema: &Value| {
            let count = if schema.get("const").is_some() {
                1
            } else if let Some(values) = schema.get("enum").and_then(Value::as_array) {
                values.len()
            } else {
                return Ok(());
            };
            // Empty sets contribute no pairs. Retaining them would let
            // repeated references grow the scan without spending budget.
            if count == 0 {
                return Ok(());
            }
            let previous = counts.entry(key).or_default();
            for &(other_kind, other) in previous.iter() {
                if kind.is_some() && other_kind.is_some() && kind != other_kind {
                    continue;
                }
                self.comparisons += (count * other).div_ceil(64);
                if self.comparisons > MAX_EXPANSION {
                    return Err(EXPANSION_LIMIT);
                }
            }
            previous.push((kind, count));
            Ok(())
        };
        for branch in branches {
            let schema = self
                .resolved
                .get(&std::ptr::from_ref(branch))
                .copied()
                .unwrap_or(branch);
            let kind = match schema.get("type").and_then(Value::as_str) {
                Some("integer") => Some("number"),
                other => other,
            };
            record(None, kind, schema)?;
            if let (Some(required), Some(properties)) = (
                schema.get("required").and_then(Value::as_array),
                schema.get("properties").and_then(Value::as_object),
            ) {
                for name in required.iter().filter_map(Value::as_str) {
                    if let Some(field) = properties.get(name) {
                        record(Some(name), None, field)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn visit(
        &mut self,
        root: &'a Value,
        node: &'a Value,
        depth: usize,
    ) -> Result<Cost, &'static str> {
        if depth > MAX_DEPTH {
            return Err(DEPTH_LIMIT);
        }
        let key = std::ptr::from_ref(node);
        if let Some(cached) = self.costs.get(&key) {
            let Some(cost) = *cached else {
                self.recursive = true;
                return Ok(Cost {
                    units: 1,
                    height: 1,
                    alternatives: 1,
                });
            };
            if depth + cost.height - 1 > MAX_DEPTH {
                return Err(DEPTH_LIMIT);
            }
            return Ok(cost);
        }
        self.costs.insert(key, None);
        let mut cost = Cost {
            units: 1,
            height: 1,
            alternatives: 1,
        };
        if let Some(fields) = node.as_object() {
            for (name, child) in fields {
                match name.as_str() {
                    "$ref" | "$dynamicRef" | "$recursiveRef" => {
                        if let Some(fragment) = child.as_str().and_then(|s| s.strip_prefix('#')) {
                            // Samplers can consume a plain JSON pointer or a URI fragment.
                            let target = root.pointer(fragment).or_else(|| {
                                let decoded = percent_encoding::percent_decode_str(fragment)
                                    .decode_utf8()
                                    .ok()?;
                                root.pointer(&decoded)
                            });
                            if let Some(target) = target {
                                let nested = self.inline_child(root, node, target, depth)?;
                                if name == "$ref" {
                                    let resolved = self
                                        .resolved
                                        .get(&std::ptr::from_ref(target))
                                        .copied()
                                        .unwrap_or(target);
                                    self.resolved.insert(key, resolved);
                                }
                                cost.alternatives =
                                    cost.alternatives.saturating_mul(nested.alternatives);
                                cost.add(nested)?;
                            }
                        }
                    }
                    "pattern" => {
                        if let Some(pattern) = child.as_str() {
                            check_pattern(pattern)?;
                        }
                    }
                    "properties" | "patternProperties" | "dependentSchemas" | "dependencies"
                    | "$defs" | "definitions" => {
                        if let Some(children) = child.as_object() {
                            for (property, sub) in children {
                                if name == "patternProperties" {
                                    check_pattern(property)?;
                                }
                                if matches!(name.as_str(), "$defs" | "definitions") {
                                    self.definitions.push(sub);
                                } else if matches!(
                                    name.as_str(),
                                    "dependentSchemas" | "dependencies"
                                ) {
                                    cost.add(self.inline_child(root, node, sub, depth)?)?;
                                } else {
                                    cost.add(self.visit(root, sub, depth + 1)?)?;
                                }
                            }
                        }
                    }
                    "items"
                    | "prefixItems"
                    | "additionalItems"
                    | "additionalProperties"
                    | "unevaluatedProperties"
                    | "unevaluatedItems"
                    | "contains"
                    | "propertyNames" => {
                        if let Some(branches) = child.as_array() {
                            for branch in branches {
                                cost.add(self.visit(root, branch, depth + 1)?)?;
                            }
                        } else {
                            cost.add(self.visit(root, child, depth + 1)?)?;
                        }
                    }
                    "contentSchema" | "not" | "if" | "then" | "else" => {
                        cost.add(self.inline_child(root, node, child, depth)?)?;
                    }
                    "allOf" | "anyOf" | "oneOf" => {
                        // Intersecting several unions can require their Cartesian
                        // product. Independent object fields stay additive.
                        let intersection = name == "allOf";
                        let mut choices = usize::from(intersection);
                        if let Some(branches) = child.as_array() {
                            for branch in branches {
                                let nested = self.inline_child(root, node, branch, depth)?;
                                cost.add(nested)?;
                                choices = if intersection {
                                    choices.saturating_mul(nested.alternatives)
                                } else {
                                    choices.saturating_add(nested.alternatives)
                                };
                            }
                            if name == "oneOf" {
                                self.charge_pairs(branches)?;
                            }
                        }
                        cost.alternatives = cost.alternatives.saturating_mul(choices.max(1));
                    }
                    "enum" | "const" => {
                        let mut literal = SchemaSize::default();
                        literal.check(child, 1).map_err(|msg| match msg {
                            Cow::Borrowed(s) => s,
                            Cow::Owned(_) => "schema value count exceeds 16384",
                        })?;
                        cost.add(Cost {
                            units: literal.nodes,
                            height: 1,
                            alternatives: 1,
                        })?;
                    }
                    _ => {}
                }
            }
        }
        cost.units = cost.units.max(cost.alternatives);
        if cost.units > MAX_EXPANSION {
            return Err(EXPANSION_LIMIT);
        }
        self.costs.insert(key, Some(cost));
        Ok(cost)
    }
}

fn check_pattern(pattern: &str) -> Result<(), &'static str> {
    if pattern.len() > 4096 {
        return Err("schema pattern exceeds 4096 bytes");
    }
    check_pattern_numbers(pattern)?;
    let tree = fancy_regex::Expr::parse_tree(pattern)
        .map_err(|_| "invalid or overly complex schema pattern")?;
    pattern_cost(&tree.expr).map(|_| ())
}

fn check_pattern_numbers(pattern: &str) -> Result<(), &'static str> {
    // The parser allocates a bit set for numeric group IDs before producing
    // an AST. Its named and relative forms can also contain numeric IDs.
    let too_large =
        |digits: &str| !digits.is_empty() && digits.parse::<usize>().unwrap_or(usize::MAX) > 4096;
    for prefix in [r"\k<", r"\k'", r"\g<", r"\g'", "?P=", "?P>", "?("] {
        for (i, _) in pattern.match_indices(prefix) {
            if prefix == "?(" && !pattern[..i].ends_with(['(', ')', ' ', '\r', '\n', '\t']) {
                continue;
            }
            let group = pattern[i + prefix.len()..]
                .trim_start_matches(['<', '\''])
                .split(['>', '\'', ')'])
                .next()
                .unwrap_or_default();
            if group
                .split(['+', '-'])
                .any(|id| id.bytes().all(|b| b.is_ascii_digit()) && too_large(id))
            {
                return Err("schema pattern group number exceeds 4096");
            }
        }
    }
    // Decimal overflow can make a counted repeat look like literal text or
    // the unbounded sentinel. Preserve escaped braces and character classes.
    let mut escaped = false;
    let mut class = false;
    for (i, ch) in pattern.char_indices() {
        if escaped {
            escaped = matches!(ch, 'x' | 'u' | 'U') && pattern[i + 1..].starts_with('{');
            continue;
        }
        match ch {
            '\\' => escaped = true,
            '[' => class = true,
            ']' => class = false,
            '{' if !class => {
                let rest = &pattern[i + 1..];
                let end = rest
                    .find(|c: char| c != ',' && !c.is_ascii_digit())
                    .unwrap_or(rest.len());
                if rest[end..].starts_with('}') && rest[..end].split(',').any(too_large) {
                    return Err("schema pattern repetition exceeds 4096");
                }
            }
            _ => {}
        }
    }
    Ok(())
}

// The second result identifies a variable-width repetition that can be
// repartitioned under another quantifier. A required separator breaks the
// ambiguity in common list and path patterns such as (?:/[a-z]+)+.
fn pattern_cost(expr: &fancy_regex::Expr) -> Result<(usize, bool), &'static str> {
    use fancy_regex::Expr::*;
    match expr {
        Group(child) | AtomicGroup(child) | LookAround(child, _) => pattern_cost(child),
        Repeat { child, lo, hi, .. } => {
            let unbounded = *hi == usize::MAX;
            let copies = if unbounded { (*lo).max(1) } else { *hi };
            if copies > 4096 || *lo > 4096 || lo > hi {
                return Err("schema pattern repetition exceeds 4096");
            }
            let (units, ambiguous) = pattern_cost(child)?;
            if *hi > 1 && ambiguous {
                return Err("schema pattern contains ambiguous nested repetition");
            }
            let cost = units.saturating_mul(copies);
            if cost > MAX_EXPANSION {
                return Err("schema pattern expansion exceeds 65536 units");
            }
            Ok((cost, lo != hi || ambiguous))
        }
        Alt(children) | Concat(children) => {
            let mut cost = 0;
            let mut variable = 0;
            for child in children {
                let (units, ambiguous) = pattern_cost(child)?;
                cost += units;
                variable += usize::from(ambiguous);
            }
            if cost > MAX_EXPANSION {
                return Err("schema pattern expansion exceeds 65536 units");
            }
            let ambiguous = if matches!(expr, Alt(_)) {
                variable > 0 || overlapping_alternatives(children)
            } else {
                variable == children.len() || (variable > 0 && homogeneous_repeat(children))
            };
            Ok((cost, ambiguous))
        }
        Conditional { .. } | SubroutineCall(_) | UnresolvedNamedSubroutineCall { .. } => {
            Err("unsupported recursive or conditional schema pattern")
        }
        _ => Ok((1, false)),
    }
}

fn ungroup(mut expr: &fancy_regex::Expr) -> &fancy_regex::Expr {
    while let fancy_regex::Expr::Group(child) = expr {
        expr = child;
    }
    expr
}

// A required atom is not a separator if the repeat can absorb it too.
fn homogeneous_repeat(children: &[fancy_regex::Expr]) -> bool {
    use fancy_regex::Expr::*;
    let atom = |expr| match ungroup(expr) {
        Repeat { child, .. } => ungroup(child),
        other => other,
    };
    children.iter().any(|expr| {
        let Repeat { child, lo, hi, .. } = ungroup(expr) else {
            return false;
        };
        lo != hi
            && (matches!(ungroup(child), Any { .. })
                || children.iter().all(|other| {
                    matches!(ungroup(other), Assertion(_) | LookAround(..) | Empty)
                        || atom(other) == ungroup(child)
                }))
    })
}

fn overlapping_alternatives(children: &[fancy_regex::Expr]) -> bool {
    use fancy_regex::Expr;
    fn sequence(expr: &Expr) -> &[Expr] {
        match ungroup(expr) {
            Expr::Concat(parts) => parts,
            atom => std::slice::from_ref(atom),
        }
    }
    children.iter().enumerate().any(|(i, a)| {
        children[..i]
            .iter()
            .any(|b| sequence(a).starts_with(sequence(b)) || sequence(b).starts_with(sequence(a)))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_protocol::{Surface, convert};
    use serde_json::json;

    fn request(body: Value) -> Request {
        let mut body = body;
        body["messages"] = json!([{"role":"user","content":"lookup"}]);
        convert(Surface::Chat, &serde_json::to_vec(&body).unwrap(), &[])
            .unwrap()
            .request
    }

    fn check(schema: Value) -> Result<(), SchemaError> {
        validate(&request(
            json!({"response_format":{"type":"json_schema","json_schema":{"schema":schema}}}),
        ))
    }

    #[test]
    fn size_includes_unused_definitions_and_literal_data() {
        let mut size = SchemaSize::default();
        size.check(&json!(vec![0; 1024]), 1).unwrap();
        size.check(&Value::Null, 64).unwrap();
        assert!(size.check(&Value::Null, 65).is_err());
        size.charge(16384 - 1026).unwrap();
        assert!(size.check(&Value::Null, 1).is_err());
        let cases = [
            (json!({"$defs":{"unused":{"enum":vec![0;1025]}}}), "1024"),
            (json!({"default":vec![vec![0;1024];16]}), "16384"),
            (json!({"description":"\n".repeat(262144)}), "bytes"),
            (
                json!({"properties":(0..1025).map(|i|(i.to_string(),json!({}))).collect::<serde_json::Map<_,_>>()}),
                "1024",
            ),
        ];
        for (schema, reason) in cases {
            assert!(check(schema).unwrap_err().message.contains(reason));
        }
    }

    #[test]
    fn request_budgets_are_shared_before_tool_selection() {
        let strict_tools = (0..256)
            .map(|i| {
                json!({"name":format!("read_{i}"),"strict":true,
            "parameters":{"enum":vec![0;62]}})
            })
            .collect::<Vec<_>>();
        validate(&request(json!({"tools":strict_tools}))).unwrap();
        let combined = request(json!({"tools":strict_tools, "tool_choice":"none",
            "response_format":{"type":"json_schema","schema":true}}));
        assert!(validate(&combined).unwrap_err().message.contains("16384"));

        let text = "x".repeat(MAX_CONSTRAINED_BYTES / 2);
        let strict_bytes = request(json!({"tools":[{"type":"function","function":{
            "name":"read","strict":true,"parameters":{"description":text}
        }}],
            "response_format":{"type":"json_schema","schema":{"description":text}}}));
        assert!(
            validate(&strict_bytes)
                .unwrap_err()
                .message
                .contains("bytes")
        );

        let big_text = "x".repeat(DEFAULT_MAX_DECLARATION_BYTES / 2);
        let decl_bytes = request(json!({"functions":[{"name":"read","description":big_text}],
            "response_format":{"type":"json_schema","schema":{"description":"ok"}}}));
        validate(&decl_bytes).unwrap();
        let over_decl_bytes = request(json!({"functions":[
            {"name":"read_a","description":big_text},
            {"name":"read_b","description":big_text}
        ]}));
        assert!(
            validate(&over_decl_bytes)
                .unwrap_err()
                .message
                .contains("bytes")
        );
    }

    #[test]
    fn tiered_budgets_separate_non_strict_declarations_from_constrained_schemas() {
        // 512 non-strict tools exceeding 512 KiB and 16,384 nodes stay within
        // the default declaration budget, even alongside a valid response schema.
        let desc = "d".repeat(1200);
        let tools = (0..DEFAULT_MAX_TOOLS)
            .map(|i| {
                json!({
                    "type": "function",
                    "function": {
                        "name": format!("tool_{i:03}"),
                        "description": desc,
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "items": {"enum": (0..40).collect::<Vec<_>>()},
                                "expr": {"type": "string", "pattern": "(a+)+$"},
                                "self_ref": {"$ref": "#"}
                            }
                        }
                    }
                })
            })
            .collect::<Vec<_>>();
        validate(&request(json!({
            "tools": tools,
            "response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}
        })))
        .unwrap();

        // 513 tools exceed the default 512 limit, but pass when raised via SchemaLimits.
        let mut wide = tools;
        wide.push(json!({"type": "function", "function": {"name": "tool_512"}}));
        let wide_req = request(json!({"tools": wide}));
        assert!(validate(&wide_req).unwrap_err().message.contains("512"));
        let raised = SchemaLimits {
            max_tools: MAX_TOOLS_CEILING,
            ..SchemaLimits::default()
        };
        validate_with(&wide_req, &raised).unwrap();

        // Non-strict tools still enforce structural depth, container width and node limits.
        let deep = (0..64).fold(json!(true), |child, _| json!({"items": child}));
        assert!(
            validate(&request(
                json!({"tools": [{"name": "deep", "parameters": deep}]})
            ))
            .unwrap_err()
            .message
            .contains("depth")
        );
        assert!(
            validate(&request(
                json!({"tools": [{"name": "wide_enum", "parameters": {"enum": vec![0; 1025]}}]})
            ))
            .unwrap_err()
            .message
            .contains("1024")
        );
        let tight = SchemaLimits {
            max_declaration_nodes: 4,
            ..SchemaLimits::default()
        };
        assert!(
            validate_with(
                &request(json!({"tools": [{"name": "t", "parameters": {"a": [1, 2, 3]}}]})),
                &tight
            )
            .unwrap_err()
            .message
            .contains("4")
        );

        // Direct callers cannot bypass protocol ceilings by skipping SchemaLimits::validate.
        let unvalidated_wide = SchemaLimits {
            max_tools: MAX_TOOLS_CEILING + 500,
            ..SchemaLimits::default()
        };
        let too_many: Vec<Value> = (0..=MAX_TOOLS_CEILING)
            .map(|i| json!({"type": "function", "function": {"name": format!("t_{i}")}}))
            .collect();
        let err =
            validate_with(&request(json!({"tools": too_many})), &unvalidated_wide).unwrap_err();
        assert!(err.message.contains("1024"), "{}", err.message);

        // When max_declaration_bytes is tightened below 512 KiB, a strict tool
        // exceeding that smaller budget reports the configured limit rather than 524288.
        let small_bytes = SchemaLimits {
            max_declaration_bytes: 1024,
            ..SchemaLimits::default()
        };
        let strict_enum = request(json!({"tools": [{
            "type": "function",
            "function": {
                "name": "pick",
                "strict": true,
                "parameters": {"type": "object", "properties": {"n": {"enum": vec![0; 600]}}}
            }
        }]}));
        let err = validate_with(&strict_enum, &small_bytes).unwrap_err();
        assert!(err.message.contains("1024"), "{}", err.message);
        assert!(!err.message.contains("524288"), "{}", err.message);

        // SchemaLimits::validate enforces positive values within ceilings.
        assert!(SchemaLimits::default().validate().is_ok());
        for bad in [
            SchemaLimits {
                max_tools: 0,
                ..Default::default()
            },
            SchemaLimits {
                max_tools: MAX_TOOLS_CEILING + 1,
                ..Default::default()
            },
            SchemaLimits {
                max_declaration_bytes: 0,
                ..Default::default()
            },
            SchemaLimits {
                max_declaration_bytes: MAX_DECLARATION_BYTES_CEILING + 1,
                ..Default::default()
            },
            SchemaLimits {
                max_declaration_nodes: 0,
                ..Default::default()
            },
            SchemaLimits {
                max_declaration_nodes: MAX_DECLARATION_NODES_CEILING + 1,
                ..Default::default()
            },
        ] {
            assert!(bad.validate().is_err());
        }
    }

    #[test]
    fn schema_keywords_do_not_apply_to_literal_data_or_property_names() {
        let data = json!({"$ref":"#","pattern":"(x+)+","anyOf":[{"$ref":"#"}]});
        check(json!({
            "properties":{"pattern":{"const":data},"$ref":{"enum":[data]}},
            "examples":[data],"default":data,
            "$defs":{"a/b~c":{"type":"string"}},"anyOf":[{"$ref":"#/$defs/a~1b~0c"}]
        }))
        .unwrap();
        for schema in [
            json!({"$ref":"#"}),
            json!({"$defs":{"a%20b":{"$ref":"#/$defs/a%20b"}}}),
            json!({"$defs":{"a/b":{"$ref":"#/%24defs/a~1b"}}}),
            json!({"definitions":{"a":{"$ref":"#/definitions/b"},"b":{"allOf":[{"$ref":"#/definitions/a"}]}}}),
        ] {
            assert!(check(schema).unwrap_err().message.contains("cyclic"));
        }
    }

    #[test]
    fn shared_subtrees_pay_each_expansion_even_when_memoized() {
        let union = json!({"anyOf":[{"type":"integer"},{"type":"string"}]});
        assert_eq!(
            check(json!({"allOf":vec![union;17]})).unwrap_err().message,
            EXPANSION_LIMIT
        );
        let mut defs = json!({"0":{"enum":(0..128).collect::<Vec<_>>()}});
        for i in 1..=10 {
            let child = json!({"$ref":format!("#/$defs/{}", i-1)});
            defs[i.to_string()] = json!({"oneOf":[child,child]});
        }
        assert_eq!(
            check(json!({"$defs":defs,"$ref":"#/$defs/10"}))
                .unwrap_err()
                .message,
            EXPANSION_LIMIT
        );
        let mut chain = json!({"0":true});
        for i in 1..=64 {
            chain[i.to_string()] = json!({"$ref":format!("#/$defs/{}", i-1)});
        }
        assert_eq!(
            check(json!({"$defs":chain,"$ref":"#/$defs/64"}))
                .unwrap_err()
                .message,
            DEPTH_LIMIT
        );
    }

    #[test]
    fn expansion_is_shared_across_tools_and_response_before_selection() {
        let schema = |count| {
            let fields = (0..count)
                .map(|i| (format!("field_{i}"), json!({"$ref":"#/$defs/a~1b~0c"})))
                .collect::<serde_json::Map<_, _>>();
            json!({"$defs":{"a/b~c":{"enum":(0..1024).collect::<Vec<_>>()}},
                "properties":fields})
        };
        let combined = |fields| {
            request(json!({
                "tools":[{"name":"lookup","strict":true,"parameters":schema(31)}],
                "tool_choice":"none",
                "response_format":{"type":"json_schema","schema":schema(fields)}
            }))
        };
        // Each declaration fits on its own. Combined, the extra reference
        // crosses the expansion budget without approaching the value cap.
        check(schema(31)).unwrap();
        validate(&combined(30)).unwrap();
        let error = validate(&combined(31)).unwrap_err();
        assert_eq!(error.field, "response_format");
        assert_eq!(error.message, EXPANSION_LIMIT);
    }

    #[test]
    fn local_reference_depth_is_independent_of_cache_warmup_order() {
        let mut defs = json!({"0":true});
        for i in 1..=62 {
            defs[i.to_string()] = json!({"$ref":format!("#/$defs/{}", i-1)});
        }
        let chain = |last, reverse| {
            let mut paths = [
                json!({"$ref":"#/$defs/30"}),
                json!({"$ref":format!("#/$defs/{last}")}),
            ];
            if reverse {
                paths.reverse();
            }
            json!({"$defs":defs,"anyOf":paths})
        };
        for reverse in [false, true] {
            // The union and its branch add two levels above the definition chain.
            check(chain(61, reverse)).unwrap();
            assert_eq!(check(chain(62, reverse)).unwrap_err().message, DEPTH_LIMIT);
        }
    }

    #[test]
    fn mutual_recursion_requires_descent_on_every_cycle() {
        let mut schema = json!({
            "$defs":{
                "node":{"properties":{"list":{"$ref":"#/$defs/list"}}},
                "list":{"items":{"$ref":"#/$defs/node"}}
            },
            "$ref":"#/$defs/node"
        });
        check(schema.clone()).unwrap();
        schema["$defs"]["list"]["anyOf"] = json!([{"$ref":"#/$defs/node"}, {"type":"null"}]);
        check(schema.clone()).unwrap();
        schema["$defs"]["node"]["if"] = json!({"$ref":"#/$defs/list"});
        assert!(check(schema).unwrap_err().message.contains("cyclic"));
    }

    #[test]
    fn empty_one_of_sets_do_not_change_the_budget_for_nonempty_branches() {
        let mut branches = vec![json!({"$ref":"#/$defs/empty"}); 1020];
        for i in 0..4 {
            branches.push(json!({"enum":(i*1024..(i+1)*1024).collect::<Vec<_>>()}));
        }
        let schema = |n| json!({"$defs":{"empty":{"enum":[]}},"oneOf":&branches[..n]});
        check(schema(1023)).unwrap();
        assert_eq!(check(schema(1024)).unwrap_err().message, EXPANSION_LIMIT);
    }

    #[test]
    fn integer_and_number_branches_share_one_of_comparison_work() {
        let variants = (0..4)
            .map(|i| {
                (
                    i.to_string(),
                    json!({
                        "type":if i % 2 == 0 { "integer" } else { "number" },
                        "enum":(i*1024..(i+1)*1024).collect::<Vec<_>>()
                    }),
                )
            })
            .collect::<serde_json::Map<_, _>>();
        let schema = |n| {
            json!({
                "$defs":variants,
                "oneOf":(0..n).map(|i| json!({"$ref":format!("#/$defs/{i}")})).collect::<Vec<_>>()
            })
        };
        check(schema(3)).unwrap();
        assert_eq!(check(schema(4)).unwrap_err().message, EXPANSION_LIMIT);
    }

    #[test]
    fn recursion_must_descend_into_an_instance_child() {
        check(json!({"$ref":"#/$defs/node","$defs":{"node":{
            "type":"object","properties":{
                "children":{"type":"array","items":{"$ref":"#/$defs/node"}},
                "next":{"anyOf":[{"type":"null"},{"$ref":"#/$defs/node"}]}
            }
        }}}))
        .unwrap();
        for schema in [
            json!({"oneOf":[{"type":"string"},{"$ref":"#"}]}),
            json!({"properties":{"child":{"$ref":"#"}},"anyOf":[{"$ref":"#/properties/child"}]}),
            json!({"dependentSchemas":{"x":{"$ref":"#"}}}),
        ] {
            assert!(check(schema).unwrap_err().message.contains("cyclic"));
        }
    }

    #[test]
    fn one_of_charges_enum_pairs_and_required_discriminators() {
        let choices = (0..4)
            .map(|i| {
                json!({
                    "enum":(i*1024..(i+1)*1024).collect::<Vec<_>>()
                })
            })
            .collect::<Vec<_>>();
        check(json!({"anyOf":choices})).unwrap();
        check(json!({"oneOf":&choices[..3]})).unwrap();
        let strings = (0..2).map(|i| json!({
            "type":"string", "enum":(i*1024..(i+1)*1024).map(|n|n.to_string()).collect::<Vec<_>>()
        }));
        let numbers = choices[..2]
            .iter()
            .map(|v| json!({"type":"integer","enum":v["enum"]}));
        check(json!({"oneOf":strings.chain(numbers).collect::<Vec<_>>()})).unwrap();
        let objects = choices
            .iter()
            .map(|variant| {
                json!({
                    "type":"object","required":["tag"],"properties":{"tag":variant}
                })
            })
            .collect::<Vec<_>>();
        for schema in [
            json!({"oneOf":choices}),
            json!({"oneOf":objects}),
            json!({"$defs":{"v":choices},"oneOf":(0..4).map(|i|
                json!({"$ref":format!("#/$defs/v/{i}")})).collect::<Vec<_>>()}),
        ] {
            assert_eq!(check(schema).unwrap_err().message, EXPANSION_LIMIT);
        }
    }

    #[test]
    fn input_limits_precede_validator_compilation() {
        let raw = br#"{"messages":[{"role":"user","content":"x"}],"tools":[{"name":"lookup","strict":true,"parameters":{"properties":{"x":{"const":1e9999}}}}]}"#;
        let req = convert(Surface::Chat, raw, &[]).unwrap().request;
        assert!(validate(&req).is_err());
        let deep = (0..100).fold(json!(true), |v, _| json!({"items":v}));
        assert!(check(deep).unwrap_err().message.contains("depth"));
        for pointer in ["#/%ff", "#/不合法~", "#/values/99999999999999999999999999"] {
            let _ = check(json!({"$ref":pointer,"values":[{}]}));
        }
        assert!(convert(Surface::Chat, b"{\"\xff\":1}", &[]).is_err());
    }

    #[test]
    fn patterns_allow_delimited_repetition_escapes_and_lookahead() {
        for pattern in [
            r"^(?:/[a-z]+)+$",
            r"^(?:\d{1,3}\.){3}\d{1,3}$",
            r"^[+*?{}]+$",
            r"^\{10000\}$",
            r"^\u{12345}$",
            r"^a?(123456)$",
            r"^(?=.{1,64}$)[a-z0-9]+(?:[_.-][a-z0-9]+)*$",
            r"^(?:red|green|blue)+$",
            r"^[\p{L}\d_-]{1,64}$",
        ] {
            check_pattern(pattern).unwrap_or_else(|msg| panic!("{pattern}: {msg}"));
        }
        for pattern in [
            "(a+)+$",
            "(?:a|aa)*",
            "(.*)*",
            "x{10000}",
            "a{1,99999}",
            "(ab{512}){256}",
            "(?:aa+)+$",
            "(?:a+a)+$",
            "(?:.*a)+$",
            "(?:(a)|aa)+$",
            "x{9999999999999999999999999999999999999}",
            "a{99999,1}",
            r"\k<1000000>",
            r"(?P=999999999)",
            r"\g<-9223372036854775808>",
            &"(".repeat(4096),
            &"a".repeat(4097),
        ] {
            assert!(check_pattern(pattern).is_err(), "{pattern}");
        }
        assert!(check(json!({"patternProperties":{"(a+)+":true}})).is_err());
    }
}
