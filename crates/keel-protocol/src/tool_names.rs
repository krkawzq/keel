use std::collections::{HashMap, HashSet};

use crate::{Tool, ToolKind, ToolOrigin};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ToolType {
    Function,
    Custom,
}

/// Maps each tool's protocol identity and model name to its declaration index.
pub struct ToolTable<'a> {
    by_origin: HashMap<(ToolType, Option<&'a str>, &'a str), usize>,
    by_model: HashMap<&'a str, usize>,
    qualified: HashMap<(ToolType, usize), Vec<usize>>,
    unique_leaf: HashMap<(ToolType, &'a str), Option<usize>>,
    tools: &'a [Tool],
}

impl<'a> ToolTable<'a> {
    pub fn new(tools: &'a [Tool]) -> Self {
        let mut table = Self {
            by_origin: HashMap::with_capacity(tools.len()),
            by_model: HashMap::with_capacity(tools.len()),
            qualified: HashMap::new(),
            unique_leaf: HashMap::new(),
            tools,
        };
        for (index, tool) in tools.iter().enumerate() {
            let (name, namespace) = tool.original_name();
            let kind = tool.tool_type();
            table
                .by_origin
                .entry((kind, namespace, name))
                .or_insert(index);
            table.by_model.entry(tool.name()).or_insert(index);
            if let Some(ns) = namespace {
                table
                    .qualified
                    .entry((kind, ns.len() + 2 + name.len()))
                    .or_default()
                    .push(ns.len());
                table
                    .unique_leaf
                    .entry((kind, name))
                    .and_modify(|leaf| *leaf = None)
                    .or_insert(Some(index));
            }
        }
        for offsets in table.qualified.values_mut() {
            offsets.sort_unstable();
            offsets.dedup();
        }
        table
    }

    pub fn tools(&self) -> &'a [Tool] {
        self.tools
    }

    pub fn by_model(&self, name: &str) -> Option<usize> {
        self.by_model.get(name).copied()
    }

    pub fn by_origin(&self, kind: ToolType, namespace: Option<&str>, name: &str) -> Option<usize> {
        self.by_origin.get(&(kind, namespace, name)).copied()
    }

    /// Resolve a client name, giving protocol identities precedence over model aliases.
    ///
    /// Supports explicit `(Some(ns), name)`, qualified `"ns::name"`, and flattened `"ns__name"`
    /// spellings across both group-namespaced and native-namespaced tool declarations.
    pub fn resolve(&self, kind: ToolType, namespace: Option<&str>, name: &str) -> Option<usize> {
        if let Some(index) = self.by_origin(kind, namespace, name) {
            return Some(index);
        }
        if namespace.is_some() {
            return None;
        }
        self.by_model(name)
            .filter(|&index| self.tools[index].tool_type() == kind)
            .or_else(|| self.resolve_qualified(kind, name, "::"))
            .or_else(|| self.resolve_qualified(kind, name, "__"))
            .or_else(|| self.unique_leaf.get(&(kind, name)).copied().flatten())
    }

    fn resolve_qualified(&self, kind: ToolType, name: &str, sep: &str) -> Option<usize> {
        // Only split at declared namespace lengths. Delimiters can overlap
        // with the last character of a namespace or the first of a leaf.
        self.qualified
            .get(&(kind, name.len()))?
            .iter()
            .find_map(|&pos| {
                let (ns, rest) = name.split_at_checked(pos)?;
                let leaf = rest.strip_prefix(sep)?;
                (!ns.is_empty() && !leaf.is_empty())
                    .then(|| self.by_origin(kind, Some(ns), leaf))
                    .flatten()
            })
    }
}

#[derive(Default)]
pub(crate) struct ToolNames {
    originals: HashSet<(ToolType, Option<String>, String)>,
    emitted: HashSet<String>,
    next_suffix: HashMap<String, usize>,
    pub(crate) removed_hosted: HashSet<String>,
}

impl ToolNames {
    pub(crate) fn insert(
        &mut self,
        tool: &mut Tool,
        group: Option<&str>,
    ) -> Result<bool, crate::Error> {
        let name = tool.name().to_owned();
        let namespace = group.or_else(|| native_namespace(tool));
        // One namespace can be copied into every declaration and call.
        if namespace.is_some_and(|s| s.len() > 1024) {
            return Err(crate::Error::TooLarge("tool namespace"));
        }
        let namespace = namespace.map(str::to_owned);
        if !self
            .originals
            .insert((tool.tool_type(), namespace.clone(), name.clone()))
        {
            return Ok(false);
        }
        let base = if let Some(group) = group {
            format!("{group}__{name}")
        } else {
            native_name(&name, namespace.as_deref())
        };
        let emitted = self.allocate(base);
        if emitted != name || namespace.is_some() {
            tool.origin = Some(ToolOrigin { name, namespace });
        }
        match &mut tool.kind {
            ToolKind::Function { function } => {
                if group.is_some() {
                    function.object.0.retain(|(key, _)| key != "namespace");
                }
                function.set_name(emitted);
            }
            ToolKind::Custom { custom } => custom.name = emitted,
        }
        Ok(true)
    }

    fn allocate(&mut self, base: String) -> String {
        if self.emitted.insert(base.clone()) {
            return base;
        }
        let next = self.next_suffix.entry(base.clone()).or_insert(2);
        loop {
            let candidate = format!("{base}__{next}");
            *next += 1;
            if self.emitted.insert(candidate.clone()) {
                return candidate;
            }
        }
    }
}

pub(crate) fn native_namespace(tool: &Tool) -> Option<&str> {
    let ToolKind::Function { function } = &tool.kind else {
        return None;
    };
    let field = function.as_object().get("namespace")?;
    field
        .as_str()
        .or_else(|| field.as_object()?.string("name"))
        .filter(|ns| !ns.is_empty())
}

pub(crate) fn native_name(name: &str, namespace: Option<&str>) -> String {
    match namespace {
        Some(ns) if !ns.contains("::") && !name.contains("::") => format!("{ns}::{name}"),
        _ => name.to_owned(),
    }
}
