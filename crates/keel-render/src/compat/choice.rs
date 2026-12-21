use keel_protocol::{
    AllowedToolChoice, AllowedToolMode, ToolChoice, ToolChoiceMode, ToolName, ToolTable, ToolType,
};

use crate::ToolChoiceSpec;

pub fn resolve(tools: &ToolTable<'_>, choice: Option<&ToolChoice>) -> (ToolChoiceSpec, Vec<usize>) {
    use ToolChoiceSpec::{Auto, None as Disabled, Required};

    let tool_index = |named: &ToolName| {
        let (kind, tool) = match named {
            ToolName::Function { function } => (ToolType::Function, function),
            ToolName::Custom { custom } => (ToolType::Custom, custom),
        };
        if let Some(namespace) = &tool.namespace {
            tools.by_origin(kind, Some(namespace), &tool.name)
        } else {
            tools
                .by_model(&tool.name)
                .filter(|&index| tools.tools()[index].tool_type() == kind)
        }
    };
    let all = || (0..tools.tools().len()).collect();
    if tools.tools().is_empty() {
        return (Disabled, Vec::new());
    }
    match choice {
        Some(ToolChoice::Mode(ToolChoiceMode::None)) => (Disabled, Vec::new()),
        Some(ToolChoice::Mode(ToolChoiceMode::Required)) => (Required, all()),
        Some(ToolChoice::Named(named)) => match tool_index(named) {
            Some(index) => (Required, vec![index]),
            None => (Auto, all()),
        },
        Some(ToolChoice::Allowed(AllowedToolChoice::AllowedTools { allowed_tools })) => {
            let mut indices: Vec<_> = allowed_tools.tools.iter().filter_map(tool_index).collect();
            indices.sort_unstable();
            indices.dedup();
            match (allowed_tools.mode, indices.is_empty()) {
                (AllowedToolMode::Auto, true) => (Disabled, indices),
                (AllowedToolMode::Auto, false) => (Auto, indices),
                (AllowedToolMode::Required, true) => (Auto, all()),
                (AllowedToolMode::Required, false) => (Required, indices),
            }
        }
        Some(ToolChoice::Mode(ToolChoiceMode::Auto)) | None => (Auto, all()),
    }
}

#[cfg(test)]
mod tests {
    use keel_protocol::Tool;
    use serde_json::json;

    use super::*;
    use ToolChoiceSpec::{Auto, None as Disabled, Required};

    #[test]
    fn choice_derives_the_effective_set_and_degrades_unsatisfied_requests() {
        let declared: Vec<Tool> = serde_json::from_value(json!([
            {"type":"function","function":{"name":"echo"}},
            {"type":"custom","custom":{"name":"write"}}
        ]))
        .unwrap();
        let table = ToolTable::new(&declared);
        let function = |name| json!({"type":"function","function":{"name":name}});
        let custom = |name| json!({"type":"custom","custom":{"name":name}});
        let allowed = |mode, tools| json!({"type":"allowed_tools","allowed_tools":{"mode":mode,"tools":tools}});
        for (choice, mode, indices) in [
            (json!("auto"), Auto, vec![0, 1]),
            (json!("none"), Disabled, vec![]),
            (json!("required"), Required, vec![0, 1]),
            (function("echo"), Required, vec![0]),
            (custom("write"), Required, vec![1]),
            (custom("echo"), Auto, vec![0, 1]),
            (allowed("auto", vec![function("other")]), Disabled, vec![]),
            (
                allowed("required", vec![function("other")]),
                Auto,
                vec![0, 1],
            ),
            (
                allowed("auto", vec![custom("write"), function("other")]),
                Auto,
                vec![1],
            ),
            (
                allowed("required", vec![custom("write"), custom("write")]),
                Required,
                vec![1],
            ),
            (
                allowed("required", vec![custom("write"), function("echo")]),
                Required,
                vec![0, 1],
            ),
        ] {
            let choice = serde_json::from_value(choice).unwrap();
            assert_eq!(resolve(&table, Some(&choice)), (mode, indices));
            assert_eq!(
                resolve(&ToolTable::new(&[]), Some(&choice)),
                (Disabled, vec![])
            );
        }
        assert_eq!(resolve(&table, None), (Auto, vec![0, 1]));
        assert_eq!(resolve(&ToolTable::new(&[]), None), (Disabled, vec![]));
    }
}
