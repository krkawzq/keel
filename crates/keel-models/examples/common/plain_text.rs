use keel_protocol::{PartKind, Request, Role};
use keel_render::{ChunkClass, PromptBuilder, RenderError};

pub fn render(request: &Request, prompt: &mut PromptBuilder<'_>) -> Result<(), RenderError> {
    let unsupported = || {
        RenderError::new(
            "unsupported_message",
            Some("messages".into()),
            "expected plain text messages",
        )
    };
    for message in &request.messages {
        if !message.tool_calls.is_empty() || message.reasoning_content.is_some() {
            return Err(unsupported());
        }
        prompt.markup(match message.role {
            Role::System | Role::Developer => "System: ",
            Role::User => "User: ",
            Role::Assistant => "Assistant: ",
            Role::Tool => return Err(unsupported()),
        });
        for part in &message.content {
            let PartKind::Text { text } = &part.kind else {
                return Err(unsupported());
            };
            prompt.text(text);
        }
        prompt.markup("\n");
        prompt.cut(ChunkClass::Session);
    }
    prompt.markup("Assistant: ");
    Ok(())
}
