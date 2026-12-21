use keel_render::RenderError;

use super::encoding::{Block, Message, Role};

pub(super) fn plan(messages: &mut [Message<'_>], thinking: bool) -> Result<bool, RenderError> {
    let final_openable = messages
        .iter()
        .enumerate()
        .rfind(|(_, message)| message.role != Role::Reminder || message.task.is_some());
    let after_task = messages
        .iter()
        .rev()
        .nth(1)
        .is_some_and(|previous| previous.task.is_some());
    let opens_turn = final_openable.is_some_and(|(index, message)| {
        message.task.is_some()
            || matches!(message.role, Role::User | Role::Tool)
            || (index > 0 && message.role == Role::System)
    });
    if let Some(last) = messages.last_mut().filter(|m| m.role == Role::Assistant) {
        last.wo_eos = true;
        return Ok(thinking
            && !after_task
            && !last.reasoning.is_empty()
            && last.calls.is_empty()
            && last
                .content
                .iter()
                .all(|part| matches!(part, Block::Text(""))));
    }
    if opens_turn {
        return Ok(false);
    }
    Err(RenderError::new(
        "invalid_generation_boundary",
        Some("messages".into()),
        "the conversation has no position to start an assistant turn",
    ))
}
