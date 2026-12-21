mod calls;
mod content;
mod history;
mod roles;
mod tools;

use crate::custom::tools::{SchemaLimits, Tools};
use keel_protocol::Request;
use keel_render::RenderError;

use super::encoding::Message;

pub(super) struct Adapted<'a> {
    pub messages: Vec<Message<'a>>,
    pub tools: Tools,
}

pub(super) fn adapt<'a>(
    request: &'a Request,
    media_count: usize,
    limits: &SchemaLimits,
) -> Result<Adapted<'a>, RenderError> {
    let mut messages = history::adapt(&request.messages, media_count)?;

    let tools = tools::adapt(request, &mut messages, limits)?;
    Ok(Adapted { messages, tools })
}

#[cfg(test)]
mod tests {
    use keel_protocol::{Surface, convert};

    use super::*;

    #[test]
    fn validates_message_slots_before_resolving_tool_choice() {
        let raw = br#"{"messages":[{"role":"user","content":[
            {"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}
        ]}],"tool_choice":"required"}"#;
        let request = convert(Surface::Chat, raw, &[]).unwrap().request;
        let Err(error) = adapt(&request, 0, &SchemaLimits::default()) else {
            panic!("unresolved media must be rejected");
        };
        assert_eq!(error.code, "invalid_media_slot");
    }
}
