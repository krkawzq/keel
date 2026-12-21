use keel_protocol::{Part, PartKind};
use keel_render::RenderError;

use super::super::encoding::{Block, Role};

pub(super) fn adapt(
    parts: &[Part],
    role: Role,
    index: usize,
    media_count: usize,
) -> Result<Vec<Block<'_>>, RenderError> {
    let mut content = Vec::with_capacity(parts.len());
    for (part_index, part) in parts.iter().enumerate() {
        match &part.kind {
            PartKind::Text { text } => content.push(Block::Text(text)),
            PartKind::Image { media } if *media < media_count => content.push(Block::Image(*media)),
            PartKind::Image { .. } | PartKind::ImageUrl { .. } => {
                return Err(RenderError::new(
                    "invalid_media_slot",
                    Some(format!("messages[{index}].content[{part_index}]")),
                    "image needs a valid item from the media pass",
                ));
            }
            PartKind::File { .. } | PartKind::InputAudio { .. } | PartKind::Refusal { .. } => {}
        }
    }
    // An empty user message still starts a turn.
    if content.is_empty() && role == Role::User {
        content.push(Block::Text(""));
    }
    Ok(content)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_text_and_valid_media_slots_and_ignores_unsupported_parts() {
        let parts = serde_json::from_str::<Vec<Part>>(
            r#"[{"type":"text","text":"hello"},{"type":"refusal","refusal":"no"},{"type":"image","media":0}]"#,
        )
        .unwrap();
        let content = adapt(&parts, Role::User, 0, 1).unwrap();
        assert!(matches!(
            content.as_slice(),
            [Block::Text("hello"), Block::Image(0)]
        ));
        assert!(matches!(
            adapt(&parts[1..2], Role::User, 0, 0).unwrap().as_slice(),
            [Block::Text("")]
        ));
        assert!(adapt(&[], Role::Assistant, 0, 0).unwrap().is_empty());
    }

    #[test]
    fn reports_the_position_of_an_invalid_media_slot() {
        let parts = serde_json::from_str::<Vec<Part>>(
            r#"[{"type":"text","text":"hello"},{"type":"image","media":1}]"#,
        )
        .unwrap();
        let Err(error) = adapt(&parts, Role::User, 2, 1) else {
            panic!("out-of-range media must be rejected");
        };
        assert_eq!(error.code, "invalid_media_slot");
        assert_eq!(error.path.as_deref(), Some("messages[2].content[1]"));
    }
}
