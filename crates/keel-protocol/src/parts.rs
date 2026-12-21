use crate::input::{Input, Object};
use crate::{File, ImageUrl, InputAudio, Json, Message, Part, PartKind};

impl Part {
    pub(crate) fn text(text: String) -> Self {
        Self {
            kind: PartKind::Text { text },
            cache_control: None,
        }
    }

    pub(crate) fn is_empty_text(&self) -> bool {
        match &self.kind {
            PartKind::Text { text } | PartKind::Refusal { refusal: text } => text.is_empty(),
            _ => false,
        }
    }
}

impl TryFrom<Json> for Part {
    type Error = &'static str;

    fn try_from(value: Json) -> Result<Self, Self::Error> {
        let value = Input::from(&value);
        // Resolved images can be read back from a serialized standard request.
        if let Some(block) = value.as_object()
            && block.string("type") == Some("image")
            && let Some(Input::Number(media)) = block.get("media")
        {
            let media = media.get().parse().map_err(|_| "invalid media index")?;
            return Ok(Self {
                kind: PartKind::Image { media },
                cache_control: block.object("cache_control").map(Object::owned),
            });
        }
        let mut parts = content(Some(&value));
        if parts.len() == 1 {
            return Ok(parts.remove(0));
        }
        Err("expected one content part")
    }
}

pub(crate) fn content(value: Option<&Input<'_>>) -> Vec<Part> {
    let mut parts = Vec::new();
    for value in blocks(value) {
        push_part(&mut parts, value);
    }
    parts
}

pub(crate) fn blocks<'a, 'b>(value: Option<&'a Input<'b>>) -> &'a [Input<'b>] {
    match value {
        Some(Input::Array(values)) => values,
        None | Some(Input::Null) => &[],
        Some(value) => std::slice::from_ref(value),
    }
}

/// Consume a thinking block before ordinary content normalization.
pub(crate) fn assistant_thought(block: &Object, message: &mut Message) -> bool {
    let kind = block.string("type");
    if !matches!(
        kind,
        Some(
            "thinking" | "reasoning" | "reasoning_content" | "reasoning_text" | "redacted_thinking"
        )
    ) {
        return false;
    }
    if kind != Some("redacted_thinking") {
        if let Some(text) = ["thinking", "reasoning", "text"]
            .iter()
            .find_map(|field| block.string(field).filter(|text| !text.is_empty()))
        {
            message.append_reasoning(text);
        } else {
            let mut found = false;
            for text in block
                .array("content")
                .iter()
                .filter_map(Input::as_object)
                .filter_map(|part| part.string("text"))
            {
                if !text.is_empty() {
                    found = true;
                    message.append_reasoning(text);
                }
            }
            if !found {
                for text in block
                    .array("summary")
                    .iter()
                    .filter_map(Input::as_object)
                    .filter_map(|part| part.string("text"))
                {
                    message.append_reasoning(text);
                }
            }
        }
    }
    // A signature is opaque metadata, independent of readable thinking text.
    let encrypted = ["signature", "encrypted_content"]
        .into_iter()
        .chain((kind == Some("redacted_thinking")).then_some("data"))
        .find_map(|field| block.string(field).filter(|text| !text.is_empty()));
    message
        .reasoning_encrypted
        .extend(encrypted.map(str::to_owned));
    true
}

pub(crate) fn push_part(parts: &mut Vec<Part>, value: &Input<'_>) {
    let Input::Object(block) = value else {
        if let Some(text) = text_value(value) {
            parts.push(Part::text(text));
        }
        return;
    };

    let kind = match block.string("type") {
        Some("document") => {
            document(parts, block);
            return;
        }
        Some("text" | "input_text" | "output_text") => text_part(block),
        Some("tool_reference") => block.string("tool_name").map(|name| PartKind::Text {
            text: name.to_owned(),
        }),
        Some("refusal") => block
            .text("refusal")
            .map(|refusal| PartKind::Refusal { refusal }),
        Some("image_url" | "input_image") => Some(image_part(image_url(block))),
        Some("image") if block.get("source").is_some() || block.get("media").is_none() => {
            Some(image_part(anthropic_image(block)))
        }
        Some("input_audio") => input_audio(block),
        Some("file" | "input_file") => file_part(block.object("file").unwrap_or(block)),
        Some("search_result") => search_result(block),
        None if block.get("text").is_some() => text_part(block),
        None => Some(PartKind::Text {
            text: value.compact(),
        }),
        _ => None,
    };
    if let Some(kind) = kind {
        parts.push(Part {
            kind,
            cache_control: block.object("cache_control").map(Object::owned),
        });
    }
}

fn text_value(value: &Input<'_>) -> Option<String> {
    match value {
        Input::Null => None,
        Input::String(text) => Some(text.to_string()),
        other => Some(other.compact()),
    }
}

fn text_part(block: &Object) -> Option<PartKind> {
    let text = text_value(block.get("text")?)?;
    Some(PartKind::Text { text })
}

fn image_part(image: Option<ImageUrl>) -> PartKind {
    PartKind::ImageUrl {
        image_url: image.unwrap_or_default(),
    }
}

fn image_string<'a>(object: &'a Object<'_>, field: &str) -> Option<Option<&'a str>> {
    match object.get(field) {
        None | Some(Input::Null) => Some(None),
        Some(Input::String(value)) => Some(Some(value)),
        _ => None,
    }
}

fn image_url(block: &Object) -> Option<ImageUrl> {
    let (nested_url, nested_file_id, nested_detail, flat_url) = match block.get("image_url") {
        Some(Input::Object(image)) => (
            image_string(image, "url")?,
            image_string(image, "file_id")?,
            image_string(image, "detail")?,
            None,
        ),
        _ => (None, None, None, image_string(block, "image_url")?),
    };
    let detail = nested_detail
        .or(image_string(block, "detail")?)
        .map(str::to_owned);
    let file_id = nested_file_id
        .or(image_string(block, "file_id")?)
        .map(str::to_owned);
    let url = if file_id.is_some() {
        None
    } else {
        Some(nested_url.or(flat_url)?.to_owned())
    };
    Some(ImageUrl {
        url,
        file_id,
        detail,
    })
}

fn anthropic_image(block: &Object) -> Option<ImageUrl> {
    let detail = image_string(block, "detail")?.map(str::to_owned);
    let source = block.object("source")?;
    let (url, file_id) = match source.string("type")? {
        "base64" => (Some(data_url(source)?), None),
        "url" => (Some(source.text("url")?), None),
        "file" => (None, Some(source.text("file_id")?)),
        _ => return None,
    };
    Some(ImageUrl {
        url,
        file_id,
        detail,
    })
}

fn data_url(source: &Object) -> Option<String> {
    let media_type = source.string("media_type")?;
    let data = source.string("data")?;
    let mut url = String::with_capacity("data:;base64,".len() + media_type.len() + data.len());
    url.push_str("data:");
    url.push_str(media_type);
    url.push_str(";base64,");
    url.push_str(data);
    Some(url)
}

fn input_audio(block: &Object) -> Option<PartKind> {
    let audio = block.object("input_audio").unwrap_or(block);
    let data = audio.text("data");
    let format = audio.text("format");
    (data.is_some() || format.is_some()).then_some(PartKind::InputAudio {
        input_audio: InputAudio { data, format },
    })
}

fn file_part(block: &Object) -> Option<PartKind> {
    let file = File {
        file_data: block.text("file_data"),
        file_id: block.text("file_id"),
        filename: block.text("filename"),
    };
    let usable = file
        .file_data
        .as_deref()
        .into_iter()
        .chain(file.file_id.as_deref())
        .any(|source| !source.trim().is_empty());
    usable.then_some(PartKind::File { file })
}

fn document(parts: &mut Vec<Part>, block: &Object) {
    let Some(source) = block.object("source") else {
        return;
    };
    if source.string("type") == Some("content") {
        let mut expanded = content(source.get("content"));
        if let Some(last) = expanded.last_mut() {
            // A document-level cache boundary falls after the document's last part.
            if last.cache_control.is_none() {
                last.cache_control = block.object("cache_control").map(Object::owned);
            }
        }
        parts.extend(expanded);
        return;
    }
    let kind = match source.string("type") {
        Some("text") => source.text("data").map(|text| PartKind::Text { text }),
        Some("base64") => data_url(source).map(|data| PartKind::File {
            file: File {
                file_data: Some(data),
                filename: block.text("title"),
                ..File::default()
            },
        }),
        Some("file") => source
            .text("file_id")
            .filter(|id| !id.trim().is_empty())
            .map(|file_id| PartKind::File {
                file: File {
                    file_id: Some(file_id),
                    filename: block.text("title"),
                    ..File::default()
                },
            }),
        _ => None,
    };
    if let Some(kind) = kind {
        parts.push(Part {
            kind,
            cache_control: block.object("cache_control").map(Object::owned),
        });
    }
}

fn search_result(block: &Object) -> Option<PartKind> {
    let text = block
        .string("title")
        .map(str::to_owned)
        .into_iter()
        .chain(
            content(block.get("content"))
                .into_iter()
                .filter_map(|part| match part.kind {
                    PartKind::Text { text } => Some(text),
                    _ => None,
                }),
        )
        .collect::<Vec<_>>();
    (!text.is_empty()).then(|| PartKind::Text {
        text: text.join("\n"),
    })
}
