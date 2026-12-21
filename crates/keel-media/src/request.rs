use keel_protocol::{ImageUrl, PartKind, Request};

use crate::{
    Detail, Diagnostic, Fetched, Limits, MediaError, MediaItem, MediaPass, MediaPosition, Planner,
    Remote, Source,
};

/// Collect remote image references in request order. The fetch step deduplicates them.
pub fn collect_remote_sources(request: &Request) -> Vec<Remote> {
    collect_remote_sources_bounded(request, usize::MAX).expect("image count fits usize")
}

/// Check the pre-deduplication image count before any remote I/O.
pub fn collect_remote_sources_bounded(
    request: &Request,
    max_images: usize,
) -> Result<Vec<Remote>, MediaError> {
    let mut sources = Vec::new();
    let mut count = 0;
    for (message, entry) in request.messages.iter().enumerate() {
        for (part, content) in entry.content.iter().enumerate() {
            let PartKind::ImageUrl { image_url } = &content.kind else {
                continue;
            };
            if count == max_images {
                return Err(
                    MediaError::from(Diagnostic::TooManyImages).at(MediaPosition { message, part })
                );
            }
            count += 1;
            if let Some(ImageSource::Remote(remote)) = image_source(image_url) {
                sources.push(remote);
            }
        }
    }
    Ok(sources)
}

/// Resolve image sources and publish the indexed parts only after the whole pass succeeds.
pub fn media_pass(
    request: &mut Request,
    fetched: &Fetched,
    planner: &dyn Planner,
    limits: &Limits,
) -> Result<Vec<MediaItem>, MediaError> {
    media_pass_with_url_fallback(request, fetched, planner, limits, false)
}

/// Only HTTP(S) references can be represented as links. A blocked destination
/// can be shown as text without granting the fetcher access to it.
pub fn unavailable_image_link(image: &ImageUrl) -> Option<PartKind> {
    if image.file_id.is_some() {
        return None;
    }
    let url = image.url.as_deref()?.trim();
    match crate::validate_remote_url(url, false) {
        Ok(()) | Err(crate::UrlValidationError::ForbiddenHost) => Some(PartKind::Text {
            text: format!("[Image unavailable. URL provided.]({url})"),
        }),
        Err(_) => None,
    }
}

/// Optionally replace unavailable remote images in place, keeping successful
/// images and all content metadata in the same order.
pub fn media_pass_with_url_fallback(
    request: &mut Request,
    fetched: &Fetched,
    planner: &dyn Planner,
    limits: &Limits,
    url_text_fallback: bool,
) -> Result<Vec<MediaItem>, MediaError> {
    let mut pass = MediaPass::new(fetched, planner, limits);
    let mut rewrites = Vec::new();
    for (message, entry) in request.messages.iter().enumerate() {
        for (part, content) in entry.content.iter().enumerate() {
            let PartKind::ImageUrl { image_url } = &content.kind else {
                continue;
            };
            let position = MediaPosition { message, part };
            let image_source = image_source(image_url)
                .ok_or_else(|| MediaError::from(Diagnostic::InvalidImageData).at(position))?;
            let source = match &image_source {
                ImageSource::Inline(data) => Source::Inline(data),
                ImageSource::Remote(remote) => Source::Remote(remote),
            };
            let detail = image_url
                .detail
                .as_deref()
                .map(Detail::from)
                .unwrap_or_default();
            let kind = match pass.push(source, detail, position) {
                Ok(media) => PartKind::Image { media },
                Err(err)
                    if url_text_fallback
                        && matches!(
                            err.diagnostic,
                            Diagnostic::RemoteImage
                                | Diagnostic::InvalidImageData
                                | Diagnostic::UnsupportedImageFormat
                        ) =>
                {
                    unavailable_image_link(image_url).ok_or(err)?
                }
                Err(err) => return Err(err),
            };
            rewrites.push((position, kind));
        }
    }
    for (position, kind) in rewrites {
        request.messages[position.message].content[position.part].kind = kind;
    }
    Ok(pass.into_items())
}

enum ImageSource<'a> {
    Inline(&'a str),
    Remote(Remote),
}

fn image_source(image: &ImageUrl) -> Option<ImageSource<'_>> {
    if let Some(file_id) = &image.file_id {
        return (!file_id.trim().is_empty())
            .then(|| ImageSource::Remote(Remote::FileId(file_id.clone())));
    }

    let url = image.url.as_deref()?.trim();
    if url.is_empty() {
        return None;
    }
    if url.split_once(':').is_some_and(|(scheme, _)| {
        !scheme.eq_ignore_ascii_case("data")
            && scheme
                .as_bytes()
                .first()
                .is_some_and(u8::is_ascii_alphabetic)
            && scheme
                .bytes()
                .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, b'+' | b'-' | b'.'))
    }) {
        Some(ImageSource::Remote(Remote::Url(url.to_owned())))
    } else {
        Some(ImageSource::Inline(url))
    }
}
