//! Image plans travel with the compressed bytes until the selected replica needs pixels.
use super::{InputPolicy, JobEncoder, ModelPreprocessor};
use bytes::Bytes;
use keel_gateway::{DecodeMediaReply, DecodeMediaReq, MediaStash, PreprocessError};
use keel_media::{
    Detail, FetchLimits, FetchOptions, Fetched, Fetcher, Format, Limits, MediaId, MediaItem,
    Remote, Source, VisionPlan, collect_remote_sources_bounded, fetch_remote_bounded_into,
    media_pass_with_url_fallback, prepare_rgb8, resolve, unavailable_image_link,
};
use keel_multithread::{Budget, Group};
use keel_protocol::{ApiError, PartKind, Request};
use serde::{Deserialize, Serialize};
use std::{
    future::Future,
    pin::pin,
    sync::{Arc, Condvar, Mutex},
    task::{Context, Poll, Wake, Waker},
    time::{Duration, Instant},
};

/// The same compressed image may appear at several positions. Count every
/// occurrence before the tokenizer allocates its repeated placeholder IDs.
pub(super) fn validate_slots(
    slots: &[keel_tokenize::MediaSlot],
    items: &[MediaItem],
    context: u32,
) -> Result<(), ApiError> {
    let mut tokens = 0u32;
    for slot in slots {
        let plan = items
            .get(slot.item)
            .ok_or_else(|| {
                ApiError::internal("invalid_media_span", "prompt references missing image")
            })?
            .plan;
        let (width, height) = plan.transform.target;
        if width == 0
            || height == 0
            || plan.tokens == 0
            || [plan.grid.0, plan.grid.1]
                .iter()
                .any(|&n| n == 0 || n > u32::from(u16::MAX))
        {
            return Err(ApiError::bad_request(
                "invalid_media_plan",
                "invalid image token count, target or grid",
            ));
        }
        tokens = tokens
            .checked_add(plan.tokens)
            .ok_or_else(|| ApiError::context_length_exceeded("image token count exceeds u32"))?;
        if context != 0 && tokens >= context {
            return Err(ApiError::context_length_exceeded(
                "image tokens leave no context for generation",
            ));
        }
        // Token counting can exceed the model context. Bound its expanded
        // image IDs to 64 MiB even when there is no generation budget.
        if context == 0 && tokens > 1 << 24 {
            return Err(ApiError::payload_too_large(
                "expanded image token budget exceeded",
            ));
        }
    }
    Ok(())
}
/// Metadata stored alongside compressed image bytes in [`MediaStash`] so Phase-B deferred
/// pixel decoding reconstructs [`MediaItem`] losslessly without re-probing headers or re-running
/// the vision planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageMetadata {
    pub format: Format,
    pub size: (u32, u32),
    pub orientation: u8,
    pub plan: VisionPlan,
}

impl ImageMetadata {
    pub fn from_item(item: &MediaItem) -> Self {
        Self {
            format: item.format,
            size: item.size,
            orientation: item.orientation,
            plan: item.plan,
        }
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("failed to encode ImageMetadata: {e}"))
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| format!("failed to decode ImageMetadata: {e}"))
    }

    pub fn into_media_item(self, media_id: [u8; 16], bytes: Bytes) -> MediaItem {
        MediaItem {
            id: MediaId(media_id),
            bytes,
            format: self.format,
            size: self.size,
            orientation: self.orientation,
            plan: self.plan,
            position: None,
        }
    }
}

/// Decodes a stashed compressed image blob directly from [`MediaStash`] using its stored
/// [`ImageMetadata`] and runs `keel_media::prepare_rgb8`.
pub fn decode_stashed_media(
    req: &DecodeMediaReq,
    stash: &MediaStash,
) -> Result<DecodeMediaReply, PreprocessError> {
    let (media_id, bytes, meta_bytes) =
        stash
            .get_for_request(req.req_id, req.blob_id)
            .ok_or_else(|| {
                ApiError::upstream(
                    "media_stash_expired",
                    "stashed media blob not found or already released",
                )
            })?;
    let meta = ImageMetadata::from_bytes(&meta_bytes)
        .map_err(|e| ApiError::internal("invalid_media_meta", e))?;
    let item = meta.into_media_item(media_id, bytes);
    decode_item(item, req, &DECODE_BUDGET)
}

// All preprocessing handlers in a process share the working set. Never wait
// for capacity while occupying a CPU worker that could release it.
static DECODE_BUDGET: std::sync::LazyLock<Budget> =
    std::sync::LazyLock::new(|| Budget::new(usize::try_from(4u64 << 30).unwrap_or(usize::MAX)));

pub fn decode_item(
    item: MediaItem,
    req: &DecodeMediaReq,
    budget: &Budget,
) -> Result<DecodeMediaReply, PreprocessError> {
    if item.plan.transform.target != (req.target_width, req.target_height)
        || item.plan.grid != (u32::from(req.grid_h), u32::from(req.grid_w))
        || req.grid_h == 0
        || req.grid_w == 0
    {
        return Err(ApiError::bad_request(
            "invalid_media_plan",
            "media plan does not match the staged image",
        ));
    }
    let bytes = keel_media::rgb8_working_bytes(&item).map_err(media_error_to_api)?;
    let _permit = budget
        .try_acquire(bytes)
        .map_err(|_| ApiError::payload_too_large("image exceeds the decode memory budget"))?
        .ok_or_else(|| {
            ApiError::overloaded("media_decode_busy", "image decode memory budget exhausted")
        })?;
    let rgb = prepare_rgb8(&item).map_err(media_error_to_api)?;
    Ok(DecodeMediaReply {
        media_id: rgb.id.0,
        width: rgb.size.0,
        height: rgb.size.1,
        grid_h: req.grid_h,
        grid_w: req.grid_w,
        rgb8: rgb.pixels.into(),
    })
}
struct ThreadWake {
    notified: Mutex<bool>,
    cv: Condvar,
}

impl Wake for ThreadWake {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        let mut notified = self.notified.lock().unwrap_or_else(|e| e.into_inner());
        *notified = true;
        self.cv.notify_one();
    }
}

/// Drives a self-contained future to completion synchronously on a `keel-multithread` worker
/// thread up to `timeout`. Only suitable for futures that do not require an external Tokio
/// reactor (synchronous or self-waking fetchers).
pub(super) fn block_on_timeout<F: Future>(fut: F, timeout: Duration) -> Result<F::Output, ()> {
    let wake = Arc::new(ThreadWake {
        notified: Mutex::new(false),
        cv: Condvar::new(),
    });
    let waker = Waker::from(wake.clone());
    let mut cx = Context::from_waker(&waker);
    let mut fut = pin!(fut);
    let start = Instant::now();
    let group = Group::current();
    loop {
        if start.elapsed() >= timeout || group.as_ref().is_some_and(Group::is_cancelled) {
            return Err(());
        }
        if let Poll::Ready(out) = fut.as_mut().poll(&mut cx) {
            return (start.elapsed() < timeout).then_some(out).ok_or(());
        }
        let mut notified = wake.notified.lock().unwrap_or_else(|e| e.into_inner());
        while !*notified {
            let remaining = timeout.saturating_sub(start.elapsed());
            if remaining.is_zero() || group.as_ref().is_some_and(Group::is_cancelled) {
                return Err(());
            }
            // Group cancellation does not signal this future's waker.
            let wait = remaining.min(Duration::from_millis(50));
            let (guard, _) = wake
                .cv
                .wait_timeout(notified, wait)
                .unwrap_or_else(|e| e.into_inner());
            notified = guard;
        }
        *notified = false;
    }
}

pub(super) fn media_error_to_api(err: keel_media::MediaError) -> ApiError {
    use keel_media::Diagnostic;
    use keel_protocol::ErrorKind;
    let kind = match err.diagnostic {
        Diagnostic::ImageTooLarge | Diagnostic::ImagePixelsExceeded => ErrorKind::PayloadTooLarge,
        _ => ErrorKind::InvalidRequest,
    };
    ApiError::new(kind, err.diagnostic.to_string(), err.to_string())
        .with_optional_param(err.position.map(|p| p.to_string()))
}

fn fetch_images(
    request: &Request,
    fetcher: &dyn Fetcher,
    limits: Limits,
    mut options: FetchOptions,
    timeout: Duration,
    url_text_fallback: bool,
) -> Result<Fetched, ApiError> {
    let sources =
        collect_remote_sources_bounded(request, limits.max_images).map_err(media_error_to_api)?;
    let mut fetched = Fetched::new();
    if sources.is_empty() {
        return Ok(fetched);
    }
    options.max_images = options.max_images.min(limits.max_images);
    let budgets = FetchLimits {
        max_image_bytes: limits.max_image_bytes,
        ..Default::default()
    };
    // File IDs have no link representation and retain the deadline error.
    let file_ids: Vec<_> = sources
        .iter()
        .filter(|r| url_text_fallback && matches!(r, Remote::FileId(_)))
        .cloned()
        .collect();
    let result = keel_multithread::blocking(|| {
        block_on_timeout(
            fetch_remote_bounded_into(sources, fetcher, options, budgets, &mut fetched),
            timeout,
        )
    });
    if result.is_err() {
        if Group::current().is_some_and(|g| g.is_cancelled()) {
            return Err(ApiError::cancelled("media fetch cancelled"));
        }
        if !url_text_fallback || file_ids.iter().any(|r| !fetched.contains_key(r)) {
            return Err(ApiError::timeout(
                "media_fetch_timeout",
                format!(
                    "timed out fetching remote media after {}ms",
                    timeout.as_millis()
                ),
            ));
        }
    }
    Ok(fetched)
}

impl<M: JobEncoder> ModelPreprocessor<M> {
    pub(super) fn prepare_media(
        &self,
        request: &mut Request,
        policy: Option<&InputPolicy>,
    ) -> Result<Vec<MediaItem>, ApiError> {
        let limits = policy.map_or(self.media_limits, |p| p.media_limits);
        let fallback = policy.map_or(self.media_url_text_fallback, |p| p.media_url_text_fallback);
        let Some(planner) = self.model.planner() else {
            if fallback {
                collect_remote_sources_bounded(request, limits.max_images)
                    .map_err(media_error_to_api)?;
            }
            for part in request.messages.iter_mut().flat_map(|m| &mut m.content) {
                if fallback
                    && let PartKind::ImageUrl { image_url } = &part.kind
                    && let Some(link) = unavailable_image_link(image_url)
                {
                    part.kind = link;
                } else if matches!(
                    part.kind,
                    PartKind::ImageUrl { .. } | PartKind::Image { .. }
                ) {
                    return Err(ApiError::bad_request(
                        "unsupported_media",
                        "model has no image planner",
                    ));
                }
            }
            return Ok(Vec::new());
        };
        let fetched = match &self.media_fetcher {
            Some(fetcher) => fetch_images(
                request,
                fetcher.as_ref(),
                limits,
                policy.map_or_else(|| self.effective_fetch_options(), |p| p.fetch_options),
                policy.map_or(self.media_fetch_timeout, |p| p.media_fetch_timeout),
                fallback,
            )?,
            None => Fetched::new(),
        };
        media_pass_with_url_fallback(request, &fetched, planner, &limits, fallback)
            .map_err(media_error_to_api)
    }

    pub(super) fn decode_image(
        &self,
        media_id: [u8; 16],
        compressed: Bytes,
        meta: &[u8],
        req: &DecodeMediaReq,
    ) -> Result<DecodeMediaReply, PreprocessError> {
        let limits = self.media_limits();
        if compressed.len() > limits.max_image_bytes {
            return Err(ApiError::payload_too_large(
                "compressed image exceeds image byte limit",
            ));
        }
        let item = if meta.is_empty() {
            let planner = self
                .model
                .planner()
                .ok_or_else(|| ApiError::internal("missing_planner", "model has no planner"))?;
            let detail = [Detail::Auto, Detail::Low, Detail::High]
                .into_iter()
                .find(|&detail| MediaId::new(&compressed, detail).0 == media_id)
                .ok_or_else(|| {
                    ApiError::bad_request("invalid_media_id", "image digest mismatch")
                })?;
            let key = Remote::FileId("stashed".to_owned());
            let fetched = Fetched::from([(key.clone(), compressed)]);
            resolve(Source::Remote(&key), detail, &fetched, planner, &limits)
                .map_err(media_error_to_api)?
        } else {
            let parsed = ImageMetadata::from_bytes(meta)
                .map_err(|e| ApiError::internal("invalid_media_meta", e))?;
            if u64::from(parsed.size.0) * u64::from(parsed.size.1) > limits.max_image_pixels {
                return Err(ApiError::payload_too_large(
                    "image exceeds image pixel limit",
                ));
            }
            parsed.into_media_item(media_id, compressed)
        };
        decode_item(item, req, &DECODE_BUDGET)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_images_each_consume_prompt_capacity() {
        let slot = keel_tokenize::MediaSlot {
            item: 0,
            len: 1,
            offset: 0,
        };
        let mut item = ImageMetadata {
            format: Format::Png,
            size: (1, 1),
            orientation: 1,
            plan: VisionPlan {
                tokens: 1 << 19,
                grid: (1, 1),
                transform: keel_media::Transform {
                    pre_max_side: None,
                    target: (1, 1),
                    fit: keel_media::Fit::Stretch,
                },
            },
        }
        .into_media_item([0; 16], Bytes::new());
        assert!(validate_slots(&[slot], &[item.clone()], 1 << 20).is_ok());
        assert_eq!(
            validate_slots(&[slot; 2], &[item.clone()], 1 << 20)
                .unwrap_err()
                .code,
            "context_length_exceeded"
        );
        item.plan.tokens = 1 << 24;
        assert!(validate_slots(&[slot], &[item.clone()], 0).is_ok());
        assert_eq!(
            validate_slots(&[slot; 2], &[item.clone()], 0)
                .unwrap_err()
                .http_status(),
            413
        );
        item.plan.grid.1 = 0;
        assert_eq!(
            validate_slots(&[slot], &[item], 0).unwrap_err().code,
            "invalid_media_plan"
        );
    }
    #[test]
    fn oversized_media_retains_its_diagnostic_and_content_position() {
        use keel_media::{Diagnostic, MediaError, MediaPosition};
        for (diagnostic, status) in [
            (Diagnostic::ImageTooLarge, 413),
            (Diagnostic::ImagePixelsExceeded, 413),
            (Diagnostic::InvalidImageData, 400),
        ] {
            let error = media_error_to_api(MediaError {
                diagnostic,
                position: Some(MediaPosition {
                    message: 2,
                    part: 4,
                }),
            });
            assert_eq!(error.http_status(), status);
            assert_eq!(error.code, diagnostic.to_string());
            assert_eq!(error.param.as_deref(), Some("messages[2].content[4]"));
        }
    }
    #[test]
    fn fetch_deadline_applies_even_to_self_waking_futures() {
        let noisy = std::future::poll_fn(|cx| {
            cx.waker().wake_by_ref();
            Poll::<()>::Pending
        });
        assert!(block_on_timeout(noisy, Duration::from_millis(2)).is_err());
        assert_eq!(
            block_on_timeout(std::future::ready(5), Duration::MAX),
            Ok(5)
        );
    }
}
