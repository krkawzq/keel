//! Request-local image planning and RGB8 preparation.

mod fetch;
mod header;
#[cfg(feature = "http-fetch")]
mod http_fetch;
#[cfg(feature = "http-fetch")]
pub use http_fetch::HttpFetcher;
mod pixels;
mod request;

use std::collections::HashMap;

use base64::Engine as _;
use base64::alphabet;
use base64::engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig};
use bytes::Bytes;

pub use fetch::{
    BoxFuture, DEFAULT_MAX_CONCURRENT_FETCHES, DEFAULT_MAX_TOTAL_IMAGE_BYTES, FetchError,
    FetchLimits, FetchOptions, Fetched, Fetcher, RejectRemote, Remote, UrlValidationError,
    fetch_remote, fetch_remote_bounded, fetch_remote_bounded_into,
    fetch_remote_bounded_with_options, fetch_remote_with_options, is_forbidden_ip,
    validate_remote_url, validate_remote_url_with_options,
};
pub use pixels::{
    JpegScaling, Rgb8, prepare_rgb8, prepare_rgb8_with_jpeg_scaling, rgb8_working_bytes,
};
pub use request::{
    collect_remote_sources, collect_remote_sources_bounded, media_pass,
    media_pass_with_url_fallback, unavailable_image_link,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Format {
    Jpeg,
    Png,
    Gif,
    WebP,
    Bmp,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Detail {
    #[default]
    Auto,
    Low,
    High,
}

impl From<&str> for Detail {
    fn from(detail: &str) -> Self {
        match detail {
            "low" => Self::Low,
            "high" => Self::High,
            _ => Self::Auto,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MediaId(pub [u8; 16]);

impl MediaId {
    pub fn new(bytes: &[u8], detail: Detail) -> Self {
        let detail: &[u8] = match detail {
            Detail::Auto => b"auto",
            Detail::Low => b"low",
            Detail::High => b"high",
        };
        let digest = blake3::Hasher::new()
            .update(bytes)
            .update(detail)
            .finalize();
        Self(digest.as_bytes()[..16].try_into().unwrap())
    }
}

pub trait Planner: Send + Sync {
    fn plan(&self, size: (u32, u32), detail: Detail) -> VisionPlan;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct VisionPlan {
    pub tokens: u32,
    /// (rows, columns).
    pub grid: (u32, u32),
    pub transform: Transform,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Transform {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pre_max_side: Option<u32>,
    /// (width, height) in displayed orientation.
    pub target: (u32, u32),
    pub fit: Fit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum Fit {
    Pad { rgb: [u8; 3] },
    Stretch,
}

#[derive(Debug, Clone)]
pub struct MediaItem {
    pub id: MediaId,
    pub bytes: Bytes,
    pub format: Format,
    pub size: (u32, u32),
    pub orientation: u8,
    pub plan: VisionPlan,
    /// The first part referring to this item, used for preparation errors.
    pub position: Option<MediaPosition>,
}

#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub max_images: usize,
    pub max_image_bytes: usize,
    pub max_image_pixels: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_images: 1024,
            max_image_bytes: 32 * 1024 * 1024,
            max_image_pixels: 178_956_970,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MediaPosition {
    pub message: usize,
    pub part: usize,
}

impl std::fmt::Display for MediaPosition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "messages[{}].content[{}]", self.message, self.part)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum Diagnostic {
    #[error("too_many_images")]
    TooManyImages,
    #[error("image_too_large")]
    ImageTooLarge,
    #[error("image_pixels_exceeded")]
    ImagePixelsExceeded,
    #[error("unsupported_image_format")]
    UnsupportedImageFormat,
    #[error("invalid_image_data")]
    InvalidImageData,
    #[error("remote_image")]
    RemoteImage,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MediaError {
    pub diagnostic: Diagnostic,
    pub position: Option<MediaPosition>,
}

impl MediaError {
    fn at(mut self, position: MediaPosition) -> Self {
        self.position = Some(position);
        self
    }
}

impl From<Diagnostic> for MediaError {
    fn from(diagnostic: Diagnostic) -> Self {
        Self {
            diagnostic,
            position: None,
        }
    }
}

impl std::fmt::Display for MediaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.diagnostic)?;
        if let Some(position) = self.position {
            write!(f, " at {position}")?;
        }
        Ok(())
    }
}

impl std::error::Error for MediaError {}

#[derive(Debug, Clone, Copy)]
pub enum Source<'a> {
    /// A base64 string or data URL.
    Inline(&'a str),
    Remote(&'a Remote),
}

pub fn resolve(
    source: Source<'_>,
    detail: Detail,
    fetched: &Fetched,
    planner: &dyn Planner,
    limits: &Limits,
) -> Result<MediaItem, MediaError> {
    let (bytes, id) = load(source, detail, fetched, limits)?;
    inspect(bytes, id, detail, planner, limits)
}

/// Accumulates media in first-appearance order and counts parts before deduplication.
pub struct MediaPass<'a> {
    fetched: &'a Fetched,
    planner: &'a dyn Planner,
    limits: &'a Limits,
    count: usize,
    indices: HashMap<MediaId, usize>,
    items: Vec<MediaItem>,
}

impl<'a> MediaPass<'a> {
    pub fn new(fetched: &'a Fetched, planner: &'a dyn Planner, limits: &'a Limits) -> Self {
        Self {
            fetched,
            planner,
            limits,
            count: 0,
            indices: HashMap::new(),
            items: Vec::new(),
        }
    }

    pub fn push(
        &mut self,
        source: Source<'_>,
        detail: Detail,
        position: MediaPosition,
    ) -> Result<usize, MediaError> {
        if self.count == self.limits.max_images {
            return Err(MediaError::from(Diagnostic::TooManyImages).at(position));
        }
        self.count += 1;
        let (bytes, id) =
            load(source, detail, self.fetched, self.limits).map_err(|err| err.at(position))?;
        if let Some(&index) = self.indices.get(&id) {
            return Ok(index);
        }
        let mut item = inspect(bytes, id, detail, self.planner, self.limits)
            .map_err(|err| err.at(position))?;
        item.position = Some(position);
        let index = self.items.len();
        self.items.push(item);
        self.indices.insert(id, index);
        Ok(index)
    }

    pub fn into_items(self) -> Vec<MediaItem> {
        self.items
    }
}

fn load(
    source: Source<'_>,
    detail: Detail,
    fetched: &Fetched,
    limits: &Limits,
) -> Result<(Bytes, MediaId), MediaError> {
    let bytes = match source {
        Source::Inline(data) => decode_inline(data, limits.max_image_bytes)?,
        Source::Remote(remote) => fetched
            .get(remote)
            .cloned()
            .ok_or(Diagnostic::RemoteImage)?,
    };
    if bytes.len() > limits.max_image_bytes {
        return Err(Diagnostic::ImageTooLarge.into());
    }
    let id = MediaId::new(&bytes, detail);
    Ok((bytes, id))
}

fn inspect(
    bytes: Bytes,
    id: MediaId,
    detail: Detail,
    planner: &dyn Planner,
    limits: &Limits,
) -> Result<MediaItem, MediaError> {
    let (format, mut size, orientation) = header::probe(&bytes, limits.max_image_pixels)?;
    if (5..=8).contains(&orientation) {
        size = (size.1, size.0);
    }
    Ok(MediaItem {
        id,
        bytes,
        format,
        size,
        orientation,
        plan: planner.plan(size, detail),
        position: None,
    })
}

fn decode_inline(data: &str, max_bytes: usize) -> Result<Bytes, Diagnostic> {
    const BASE64: GeneralPurpose = GeneralPurpose::new(
        &alphabet::STANDARD,
        GeneralPurposeConfig::new().with_decode_padding_mode(DecodePaddingMode::Indifferent),
    );

    let data = data.trim();
    let data = if data
        .get(..5)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("data:"))
    {
        let (metadata, payload) = data.split_once(',').ok_or(Diagnostic::InvalidImageData)?;
        if !metadata
            .rsplit(';')
            .next()
            .is_some_and(|flag| flag.trim().eq_ignore_ascii_case("base64"))
            || !metadata.contains(';')
        {
            return Err(Diagnostic::InvalidImageData);
        }
        payload
    } else {
        data
    };

    let max_encoded = max_bytes.div_ceil(3).saturating_mul(4);
    let normalized;
    let data = if data
        .bytes()
        .any(|ch| !ch.is_ascii() || ch.is_ascii_whitespace() || ch == b'-' || ch == b'_')
    {
        let mut clean = Vec::with_capacity(data.len().min(max_encoded).min(64 * 1024));
        for ch in data.chars().filter(|ch| !ch.is_whitespace()) {
            if clean.len() == max_encoded {
                return Err(Diagnostic::ImageTooLarge);
            }
            clean.push(match ch {
                '-' => b'+',
                '_' => b'/',
                ch if ch.is_ascii() => ch as u8,
                _ => return Err(Diagnostic::InvalidImageData),
            });
        }
        normalized = clean;
        normalized.as_slice()
    } else {
        data.as_bytes()
    };
    if data.len() > max_encoded {
        return Err(Diagnostic::ImageTooLarge);
    }
    let bytes = BASE64
        .decode(data)
        .map_err(|_| Diagnostic::InvalidImageData)?;
    if bytes.is_empty() {
        return Err(Diagnostic::InvalidImageData);
    }
    Ok(bytes.into())
}

/// The aspect-ratio rounding used by Pillow thumbnail for a square bounding box.
pub fn thumbnail_size((width, height): (u32, u32), max_side: u32) -> (u32, u32) {
    if width.max(height) <= max_side || width == 0 || height == 0 {
        return (width, height);
    }
    fn round_aspect(value: f64, error: impl Fn(f64) -> f64) -> u32 {
        let floor = value.floor();
        let ceil = value.ceil();
        let closest = if error(ceil) < error(floor) {
            ceil
        } else {
            floor
        };
        (closest as u32).max(1)
    }
    let aspect = f64::from(width) / f64::from(height);
    let side = f64::from(max_side);
    if aspect <= 1.0 {
        (
            round_aspect(side * aspect, |w| (aspect - w / side).abs()),
            max_side,
        )
    } else {
        let height = round_aspect(side / aspect, |h| {
            if h == 0.0 {
                0.0
            } else {
                (aspect - side / h).abs()
            }
        });
        (max_side, height)
    }
}
