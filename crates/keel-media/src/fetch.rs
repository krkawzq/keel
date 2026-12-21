use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::pin::Pin;

use bytes::Bytes;
use futures_util::stream::{FuturesUnordered, StreamExt};

pub const DEFAULT_MAX_CONCURRENT_FETCHES: usize = 8;
/// Default remote-image payload budget per request, equivalent to four 32 MiB images.
pub const DEFAULT_MAX_TOTAL_IMAGE_BYTES: usize = 128 * 1024 * 1024;

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
pub type Fetched = HashMap<Remote, Bytes>;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Remote {
    Url(String),
    FileId(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("remote_image")]
pub struct FetchError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum UrlValidationError {
    #[error("unsupported remote url scheme")]
    UnsupportedScheme,
    #[error("invalid remote url host")]
    InvalidHost,
    #[error("forbidden remote url host")]
    ForbiddenHost,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FetchOptions {
    /// Maximum number of unique remote sources fetched per request.
    pub max_images: usize,
    /// Maximum number of remote fetch futures polled concurrently.
    pub max_concurrency: usize,
    /// Permit loopback destinations (`127.0.0.0/8`, `::1`, `localhost`).
    pub allow_loopback: bool,
    /// Permit private, link-local, CGNAT, and other non-global IP destinations.
    pub allow_private_ips: bool,
}

/// Byte limits for the bounded remote image fetch functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FetchLimits {
    /// Maximum accepted bytes for one fetched image.
    pub max_image_bytes: usize,
    /// Maximum combined bytes retained for fetched images in one request.
    pub max_total_bytes: usize,
}

impl Default for FetchLimits {
    fn default() -> Self {
        Self {
            max_image_bytes: crate::Limits::default().max_image_bytes,
            max_total_bytes: DEFAULT_MAX_TOTAL_IMAGE_BYTES,
        }
    }
}

impl Default for FetchOptions {
    fn default() -> Self {
        Self {
            max_images: crate::Limits::default().max_images,
            max_concurrency: DEFAULT_MAX_CONCURRENT_FETCHES,
            allow_loopback: false,
            allow_private_ips: false,
        }
    }
}

/// URL validation only covers the supplied spelling. Network implementations must
/// check each resolved address and redirect, and bound the response while reading.
pub trait Fetcher: Send + Sync {
    fn fetch<'a>(&'a self, source: &'a Remote) -> BoxFuture<'a, Result<Bytes, FetchError>>;

    /// Network transports must enforce this policy on each connection and redirect.
    fn fetch_with_policy<'a>(
        &'a self,
        source: &'a Remote,
        max_bytes: usize,
        _options: FetchOptions,
    ) -> BoxFuture<'a, Result<Bytes, FetchError>> {
        self.fetch_bounded(source, max_bytes)
    }

    /// Fetch with a response-size limit. Implementations that stream responses should override
    /// this method to stop reading as soon as the limit is exceeded. The default keeps existing
    /// fetchers source-compatible and checks the size after fetch completes.
    fn fetch_bounded<'a>(
        &'a self,
        source: &'a Remote,
        max_bytes: usize,
    ) -> BoxFuture<'a, Result<Bytes, FetchError>> {
        Box::pin(async move {
            let bytes = self.fetch(source).await?;
            if bytes.len() > max_bytes {
                Err(FetchError)
            } else {
                Ok(bytes)
            }
        })
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct RejectRemote;

impl Fetcher for RejectRemote {
    fn fetch(&self, _: &Remote) -> BoxFuture<'_, Result<Bytes, FetchError>> {
        Box::pin(async { Err(FetchError) })
    }
}

/// Validates a remote image URL against allowed schemes (`http://`, `https://`) and SSRF
/// host/IP restrictions (private, link-local, metadata, and optional loopback blocks).
pub fn validate_remote_url(url: &str, allow_loopback: bool) -> Result<(), UrlValidationError> {
    validate_remote_url_with_options(
        url,
        FetchOptions {
            allow_loopback,
            ..FetchOptions::default()
        },
    )
}

/// Validates a remote image URL according to explicit [`FetchOptions`].
pub fn validate_remote_url_with_options(
    url: &str,
    options: FetchOptions,
) -> Result<(), UrlValidationError> {
    if url.bytes().any(|b| b.is_ascii_control()) {
        return Err(UrlValidationError::InvalidHost);
    }
    let rest = if let Some(s) = strip_prefix_ignore_ascii_case(url, "https://") {
        s
    } else if let Some(s) = strip_prefix_ignore_ascii_case(url, "http://") {
        s
    } else {
        return Err(UrlValidationError::UnsupportedScheme);
    };

    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    if authority.is_empty() || authority.bytes().any(|b| b == b'\\') {
        return Err(UrlValidationError::InvalidHost);
    }

    // Use the host portion after any `userinfo@` segment so credential prefixes cannot
    // mask an internal target host.
    let host_port = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
    if host_port.is_empty()
        || !host_port.is_ascii()
        || host_port
            .bytes()
            .any(|b| b.is_ascii_whitespace() || b == b'%')
    {
        return Err(UrlValidationError::InvalidHost);
    }

    let host = if let Some(rest_v6) = host_port.strip_prefix('[') {
        let Some((inside, after)) = rest_v6.split_once(']') else {
            return Err(UrlValidationError::InvalidHost);
        };
        if !after.is_empty() {
            let Some(port) = after.strip_prefix(':') else {
                return Err(UrlValidationError::InvalidHost);
            };
            if !valid_port(port) {
                return Err(UrlValidationError::InvalidHost);
            }
        }
        // Reject zone-scoped IPv6 literals and validate as strict IPv6.
        let ip: Ipv6Addr = inside
            .parse()
            .map_err(|_| UrlValidationError::InvalidHost)?;
        if is_forbidden_ip_with_options(
            IpAddr::V6(ip),
            options.allow_loopback,
            options.allow_private_ips,
        ) {
            return Err(UrlValidationError::ForbiddenHost);
        }
        return Ok(());
    } else {
        match host_port.rsplit_once(':') {
            Some((h, port)) => {
                if !valid_port(port) {
                    return Err(UrlValidationError::InvalidHost);
                }
                if h.contains(':') {
                    return Err(UrlValidationError::InvalidHost);
                }
                h
            }
            None => host_port,
        }
    };

    let host = host.strip_suffix('.').unwrap_or(host);
    if host.len() > 253
        || host.split('.').any(|label| {
            label.is_empty()
                || label.len() > 63
                || !label
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
        })
    {
        return Err(UrlValidationError::InvalidHost);
    }

    let lower = host.to_ascii_lowercase();
    if lower == "localhost" || lower.ends_with(".localhost") {
        if !options.allow_loopback {
            return Err(UrlValidationError::ForbiddenHost);
        }
        return Ok(());
    }
    if !options.allow_private_ips
        && matches!(
            lower.as_str(),
            "metadata.google.internal" | "metadata.goog" | "instance-data"
        )
    {
        return Err(UrlValidationError::ForbiddenHost);
    }

    if let Ok(ip) = host.parse::<IpAddr>() {
        if is_forbidden_ip_with_options(ip, options.allow_loopback, options.allow_private_ips) {
            return Err(UrlValidationError::ForbiddenHost);
        }
        return Ok(());
    }
    if let Some(v4) = parse_obfuscated_ipv4(host) {
        if is_forbidden_ip_with_options(
            IpAddr::V4(v4),
            options.allow_loopback,
            options.allow_private_ips,
        ) {
            return Err(UrlValidationError::ForbiddenHost);
        }
        return Ok(());
    }

    Ok(())
}

/// Returns `true` when `ip` belongs to a non-global range blocked for SSRF protection.
pub fn is_forbidden_ip(ip: IpAddr, allow_loopback: bool) -> bool {
    is_forbidden_ip_with_options(ip, allow_loopback, false)
}

pub(crate) fn is_forbidden_ip_with_options(
    ip: IpAddr,
    allow_loopback: bool,
    allow_private_ips: bool,
) -> bool {
    match ip {
        IpAddr::V4(v4) => is_forbidden_ipv4(v4, allow_loopback, allow_private_ips),
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                return is_forbidden_ipv4(v4, allow_loopback, allow_private_ips);
            }
            if v6.is_loopback() {
                return !allow_loopback;
            }
            if v6.is_unspecified() {
                return !allow_private_ips;
            }
            if allow_private_ips {
                return false;
            }
            let segments = v6.segments();
            // Do not route private destinations through address translation or tunnels.
            if segments[..6] == [0x64, 0xff9b, 0, 0, 0, 0] || segments[..6] == [0; 6] {
                let ip = Ipv4Addr::from((u32::from(segments[6]) << 16) | u32::from(segments[7]));
                return is_forbidden_ipv4(ip, false, false);
            }
            let first = segments[0];
            if first == 0x2002 || segments[..2] == [0x2001, 0] || segments[..3] == [0x64, 0xff9b, 1]
            {
                return true;
            }
            let is_unique_local = (first & 0xfe00) == 0xfc00;
            let is_link_local = (first & 0xffc0) == 0xfe80;
            is_unique_local || is_link_local || v6.is_multicast()
        }
    }
}

fn is_forbidden_ipv4(v4: Ipv4Addr, allow_loopback: bool, allow_private_ips: bool) -> bool {
    let octets = v4.octets();
    if v4.is_loopback() {
        return !allow_loopback;
    }
    if allow_private_ips {
        return false;
    }
    let is_this_network = octets[0] == 0;
    let is_cgnat = octets[0] == 100 && (octets[1] & 0xc0) == 64;
    let is_reserved = octets[0] >= 240;
    let is_benchmark = octets[0] == 198 && matches!(octets[1], 18 | 19);
    is_this_network
        || v4.is_documentation()
        || octets[..3] == [192, 0, 0]
        || v4.is_private()
        || v4.is_link_local()
        || is_cgnat
        || is_benchmark
        || v4.is_multicast()
        || v4.is_broadcast()
        || is_reserved
}

fn valid_port(port: &str) -> bool {
    port.bytes().all(|b| b.is_ascii_digit()) && port.parse::<u16>().is_ok_and(|n| n != 0)
}

/// Parses `inet_aton`-style integer/hex/octal/shorthand IPv4 literals (e.g. `2130706433`,
/// `0x7f000001`, `0177.0.0.1`, `127.1`) so non-canonical numeric hosts cannot bypass IP checks.
fn parse_obfuscated_ipv4(host: &str) -> Option<Ipv4Addr> {
    let mut vals = [0; 4];
    let mut count = 0;
    for part in host.split('.') {
        if count == vals.len() || part.is_empty() {
            return None;
        }
        let val = if let Some(hex) = part.strip_prefix("0x").or_else(|| part.strip_prefix("0X")) {
            if hex.is_empty() {
                0
            } else {
                u64::from_str_radix(hex, 16).ok()?
            }
        } else if part.starts_with('0') && part.len() > 1 {
            u64::from_str_radix(&part[1..], 8).ok()?
        } else {
            part.parse::<u64>().ok()?
        };
        vals[count] = val;
        count += 1;
    }
    let addr_u32 = match &vals[..count] {
        [a] => u32::try_from(*a).ok()?,
        [a, b] if *a <= 0xff && *b <= 0x00ff_ffff => ((*a as u32) << 24) | (*b as u32),
        [a, b, c] if *a <= 0xff && *b <= 0xff && *c <= 0xffff => {
            ((*a as u32) << 24) | ((*b as u32) << 16) | (*c as u32)
        }
        [a, b, c, d] if *a <= 0xff && *b <= 0xff && *c <= 0xff && *d <= 0xff => {
            ((*a as u32) << 24) | ((*b as u32) << 16) | ((*c as u32) << 8) | (*d as u32)
        }
        _ => return None,
    };
    Some(Ipv4Addr::from(addr_u32))
}

fn strip_prefix_ignore_ascii_case<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let head = s.get(..prefix.len())?;
    head.eq_ignore_ascii_case(prefix)
        .then(|| &s[prefix.len()..])
}

/// Keep successful fetches so the media pass can report failures in part order.
pub async fn fetch_remote(
    sources: impl IntoIterator<Item = Remote>,
    fetcher: &dyn Fetcher,
) -> Fetched {
    fetch_remote_with_options(sources, fetcher, FetchOptions::default()).await
}

/// Fetch unique remote sources with the default byte limits.
pub async fn fetch_remote_with_options(
    sources: impl IntoIterator<Item = Remote>,
    fetcher: &dyn Fetcher,
    options: FetchOptions,
) -> Fetched {
    fetch_remote_bounded_with_options(sources, fetcher, options, FetchLimits::default()).await
}

/// Fetch remote images with per-image and aggregate byte budgets.
///
/// The default aggregate limit retains at most four default-sized images (128 MiB) per
/// request. In-flight fetches reserve their maximum response size against the same budget.
pub async fn fetch_remote_bounded(
    sources: impl IntoIterator<Item = Remote>,
    fetcher: &dyn Fetcher,
) -> Fetched {
    fetch_remote_bounded_with_options(
        sources,
        fetcher,
        FetchOptions::default(),
        FetchLimits::default(),
    )
    .await
}

/// fetch_remote_bounded with explicit concurrency, URL, image, and request byte limits.
pub async fn fetch_remote_bounded_with_options(
    sources: impl IntoIterator<Item = Remote>,
    fetcher: &dyn Fetcher,
    options: FetchOptions,
    limits: FetchLimits,
) -> Fetched {
    let mut fetched = Fetched::new();
    fetch_remote_bounded_into(sources, fetcher, options, limits, &mut fetched).await;
    fetched
}

/// Clear the request-local map and publish each completed fetch so dropping
/// the future at the deadline retains completed images.
pub async fn fetch_remote_bounded_into(
    sources: impl IntoIterator<Item = Remote>,
    fetcher: &dyn Fetcher,
    options: FetchOptions,
    limits: FetchLimits,
    fetched: &mut Fetched,
) {
    fetched.clear();
    if options.max_images == 0 || limits.max_image_bytes == 0 || limits.max_total_bytes == 0 {
        return;
    }

    let mut seen = HashSet::new();
    let mut sources = sources
        .into_iter()
        .filter(|source| {
            if let Remote::Url(url) = source
                && validate_remote_url_with_options(url, options).is_err()
            {
                return false;
            }
            seen.insert(source.clone())
        })
        .take(options.max_images)
        .fuse();

    let concurrency = options.max_concurrency.max(1);
    let mut pending = FuturesUnordered::new();
    let mut available = limits.max_total_bytes;
    loop {
        // Only give a fetch less than the per-image cap when the remaining budget
        // is final. In-flight reservations can still shrink on completion.
        while pending.len() < concurrency
            && available != 0
            && (available >= limits.max_image_bytes || pending.is_empty())
        {
            let Some(source) = sources.next() else { break };
            let reserved = available.min(limits.max_image_bytes);
            available -= reserved;
            pending.push(async move {
                let result = fetcher.fetch_with_policy(&source, reserved, options).await;
                (source, reserved, result)
            });
        }
        let Some((source, reserved, result)) = pending.next().await else {
            break;
        };
        available += reserved;
        if let Ok(bytes) = result
            && bytes.len() <= reserved
        {
            available -= bytes.len();
            fetched.insert(source, bytes);
        }
    }
}
