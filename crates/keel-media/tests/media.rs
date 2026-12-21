use std::future::{Future, poll_fn};
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};
use std::task::{Context, Poll, Waker};

use base64::Engine as _;
use bytes::Bytes;
use image::codecs::{bmp::BmpEncoder, gif::GifEncoder, png::PngEncoder, webp::WebPEncoder};
use image::{ExtendedColorType, Frame, ImageEncoder, Rgba, RgbaImage};

use keel_media::{
    BoxFuture, Detail, Diagnostic, FetchError, FetchLimits, Fetched, Fetcher, Fit, Format, Limits,
    MediaId, MediaPass, MediaPosition, Planner, RejectRemote, Remote, Source, Transform,
    VisionPlan, collect_remote_sources, fetch_remote, fetch_remote_bounded_with_options,
    media_pass, media_pass_with_url_fallback, prepare_rgb8, resolve,
};
use keel_protocol::{PartKind, Request, Surface, convert};
use serde_json::json;

struct Preserve;

impl Planner for Preserve {
    fn plan(&self, size: (u32, u32), _: Detail) -> VisionPlan {
        VisionPlan {
            tokens: 1,
            grid: (1, 1),
            transform: Transform {
                pre_max_side: None,
                target: size,
                fit: Fit::Stretch,
            },
        }
    }
}

fn inline(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

fn png(width: u32, height: u32) -> Vec<u8> {
    let mut data = Vec::new();
    PngEncoder::new(&mut data)
        .write_image(
            &vec![70; width as usize * height as usize * 3],
            width,
            height,
            ExtendedColorType::Rgb8,
        )
        .unwrap();
    data
}

fn tiff_orientation(orientation: u8) -> Vec<u8> {
    let mut tiff = b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0".to_vec();
    tiff.extend([orientation, 0, 0, 0, 0, 0, 0, 0]);
    tiff
}

fn png_oriented(orientation: u8) -> Vec<u8> {
    let mut data = Vec::new();
    {
        let mut writer = png::Encoder::new(&mut data, 3, 2).write_header().unwrap();
        writer
            .write_chunk(png::chunk::eXIf, &tiff_orientation(orientation))
            .unwrap();
        writer.write_image_data(&[1, 2, 3, 4, 5, 6]).unwrap();
    }
    data
}

fn jpeg() -> Vec<u8> {
    let source = turbojpeg::Image {
        pixels: &[30u8; 9 * 7 * 3][..],
        width: 9,
        height: 7,
        pitch: 9 * 3,
        format: turbojpeg::PixelFormat::RGB,
    };
    turbojpeg::compress(source, 85, turbojpeg::Subsamp::Sub2x2)
        .unwrap()
        .to_vec()
}

fn gif() -> Vec<u8> {
    let mut data = Vec::new();
    {
        let mut encoder = GifEncoder::new(&mut data);
        for rgb in [[14, 44, 84, 255], [255, 1, 1, 255]] {
            let image = RgbaImage::from_pixel(3, 2, Rgba(rgb));
            encoder.encode_frame(Frame::new(image)).unwrap();
        }
    }
    data
}

fn webp(rgb: [u8; 3]) -> Vec<u8> {
    let mut data = Vec::new();
    WebPEncoder::new_lossless(&mut data)
        .write_image(&rgb.repeat(6), 3, 2, ExtendedColorType::Rgb8)
        .unwrap();
    data
}

fn riff_chunk(output: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    output.extend(tag);
    output.extend((data.len() as u32).to_le_bytes());
    output.extend(data);
    if !data.len().is_multiple_of(2) {
        output.push(0);
    }
}

fn webp_extended(flags: u8, fill: impl FnOnce(&mut Vec<u8>)) -> Vec<u8> {
    let mut data = b"RIFF\0\0\0\0WEBP".to_vec();
    riff_chunk(&mut data, b"VP8X", &[flags, 0, 0, 0, 2, 0, 0, 1, 0, 0]);
    fill(&mut data);
    let riff_len = data.len() as u32 - 8;
    data[4..8].copy_from_slice(&riff_len.to_le_bytes());
    data
}

fn animated_webp() -> Vec<u8> {
    webp_extended(2, |data| {
        riff_chunk(data, b"ANIM", &[0; 6]);
        for rgb in [[14, 44, 84], [255, 1, 1]] {
            let mut frame = vec![0, 0, 0, 0, 0, 0, 2, 0, 0, 1, 0, 0, 10, 0, 0, 2];
            frame.extend(&webp(rgb)[12..]);
            riff_chunk(data, b"ANMF", &frame);
        }
    })
}

fn bmp() -> Vec<u8> {
    let mut data = Vec::new();
    BmpEncoder::new(&mut data)
        .encode(&[70; 18], 3, 2, ExtendedColorType::Rgb8)
        .unwrap();
    data
}

fn resolve_bytes(data: &[u8]) -> keel_media::MediaItem {
    resolve(
        Source::Inline(&inline(data)),
        Detail::Auto,
        &Fetched::new(),
        &Preserve,
        &Limits::default(),
    )
    .unwrap()
}

#[test]
fn magic_overrides_declared_mime_and_inline_encoding_is_lenient() {
    let data = png(4, 3);
    let encoded = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(&data);
    let encoded = encoded
        .as_bytes()
        .chunks(9)
        .map(|part| std::str::from_utf8(part).unwrap())
        .collect::<Vec<_>>()
        .join(" \n\u{2003}\t");
    let data_url = format!(" DATA:image/jpeg;BASE64, {encoded} ");
    let item = resolve(
        Source::Inline(&data_url),
        Detail::Auto,
        &Fetched::new(),
        &Preserve,
        &Limits::default(),
    )
    .unwrap();
    assert_eq!(item.bytes.as_ref(), data);
    assert_eq!(item.format, Format::Png);
    assert_eq!(item.size, (4, 3));
    assert_eq!(Detail::from("original"), Detail::Auto);
    assert_eq!(Detail::from("unexpected"), Detail::Auto);
    let mut key = data.clone();
    key.extend(b"auto");
    let hash = blake3::hash(&key);
    assert_eq!(item.id.0, hash.as_bytes()[..16]);
}

#[test]
fn diagnoses_image_problems_at_the_part() {
    let fetched = Fetched::new();
    let pos = MediaPosition {
        message: 3,
        part: 5,
    };
    let image = inline(&png(3, 2));
    let unsupported = inline(b"P6\n3 2\n255\n");
    let broken = inline(b"\x89PNG\r\n\x1a\n");
    let jpeg_header_only = inline(b"\xff\xd8\xff\xd9");
    let remote = Remote::FileId("missing".into());
    let defaults = Limits::default();
    let cases = [
        (
            Source::Inline(&image),
            Limits {
                max_images: 0,
                ..defaults
            },
            Diagnostic::TooManyImages,
        ),
        (
            Source::Inline(&image),
            Limits {
                max_image_bytes: 10,
                ..defaults
            },
            Diagnostic::ImageTooLarge,
        ),
        (
            Source::Inline(&image),
            Limits {
                max_image_pixels: 5,
                ..defaults
            },
            Diagnostic::ImagePixelsExceeded,
        ),
        (
            Source::Inline(&unsupported),
            defaults,
            Diagnostic::UnsupportedImageFormat,
        ),
        (
            Source::Inline("not base64!"),
            defaults,
            Diagnostic::InvalidImageData,
        ),
        (
            Source::Inline(&broken),
            defaults,
            Diagnostic::InvalidImageData,
        ),
        (
            Source::Inline(&jpeg_header_only),
            defaults,
            Diagnostic::InvalidImageData,
        ),
        (Source::Remote(&remote), defaults, Diagnostic::RemoteImage),
    ];
    for (source, limits, diagnostic) in cases {
        let mut pass = MediaPass::new(&fetched, &Preserve, &limits);
        let error = pass.push(source, Detail::Auto, pos).unwrap_err();
        assert_eq!(error.diagnostic, diagnostic);
        assert_eq!(error.position, Some(pos));
        assert_eq!(
            error.to_string(),
            format!("{diagnostic} at messages[3].content[5]")
        );
    }
}

#[test]
fn dedup_counts_each_part_and_keeps_the_first_position() {
    let remote = Remote::FileId("same-png".into());
    let bytes = Bytes::from(png(3, 2));
    let data = inline(&bytes);
    let limits = Limits {
        max_images: 3,
        ..Limits::default()
    };
    let fetched = Fetched::from([(remote.clone(), bytes.clone())]);
    let mut pass = MediaPass::new(&fetched, &Preserve, &limits);
    let pos = |part| MediaPosition { message: 0, part };
    assert_eq!(
        pass.push(Source::Inline(&data), Detail::Auto, pos(0))
            .unwrap(),
        0
    );
    assert_eq!(
        pass.push(Source::Remote(&remote), Detail::Auto, pos(1))
            .unwrap(),
        0
    );
    assert_eq!(
        pass.push(Source::Inline(&data), Detail::High, pos(2))
            .unwrap(),
        1
    );
    assert_eq!(
        pass.push(Source::Remote(&remote), Detail::Auto, pos(3))
            .unwrap_err()
            .diagnostic,
        Diagnostic::TooManyImages,
    );
    let items = pass.into_items();
    assert_eq!(items.len(), 2);
    assert_eq!(items[0].position, Some(pos(0)));
    assert_eq!(items[1].id, MediaId::new(&bytes, Detail::High));
}

#[test]
fn detects_dimensions_and_prepares_each_supported_format() {
    for (format, data, size, first_pixel) in [
        (Format::Jpeg, jpeg(), (9, 7), [30; 3]),
        (Format::Png, png(3, 2), (3, 2), [70; 3]),
        (Format::Gif, gif(), (3, 2), [14, 44, 84]),
        (Format::WebP, webp([15, 30, 70]), (3, 2), [15, 30, 70]),
        (Format::WebP, animated_webp(), (3, 2), [14, 44, 84]),
        (Format::Bmp, bmp(), (3, 2), [70; 3]),
    ] {
        let item = resolve_bytes(&data);
        assert_eq!(
            (item.format, item.size, item.orientation),
            (format, size, 1)
        );
        let rgb = prepare_rgb8(&item).unwrap();
        assert_eq!((rgb.id, rgb.size), (item.id, size));
        assert_eq!(
            rgb.pixels.as_ref(),
            first_pixel.repeat((size.0 * size.1) as usize)
        );
    }
}

#[test]
fn applies_each_exif_orientation_to_the_pixels() {
    let cases = [
        (1, [1, 2, 3, 4, 5, 6]),
        (2, [3, 2, 1, 6, 5, 4]),
        (3, [6, 5, 4, 3, 2, 1]),
        (4, [4, 5, 6, 1, 2, 3]),
        (5, [1, 4, 2, 5, 3, 6]),
        (6, [4, 1, 5, 2, 6, 3]),
        (7, [6, 3, 5, 2, 4, 1]),
        (8, [3, 6, 2, 5, 1, 4]),
    ];
    for (orientation, expected) in cases {
        let item = resolve_bytes(&png_oriented(orientation));
        assert_eq!(item.orientation, orientation);
        assert_eq!(item.size, if orientation < 5 { (3, 2) } else { (2, 3) });
        let rgb = prepare_rgb8(&item).unwrap();
        let expected: Vec<_> = expected.into_iter().flat_map(|value| [value; 3]).collect();
        assert_eq!(rgb.pixels.as_ref(), expected);
    }
}

#[test]
fn reads_exif_tags_in_jpeg_and_webp() {
    let mut data = jpeg();
    let mut app1 = vec![0xff, 0xe1];
    let tiff = tiff_orientation(6);
    app1.extend(((tiff.len() + 8) as u16).to_be_bytes());
    app1.extend(b"Exif\0\0");
    app1.extend(&tiff);
    data.splice(2..2, app1);
    let item = resolve_bytes(&data);
    assert_eq!((item.size, item.orientation), ((7, 9), 6));

    let data = webp_extended(8, |data| {
        data.extend(&webp([1, 2, 3])[12..]);
        riff_chunk(data, b"EXIF", &tiff);
    });
    let item = resolve_bytes(&data);
    assert_eq!((item.size, item.orientation), ((2, 3), 6));
}

#[test]
fn prepares_alpha_and_center_padding() {
    let mut data = Vec::new();
    PngEncoder::new(&mut data)
        .write_image(
            &[200, 0, 100, 128, 100, 150, 50, 0],
            2,
            1,
            ExtendedColorType::Rgba8,
        )
        .unwrap();
    let mut item = resolve_bytes(&data);
    item.plan.transform = Transform {
        pre_max_side: None,
        target: (2, 4),
        fit: Fit::Pad { rgb: [9, 8, 7] },
    };

    let rgb = prepare_rgb8(&item).unwrap();
    assert_eq!(rgb.size, (2, 4));
    let pad = [9, 8, 7].repeat(2);
    assert_eq!(&rgb.pixels[0..12], pad.repeat(2));
    assert_eq!(&rgb.pixels[12..18], &[227, 127, 177, 255, 255, 255]);
    assert_eq!(&rgb.pixels[18..24], pad);
}

#[test]
fn low_thumbnail_uses_the_oriented_aspect_ratio() {
    let mut data = Vec::new();
    {
        let mut writer = png::Encoder::new(&mut data, 4, 3).write_header().unwrap();
        writer
            .write_chunk(png::chunk::eXIf, &tiff_orientation(6))
            .unwrap();
        writer.write_image_data(&[40; 12]).unwrap();
    }
    let mut item = resolve_bytes(&data);
    item.plan.transform = Transform {
        pre_max_side: Some(2),
        target: (3, 2),
        fit: Fit::Pad { rgb: [127; 3] },
    };
    let prepared = prepare_rgb8(&item).unwrap();
    assert_eq!(prepared.size, (3, 2));
    assert_eq!(
        prepared.pixels.as_ref(),
        &[127, 127, 127, 40, 40, 40, 127, 127, 127].repeat(2),
    );
}

#[test]
fn prepare_reports_a_pixel_decode_error_with_the_part() {
    let mut data = png(3, 2);
    let idat = data
        .windows(4)
        .position(|window| window == b"IDAT")
        .unwrap();
    data.truncate(idat + 4);
    let source = inline(&data);
    let fetched = Fetched::new();
    let limits = Limits::default();
    let pos = MediaPosition {
        message: 2,
        part: 3,
    };
    let mut pass = MediaPass::new(&fetched, &Preserve, &limits);
    pass.push(Source::Inline(&source), Detail::Low, pos)
        .unwrap();
    let item = &pass.into_items()[0];
    let error = prepare_rgb8(item).unwrap_err();
    assert_eq!(
        (error.diagnostic, error.position),
        (Diagnostic::InvalidImageData, Some(pos))
    );
}

#[test]
fn polls_unique_remote_sources_concurrently() {
    struct Fetch<'a> {
        started: &'a AtomicUsize,
        released: &'a std::sync::atomic::AtomicBool,
    }

    impl Fetcher for Fetch<'_> {
        fn fetch<'a>(&'a self, source: &'a Remote) -> BoxFuture<'a, Result<Bytes, FetchError>> {
            Box::pin(async move {
                self.started.fetch_add(1, Ordering::Relaxed);
                poll_fn(|cx| {
                    if self.released.load(Ordering::Relaxed) {
                        Poll::Ready(())
                    } else {
                        cx.waker().wake_by_ref();
                        Poll::Pending
                    }
                })
                .await;
                match source {
                    Remote::Url(_) => Ok(Bytes::from_static(b"resolved")),
                    Remote::FileId(_) => Err(FetchError),
                }
            })
        }
    }

    let started = AtomicUsize::new(0);
    let released = std::sync::atomic::AtomicBool::new(false);
    let fetcher = Fetch {
        started: &started,
        released: &released,
    };
    let url = Remote::Url("https://images.example/a".into());
    let file = Remote::FileId("file-1".into());
    let mut future = Box::pin(fetch_remote(
        [url.clone(), file.clone(), url.clone()],
        &fetcher,
    ));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(future.as_mut().poll(&mut cx).is_pending());
    assert_eq!(started.load(Ordering::Relaxed), 2);
    released.store(true, Ordering::Relaxed);
    let Poll::Ready(fetched) = future.as_mut().poll(&mut cx) else {
        panic!("fetches did not complete")
    };
    assert_eq!(
        fetched,
        Fetched::from([(url.clone(), Bytes::from_static(b"resolved"))])
    );
    let mut rejected = Box::pin(fetch_remote([url, file], &RejectRemote));
    assert_eq!(rejected.as_mut().poll(&mut cx), Poll::Ready(Fetched::new()));
}

#[test]
fn resolves_image_parts_in_order_and_keeps_documents() {
    struct Images(Bytes);

    impl Fetcher for Images {
        fn fetch(&self, _: &Remote) -> BoxFuture<'_, Result<Bytes, FetchError>> {
            Box::pin(async { Ok(self.0.clone()) })
        }
    }

    let bytes = Bytes::from(png(3, 2));
    let data = inline(&bytes);
    let url = "https://images.example/png";
    let body = json!({
        "input": [
            {"role": "user", "content": [
                {"type": "input_image", "image_url": data, "cache_control": {"type": "ephemeral"}},
                {"type": "input_file", "file_id": "document", "file_data": data},
                {"type": "input_image", "file_id": "image", "detail": "low"}
            ]},
            {"role": "user", "content": [
                {"type": "input_image", "image_url": url}
            ]}
        ]
    });
    let mut request = convert(Surface::Responses, body.to_string().as_bytes(), &[])
        .unwrap()
        .request;
    let sources = collect_remote_sources(&request);
    assert_eq!(
        sources,
        [Remote::FileId("image".into()), Remote::Url(url.into())]
    );
    let fetcher = Images(bytes.clone());
    let mut future = Box::pin(fetch_remote(sources, &fetcher));
    let Poll::Ready(fetched) = future
        .as_mut()
        .poll(&mut Context::from_waker(Waker::noop()))
    else {
        panic!("in-memory fetch did not complete");
    };

    let items = media_pass(&mut request, &fetched, &Preserve, &Limits::default()).unwrap();
    assert_eq!(items.len(), 2);
    assert_eq!(items[0].id, MediaId::new(&bytes, Detail::Auto));
    assert_eq!(
        items[0].position,
        Some(MediaPosition {
            message: 0,
            part: 0
        })
    );
    assert_eq!(items[1].id, MediaId::new(&bytes, Detail::Low));
    assert_eq!(
        items[1].position,
        Some(MediaPosition {
            message: 0,
            part: 2
        })
    );
    assert!(collect_remote_sources(&request).is_empty());

    let serialized = serde_json::to_string(&request).unwrap();
    let value: serde_json::Value = serde_json::from_str(&serialized).unwrap();
    assert_eq!(
        value["messages"][0]["content"],
        json!([
            {"type": "image", "media": 0, "cache_control": {"type": "ephemeral"}},
            {"type": "file", "file": {"file_id": "document", "file_data": data}},
            {"type": "image", "media": 1}
        ])
    );
    assert_eq!(
        value["messages"][1]["content"],
        json!([{"type": "image", "media": 0}])
    );
    assert_eq!(
        serde_json::from_str::<Request>(&serialized).unwrap(),
        request
    );
}

#[test]
fn url_fallback_preserves_order_metadata_and_successful_images() {
    let body = json!({"messages":[{"role":"user","content":[
        {"type":"image_url","image_url":"https://example.org/missing?a=1&b=2","cache_control":{"type":"ephemeral"}},
        {"type":"text","text":"compare"},
        {"type":"image_url","image_url":"https://example.org/photo"},
        {"type":"image_url","image_url":"https://example.org/html"},
        {"type":"image_url","image_url":"http://example.org/truncated"},
        {"type":"image_url","image_url":"https://example.org/photo"}
    ]}]});
    let mut request = convert(Surface::Chat, body.to_string().as_bytes(), &[])
        .unwrap()
        .request;
    let fetched = Fetched::from([
        (
            Remote::Url("https://example.org/photo".into()),
            Bytes::from(png(3, 2)),
        ),
        (
            Remote::Url("https://example.org/html".into()),
            Bytes::from_static(b"<html>"),
        ),
        (
            Remote::Url("http://example.org/truncated".into()),
            Bytes::from_static(b"GIF89a"),
        ),
    ]);
    let items =
        media_pass_with_url_fallback(&mut request, &fetched, &Preserve, &Limits::default(), true)
            .unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].position.unwrap().part, 2);
    assert_eq!(
        serde_json::to_value(&request).unwrap()["messages"][0]["content"],
        json!([
            {"type":"text","text":"[Image unavailable. URL provided.](https://example.org/missing?a=1&b=2)","cache_control":{"type":"ephemeral"}},
            {"type":"text","text":"compare"},
            {"type":"image","media":0},
            {"type":"text","text":"[Image unavailable. URL provided.](https://example.org/html)"},
            {"type":"text","text":"[Image unavailable. URL provided.](http://example.org/truncated)"},
            {"type":"image","media":0}
        ])
    );
}

#[test]
fn url_fallback_keeps_other_errors_and_counts_missing_images() {
    for (image, cap, diagnostic) in [
        (json!({"file_id":"private"}), 2, Diagnostic::RemoteImage),
        (json!("file:///tmp/img.png"), 2, Diagnostic::RemoteImage),
        (
            json!("data:image/png;base64,?"),
            2,
            Diagnostic::InvalidImageData,
        ),
        (
            json!("https://example.org/missing"),
            1,
            Diagnostic::TooManyImages,
        ),
    ] {
        let body = json!({"messages":[{"role":"user","content":[
            {"type":"image_url","image_url":"https://example.org/missing"},
            {"type":"image_url","image_url":image}
        ]}]});
        let mut request = convert(Surface::Chat, body.to_string().as_bytes(), &[])
            .unwrap()
            .request;
        let original = request.clone();
        let limits = Limits {
            max_images: cap,
            ..Default::default()
        };
        let error =
            media_pass_with_url_fallback(&mut request, &Fetched::new(), &Preserve, &limits, true)
                .unwrap_err();
        assert_eq!(error.diagnostic, diagnostic);
        assert_eq!(error.position.unwrap().part, 1);
        assert_eq!(request, original);
    }
}

#[test]
fn leaves_request_unchanged_on_remote_failure_and_can_retry() {
    let bytes = Bytes::from(png(3, 2));
    let body = json!({
        "messages": [{"role": "user", "content": [
            {"type": "file", "file": {"file_id": "not-fetched"}},
            {"type": "image_url", "image_url": {"url": format!("data:image/webp;base64,{}", inline(&bytes))}},
            {"type": "image_url", "image_url": {"file_id": "retry"}}
        ]}]
    });
    let original = convert(Surface::Chat, body.to_string().as_bytes(), &[])
        .unwrap()
        .request;
    let mut request = original.clone();
    let position = MediaPosition {
        message: 0,
        part: 2,
    };
    let error =
        media_pass(&mut request, &Fetched::new(), &Preserve, &Limits::default()).unwrap_err();
    assert_eq!(
        (error.diagnostic, error.position),
        (Diagnostic::RemoteImage, Some(position))
    );
    assert_eq!(request, original);

    let fetched = Fetched::from([(Remote::FileId("retry".into()), bytes)]);
    let items = media_pass(&mut request, &fetched, &Preserve, &Limits::default()).unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].format, Format::Png);
    assert!(matches!(
        request.messages[0].content[0].kind,
        PartKind::File { .. }
    ));
    assert!(matches!(
        request.messages[0].content[2].kind,
        PartKind::Image { media: 0 }
    ));
}

#[test]
fn diagnoses_malformed_image_parts_at_their_original_positions() {
    let cases = [
        (
            Surface::Chat,
            json!({"type":"image_url","image_url":{"url":42}}),
        ),
        (
            Surface::Chat,
            json!({"type":"image_url","image_url":{"file_id":""}}),
        ),
        (
            Surface::Chat,
            json!({"type":"image_url","image_url":{"url":"https://example.invalid/image","detail":false}}),
        ),
        (
            Surface::Messages,
            json!({"type":"image","source":{"type":"base64","media_type":"image/png"}}),
        ),
    ];
    for (surface, image) in cases {
        let body =
            json!({"messages":[{"role":"user","content":[{"type":"text","text":"keep"}, image]}]});
        let mut request = convert(surface, body.to_string().as_bytes(), &[])
            .unwrap()
            .request;
        assert!(keel_media::collect_remote_sources(&request).is_empty());
        let error =
            media_pass(&mut request, &Fetched::new(), &Preserve, &Limits::default()).unwrap_err();
        assert_eq!(error.diagnostic, Diagnostic::InvalidImageData);
        assert_eq!(
            error.position,
            Some(MediaPosition {
                message: 0,
                part: 1
            })
        );
    }
}

#[test]
fn validate_remote_url_blocks_ssrf_and_non_http_schemes() {
    use keel_media::{UrlValidationError, validate_remote_url};

    assert_eq!(
        validate_remote_url("https://images.example.com/a.png", false),
        Ok(())
    );
    assert_eq!(
        validate_remote_url("http://93.184.216.34:8080/img.jpg", false),
        Ok(())
    );

    for bad_scheme in [
        "file:///etc/passwd",
        "ftp://example.com/a.png",
        "gopher://127.0.0.1:70/",
        "javascript:alert(1)",
    ] {
        assert_eq!(
            validate_remote_url(bad_scheme, false),
            Err(UrlValidationError::UnsupportedScheme),
            "{bad_scheme}"
        );
    }

    for forbidden in [
        "http://127.0.0.1/a.png",
        "http://localhost:8080/a.png",
        "http://sub.localhost/a.png",
        "http://[::1]/a.png",
        "http://[::ffff:127.0.0.1]/a.png",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/internal.png",
        "http://172.16.5.4/internal.png",
        "http://192.168.1.1/internal.png",
        "http://100.64.0.1/cgnat.png",
        "http://[fe80::1]/a.png",
        "http://[fc00::1]/a.png",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://example.com@127.0.0.1/a.png",
        "http://2130706433/a.png",
        "http://0x7f000001/a.png",
        "http://127.0x.0.1/a.png",
    ] {
        assert_eq!(
            validate_remote_url(forbidden, false),
            Err(UrlValidationError::ForbiddenHost),
            "{forbidden}"
        );
    }

    for ambiguous_host in [
        "http://example.org:65536/a",
        "http://[::1]:99999/a",
        "http://images..example/a",
        "http://127%2e0%2e0%2e1/a.png",
        "http://%31%32%37.0.0.1/a.png",
        "http://127\u{3002}0\u{3002}0\u{3002}1/a.png",
        "http://example.com\\@127.0.0.1/a.png",
        "http://127.0.0.1\\@images.example.com/a.png",
    ] {
        assert_eq!(
            validate_remote_url(ambiguous_host, false),
            Err(UrlValidationError::InvalidHost),
            "{ambiguous_host}"
        );
    }

    // Loopback is allowed only when explicitly enabled for testing.
    assert_eq!(
        validate_remote_url("http://127.0.0.1:9000/a.png", true),
        Ok(())
    );
    assert_eq!(
        validate_remote_url("http://localhost:9000/a.png", true),
        Ok(())
    );
    assert_eq!(validate_remote_url("http://[::1]:9000/a.png", true), Ok(()));
    // Private/link-local remain blocked even when allow_loopback=true.
    assert_eq!(
        validate_remote_url("http://169.254.169.254/latest", true),
        Err(UrlValidationError::ForbiddenHost)
    );
}

#[test]
fn fetch_remote_enforces_concurrency_limit_max_images_and_url_filter() {
    use keel_media::{FetchOptions, fetch_remote_with_options};

    struct CountingFetcher<'a> {
        inflight: &'a AtomicUsize,
        max_seen: &'a AtomicUsize,
        total: &'a AtomicUsize,
        release_after: &'a std::sync::atomic::AtomicBool,
    }

    impl Fetcher for CountingFetcher<'_> {
        fn fetch<'a>(&'a self, _: &'a Remote) -> BoxFuture<'a, Result<Bytes, FetchError>> {
            Box::pin(async move {
                let cur = self.inflight.fetch_add(1, Ordering::SeqCst) + 1;
                self.max_seen.fetch_max(cur, Ordering::SeqCst);
                self.total.fetch_add(1, Ordering::SeqCst);
                poll_fn(|cx| {
                    if self.release_after.load(Ordering::SeqCst) {
                        Poll::Ready(())
                    } else {
                        cx.waker().wake_by_ref();
                        Poll::Pending
                    }
                })
                .await;
                self.inflight.fetch_sub(1, Ordering::SeqCst);
                Ok(Bytes::from_static(b"ok"))
            })
        }
    }

    let inflight = AtomicUsize::new(0);
    let max_seen = AtomicUsize::new(0);
    let total = AtomicUsize::new(0);
    let release = std::sync::atomic::AtomicBool::new(false);
    let fetcher = CountingFetcher {
        inflight: &inflight,
        max_seen: &max_seen,
        total: &total,
        release_after: &release,
    };

    let mut sources = vec![
        Remote::Url("http://127.0.0.1/blocked".into()),
        Remote::Url("file:///etc/passwd".into()),
    ];
    for i in 0..10 {
        sources.push(Remote::Url(format!("https://images.example/{i}")));
    }

    let options = FetchOptions {
        max_images: 5,
        max_concurrency: 2,
        allow_loopback: false,
        allow_private_ips: false,
    };
    let mut fut = Box::pin(fetch_remote_with_options(sources, &fetcher, options));
    let mut cx = Context::from_waker(Waker::noop());

    assert!(fut.as_mut().poll(&mut cx).is_pending());
    assert_eq!(inflight.load(Ordering::SeqCst), 2);
    assert_eq!(max_seen.load(Ordering::SeqCst), 2);

    release.store(true, Ordering::SeqCst);
    let Poll::Ready(fetched) = fut.as_mut().poll(&mut cx) else {
        panic!("expected fetch to complete");
    };
    assert_eq!(fetched.len(), 5);
    assert_eq!(total.load(Ordering::SeqCst), 5);
    assert!(max_seen.load(Ordering::SeqCst) <= 2);
    assert!(!fetched.contains_key(&Remote::Url("http://127.0.0.1/blocked".into())));
}

#[test]
fn bounded_fetch_does_not_reject_valid_images_due_to_inflight_reservations() {
    #[derive(Default)]
    struct State {
        limits: Vec<(String, usize)>,
        completed: Vec<String>,
    }

    struct Fetch {
        state: Mutex<State>,
    }

    impl Fetcher for Fetch {
        fn fetch<'a>(&'a self, _: &'a Remote) -> BoxFuture<'a, Result<Bytes, FetchError>> {
            Box::pin(async { Err(FetchError) })
        }

        fn fetch_bounded<'a>(
            &'a self,
            source: &'a Remote,
            max_bytes: usize,
        ) -> BoxFuture<'a, Result<Bytes, FetchError>> {
            let Remote::Url(url) = source else {
                return Box::pin(async { Err(FetchError) });
            };
            let name = url.rsplit('/').next().unwrap().to_owned();
            let (delay, size) = match name.as_str() {
                "large" => (3, 1),
                "small" => (1, 3),
                "tail" => (1, 4),
                _ => return Box::pin(async { Err(FetchError) }),
            };
            assert!(size <= max_bytes);
            Box::pin(async move {
                self.state
                    .lock()
                    .unwrap()
                    .limits
                    .push((name.clone(), max_bytes));
                let mut polls = 0;
                poll_fn(|cx| {
                    if polls >= delay {
                        self.state.lock().unwrap().completed.push(name.clone());
                        Poll::Ready(())
                    } else {
                        polls += 1;
                        cx.waker().wake_by_ref();
                        Poll::Pending
                    }
                })
                .await;
                Ok(Bytes::from(vec![b'x'; size]))
            })
        }
    }

    let fetcher = Fetch {
        state: Mutex::new(State::default()),
    };
    let sources = [
        Remote::Url("https://images.example/large".into()),
        Remote::Url("https://images.example/small".into()),
        Remote::Url("https://images.example/tail".into()),
    ];
    let options = keel_media::FetchOptions {
        max_images: 3,
        max_concurrency: 2,
        ..keel_media::FetchOptions::default()
    };
    let limits = FetchLimits {
        max_image_bytes: 6,
        max_total_bytes: 8,
    };
    let mut future = Box::pin(fetch_remote_bounded_with_options(
        sources, &fetcher, options, limits,
    ));
    let mut context = Context::from_waker(Waker::noop());
    let mut fetched = None;
    for _ in 0..12 {
        if let Poll::Ready(result) = future.as_mut().poll(&mut context) {
            fetched = Some(result);
            break;
        }
    }
    let fetched = fetched.expect("bounded fetch should complete");
    assert_eq!(fetched.len(), 3);
    assert_eq!(fetched.values().map(Bytes::len).sum::<usize>(), 8);

    let state = fetcher.state.lock().unwrap();
    assert_eq!(state.completed, ["large", "small", "tail"]);
    assert_eq!(
        state.limits,
        [("large".into(), 6), ("small".into(), 6), ("tail".into(), 4)]
    );
}

#[test]
fn bounded_fetch_rejects_oversized_default_fetcher_results() {
    struct Oversized;

    impl Fetcher for Oversized {
        fn fetch<'a>(&'a self, _: &'a Remote) -> BoxFuture<'a, Result<Bytes, FetchError>> {
            Box::pin(async { Ok(Bytes::from_static(b"four")) })
        }
    }

    let mut future = Box::pin(fetch_remote_bounded_with_options(
        [Remote::Url("https://images.example/oversized".into())],
        &Oversized,
        keel_media::FetchOptions::default(),
        FetchLimits {
            max_image_bytes: 3,
            max_total_bytes: 12,
        },
    ));
    assert_eq!(
        future
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop())),
        Poll::Ready(Fetched::new())
    );
}

#[test]
fn bounded_fetch_stops_when_an_image_uses_the_remaining_total_budget() {
    struct ExactBudget;

    impl Fetcher for ExactBudget {
        fn fetch<'a>(&'a self, _: &'a Remote) -> BoxFuture<'a, Result<Bytes, FetchError>> {
            Box::pin(async { Ok(Bytes::from_static(b"full")) })
        }
    }

    let sources = [
        Remote::Url("https://images.example/first".into()),
        Remote::Url("https://images.example/second".into()),
    ];
    let mut future = Box::pin(fetch_remote_bounded_with_options(
        sources,
        &ExactBudget,
        keel_media::FetchOptions::default(),
        FetchLimits {
            max_image_bytes: 4,
            max_total_bytes: 4,
        },
    ));
    assert_eq!(
        future
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
            .map(|fetched| fetched.len()),
        Poll::Ready(1)
    );
}

#[test]
fn bounded_fetch_releases_unused_budget_when_first_image_is_slow() {
    #[derive(Default)]
    struct State {
        completed: Vec<String>,
    }

    struct SlowFirstFetch {
        state: Mutex<State>,
    }

    impl Fetcher for SlowFirstFetch {
        fn fetch<'a>(&'a self, _: &'a Remote) -> BoxFuture<'a, Result<Bytes, FetchError>> {
            Box::pin(async { Err(FetchError) })
        }

        fn fetch_bounded<'a>(
            &'a self,
            source: &'a Remote,
            _max_bytes: usize,
        ) -> BoxFuture<'a, Result<Bytes, FetchError>> {
            let Remote::Url(url) = source else {
                return Box::pin(async { Err(FetchError) });
            };
            let name = url.rsplit('/').next().unwrap().to_owned();
            let (delay, outcome): (usize, Result<usize, FetchError>) = match name.as_str() {
                "slow0" => (8, Ok(1)),
                "fast1" => (1, Ok(1)),
                "fail2" => (1, Err(FetchError)),
                "fast3" => (1, Ok(2)),
                _ => return Box::pin(async { Err(FetchError) }),
            };
            Box::pin(async move {
                let mut polls = 0;
                poll_fn(|cx| {
                    if polls >= delay {
                        self.state.lock().unwrap().completed.push(name.clone());
                        Poll::Ready(())
                    } else {
                        polls += 1;
                        cx.waker().wake_by_ref();
                        Poll::Pending
                    }
                })
                .await;
                outcome.map(|size| Bytes::from(vec![b'x'; size]))
            })
        }
    }

    let fetcher = SlowFirstFetch {
        state: Mutex::new(State::default()),
    };
    let sources = [
        Remote::Url("https://images.example/slow0".into()),
        Remote::Url("https://images.example/fast1".into()),
        Remote::Url("https://images.example/fail2".into()),
        Remote::Url("https://images.example/fast3".into()),
    ];
    let options = keel_media::FetchOptions {
        max_images: 4,
        max_concurrency: 2,
        ..keel_media::FetchOptions::default()
    };
    // Completing fast1 releases exactly enough capacity for another full reservation.
    let limits = FetchLimits {
        max_image_bytes: 6,
        max_total_bytes: 13,
    };
    let mut future = Box::pin(fetch_remote_bounded_with_options(
        sources, &fetcher, options, limits,
    ));
    let mut context = Context::from_waker(Waker::noop());
    let mut fetched = None;
    for _ in 0..32 {
        if let Poll::Ready(result) = future.as_mut().poll(&mut context) {
            fetched = Some(result);
            break;
        }
    }
    let fetched = fetched.expect("bounded fetch should complete");
    assert_eq!(fetched.len(), 3);
    assert_eq!(fetched.values().map(Bytes::len).sum::<usize>(), 4);

    let completed = &fetcher.state.lock().unwrap().completed;
    let slow0_pos = completed.iter().position(|n| n == "slow0").unwrap();
    let fast1_pos = completed.iter().position(|n| n == "fast1").unwrap();
    let fail2_pos = completed.iter().position(|n| n == "fail2").unwrap();
    let fast3_pos = completed.iter().position(|n| n == "fast3").unwrap();
    assert!(
        fast1_pos < slow0_pos && fail2_pos < slow0_pos && fast3_pos < slow0_pos,
        "subsequent images must complete while slow image 0 is still in flight; order={completed:?}"
    );
}

#[test]
fn pixel_preparation_checks_stashed_geometry_against_compressed_bytes() {
    for data in [jpeg(), png(2, 3)] {
        let mut item = resolve(
            Source::Inline(&inline(&data)),
            Detail::Auto,
            &Fetched::new(),
            &Preserve,
            &Limits::default(),
        )
        .unwrap();
        item.size.0 += 1;
        assert_eq!(
            prepare_rgb8(&item).unwrap_err().diagnostic,
            Diagnostic::InvalidImageData
        );
        item.size = (u32::MAX, u32::MAX);
        assert_eq!(
            prepare_rgb8(&item).unwrap_err().diagnostic,
            Diagnostic::InvalidImageData
        );
    }
}

#[test]
fn preflight_counts_inline_and_duplicate_remote_images_before_fetching() {
    let request = convert(
        Surface::Chat,
        br#"{"messages":[{"role":"user","content":[
        {"type":"image_url","image_url":"data:image/png;base64,YQ=="},
        {"type":"image_url","image_url":"https://images.example/a"},
        {"type":"image_url","image_url":"https://images.example/a"}
    ]}]}"#,
        &[],
    )
    .unwrap()
    .request;
    let error = keel_media::collect_remote_sources_bounded(&request, 2).unwrap_err();
    assert_eq!(error.diagnostic, Diagnostic::TooManyImages);
    assert_eq!(
        error.position,
        Some(MediaPosition {
            message: 0,
            part: 2
        })
    );
    assert_eq!(
        keel_media::collect_remote_sources_bounded(&request, 3)
            .unwrap()
            .len(),
        2
    );
}
