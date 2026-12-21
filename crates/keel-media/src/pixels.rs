use std::io::Cursor;

use bytes::Bytes;
use fast_image_resize::images::Image;
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use image::metadata::Orientation;
use image::{DynamicImage, ImageReader, RgbImage};
use turbojpeg::{Colorspace, Decompressor, PixelFormat, ScalingFactor};

use crate::{Diagnostic, Fit, Format, MediaError, MediaId, MediaItem, thumbnail_size};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JpegScaling {
    Dct,
    FullSize,
}

#[derive(Debug, Clone)]
pub struct Rgb8 {
    pub id: MediaId,
    pub size: (u32, u32),
    pub pixels: Bytes,
}

/// Admission estimate for RGB8 preparation, including the final raster.
/// Allow for 16-bit RGBA, orientation, convolution scratch and coefficient
/// tables. Codec internals and allocator overhead are not an RSS guarantee.
pub fn rgb8_working_bytes(item: &MediaItem) -> Result<usize, MediaError> {
    let invalid = MediaError {
        diagnostic: Diagnostic::InvalidImageData,
        position: item.position,
    };
    let src = item.size;
    let transform = item.plan.transform;
    let dst = transform.target;
    let pre = transform
        .pre_max_side
        .map_or(src, |side| thumbnail_size(src, side));
    for size in [src, pre, dst] {
        rgb_len(size).ok_or(invalid)?;
    }
    let area = |(w, h): (u32, u32)| u128::from(w) * u128::from(h);
    let scratch = |(w, h), (x, y)| area((w, y)).max(area((x, h)));
    let intermediate = scratch(src, pre).max(scratch(pre, dst));
    let axes = u128::from(src.0.max(dst.0)) + u128::from(src.1.max(dst.1));
    let bytes = 32 * 1024 * 1024 + 16 * area(src) + 6 * area(dst) + 3 * intermediate + 96 * axes;
    usize::try_from(bytes).map_err(|_| invalid)
}

/// Synchronously prepare a single image, using reduced JPEG decoding when possible.
pub fn prepare_rgb8(item: &MediaItem) -> Result<Rgb8, MediaError> {
    prepare_rgb8_with_jpeg_scaling(item, JpegScaling::Dct)
}

/// Prepare an image with an explicit JPEG decoder scaling mode.
pub fn prepare_rgb8_with_jpeg_scaling(
    item: &MediaItem,
    jpeg_scaling: JpegScaling,
) -> Result<Rgb8, MediaError> {
    prepare(item, jpeg_scaling).ok_or(MediaError {
        diagnostic: Diagnostic::InvalidImageData,
        position: item.position,
    })
}

fn prepare(item: &MediaItem, jpeg_scaling: JpegScaling) -> Option<Rgb8> {
    let transform = item.plan.transform;
    let target = transform.target;
    let orientation = Orientation::from_exif(item.orientation)?;
    rgb_len(target)?;
    rgb_len(item.size)?;
    let pre_size = match transform.pre_max_side {
        Some(side) if side != 0 => thumbnail_size(item.size, side),
        None => item.size,
        Some(_) => return None,
    };
    let fit_size = match transform.fit {
        Fit::Stretch => target,
        Fit::Pad { .. } => contain(pre_size, target),
    };

    let mut decoded = match item.format {
        Format::Jpeg => {
            let needed = if pre_size == item.size {
                fit_size
            } else {
                pre_size
            };
            decode_jpeg(item, needed, jpeg_scaling)?
        }
        format => {
            let format = match format {
                Format::Png => image::ImageFormat::Png,
                Format::Gif => image::ImageFormat::Gif,
                Format::WebP => image::ImageFormat::WebP,
                Format::Bmp => image::ImageFormat::Bmp,
                Format::Jpeg => unreachable!(),
            };
            let mut reader = ImageReader::with_format(Cursor::new(&item.bytes), format);
            let mut limits = image::Limits::default();
            let raw_size = raw_dimensions(item.size, item.orientation);
            limits.max_image_width = Some(raw_size.0);
            limits.max_image_height = Some(raw_size.1);
            // Allow a 16-bit RGBA raster and decoder scratch without unbounded metadata inflation.
            limits.max_alloc = Some(
                (u64::from(raw_size.0) * u64::from(raw_size.1))
                    .checked_mul(12)?
                    .checked_add(32 * 1024 * 1024)?,
            );
            reader.limits(limits);
            let decoded = reader.decode().ok()?;
            if (decoded.width(), decoded.height()) != raw_size {
                return None;
            }
            decoded
        }
    };
    decoded.apply_orientation(orientation);

    let image = composite_white(decoded);
    let mut resizer = Resizer::new();
    let mut image = Image::from_vec_u8(
        image.width(),
        image.height(),
        image.into_raw(),
        PixelType::U8x3,
    )
    .ok()?;
    if pre_size != item.size {
        image = resize(image, pre_size, FilterType::Lanczos3, &mut resizer)?;
    }
    let image = resize(image, fit_size, FilterType::CatmullRom, &mut resizer)?;

    let pixels = match transform.fit {
        Fit::Pad { rgb } if fit_size != target => pad(image, target, rgb)?,
        _ => image.into_vec(),
    };
    Some(Rgb8 {
        id: item.id,
        size: target,
        pixels: pixels.into(),
    })
}

fn raw_dimensions(size: (u32, u32), orientation: u8) -> (u32, u32) {
    if (5..=8).contains(&orientation) {
        (size.1, size.0)
    } else {
        size
    }
}

fn decode_jpeg(item: &MediaItem, needed: (u32, u32), scaling: JpegScaling) -> Option<DynamicImage> {
    let mut decoder = Decompressor::new().ok()?;
    let header = decoder.read_header(&item.bytes).ok()?;
    let raw = raw_dimensions(item.size, item.orientation);
    if (header.width, header.height) != (raw.0 as usize, raw.1 as usize) {
        return None;
    }
    if scaling == JpegScaling::Dct && !header.is_lossless {
        let needed = raw_dimensions(needed, item.orientation);
        for factor in [
            ScalingFactor::ONE_EIGHTH,
            ScalingFactor::ONE_QUARTER,
            ScalingFactor::ONE_HALF,
        ] {
            if factor.scale(header.width) >= needed.0 as usize
                && factor.scale(header.height) >= needed.1 as usize
            {
                decoder.set_scaling_factor(factor).ok()?;
                break;
            }
        }
    }

    let width = decoder.scaling_factor().scale(header.width);
    let height = decoder.scaling_factor().scale(header.height);
    let cmyk = matches!(header.colorspace, Colorspace::CMYK | Colorspace::YCCK);
    let format = if cmyk {
        PixelFormat::CMYK
    } else {
        PixelFormat::RGB
    };
    let pitch = width.checked_mul(format.size())?;
    let mut pixels = vec![0; pitch.checked_mul(height)?];
    decoder
        .decompress(
            &item.bytes,
            turbojpeg::Image {
                pixels: pixels.as_mut_slice(),
                width,
                pitch,
                height,
                format,
            },
        )
        .ok()?;

    if cmyk {
        compact_four_channels(&mut pixels, |[c, m, y, k]| {
            [c, m, y].map(|value| div_255(u16::from(value) * u16::from(k)))
        });
    }
    RgbImage::from_raw(width as u32, height as u32, pixels).map(DynamicImage::ImageRgb8)
}

fn composite_white(image: DynamicImage) -> RgbImage {
    if !image.has_alpha() {
        return image.into_rgb8();
    }
    let rgba = image.into_rgba8();
    let (width, height) = rgba.dimensions();
    let mut pixels = rgba.into_raw();
    compact_four_channels(&mut pixels, |[r, g, b, a]| {
        [r, g, b].map(|value| 255 - div_255(u16::from(255 - value) * u16::from(a)))
    });
    RgbImage::from_raw(width, height, pixels).unwrap()
}

fn compact_four_channels(pixels: &mut Vec<u8>, convert: impl Fn([u8; 4]) -> [u8; 3]) {
    let count = pixels.len() / 4;
    for i in 0..count {
        let pixel = pixels[i * 4..][..4].try_into().unwrap();
        pixels[i * 3..][..3].copy_from_slice(&convert(pixel));
    }
    pixels.truncate(count * 3);
}

fn div_255(value: u16) -> u8 {
    ((value + 127) / 255) as u8
}

fn rgb_len((width, height): (u32, u32)) -> Option<usize> {
    if width == 0 || height == 0 {
        return None;
    }
    (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(3)
        .filter(|&len| len <= isize::MAX as usize)
}

fn contain((width, height): (u32, u32), (target_w, target_h): (u32, u32)) -> (u32, u32) {
    let ratio = f64::from(width) / f64::from(height);
    let target_ratio = f64::from(target_w) / f64::from(target_h);
    if ratio > target_ratio {
        let height = (f64::from(height) / f64::from(width) * f64::from(target_w)).round_ties_even();
        (target_w, (height as u32).max(1))
    } else if ratio < target_ratio {
        let width = (ratio * f64::from(target_h)).round_ties_even();
        ((width as u32).max(1), target_h)
    } else {
        (target_w, target_h)
    }
}

fn resize(
    image: Image<'static>,
    size: (u32, u32),
    filter: FilterType,
    resizer: &mut Resizer,
) -> Option<Image<'static>> {
    if (image.width(), image.height()) == size {
        return Some(image);
    }
    rgb_len(size)?;
    let mut out = Image::new(size.0, size.1, PixelType::U8x3);
    let options = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(filter));
    resizer.resize(&image, &mut out, &options).ok()?;
    Some(out)
}

fn pad(image: Image<'_>, target: (u32, u32), rgb: [u8; 3]) -> Option<Vec<u8>> {
    let width = image.width();
    let height = image.height();
    let x = (f64::from(target.0.checked_sub(width)?) * 0.5).round_ties_even() as usize;
    let y = (f64::from(target.1.checked_sub(height)?) * 0.5).round_ties_even() as usize;
    let pitch = target.0 as usize * 3;
    let row_width = width as usize * 3;
    let mut out = vec![0; rgb_len(target)?];
    for row in out.chunks_exact_mut(pitch).take(y) {
        fill_rgb(row, rgb);
    }
    for (output, input) in out[y * pitch..]
        .chunks_exact_mut(pitch)
        .zip(image.buffer().chunks_exact(row_width))
    {
        let (left, remaining) = output.split_at_mut(x * 3);
        let (center, right) = remaining.split_at_mut(row_width);
        fill_rgb(left, rgb);
        center.copy_from_slice(input);
        fill_rgb(right, rgb);
    }
    for row in out[(y + height as usize) * pitch..].chunks_exact_mut(pitch) {
        fill_rgb(row, rgb);
    }
    Some(out)
}

fn fill_rgb(bytes: &mut [u8], rgb: [u8; 3]) {
    for pixel in bytes.chunks_exact_mut(3) {
        pixel.copy_from_slice(&rgb);
    }
}
