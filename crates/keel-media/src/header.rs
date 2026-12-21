use std::io::Cursor;

use image::ImageDecoder;
use image::codecs::{bmp::BmpDecoder, gif::GifDecoder, webp::WebPDecoder};
use image::metadata::Orientation;

use crate::{Diagnostic, Format};

fn format(bytes: &[u8]) -> Option<Format> {
    match bytes {
        [0xff, 0xd8, ..] => Some(Format::Jpeg),
        b if b.starts_with(b"\x89PNG\r\n\x1a\n") => Some(Format::Png),
        b if b.starts_with(b"GIF87a") || b.starts_with(b"GIF89a") => Some(Format::Gif),
        [
            b'R',
            b'I',
            b'F',
            b'F',
            _,
            _,
            _,
            _,
            b'W',
            b'E',
            b'B',
            b'P',
            ..,
        ] => Some(Format::WebP),
        [b'B', b'M', ..] => Some(Format::Bmp),
        _ => None,
    }
}

pub(crate) fn probe(bytes: &[u8], max_pixels: u64) -> Result<(Format, (u32, u32), u8), Diagnostic> {
    use Diagnostic::InvalidImageData as Invalid;

    let format = format(bytes).ok_or(Diagnostic::UnsupportedImageFormat)?;
    let cursor = Cursor::new(bytes);
    let size = match format {
        Format::Jpeg => {
            let header = turbojpeg::read_header(bytes).map_err(|_| Invalid)?;
            (header.width as u32, header.height as u32)
        }
        Format::Png => {
            let mut decoder = png::Decoder::new(cursor);
            let info = decoder.read_header_info().map_err(|_| Invalid)?;
            (info.width, info.height)
        }
        Format::Gif => GifDecoder::new(cursor).map_err(|_| Invalid)?.dimensions(),
        Format::WebP => WebPDecoder::new(cursor).map_err(|_| Invalid)?.dimensions(),
        Format::Bmp => BmpDecoder::new(cursor).map_err(|_| Invalid)?.dimensions(),
    };

    if size.0 == 0 || size.1 == 0 {
        return Err(Invalid);
    }
    if u64::from(size.0) * u64::from(size.1) > max_pixels {
        return Err(Diagnostic::ImagePixelsExceeded);
    }
    let exif = match format {
        Format::Jpeg => jpeg_exif(bytes),
        Format::Png => png_exif(bytes)?,
        Format::WebP => webp_exif(bytes),
        Format::Gif | Format::Bmp => None,
    };
    let orientation = exif
        .map(|exif| exif.strip_prefix(b"Exif\0\0").unwrap_or(exif))
        .and_then(Orientation::from_exif_chunk)
        .map_or(1, Orientation::to_exif);
    Ok((format, size, orientation))
}

fn jpeg_exif(bytes: &[u8]) -> Option<&[u8]> {
    let mut rest = bytes.get(2..)?;
    while let Some(payload) = rest.strip_prefix(&[0xff]) {
        rest = payload;
        while let Some(payload) = rest.strip_prefix(&[0xff]) {
            rest = payload;
        }
        let (&marker, payload) = rest.split_first()?;
        match marker {
            0xda | 0xd9 => break,
            0x01 | 0xd0..=0xd7 => rest = payload,
            _ => {
                let length = usize::from(u16::from_be_bytes(payload.get(..2)?.try_into().ok()?));
                let segment = payload.get(2..length)?;
                if marker == 0xe1
                    && let Some(tiff) = segment.strip_prefix(b"Exif\0\0")
                {
                    return Some(tiff);
                }
                rest = payload.get(length..)?;
            }
        }
    }
    None
}

fn png_exif(bytes: &[u8]) -> Result<Option<&[u8]>, Diagnostic> {
    // Scan chunk framing only. A late eXIf chunk can set the orientation without inflating IDAT.
    let mut rest = &bytes[8..];
    let mut exif = None;
    let mut seen_data = false;
    while let Some(header) = rest.get(..8) {
        let length = u32::from_be_bytes(header[..4].try_into().unwrap()) as usize;
        let kind = &header[4..8];
        if kind == b"IDAT" {
            seen_data = true;
        }
        let end = length.saturating_add(12);
        let Some((chunk, remaining)) = rest.split_at_checked(end) else {
            break;
        };
        if kind == b"eXIf" {
            exif = Some(&chunk[8..end - 4]);
        } else if kind == b"IEND" {
            break;
        }
        rest = remaining;
    }
    if seen_data {
        Ok(exif)
    } else {
        Err(Diagnostic::InvalidImageData)
    }
}

fn webp_exif(bytes: &[u8]) -> Option<&[u8]> {
    let riff_size = u32::from_le_bytes(bytes.get(4..8)?.try_into().ok()?) as usize;
    let end = bytes.len().min(riff_size.saturating_add(8));
    let mut rest = bytes.get(12..end)?;
    while let Some(header) = rest.get(..8) {
        let length = u32::from_le_bytes(header[4..].try_into().ok()?) as usize;
        if &header[..4] == b"EXIF" {
            return rest.get(8..8usize.checked_add(length)?);
        }
        rest = rest.get(8usize.checked_add(length)?.checked_add(length % 2)?..)?;
    }
    None
}
