use std::hint::black_box;
use std::thread;
use std::time::Instant;

use bytes::Bytes;
use image::ImageEncoder;
use image::codecs::{png::PngEncoder, webp::WebPEncoder};
use keel_media::{
    Detail, Fit, Format, JpegScaling, MediaId, MediaItem, Transform, VisionPlan, prepare_rgb8,
    prepare_rgb8_with_jpeg_scaling,
};

fn fixture(size: (u32, u32), format: Format) -> MediaItem {
    let (width, height) = size;
    let mut pixels = Vec::with_capacity(width as usize * height as usize * 3);
    let mut random = 42u32;
    for y in 0..height {
        for x in 0..width {
            random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            pixels.extend([
                (x / 5 + y / 3 + (random >> 29)) as u8,
                (x / 7 + y / 5 + (random >> 28)) as u8,
                (x / 11 + y / 7 + (random >> 27)) as u8,
            ]);
        }
    }
    let mut data = Vec::new();
    let color = image::ExtendedColorType::Rgb8;
    match format {
        Format::Jpeg => {
            data = turbojpeg::compress(
                turbojpeg::Image {
                    pixels: &pixels,
                    width: width as usize,
                    height: height as usize,
                    pitch: width as usize * 3,
                    format: turbojpeg::PixelFormat::RGB,
                },
                85,
                turbojpeg::Subsamp::Sub2x2,
            )
            .unwrap()
            .to_vec();
        }
        Format::Png => PngEncoder::new(&mut data)
            .write_image(&pixels, width, height, color)
            .unwrap(),
        Format::WebP => WebPEncoder::new_lossless(&mut data)
            .write_image(&pixels, width, height, color)
            .unwrap(),
        _ => unreachable!(),
    }
    MediaItem {
        id: MediaId::new(&data, Detail::Auto),
        bytes: Bytes::from(data),
        format,
        size,
        orientation: 1,
        plan: VisionPlan {
            tokens: 1,
            grid: (1, 1),
            transform: Transform {
                pre_max_side: None,
                target: (256, 256),
                fit: Fit::Stretch,
            },
        },
        position: None,
    }
}

fn megapixels(item: &MediaItem) -> f64 {
    f64::from(item.size.0) * f64::from(item.size.1) / 1e6
}

fn latency(name: &str, item: &MediaItem, scaling: JpegScaling, count: usize) {
    for _ in 0..3 {
        black_box(prepare_rgb8_with_jpeg_scaling(item, scaling).unwrap());
    }
    let mut samples = Vec::with_capacity(count);
    for _ in 0..count {
        let start = Instant::now();
        black_box(prepare_rgb8_with_jpeg_scaling(black_box(item), scaling).unwrap());
        samples.push(start.elapsed().as_secs_f64() * 1e3);
    }
    let stats = keel_bench::Latency::measure("ms", &mut samples);
    println!(
        "decode input={name} scaling={scaling:?} bytes={} {stats} megapixels_per_s={:.1}",
        item.bytes.len(),
        megapixels(item) * 1000.0 / stats.p50
    );
}

fn throughput(items: &[(&str, MediaItem)], threads: usize, rounds: usize) {
    for (_, item) in items {
        black_box(prepare_rgb8(item).unwrap());
    }
    let start = Instant::now();
    thread::scope(|scope| {
        for thread in 0..threads {
            scope.spawn(move || {
                for _ in (thread..rounds).step_by(threads) {
                    for (_, item) in items {
                        black_box(prepare_rgb8(black_box(item)).unwrap());
                    }
                }
            });
        }
    });
    let seconds = start.elapsed().as_secs_f64();
    let count = items.len() * rounds;
    let pixels = items.iter().map(|(_, item)| megapixels(item)).sum::<f64>() * rounds as f64;
    println!(
        "throughput threads={threads} jobs={count} elapsed_s={seconds:.3} images_per_s={:.1} megapixels_per_s={:.1}",
        count as f64 / seconds,
        pixels / seconds
    );
}

/// RGB decoding, JPEG scaling and concurrent image preparation.
#[derive(clap::Parser)]
struct Args {
    /// Timed decodes per input and rounds per throughput run.
    #[arg(long, default_value_t = 64, value_parser = keel_bench::count)]
    samples: usize,
    #[arg(long, value_delimiter = ',', default_value = "1,8,16", value_parser = keel_bench::count)]
    threads: Vec<usize>,
}

fn main() {
    let Args {
        samples: count,
        threads,
    } = keel_bench::parse(env!("CARGO_CRATE_NAME"));
    let items = [
        ("JPEG-1MP", fixture((1024, 1024), Format::Jpeg)),
        ("JPEG-12M", fixture((4000, 3000), Format::Jpeg)),
        ("PNG", fixture((1024, 1024), Format::Png)),
        ("WebP", fixture((1024, 1024), Format::WebP)),
    ];
    for (name, item) in &items {
        latency(name, item, JpegScaling::Dct, count);
        if item.format == Format::Jpeg {
            latency(name, item, JpegScaling::FullSize, count);
        }
    }
    for threads in threads {
        throughput(&items, threads, count);
    }
}
