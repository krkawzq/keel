pub use crate::custom::qos::ServiceConfig;

pub fn vision_patches(input: keel_qos::cost::MediaWork<'_>) -> u64 {
    // deepseek_v41 ViT applies a 14x14 projection before the aligner downsamples.
    input.blobs.iter().fold(0u64, |sum, blob| {
        sum.saturating_add(
            u64::from(blob.target_width.div_ceil(14)) * u64::from(blob.target_height.div_ceil(14)),
        )
    })
}
