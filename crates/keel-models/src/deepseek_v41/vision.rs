//! Bundled model vision planning for the keel frontend.

use std::{fs::File, io::BufReader, path::Path};

use keel_media::{Detail, Fit, Planner, Transform, VisionPlan, thumbnail_size};
use serde::Deserialize;

#[derive(Debug, Clone, Copy, Deserialize)]
pub struct VisionConfig {
    pub patch_size: u32,
    pub downsample_ratio: u32,
    pub max_image_tokens: u32,
    pub min_pixels: u64,
    pub max_wh_ratio: Option<f64>,
}

#[derive(Debug, thiserror::Error)]
pub enum VisionConfigError {
    #[error("cannot open checkpoint config: {0}")]
    Io(#[from] std::io::Error),
    #[error("cannot read checkpoint vision_config: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid vision_config: {0}")]
    Invalid(&'static str),
}

#[derive(Debug, Clone, Copy)]
pub struct DeepseekV41Planner {
    config: VisionConfig,
}

impl DeepseekV41Planner {
    pub fn new(config: VisionConfig) -> Result<Self, VisionConfigError> {
        use VisionConfigError::Invalid;

        if config.patch_size == 0 || config.downsample_ratio == 0 {
            return Err(Invalid("patch_size and downsample_ratio must be positive"));
        }
        if config.max_image_tokens < 4 {
            return Err(Invalid("max_image_tokens must fit at least one image cell"));
        }
        if let Some(ratio) = config.max_wh_ratio
            && (!ratio.is_finite() || ratio < 1.0)
        {
            return Err(Invalid("max_wh_ratio must be finite and at least 1"));
        }
        if config
            .patch_size
            .checked_mul(config.downsample_ratio)
            .and_then(|cell| cell.checked_mul(config.max_image_tokens - 3))
            .is_none()
        {
            return Err(Invalid("maximum planned edge exceeds u32"));
        }

        Ok(Self { config })
    }

    pub fn from_checkpoint(path: impl AsRef<Path>) -> Result<Self, VisionConfigError> {
        #[derive(Deserialize)]
        struct Checkpoint {
            vision_config: VisionConfig,
        }
        let file = File::open(path.as_ref().join("config.json"))?;
        let checkpoint: Checkpoint = serde_json::from_reader(BufReader::new(file))?;
        Self::new(checkpoint.vision_config)
    }

    fn grid(&self, (width, height): (u64, u64)) -> (u64, u64) {
        let patch = u64::from(self.config.patch_size);
        let downsample = u64::from(self.config.downsample_ratio);
        (
            (height / patch).div_ceil(downsample),
            (width / patch).div_ceil(downsample),
        )
    }

    fn solve_resize_ratio(&self, width: f64, height: f64) -> (u64, u64) {
        let ratio = height / width;
        let budget = self.config.max_image_tokens - 2;
        let max_w = (f64::from(budget) / ratio + 0.25).sqrt() - 0.5;
        let max_h = max_w * ratio;
        let cell = u64::from(self.config.patch_size * self.config.downsample_ratio);
        if max_w < 1.0 {
            return (cell, u64::from(budget / 2) * cell);
        }
        if max_h < 1.0 {
            return (u64::from(budget - 1) * cell, cell);
        }
        let beta = (max_w.floor() * cell as f64 / width).min(max_h.floor() * cell as f64 / height);
        let patch = f64::from(self.config.patch_size);
        let best = |edge: f64| ((edge * beta / patch).floor() * patch) as u64;
        (best(width), best(height))
    }
}

impl Planner for DeepseekV41Planner {
    fn plan(&self, size: (u32, u32), detail: Detail) -> VisionPlan {
        let pre_max_side = (detail == Detail::Low).then_some(512);
        let (width, height) = pre_max_side.map_or(size, |side| thumbnail_size(size, side));
        let (mut width, mut height) = (f64::from(width.max(1)), f64::from(height.max(1)));

        let clamped_width = self.config.max_wh_ratio.map(|ratio| height * ratio);
        let fit = match clamped_width {
            Some(edge) if width >= edge => Fit::Stretch,
            _ => Fit::Pad { rgb: [127; 3] },
        };
        if let Some(edge) = clamped_width {
            width = width.min(edge);
        }
        let pixels = width * height;
        if pixels < self.config.min_pixels as f64 {
            let ratio = (self.config.min_pixels as f64 / pixels).powf(0.5);
            width = (width * ratio).trunc();
            height = (height * ratio).trunc();
        }
        let patch = f64::from(self.config.patch_size);
        let rounded = |edge: f64| ((edge / patch).ceil() * patch) as u64;
        let mut target = (rounded(width), rounded(height));
        let mut grid = self.grid(target);
        if tokens(grid) > u64::from(self.config.max_image_tokens) {
            target = self.solve_resize_ratio(width, height);
            grid = self.grid(target);
        }

        VisionPlan {
            tokens: tokens(grid) as u32,
            grid: (grid.0 as u32, grid.1 as u32),
            transform: Transform {
                pre_max_side,
                target: (target.0 as u32, target.1 as u32),
                fit,
            },
        }
    }
}

fn tokens((rows, columns): (u64, u64)) -> u64 {
    rows.saturating_mul(columns + 1).saturating_add(2)
}
