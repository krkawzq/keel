use std::path::Path;

use keel_media::{Detail, Fit, Planner, Transform, VisionPlan, thumbnail_size};
use keel_models::deepseek_v41::{DeepseekV41Planner, VisionConfig};

fn checkpoint_planner() -> DeepseekV41Planner {
    let checkpoint = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/checkpoint");
    DeepseekV41Planner::from_checkpoint(checkpoint).unwrap()
}

#[test]
fn planner_matches_python_and_pillow() {
    let base = VisionConfig {
        patch_size: 14,
        downsample_ratio: 3,
        max_image_tokens: 1024,
        min_pixels: 295_936,
        max_wh_ratio: None,
    };
    let planners = [
        checkpoint_planner(),
        DeepseekV41Planner::new(VisionConfig {
            max_wh_ratio: Some(1.5),
            ..base
        })
        .unwrap(),
        DeepseekV41Planner::new(VisionConfig {
            max_wh_ratio: Some(7.25),
            ..base
        })
        .unwrap(),
        DeepseekV41Planner::new(VisionConfig {
            patch_size: 16,
            downsample_ratio: 2,
            max_image_tokens: 63,
            min_pixels: 1024,
            max_wh_ratio: None,
        })
        .unwrap(),
    ];
    for line in include_str!("fixtures/vision.tsv").lines().skip(1) {
        let columns: Vec<u32> = line
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        let [
            config,
            width,
            height,
            low,
            pre_w,
            pre_h,
            rows,
            cols,
            target_w,
            target_h,
            tokens,
            stretch,
        ] = columns[..]
        else {
            panic!("malformed oracle row {line}");
        };
        let size = (width, height);
        let (detail, pre_max_side) = if low == 1 {
            assert_eq!(thumbnail_size(size, 512), (pre_w, pre_h), "{line}");
            (Detail::Low, Some(512))
        } else {
            (Detail::Auto, None)
        };
        let fit = if stretch == 1 {
            Fit::Stretch
        } else {
            Fit::Pad { rgb: [127; 3] }
        };
        assert_eq!(
            planners[config as usize].plan(size, detail),
            VisionPlan {
                tokens,
                grid: (rows, cols),
                transform: Transform {
                    pre_max_side,
                    target: (target_w, target_h),
                    fit
                },
            },
            "{line}",
        );
    }
}
