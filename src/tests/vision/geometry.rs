use super::*;
use image::{ImageBuffer, Rgb};

#[test]
fn crops_wide_image_centered_on_focus() {
    let region = VisualRegion {
        image_size: (2000, 1000),
        bounds: Some(BackgroundRect {
            x: 1500,
            y: 200,
            width: 400,
            height: 400,
        }),
        detected: true,
        has_crop: false,
        debug_overlay_png: None,
        debug_status: String::new(),
    };
    let crop = crop_for_viewport(
        (2000, 1000),
        &region,
        ViewportSize {
            width: 1000,
            height: 1000,
        },
    );
    assert_eq!(
        crop,
        BackgroundRect {
            x: 1000,
            y: 0,
            width: 1000,
            height: 1000,
        }
    );
}

#[test]
fn saliency_detects_high_contrast_subject_and_renders_overlay() {
    let temp = tempfile::tempdir().unwrap();
    let file = temp.path().join("subject.png");
    let mut img = ImageBuffer::from_pixel(200, 100, Rgb([20u8, 20, 20]));
    for y in 20..80 {
        for x in 140..190 {
            let color = if (x + y) % 2 == 0 {
                Rgb([250, 40, 40])
            } else {
                Rgb([255, 230, 80])
            };
            img.put_pixel(x, y, color);
        }
    }
    img.save(&file).unwrap();

    let region = detect_saliency_fallback(
        &file,
        (200, 100),
        ViewportSize {
            width: 100,
            height: 100,
        },
        true,
    );
    assert!(region.detected);
    let bounds = region.bounds.expect("应产出焦点区域");
    let center_x = bounds.x + bounds.width / 2;
    assert!(
        center_x > 120,
        "焦点应偏向右侧高对比度目标，实际中心 {center_x}"
    );
    assert!(region.debug_overlay_png.is_some());
}
