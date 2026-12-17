//! 视口裁剪几何计算、显著性回退检测与调试线框渲染。

use std::io::Cursor;
use std::path::Path;

use image::imageops::FilterType;
use image::{ImageFormat, Rgba, RgbaImage};
use smart_background_protocol::{BackgroundRect, ViewportSize};
use tracing::warn;

use crate::gallery::load_oriented_rgb;

/// 视觉区域检测结果（与 Stage 2 ONNX 引擎共用同一结构）。
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct VisualRegion {
    pub image_size: (u32, u32),
    pub bounds: Option<BackgroundRect>,
    pub detected: bool,
    pub has_crop: bool,
    #[serde(skip)]
    pub debug_overlay_png: Option<Vec<u8>>,
    pub debug_status: String,
}

impl VisualRegion {
    pub fn empty(image_size: (u32, u32), status: impl Into<String>) -> Self {
        Self {
            image_size,
            bounds: None,
            detected: false,
            has_crop: false,
            debug_overlay_png: None,
            debug_status: status.into(),
        }
    }
}

pub fn intersect_rect(a: BackgroundRect, b: BackgroundRect) -> BackgroundRect {
    let left = a.x.max(b.x);
    let top = a.y.max(b.y);
    let right = (a.x + a.width).min(b.x + b.width);
    let bottom = (a.y + a.height).min(b.y + b.height);
    BackgroundRect {
        x: left,
        y: top,
        width: (right - left).max(0),
        height: (bottom - top).max(0),
    }
}

/// 按视口比例从源图计算裁剪矩形：已有精准裁剪框时直接使用，否则以检测焦点（或图心）为中心取最大同比例框。
pub fn crop_for_viewport(
    image_size: (u32, u32),
    region: &VisualRegion,
    viewport: ViewportSize,
) -> BackgroundRect {
    let (img_w, img_h) = (image_size.0 as i32, image_size.1 as i32);
    let viewport = viewport.normalized();
    if img_w <= 0 || img_h <= 0 {
        return BackgroundRect {
            x: 0,
            y: 0,
            width: 0,
            height: 0,
        };
    }

    let image_rect = BackgroundRect {
        x: 0,
        y: 0,
        width: img_w,
        height: img_h,
    };
    if region.has_crop
        && let Some(bounds) = region.bounds
        && !bounds.is_empty()
    {
        return intersect_rect(bounds, image_rect);
    }

    let viewport_ratio = viewport.width as f64 / viewport.height as f64;
    let image_ratio = img_w as f64 / img_h as f64;
    let (crop_w, crop_h) = if image_ratio > viewport_ratio {
        (
            ((img_h as f64) * viewport_ratio).round().max(1.0) as i32,
            img_h,
        )
    } else {
        (
            img_w,
            ((img_w as f64) / viewport_ratio).round().max(1.0) as i32,
        )
    };
    let crop_w = crop_w.min(img_w);
    let crop_h = crop_h.min(img_h);

    let (focus_x, focus_y) = match (region.detected, region.bounds) {
        (true, Some(bounds)) => (bounds.x + bounds.width / 2, bounds.y + bounds.height / 2),
        _ => (img_w / 2, img_h / 2),
    };

    let left = (focus_x - crop_w / 2).clamp(0, (img_w - crop_w).max(0));
    let top = (focus_y - crop_h / 2).clamp(0, (img_h - crop_h).max(0));
    BackgroundRect {
        x: left,
        y: top,
        width: crop_w,
        height: crop_h,
    }
}

/// 显著性回退检测：缩放到约 128×128，按「局部亮度对比度 ＋ HSV 饱和度」求质心，取 58% 焦点区域。
pub fn detect_saliency_fallback(
    path: &Path,
    expected_size: (u32, u32),
    viewport: ViewportSize,
    include_debug: bool,
) -> VisualRegion {
    let rgb = match load_oriented_rgb(path) {
        Ok(image) => image,
        Err(error) => {
            warn!("显著性回退检测读取图片失败：{}：{error:#}", path.display());
            return VisualRegion::empty(expected_size, "图片解码失败，已回退图心裁剪");
        }
    };

    detect_saliency_rgb(&rgb, viewport, include_debug)
}

pub(super) fn detect_saliency_rgb(
    rgb: &image::RgbImage,
    viewport: ViewportSize,
    include_debug: bool,
) -> VisualRegion {
    let image_size = (rgb.width(), rgb.height());
    if image_size.0 == 0 || image_size.1 == 0 {
        return VisualRegion::empty(image_size, "无效图片尺寸");
    }

    let scale = (128.0 / image_size.0 as f64).min(128.0 / image_size.1 as f64);
    let sample_w = ((image_size.0 as f64) * scale).round().max(1.0) as u32;
    let sample_h = ((image_size.1 as f64) * scale).round().max(1.0) as u32;
    let sample = image::imageops::resize(rgb, sample_w, sample_h, FilterType::Triangle);

    let mut total_weight = 0.0_f64;
    let mut min_weight = 0.0_f64;
    let mut max_weight = 0.0_f64;
    let mut weighted_x = 0.0_f64;
    let mut weighted_y = 0.0_f64;

    if sample_w >= 3 && sample_h >= 3 {
        for y in 1..(sample_h - 1) {
            for x in 1..(sample_w - 1) {
                let current = sample.get_pixel(x, y).0;
                let left = sample.get_pixel(x - 1, y).0;
                let right = sample.get_pixel(x + 1, y).0;
                let top = sample.get_pixel(x, y - 1).0;
                let bottom = sample.get_pixel(x, y + 1).0;

                let luma =
                    |p: [u8; 3]| 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64;
                let luminance = luma(current);
                let neighbour_avg = (luma(left) + luma(right) + luma(top) + luma(bottom)) / 4.0;
                let contrast = (luminance - neighbour_avg).abs();

                let c_max = current[0].max(current[1]).max(current[2]) as f64;
                let c_min = current[0].min(current[1]).min(current[2]) as f64;
                let saturation = if c_max == 0.0 {
                    0.0
                } else {
                    (c_max - c_min) / c_max
                };
                let weight = contrast + saturation * 24.0;

                min_weight = min_weight.min(weight);
                max_weight = max_weight.max(weight);
                total_weight += weight;
                weighted_x += x as f64 * weight;
                weighted_y += y as f64 * weight;
            }
        }
    }

    let mut region = if total_weight <= 0.0 || max_weight - min_weight < 2.0 {
        VisualRegion {
            image_size,
            bounds: Some(BackgroundRect {
                x: 0,
                y: 0,
                width: image_size.0 as i32,
                height: image_size.1 as i32,
            }),
            detected: false,
            has_crop: false,
            debug_overlay_png: None,
            debug_status: "显著性分布平缓，使用图心裁剪".to_string(),
        }
    } else {
        let center_x = weighted_x / total_weight;
        let center_y = weighted_y / total_weight;
        let region_w = ((sample_w as f64) * 0.58).floor().max(1.0) as i32;
        let region_h = ((sample_h as f64) * 0.58).floor().max(1.0) as i32;
        let sample_rect = BackgroundRect {
            x: (center_x - region_w as f64 / 2.0).floor() as i32,
            y: (center_y - region_h as f64 / 2.0).floor() as i32,
            width: region_w,
            height: region_h,
        };
        let clamped = intersect_rect(
            sample_rect,
            BackgroundRect {
                x: 0,
                y: 0,
                width: sample_w as i32,
                height: sample_h as i32,
            },
        );
        if clamped.is_empty() {
            VisualRegion::empty(image_size, "显著性区域为空，回退图心裁剪")
        } else {
            let scale_x = image_size.0 as f64 / sample_w as f64;
            let scale_y = image_size.1 as f64 / sample_h as f64;
            VisualRegion {
                image_size,
                bounds: Some(BackgroundRect {
                    x: (clamped.x as f64 * scale_x).floor() as i32,
                    y: (clamped.y as f64 * scale_y).floor() as i32,
                    width: (clamped.width as f64 * scale_x).floor().max(1.0) as i32,
                    height: (clamped.height as f64 * scale_y).floor().max(1.0) as i32,
                }),
                detected: true,
                has_crop: false,
                debug_overlay_png: None,
                debug_status: "显著性回退检测完成".to_string(),
            }
        }
    };

    if include_debug {
        let crop = crop_for_viewport(image_size, &region, viewport);
        region.debug_overlay_png = render_debug_overlay_png(image_size, region.bounds, crop);
    }
    region
}

/// 绘制透明底调试线框 PNG（黄色为视口裁剪框，红色为焦点区域框）。
pub fn render_debug_overlay_png(
    image_size: (u32, u32),
    focus_bounds: Option<BackgroundRect>,
    crop: BackgroundRect,
) -> Option<Vec<u8>> {
    let (width, height) = image_size;
    if width == 0 || height == 0 {
        return None;
    }
    let mut canvas = RgbaImage::from_pixel(width, height, Rgba([0, 0, 0, 0]));
    let stroke = ((width.max(height) as f32) * 0.003).round().clamp(2.0, 8.0) as i32;
    if let Some(bounds) = focus_bounds {
        draw_rect_outline(&mut canvas, bounds, stroke, Rgba([255, 80, 80, 230]));
    }
    draw_rect_outline(&mut canvas, crop, stroke + 1, Rgba([255, 220, 70, 240]));

    let mut buffer = Cursor::new(Vec::new());
    canvas.write_to(&mut buffer, ImageFormat::Png).ok()?;
    Some(buffer.into_inner())
}

fn draw_rect_outline(
    canvas: &mut RgbaImage,
    rect: BackgroundRect,
    thickness: i32,
    color: Rgba<u8>,
) {
    if rect.is_empty() {
        return;
    }
    let max_x = canvas.width() as i32 - 1;
    let max_y = canvas.height() as i32 - 1;
    let x0 = rect.x.clamp(0, max_x);
    let y0 = rect.y.clamp(0, max_y);
    let x1 = (rect.x + rect.width - 1).clamp(0, max_x);
    let y1 = (rect.y + rect.height - 1).clamp(0, max_y);

    for t in 0..thickness.max(1) {
        let top = (y0 + t).min(y1);
        let bottom = (y1 - t).max(y0);
        for x in x0..=x1 {
            canvas.put_pixel(x as u32, top as u32, color);
            canvas.put_pixel(x as u32, bottom as u32, color);
        }
        let left = (x0 + t).min(x1);
        let right = (x1 - t).max(x0);
        for y in y0..=y1 {
            canvas.put_pixel(left as u32, y as u32, color);
            canvas.put_pixel(right as u32, y as u32, color);
        }
    }
}

#[cfg(test)]
mod tests {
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
}
