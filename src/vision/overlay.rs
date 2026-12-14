//! AI 调试线框与人物骨架透明图层绘制（零字体依赖，纯 RGBA 栅格输出 PNG）。

use std::io::Cursor;

use image::{ImageFormat, Rgba, RgbaImage};
use smart_background_protocol::BackgroundRect;

use crate::vision::pose::{DetectedPerson, OrientationClass, SKELETON_EDGES};

const COLOR_CHEST: Rgba<u8> = Rgba([255, 80, 80, 235]);
const COLOR_HIP: Rgba<u8> = Rgba([80, 190, 255, 235]);
const COLOR_FRAME: Rgba<u8> = Rgba([255, 220, 70, 245]);
const COLOR_SKELETON: Rgba<u8> = Rgba([235, 245, 255, 210]);
const COLOR_KP_REAL: Rgba<u8> = Rgba([90, 230, 140, 240]);
const COLOR_KP_VIRTUAL: Rgba<u8> = Rgba([255, 165, 60, 240]);

fn orientation_color(orientation: OrientationClass) -> Rgba<u8> {
    match orientation {
        OrientationClass::Front => Rgba([90, 220, 120, 230]),
        OrientationClass::Back => Rgba([90, 180, 255, 230]),
        OrientationClass::Uncertain => Rgba([255, 190, 80, 230]),
    }
}

/// 将检测出的人物框、骨架连线、胸／髋框与最终裁剪框绘制为全图透明 PNG。
pub fn render_pose_overlay_png(
    image_size: (u32, u32),
    persons: &[DetectedPerson],
    crop: BackgroundRect,
) -> Option<Vec<u8>> {
    let (width, height) = image_size;
    if width == 0 || height == 0 {
        return None;
    }

    let mut canvas = RgbaImage::from_pixel(width, height, Rgba([0, 0, 0, 0]));
    let stroke = ((width.max(height) as f32) * 0.0028)
        .round()
        .clamp(2.0, 8.0) as i32;
    let radius = (stroke + 2).clamp(3, 10);

    for person in persons {
        let box_color = orientation_color(person.orientation);
        draw_rect(&mut canvas, person.person_box, stroke, box_color);

        for (from, to) in SKELETON_EDGES {
            let a = person.keypoints[from];
            let b = person.keypoints[to];
            if a.is_visible() && b.is_visible() {
                draw_thick_line(
                    &mut canvas,
                    a.x.round() as i32,
                    a.y.round() as i32,
                    b.x.round() as i32,
                    b.y.round() as i32,
                    (stroke - 1).max(1),
                    COLOR_SKELETON,
                );
            }
        }

        for kp in person.keypoints {
            if kp.is_visible() {
                let color = if kp.virtual_point {
                    COLOR_KP_VIRTUAL
                } else {
                    COLOR_KP_REAL
                };
                draw_filled_circle(
                    &mut canvas,
                    kp.x.round() as i32,
                    kp.y.round() as i32,
                    radius,
                    color,
                );
            }
        }

        if let Some(chest) = person.regions.chest {
            draw_rect(&mut canvas, chest, stroke, COLOR_CHEST);
        }
        if let Some(hip) = person.regions.hip {
            draw_rect(&mut canvas, hip, stroke, COLOR_HIP);
        }
    }

    draw_rect(&mut canvas, crop, stroke + 1, COLOR_FRAME);

    let mut buffer = Cursor::new(Vec::new());
    canvas.write_to(&mut buffer, ImageFormat::Png).ok()?;
    Some(buffer.into_inner())
}

fn put_pixel_checked(canvas: &mut RgbaImage, x: i32, y: i32, color: Rgba<u8>) {
    if x >= 0 && y >= 0 && (x as u32) < canvas.width() && (y as u32) < canvas.height() {
        canvas.put_pixel(x as u32, y as u32, color);
    }
}

fn draw_rect(canvas: &mut RgbaImage, rect: BackgroundRect, thickness: i32, color: Rgba<u8>) {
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
            put_pixel_checked(canvas, x, top, color);
            put_pixel_checked(canvas, x, bottom, color);
        }
        let left = (x0 + t).min(x1);
        let right = (x1 - t).max(x0);
        for y in y0..=y1 {
            put_pixel_checked(canvas, left, y, color);
            put_pixel_checked(canvas, right, y, color);
        }
    }
}

fn draw_filled_circle(canvas: &mut RgbaImage, cx: i32, cy: i32, radius: i32, color: Rgba<u8>) {
    let r2 = radius * radius;
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            if dx * dx + dy * dy <= r2 {
                put_pixel_checked(canvas, cx + dx, cy + dy, color);
            }
        }
    }
}

fn draw_thick_line(
    canvas: &mut RgbaImage,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    thickness: i32,
    color: Rgba<u8>,
) {
    let dx = (x1 - x0) as f32;
    let dy = (y1 - y0) as f32;
    let steps = dx.abs().max(dy.abs()).ceil().max(1.0) as i32;
    let half = (thickness / 2).max(1);
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let x = (x0 as f32 + dx * t).round() as i32;
        let y = (y0 as f32 + dy * t).round() as i32;
        for oy in -half..=half {
            for ox in -half..=half {
                put_pixel_checked(canvas, x + ox, y + oy, color);
            }
        }
    }
}
