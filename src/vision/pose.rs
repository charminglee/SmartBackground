//! 姿态关键点补全、胸／髋区域估算与朝向优先裁剪几何算法（精确对齐原 Python 逻辑）。

use serde::{Deserialize, Serialize};
use smart_background_protocol::{BackgroundRect, ViewportSize};

/// 关键点有效置信度阈值。
pub const KEYPOINT_CONFIDENCE: f32 = 0.30;

/// 朝向分类（正面／背面）置信度阈值，低于此值视为不确定。
pub const ORIENTATION_CONFIDENCE_THRESHOLD: f32 = 0.50;

/// 仅检测到胸部区域时，胸部顶部距裁剪视口顶部的留白比例。
pub const CHEST_TOP_FRAME_RATIO: f64 = 0.12;

/// COCO 17 关键点下标常量。
pub const KP_LEFT_SHOULDER: usize = 5;
pub const KP_RIGHT_SHOULDER: usize = 6;
pub const KP_LEFT_HIP: usize = 11;
pub const KP_RIGHT_HIP: usize = 12;

/// 12 条躯干与四肢骨架连线（对应 `visual_region_detector.py` 中的 `SKELETON`）。
pub const SKELETON_EDGES: [(usize, usize); 12] = [
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
];

/// 单个关键点坐标与置信度。
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct Keypoint {
    pub x: f32,
    pub y: f32,
    pub confidence: f32,
    pub virtual_point: bool,
}

impl Keypoint {
    pub fn is_visible(self) -> bool {
        self.confidence >= KEYPOINT_CONFIDENCE
    }
}

/// 人物朝向分类。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OrientationClass {
    Front,
    Back,
    Uncertain,
}

impl OrientationClass {
    pub fn from_label(label: &str) -> Self {
        match label {
            "front" => Self::Front,
            "back" => Self::Back,
            _ => Self::Uncertain,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Front => "front",
            Self::Back => "back",
            Self::Uncertain => "uncertain",
        }
    }
}

/// 估计的人物胸部与髋部区域框。
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BodyRegions {
    pub chest: Option<BackgroundRect>,
    pub hip: Option<BackgroundRect>,
}

/// 单个检测到的人物。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedPerson {
    pub person_box: BackgroundRect,
    pub confidence: f32,
    pub keypoints: [Keypoint; 17],
    pub orientation: OrientationClass,
    pub orientation_confidence: f32,
    pub regions: BodyRegions,
}

fn make_region_box(
    left: f64,
    top: f64,
    right: f64,
    bottom: f64,
    image_size: (u32, u32),
) -> Option<BackgroundRect> {
    let (img_w, img_h) = (image_size.0 as i32, image_size.1 as i32);
    if img_w <= 0 || img_h <= 0 {
        return None;
    }
    let left_px = (left.round() as i32).clamp(0, img_w - 1);
    let top_px = (top.round() as i32).clamp(0, img_h - 1);
    let right_px = (right.round() as i32).clamp(left_px + 1, img_w);
    let bottom_px = (bottom.round() as i32).clamp(top_px + 1, img_h);
    Some(BackgroundRect {
        x: left_px,
        y: top_px,
        width: right_px - left_px,
        height: bottom_px - top_px,
    })
}

/// 当仅检测到单侧肩膀时，以人物框水平中轴镜像补全另一侧虚拟肩点。
pub fn complete_shoulder_keypoints(
    keypoints: &mut [Keypoint; 17],
    person_box: BackgroundRect,
    image_size: (u32, u32),
) {
    let left_vis = keypoints[KP_LEFT_SHOULDER].is_visible();
    let right_vis = keypoints[KP_RIGHT_SHOULDER].is_visible();
    if left_vis == right_vis {
        return;
    }

    let (img_w, img_h) = (image_size.0 as i32, image_size.1 as i32);
    let body_left = person_box.x.max(0);
    let body_top = person_box.y.max(0);
    let body_right = (body_left + person_box.width.max(1)).min(img_w);
    let body_bottom = (body_top + person_box.height.max(1)).min(img_h);
    if body_right <= body_left || body_bottom <= body_top {
        return;
    }

    let (present_idx, missing_idx) = if left_vis {
        (KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER)
    } else {
        (KP_RIGHT_SHOULDER, KP_LEFT_SHOULDER)
    };
    let present = keypoints[present_idx];
    let body_center_x = (body_left + body_right) as f32 / 2.0;
    let mut virtual_x =
        (2.0 * body_center_x - present.x).clamp(body_left as f32, (body_right - 1) as f32);
    if (virtual_x - present.x).abs() < 1.0 {
        virtual_x = if present_idx == KP_LEFT_SHOULDER {
            (body_right - 1) as f32
        } else {
            body_left as f32
        };
    }

    keypoints[missing_idx] = Keypoint {
        x: virtual_x,
        y: present.y.clamp(body_top as f32, (body_bottom - 1) as f32),
        confidence: present.confidence.max(KEYPOINT_CONFIDENCE),
        virtual_point: true,
    };
}

/// 根据肩部与髋部关键点估计胸部与髋部区域框。
pub fn estimate_body_regions(keypoints: &[Keypoint; 17], image_size: (u32, u32)) -> BodyRegions {
    let left_s = keypoints[KP_LEFT_SHOULDER]
        .is_visible()
        .then_some(keypoints[KP_LEFT_SHOULDER]);
    let right_s = keypoints[KP_RIGHT_SHOULDER]
        .is_visible()
        .then_some(keypoints[KP_RIGHT_SHOULDER]);
    let left_h = keypoints[KP_LEFT_HIP]
        .is_visible()
        .then_some(keypoints[KP_LEFT_HIP]);
    let right_h = keypoints[KP_RIGHT_HIP]
        .is_visible()
        .then_some(keypoints[KP_RIGHT_HIP]);

    let mut regions = BodyRegions::default();
    let mut torso_height: Option<f64> = None;

    if let (Some(ls), Some(rs)) = (left_s, right_s) {
        let shoulder_center_y = (ls.y as f64 + rs.y as f64) / 2.0;
        let shoulder_width = ((ls.x - rs.x).abs() as f64).max(1.0);
        let chest_bottom_y = if let (Some(lh), Some(rh)) = (left_h, right_h) {
            let hip_center_y = (lh.y as f64 + rh.y as f64) / 2.0;
            torso_height = Some((hip_center_y - shoulder_center_y).abs().max(shoulder_width));
            shoulder_center_y + (hip_center_y - shoulder_center_y) * 0.5
        } else {
            torso_height = Some(shoulder_width);
            shoulder_center_y + shoulder_width * 0.5
        };

        regions.chest = make_region_box(
            (ls.x.min(rs.x) as f64) - shoulder_width * 0.08,
            shoulder_center_y,
            (ls.x.max(rs.x) as f64) + shoulder_width * 0.08,
            chest_bottom_y,
            image_size,
        );
    }

    if let (Some(lh), Some(rh)) = (left_h, right_h) {
        let hip_center_x = (lh.x as f64 + rh.x as f64) / 2.0;
        let hip_center_y = (lh.y as f64 + rh.y as f64) / 2.0;
        let hip_width = (((lh.x - rh.x).abs() as f64) * 1.6).max(1.0);
        let hip_height = (hip_width * 0.8).max(torso_height.unwrap_or(hip_width) * 0.28);
        regions.hip = make_region_box(
            hip_center_x - hip_width / 2.0,
            hip_center_y - hip_height * 0.35,
            hip_center_x + hip_width / 2.0,
            hip_center_y + hip_height * 0.65,
            image_size,
        );
    }

    regions
}

fn position_crop_axis(
    target_start: f64,
    target_end: f64,
    source_length: i32,
    crop_length: i32,
    preferred_start: Option<f64>,
) -> i32 {
    let max_start = (source_length - crop_length).max(0) as f64;
    let mut desired = preferred_start
        .unwrap_or_else(|| (target_start + target_end) / 2.0 - crop_length as f64 / 2.0);
    if target_end - target_start <= crop_length as f64 {
        let min_start = (target_end - crop_length as f64).max(0.0);
        let max_target_start = target_start.min(max_start);
        if min_start <= max_target_start {
            desired = desired.clamp(min_start, max_target_start);
        }
    }
    desired.clamp(0.0, max_start).round() as i32
}

fn union_bounds(boxes: &[BackgroundRect]) -> Option<(f64, f64, f64, f64)> {
    let first = *boxes.first()?;
    let mut left = first.x as f64;
    let mut top = first.y as f64;
    let mut right = (first.x + first.width) as f64;
    let mut bottom = (first.y + first.height) as f64;
    for rect in &boxes[1..] {
        left = left.min(rect.x as f64);
        top = top.min(rect.y as f64);
        right = right.max((rect.x + rect.width) as f64);
        bottom = bottom.max((rect.y + rect.height) as f64);
    }
    Some((left, top, right, bottom))
}

/// 补全所有人物的肩部关键点与胸／髋区域，并按朝向策略计算最终背景视口裁剪矩形。
pub fn analyze_persons_and_compute_crop(
    persons: &mut [DetectedPerson],
    image_size: (u32, u32),
    viewport: ViewportSize,
) -> BackgroundRect {
    prepare_regions(persons, image_size);
    compute_crop(persons, image_size, viewport).0
}

pub(super) fn prepare_regions(persons: &mut [DetectedPerson], image_size: (u32, u32)) {
    for person in persons.iter_mut() {
        complete_shoulder_keypoints(&mut person.keypoints, person.person_box, image_size);
        person.regions = estimate_body_regions(&person.keypoints, image_size);
    }
}

/// 同时返回目标区域是否能全部放入视口，能放下时无需朝向分类。
pub(super) fn compute_crop(
    persons: &[DetectedPerson],
    image_size: (u32, u32),
    viewport: ViewportSize,
) -> (BackgroundRect, bool) {
    let (img_w, img_h) = (image_size.0 as i32, image_size.1 as i32);
    let viewport = viewport.normalized();
    if img_w <= 0 || img_h <= 0 {
        return (
            BackgroundRect {
                x: 0,
                y: 0,
                width: 0,
                height: 0,
            },
            true,
        );
    }

    let viewport_ratio = viewport.width as f64 / viewport.height as f64;
    let (crop_w, crop_h) = if (img_w as f64 / img_h as f64) > viewport_ratio {
        (
            ((img_h as f64 * viewport_ratio).round().max(1.0) as i32).min(img_w),
            img_h,
        )
    } else {
        (
            img_w,
            ((img_w as f64 / viewport_ratio).round().max(1.0) as i32).min(img_h),
        )
    };

    let mut all_regions = Vec::new();
    let mut priority_boxes = Vec::new();
    let mut back_hips = Vec::new();
    let mut has_hip = false;
    let mut has_chest = false;

    for person in persons.iter() {
        if let Some(chest) = person.regions.chest {
            all_regions.push(chest);
            has_chest = true;
        }
        if let Some(hip) = person.regions.hip {
            all_regions.push(hip);
            has_hip = true;
            if person.orientation == OrientationClass::Back {
                back_hips.push(hip);
            }
        }
        let preferred = match person.orientation {
            OrientationClass::Back => person.regions.hip.or(person.regions.chest),
            OrientationClass::Front | OrientationClass::Uncertain => {
                person.regions.chest.or(person.regions.hip)
            }
        };
        if let Some(rect) = preferred {
            priority_boxes.push(rect);
        }
    }

    let Some((t_left, t_top, t_right, t_bottom)) = union_bounds(&all_regions) else {
        return (
            BackgroundRect {
                x: position_crop_axis(img_w as f64 / 2.0, img_w as f64 / 2.0, img_w, crop_w, None),
                y: position_crop_axis(img_h as f64 / 2.0, img_h as f64 / 2.0, img_h, crop_h, None),
                width: crop_w,
                height: crop_h,
            },
            true,
        );
    };

    let all_fit = (t_right - t_left) <= crop_w as f64 && (t_bottom - t_top) <= crop_h as f64;
    if !all_fit && let Some((h_left, h_top, h_right, h_bottom)) = union_bounds(&back_hips) {
        return (
            BackgroundRect {
                x: position_crop_axis(h_left, h_right, img_w, crop_w, None),
                y: position_crop_axis(h_top, h_bottom, img_h, crop_h, None),
                width: crop_w,
                height: crop_h,
            },
            false,
        );
    }

    let priority_bounds = union_bounds(&priority_boxes);
    let mut crop_x = position_crop_axis(t_left, t_right, img_w, crop_w, None);
    let chest_only = priority_bounds.is_some() && !has_hip && has_chest;
    let preferred_y = if chest_only && let Some((_, p_top, _, _)) = priority_bounds {
        Some(p_top - crop_h as f64 * CHEST_TOP_FRAME_RATIO)
    } else {
        None
    };
    let mut crop_y = position_crop_axis(t_top, t_bottom, img_h, crop_h, preferred_y);

    if let Some((p_left, p_top, p_right, p_bottom)) = priority_bounds {
        if (t_right - t_left) > crop_w as f64 {
            crop_x = position_crop_axis(p_left, p_right, img_w, crop_w, Some(crop_x as f64));
        }
        if (t_bottom - t_top) > crop_h as f64 {
            crop_y = position_crop_axis(p_top, p_bottom, img_h, crop_h, Some(crop_y as f64));
        }
    }

    (
        BackgroundRect {
            x: crop_x,
            y: crop_y,
            width: crop_w,
            height: crop_h,
        },
        all_fit,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_person(orientation: OrientationClass) -> DetectedPerson {
        let mut keypoints = [Keypoint::default(); 17];
        keypoints[KP_LEFT_SHOULDER] = Keypoint {
            x: 400.0,
            y: 300.0,
            confidence: 0.9,
            virtual_point: false,
        };
        keypoints[KP_RIGHT_SHOULDER] = Keypoint {
            x: 600.0,
            y: 300.0,
            confidence: 0.9,
            virtual_point: false,
        };
        keypoints[KP_LEFT_HIP] = Keypoint {
            x: 430.0,
            y: 1200.0,
            confidence: 0.9,
            virtual_point: false,
        };
        keypoints[KP_RIGHT_HIP] = Keypoint {
            x: 570.0,
            y: 1200.0,
            confidence: 0.9,
            virtual_point: false,
        };
        DetectedPerson {
            person_box: BackgroundRect {
                x: 300,
                y: 100,
                width: 400,
                height: 1600,
            },
            confidence: 0.95,
            keypoints,
            orientation,
            orientation_confidence: 0.92,
            regions: BodyRegions::default(),
        }
    }

    #[test]
    fn prefers_chest_for_front_and_hip_for_back_when_both_cannot_fit() {
        let mut front = [sample_person(OrientationClass::Front)];
        let crop_front = analyze_persons_and_compute_crop(
            &mut front,
            (1000, 2000),
            ViewportSize {
                width: 1000,
                height: 600,
            },
        );
        let chest_y = front[0].regions.chest.unwrap().y;
        assert!(crop_front.y <= chest_y && crop_front.y + crop_front.height >= chest_y);

        let mut back = [sample_person(OrientationClass::Back)];
        let crop_back = analyze_persons_and_compute_crop(
            &mut back,
            (1000, 2000),
            ViewportSize {
                width: 1000,
                height: 600,
            },
        );
        let hip_y = back[0].regions.hip.unwrap().y;
        assert!(crop_back.y <= hip_y && crop_back.y + crop_back.height >= hip_y);
        assert!(crop_back.y > crop_front.y);
    }
}
