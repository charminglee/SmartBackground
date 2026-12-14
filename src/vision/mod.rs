//! 视觉推理后端抽象（Stage 1 提供显著性回退，Stage 2 热插拔接入 ort ONNX 引擎）。

pub mod geometry;

use std::path::Path;

use smart_background_protocol::ViewportSize;

pub use geometry::{VisualRegion, crop_for_viewport};

/// 视觉区域检测后端契约。
pub trait VisualDetector: Send + Sync {
    fn name(&self) -> &'static str;

    fn is_model_ready(&self) -> bool;

    fn detect(
        &self,
        path: &Path,
        image_size: (u32, u32),
        viewport: ViewportSize,
        include_debug: bool,
    ) -> VisualRegion;
}

/// 显著性回退检测后端（零模型依赖，同时作为 ONNX 不可用时的兜底实现）。
#[derive(Debug, Default)]
pub struct SaliencyDetector;

impl VisualDetector for SaliencyDetector {
    fn name(&self) -> &'static str {
        "saliency-fallback"
    }

    fn is_model_ready(&self) -> bool {
        false
    }

    fn detect(
        &self,
        path: &Path,
        image_size: (u32, u32),
        viewport: ViewportSize,
        include_debug: bool,
    ) -> VisualRegion {
        geometry::detect_saliency_fallback(path, image_size, viewport, include_debug)
    }
}
