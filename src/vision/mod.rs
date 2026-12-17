//! 视觉推理后端抽象：优先加载 ort ONNX 引擎，模型不可用时自动无缝回退显著性检测。

mod cache;
pub mod geometry;
pub mod ort_engine;
pub mod overlay;
pub mod pose;
mod resize;

use std::path::Path;
use std::sync::Arc;

use smart_background_protocol::ViewportSize;
use tracing::warn;

use crate::config::AppConfig;
pub use geometry::{VisualRegion, crop_for_viewport};
pub use ort_engine::OrtVisualDetector;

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

/// 按配置创建视觉检测后端：优先加载 ONNX 模型，缺失或初始化失败时回退显著性检测。
pub fn build_detector(config: &AppConfig) -> Arc<dyn VisualDetector> {
    let models_dir = config.effective_models_dir();
    match OrtVisualDetector::load_from_dir(&models_dir, &config.device, config.score_threshold) {
        Ok(detector) => Arc::new(detector),
        Err(error) => {
            warn!(
                "未能加载 ONNX 视觉模型（{}），将回退显著性检测：{error:#}",
                models_dir.display()
            );
            Arc::new(SaliencyDetector)
        }
    }
}
