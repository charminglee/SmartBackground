//! SmartBackground Stage 2 真实 ONNX 推理回归测试（验证 YOLO26x-Pose ＋ ConvNeXt-Tiny 精度与耗时）。

use std::path::{Path, PathBuf};

use smart_background::config::resolve_default_models_dir;
use smart_background::vision::pose::OrientationClass;
use smart_background::vision::{OrtVisualDetector, VisualDetector};
use smart_background_protocol::ViewportSize;

#[test]
fn real_onnx_detects_front_and_back_samples_with_debug_overlay() {
    let release_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("release");
    let models_dir = if release_dir.join("yolo26x-pose.onnx").is_file() {
        release_dir
    } else {
        resolve_default_models_dir()
    };
    if !models_dir.join("yolo26x-pose.onnx").is_file() {
        println!(
            "跳过真实 ONNX 回归测试：未找到模型目录 {}",
            models_dir.display()
        );
        return;
    }

    let front_sample = Path::new(
        r"E:\Projects\ModManager\training\orientation\dataset\test\front\1814b762-a94f-452c-91fe-8656f6aeaa3e (1).jpeg",
    );
    let back_sample = Path::new(
        r"E:\Projects\ModManager\training\orientation\dataset\test\back\E8MWRH3XIAUXA9E.jpg",
    );
    if !front_sample.is_file() || !back_sample.is_file() {
        println!("跳过真实 ONNX 回归测试：样本测试集图片不存在");
        return;
    }

    let detector =
        OrtVisualDetector::load_from_dir(&models_dir, "auto", 0.25).expect("加载 ONNX 引擎失败");
    println!("ONNX 推理引擎后端：{}", detector.name());
    assert!(detector.is_model_ready());

    let viewport = ViewportSize {
        width: 1315,
        height: 1000,
    };

    let (front_persons, front_region) = detector
        .detect_detailed(front_sample, viewport, true)
        .expect("正面样本推理失败");
    println!(
        "正面样本：{}，人物数={}，裁剪={:?}",
        front_region.debug_status,
        front_persons.len(),
        front_region.bounds
    );
    assert!(!front_persons.is_empty(), "正面测试图应检测到人物");
    assert!(front_region.has_crop);
    assert!(
        front_region
            .debug_overlay_png
            .as_ref()
            .is_some_and(|bytes| bytes.starts_with(&[137, 80, 78, 71])),
        "调试线框应为有效 PNG"
    );
    assert!(
        front_persons
            .iter()
            .any(|p| p.orientation == OrientationClass::Front && p.orientation_confidence > 0.70),
        "正面测试图应至少识别出 1 个高置信度 Front，实际：{:?}",
        front_persons
            .iter()
            .map(|p| (p.orientation, p.orientation_confidence))
            .collect::<Vec<_>>()
    );

    // 该样本在原始 PyTorch 管线中的基准结果为 1 人、uncertain(0.4399)、crop=(0, 0, 828, 630)。
    let (back_persons, back_region) = detector
        .detect_detailed(back_sample, viewport, false)
        .expect("第二样本推理失败");
    println!(
        "第二样本：{}，人物数={}，裁剪={:?}",
        back_region.debug_status,
        back_persons.len(),
        back_region.bounds
    );
    assert_eq!(back_persons.len(), 1, "应检测到 1 名人物");
    assert!(back_region.has_crop);
    assert!(back_region.debug_overlay_png.is_none());
    assert_eq!(back_persons[0].orientation, OrientationClass::Uncertain);
    assert!(
        (0.40..=0.48).contains(&back_persons[0].orientation_confidence),
        "置信度应与 PyTorch 基准（0.4399）一致，实际：{}",
        back_persons[0].orientation_confidence
    );
    let bounds = back_region.bounds.expect("应返回有效裁剪区域");
    assert_eq!(
        (bounds.x, bounds.y, bounds.width, bounds.height),
        (0, 0, 828, 630),
        "裁剪框应与 PyTorch 基准完全一致"
    );
}
