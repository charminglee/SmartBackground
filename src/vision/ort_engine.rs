//! 基于 ONNX Runtime（ort）的纯 Rust 视觉推理引擎：YOLO26x-Pose ＋ ConvNeXt-Tiny 朝向分类。

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use image::RgbImage;
use ndarray::Array4;
use ort::environment::Environment;
use ort::ep;
use ort::session::Session;
use ort::value::TensorRef;
use serde::Deserialize;
use smart_background_protocol::{BackgroundRect, ViewportSize};
use tracing::{info, warn};

use crate::gallery::{ImageKey, load_oriented_rgb};
use crate::vision::VisualDetector;
use crate::vision::cache::{Analysis, AnalysisCache};
use crate::vision::geometry::{
    VisualRegion, crop_for_viewport, detect_saliency_fallback, detect_saliency_rgb,
    render_debug_overlay_png,
};
use crate::vision::overlay::render_pose_overlay_png;
use crate::vision::pose::{
    BodyRegions, DetectedPerson, Keypoint, ORIENTATION_CONFIDENCE_THRESHOLD, OrientationClass,
    compute_crop, prepare_regions,
};
use crate::vision::resize::resize_center;

const MINIMUM_GPU_FREE_BYTES: u64 = 5 * 1024 * 1024 * 1024;
const IMAGE_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGE_STD: [f32; 3] = [0.229, 0.224, 0.225];
const LETTERBOX_PAD_VALUE: u8 = 114;

#[derive(Debug, Deserialize)]
struct ModelManifest {
    pose: PoseManifest,
    orientation: Option<OrientationManifest>,
}

#[derive(Debug, Deserialize)]
struct PoseManifest {
    file: String,
    input_size: u32,
}

#[derive(Debug, Deserialize)]
struct OrientationManifest {
    file: String,
    image_size: u32,
    class_names: Vec<String>,
}

struct OrientationSession {
    session: Mutex<Session>,
    image_size: u32,
    class_names: Vec<String>,
}

/// 纯 Rust ONNX Runtime 视觉检测器（支持 DirectML 硬件加速与 CPU 自动回退）。
pub struct OrtVisualDetector {
    _env: Environment,
    cache: Mutex<AnalysisCache>,
    pose_session: Mutex<Session>,
    pose_input_size: u32,
    orientation: Option<OrientationSession>,
    score_threshold: f32,
    backend_label: &'static str,
}

impl OrtVisualDetector {
    /// 从模型目录加载 `manifest.json` 与 `.onnx` 权重。
    pub fn load_from_dir(
        models_dir: &Path,
        requested_device: &str,
        score_threshold: f32,
    ) -> Result<Self> {
        let (pose_path, pose_input_size, orientation_spec) = resolve_model_specs(models_dir)?;
        if !pose_path.is_file() {
            bail!("未找到姿态 ONNX 模型：{}", pose_path.display());
        }

        let use_directml = select_use_directml(requested_device);
        let env = ort::init()
            .with_name("smart-background")
            .build()
            .map_err(|error| anyhow!("初始化 ONNX Runtime 环境失败：{error}"))?;

        let prefer_half = !requested_device
            .trim()
            .eq_ignore_ascii_case("directml-fp32");
        let (pose, orientation) = std::thread::scope(|scope| {
            let orientation = orientation_spec
                .as_ref()
                .filter(|(path, _, _)| path.is_file())
                .map(|(path, _, _)| {
                    scope.spawn(|| create_session(&env, path, use_directml, prefer_half))
                });
            let pose = create_session(&env, &pose_path, use_directml, prefer_half);
            let orientation = orientation.map(|task| {
                task.join()
                    .unwrap_or_else(|_| Err(anyhow!("朝向模型初始化线程异常退出")))
            });
            (pose, orientation)
        });
        let (pose_session, backend_label, pose_path) =
            pose.with_context(|| format!("加载姿态模型失败：{}", pose_path.display()))?;

        let score_threshold = score_threshold.clamp(0.05, 0.95);
        let mut version = format!(
            "v1:{:?}:{backend_label}:{pose_input_size}:{score_threshold}",
            ImageKey::read(&pose_path).ok()
        );
        let orientation = match orientation_spec.zip(orientation) {
            Some(((ori_path, image_size, class_names), mut result)) => {
                // 姿态回退 CPU 时，朝向也沿用原来的 CPU 策略。
                if backend_label == "ort-cpu"
                    && matches!(&result, Ok((_, backend, _)) if *backend != "ort-cpu")
                {
                    drop(result);
                    result = create_session(&env, &ori_path, false, false);
                }
                match result {
                    Ok((session, ori_backend, ori_path)) => {
                        info!(
                            "朝向分类模型已就绪：{}（{ori_backend}，输入 {}×{}，类别 {:?}）",
                            ori_path.display(),
                            image_size,
                            image_size,
                            class_names
                        );
                        version.push_str(&format!(
                            ":{:?}:{ori_backend}:{image_size}:{class_names:?}",
                            ImageKey::read(&ori_path).ok()
                        ));
                        Some(OrientationSession {
                            session: Mutex::new(session),
                            image_size,
                            class_names,
                        })
                    }
                    Err(error) => {
                        warn!("朝向模型加载失败，将仅使用姿态裁剪：{error:#}");
                        None
                    }
                }
            }
            None => {
                warn!("未找到朝向分类 ONNX 模型，将仅使用姿态裁剪");
                None
            }
        };

        info!(
            "ONNX 视觉引擎已启动（后端：{backend_label}，姿态模型：{}，输入：{pose_input_size}×{pose_input_size}）",
            pose_path.display()
        );

        Ok(Self {
            _env: env,
            cache: Mutex::new(AnalysisCache::open(&crate::config::home_dir(), version)),
            pose_session: Mutex::new(pose_session),
            pose_input_size,
            orientation,
            score_threshold,
            backend_label,
        })
    }

    /// 对指定图像执行完整推理，返回检测到的人物与最终裁剪区域（便于回归测试逐项校验）。
    pub fn detect_detailed(
        &self,
        path: &Path,
        viewport: ViewportSize,
        include_debug: bool,
    ) -> Result<(Vec<DetectedPerson>, VisualRegion)> {
        self.analyze(path, viewport, include_debug, true)
    }

    fn analyze(
        &self,
        path: &Path,
        viewport: ViewportSize,
        include_debug: bool,
        require_orientation: bool,
    ) -> Result<(Vec<DetectedPerson>, VisualRegion)> {
        let started = Instant::now();
        let key = ImageKey::read(path)?;
        let mut rgb = None;
        // 只串行化同图的请求，预取下一张不会阻塞当前图片的缓存读取。
        let entry = self
            .cache
            .lock()
            .map_err(|_| anyhow!("推理缓存锁已损坏"))?
            .entry(&key);
        let mut cached = entry.lock().map_err(|_| anyhow!("图片分析锁已损坏"))?;
        let mut changed = cached.is_none();
        let mut analysis = if let Some(hit) = cached.clone() {
            hit
        } else {
            let image = load_oriented_rgb(path)?;
            let size = image.dimensions();
            if size.0 == 0 || size.1 == 0 {
                bail!("图片像素尺寸无效：{}", path.display());
            }
            let mut persons = self.run_pose(&image)?;
            if persons.is_empty() {
                Analysis::Saliency(detect_saliency_rgb(&image, viewport, false))
            } else {
                prepare_regions(&mut persons, size);
                rgb = Some(image);
                Analysis::People {
                    size,
                    persons,
                    classified: false,
                }
            }
        };

        if let Analysis::People {
            size,
            persons,
            classified,
        } = &mut analysis
            && !*classified
            && let Some(ori) = &self.orientation
            && (require_orientation || !compute_crop(persons, *size, viewport).1)
        {
            let image = match rgb {
                Some(image) => image,
                None => load_oriented_rgb(path)?,
            };
            *classified = true;
            for p in persons.iter_mut() {
                if let Some(area) = clamped_box(&image, p.person_box) {
                    match run_orientation(ori, &image, area) {
                        Ok((class, conf)) => {
                            p.orientation = class;
                            p.orientation_confidence = conf;
                        }
                        Err(error) => {
                            *classified = false;
                            warn!("单人朝向分类失败：{error:#}");
                        }
                    }
                }
            }
            changed = true;
        }
        if changed && ImageKey::read(path).as_ref().ok() == Some(&key) {
            self.cache
                .lock()
                .map_err(|_| anyhow!("推理缓存锁已损坏"))?
                .persist(&key, &analysis);
            *cached = Some(analysis.clone());
        }
        drop(cached);

        let (image_size, persons, classified) = match analysis {
            Analysis::People {
                size,
                persons,
                classified,
            } => (size, persons, classified),
            Analysis::Saliency(mut fallback) => {
                if include_debug {
                    let bounds = crop_for_viewport(fallback.image_size, &fallback, viewport);
                    fallback.debug_overlay_png =
                        render_debug_overlay_png(fallback.image_size, fallback.bounds, bounds);
                }
                fallback.debug_status = format!(
                    "{} 未检测到人物（{:.0}ms），已回退显著性检测",
                    self.backend_label,
                    started.elapsed().as_secs_f64() * 1000.0
                );
                return Ok((Vec::new(), fallback));
            }
        };
        let (crop, _) = compute_crop(&persons, image_size, viewport);
        let debug_overlay_png = if include_debug {
            render_pose_overlay_png(image_size, &persons, crop)
        } else {
            None
        };

        let orientations_summary: Vec<String> = persons
            .iter()
            .map(|p| {
                format!(
                    "{}({:.2})",
                    p.orientation.as_str(),
                    p.orientation_confidence
                )
            })
            .collect();
        let status = format!(
            "{} 检测到 {} 人 [{}]（{:.0}ms）",
            self.backend_label,
            persons.len(),
            if classified {
                orientations_summary.join("、")
            } else {
                "未分类".to_owned()
            },
            started.elapsed().as_secs_f64() * 1000.0
        );

        let region = VisualRegion {
            image_size,
            bounds: Some(crop),
            detected: true,
            has_crop: true,
            debug_overlay_png,
            debug_status: status,
        };
        Ok((persons, region))
    }

    fn run_pose(&self, rgb: &RgbImage) -> Result<Vec<DetectedPerson>> {
        let (input_tensor, letterbox) = preprocess_yolo_letterbox(rgb, self.pose_input_size);
        let mut session = self
            .pose_session
            .lock()
            .map_err(|_| anyhow!("姿态推理会话锁已损坏"))?;
        let tensor_ref = TensorRef::from_array_view(input_tensor.view())
            .map_err(|error| anyhow!("构造姿态输入张量失败：{error}"))?;
        let outputs = session
            .run(ort::inputs![tensor_ref])
            .map_err(|error| anyhow!("姿态推理执行失败：{error}"))?;
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|error| anyhow!("读取姿态输出张量失败：{error}"))?;

        let dims: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
        parse_yolo26_pose_output(
            &dims,
            data,
            letterbox,
            (rgb.width(), rgb.height()),
            self.score_threshold,
        )
    }
}

impl VisualDetector for OrtVisualDetector {
    fn name(&self) -> &'static str {
        self.backend_label
    }

    fn is_model_ready(&self) -> bool {
        true
    }

    fn detect(
        &self,
        path: &Path,
        image_size: (u32, u32),
        viewport: ViewportSize,
        include_debug: bool,
    ) -> VisualRegion {
        match self.analyze(path, viewport, include_debug, include_debug) {
            Ok((_, region)) => region,
            Err(error) => {
                warn!(
                    "ONNX 推理失败，回退显著性检测：{}：{error:#}",
                    path.display()
                );
                detect_saliency_fallback(path, image_size, viewport, include_debug)
            }
        }
    }
}

type OrientationSpec = (PathBuf, u32, Vec<String>);

fn resolve_model_specs(models_dir: &Path) -> Result<(PathBuf, u32, Option<OrientationSpec>)> {
    let manifest_path = models_dir.join("manifest.json");
    if manifest_path.is_file() {
        let raw = fs::read_to_string(&manifest_path)
            .with_context(|| format!("读取模型清单失败：{}", manifest_path.display()))?;
        let manifest: ModelManifest = serde_json::from_str(&raw)
            .with_context(|| format!("解析模型清单失败：{}", manifest_path.display()))?;
        let pose_path = models_dir.join(manifest.pose.file);
        let orientation = manifest
            .orientation
            .map(|ori| (models_dir.join(ori.file), ori.image_size, ori.class_names));
        return Ok((pose_path, manifest.pose.input_size, orientation));
    }

    let pose_path = models_dir.join("yolo26x-pose.onnx");
    let ori_path = models_dir.join("orientation-best.onnx");
    let orientation = ori_path.is_file().then(|| {
        (
            ori_path,
            224,
            vec![
                "back".to_string(),
                "front".to_string(),
                "uncertain".to_string(),
            ],
        )
    });
    Ok((pose_path, 640, orientation))
}

fn create_session(
    env: &Environment,
    model_path: &Path,
    try_directml: bool,
    prefer_half: bool,
) -> Result<(Session, &'static str, PathBuf)> {
    if try_directml {
        let directml = |path: &Path| -> Result<Session> {
            let mut builder = Session::builder(env)
                .map_err(|e| anyhow!("{e}"))?
                .with_memory_pattern(false)
                .map_err(|e| anyhow!("{e}"))?
                .with_parallel_execution(false)
                .map_err(|e| anyhow!("{e}"))?
                .with_execution_providers([ep::DirectML::default().build().error_on_failure()])
                .map_err(|e| anyhow!("{e}"))?;
            builder.commit_from_file(path).map_err(|e| anyhow!("{e}"))
        };
        let half = model_path.with_extension("fp16.onnx");
        if prefer_half
            && let Ok(half_time) = half.metadata().and_then(|m| m.modified())
            && let Ok(source_time) = model_path.metadata().and_then(|m| m.modified())
            && half_time >= source_time
        {
            match directml(&half) {
                Ok(session) => return Ok((session, "ort-directml-fp16", half)),
                Err(error) => warn!("{} 加载失败，改用 FP32：{error}", half.display()),
            }
        }
        match directml(model_path) {
            Ok(session) => return Ok((session, "ort-directml", model_path.to_owned())),
            Err(error) => {
                warn!("DirectML 初始化失败，自动回退 CPU 执行：{error}");
            }
        }
    }

    let mut builder = Session::builder(env).map_err(|e| anyhow!("创建 CPU 会话失败：{e}"))?;
    let cpu_session = builder
        .commit_from_file(model_path)
        .map_err(|error| anyhow!("CPU 会话初始化失败：{error}"))?;
    Ok((cpu_session, "ort-cpu", model_path.to_owned()))
}

fn select_use_directml(requested: &str) -> bool {
    let req = requested.trim().to_ascii_lowercase();
    if req == "cpu" {
        info!("配置指定使用 CPU 推理");
        return false;
    }
    if matches!(req.as_str(), "directml" | "directml-fp32" | "gpu") {
        info!("配置指定优先使用 DirectML GPU 推理");
        return true;
    }

    match query_dxgi_best_free_vram() {
        Some((name, free_bytes, budget_bytes)) => {
            let free_gib = free_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            let budget_gib = budget_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            if free_bytes >= MINIMUM_GPU_FREE_BYTES {
                info!(
                    "检测到 GPU「{name}」可用显存 {free_gib:.2} ／ {budget_gib:.2} GB，启用 DirectML 加速"
                );
                true
            } else {
                warn!(
                    "检测到 GPU「{name}」可用显存较低（{free_gib:.2} ／ {budget_gib:.2} GB < 5 GB），回退 CPU 计算"
                );
                false
            }
        }
        None => {
            info!("未查询到独立 DXGI GPU 显存预算，使用 CPU 计算");
            false
        }
    }
}

/// 通过 Win32 DXGI 查询系统可用显存最大的硬件适配器（返回 名称、空闲预算字节、总预算字节）。
fn query_dxgi_best_free_vram() -> Option<(String, u64, u64)> {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
        DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter3, IDXGIFactory1,
    };
    use windows::core::Interface;

    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1().ok()? };
    let mut best: Option<(String, u64, u64)> = None;
    let mut index = 0u32;

    while let Ok(adapter) = unsafe { factory.EnumAdapters1(index) } {
        index += 1;
        let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
            continue;
        };
        if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
            continue;
        }
        let Ok(adapter3) = adapter.cast::<IDXGIAdapter3>() else {
            continue;
        };
        let mut mem_info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        if unsafe {
            adapter3.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut mem_info)
        }
        .is_err()
        {
            continue;
        }
        let free = mem_info.Budget.saturating_sub(mem_info.CurrentUsage);
        let name_end = desc
            .Description
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(desc.Description.len());
        let name = String::from_utf16_lossy(&desc.Description[..name_end]);
        if best
            .as_ref()
            .is_none_or(|(_, best_free, _)| free > *best_free)
        {
            best = Some((name, free, mem_info.Budget));
        }
    }

    best
}

#[derive(Debug, Clone, Copy)]
struct LetterboxMeta {
    scale: f32,
    pad_x: f32,
    pad_y: f32,
}

fn preprocess_yolo_letterbox(rgb: &RgbImage, target: u32) -> (Array4<f32>, LetterboxMeta) {
    let (src_w, src_h) = (rgb.width(), rgb.height());
    let scale = (target as f32 / src_w as f32).min(target as f32 / src_h as f32);
    let new_w = ((src_w as f32 * scale).round() as u32).clamp(1, target);
    let new_h = ((src_h as f32 * scale).round() as u32).clamp(1, target);
    let pad_x = (target - new_w) as f32 / 2.0;
    let pad_y = (target - new_h) as f32 / 2.0;
    let left = pad_x.floor() as u32;
    let top = pad_y.floor() as u32;

    let resized = resize_center(rgb, (0, 0, src_w, src_h), (new_w, new_h), (new_w, new_h));
    let side = target as usize;
    let mut tensor = Array4::from_elem((1, 3, side, side), LETTERBOX_PAD_VALUE as f32 / 255.0);
    let planes = tensor.as_slice_mut().unwrap();
    for (y, row) in resized.rows().enumerate() {
        let offset = (top as usize + y) * side + left as usize;
        for (x, pixel) in row.enumerate() {
            for c in 0..3 {
                planes[c * side * side + offset + x] = pixel[c] as f32 / 255.0;
            }
        }
    }

    (
        tensor,
        LetterboxMeta {
            scale,
            pad_x: left as f32,
            pad_y: top as f32,
        },
    )
}

/// 解析 YOLO26x-Pose 端到端输出张量（形状 `[1, N, 57]`：`[x1, y1, x2, y2, conf, cls, 17*(kx, ky, kconf)]`）。
fn parse_yolo26_pose_output(
    dims: &[usize],
    data: &[f32],
    lb: LetterboxMeta,
    image_size: (u32, u32),
    score_threshold: f32,
) -> Result<Vec<DetectedPerson>> {
    if dims.len() != 3 || dims[0] != 1 || dims[2] < 57 {
        bail!("不支持的姿态输出张量形状：{dims:?}");
    }
    let rows = dims[1];
    let cols = dims[2];
    let (img_w, img_h) = (image_size.0 as f32, image_size.1 as f32);

    let mut persons = Vec::new();
    for r in 0..rows {
        let base = r * cols;
        let conf = data[base + 4];
        let cls = data[base + 5].round() as i32;
        if conf < score_threshold || cls != 0 {
            continue;
        }

        let x1 = ((data[base] - lb.pad_x) / lb.scale).clamp(0.0, img_w);
        let y1 = ((data[base + 1] - lb.pad_y) / lb.scale).clamp(0.0, img_h);
        let x2 = ((data[base + 2] - lb.pad_x) / lb.scale).clamp(0.0, img_w);
        let y2 = ((data[base + 3] - lb.pad_y) / lb.scale).clamp(0.0, img_h);
        if x2 <= x1 || y2 <= y1 {
            continue;
        }

        let mut keypoints = [Keypoint::default(); 17];
        for (idx, kp) in keypoints.iter_mut().enumerate() {
            let offset = base + 6 + idx * 3;
            let kx = ((data[offset] - lb.pad_x) / lb.scale).clamp(0.0, img_w);
            let ky = ((data[offset + 1] - lb.pad_y) / lb.scale).clamp(0.0, img_h);
            let kc = data[offset + 2];
            *kp = Keypoint {
                x: kx,
                y: ky,
                confidence: kc,
                virtual_point: false,
            };
        }

        let bx = x1.round() as i32;
        let by = y1.round() as i32;
        let bw = (x2 - x1).round().max(1.0) as i32;
        let bh = (y2 - y1).round().max(1.0) as i32;
        persons.push(DetectedPerson {
            person_box: BackgroundRect {
                x: bx,
                y: by,
                width: bw,
                height: bh,
            },
            confidence: conf,
            keypoints,
            orientation: OrientationClass::Uncertain,
            orientation_confidence: 0.0,
            regions: BodyRegions::default(),
        });
    }

    Ok(persons)
}

fn clamped_box(rgb: &RgbImage, rect: BackgroundRect) -> Option<(u32, u32, u32, u32)> {
    let (img_w, img_h) = (rgb.width() as i32, rgb.height() as i32);
    let left = rect.x.clamp(0, img_w);
    let top = rect.y.clamp(0, img_h);
    let right = (left + rect.width.max(0)).clamp(left, img_w);
    let bottom = (top + rect.height.max(0)).clamp(top, img_h);
    let w = (right - left) as u32;
    let h = (bottom - top) as u32;
    if w == 0 || h == 0 {
        return None;
    }
    Some((left as u32, top as u32, w, h))
}

/// ConvNeXt-Tiny 预处理：短边等比缩放到 `ceil(image_size * 1.14)` → 中心裁剪 → ImageNet 归一化。
fn run_orientation(
    ori: &OrientationSession,
    rgb: &RgbImage,
    person_crop: (u32, u32, u32, u32),
) -> Result<(OrientationClass, f32)> {
    let image_size = ori.image_size;
    let resize_short = (image_size as f64 * 1.14 + 0.9999) as u32;
    let (_, _, cw, ch) = person_crop;
    let (rw, rh) = if cw <= ch {
        let new_h = ((ch as f64 * resize_short as f64) / cw as f64)
            .round()
            .max(image_size as f64) as u32;
        (resize_short, new_h)
    } else {
        let new_w = ((cw as f64 * resize_short as f64) / ch as f64)
            .round()
            .max(image_size as f64) as u32;
        (new_w, resize_short)
    };
    let cropped = resize_center(rgb, person_crop, (rw, rh), (image_size, image_size));

    let side = image_size as usize;
    let mut tensor = Array4::<f32>::zeros((1, 3, side, side));
    for y in 0..side {
        for x in 0..side {
            let p = cropped.get_pixel(x as u32, y as u32).0;
            for c in 0..3 {
                tensor[[0, c, y, x]] = (p[c] as f32 / 255.0 - IMAGE_MEAN[c]) / IMAGE_STD[c];
            }
        }
    }

    let mut session = ori
        .session
        .lock()
        .map_err(|_| anyhow!("朝向推理会话锁已损坏"))?;
    let tensor_ref = TensorRef::from_array_view(tensor.view())
        .map_err(|error| anyhow!("构造朝向输入张量失败：{error}"))?;
    let outputs = session
        .run(ort::inputs![tensor_ref])
        .map_err(|error| anyhow!("朝向推理执行失败：{error}"))?;
    let (_, logits) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|error| anyhow!("读取朝向输出失败：{error}"))?;

    if logits.is_empty() {
        return Ok((OrientationClass::Uncertain, 0.0));
    }

    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&v| (v - max_logit).exp()).collect();
    let sum: f32 = exps.iter().sum::<f32>().max(1e-12);
    let probs: Vec<f32> = exps.into_iter().map(|v| v / sum).collect();

    let (best_idx, best_prob) = probs
        .iter()
        .copied()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or((0, 0.0));

    let label = ori
        .class_names
        .get(best_idx)
        .map(String::as_str)
        .unwrap_or("uncertain");
    let mut class = OrientationClass::from_label(label);
    if matches!(class, OrientationClass::Front | OrientationClass::Back)
        && best_prob < ORIENTATION_CONFIDENCE_THRESHOLD
    {
        class = OrientationClass::Uncertain;
    }
    Ok((class, best_prob))
}
