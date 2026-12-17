//! 独立配置读写与运行目录布局。

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use smart_background_protocol::DEFAULT_PIPE_NAME;
use tracing::warn;

const DEFAULT_ROTATION_INTERVAL_SECS: u64 = 10;
const DEFAULT_SCORE_THRESHOLD: f32 = 0.25;

/// SmartBackground 运行配置（默认位于 `~/.smart-background/config.toml`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    /// 背景图库根目录（优先扫描数值命名子目录，若无则平铺扫描当前目录）。
    pub images_dir: Option<PathBuf>,
    /// 测试背景图目录（平铺扫描）。
    pub test_images_dir: Option<PathBuf>,
    /// 是否优先使用测试背景图目录；不可用时自动回退至 `images_dir`。
    pub use_test_images: bool,
    /// 自动轮换间隔（秒）。
    pub rotation_interval_secs: u64,
    /// Windows 命名管道名称。
    pub pipe_name: String,
    /// ONNX 模型目录（缺省直接查找可执行文件同级目录或其旁边的 `models/`）。
    pub models_dir: Option<PathBuf>,
    /// 推理设备选择：`auto`（自动显存判定 DirectML／CPU）、`directml`、`directml-fp32` 或 `cpu`。
    pub device: String,
    /// 姿态检测人物置信度阈值。
    pub score_threshold: f32,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            images_dir: None,
            test_images_dir: None,
            use_test_images: false,
            rotation_interval_secs: DEFAULT_ROTATION_INTERVAL_SECS,
            pipe_name: DEFAULT_PIPE_NAME.to_string(),
            models_dir: None,
            device: "auto".to_string(),
            score_threshold: DEFAULT_SCORE_THRESHOLD,
        }
    }
}

impl AppConfig {
    /// 返回规范化后的轮换间隔（至少 1 秒）。
    pub fn effective_rotation_secs(&self) -> u64 {
        self.rotation_interval_secs.max(1)
    }

    /// 返回实际使用的 ONNX 模型目录：优先显式配置，否则直接查找 exe 旁边。
    pub fn effective_models_dir(&self) -> PathBuf {
        if let Some(dir) = &self.models_dir {
            return dir.clone();
        }
        resolve_default_models_dir()
    }
}

fn has_model_files(dir: &Path) -> bool {
    dir.join("manifest.json").is_file() || dir.join("yolo26x-pose.onnx").is_file()
}

/// 默认模型目录解析：优先可执行文件同级目录，其次同级 `models/`，开发期兼容工作区 `release/`。
pub fn resolve_default_models_dir() -> PathBuf {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(Path::to_path_buf));

    if let Some(dir) = &exe_dir {
        if has_model_files(dir) {
            return dir.clone();
        }
        let nested = dir.join("models");
        if has_model_files(&nested) {
            return nested;
        }
    }

    if let Ok(cwd) = std::env::current_dir() {
        for candidate in [cwd.join("release"), cwd.join("models"), cwd] {
            if has_model_files(&candidate) {
                return candidate;
            }
        }
    }

    exe_dir.unwrap_or_else(|| PathBuf::from("."))
}

/// 返回服务运行根目录，支持 `SMART_BACKGROUND_HOME` 环境变量隔离。
pub fn home_dir() -> PathBuf {
    if let Ok(override_dir) = std::env::var("SMART_BACKGROUND_HOME") {
        let trimmed = override_dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".smart-background")
}

/// 返回默认配置文件路径。
pub fn default_config_path() -> PathBuf {
    if let Ok(override_path) = std::env::var("SMART_BACKGROUND_CONFIG") {
        let trimmed = override_path.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    home_dir().join("config.toml")
}

/// 返回默认日志目录。
pub fn logs_dir() -> PathBuf {
    home_dir().join("logs")
}

/// 读取配置文件；文件不存在时写入默认配置（仅首次只读参考旧 INI 中的图库目录）。
pub fn load_or_create_config(path: &Path) -> Result<AppConfig> {
    if path.exists() {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("读取配置文件失败：{}", path.display()))?;
        let config: AppConfig = toml::from_str(&raw)
            .with_context(|| format!("解析配置文件失败：{}", path.display()))?;
        return Ok(config);
    }

    let mut config = AppConfig::default();
    if let Some(legacy_dir) = read_legacy_ntemm_images_dir() {
        config.images_dir = Some(legacy_dir);
    }
    if let Err(error) = write_config_atomically(path, &config) {
        warn!("写入默认配置文件失败（将继续使用内存默认配置）：{error:#}");
    }
    Ok(config)
}

/// 以临时文件加原子替换的方式保存配置文件，避免写入中断导致文件损坏。
pub fn write_config_atomically(path: &Path, config: &AppConfig) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("创建配置目录失败：{}", parent.display()))?;
    }
    let body = format!(
        "# SmartBackground 独立背景服务配置\r\n{}",
        toml::to_string_pretty(config).context("序列化配置失败")?
    );
    let tmp_path = path.with_extension(format!("toml.{}.tmp", std::process::id()));
    fs::write(&tmp_path, body.as_bytes())
        .with_context(|| format!("写入临时配置失败：{}", tmp_path.display()))?;
    if let Err(error) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(error).with_context(|| format!("替换配置文件失败：{}", path.display()));
    }
    Ok(())
}

/// 首次初始化时只读参考 `~/.ntemm/NteModManager.ini` 中的图库目录，绝不修改旧文件。
fn read_legacy_ntemm_images_dir() -> Option<PathBuf> {
    let ini_path = dirs::home_dir()?.join(".ntemm").join("NteModManager.ini");
    let text = fs::read_to_string(ini_path).ok()?;
    let mut in_paths = false;
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            in_paths = line[1..line.len() - 1].trim().eq_ignore_ascii_case("Paths");
            continue;
        }
        if !in_paths {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        if key
            .trim()
            .eq_ignore_ascii_case("background_images_directory")
        {
            let cleaned = value.trim().trim_matches('"').trim();
            if !cleaned.is_empty() {
                return Some(PathBuf::from(cleaned));
            }
        }
    }
    None
}
