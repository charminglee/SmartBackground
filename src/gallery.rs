//! 背景图库目录扫描与 EXIF 方向感知图像读取。

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use image::metadata::Orientation;
use image::{ImageDecoder, ImageReader, RgbImage};
use tracing::warn;

use crate::config::AppConfig;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct ImageKey {
    pub path: PathBuf,
    size: u64,
    modified: std::time::SystemTime,
}

impl ImageKey {
    pub fn read(path: &Path) -> std::io::Result<Self> {
        let metadata = path.metadata()?;
        Ok(Self {
            path: std::path::absolute(path)?,
            size: metadata.len(),
            modified: metadata.modified()?,
        })
    }

    pub fn stamp(&self) -> String {
        format!("{}:{:?}", self.size, self.modified)
    }
}

fn is_supported_image(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|value| value.to_str()) else {
        return false;
    };
    matches!(ext.to_ascii_lowercase().as_str(), "jpg" | "jpeg" | "png")
}

fn collect_flat_images(root: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(root) else {
        return Vec::new();
    };
    let mut images = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file() && is_supported_image(&path) {
            images.push(path);
        }
    }
    images.sort();
    images
}

fn collect_from_images_dir(root: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(root) else {
        warn!("无法读取背景图目录：{}", root.display());
        return Vec::new();
    };

    let mut numeric_dirs = Vec::new();
    let mut flat_images = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if path.is_dir()
            && !name_str.is_empty()
            && name_str.bytes().all(|byte| byte.is_ascii_digit())
        {
            numeric_dirs.push(path);
        } else if path.is_file() && is_supported_image(&path) {
            flat_images.push(path);
        }
    }

    if !numeric_dirs.is_empty() {
        numeric_dirs.sort();
        let mut images = Vec::new();
        for dir in numeric_dirs {
            images.extend(collect_flat_images(&dir));
        }
        images.sort();
        return images;
    }

    flat_images.sort();
    flat_images
}

/// 收集配置对应的全部可用背景图片路径。
pub fn collect_images(config: &AppConfig) -> Vec<PathBuf> {
    if config.use_test_images
        && let Some(test_dir) = &config.test_images_dir
    {
        let test_images = collect_flat_images(test_dir);
        if !test_images.is_empty() {
            return test_images;
        }
        warn!(
            "测试图片模式已开启，但 {} 中没有可用的 jpg/png 图片，将回退到常规图库",
            test_dir.display()
        );
    }

    let Some(images_dir) = &config.images_dir else {
        return Vec::new();
    };
    let images = collect_from_images_dir(images_dir);
    if images.is_empty() {
        warn!(
            "背景图目录中没有可用的 jpg/jpeg/png 图片：{}",
            images_dir.display()
        );
    }
    images
}

fn swaps_dimensions(orientation: Orientation) -> bool {
    matches!(
        orientation,
        Orientation::Rotate90
            | Orientation::Rotate270
            | Orientation::Rotate90FlipH
            | Orientation::Rotate270FlipH
    )
}

/// 读取应用 EXIF 方向后的图像像素尺寸，无需解码整张位图。
pub fn probe_oriented_dimensions(path: &Path) -> Result<(u32, u32)> {
    let reader = ImageReader::open(path)
        .with_context(|| format!("打开图片失败：{}", path.display()))?
        .with_guessed_format()
        .with_context(|| format!("识别图片格式失败：{}", path.display()))?;
    let mut decoder = reader
        .into_decoder()
        .with_context(|| format!("创建图片解码器失败：{}", path.display()))?;
    let (width, height) = decoder.dimensions();
    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    if swaps_dimensions(orientation) {
        Ok((height, width))
    } else {
        Ok((width, height))
    }
}

/// 解码图片并统一应用 EXIF 方向，返回 RGB8 像素缓冲。
pub fn load_oriented_rgb(path: &Path) -> Result<RgbImage> {
    let reader = ImageReader::open(path)
        .with_context(|| format!("打开图片失败：{}", path.display()))?
        .with_guessed_format()
        .with_context(|| format!("识别图片格式失败：{}", path.display()))?;
    let mut decoder = reader
        .into_decoder()
        .with_context(|| format!("创建图片解码器失败：{}", path.display()))?;
    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let mut dynamic = image::DynamicImage::from_decoder(decoder)
        .with_context(|| format!("解码图片像素失败：{}", path.display()))?;
    dynamic.apply_orientation(orientation);
    Ok(dynamic.into_rgb8())
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Rgb};

    fn write_sample_png(path: &Path, width: u32, height: u32) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        let image: RgbImage = ImageBuffer::from_pixel(width, height, Rgb([120, 80, 60]));
        image.save(path).unwrap();
    }

    #[test]
    fn collects_numeric_subdirectories_and_falls_back_to_flat() {
        let temp = tempfile::tempdir().unwrap();
        write_sample_png(&temp.path().join("1").join("a.png"), 32, 24);
        write_sample_png(&temp.path().join("20").join("b.jpg"), 40, 20);
        write_sample_png(&temp.path().join("ignored").join("c.png"), 16, 16);

        let config = AppConfig {
            images_dir: Some(temp.path().to_path_buf()),
            ..AppConfig::default()
        };
        let found = collect_images(&config);
        assert_eq!(found.len(), 2);

        let flat = tempfile::tempdir().unwrap();
        write_sample_png(&flat.path().join("root.png"), 64, 36);
        let flat_config = AppConfig {
            images_dir: Some(flat.path().to_path_buf()),
            ..AppConfig::default()
        };
        let flat_found = collect_images(&flat_config);
        assert_eq!(flat_found.len(), 1);
        assert_eq!(probe_oriented_dimensions(&flat_found[0]).unwrap(), (64, 36));
    }
}
