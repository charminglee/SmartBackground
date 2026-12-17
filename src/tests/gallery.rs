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
