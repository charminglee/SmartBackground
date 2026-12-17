use super::*;
use image::{Rgb, imageops};

#[test]
fn matches_triangle_for_full_and_center_crops() {
    let rgb = RgbImage::from_fn(997, 701, |x, y| {
        Rgb([(x * y) as u8, (x + y * 3) as u8, (x ^ y) as u8])
    });
    for (source, scaled, output) in [
        ((0, 0, 997, 701), (640, 450), (640, 450)),
        ((8, 21, 377, 633), (256, 430), (224, 224)),
        ((3, 9, 53, 17), (798, 256), (224, 224)),
        ((4, 0, 1, 7), (256, 1792), (224, 224)),
    ] {
        let (x, y, w, h) = source;
        let crop = imageops::crop_imm(&rgb, x, y, w, h).to_image();
        let resized = imageops::resize(&crop, scaled.0, scaled.1, imageops::FilterType::Triangle);
        let expected = imageops::crop_imm(
            &resized,
            (scaled.0 - output.0) / 2,
            (scaled.1 - output.1) / 2,
            output.0,
            output.1,
        );
        let actual = resize_center(&rgb, source, scaled, output);
        assert!(actual == expected.to_image(), "{source:?}");
    }
}
