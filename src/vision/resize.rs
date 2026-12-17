//! 按原 Triangle 核的采样顺序处理 RGB，朝向模型仅生成中心裁剪范围内的像素。

use image::RgbImage;
use rayon::prelude::*;

struct Tap {
    offset: usize,
    weights: Vec<f32>,
}

fn taps(input: u32, scaled: u32, output: u32) -> Vec<Tap> {
    let ratio = input as f32 / scaled as f32;
    let radius = ratio.max(1.0);
    let start = (scaled - output) / 2;
    (start..start + output)
        .map(|i| {
            let center = (i as f32 + 0.5) * ratio;
            let left = ((center - radius).floor() as u32).min(input - 1);
            let right = ((center + radius).ceil() as u32).clamp(left + 1, input);
            let mut weights: Vec<_> = (left..right)
                .map(|x| (1.0 - ((x as f32 - (center - 0.5)) / radius).abs()).max(0.0))
                .collect();
            let total: f32 = weights.iter().sum();
            for w in &mut weights {
                *w /= total;
            }
            Tap {
                offset: left as usize,
                weights,
            }
        })
        .collect()
}

pub(super) fn resize_center(
    rgb: &RgbImage,
    source: (u32, u32, u32, u32),
    scaled: (u32, u32),
    output: (u32, u32),
) -> RgbImage {
    let (x, y, w, h) = source;
    let xs = taps(w, scaled.0, output.0);
    let ys = taps(h, scaled.1, output.1);
    let stride = rgb.width() as usize * 3;
    let base = y as usize * stride + x as usize * 3;
    let mut result = RgbImage::new(output.0, output.1);
    result
        .par_chunks_mut(output.0 as usize * 3)
        .zip(ys.par_iter())
        .with_min_len(16)
        .for_each_init(
            || vec![0.0f32; w as usize * 3],
            |line, (row, vertical)| {
                line.fill(0.0);
                for (dy, &weight) in vertical.weights.iter().enumerate() {
                    if weight == 0.0 {
                        continue;
                    }
                    let start = base + (vertical.offset + dy) * stride;
                    let src = &rgb.as_raw()[start..start + line.len()];
                    for (v, &byte) in line.iter_mut().zip(src) {
                        *v += byte as f32 * weight;
                    }
                }
                for (pixel, tap) in row.as_chunks_mut::<3>().0.iter_mut().zip(&xs) {
                    let mut channels = [0.0f32; 3];
                    let start = tap.offset * 3;
                    for (rgb, &weight) in line[start..start + tap.weights.len() * 3]
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .zip(&tap.weights)
                    {
                        for c in 0..3 {
                            channels[c] += rgb[c] * weight;
                        }
                    }
                    for c in 0..3 {
                        pixel[c] = channels[c].round() as u8;
                    }
                }
            },
        );
    result
}

#[cfg(test)]
mod tests {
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
            let resized =
                imageops::resize(&crop, scaled.0, scaled.1, imageops::FilterType::Triangle);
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
}
