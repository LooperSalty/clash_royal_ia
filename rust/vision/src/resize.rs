//! Pillow's bilinear resize, bit for bit.
//!
//! BuildABot's card pictures were measured with it: OpenCV's changed the hand
//! that was read on 5% of our frames (2026-12-27).

const BITS: u32 = 22;

/// For each output position: where its input pixels start, and their weights.
fn weights(input: usize, output: usize) -> Vec<(usize, Vec<i32>)> {
    let scale = input as f64 / output as f64;
    let filter_scale = scale.max(1.0);
    (0..output)
        .map(|i| {
            let centre = (i as f64 + 0.5) * scale;
            let low = ((centre - filter_scale + 0.5) as i64).max(0) as usize;
            let high = ((centre + filter_scale + 0.5) as i64).min(input as i64) as usize;
            let raw: Vec<f64> = (low..high)
                .map(|x| (1.0 - ((x as f64 - centre + 0.5) / filter_scale).abs()).max(0.0))
                .collect();
            let total: f64 = raw.iter().sum();
            (low, raw.iter().map(|w| (0.5 + w / total * f64::from(1 << BITS)) as i32).collect())
        })
        .collect()
}

fn clip(sum: i32) -> u8 {
    (sum >> BITS).clamp(0, 255) as u8
}

/// `pixels`: RGB rows of `width`; returns RGB rows of `out_width`.
pub fn bilinear(pixels: &[u8], width: usize, out_width: usize, out_height: usize) -> Vec<u8> {
    let height = pixels.len() / (width * 3);
    let half = 1 << (BITS - 1);
    let mut lines = vec![0u8; height * out_width * 3];
    let across = weights(width, out_width);
    crate::in_bands(&mut lines, out_width * 3, |from, band| {
        let rows = pixels[from / (out_width * 3) * width * 3..].chunks_exact(width * 3);
        for (line, row) in band.chunks_exact_mut(out_width * 3).zip(rows) {
            for (out, (start, ks)) in line.chunks_exact_mut(3).zip(&across) {
                let mut sums = [half; 3];
                for (k, p) in ks.iter().zip(row[start * 3..].chunks_exact(3)) {
                    for c in 0..3 {
                        sums[c] += i32::from(p[c]) * k;
                    }
                }
                for c in 0..3 {
                    out[c] = clip(sums[c]);
                }
            }
        }
    });
    let mut out = vec![0u8; out_height * out_width * 3];
    let mut sums = vec![half; out_width * 3];
    for (line, (start, ks)) in out.chunks_exact_mut(out_width * 3).zip(weights(height, out_height)) {
        sums.fill(half);
        for (k, row) in ks.iter().zip(lines[start * out_width * 3..].chunks_exact(out_width * 3)) {
            for (sum, &p) in sums.iter_mut().zip(row) {
                *sum += i32::from(p) * k;
            }
        }
        for (o, &sum) in line.iter_mut().zip(&sums) {
            *o = clip(sum);
        }
    }
    out
}
