//! The level plates of `scripts/brain/plates.py`: same rules, same answers.

const SIDE: (f64, f64) = (15.0, 40.0);
const LONGEST: f64 = 150.0;
const DIGIT: (f64, f64) = (0.10, 0.45);
const CENTRED: f64 = 0.17;
const COVERED: f64 = 0.30;
const ARENA: (f64, f64) = (170.0, 1440.0);

pub type Plate = (i32, i32, i32, i32);

#[inline(always)]
fn is_red(r: u8, g: u8, b: u8) -> bool {
    // `&`, not `&&`: no branch, so the compiler can vectorise the whole row.
    (r > 150) & (g < 75) & (b < 115) & (r as i16 - g as i16 > 95) & (r as i16 - b as i16 > 65)
}

#[inline(always)]
fn is_blue(r: u8, g: u8, b: u8) -> bool {
    (r >= 45) & (r <= 102) & (g >= 125) & (g <= 198) & (b >= 170)
}

/// (x, y, width, height) of each plate in an RGB frame of `width` pixels a row.
pub fn find(pixels: &[u8], width: usize, ours: bool) -> Vec<Plate> {
    let scale = width as f64 / 1080.0;
    let height = pixels.len() / (width * 3);
    let first = ((ARENA.0 * scale) as usize).min(height);
    let last = (((ARENA.1 + SIDE.1) * scale) as usize).min(height);
    let rows = &pixels[first * width * 3..last * width * 3];
    let mut mask = vec![0u8; rows.len() / 3];
    if mask.is_empty() {
        return Vec::new();
    }
    crate::in_bands(&mut mask, width, |start, band| {
        let colours = rows[start * 3..].chunks_exact(3);
        if ours {
            band.iter_mut().zip(colours).for_each(|(out, p)| *out = is_blue(p[0], p[1], p[2]) as u8);
        } else {
            band.iter_mut().zip(colours).for_each(|(out, p)| *out = is_red(p[0], p[1], p[2]) as u8);
        }
    });
    let picture = Picture { rows, mask: &mask, width };
    shapes(&mask, width)
        .into_iter()
        .filter_map(|(x0, y0, x1, y1)| {
            let (w, h) = (x1 - x0 + 1, y1 - y0 + 1);
            let (wide, high) = (w as f64, h as f64);
            if !(SIDE.0 * scale <= high && high <= SIDE.1 * scale && 0.7 * high <= wide && wide <= LONGEST * scale) {
                return None;
            }
            // A hurt unit's health bar touches its plate: the plate is the left square.
            let w = w.min(h);
            (picture.covered(x0, y0, w, h) && picture.has_digit(x0, y0, w, h))
                .then_some((x0 as i32, (y0 + first) as i32, w as i32, h as i32))
        })
        .collect()
}

struct Picture<'a> {
    rows: &'a [u8],
    mask: &'a [u8],
    width: usize,
}

impl Picture<'_> {
    fn covered(&self, x: usize, y: usize, w: usize, h: usize) -> bool {
        let on: usize = (y..y + h).map(|r| self.mask[r * self.width + x..][..w].iter().map(|&m| m as usize).sum::<usize>()).sum();
        on as f64 * 255.0 / (w * h) as f64 >= COVERED * 255.0
    }

    /// A bright digit in the middle, and none of it on the rim.
    fn has_digit(&self, x: usize, y: usize, w: usize, h: usize) -> bool {
        if w < 2 || h < 2 {
            return false;
        }
        let bright = |r: usize, c: usize| {
            let p = &self.rows[((y + r) * self.width + x + c) * 3..];
            p[0] > 190 && p[1] > 165
        };
        let (mut count, mut sum_x, mut sum_y, mut top, mut bottom) = (0usize, 0usize, 0usize, h, 0usize);
        for r in 0..h {
            for c in 0..w {
                if bright(r, c) {
                    count += 1;
                    sum_x += c;
                    sum_y += r;
                    top = top.min(r);
                    bottom = bottom.max(r);
                }
            }
        }
        let share = count as f64 / (w * h) as f64;
        if !(DIGIT.0 <= share && share <= DIGIT.1) {
            return false;
        }
        // The rim as Python joins it: two top rows, two bottom rows, two left columns.
        let on = |r: usize, c: usize| bright(r, c) as usize;
        let rim: usize = [0, 1, h - 2, h - 1].iter().map(|&r| (0..w).map(|c| on(r, c)).sum::<usize>()).sum::<usize>()
            + (0..h).map(|r| on(r, 0) + on(r, 1)).sum::<usize>();
        let (count, wide, high) = (count as f64, w as f64, h as f64);
        (rim as f64) / ((4 * w + 2 * h) as f64) < 0.15
            && (sum_x as f64 / count / wide - 0.5).abs() <= CENTRED
            && (sum_y as f64 / count / high - 0.5).abs() <= CENTRED
            && (bottom - top) as f64 >= 0.35 * high
    }
}

/// Bounding boxes (x0, y0, x1, y1) of the mask's shapes, corners touching included.
fn shapes(mask: &[u8], width: usize) -> Vec<(usize, usize, usize, usize)> {
    let mut parent: Vec<u32> = Vec::new();
    let mut boxes: Vec<(usize, usize, usize, usize)> = Vec::new();
    fn root(parent: &mut [u32], mut i: u32) -> u32 {
        while parent[i as usize] != i {
            parent[i as usize] = parent[parent[i as usize] as usize];
            i = parent[i as usize];
        }
        i
    }
    let (mut above, mut here): (Vec<(usize, usize, u32)>, Vec<(usize, usize, u32)>) = (Vec::new(), Vec::new());
    for (y, row) in mask.chunks_exact(width).enumerate() {
        here.clear();
        let (mut x, mut next) = (0, 0);
        while x < width {
            // Most rows are empty: skip eight pixels at a time.
            if row[x] == 0 {
                x += 1;
                while x + 8 <= width && row[x..x + 8] == [0; 8] {
                    x += 8;
                }
                continue;
            }
            let start = x;
            while x < width && row[x] != 0 {
                x += 1;
            }
            let end = x - 1;
            while next < above.len() && above[next].1 + 1 < start {
                next += 1;
            }
            let mut label = None;
            let mut k = next;
            while k < above.len() && above[k].0 <= end + 1 {
                let other = root(&mut parent, above[k].2);
                label = Some(match label {
                    None => other,
                    Some(mine) if mine == other => mine,
                    Some(mine) => {
                        let (low, high): (u32, u32) = if mine < other { (mine, other) } else { (other, mine) };
                        parent[high as usize] = low;
                        let (a, b) = (boxes[low as usize], boxes[high as usize]);
                        boxes[low as usize] = (a.0.min(b.0), a.1.min(b.1), a.2.max(b.2), a.3.max(b.3));
                        low
                    }
                });
                k += 1;
            }
            let label = label.unwrap_or_else(|| {
                parent.push(parent.len() as u32);
                boxes.push((start, y, end, y));
                parent.len() as u32 - 1
            });
            let b = &mut boxes[label as usize];
            *b = (b.0.min(start), b.1, b.2.max(end), y);
            here.push((start, end, label));
        }
        std::mem::swap(&mut above, &mut here);
    }
    (0..parent.len()).filter(|&i| parent[i] == i as u32).map(|i| boxes[i]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(x: usize, y: usize, size: usize, bar: usize, digit: bool, colour: [u8; 3]) -> Vec<u8> {
        let mut pixels = [150u8, 200, 230].repeat(1080 * 1920);
        let mut paint = |x0: usize, x1: usize, y0: usize, y1: usize, c: [u8; 3]| {
            for r in y0..y1 {
                for col in x0..x1 {
                    pixels[(r * 1080 + col) * 3..][..3].copy_from_slice(&c);
                }
            }
        };
        paint(x, x + size, y, y + size, colour);
        paint(x + size, x + size + bar, y + size / 4, y + 3 * size / 4, colour);
        if digit {
            paint(x + 3 * size / 8, x + 5 * size / 8, y + size / 4, y + 3 * size / 4, [255; 3]);
        }
        pixels
    }

    #[test]
    fn a_plate_is_red_with_a_white_digit() {
        let red = [205, 30, 70];
        assert_eq!(find(&frame(325, 470, 26, 0, true, red), 1080, false), vec![(325, 470, 26, 26)]);
        assert_eq!(find(&frame(325, 470, 26, 80, true, red), 1080, false), vec![(325, 470, 26, 26)]);
        assert!(find(&frame(325, 470, 26, 0, false, red), 1080, false).is_empty());
        assert!(find(&frame(325, 470, 60, 0, true, red), 1080, false).is_empty());
        assert!(find(&frame(325, 470, 26, 0, true, [60, 150, 235]), 1080, false).is_empty());
    }

    #[test]
    fn shapes_meeting_lower_down_are_one() {
        // a V, then a lone pixel
        let mask = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1];
        assert_eq!(shapes(&mask, 7), vec![(0, 0, 4, 2), (6, 2, 6, 2)]);
    }
}
