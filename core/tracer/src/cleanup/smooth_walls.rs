//! Edge-preserving 3×3 majority mode smoothing strictly inside closed ink walls.

use trace::TRANSPARENT;

use super::ink_gaps::close_ink_gaps_mask;

/// Applies an edge-preserving 3×3 majority mode smoothing pass strictly inside closed ink
/// walls, eliminating ragged 1–2px sawtooth jaggies on flat fills and highlight contours
/// without blurring across outlines or losing pure white specular dots.
pub(crate) fn smooth_region_labels_inside_walls(
    flat_rgba: &mut [u8],
    ink_rgba: &[u8],
    w: usize,
    h: usize,
    colors: u32,
) -> usize {
    let n = w * h;
    if w < 3 || h < 3 || flat_rgba.len() != n * 4 || ink_rgba.len() != n * 4 || colors < 3 {
        return 0;
    }
    let params = trace::TraceParams {
        mode: trace::Mode::Color,
        palette: trace::Palette::Limited,
        colors: colors.max(22),
        ..trace::TraceParams::default()
    };
    let Ok(raster) = trace::Raster::new(w as u32, h as u32, flat_rgba.to_vec()) else {
        return 0;
    };
    let q = trace::quantize(&raster, &params);
    let wall = close_ink_gaps_mask(ink_rgba, w, h, 175.0);
    let k = q.palette.len();
    let luma = |c: [u8; 3]| -> f64 { 0.299 * c[0] as f64 + 0.587 * c[1] as f64 + 0.114 * c[2] as f64 };

    let mut changed = 0usize;
    let mut updates: Vec<(usize, [u8; 3])> = Vec::new();
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let i = y * w + x;
            if wall[i] {
                continue;
            }
            let cur = q.labels[i];
            if cur == TRANSPARENT || (cur as usize) >= k {
                continue;
            }
            // Never erode pure white specular highlights.
            if luma(q.palette[cur as usize]) >= 244.0 {
                continue;
            }
            let mut votes: [(u16, u8); 9] = [(TRANSPARENT, 0); 9];
            let mut vlen = 0usize;
            let mut non_wall = 0u8;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let ni = ((y as i32 + dy) as usize) * w + ((x as i32 + dx) as usize);
                    if wall[ni] {
                        continue;
                    }
                    let nl = q.labels[ni];
                    if nl == TRANSPARENT || (nl as usize) >= k {
                        continue;
                    }
                    non_wall += 1;
                    if let Some(slot) = votes[..vlen].iter_mut().find(|(lbl, _)| *lbl == nl) {
                        slot.1 += 1;
                    } else if vlen < votes.len() {
                        votes[vlen] = (nl, 1);
                        vlen += 1;
                    }
                }
            }
            if non_wall < 6 {
                continue;
            }
            let Some(&(best_lbl, best_cnt)) = votes[..vlen].iter().max_by_key(|(_, c)| *c) else {
                continue;
            };
            // Strict super-majority required so real edges & curves stay sharp.
            if best_lbl != cur && best_cnt >= 6 && (best_cnt as u16) * 10 >= (non_wall as u16) * 7 {
                updates.push((i, q.palette[best_lbl as usize]));
            }
        }
    }
    for (i, rgb) in updates {
        let p = i * 4;
        flat_rgba[p] = rgb[0];
        flat_rgba[p + 1] = rgb[1];
        flat_rgba[p + 2] = rgb[2];
        changed += 1;
    }
    changed
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smooth_region_labels_removes_1px_jag_inside_wall() {
        let (w, h) = (24usize, 24usize);
        let mut flat = vec![200u8; w * h * 4];
        let mut ink = vec![255u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * 4;
                flat[p] = 240;
                flat[p + 1] = 180;
                flat[p + 2] = 80;
                flat[p + 3] = 255;
                if x == 0 || x == w - 1 || y == 0 || y == h - 1 {
                    ink[p] = 0;
                    ink[p + 1] = 0;
                    ink[p + 2] = 0;
                }
            }
        }
        // Single ragged dark-gold jag pixel at (10, 10) surrounded by 8 uniform gold neighbors
        let pj = (10 * w + 10) * 4;
        flat[pj] = 180;
        flat[pj + 1] = 110;
        flat[pj + 2] = 40;
        let changed = smooth_region_labels_inside_walls(&mut flat, &ink, w, h, 8);
        assert_eq!(changed, 1);
        assert_eq!(&flat[pj..pj + 3], &[240, 180, 80]);
    }
}
