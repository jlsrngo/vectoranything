//! Absorbs irregular minority color smears and confetti specks bounded by ink walls.

use std::collections::{HashMap, VecDeque};

use trace::TRANSPARENT;

use super::color_math::{rgb_dist, same_hue_family};
use super::ink_merge::merge_dirty_ink_and_twin_swatches;

/// Absorbs irregular minority color smears (e.g. a stray maroon patch inside a pink-red dot,
/// a tiny blue dot beside white cap hatching, or an orange smear inside a tan stem) using the
/// separated `ink_rgba` mask as hard region walls.
///
/// Safety rules preserve real features:
/// - **Never** crosses dark ink walls (`ink_luma < 140`).
/// - **Never** absorbs pure white specular highlights (`luma >= 245`).
/// - **Close-hue smear rule:** minority patch (`<= 1,800 px` scaled to res) whose non-ink border
///   is dominated (`>= 68%`) by a single neighbor swatch with `rgb_dist <= 68` merges into it.
/// - **Tiny confetti rule:** very small patch (`<= 180 px` scaled to res) surrounded (`>= 72%`)
///   by a single neighbor swatch merges into it regardless of hue.
///
/// Mutates `flat_rgba` in place and returns the number of absorbed patches.
pub(crate) fn absorb_stray_islands_in_ink_regions(
    flat_rgba: &mut [u8],
    ink_rgba: &[u8],
    w: usize,
    h: usize,
    colors: u32,
) -> usize {
    let n = w * h;
    if n == 0 || flat_rgba.len() != n * 4 || ink_rgba.len() != n * 4 || colors < 3 {
        return 0;
    }

    let params = trace::TraceParams {
        mode: trace::Mode::Color,
        palette: trace::Palette::Limited,
        colors: colors.max(22), // keep rare bright accents (e.g. yellow sparkle stars) in palette
        ..trace::TraceParams::default()
    };
    let Ok(raster) = trace::Raster::new(w as u32, h as u32, flat_rgba.to_vec()) else {
        return 0;
    };
    let mut q = trace::quantize(&raster, &params);
    merge_dirty_ink_and_twin_swatches(&mut q);
    let k = q.palette.len();
    if k < 2 {
        return 0;
    }

    // Build hard ink wall mask from separated ink layer (includes soft AA ink edges).
    let mut is_wall = vec![false; n];
    for i in 0..n {
        let p = i * 4;
        let lum = 0.299 * ink_rgba[p] as f32 + 0.587 * ink_rgba[p + 1] as f32 + 0.114 * ink_rgba[p + 2] as f32;
        is_wall[i] = lum < 175.0;
    }

    let area_scale = (n as f64 / (1472.0 * 1970.0)).clamp(0.25, 4.0);
    let max_smear_area = (1800.0 * area_scale).round() as usize;
    let max_speck_area = (180.0 * area_scale).round() as usize;

    let luma_u8 = |c: [u8; 3]| -> f64 { 0.299 * c[0] as f64 + 0.587 * c[1] as f64 + 0.114 * c[2] as f64 };
    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    let mut comp = Vec::new();
    let mut absorbed = 0usize;

    for start in 0..n {
        let lbl = q.labels[start];
        if visited[start] || is_wall[start] || lbl == TRANSPARENT || (lbl as usize) >= k {
            continue;
        }
        visited[start] = true;
        comp.clear();
        queue.push_back(start);

        let mut border_counts: HashMap<u16, usize> = HashMap::new();
        let mut total_border = 0usize;

        while let Some(i) = queue.pop_front() {
            comp.push(i);
            let (x, y) = (i % w, i / w);
            let nbrs = [
                (x > 0).then(|| i - 1),
                (x + 1 < w).then(|| i + 1),
                (y > 0).then(|| i - w),
                (y + 1 < h).then(|| i + w),
            ];
            for nb in nbrs.into_iter().flatten() {
                if is_wall[nb] {
                    continue;
                }
                let nl = q.labels[nb];
                if nl == lbl {
                    if !visited[nb] {
                        visited[nb] = true;
                        queue.push_back(nb);
                    }
                } else if nl != TRANSPARENT && (nl as usize) < k {
                    *border_counts.entry(nl).or_insert(0) += 1;
                    total_border += 1;
                }
            }
        }

        let area = comp.len();
        if area == 0 || area > max_smear_area || total_border == 0 {
            continue;
        }
        let c_self = q.palette[lbl as usize];
        // Never erase pure white specular highlights (eyes, nose shine, glove).
        if luma_u8(c_self) >= 245.0 {
            continue;
        }

        let Some((&dom_lbl, &dom_cnt)) = border_counts.iter().max_by_key(|(_, c)| *c) else {
            continue;
        };
        let c_dom = q.palette[dom_lbl as usize];
        let dist = rgb_dist(
            [c_self[0] as f64, c_self[1] as f64, c_self[2] as f64],
            [c_dom[0] as f64, c_dom[1] as f64, c_dom[2] as f64],
        );

        let is_speck = area <= max_speck_area && dom_cnt * 100 >= total_border * 72;
        // Hue-aware smear check: erases same-hue smears (maroon<->red d=65 Δh=2°, gold<->orange d=36)
        // and pale smears on pure white (d=64), while sparing distinct-hue accents like yellow stars vs orange (Δh=21°).
        let is_close_smear = dom_cnt * 100 >= total_border * 68
            && (dist <= 42.0
                || (luma_u8(c_dom) >= 245.0 && dist <= 72.0)
                || (dist <= 75.0 && same_hue_family(c_self, c_dom, 14.0)));

        if is_speck || is_close_smear {
            for &idx in &comp {
                let p = idx * 4;
                flat_rgba[p] = c_dom[0];
                flat_rgba[p + 1] = c_dom[1];
                flat_rgba[p + 2] = c_dom[2];
                q.labels[idx] = dom_lbl;
            }
            absorbed += 1;
        }
    }

    absorbed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absorbs_stray_maroon_smear_and_blue_speck_but_keeps_white_highlight() {
        let (w, h) = (48usize, 48usize);
        let mut flat = vec![255u8; w * h * 4];
        let mut ink = vec![255u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * 4;
                // Black ink border framing the cell
                if x < 2 || x >= w - 2 || y < 2 || y >= h - 2 {
                    ink[p] = 0;
                    ink[p + 1] = 0;
                    ink[p + 2] = 0;
                }
                // Fill entire interior with pink-red (#c93557)
                if x >= 2 && x < w - 2 && y >= 2 && y < h - 2 {
                    flat[p] = 201;
                    flat[p + 1] = 53;
                    flat[p + 2] = 87;
                }
            }
        }
        // Stray maroon smear (close hue, small rectangle) at (20..26, 6..10)
        for y in 6..10 {
            for x in 20..26 {
                let p = (y * w + x) * 4;
                flat[p] = 163;
                flat[p + 1] = 46;
                flat[p + 2] = 75;
            }
        }
        // Tiny blue confetti dot (2x2) at (10..12, 10..12)
        for y in 10..12 {
            for x in 10..12 {
                let p = (y * w + x) * 4;
                flat[p] = 100;
                flat[p + 1] = 140;
                flat[p + 2] = 220;
            }
        }
        // Pure white specular highlight (4x4) at (30..34, 30..34)
        for y in 30..34 {
            for x in 30..34 {
                let p = (y * w + x) * 4;
                flat[p] = 255;
                flat[p + 1] = 255;
                flat[p + 2] = 255;
            }
        }
        let n_abs = absorb_stray_islands_in_ink_regions(&mut flat, &ink, w, h, 8);
        assert!(n_abs >= 2, "expected maroon smear & blue speck absorbed, got {n_abs}");
        // Maroon smear replaced with pink-red
        let pm = (7 * w + 22) * 4;
        assert_eq!(&flat[pm..pm + 3], &[201, 53, 87]);
        // Blue speck replaced with pink-red
        let pb = (11 * w + 11) * 4;
        assert_eq!(&flat[pb..pb + 3], &[201, 53, 87]);
        // Pure white highlight MUST remain white!
        let pw = (32 * w + 32) * 4;
        assert_eq!(&flat[pw..pw + 3], &[255, 255, 255]);
    }

}
