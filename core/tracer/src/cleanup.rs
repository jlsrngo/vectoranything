//! Post-quantization anti-aliasing sliver & false-hue absorber for limited-color tracing.
//!
//! Eliminates two common raster-to-vector artifacts without blurring crisp artwork:
//! 1. **Thin AA slivers / "worms"**: 1–2px ribbons along color edges whose color lies
//!    linearly between two neighboring palette colors (e.g. brown worms along orange/black).
//! 2. **False-hue cross-hatching / shadow specks**: small patches where dense dark hatching
//!    mixes with a base fill (e.g. black + green or black + skin/white) and gets mis-quantized
//!    to an unrelated palette swatch (e.g. eye-blue or shoe-brown).

use std::collections::{HashMap, VecDeque};

use trace::{Quantized, TRANSPARENT};

/// Absorbs thin AA slivers and false-hue mixed-pixel patches into their true neighboring
/// palette colors using original RGB pixel values as ground truth.
///
/// Returns the number of absorbed components.
pub(crate) fn absorb_slivers_and_false_hues(
    q: &mut Quantized,
    orig_rgba: &[u8],
    w: usize,
    h: usize,
) -> usize {
    let n = w * h;
    if n == 0 || q.labels.len() != n || orig_rgba.len() < n * 4 || q.palette.len() < 3 {
        return 0;
    }

    // Scale area caps with image resolution so 1x (~0.7 MP) and 2x (~2.9 MP) behave consistently.
    let area_scale = (n as f64 / (736.0 * 985.0)).clamp(0.4, 4.0);
    let max_sliver_area = (180.0 * area_scale).round() as usize;
    let max_false_hue_area = (140.0 * area_scale).round() as usize;

    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    let mut comp = Vec::new();
    let mut absorbed = 0usize;

    let palette_rgb = |l: u16| -> [f64; 3] {
        let c = q.palette[l as usize];
        [c[0] as f64, c[1] as f64, c[2] as f64]
    };

    for start in 0..n {
        let lbl = q.labels[start];
        if visited[start] || lbl == TRANSPARENT {
            continue;
        }
        visited[start] = true;
        comp.clear();
        queue.push_back(start);

        let mut interior = 0usize;
        let mut border_counts: HashMap<u16, usize> = HashMap::new();
        let mut sum_rgb = [0.0f64; 3];

        while let Some(i) = queue.pop_front() {
            comp.push(i);
            let p = i * 4;
            sum_rgb[0] += orig_rgba[p] as f64;
            sum_rgb[1] += orig_rgba[p + 1] as f64;
            sum_rgb[2] += orig_rgba[p + 2] as f64;

            let (x, y) = (i % w, i / w);
            let mut same_nbrs = 0u8;
            let nbrs = [
                (x > 0).then(|| i - 1),
                (x + 1 < w).then(|| i + 1),
                (y > 0).then(|| i - w),
                (y + 1 < h).then(|| i + w),
            ];
            for nb in nbrs.into_iter().flatten() {
                let nl = q.labels[nb];
                if nl == lbl {
                    same_nbrs += 1;
                    if !visited[nb] {
                        visited[nb] = true;
                        queue.push_back(nb);
                    }
                } else if nl != TRANSPARENT {
                    *border_counts.entry(nl).or_insert(0) += 1;
                }
            }
            if same_nbrs == 4 {
                interior += 1;
            }
        }

        let area = comp.len();
        if area == 0 || area > max_sliver_area {
            continue;
        }

        // Never absorb true dark ink (outlines, fine hatching strokes, small black text).
        let c_self = palette_rgb(lbl);
        let luma_self = 0.299 * c_self[0] + 0.587 * c_self[1] + 0.114 * c_self[2];
        if luma_self < 42.0 {
            continue;
        }

        let is_thin_sliver = interior * 5 <= area;
        let is_small_patch = area <= max_false_hue_area && interior * 2 <= area;
        if !is_thin_sliver && !is_small_patch {
            continue;
        }

        let mut nbr_list: Vec<(u16, usize)> = border_counts.into_iter().collect();
        nbr_list.sort_by(|a, b| b.1.cmp(&a.1));
        if nbr_list.len() < 2 {
            continue;
        }

        let inv_area = 1.0 / area as f64;
        let orig_mean = [
            sum_rgb[0] * inv_area,
            sum_rgb[1] * inv_area,
            sum_rgb[2] * inv_area,
        ];
        let dist_orig_to_self = rgb_dist(orig_mean, c_self);

        let top_k = nbr_list.len().min(4);
        let mut best_pair: Option<(u16, u16)> = None;
        let mut best_score = f64::INFINITY;

        for i in 0..top_k {
            for j in (i + 1)..top_k {
                let (a, b) = (nbr_list[i].0, nbr_list[j].0);
                let (ca, cb) = (palette_rgb(a), palette_rgb(b));
                let seg_len = rgb_dist(ca, cb);
                if seg_len < 30.0 {
                    continue;
                }

                // Check 1: thin AA sliver where either the palette swatch OR original mean
                // sits tightly along the A <-> B mixing segment (both relative & absolute RGB).
                if is_thin_sliver {
                    if let Some(off_self) = segment_offset(c_self, ca, cb, seg_len) {
                        let ratio = off_self / seg_len;
                        if off_self <= 32.0 && ratio < 0.24 && ratio < best_score {
                            best_score = ratio;
                            best_pair = Some((a, b));
                        }
                    }
                    if let Some(off_orig) = segment_offset(orig_mean, ca, cb, seg_len) {
                        let ratio = off_orig / seg_len;
                        if off_orig <= 30.0 && ratio < 0.22 && ratio < best_score {
                            best_score = ratio;
                            best_pair = Some((a, b));
                        }
                    }
                }

                // Check 2: false-hue patch (e.g. grey/olive hatching mis-assigned to blue/brown)
                // where the actual original pixels sit MUCH closer to segment A <-> B than to
                // their assigned palette swatch `c_self`.
                if is_small_patch {
                    if let Some(off_orig) = segment_offset(orig_mean, ca, cb, seg_len) {
                        let ratio = off_orig / seg_len;
                        if off_orig <= 30.0
                            && ratio < 0.22
                            && off_orig + 12.0 < dist_orig_to_self
                            && ratio < best_score
                        {
                            best_score = ratio;
                            best_pair = Some((a, b));
                        }
                    }
                }
            }
        }

        if let Some((a, b)) = best_pair {
            let (ca, cb) = (palette_rgb(a), palette_rgb(b));
            for &idx in &comp {
                let p = idx * 4;
                let px = [
                    orig_rgba[p] as f64,
                    orig_rgba[p + 1] as f64,
                    orig_rgba[p + 2] as f64,
                ];
                let da = rgb_dist2(px, ca);
                let db = rgb_dist2(px, cb);
                q.labels[idx] = if da <= db { a } else { b };
            }
            absorbed += 1;
        }
    }

    absorbed
}

/// Applies cleaned quantized labels back into an RGBA buffer.
///
/// - When `flat_interiors` is `true` (flat color / non-gradient art), pixels whose label
///   changed during sliver/false-hue cleanup AND pure interior pixels (all 3×3 neighbors
///   share the same label) are snapped to their cleaned palette color, while **all edge /
///   boundary pixels keep their original smooth anti-aliased RGB values**. This eliminates
///   1px staircase jaggies on curves and circles while keeping interiors 100% uniform.
/// - When `flat_interiors` is `false` (gradient detection enabled), ONLY pixels whose label
///   changed during cleanup are repainted, preserving smooth original gradients elsewhere.
pub(crate) fn apply_cleaned_labels(
    orig_rgba: &[u8],
    initial_labels: &[u16],
    q: &Quantized,
    w: usize,
    h: usize,
    flat_interiors: bool,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(orig_rgba.len());
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let p = i * 4;
            let nl = q.labels[i];
            if nl == TRANSPARENT {
                out.extend_from_slice(&[255, 255, 255, 0]);
                continue;
            }
            let changed = nl != initial_labels[i];
            let mut is_interior = flat_interiors && x > 0 && x + 1 < w && y > 0 && y + 1 < h;
            if is_interior && !changed {
                'nbr: for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let ni = ((y as i32 + dy) as usize) * w + ((x as i32 + dx) as usize);
                        if q.labels[ni] != nl {
                            is_interior = false;
                            break 'nbr;
                        }
                    }
                }
            }
            if changed || is_interior {
                let c = q.palette[nl as usize];
                out.extend_from_slice(&[c[0], c[1], c[2], orig_rgba[p + 3]]);
            } else {
                out.extend_from_slice(&orig_rgba[p..p + 4]);
            }
        }
    }
    out
}

#[inline]
fn rgb_dist2(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dr = a[0] - b[0];
    let dg = a[1] - b[1];
    let db = a[2] - b[2];
    dr * dr + dg * dg + db * db
}

#[inline]
fn rgb_dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    rgb_dist2(a, b).sqrt()
}

/// Returns perpendicular RGB distance from `p` to the interior of segment `a -> b`
/// (`t` strictly in `(0.05, 0.95)`), or `None` if `p` projects outside the interior.
#[inline]
fn segment_offset(p: [f64; 3], a: [f64; 3], b: [f64; 3], seg_len: f64) -> Option<f64> {
    let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let len2 = seg_len * seg_len;
    let t = ((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1] + (p[2] - a[2]) * d[2]) / len2;
    if t <= 0.05 || t >= 0.95 {
        return None;
    }
    let proj = [a[0] + t * d[0], a[1] + t * d[1], a[2] + t * d[2]];
    Some(rgb_dist(p, proj))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absorbs_false_blue_speck_between_black_and_white() {
        // 12x12 patch: left half black, right half white, 2x3 center strip mis-quantized to blue
        // whose original pixels are neutral gray (128, 128, 128).
        let (w, h) = (12, 12);
        let mut orig = vec![0u8; w * h * 4];
        let mut labels = vec![0u16; w * h];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let (rgb, lbl) = if x >= 5 && x <= 6 && y >= 4 && y <= 6 {
                    ([128, 128, 128], 2u16) // mis-quantized to eye-blue!
                } else if x < 6 {
                    ([10, 10, 10], 0u16) // black
                } else {
                    ([250, 250, 250], 1u16) // white
                };
                orig[i * 4..i * 4 + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                labels[i] = lbl;
            }
        }
        let mut q = Quantized {
            labels,
            palette: vec![[10, 10, 10], [250, 250, 250], [100, 130, 185]],
        };
        let absorbed = absorb_slivers_and_false_hues(&mut q, &orig, w, h);
        assert_eq!(absorbed, 1);
        assert!(!q.labels.contains(&2), "false-blue speck should be absorbed");
    }

    #[test]
    fn preserves_real_saturated_blue_feature() {
        // Same geometry, but original pixels are genuinely blue (100, 130, 185)!
        let (w, h) = (12, 12);
        let mut orig = vec![0u8; w * h * 4];
        let mut labels = vec![0u16; w * h];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let (rgb, lbl) = if x >= 4 && x <= 7 && y >= 4 && y <= 7 {
                    ([100, 130, 185], 2u16)
                } else if x < 6 {
                    ([10, 10, 10], 0u16)
                } else {
                    ([250, 250, 250], 1u16)
                };
                orig[i * 4..i * 4 + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                labels[i] = lbl;
            }
        }
        let mut q = Quantized {
            labels,
            palette: vec![[10, 10, 10], [250, 250, 250], [100, 130, 185]],
        };
        let absorbed = absorb_slivers_and_false_hues(&mut q, &orig, w, h);
        assert_eq!(absorbed, 0);
        assert!(q.labels.contains(&2), "genuine blue feature must be preserved");
    }
}
