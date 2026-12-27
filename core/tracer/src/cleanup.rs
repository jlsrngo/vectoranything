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

/// Absorbs fake dark-neutral charcoal transition swatches (e.g. `#292c2f` created by
/// anti-aliased black ink blending with fills) into true black ink, and merges
/// perceptually near-duplicate twin swatches (e.g. `#f6a667` vs `#eca876`, Δlum ~0.1)
/// into the dominant swatch.
///
/// Preserves chromatic shadows (e.g. dark navy, dark brown, dark green) and all
/// genuinely distinct color shades. Returns the number of merged swatches.
pub(crate) fn merge_dirty_ink_and_twin_swatches(q: &mut Quantized) -> usize {
    let k = q.palette.len();
    if k < 3 || q.labels.is_empty() {
        return 0;
    }

    let mut counts = vec![0usize; k];
    for &l in &q.labels {
        if l != TRANSPARENT && (l as usize) < k {
            counts[l as usize] += 1;
        }
    }

    let mut remap: Vec<usize> = (0..k).collect();
    let find = |mut x: usize, r: &[usize]| -> usize {
        while r[x] != x {
            x = r[x];
        }
        x
    };

    let luma = |c: [u8; 3]| -> f64 { 0.299 * c[0] as f64 + 0.587 * c[1] as f64 + 0.114 * c[2] as f64 };
    let chroma = |c: [u8; 3]| -> u8 { c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2]) };

    let mut merged = 0usize;

    // Pass 1: Absorb near-neutral dark charcoal transition bins into the darkest neutral ink swatch.
    let ink_opt = (0..k)
        .filter(|&i| counts[i] > 0 && luma(q.palette[i]) < 24.0 && chroma(q.palette[i]) <= 18)
        .min_by(|&a, &b| luma(q.palette[a]).partial_cmp(&luma(q.palette[b])).unwrap_or(std::cmp::Ordering::Equal));

    if let Some(ink_idx) = ink_opt {
        for i in 0..k {
            if i == ink_idx || counts[i] == 0 {
                continue;
            }
            let c = q.palette[i];
            if luma(c) <= 64.0 && chroma(c) <= 18 && counts[i] < counts[ink_idx] {
                remap[i] = ink_idx;
                counts[ink_idx] += counts[i];
                counts[i] = 0;
                merged += 1;
            }
        }
    }

    // Pass 2: Merge near-duplicate twin swatches into the more frequent swatch.
    loop {
        let mut best: Option<(usize, usize, f64)> = None;
        for a in 0..k {
            if counts[a] == 0 {
                continue;
            }
            let ca = [q.palette[a][0] as f64, q.palette[a][1] as f64, q.palette[a][2] as f64];
            let la = luma(q.palette[a]);
            for b in (a + 1)..k {
                if counts[b] == 0 {
                    continue;
                }
                let cb = [q.palette[b][0] as f64, q.palette[b][1] as f64, q.palette[b][2] as f64];
                let lb = luma(q.palette[b]);
                let dist = rgb_dist(ca, cb);
                if dist <= 26.0 && (la - lb).abs() <= 10.0 {
                    if best.map_or(true, |(_, _, bd)| dist < bd) {
                        best = Some((a, b, dist));
                    }
                }
            }
        }
        let Some((a, b, _)) = best else { break };
        let (keep, drop) = if counts[a] >= counts[b] { (a, b) } else { (b, a) };
        remap[drop] = keep;
        counts[keep] += counts[drop];
        counts[drop] = 0;
        merged += 1;
    }

    if merged > 0 {
        for l in &mut q.labels {
            if *l != TRANSPARENT && (*l as usize) < k {
                *l = find(*l as usize, &remap) as u16;
            }
        }
    }

    merged
}

/// Returns active (non-empty) palette swatches sorted by descending pixel count.
pub(crate) fn surviving_swatches(q: &Quantized) -> Vec<[u8; 3]> {
    let k = q.palette.len();
    let mut counts = vec![0usize; k];
    for &l in &q.labels {
        if l != TRANSPARENT && (l as usize) < k {
            counts[l as usize] += 1;
        }
    }
    let mut idxs: Vec<usize> = (0..k).filter(|&i| counts[i] > 0).collect();
    idxs.sort_by(|&a, &b| counts[b].cmp(&counts[a]));
    idxs.into_iter().map(|i| q.palette[i]).collect()
}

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

#[inline]
fn same_hue_family(a: [u8; 3], b: [u8; 3], max_deg: f64) -> bool {
    let hue = |c: [u8; 3]| -> Option<f64> {
        let (r, g, bl) = (c[0] as f64 / 255.0, c[1] as f64 / 255.0, c[2] as f64 / 255.0);
        let mx = r.max(g).max(bl);
        let mn = r.min(g).min(bl);
        let d = mx - mn;
        if d < 0.08 {
            return None;
        }
        let h = if (mx - r).abs() < 1e-9 {
            ((g - bl) / d).rem_euclid(6.0)
        } else if (mx - g).abs() < 1e-9 {
            (bl - r) / d + 2.0
        } else {
            (r - g) / d + 4.0
        };
        Some(h * 60.0)
    };
    match (hue(a), hue(b)) {
        (Some(ha), Some(hb)) => {
            let diff = (ha - hb).abs();
            diff.min(360.0 - diff) <= max_deg
        }
        _ => false,
    }
}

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

    #[test]
    fn merges_charcoal_into_ink_and_twin_orange_while_keeping_navy() {
        let mut labels = Vec::new();
        labels.extend(std::iter::repeat(0u16).take(100)); // #070606 true ink
        labels.extend(std::iter::repeat(1u16).take(25));  // #292c2f charcoal AA residue
        labels.extend(std::iter::repeat(2u16).take(80));  // #eca876 banner orange
        labels.extend(std::iter::repeat(3u16).take(15));  // #f6a667 twin orange (dist 18.1, dlum 0.1)
        labels.extend(std::iter::repeat(4u16).take(40));  // #314268 real dark navy (chroma 55)
        labels.extend(std::iter::repeat(5u16).take(40));  // #f2c5a1 skin (distinct shade)

        let mut q = Quantized {
            labels,
            palette: vec![
                [7, 6, 6],
                [41, 44, 47],
                [236, 168, 118],
                [246, 166, 103],
                [49, 66, 104],
                [242, 197, 161],
            ],
        };

        let merged = merge_dirty_ink_and_twin_swatches(&mut q);
        assert_eq!(merged, 2, "charcoal and twin orange should both merge");
        assert!(!q.labels.contains(&1), "charcoal #292c2f must be merged into ink");
        assert!(!q.labels.contains(&3), "twin orange #f6a667 must merge into #eca876");
        assert!(q.labels.contains(&4), "chromatic dark navy must be preserved");
        assert!(q.labels.contains(&5), "distinct skin tone must be preserved");
        let kept = surviving_swatches(&q);
        assert_eq!(kept.len(), 4);
        assert_eq!(kept[0], [7, 6, 6]);
        assert_eq!(kept[1], [236, 168, 118]);
    }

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
