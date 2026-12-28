//! Edge-masked perceptual OKLab palette extraction, iterative ΔE cluster merging,
//! majority/mode filtering, and connected-component region merging to eliminate
//! stacked fringe/halo bands and isolated micro-specks.

use std::collections::HashMap;

use crate::preprocess::{oklab_to_srgb, srgb_to_oklab};

/// Parameters controlling edge-masked OKLab solid quantization and fringe cleanup.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EdgeMaskedPaletteConfig {
    /// Maximum initial core colors before ΔE merging.
    pub max_colors: usize,
    /// Sobel gradient magnitude threshold (in sRGB 0..255 scale) above which a pixel
    /// is treated as a transition edge and excluded from palette construction.
    pub sobel_edge_thresh: f32,
    /// Dilation radius around detected edges excluded from core palette sampling.
    pub edge_mask_radius: usize,
    /// Merge two palette clusters whose OKLab ΔE distance is `<= merge_delta_e`.
    pub merge_delta_e: f32,
    /// Radius for post-snap majority/mode filtering (`1` = 3×3, `2` = 5×5).
    pub mode_radius: usize,
    /// Iterative majority/mode filter passes (`0` = disabled).
    pub mode_passes: u8,
    /// Connected components strictly smaller than this pixel area are absorbed into
    /// the neighbor color sharing the longest boundary.
    pub min_region_area: usize,
}

impl Default for EdgeMaskedPaletteConfig {
    fn default() -> Self {
        Self {
            max_colors: 12,
            sobel_edge_thresh: 34.0,
            edge_mask_radius: 2,
            merge_delta_e: 0.055,
            mode_radius: 1,
            mode_passes: 2,
            min_region_area: 28,
        }
    }
}

/// Diagnostic stats returned by [`edge_masked_oklab_quantize_rgba`].
#[derive(Debug, Clone)]
pub struct EdgeMaskedQuantStats {
    pub flat_interior_pixels: usize,
    pub edge_masked_pixels: usize,
    pub initial_clusters: usize,
    pub final_palette: Vec<[u8; 3]>,
    pub merged_clusters: usize,
    pub merged_small_regions: usize,
}

#[inline]
fn lab_dist2(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dl = a[0] - b[0];
    let da = a[1] - b[1];
    let db = a[2] - b[2];
    dl * dl + da * da + db * db
}

/// Computes a dilated Sobel transition-edge mask (`true` = edge/transition pixel to ignore).
pub fn compute_sobel_edge_mask(
    rgba: &[u8],
    width: u32,
    height: u32,
    thresh: f32,
    dilate_radius: usize,
) -> Vec<bool> {
    let (w, h) = (width as usize, height as usize);
    let n = w * h;
    let mut raw = vec![false; n];
    if w < 3 || h < 3 || rgba.len() != n * 4 {
        return raw;
    }
    let thresh2 = thresh * thresh;
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            // Maximum Sobel magnitude across R, G, B channels catches both luma & pure chroma borders.
            let mut max_g2 = 0.0f32;
            for ch in 0..3 {
                let p = |xx: usize, yy: usize| rgba[(yy * w + xx) * 4 + ch] as f32;
                let gx = -p(x - 1, y - 1) - 2.0 * p(x - 1, y) - p(x - 1, y + 1)
                    + p(x + 1, y - 1)
                    + 2.0 * p(x + 1, y)
                    + p(x + 1, y + 1);
                let gy = -p(x - 1, y - 1) - 2.0 * p(x, y - 1) - p(x + 1, y - 1)
                    + p(x - 1, y + 1)
                    + 2.0 * p(x, y + 1)
                    + p(x + 1, y + 1);
                let g2 = gx * gx + gy * gy;
                if g2 > max_g2 {
                    max_g2 = g2;
                }
            }
            if max_g2 >= thresh2 {
                raw[y * w + x] = true;
            }
        }
    }
    if dilate_radius == 0 {
        return raw;
    }
    let mut dilated = vec![false; n];
    let r = dilate_radius as isize;
    for y in 0..h {
        let y0 = (y as isize - r).max(0) as usize;
        let y1 = (y + dilate_radius).min(h - 1);
        for x in 0..w {
            let x0 = (x as isize - r).max(0) as usize;
            let x1 = (x + dilate_radius).min(w - 1);
            let mut hit = false;
            'scan: for yy in y0..=y1 {
                for xx in x0..=x1 {
                    if raw[yy * w + xx] {
                        hit = true;
                        break 'scan;
                    }
                }
            }
            dilated[y * w + x] = hit;
        }
    }
    dilated
}

/// Builds a core OKLab palette strictly from flat interior (non-edge) pixels, merges
/// near-duplicate clusters by OKLab ΔE, snaps all pixels (dithering OFF), then runs
/// majority/mode filtering and longest-border region merging.
pub fn edge_masked_oklab_quantize_rgba(
    rgba: &mut [u8],
    width: u32,
    height: u32,
    cfg: EdgeMaskedPaletteConfig,
) -> EdgeMaskedQuantStats {
    let (w, h) = (width as usize, height as usize);
    let n = w * h;
    if n == 0 || rgba.len() != n * 4 {
        return EdgeMaskedQuantStats {
            flat_interior_pixels: 0,
            edge_masked_pixels: 0,
            initial_clusters: 0,
            final_palette: Vec::new(),
            merged_clusters: 0,
            merged_small_regions: 0,
        };
    }

    let edge_mask = compute_sobel_edge_mask(rgba, width, height, cfg.sobel_edge_thresh, cfg.edge_mask_radius);
    let edge_masked_pixels = edge_mask.iter().filter(|&&e| e).count();

    // 1. Collect flat interior pixels strictly outside transition edges.
    let mut flat_indices = Vec::with_capacity(n / 2);
    for i in 0..n {
        if !edge_mask[i] && rgba[i * 4 + 3] >= 128 {
            flat_indices.push(i);
        }
    }
    let flat_interior_pixels = flat_indices.len();
    // Fallback to all opaque pixels only if image is pure texture with zero flat interior.
    let source_indices: Vec<usize> = if flat_indices.len() >= 16 {
        flat_indices
    } else {
        (0..n).filter(|&i| rgba[i * 4 + 3] >= 128).collect()
    };
    if source_indices.is_empty() {
        return EdgeMaskedQuantStats {
            flat_interior_pixels,
            edge_masked_pixels,
            initial_clusters: 0,
            final_palette: Vec::new(),
            merged_clusters: 0,
            merged_small_regions: 0,
        };
    }

    let step = (source_indices.len() / 10_000).max(1);
    let samples: Vec<[f32; 3]> = source_indices
        .iter()
        .step_by(step)
        .map(|&idx| {
            let p = idx * 4;
            srgb_to_oklab([rgba[p], rgba[p + 1], rgba[p + 2]])
        })
        .collect();

    let k = cfg.max_colors.clamp(2, 48);
    // 2. Deterministic farthest-point K-Means++ in OKLab with subtle chroma awareness
    //    so small saturated accents (e.g. yellow coin stripe, pink highlight) survive.
    let mut centers = Vec::with_capacity(k);
    centers.push(samples[0]);
    let mut min_d = vec![f32::INFINITY; samples.len()];
    while centers.len() < k {
        let last = *centers.last().unwrap();
        let mut best_i = 0usize;
        let mut best_score = -1.0f32;
        for (si, &s) in samples.iter().enumerate() {
            let d = lab_dist2(s, last);
            if d < min_d[si] {
                min_d[si] = d;
            }
            let chroma = (s[1] * s[1] + s[2] * s[2]).sqrt();
            let score = min_d[si] * (1.0 + 1.5 * chroma);
            if score > best_score {
                best_score = score;
                best_i = si;
            }
        }
        if min_d[best_i] <= 1e-4 {
            break;
        }
        centers.push(samples[best_i]);
    }
    let initial_clusters = centers.len();

    // Lloyd iterations on flat interior samples only.
    let mut counts = vec![0u64; centers.len()];
    for _ in 0..12 {
        let mut sums = vec![[0.0f64; 3]; centers.len()];
        counts.fill(0);
        for &s in &samples {
            let mut bi = 0usize;
            let mut bd = f32::INFINITY;
            for (ci, &c) in centers.iter().enumerate() {
                let d = lab_dist2(s, c);
                if d < bd {
                    bd = d;
                    bi = ci;
                }
            }
            sums[bi][0] += s[0] as f64;
            sums[bi][1] += s[1] as f64;
            sums[bi][2] += s[2] as f64;
            counts[bi] += 1;
        }
        let mut max_move = 0.0f32;
        for (ci, c) in centers.iter_mut().enumerate() {
            if counts[ci] > 0 {
                let next = [
                    (sums[ci][0] / counts[ci] as f64) as f32,
                    (sums[ci][1] / counts[ci] as f64) as f32,
                    (sums[ci][2] / counts[ci] as f64) as f32,
                ];
                max_move = max_move.max(lab_dist2(*c, next));
                *c = next;
            }
        }
        if max_move < 1e-6 {
            break;
        }
    }

    // 3. Drop empty clusters & merge near-duplicate clusters within OKLab ΔE threshold.
    let mut active: Vec<([f32; 3], u64)> = centers
        .into_iter()
        .zip(counts.into_iter())
        .filter(|&(_, cnt)| cnt > 0)
        .collect();
    let merge_d2 = cfg.merge_delta_e.max(0.0) * cfg.merge_delta_e.max(0.0);
    let mut merged_clusters = 0usize;
    while active.len() > 2 && merge_d2 > 0.0 {
        let mut best_pair = None;
        let mut best_d2 = merge_d2;
        for i in 0..active.len() {
            for j in (i + 1)..active.len() {
                let d2 = lab_dist2(active[i].0, active[j].0);
                if d2 <= best_d2 {
                    best_d2 = d2;
                    best_pair = Some((i, j));
                }
            }
        }
        let Some((i, j)) = best_pair else { break };
        let (ci, wi) = active[i];
        let (cj, wj) = active[j];
        let wt = (wi + wj).max(1) as f32;
        active[i] = (
            [
                (ci[0] * wi as f32 + cj[0] * wj as f32) / wt,
                (ci[1] * wi as f32 + cj[1] * wj as f32) / wt,
                (ci[2] * wi as f32 + cj[2] * wj as f32) / wt,
            ],
            wi + wj,
        );
        active.remove(j);
        merged_clusters += 1;
    }

    let pal_lab: Vec<[f32; 3]> = active.iter().map(|&(c, _)| c).collect();
    let pal_rgb: Vec<[u8; 3]> = pal_lab
        .iter()
        .map(|&c| {
            let rgb = oklab_to_srgb(c);
            // Lock near-black & near-white anchors cleanly so ink stays pure black and paper stays pure white.
            if rgb[0] <= 26 && rgb[1] <= 26 && rgb[2] <= 26 {
                [0, 0, 0]
            } else if rgb[0] >= 246 && rgb[1] >= 246 && rgb[2] >= 246 {
                [255, 255, 255]
            } else {
                rgb
            }
        })
        .collect();

    // 4. Snap EVERY opaque pixel (including transition edge pixels) to the core OKLab palette (dithering OFF).
    let mut labels = vec![u8::MAX; n];
    for i in 0..n {
        let p = i * 4;
        if rgba[p + 3] < 128 {
            continue;
        }
        let lab = srgb_to_oklab([rgba[p], rgba[p + 1], rgba[p + 2]]);
        let mut bi = 0usize;
        let mut bd = f32::INFINITY;
        for (ci, &c) in pal_lab.iter().enumerate() {
            let d = lab_dist2(lab, c);
            if d < bd {
                bd = d;
                bi = ci;
            }
        }
        labels[i] = bi.min(254) as u8;
    }

    // 5. Iterative majority/mode filter (radius 1–2 px) kills thin 1–3 px halo ribbons.
    let rad = cfg.mode_radius.clamp(1, 2);
    for _ in 0..cfg.mode_passes {
        let prev = labels.clone();
        let mut freq = vec![0u16; pal_rgb.len()];
        for y in 0..h {
            let y0 = y.saturating_sub(rad);
            let y1 = (y + rad).min(h - 1);
            for x in 0..w {
                let i = y * w + x;
                let cur = prev[i];
                if cur == u8::MAX {
                    continue;
                }
                let x0 = x.saturating_sub(rad);
                let x1 = (x + rad).min(w - 1);
                freq.fill(0);
                let mut total = 0u16;
                for yy in y0..=y1 {
                    let row = yy * w;
                    for xx in x0..=x1 {
                        let lb = prev[row + xx];
                        if lb != u8::MAX {
                            freq[lb as usize] += 1;
                            total += 1;
                        }
                    }
                }
                if total >= 5 {
                    let (mut best_l, mut best_c) = (cur as usize, 0u16);
                    for (li, &c) in freq.iter().enumerate() {
                        if c > best_c {
                            best_c = c;
                            best_l = li;
                        }
                    }
                    if best_c * 2 > total {
                        labels[i] = best_l as u8;
                    }
                }
            }
        }
    }

    // 6. Connected-component region merging: absorb components < min_region_area into
    //    the neighboring label sharing the longest border.
    let merged_small_regions = if cfg.min_region_area > 1 {
        merge_small_regions_longest_border(&mut labels, w, h, cfg.min_region_area)
    } else {
        0
    };

    // Write final solid pixels and collect surviving unique palette.
    let mut used = vec![false; pal_rgb.len()];
    for i in 0..n {
        let li = labels[i];
        if li == u8::MAX {
            continue;
        }
        used[li as usize] = true;
        let rgb = pal_rgb[li as usize];
        let p = i * 4;
        rgba[p] = rgb[0];
        rgba[p + 1] = rgb[1];
        rgba[p + 2] = rgb[2];
    }
    let mut final_palette: Vec<[u8; 3]> = pal_rgb
        .into_iter()
        .enumerate()
        .filter_map(|(i, c)| used[i].then_some(c))
        .collect();
    final_palette.sort_unstable();
    final_palette.dedup();

    EdgeMaskedQuantStats {
        flat_interior_pixels,
        edge_masked_pixels,
        initial_clusters,
        final_palette,
        merged_clusters,
        merged_small_regions,
    }
}

fn merge_small_regions_longest_border(
    labels: &mut [u8],
    w: usize,
    h: usize,
    min_area: usize,
) -> usize {
    let n = w * h;
    let mut merged = 0usize;
    let mut visited = vec![false; n];
    let mut stack = Vec::with_capacity(256);
    let mut comp = Vec::with_capacity(256);
    let mut borders: HashMap<u8, usize> = HashMap::new();

    for _pass in 0..2 {
        visited.fill(false);
        let mut changed = 0usize;
        for start in 0..n {
            let cur = labels[start];
            if cur == u8::MAX || visited[start] {
                continue;
            }
            visited[start] = true;
            stack.clear();
            comp.clear();
            borders.clear();
            stack.push(start);
            while let Some(idx) = stack.pop() {
                comp.push(idx);
                let (x, y) = (idx % w, idx / w);
                let neighbors = [
                    (x > 0).then(|| idx - 1),
                    (x + 1 < w).then(|| idx + 1),
                    (y > 0).then(|| idx - w),
                    (y + 1 < h).then(|| idx + w),
                ];
                for nb_opt in neighbors.into_iter().flatten() {
                    let nl = labels[nb_opt];
                    if nl == cur {
                        if !visited[nb_opt] {
                            visited[nb_opt] = true;
                            stack.push(nb_opt);
                        }
                    } else if nl != u8::MAX {
                        *borders.entry(nl).or_insert(0) += 1;
                    }
                }
            }
            if comp.len() < min_area {
                if let Some((&best_nb, _)) = borders.iter().max_by_key(|&(_, &cnt)| cnt) {
                    for &idx in &comp {
                        labels[idx] = best_nb;
                    }
                    merged += 1;
                    changed += 1;
                }
            }
        }
        if changed == 0 {
            break;
        }
    }
    merged
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn excludes_transition_band_and_absorbs_micro_speck_inside_black() {
        let (w, h) = (32u32, 32u32);
        let mut rgba = vec![255u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let p = ((y * w + x) * 4) as usize;
                let c = if x < 10 {
                    [252, 214, 72, 255] // yellow
                } else if x == 10 || x == 11 {
                    [242, 168, 52, 255] // transition halo band!
                } else if x < 22 {
                    [232, 128, 36, 255] // orange
                } else {
                    [10, 10, 12, 255] // black ink frame
                };
                rgba[p..p + 4].copy_from_slice(&c);
            }
        }
        // Isolated 2x2 yellow speck trapped inside black ink area
        for y in 14..16 {
            for x in 26..28 {
                let p = ((y * w + x) * 4) as usize;
                rgba[p..p + 4].copy_from_slice(&[252, 214, 72, 255]);
            }
        }
        let stats = edge_masked_oklab_quantize_rgba(
            &mut rgba,
            w,
            h,
            EdgeMaskedPaletteConfig {
                max_colors: 6,
                sobel_edge_thresh: 32.0,
                edge_mask_radius: 2,
                merge_delta_e: 0.055,
                mode_radius: 1,
                mode_passes: 2,
                min_region_area: 12,
            },
        );
        assert!(stats.edge_masked_pixels > 0);
        assert!(stats.final_palette.len() <= 3, "transition band must not survive as a 4th color: {:?}", stats.final_palette);
        let speck_p = ((14 * w + 26) * 4) as usize;
        assert_eq!(rgba[speck_p], 0, "micro speck inside black frame must be merged to black");
    }
}
