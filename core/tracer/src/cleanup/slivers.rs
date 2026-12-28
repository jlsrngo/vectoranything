//! Absorbs thin anti-aliasing slivers and false-hue mixed-pixel patches along color edges.

use std::collections::{HashMap, VecDeque};

use trace::{Quantized, TRANSPARENT};

use super::color_math::{
    oklab_dist2, rgb_dist, rgb_dist2, rgb_to_oklab, segment_dist_clamped, segment_offset,
};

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
    let max_false_hue_area = (260.0 * area_scale).round() as usize;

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
        if area == 0 || area > max_sliver_area.max(max_false_hue_area) {
            continue;
        }

        // Never absorb true dark ink (outlines, fine hatching strokes, small black text).
        let c_self = palette_rgb(lbl);
        let luma_self = 0.299 * c_self[0] + 0.587 * c_self[1] + 0.114 * c_self[2];
        if luma_self < 42.0 {
            continue;
        }

        let is_thin_sliver = interior * 5 <= area;
        let mut nbr_list: Vec<(u16, usize)> = border_counts.into_iter().collect();
        nbr_list.sort_by(|a, b| b.1.cmp(&a.1));
        if nbr_list.len() < 2 {
            continue;
        }
        let total_border: usize = nbr_list.iter().map(|&(_, c)| c).sum();
        let top2_border_share = if total_border > 0 {
            (nbr_list[0].1 + nbr_list[1].1) as f64 / total_border as f64
        } else {
            0.0
        };
        let is_false_bridge_island = area <= max_false_hue_area
            && (interior * 2 <= area || top2_border_share >= 0.85);
        if !is_thin_sliver && !is_false_bridge_island {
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

                // Check 2: false-hue bridge island (e.g. brown speck on blue <-> black or blue <-> white edge)
                // using clamped segment distance + majority per-pixel ground truth so near-endpoint
                // blends (`t <= 0.05`) are not missed.
                if is_false_bridge_island {
                    let off_orig = segment_dist_clamped(orig_mean, ca, cb, seg_len);
                    let ratio = off_orig / seg_len;
                    if off_orig <= 38.0 && ratio < 0.30 && ratio < best_score {
                        let better_cnt = comp
                            .iter()
                            .filter(|&&idx| {
                                let p = idx * 4;
                                let px = [
                                    orig_rgba[p] as f64,
                                    orig_rgba[p + 1] as f64,
                                    orig_rgba[p + 2] as f64,
                                ];
                                rgb_dist2(px, ca).min(rgb_dist2(px, cb)) < rgb_dist2(px, c_self)
                            })
                            .count();
                        if off_orig + 4.0 < dist_orig_to_self || better_cnt * 2 > area {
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

/// Absorbs small false-hue islands enclosed inside a single dominant neighbor (e.g. brown/lilac
/// letter counters inside white `SAP STD` letters on a blue hoodie, or lilac pockets inside
/// black hatching over blue). `absorb_slivers_and_false_hues` skips 1-neighbor components;
/// this pass climbs one ring outward to the enclosing wall's outer parent color `P` and checks
/// whether the island's original pixels belong to the `W <-> P` mixing segment or directly to `P`.
pub(crate) fn absorb_enclosed_counter_false_hues(
    q: &mut Quantized,
    orig_rgba: &[u8],
    w: usize,
    h: usize,
) -> usize {
    let n = w * h;
    if n == 0 || q.labels.len() != n || orig_rgba.len() < n * 4 || q.palette.len() < 3 {
        return 0;
    }

    let area_scale = (n as f64 / (736.0 * 985.0)).clamp(0.4, 4.0);
    let max_counter_area = (360.0 * area_scale).round() as usize;

    let palette_rgb = |l: u16| -> [f64; 3] {
        let c = q.palette[l as usize];
        [c[0] as f64, c[1] as f64, c[2] as f64]
    };

    // Pass 1: build 4-connected component IDs, bounding boxes, and per-component original RGB sums.
    let mut comp_id = vec![u32::MAX; n];
    let mut comp_lbl: Vec<u16> = Vec::new();
    let mut comp_pixels: Vec<Vec<usize>> = Vec::new();
    let mut comp_sum_rgb: Vec<[f64; 3]> = Vec::new();
    let mut comp_bbox: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut queue = VecDeque::new();

    for start in 0..n {
        let lbl = q.labels[start];
        if comp_id[start] != u32::MAX || lbl == TRANSPARENT {
            continue;
        }
        let cid = comp_lbl.len() as u32;
        comp_id[start] = cid;
        comp_lbl.push(lbl);
        let mut pixels = Vec::new();
        let mut sum_rgb = [0.0f64; 3];
        let (sx0, sy0) = (start % w, start / w);
        let (mut min_x, mut min_y, mut max_x, mut max_y) = (sx0, sy0, sx0, sy0);
        queue.push_back(start);

        while let Some(i) = queue.pop_front() {
            pixels.push(i);
            let p = i * 4;
            sum_rgb[0] += orig_rgba[p] as f64;
            sum_rgb[1] += orig_rgba[p + 1] as f64;
            sum_rgb[2] += orig_rgba[p + 2] as f64;

            let (x, y) = (i % w, i / w);
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
            if x > 0 && comp_id[i - 1] == u32::MAX && q.labels[i - 1] == lbl {
                comp_id[i - 1] = cid;
                queue.push_back(i - 1);
            }
            if x + 1 < w && comp_id[i + 1] == u32::MAX && q.labels[i + 1] == lbl {
                comp_id[i + 1] = cid;
                queue.push_back(i + 1);
            }
            if y > 0 && comp_id[i - w] == u32::MAX && q.labels[i - w] == lbl {
                comp_id[i - w] = cid;
                queue.push_back(i - w);
            }
            if y + 1 < h && comp_id[i + w] == u32::MAX && q.labels[i + w] == lbl {
                comp_id[i + w] = cid;
                queue.push_back(i + w);
            }
        }
        comp_pixels.push(pixels);
        comp_sum_rgb.push(sum_rgb);
        comp_bbox.push((min_x, min_y, max_x, max_y));
    }

    let num_comps = comp_lbl.len();
    let mut border_comps: Vec<HashMap<u32, usize>> = vec![HashMap::new(); num_comps];

    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let ci = comp_id[i];
            if ci == u32::MAX {
                continue;
            }
            if x + 1 < w {
                let cj = comp_id[i + 1];
                if cj != u32::MAX && cj != ci {
                    *border_comps[ci as usize].entry(cj).or_insert(0) += 1;
                    *border_comps[cj as usize].entry(ci).or_insert(0) += 1;
                }
            }
            if y + 1 < h {
                let cj = comp_id[i + w];
                if cj != u32::MAX && cj != ci {
                    *border_comps[ci as usize].entry(cj).or_insert(0) += 1;
                    *border_comps[cj as usize].entry(ci).or_insert(0) += 1;
                }
            }
        }
    }

    let mut absorbed = 0usize;
    let mut local_counts: HashMap<u16, usize> = HashMap::new();
    for cid in 0..num_comps {
        let pixels = &comp_pixels[cid];
        let area = pixels.len();
        if area == 0 || area > max_counter_area {
            continue;
        }
        let lbl = comp_lbl[cid];
        let c_self = palette_rgb(lbl);
        let luma_self = 0.299 * c_self[0] + 0.587 * c_self[1] + 0.114 * c_self[2];
        if luma_self < 42.0 {
            continue;
        }

        let total_border: usize = border_comps[cid].values().sum();
        if total_border == 0 {
            continue;
        }
        let Some((&wall_cid, &wall_cnt)) = border_comps[cid].iter().max_by_key(|&(_, &c)| c) else {
            continue;
        };
        if (wall_cnt as f64 / total_border as f64) < 0.70 {
            continue;
        }

        let w_lbl = comp_lbl[wall_cid as usize];
        // Scan ONLY a tight local window around the island's bbox so a giant connected black outline
        // can never pull in a distant unrelated color (like yellow graffiti 600px away).
        let (min_x, min_y, max_x, max_y) = comp_bbox[cid];
        let wx0 = min_x.saturating_sub(20);
        let wy0 = min_y.saturating_sub(20);
        let wx1 = (max_x + 20).min(w - 1);
        let wy1 = (max_y + 20).min(h - 1);
        local_counts.clear();
        for yy in wy0..=wy1 {
            let row = yy * w;
            for xx in wx0..=wx1 {
                let nl = q.labels[row + xx];
                if nl == TRANSPARENT || nl == lbl || nl == w_lbl {
                    continue;
                }
                let nc = palette_rgb(nl);
                let luma_n = 0.299 * nc[0] + 0.587 * nc[1] + 0.114 * nc[2];
                if luma_n >= 42.0 {
                    *local_counts.entry(nl).or_insert(0) += 1;
                }
            }
        }
        let Some((&p_lbl, _)) = local_counts.iter().max_by_key(|&(_, &c)| c) else {
            continue;
        };

        let cw = palette_rgb(w_lbl);
        let cp = palette_rgb(p_lbl);
        let seg_len = rgb_dist(cw, cp);
        if seg_len < 30.0 {
            continue;
        }

        let inv_area = 1.0 / area as f64;
        let orig_mean = [
            comp_sum_rgb[cid][0] * inv_area,
            comp_sum_rgb[cid][1] * inv_area,
            comp_sum_rgb[cid][2] * inv_area,
        ];
        let dist_orig_to_self = rgb_dist(orig_mean, c_self);

        // Preserve genuine enclosed colored features (e.g. red pupil inside white eye on blue hoodie).
        if dist_orig_to_self <= 20.0
            && rgb_dist(c_self, cp) >= 45.0
            && rgb_dist(c_self, cw) >= 45.0
        {
            continue;
        }

        let off_orig = segment_dist_clamped(orig_mean, cw, cp, seg_len);
        if off_orig <= 40.0 && (off_orig / seg_len) < 0.30 {
            let better_cnt = pixels
                .iter()
                .filter(|&&idx| {
                    let p = idx * 4;
                    let px = [
                        orig_rgba[p] as f64,
                        orig_rgba[p + 1] as f64,
                        orig_rgba[p + 2] as f64,
                    ];
                    rgb_dist2(px, cp).min(rgb_dist2(px, cw)) < rgb_dist2(px, c_self)
                })
                .count();
            let orig_lab = rgb_to_oklab([
                orig_mean[0].round().clamp(0.0, 255.0) as u8,
                orig_mean[1].round().clamp(0.0, 255.0) as u8,
                orig_mean[2].round().clamp(0.0, 255.0) as u8,
            ]);
            let self_lab = rgb_to_oklab(q.palette[lbl as usize]);
            let parent_lab = rgb_to_oklab(q.palette[p_lbl as usize]);
            let dot_parent = orig_lab[1] * parent_lab[1] + orig_lab[2] * parent_lab[2];
            let dot_self = orig_lab[1] * self_lab[1] + orig_lab[2] * self_lab[2];
            let opposite_hue_to_self = dot_parent > 0.00015 && dot_self < -0.00010;
            if off_orig + 4.0 < dist_orig_to_self || better_cnt * 2 > area || opposite_hue_to_self {
                let luma_w = 0.299 * cw[0] + 0.587 * cw[1] + 0.114 * cw[2];
                for &idx in pixels {
                    let p = idx * 4;
                    let px = [
                        orig_rgba[p] as f64,
                        orig_rgba[p + 1] as f64,
                        orig_rgba[p + 2] as f64,
                    ];
                    q.labels[idx] = if luma_w >= 190.0 {
                        // Light letter wall (e.g. white 'P'/'D'): any pixel separated from `cw`
                        // by >= 25% of wall-to-parent distance reveals outer background `p_lbl`.
                        if rgb_dist(px, cw) >= 0.25 * seg_len {
                            p_lbl
                        } else {
                            w_lbl
                        }
                    } else if rgb_dist2(px, cp) <= rgb_dist2(px, cw) {
                        p_lbl
                    } else {
                        w_lbl
                    };
                }
                absorbed += 1;
            }
        }
    }

    absorbed
}

/// Applies cleaned quantized labels back into an RGBA buffer.
///
/// - When `flat_interiors` is `true` (flat color / non-gradient art), pixels whose label
///   changed during sliver/false-hue cleanup AND pure interior pixels (all 3×3 neighbors
///   share the same label) are snapped to their cleaned palette color. On untouched boundary
///   pixels, if the raw pixel RGB is closest to a **third** active palette swatch absent from
///   its 4-neighbors, it is also snapped to `q.palette[nl]` so the tracer's second quantization
///   pass cannot resurrect a discarded foreign color along an `A <-> B` edge.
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
    let k = q.palette.len();
    let mut active_swatches: Vec<(u16, [f64; 3])> = Vec::new();
    if k >= 3 {
        let mut used = vec![false; k];
        for &l in &q.labels {
            if l != TRANSPARENT && (l as usize) < k {
                used[l as usize] = true;
            }
        }
        for (idx, &is_used) in used.iter().enumerate() {
            if is_used {
                let c = q.palette[idx];
                active_swatches.push((idx as u16, rgb_to_oklab(c)));
            }
        }
    }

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
            let mut foreign_relapse = false;
            if !changed && !is_interior && active_swatches.len() >= 3 {
                let px_lab = rgb_to_oklab([orig_rgba[p], orig_rgba[p + 1], orig_rgba[p + 2]]);
                let mut nearest_lbl = nl;
                let mut best_d2 = f64::INFINITY;
                for &(sl, sc_lab) in &active_swatches {
                    let d2 = oklab_dist2(px_lab, sc_lab);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        nearest_lbl = sl;
                    }
                }
                if nearest_lbl != nl {
                    let present_in_4 = (x > 0 && q.labels[i - 1] == nearest_lbl)
                        || (x + 1 < w && q.labels[i + 1] == nearest_lbl)
                        || (y > 0 && q.labels[i - w] == nearest_lbl)
                        || (y + 1 < h && q.labels[i + w] == nearest_lbl);
                    if !present_in_4 {
                        foreign_relapse = true;
                    }
                }
            }
            if changed || is_interior || foreign_relapse {
                let c = q.palette[nl as usize];
                out.extend_from_slice(&[c[0], c[1], c[2], orig_rgba[p + 3]]);
            } else {
                out.extend_from_slice(&orig_rgba[p..p + 4]);
            }
        }
    }
    out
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
    fn absorbs_compact_false_brown_bridge_between_blue_and_black() {
        // 24x24 patch: left half blue, right half black, compact 6x6 island between them
        // mis-assigned to brown whose original pixels are dark slate on the blue<->black segment.
        let (w, h) = (24, 24);
        let mut orig = vec![0u8; w * h * 4];
        let mut labels = vec![0u16; w * h];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let (rgb, lbl) = if (9..=14).contains(&x) && (9..=14).contains(&y) {
                    ([45, 78, 92], 2u16) // dark blue-black AA blend mis-assigned to brown!
                } else if x < 12 {
                    ([82, 152, 181], 0u16) // blue hoodie
                } else {
                    ([10, 10, 10], 1u16) // black ink
                };
                orig[i * 4..i * 4 + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                labels[i] = lbl;
            }
        }
        let mut q = Quantized {
            labels,
            palette: vec![[82, 152, 181], [10, 10, 10], [155, 105, 90]],
        };
        let absorbed = absorb_slivers_and_false_hues(&mut q, &orig, w, h);
        assert_eq!(absorbed, 1);
        assert!(!q.labels.contains(&2), "false brown bridge blob must be absorbed");
    }

    #[test]
    fn preserves_genuine_compact_brown_island_between_blue_and_black() {
        let (w, h) = (24, 24);
        let mut orig = vec![0u8; w * h * 4];
        let mut labels = vec![0u16; w * h];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let (rgb, lbl) = if (9..=14).contains(&x) && (9..=14).contains(&y) {
                    ([155, 105, 90], 2u16) // genuinely brown!
                } else if x < 12 {
                    ([82, 152, 181], 0u16)
                } else {
                    ([10, 10, 10], 1u16)
                };
                orig[i * 4..i * 4 + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                labels[i] = lbl;
            }
        }
        let mut q = Quantized {
            labels,
            palette: vec![[82, 152, 181], [10, 10, 10], [155, 105, 90]],
        };
        let absorbed = absorb_slivers_and_false_hues(&mut q, &orig, w, h);
        assert_eq!(absorbed, 0);
        assert!(q.labels.contains(&2), "genuine brown island must be preserved");
    }

    #[test]
    fn absorbs_false_brown_counter_inside_white_letter_on_blue_hoodie() {
        // 24x24: blue hoodie background (0), white letter 'P' block (1),
        // enclosed 3x3 counter (2) mis-quantized to brown whose original pixels are blue-white blend.
        let (w, h) = (24, 24);
        let mut orig = vec![0u8; w * h * 4];
        let mut labels = vec![0u16; w * h];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let (rgb, lbl) = if (10..=12).contains(&x) && (10..=12).contains(&y) {
                    ([148, 178, 198], 2u16) // AA blend between blue hoodie & white letter -> mis-assigned brown
                } else if (5..=17).contains(&x) && (5..=17).contains(&y) {
                    ([250, 250, 250], 1u16) // white letter
                } else {
                    ([98, 141, 165], 0u16) // blue hoodie
                };
                orig[i * 4..i * 4 + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                labels[i] = lbl;
            }
        }
        let mut q = Quantized {
            labels,
            palette: vec![[98, 141, 165], [250, 250, 250], [139, 120, 114]],
        };
        let absorbed = absorb_enclosed_counter_false_hues(&mut q, &orig, w, h);
        assert_eq!(absorbed, 1);
        assert!(!q.labels.contains(&2), "false brown letter counter must be absorbed");
        assert!(q.labels[11 * w + 11] == 0, "counter pixel should snap to blue hoodie");
    }

    #[test]
    fn enclosed_light_aa_counter_snaps_to_blue_hoodie_parent() {
        // Light blue-gray AA counter pixel [185, 200, 212] is closer in raw RGB to white [250,250,250]
        // than to blue [98,141,165], yet sits >= 25% of seg_len away from white -> must snap to blue (0).
        let (w, h) = (24, 24);
        let mut orig = vec![0u8; w * h * 4];
        let mut labels = vec![0u16; w * h];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let (rgb, lbl) = if (10..=12).contains(&x) && (10..=12).contains(&y) {
                    ([185, 200, 212], 2u16)
                } else if (5..=17).contains(&x) && (5..=17).contains(&y) {
                    ([250, 250, 250], 1u16)
                } else {
                    ([98, 141, 165], 0u16)
                };
                orig[i * 4..i * 4 + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                labels[i] = lbl;
            }
        }
        let mut q = Quantized {
            labels,
            palette: vec![[98, 141, 165], [250, 250, 250], [139, 120, 114]],
        };
        let absorbed = absorb_enclosed_counter_false_hues(&mut q, &orig, w, h);
        assert_eq!(absorbed, 1);
        assert_eq!(
            q.labels[11 * w + 11],
            0,
            "light AA counter pixel >= 25% away from white must snap to blue hoodie parent"
        );
    }

    #[test]
    fn absorbs_false_lilac_pocket_inside_black_hatching_on_blue_hoodie() {
        // 24x24: blue hoodie background (0), black hatching patch (1),
        // enclosed 2x3 pocket (2) mis-quantized to lilac whose original pixels are dark blue.
        let (w, h) = (24, 24);
        let mut orig = vec![0u8; w * h * 4];
        let mut labels = vec![0u16; w * h];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let (rgb, lbl) = if (10..=11).contains(&x) && (10..=12).contains(&y) {
                    ([78, 110, 130], 2u16) // dark blue inside black hatching -> mis-assigned lilac
                } else if (5..=17).contains(&x) && (5..=17).contains(&y) {
                    ([18, 18, 20], 1u16) // black hatching
                } else {
                    ([98, 141, 165], 0u16) // blue hoodie
                };
                orig[i * 4..i * 4 + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                labels[i] = lbl;
            }
        }
        let mut q = Quantized {
            labels,
            palette: vec![[98, 141, 165], [18, 18, 20], [209, 198, 216]],
        };
        let absorbed = absorb_enclosed_counter_false_hues(&mut q, &orig, w, h);
        assert_eq!(absorbed, 1);
        assert!(!q.labels.contains(&2), "false lilac hatching pocket must be absorbed");
        assert!(q.labels[11 * w + 10] == 0, "pocket pixel should snap to blue hoodie");
    }

    #[test]
    fn preserves_genuine_red_pupil_inside_white_eye_on_blue_bg() {
        let (w, h) = (24, 24);
        let mut orig = vec![0u8; w * h * 4];
        let mut labels = vec![0u16; w * h];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let (rgb, lbl) = if (10..=12).contains(&x) && (10..=12).contains(&y) {
                    ([220, 40, 35], 2u16) // genuine saturated red dot
                } else if (5..=17).contains(&x) && (5..=17).contains(&y) {
                    ([250, 250, 250], 1u16) // white sclera
                } else {
                    ([98, 141, 165], 0u16) // blue background
                };
                orig[i * 4..i * 4 + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                labels[i] = lbl;
            }
        }
        let mut q = Quantized {
            labels,
            palette: vec![[98, 141, 165], [250, 250, 250], [220, 40, 35]],
        };
        let absorbed = absorb_enclosed_counter_false_hues(&mut q, &orig, w, h);
        assert_eq!(absorbed, 0);
        assert!(q.labels.contains(&2), "genuine enclosed red feature must be preserved");
    }

    #[test]
    fn foreign_relapse_guard_runs_when_gradients_enabled() {
        // 4x4: left half blue (0), right half white (1).
        // Boundary pixel (1,1) has original RGB closer to unused/absent brown (2)
        // which does NOT appear in its 4-neighbors -> must snap to palette[0] (blue)
        // even when flat_interiors=false (gradients=true).
        let (w, h) = (4, 4);
        let mut orig = vec![0u8; w * h * 4];
        let mut labels = vec![0u16; w * h];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let lbl = if x < 2 { 0u16 } else { 1u16 };
                let rgb = if x == 1 && y == 1 {
                    [139, 120, 114] // exact brown, absent from 4-neighbors!
                } else if x < 2 {
                    [98, 141, 165]
                } else {
                    [250, 250, 250]
                };
                orig[i * 4..i * 4 + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                labels[i] = lbl;
            }
        }
        // Put one brown pixel far away at (3,3) so swatch 2 is active in q.labels.
        labels[3 * w + 3] = 2;
        let initial_labels = labels.clone();
        let q = Quantized {
            labels,
            palette: vec![[98, 141, 165], [250, 250, 250], [139, 120, 114]],
        };
        let out = apply_cleaned_labels(&orig, &initial_labels, &q, w, h, false);
        let p = (1 * w + 1) * 4;
        assert_eq!(
            &out[p..p + 3],
            &[98, 141, 165],
            "boundary pixel must snap to its label color instead of relapsing to absent brown"
        );
    }

    #[test]
    fn giant_black_outline_uses_local_blue_not_distant_yellow() {
        // 80x40: giant connected black outline (1) touches huge bright yellow block (2) on left (x < 35)
        // and blue hoodie (0) on right (x > 45). Small lilac pocket (3) enclosed inside black outline
        // at x=58..61, y=18..21 has dark blue-gray original pixels [72, 102, 120].
        // Must snap to LOCAL blue (0), NEVER distant yellow (2)!
        let (w, h) = (80, 40);
        let mut orig = vec![0u8; w * h * 4];
        let mut labels = vec![0u16; w * h];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let (rgb, lbl) = if (58..=61).contains(&x) && (18..=21).contains(&y) {
                    ([72, 102, 120], 3u16) // lilac pocket inside black outline
                } else if (30..=66).contains(&x) && (12..=27).contains(&y) {
                    ([12, 12, 14], 1u16) // giant connected black outline
                } else if x < 35 {
                    ([248, 232, 48], 2u16) // huge distant yellow graffiti
                } else {
                    ([98, 141, 165], 0u16) // local blue hoodie
                };
                orig[i * 4..i * 4 + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                labels[i] = lbl;
            }
        }
        let mut q = Quantized {
            labels,
            palette: vec![
                [98, 141, 165],  // 0: blue
                [12, 12, 14],    // 1: black
                [248, 232, 48],  // 2: yellow
                [209, 198, 216], // 3: lilac
            ],
        };
        let absorbed = absorb_enclosed_counter_false_hues(&mut q, &orig, w, h);
        assert_eq!(absorbed, 1);
        for y in 18..=21 {
            for x in 58..=61 {
                assert_ne!(q.labels[y * w + x], 2, "must NEVER pull distant yellow into black outline");
                assert_eq!(q.labels[y * w + x], 0, "pocket should snap to local blue hoodie");
            }
        }
    }

    #[test]
    fn absorbs_sap_std_brown_notch_near_blue_endpoint() {
        // 24x24: Blue [98,141,165] (0), White [250,250,250] (1), small notch between them labeled
        // Brown [140,120,114] (2) whose original pixels are [123,139,144] (t ≈ 0.044 near blue).
        let (w, h) = (24, 24);
        let mut orig = vec![0u8; w * h * 4];
        let mut labels = vec![0u16; w * h];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let (rgb, lbl) = if (10..=13).contains(&x) && (10..=13).contains(&y) {
                    ([123, 139, 144], 2u16)
                } else if x < 12 {
                    ([98, 141, 165], 0u16)
                } else {
                    ([250, 250, 250], 1u16)
                };
                orig[i * 4..i * 4 + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                labels[i] = lbl;
            }
        }
        let mut q = Quantized {
            labels,
            palette: vec![[98, 141, 165], [250, 250, 250], [140, 120, 114]],
        };
        let absorbed = absorb_slivers_and_false_hues(&mut q, &orig, w, h);
        assert_eq!(absorbed, 1);
        assert!(!q.labels.contains(&2), "brown notch near blue endpoint must be absorbed");
        assert_eq!(q.labels[11 * w + 11], 0, "brown notch pixels must snap to blue");
    }

    #[test]
    fn absorbs_shadowed_blue_p_counter_with_opposite_hue_to_brown() {
        // Measured pixels inside the enclosed 'P' counter of SAP STD: shadowed cool blue [115,130,138]
        // inside white [250,250,250] on blue hoodie [98,141,165], mis-labeled brown [140,120,114].
        // OKLab chroma points toward blue (same sign as hoodie) and opposite to brown.
        let (w, h) = (24, 24);
        let mut orig = vec![0u8; w * h * 4];
        let mut labels = vec![0u16; w * h];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let (rgb, lbl) = if (10..=11).contains(&x) && (10..=13).contains(&y) {
                    ([115, 130, 138], 2u16)
                } else if (5..=17).contains(&x) && (5..=17).contains(&y) {
                    ([250, 250, 250], 1u16)
                } else {
                    ([98, 141, 165], 0u16)
                };
                orig[i * 4..i * 4 + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                labels[i] = lbl;
            }
        }
        let mut q = Quantized {
            labels,
            palette: vec![[98, 141, 165], [250, 250, 250], [140, 120, 114]],
        };
        let absorbed = absorb_enclosed_counter_false_hues(&mut q, &orig, w, h);
        assert_eq!(absorbed, 1);
        assert!(!q.labels.contains(&2), "shadowed-blue 'P' counter mis-labeled brown must be absorbed");
        assert_eq!(q.labels[11 * w + 10], 0, "'P' counter pixels must snap to blue hoodie");
    }

}
