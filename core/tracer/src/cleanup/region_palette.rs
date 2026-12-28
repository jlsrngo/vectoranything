//! Per-ink-bounded-region dominant palette consolidation.

use std::collections::VecDeque;

use trace::{Quantized, TRANSPARENT};

use super::color_math::{rgb_dist, same_hue_family};
use super::ink_gaps::close_ink_gaps_mask;
use super::ink_merge::merge_dirty_ink_and_twin_swatches;

/// Consolidates similar minority palette swatches into the dominant swatch **within each
/// ink-bounded region** (e.g. face skin, mushroom dot, coin face, letter stroke).
///
/// Unlike global palette merging, this keeps genuinely distinct shades alive elsewhere in
/// the artwork while collapsing minor similar patches inside a single enclosed shape into
/// one clean object — eliminating hairline abutting seams (like peach cheek seams).
///
/// Returns the number of region-local swatch remappings performed.
pub(crate) fn consolidate_region_palettes(
    flat_rgba: &mut [u8],
    ink_rgba: &[u8],
    w: usize,
    h: usize,
    colors: u32,
    merge: crate::ColorMerge,
) -> usize {
    let n = w * h;
    if n == 0 || flat_rgba.len() != n * 4 || ink_rgba.len() != n * 4 || colors < 3 {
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
    let mut q = trace::quantize(&raster, &params);
    merge_dirty_ink_and_twin_swatches(&mut q);
    let wall = close_ink_gaps_mask(ink_rgba, w, h, 175.0);
    let before = q.labels.clone();
    let remapped = consolidate_quantized_regions(&mut q, &wall, w, h, true, merge);
    if remapped > 0 {
        for i in 0..n {
            if wall[i] || q.labels[i] == before[i] {
                continue;
            }
            let l = q.labels[i];
            if l != TRANSPARENT && (l as usize) < q.palette.len() {
                let c = q.palette[l as usize];
                let p = i * 4;
                flat_rgba[p] = c[0];
                flat_rgba[p + 1] = c[1];
                flat_rgba[p + 2] = c[2];
            }
        }
    }
    remapped
}

/// Regular single-layer variant of per-region palette consolidation using dark-neutral
/// pixels inside `q` as region walls.
pub(crate) fn consolidate_quantized_by_dark_walls(
    q: &mut Quantized,
    w: usize,
    h: usize,
    merge: crate::ColorMerge,
) -> usize {
    let n = w * h;
    if n == 0 || q.labels.len() != n || q.palette.len() < 3 {
        return 0;
    }
    let luma = |c: [u8; 3]| -> f64 { 0.299 * c[0] as f64 + 0.587 * c[1] as f64 + 0.114 * c[2] as f64 };
    let chroma = |c: [u8; 3]| -> u8 { c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2]) };
    let mut wall = vec![false; n];
    for i in 0..n {
        let l = q.labels[i];
        if l == TRANSPARENT || (l as usize) >= q.palette.len() {
            wall[i] = true;
            continue;
        }
        let c = q.palette[l as usize];
        wall[i] = luma(c) < 52.0 && chroma(c) <= 28;
    }
    consolidate_quantized_regions(q, &wall, w, h, false, merge)
}

fn consolidate_quantized_regions(
    q: &mut Quantized,
    wall: &[bool],
    w: usize,
    h: usize,
    allow_tiny_cross_hue: bool,
    merge: crate::ColorMerge,
) -> usize {
    let n = w * h;
    let k = q.palette.len();
    if k < 2 || q.labels.len() != n || wall.len() != n {
        return 0;
    }

    let area_scale = (n as f64 / (1472.0 * 1970.0)).clamp(0.15, 4.0);
    let min_region_area = (36.0 * area_scale).round().max(16.0) as usize;
    let max_tiny_region = (2_600.0 * area_scale).round() as usize;
    // Skip giant open backgrounds covering >45% of the canvas so unrelated foreground objects
    // that leak around the border are never flattened together.
    let max_region_area = (n as f64 * 0.45).round() as usize;

    let luma = |c: [u8; 3]| -> f64 { 0.299 * c[0] as f64 + 0.587 * c[1] as f64 + 0.114 * c[2] as f64 };
    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    let mut region = Vec::new();
    let mut counts = vec![0usize; k];
    let mut remapped_pairs = 0usize;

    for start in 0..n {
        if visited[start] || wall[start] {
            continue;
        }
        let start_lbl = q.labels[start];
        if start_lbl == TRANSPARENT || (start_lbl as usize) >= k {
            continue;
        }
        visited[start] = true;
        region.clear();
        counts.fill(0);
        queue.push_back(start);

        while let Some(i) = queue.pop_front() {
            let l = q.labels[i];
            region.push(i);
            if l != TRANSPARENT && (l as usize) < k {
                counts[l as usize] += 1;
            }
            let (x, y) = (i % w, i / w);
            let nbrs = [
                (x > 0).then(|| i - 1),
                (x + 1 < w).then(|| i + 1),
                (y > 0).then(|| i - w),
                (y + 1 < h).then(|| i + w),
            ];
            for nb in nbrs.into_iter().flatten() {
                if !visited[nb] && !wall[nb] {
                    let nl = q.labels[nb];
                    if nl != TRANSPARENT && (nl as usize) < k {
                        visited[nb] = true;
                        queue.push_back(nb);
                    }
                }
            }
        }

        let area = region.len();
        if area < min_region_area || area > max_region_area {
            continue;
        }

        let mut active: Vec<(usize, usize)> = counts
            .iter()
            .enumerate()
            .filter(|&(_, &cnt)| cnt > 0)
            .map(|(idx, &cnt)| (idx, cnt))
            .collect();
        if active.len() < 2 {
            continue;
        }
        active.sort_by(|a, b| b.1.cmp(&a.1));

        let is_tiny = area <= max_tiny_region;
        let dom_top_share = active[0].1 as f64 / area as f64;
        let mut remap: Vec<usize> = (0..k).collect();
        let mut region_changed = false;

        let (dom_ratio, close_d, close_sh, close_dl, hue_sh, hue_d, hue_dl, hue_deg, tiny_sh, tiny_d, tiny_hd, tiny_deg) =
            match merge {
                crate::ColorMerge::Ringan => (240usize, 28.0, 0.18, 18.0, 0.14, 48.0, 26.0, 12.0, 0.10, 36.0, 56.0, 18.0),
                crate::ColorMerge::Sedang => (185usize, 40.0, 0.30, 28.0, 0.28, 72.0, 40.0, 15.0, 0.14, 48.0, 75.0, 24.0),
                crate::ColorMerge::Maksimal => (125usize, 52.0, 0.44, 38.0, 0.44, 88.0, 54.0, 18.0, 0.20, 58.0, 86.0, 28.0),
            };

        // Consider every minority swatch inside this region against larger dominant swatches.
        for pos in 1..active.len() {
            let (m_idx, m_cnt) = active[pos];
            let m_rgb = q.palette[m_idx];
            let m_lum = luma(m_rgb);
            // Protect pure white specular highlights (eyes, nose shine, glove shine).
            if m_lum >= 244.0 {
                continue;
            }
            let m_share = m_cnt as f64 / area as f64;

            let mut best_target: Option<(usize, f64)> = None;
            for &(d_idx, d_cnt) in &active[..pos] {
                // Only merge into a swatch already kept as a dominant representative (not dropped).
                if remap[d_idx] != d_idx {
                    continue;
                }
                // Dominant swatch must genuinely outweigh the minority swatch inside this region.
                if d_cnt * 100 < m_cnt * dom_ratio {
                    continue;
                }
                let d_rgb = q.palette[d_idx];
                let d_lum = luma(d_rgb);
                let dist = rgb_dist(
                    [m_rgb[0] as f64, m_rgb[1] as f64, m_rgb[2] as f64],
                    [d_rgb[0] as f64, d_rgb[1] as f64, d_rgb[2] as f64],
                );
                let dlum = (m_lum - d_lum).abs();

                // Rule 1: Very similar shade (e.g. peach cheek A/B, yellow twins) — unify!
                let close_shade = dist <= close_d && m_share <= close_sh && dlum <= close_dl;
                // Rule 2: Same-hue minor shading band (e.g. cheek/nose #f7d8cd<->#f2c4a1 dlum=18.3,
                // mushroom dot #d64664<->#9d324b dlum=31.6) — keeps darker coin rims (dlum>=64) intact.
                let same_hue_minor = m_share <= hue_sh
                    && dist <= hue_d
                    && dlum <= hue_dl
                    && same_hue_family(m_rgb, d_rgb, hue_deg);
                // Rule 3: On small enclosed shapes (e.g. sparkle star, single letter), snap tiny
                // foreign color bleeds into a clear dominant fill, never merging opposite-hue
                // metallic silver into warm peach/orange (dh ~176°).
                let tiny_bleed = allow_tiny_cross_hue
                    && is_tiny
                    && d_idx == active[0].0
                    && dom_top_share >= 0.58
                    && m_share <= tiny_sh
                    && (dist <= tiny_d
                        || (dist <= tiny_hd && same_hue_family(m_rgb, d_rgb, tiny_deg)));

                if (close_shade || same_hue_minor || tiny_bleed)
                    && best_target.map_or(true, |(_, bd)| dist < bd)
                {
                    best_target = Some((d_idx, dist));
                }
            }

            if let Some((target, _)) = best_target {
                remap[m_idx] = target;
                region_changed = true;
                remapped_pairs += 1;
            }
        }

        if region_changed {
            for &idx in &region {
                let l = q.labels[idx];
                if l != TRANSPARENT && (l as usize) < k {
                    let nl = remap[l as usize] as u16;
                    if nl != l {
                        q.labels[idx] = nl;
                    }
                }
            }
        }
    }

    remapped_pairs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn consolidates_minor_similar_cheek_shade_per_region_only() {
        let (w, h) = (64usize, 64usize);
        let mut flat = vec![255u8; w * h * 4];
        let mut ink = vec![255u8; w * h * 4];
        // Ink box around left cell (face: x=2..30, y=2..62) and right cell (shirt: x=34..62, y=2..62)
        // Plus a 1px gap in the middle wall to verify morphological closing seals it!
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * 4;
                let on_border = x < 2 || x >= w - 2 || y < 2 || y >= h - 2 || (x >= 30 && x <= 33 && y != 30);
                if on_border {
                    ink[p] = 0;
                    ink[p + 1] = 0;
                    ink[p + 2] = 0;
                }
                if x >= 2 && x < 30 && y >= 2 && y < h - 2 {
                    // Dominant warm peach face (#f3c6a2)
                    flat[p] = 243;
                    flat[p + 1] = 198;
                    flat[p + 2] = 162;
                }
                if x >= 34 && x < w - 2 && y >= 2 && y < h - 2 {
                    // Right cell intentionally dominated by pale blush (#e8ae8c) — must NOT be overwritten by left cell!
                    flat[p] = 232;
                    flat[p + 1] = 174;
                    flat[p + 2] = 140;
                }
            }
        }
        // Minority slightly darker peach patch on cheek (x=6..14, y=10..26) — ~8% of face cell, touching border
        for y in 10..26 {
            for x in 6..14 {
                let p = (y * w + x) * 4;
                flat[p] = 232;
                flat[p + 1] = 174;
                flat[p + 2] = 140;
            }
        }
        // Pure white eye highlight inside face cell (x=20..25, y=20..25) — must remain white!
        for y in 20..25 {
            for x in 20..25 {
                let p = (y * w + x) * 4;
                flat[p] = 255;
                flat[p + 1] = 255;
                flat[p + 2] = 255;
            }
        }

        let remapped = consolidate_region_palettes(&mut flat, &ink, w, h, 8, crate::ColorMerge::Sedang);
        assert!(remapped >= 1, "expected minor cheek shade consolidated, got {remapped}");
        // Cheek patch unified to dominant warm peach
        let p_cheek = (18 * w + 10) * 4;
        assert_eq!(&flat[p_cheek..p_cheek + 3], &[243, 198, 162]);
        // Right cell (separate ink region) keeps its own dominant #e8ae8c!
        let p_right = (30 * w + 48) * 4;
        assert_eq!(&flat[p_right..p_right + 3], &[232, 174, 140]);
        // White highlight stays pure white
        let p_white = (22 * w + 22) * 4;
        assert_eq!(&flat[p_white..p_white + 3], &[255, 255, 255]);
    }

    #[test]
    fn color_merge_maksimal_unifies_mushroom_dot_while_ringan_keeps_shadow() {
        let (w, h) = (64usize, 64usize);
        let mut flat = vec![255u8; w * h * 4];
        let mut ink = vec![255u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * 4;
                let in_box = (16..48).contains(&x) && (16..48).contains(&y);
                let in_inner = (18..46).contains(&x) && (18..46).contains(&y);
                if in_box && !in_inner {
                    ink[p] = 0;
                    ink[p + 1] = 0;
                    ink[p + 2] = 0;
                } else if in_inner && x < 37 {
                    // ~68% bright red (#d64664)
                    flat[p] = 214;
                    flat[p + 1] = 70;
                    flat[p + 2] = 100;
                } else if in_inner {
                    // ~32% darker maroon shadow (#9d324b)
                    flat[p] = 157;
                    flat[p + 1] = 50;
                    flat[p + 2] = 75;
                }
            }
        }
        let mut hafif = flat.clone();
        let n_ringan = consolidate_region_palettes(&mut hafif, &ink, w, h, 8, crate::ColorMerge::Ringan);
        assert_eq!(n_ringan, 0, "Ringan must keep a 32% maroon shadow intact");
        let ps = (32 * w + 42) * 4;
        assert_eq!(&hafif[ps..ps + 3], &[157, 50, 75]);

        let mut maks = flat;
        let n_maks = consolidate_region_palettes(&mut maks, &ink, w, h, 8, crate::ColorMerge::Maksimal);
        assert!(n_maks >= 1, "Maksimal should unify the 32% maroon band into red");
        assert_eq!(&maks[ps..ps + 3], &[214, 70, 100]);
    }

}
