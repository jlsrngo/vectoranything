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

/// Builds a binary ink wall mask (`true` = wall) with 1px morphological closing
/// (`dilate` then `erode`, 8-connected) so tiny hairline breaks in comic outlines
/// do not let neighboring regions bleed together during region palette consolidation.
pub(crate) fn close_ink_gaps_mask(ink_rgba: &[u8], w: usize, h: usize, lum_cut: f32) -> Vec<bool> {
    let n = w * h;
    if n == 0 || ink_rgba.len() != n * 4 {
        return vec![false; n];
    }
    let mut raw = vec![false; n];
    for i in 0..n {
        let p = i * 4;
        let lum = 0.299 * ink_rgba[p] as f32
            + 0.587 * ink_rgba[p + 1] as f32
            + 0.114 * ink_rgba[p + 2] as f32;
        raw[i] = lum < lum_cut;
    }
    // 1px dilate (3x3)
    let mut dil = vec![false; n];
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut hit = false;
            'd: for yy in y0..=y1 {
                for xx in x0..=x1 {
                    if raw[yy * w + xx] {
                        hit = true;
                        break 'd;
                    }
                }
            }
            dil[y * w + x] = hit;
        }
    }
    // 1px erode (3x3)
    let mut closed = vec![false; n];
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            if !dil[y * w + x] {
                continue;
            }
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut all_on = true;
            'e: for yy in y0..=y1 {
                for xx in x0..=x1 {
                    if !dil[yy * w + xx] {
                        all_on = false;
                        break 'e;
                    }
                }
            }
            closed[y * w + x] = all_on;
        }
    }
    closed
}

/// Closes isolated 1px breaks/pinholes inside separated ink outlines without fattening
/// strokes or filling 2px white gaps between parallel cross-hatching lines.
///
/// Only fills a light pixel when at least one opposite neighbor pair (N+S, E+W, NW+SE,
/// or NE+SW) is solidly dark ink AND at least 4 of its 8 neighbors are dark ink.
pub(crate) fn close_small_ink_breaks_rgba(ink_rgba: &mut [u8], w: usize, h: usize) -> usize {
    let n = w * h;
    if w < 3 || h < 3 || ink_rgba.len() != n * 4 {
        return 0;
    }
    let is_dark = |x: usize, y: usize, buf: &[u8]| -> bool {
        let p = (y * w + x) * 4;
        let lum = 0.299 * buf[p] as f32 + 0.587 * buf[p + 1] as f32 + 0.114 * buf[p + 2] as f32;
        lum < 145.0
    };
    let src = ink_rgba.to_vec();
    let mut closed = 0usize;
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            if is_dark(x, y, &src) {
                continue;
            }
            let nw = is_dark(x - 1, y - 1, &src);
            let nn = is_dark(x, y - 1, &src);
            let ne = is_dark(x + 1, y - 1, &src);
            let ww = is_dark(x - 1, y, &src);
            let ee = is_dark(x + 1, y, &src);
            let sw = is_dark(x - 1, y + 1, &src);
            let ss = is_dark(x, y + 1, &src);
            let se = is_dark(x + 1, y + 1, &src);
            let bridged = (nn && ss) || (ww && ee) || (nw && se) || (ne && sw);
            let count = [nw, nn, ne, ww, ee, sw, ss, se].into_iter().filter(|&b| b).count();
            if bridged && count >= 4 {
                let p = (y * w + x) * 4;
                let mut sum = 0u32;
                let mut cnt = 0u32;
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let (nx, ny) = ((x as i32 + dx) as usize, (y as i32 + dy) as usize);
                        if is_dark(nx, ny, &src) {
                            sum += src[(ny * w + nx) * 4] as u32;
                            cnt += 1;
                        }
                    }
                }
                let v = (sum / cnt.max(1)).min(95) as u8;
                ink_rgba[p] = v;
                ink_rgba[p + 1] = v;
                ink_rgba[p + 2] = v;
                closed += 1;
            }
        }
    }
    closed
}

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

    #[test]
    fn closes_1px_ink_pinhole_without_filling_wide_gap() {
        let (w, h) = (16usize, 16usize);
        let mut ink = vec![255u8; w * h * 4];
        // Horizontal thick stroke with a 1px pinhole at (8, 5)
        for y in 4..=6 {
            for x in 2..14 {
                if x == 8 && y == 5 {
                    continue;
                }
                let p = (y * w + x) * 4;
                ink[p] = 0;
                ink[p + 1] = 0;
                ink[p + 2] = 0;
            }
        }
        // Two parallel horizontal lines separated by a 2px white gap (y=11..=12)
        for x in 2..14 {
            for y in [10usize, 13usize] {
                let p = (y * w + x) * 4;
                ink[p] = 0;
                ink[p + 1] = 0;
                ink[p + 2] = 0;
            }
        }
        let closed = close_small_ink_breaks_rgba(&mut ink, w, h);
        assert_eq!(closed, 1, "only the 1px pinhole should close");
        let ph = (5 * w + 8) * 4;
        assert!(ink[ph] < 100, "pinhole should be sealed");
        let pg = (11 * w + 8) * 4;
        assert_eq!(ink[pg], 255, "2px gap between parallel lines must stay open");
    }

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
