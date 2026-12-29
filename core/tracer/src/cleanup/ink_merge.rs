//! Merges dirty near-neutral dark charcoal AA bins into true ink and collapses twin swatches.

use std::collections::HashMap;

use trace::{Quantized, TRANSPARENT};

use super::color_math::{rgb_dist, rgb_dist2, segment_offset};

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
            let lum = luma(c);
            let chr = chroma(c);
            // Very dark neutral charcoal (e.g. #262524 next to #020203) is always duplicate ink
            // regardless of pixel count. Lighter dark grays (48..=64) still require smaller share
            // so intentional medium-dark gray fills stay intact.
            let is_dup_ink = lum <= 48.0 && chr <= 18;
            let is_minor_dark_aa = lum <= 64.0 && chr <= 18 && counts[i] < counts[ink_idx];
            if is_dup_ink || is_minor_dark_aa {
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

/// Welds split dark-ink outline swatches (e.g. `#180a0c` + `#3c1a15` + `#49251c` along warm
/// espresso/charcoal outlines) into a single unified ink swatch when they are close in RGB
/// (`<= 58`) AND directly touch the active ink swatch along a meaningful share of their border.
/// Runs iteratively so chained rim swatches weld cleanly after the inner rim merges.
///
/// Chromatic dark fills (such as dark navy, dark green, or saturated maroon) fail the RGB
/// distance / chroma / border-adjacency checks and remain strictly separate.
pub(crate) fn merge_split_dark_ink_outlines(q: &mut Quantized, w: usize, h: usize) -> usize {
    let k = q.palette.len();
    let n = w * h;
    if k < 3 || n == 0 || q.labels.len() != n {
        return 0;
    }

    let mut counts = vec![0usize; k];
    for &l in &q.labels {
        if l != TRANSPARENT && (l as usize) < k {
            counts[l as usize] += 1;
        }
    }

    let luma = |c: [u8; 3]| -> f64 { 0.299 * c[0] as f64 + 0.587 * c[1] as f64 + 0.114 * c[2] as f64 };
    let chroma = |c: [u8; 3]| -> u8 { c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2]) };
    let to_f64 = |c: [u8; 3]| -> [f64; 3] { [c[0] as f64, c[1] as f64, c[2] as f64] };

    // Anchor on the darkest low-chroma ink swatch (neutral black or deep espresso).
    let Some(ink_idx) = (0..k)
        .filter(|&i| counts[i] > 0 && luma(q.palette[i]) < 34.0 && chroma(q.palette[i]) <= 32)
        .min_by(|&a, &b| {
            luma(q.palette[a])
                .partial_cmp(&luma(q.palette[b]))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    else {
        return 0;
    };

    let ink_lbl = ink_idx as u16;
    let mut merged = 0usize;
    let mut sum_r = q.palette[ink_idx][0] as u64 * counts[ink_idx] as u64;
    let mut sum_g = q.palette[ink_idx][1] as u64 * counts[ink_idx] as u64;
    let mut sum_b = q.palette[ink_idx][2] as u64 * counts[ink_idx] as u64;
    let mut total_ink = counts[ink_idx] as u64;

    for _pass in 0..4 {
        let cur_ink = if total_ink > 0 {
            [
                (sum_r / total_ink) as f64,
                (sum_g / total_ink) as f64,
                (sum_b / total_ink) as f64,
            ]
        } else {
            to_f64(q.palette[ink_idx])
        };

        let mut cands: Vec<(usize, f64)> = (0..k)
            .filter_map(|i| {
                if i == ink_idx || counts[i] == 0 {
                    return None;
                }
                let c = q.palette[i];
                if luma(c) > 60.0 || chroma(c) > 50 {
                    return None;
                }
                let dist = rgb_dist(to_f64(c), cur_ink);
                (dist <= 58.0).then_some((i, dist))
            })
            .collect();
        if cands.is_empty() {
            break;
        }
        cands.sort_by(|a, b| a.1.total_cmp(&b.1));

        let mut pass_merged = 0usize;
        for (ci, dist) in cands {
            if counts[ci] == 0 {
                continue;
            }
            let lbl = ci as u16;
            let mut touch_ink = 0usize;
            let mut touch_other = 0usize;
            for y in 0..h {
                let row = y * w;
                for x in 0..w {
                    let i = row + x;
                    if q.labels[i] != lbl {
                        continue;
                    }
                    for nb in [
                        (x > 0).then(|| i - 1),
                        (x + 1 < w).then(|| i + 1),
                        (y > 0).then(|| i - w),
                        (y + 1 < h).then(|| i + w),
                    ]
                    .into_iter()
                    .flatten()
                    {
                        let nl = q.labels[nb];
                        if nl == lbl || nl == TRANSPARENT {
                            continue;
                        }
                        if nl == ink_lbl {
                            touch_ink += 1;
                        } else {
                            touch_other += 1;
                        }
                    }
                }
            }
            let total_border = touch_ink + touch_other;
            if total_border == 0 {
                continue;
            }
            let ink_share = touch_ink as f64 / total_border as f64;
            let min_share = if dist <= 48.0 { 0.16 } else { 0.22 };
            if ink_share >= min_share {
                for l in &mut q.labels {
                    if *l == lbl {
                        *l = ink_lbl;
                    }
                }
                sum_r += q.palette[ci][0] as u64 * counts[ci] as u64;
                sum_g += q.palette[ci][1] as u64 * counts[ci] as u64;
                sum_b += q.palette[ci][2] as u64 * counts[ci] as u64;
                total_ink += counts[ci] as u64;
                counts[ink_idx] += counts[ci];
                counts[ci] = 0;
                merged += 1;
                pass_merged += 1;
            }
        }
        if pass_merged == 0 {
            break;
        }
    }

    if merged > 0 && total_ink > 0 {
        q.palette[ink_idx] = [
            (sum_r / total_ink).min(255) as u8,
            (sum_g / total_ink).min(255) as u8,
            (sum_b / total_ink).min(255) as u8,
        ];
    }
    merged
}

/// Merges very small residual swatches (share `<= 0.8%` for similar colors, or `<= 2.5%`
/// for tight linear-segment AA blend halos like `#700411` or `#e2cfbd` along ink↔fill edges)
/// into their touching neighbors.
///
/// True dark ink (`luma < 34 && chroma <= 32`) and genuinely distinct small accents
/// (such as a bright blue eye or yellow sparkle) are strictly preserved.
pub(crate) fn merge_tiny_fringe_swatches(
    q: &mut Quantized,
    orig_rgba: &[u8],
    w: usize,
    h: usize,
) -> usize {
    let k = q.palette.len();
    let n = w * h;
    if k < 3 || n == 0 || q.labels.len() != n || orig_rgba.len() < n * 4 {
        return 0;
    }

    let mut counts = vec![0usize; k];
    let mut total_opaque = 0usize;
    for &l in &q.labels {
        if l != TRANSPARENT && (l as usize) < k {
            counts[l as usize] += 1;
            total_opaque += 1;
        }
    }
    if total_opaque < 200 {
        return 0;
    }

    let mut active_count = counts.iter().filter(|&&c| c > 0).count();
    if active_count <= 2 {
        return 0;
    }

    let luma = |c: [u8; 3]| -> f64 { 0.299 * c[0] as f64 + 0.587 * c[1] as f64 + 0.114 * c[2] as f64 };
    let chroma = |c: [u8; 3]| -> u8 { c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2]) };
    let to_f64 = |c: [u8; 3]| -> [f64; 3] { [c[0] as f64, c[1] as f64, c[2] as f64] };

    // Sort candidate fringe swatches ascending by pixel count.
    let mut candidates: Vec<usize> = (0..k)
        .filter(|&i| {
            let c = counts[i];
            c > 0
                && (c as f64) <= (total_opaque as f64) * 0.025
                && !(luma(q.palette[i]) < 34.0 && chroma(q.palette[i]) <= 32)
        })
        .collect();
    candidates.sort_by_key(|&i| counts[i]);

    let mut merged = 0usize;
    for ci in candidates {
        if active_count <= 2 || counts[ci] == 0 {
            continue;
        }
        let share = counts[ci] as f64 / total_opaque as f64;
        let lbl = ci as u16;
        let mut border: HashMap<u16, usize> = HashMap::new();
        let mut pixels = Vec::with_capacity(counts[ci]);
        for i in 0..n {
            if q.labels[i] != lbl {
                continue;
            }
            pixels.push(i);
            let (x, y) = (i % w, i / w);
            for nb in [
                (x > 0).then(|| i - 1),
                (x + 1 < w).then(|| i + 1),
                (y > 0).then(|| i - w),
                (y + 1 < h).then(|| i + w),
            ]
            .into_iter()
            .flatten()
            {
                let nl = q.labels[nb];
                if nl != lbl && nl != TRANSPARENT && (nl as usize) < k {
                    *border.entry(nl).or_insert(0) += 1;
                }
            }
        }
        if border.is_empty() {
            continue;
        }
        let mut nbrs: Vec<(u16, usize)> = border.into_iter().collect();
        nbrs.sort_by(|a, b| b.1.cmp(&a.1));
        let top = nbrs.len().min(6);
        let c_self = to_f64(q.palette[ci]);

        // Condition 1: tight linear blend between two touching neighbors (e.g. #700411 or #e2cfbd).
        let mut best_pair: Option<(u16, u16, f64)> = None;
        let max_off = if share <= 0.008 { 34.0 } else { 22.0 };
        let max_ratio = if share <= 0.008 { 0.24 } else { 0.15 };
        for i in 0..top {
            for j in (i + 1)..top {
                let (a, b) = (nbrs[i].0, nbrs[j].0);
                let (ca, cb) = (to_f64(q.palette[a as usize]), to_f64(q.palette[b as usize]));
                let seg_len = rgb_dist(ca, cb);
                if seg_len < 30.0 {
                    continue;
                }
                if let Some(off) = segment_offset(c_self, ca, cb, seg_len) {
                    let ratio = off / seg_len;
                    if off <= max_off && ratio <= max_ratio && best_pair.is_none_or(|(_, _, br)| ratio < br) {
                        best_pair = Some((a, b, ratio));
                    }
                }
            }
        }

        if let Some((a, b, _)) = best_pair {
            let (ca, cb) = (to_f64(q.palette[a as usize]), to_f64(q.palette[b as usize]));
            let mut moved_a = 0usize;
            let mut moved_b = 0usize;
            for idx in pixels {
                let p = idx * 4;
                let px = [orig_rgba[p] as f64, orig_rgba[p + 1] as f64, orig_rgba[p + 2] as f64];
                if rgb_dist2(px, ca) <= rgb_dist2(px, cb) {
                    q.labels[idx] = a;
                    moved_a += 1;
                } else {
                    q.labels[idx] = b;
                    moved_b += 1;
                }
            }
            counts[a as usize] += moved_a;
            counts[b as usize] += moved_b;
            counts[ci] = 0;
            active_count -= 1;
            merged += 1;
            continue;
        }

        // Condition 2: closely similar to a touching neighbor (strictly <= 0.8% share).
        if share <= 0.008 {
            if let Some((best_nb, _best_dist)) = nbrs
                .iter()
                .take(top)
                .map(|&(nl, _)| (nl, rgb_dist(c_self, to_f64(q.palette[nl as usize]))))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .filter(|&(_, d)| d <= 45.0)
            {
                for idx in pixels {
                    q.labels[idx] = best_nb;
                }
                counts[best_nb as usize] += counts[ci];
                counts[ci] = 0;
                active_count -= 1;
                merged += 1;
            }
        }
    }

    merged
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn merges_tiny_maroon_fringe_but_preserves_distinct_blue_accent() {
        let (w, h) = (40usize, 40usize); // 1600 px; <= 0.8% = <= 12 px
        let mut labels = vec![0u16; w * h]; // black outer
        let mut orig = vec![0u8; w * h * 4];
        let palette = vec![
            [12, 12, 14],    // 0: black bg
            [220, 32, 36],   // 1: red circle
            [112, 4, 17],    // 2: #700411 tiny blend fringe
            [35, 130, 245],  // 3: distinct tiny blue accent
        ];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let l = if (10..30).contains(&x) && (10..30).contains(&y) {
                    1u16
                } else {
                    0u16
                };
                labels[i] = l;
            }
        }
        // 6 pixels of #700411 along the red<->black seam (0.375% share)
        for x in 12..18 {
            labels[10 * w + x] = 2;
        }
        // 6 pixels of distinct bright blue along the seam (0.375% share)
        for x in 22..28 {
            labels[29 * w + x] = 3;
        }
        for (i, &l) in labels.iter().enumerate() {
            let c = palette[l as usize];
            orig[i * 4..i * 4 + 4].copy_from_slice(&[c[0], c[1], c[2], 255]);
        }

        let mut q = Quantized { labels, palette };
        let merged = merge_tiny_fringe_swatches(&mut q, &orig, w, h);
        assert_eq!(merged, 1, "only #700411 fringe should merge");
        assert!(!q.labels.contains(&2), "#700411 blend fringe must be absorbed");
        assert!(q.labels.contains(&3), "distinct bright blue accent must be preserved");
    }

    #[test]
    fn merges_dominant_near_black_charcoal_but_keeps_medium_dark_gray() {
        let mut labels = Vec::new();
        labels.extend(std::iter::repeat_n(0u16, 40));  // #020203 (luma ~2)
        labels.extend(std::iter::repeat_n(1u16, 120)); // #262524 (luma ~37, LARGER than #020203!)
        labels.extend(std::iter::repeat_n(2u16, 200)); // #3d3d3d (luma ~61, large intentional dark gray)
        labels.extend(std::iter::repeat_n(3u16, 60));  // #f5f5f5 (white)
        let palette = vec![
            [2, 2, 3],
            [38, 37, 36],
            [61, 61, 61],
            [245, 245, 245],
        ];
        let mut q = Quantized { labels, palette };
        let merged = merge_dirty_ink_and_twin_swatches(&mut q);
        assert_eq!(merged, 1, "only #262524 charcoal should merge into #020203");
        assert!(!q.labels.contains(&1), "#262524 must merge into #020203");
        assert!(q.labels.contains(&2), "larger #3d3d3d dark gray must remain separate");
    }

    #[test]
    fn welds_split_espresso_ink_outlines_while_preserving_dark_navy() {
        let (w, h) = (32usize, 32usize);
        let mut labels = vec![3u16; w * h]; // cream fill
        // Draw a 4px horizontal espresso outline split into #180a0c core (0) + #3c1a15 rim (1)
        for x in 2..30 {
            labels[10 * w + x] = 0;
            labels[11 * w + x] = 0;
            labels[12 * w + x] = 1; // directly touches core along the whole stroke
        }
        // Separate dark navy fill block (2) far from ink
        for y in 20..28 {
            for x in 10..22 {
                labels[y * w + x] = 2;
            }
        }
        let mut q = Quantized {
            labels,
            palette: vec![
                [24, 10, 12],    // 0: #180a0c dark espresso core
                [60, 26, 21],    // 1: #3c1a15 espresso outline rim (chroma 39)
                [18, 36, 78],    // 2: #12244e dark navy fill (chroma 60, dist 71)
                [252, 244, 224], // 3: cream fill
            ],
        };
        let merged = merge_split_dark_ink_outlines(&mut q, w, h);
        assert_eq!(merged, 1, "espresso rim #3c1a15 must weld into core #180a0c");
        assert!(!q.labels.contains(&1), "split espresso rim must be welded");
        assert!(q.labels.contains(&2), "dark navy block must remain separate");
    }

    #[test]
    fn welds_chained_espresso_rim_swatches_iteratively() {
        let (w, h) = (32usize, 32usize);
        let mut labels = vec![4u16; w * h]; // cream fill
        // Core #180a0c (0), inner rim #3c1a15 (1), outer rim #49251c (2, dist 58.2 from #180a0c
        // but only 44.5 from merged #240f0f), and separate dark red fill #6e1b18 (3, chroma 86).
        for x in 2..30 {
            labels[10 * w + x] = 0;
            labels[11 * w + x] = 0;
            labels[12 * w + x] = 1;
            labels[13 * w + x] = 2;
        }
        for y in 20..28 {
            for x in 8..24 {
                labels[y * w + x] = 3;
            }
        }
        let mut q = Quantized {
            labels,
            palette: vec![
                [24, 10, 12],    // 0: #180a0c
                [60, 26, 21],    // 1: #3c1a15
                [73, 37, 28],    // 2: #49251c
                [110, 27, 24],   // 3: #6e1b18 saturated dark red
                [252, 244, 224], // 4: cream
            ],
        };
        let merged = merge_split_dark_ink_outlines(&mut q, w, h);
        assert_eq!(merged, 2, "both inner and outer espresso rims must weld iteratively");
        assert!(!q.labels.contains(&1));
        assert!(!q.labels.contains(&2));
        assert!(q.labels.contains(&3), "saturated dark red fill must remain separate");
    }
}
