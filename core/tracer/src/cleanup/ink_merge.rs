//! Merges dirty near-neutral dark charcoal AA bins into true ink and collapses twin swatches.

use trace::{Quantized, TRANSPARENT};

use super::color_math::rgb_dist;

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

}
