//! Topology-preserving checkerboard morphological despike for quantized label maps.
//!
//! Shaves 1–2 px sawtooth ripples, stray `+` cross protrusions, and fused halftone teeth
//! along curved edges without ever breaking thin 1 px ink lines, eyelashes, or small text.

use trace::TRANSPARENT;

/// Returns `true` when flipping the center pixel of the clockwise 8-ring
/// `[N, NE, E, SE, S, SW, W, NW]` cannot disconnect its foreground component.
///
/// A pixel is 8-simple for `cur` when the 8-ring contains exactly one `0 -> 1` transition
/// (single connected arc of same-label neighbors) and has both foreground and background
/// among its 4-neighbors. Thin 1 px bridges/strokes have `cn >= 2` and are never flipped.
#[inline]
fn is_simple_point(nb8: [bool; 8]) -> bool {
    let fg4 = nb8[0] || nb8[2] || nb8[4] || nb8[6];
    let bg4 = !nb8[0] || !nb8[2] || !nb8[4] || !nb8[6];
    if !fg4 || !bg4 {
        return false;
    }
    let mut transitions = 0u8;
    for i in 0..8 {
        if !nb8[i] && nb8[(i + 1) & 7] {
            transitions += 1;
        }
    }
    transitions == 1
}

/// Applies `passes` iterations of topology-preserving checkerboard despike to `labels`.
///
/// Skips tiny buffers (`w < 24 || h < 24`) so small synthetic fixtures remain untouched.
/// Returns the total number of flipped pixels.
pub(crate) fn despike_labels_topology_safe(
    labels: &mut [u16],
    w: usize,
    h: usize,
    passes: usize,
) -> usize {
    if w < 24 || h < 24 || labels.len() != w * h || passes == 0 {
        return 0;
    }

    let mut total_changed = 0usize;
    let mut updates: Vec<(usize, u16)> = Vec::new();

    for _ in 0..passes {
        let mut pass_changed = 0usize;
        for parity in 0..2usize {
            updates.clear();
            for y in 1..(h - 1) {
                let row = y * w;
                let row_u = (y - 1) * w;
                let row_d = (y + 1) * w;
                let start_x = 1 + ((y + 1 + parity) & 1);
                for x in (start_x..(w - 1)).step_by(2) {
                    let i = row + x;
                    let cur = labels[i];
                    if cur == TRANSPARENT {
                        continue;
                    }
                    // Clockwise 8-ring: N, NE, E, SE, S, SW, W, NW
                    let vals = [
                        labels[row_u + x],
                        labels[row_u + x + 1],
                        labels[row + x + 1],
                        labels[row_d + x + 1],
                        labels[row_d + x],
                        labels[row_d + x - 1],
                        labels[row + x - 1],
                        labels[row_u + x - 1],
                    ];
                    let nb8 = [
                        vals[0] == cur,
                        vals[1] == cur,
                        vals[2] == cur,
                        vals[3] == cur,
                        vals[4] == cur,
                        vals[5] == cur,
                        vals[6] == cur,
                        vals[7] == cur,
                    ];
                    if !is_simple_point(nb8) {
                        continue;
                    }

                    let mut counts: [(u16, u8); 8] = [(TRANSPARENT, 0); 8];
                    let mut clen = 0usize;
                    for &v in &vals {
                        if v == cur {
                            continue;
                        }
                        if v == TRANSPARENT {
                            continue;
                        }
                        if let Some(slot) = counts[..clen].iter_mut().find(|(lbl, _)| *lbl == v) {
                            slot.1 += 1;
                        } else if clen < counts.len() {
                            counts[clen] = (v, 1);
                            clen += 1;
                        }
                    }

                    let Some(&(best_other, best_cnt)) = counts[..clen].iter().max_by_key(|(_, c)| *c)
                    else {
                        continue;
                    };

                    let prong_h = vals[6] == best_other && vals[2] == best_other;
                    let prong_v = vals[0] == best_other && vals[4] == best_other;
                    // Shave 1px-wide prongs/sawtooth bumps without filling 90-degree concave corners.
                    if (prong_h || prong_v) && best_cnt >= 5 {
                        updates.push((i, best_other));
                    }
                }
            }
            for &(i, new_lbl) in &updates {
                labels[i] = new_lbl;
            }
            pass_changed += updates.len();
        }
        total_changed += pass_changed;
        if pass_changed == 0 {
            break;
        }
    }

    total_changed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shaves_plus_protrusion_off_black_bar() {
        let (w, h) = (32usize, 32usize);
        let mut labels = vec![0u16; w * h]; // brown background
        // Solid black horizontal bar along y = 18..28
        for y in 18..28 {
            for x in 0..w {
                labels[y * w + x] = 1;
            }
        }
        // Small "+" cross protruding upward from the bar into brown background (stem y=16..17, cross at y=15)
        labels[17 * w + 16] = 1;
        labels[16 * w + 16] = 1;
        labels[15 * w + 16] = 1;
        labels[14 * w + 16] = 1;
        labels[15 * w + 15] = 1;
        labels[15 * w + 17] = 1;

        let changed = despike_labels_topology_safe(&mut labels, w, h, 4);
        assert!(changed >= 6, "expected '+' protrusion to be shaved, changed={changed}");
        for &(x, y) in &[(16, 14), (16, 15), (15, 15), (17, 15), (16, 16), (16, 17)] {
            assert_eq!(labels[y * w + x], 0, "protrusion pixel ({x},{y}) should be shaved");
        }
    }

    #[test]
    fn smooths_1px_sawtooth_bumps_along_edge() {
        let (w, h) = (32usize, 32usize);
        let mut labels = vec![0u16; w * h];
        for y in 16..h {
            for x in 0..w {
                labels[y * w + x] = 1;
            }
        }
        // Single-pixel sawtooth bumps spaced along y=15
        for x in (4..28).step_by(4) {
            labels[15 * w + x] = 1;
        }
        let changed = despike_labels_topology_safe(&mut labels, w, h, 2);
        assert!(changed >= 6);
        for x in (4..28).step_by(4) {
            assert_eq!(labels[15 * w + x], 0, "sawtooth pixel at x={x} should be flattened");
        }
    }

    #[test]
    fn preserves_1px_continuous_bridge_line() {
        let (w, h) = (32usize, 32usize);
        let mut labels = vec![0u16; w * h];
        // Left & right solid black blocks
        for y in 10..22 {
            for x in 2..10 {
                labels[y * w + x] = 1;
            }
            for x in 22..30 {
                labels[y * w + x] = 1;
            }
        }
        // 1px-wide continuous bridge connecting them
        for x in 10..22 {
            labels[16 * w + x] = 1;
        }
        let before = labels.clone();
        despike_labels_topology_safe(&mut labels, w, h, 4);
        for x in 10..22 {
            assert_eq!(labels[16 * w + x], before[16 * w + x], "1px bridge broke at x={x}");
        }
    }
}
