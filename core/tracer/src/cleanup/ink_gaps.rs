//! Morphological ink wall sealing and isolated 1px outline break closing.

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

/// Seals narrow breaks/cracks cutting across a solid dark-ink outline (such as a chalky paper
/// speck splitting a diagonal roof beam outline) directly on the quantized label map.
///
/// Safety guarantees:
/// - Only fills a non-ink pixel when solid dark-ink runs exist on **both** opposite sides along
///   one of 8 stroke axes within `max_gap_px` (`~3.5 orig_px`).
/// - Requires walking along the perpendicular axis (stopping immediately at dark-ink walls) to
///   encounter **two different non-ink labels** on opposite sides (`lbl_pos != lbl_neg`). This
///   makes it mathematically impossible to bridge parallel cross-hatching / wavy hatching gaps
///   (same fill color on both sides) or fill stipple-dot/letter counters.
pub(crate) fn close_ink_outline_breaks(q: &mut trace::Quantized, w: usize, h: usize) -> usize {
    let n = w * h;
    let k = q.palette.len();
    if w < 5 || h < 5 || q.labels.len() != n || k < 3 {
        return 0;
    }

    let is_ink: Vec<bool> = q
        .palette
        .iter()
        .map(|&c| {
            let luma = 0.299 * c[0] as f64 + 0.587 * c[1] as f64 + 0.114 * c[2] as f64;
            let chroma = c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2]);
            luma < 56.0 && chroma <= 44
        })
        .collect();
    if !is_ink.iter().any(|&b| b) {
        return 0;
    }

    let scale_1d = (n as f64 / (727.0 * 1024.0)).sqrt().clamp(1.0, 4.0);
    let max_gap_px = 3.5 * scale_1d;
    let min_ink_run = (0.75 * scale_1d).round().max(1.0) as i32;
    let min_region_run = (0.75 * scale_1d).round().max(1.0) as usize;
    let perp_probe_px = 3.5 * scale_1d;

    let src = q.labels.clone();
    let label_is_ink = |lbl: u16| -> bool { (lbl as usize) < k && is_ink[lbl as usize] };

    // 8 stroke axes covering all angles within ±11.25°: cardinal, diagonal, and 2:1 knight steps.
    const AXES: [(i32, i32, f64); 8] = [
        (1, 0, 1.0),
        (0, 1, 1.0),
        (1, 1, std::f64::consts::SQRT_2),
        (1, -1, std::f64::consts::SQRT_2),
        (2, 1, 2.2360679775),
        (1, 2, 2.2360679775),
        (2, -1, 2.2360679775),
        (1, -2, 2.2360679775),
    ];

    let probe_ink_end = |x0: i32, y0: i32, dx: i32, dy: i32, max_steps: i32| -> Option<(i32, u16)> {
        let mut hit_step = None;
        let mut hit_lbl = 0u16;
        for s in 1..=max_steps {
            let nx = x0 + dx * s;
            let ny = y0 + dy * s;
            if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                return None;
            }
            let lbl = src[ny as usize * w + nx as usize];
            if label_is_ink(lbl) {
                hit_step = Some(s);
                hit_lbl = lbl;
                break;
            }
        }
        let s0 = hit_step?;
        // Verify solid ink continuation (at least `min_ink_run` consecutive ink steps, checking
        // ±1 pixel along unit step for 2:1 knight axes so thin strokes aren't skipped).
        let udx = dx.signum();
        let udy = dy.signum();
        let hx = x0 + dx * s0;
        let hy = y0 + dy * s0;
        for r in 1..min_ink_run {
            let rx = hx + udx * r;
            let ry = hy + udy * r;
            if rx < 0 || ry < 0 || rx >= w as i32 || ry >= h as i32 {
                return None;
            }
            if !label_is_ink(src[ry as usize * w + rx as usize]) {
                return None;
            }
        }
        Some((s0, hit_lbl))
    };

    // Walks along the perpendicular direction, stopping immediately if a dark-ink wall is hit,
    // and returns a non-ink label backed by at least `min_region_run` consecutive pixels
    // (prefers a solid foreign label reached across a tiny pocket before hitting ink).
    let probe_perp_region =
        |x0: i32, y0: i32, pdx: i32, pdy: i32, max_steps: i32, self_lbl: u16| -> Option<u16> {
            let mut same_run = 0usize;
            let mut foreign_lbl = None;
            let mut foreign_run = 0usize;
            for s in 1..=max_steps {
                let nx = x0 + pdx * s;
                let ny = y0 + pdy * s;
                if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                    break;
                }
                let lbl = src[ny as usize * w + nx as usize];
                if lbl == trace::TRANSPARENT || (lbl as usize) >= k || label_is_ink(lbl) {
                    break;
                }
                if lbl == self_lbl {
                    same_run += 1;
                } else if foreign_lbl == Some(lbl) {
                    foreign_run += 1;
                    if foreign_run >= min_region_run {
                        return Some(lbl);
                    }
                } else {
                    foreign_lbl = Some(lbl);
                    foreign_run = 1;
                    if foreign_run >= min_region_run {
                        return Some(lbl);
                    }
                }
            }
            if same_run >= min_region_run {
                Some(self_lbl)
            } else {
                None
            }
        };

    let mut closed = 0usize;
    for y in 1..(h - 1) {
        let row = y * w;
        for x in 1..(w - 1) {
            let cur = src[row + x];
            if cur == trace::TRANSPARENT || (cur as usize) >= k || label_is_ink(cur) {
                continue;
            }
            let (xi, yi) = (x as i32, y as i32);
            let mut bridge_lbl: Option<u16> = None;

            for &(dx, dy, step_len) in &AXES {
                let max_steps = (max_gap_px / step_len).floor() as i32;
                if max_steps < 1 {
                    continue;
                }
                let Some((s_pos, lbl_a)) = probe_ink_end(xi, yi, dx, dy, max_steps) else {
                    continue;
                };
                let rem_px = max_gap_px - (s_pos as f64) * step_len;
                let rem_steps = ((rem_px / step_len).floor() as i32).max(1);
                let Some((s_neg, lbl_b)) = probe_ink_end(xi, yi, -dx, -dy, rem_steps) else {
                    continue;
                };
                if lbl_a != lbl_b {
                    continue;
                }
                if ((s_pos + s_neg - 1) as f64) * step_len > max_gap_px {
                    continue;
                }

                // Perpendicular unit-like step (`(-dy, dx)` scaled down to unit for 2:1 axes).
                let (pdx, pdy, pstep_len) = if dx.abs() == 2 || dy.abs() == 2 {
                    ((-dy).signum(), dx.signum(), std::f64::consts::SQRT_2)
                } else {
                    (-dy, dx, step_len)
                };
                let p_steps = (perp_probe_px / pstep_len).ceil() as i32;
                let side_pos = probe_perp_region(xi, yi, pdx, pdy, p_steps, cur);
                let side_neg = probe_perp_region(xi, yi, -pdx, -pdy, p_steps, cur);
                if let (Some(la), Some(lb)) = (side_pos, side_neg) {
                    if la != lb {
                        bridge_lbl = Some(lbl_a);
                        break;
                    }
                }
            }

            if let Some(ink_lbl) = bridge_lbl {
                q.labels[row + x] = ink_lbl;
                closed += 1;
            }
        }
    }
    closed
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn closes_diagonal_outline_break_without_bridging_parallel_hatching() {
        // 32x32 canvas:
        // - Top-left triangle (x + y < 22): cream paper (1)
        // - Bottom-right triangle (x + y > 24): red roof (2)
        // - Diagonal dark ink outline (x + y in 22..=24) with a 2px cream crack at x in 11..=12
        // - Two parallel wavy/horizontal dark ink lines inside red roof (y=26 and y=29)
        //   separated by a 2px red gap (y=27..=28) that MUST stay open!
        let (w, h) = (32usize, 32usize);
        let mut labels = vec![1u16; w * h];
        for y in 0..h {
            for x in 0..w {
                let s = x + y;
                labels[y * w + x] = if s < 22 {
                    1
                } else if s <= 24 {
                    if x == 11 || x == 12 { 1 } else { 0 }
                } else {
                    2
                };
            }
        }
        // Parallel hatching lines inside the red region
        for x in 16..30 {
            labels[26 * w + x] = 0;
            labels[29 * w + x] = 0;
        }
        let mut q = trace::Quantized {
            labels,
            palette: vec![[40, 22, 18], [250, 238, 218], [220, 80, 40]],
        };
        let closed = close_ink_outline_breaks(&mut q, w, h);
        assert!(closed > 0, "diagonal outline crack should be sealed");
        // Verify the diagonal crack at (11, 12) and (12, 11) is sealed with ink (0)
        assert_eq!(q.labels[12 * w + 11], 0, "diagonal break should become dark ink");
        assert_eq!(q.labels[11 * w + 12], 0, "diagonal break should become dark ink");
        // Verify the 2px red gap between parallel hatching lines stayed open!
        assert_eq!(q.labels[27 * w + 22], 2, "parallel hatching gap must stay red");
        assert_eq!(q.labels[28 * w + 22], 2, "parallel hatching gap must stay red");
    }
}
