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

}
