//! Neutral Ink<->White anti-aliasing guard.
//!
//! Eliminates warm/cool low-chroma tint on gray transition pixels sitting between
//! dark ink (`luma < 65`) and pure white (`luma > 235`), preventing limited global
//! color palettes (which often lack a neutral gray swatch) from mapping hatching
//! anti-aliasing into pink or peach stains (e.g. Boo's cheek or white gloves).

/// Neutralizes low-chroma AA pixels sandwiched between dark ink and pure white,
/// and snaps near-neutral boundary grays cleanly to black or white.
///
/// Real saturated colors and soft shading away from black-on-white boundaries
/// are left untouched. Returns the count of cleaned pixels.
pub(crate) fn guard_neutral_ink_white_aa(rgba: &mut [u8], w: usize, h: usize) -> usize {
    if w < 5 || h < 5 || rgba.len() != w * h * 4 {
        return 0;
    }

    let n = w * h;
    let mut luma = vec![0u8; n];
    let mut chroma = vec![0u8; n];
    for i in 0..n {
        let p = i * 4;
        let (r, g, b) = (rgba[p], rgba[p + 1], rgba[p + 2]);
        luma[i] = ((r as u32 * 299 + g as u32 * 587 + b as u32 * 114) / 1000) as u8;
        chroma[i] = r.max(g).max(b) - r.min(g).min(b);
    }

    let mut cleaned = 0usize;
    for y in 0..h {
        let y_lo = y.saturating_sub(2);
        let y_hi = (y + 2).min(h - 1);
        for x in 0..w {
            let idx = y * w + x;
            let l = luma[idx];
            if l < 35 || l > 246 || chroma[idx] > 28 {
                continue;
            }
            let x_lo = x.saturating_sub(2);
            let x_hi = (x + 2).min(w - 1);
            let (mut has_dark, mut has_white) = (false, false);
            'scan: for ny in y_lo..=y_hi {
                let row = ny * w;
                for nx in x_lo..=x_hi {
                    let ni = row + nx;
                    let nl = luma[ni];
                    if nl < 65 {
                        has_dark = true;
                    } else if nl > 235 && chroma[ni] <= 18 {
                        has_white = true;
                    }
                    if has_dark && has_white {
                        break 'scan;
                    }
                }
            }
            if has_dark && has_white {
                let v = if l >= 175 {
                    255
                } else if l <= 105 {
                    0
                } else {
                    l
                };
                let p = idx * 4;
                rgba[p] = v;
                rgba[p + 1] = v;
                rgba[p + 2] = v;
                cleaned += 1;
            }
        }
    }

    // Second pass: snap residual near-neutral grays left in ink<->white hatching
    // so palettes without a gray swatch cannot absorb them into pastel pink/peach.
    for i in 0..n {
        let p = i * 4;
        if rgba[p + 3] < 200 {
            continue;
        }
        let (r, g, b) = (rgba[p], rgba[p + 1], rgba[p + 2]);
        let ch = r.max(g).max(b) - r.min(g).min(b);
        let l = ((r as u32 * 299 + g as u32 * 587 + b as u32 * 114) / 1000) as u8;
        if ch <= 10 && l > 105 && l < 250 {
            let v = if l >= 162 { 255 } else { 0 };
            rgba[p] = v;
            rgba[p + 1] = v;
            rgba[p + 2] = v;
            cleaned += 1;
        }
    }

    cleaned
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleans_warm_tinted_ink_white_aa_without_touching_real_skin_or_color() {
        let (w, h) = (16usize, 16usize);
        let mut rgba = vec![255u8; w * h * 4];
        // Left black ink wall (x = 2..4), warm-tinted gray AA at x = 4 ([216, 206, 200]), white at x = 5..10
        for y in 0..h {
            for x in 2..4 {
                let p = (y * w + x) * 4;
                rgba[p..p + 4].copy_from_slice(&[8, 8, 8, 255]);
            }
            let ap = (y * w + 4) * 4;
            rgba[ap..ap + 4].copy_from_slice(&[216, 206, 200, 255]);
            // Real warm skin patch far from white+ink seam (x = 11..15)
            for x in 11..15 {
                let sp = (y * w + x) * 4;
                rgba[sp..sp + 4].copy_from_slice(&[242, 188, 152, 255]);
            }
        }
        let cleaned = guard_neutral_ink_white_aa(&mut rgba, w, h);
        assert!(cleaned >= 16);
        let ap = (8 * w + 4) * 4;
        assert_eq!(&rgba[ap..ap + 3], &[255, 255, 255], "warm ink<->white AA must snap cleanly to white");
        let sp = (8 * w + 13) * 4;
        assert_eq!(&rgba[sp..sp + 3], &[242, 188, 152], "real skin color must remain untouched");
    }
}
