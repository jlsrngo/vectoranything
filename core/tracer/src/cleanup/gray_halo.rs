//! Pure-math stacked gray-halo cleaner for ink-on-white comic/logo artwork.
//!
//! Removes layered light-gray and warm-gray JPEG/anti-aliasing smudges sandwiched
//! between dark ink (`luma < 65`) and light flat background (`luma >= 232`),
//! restoring them to the **local bright background color** (so pure white stays
//! `#ffffff` and cream caps stay seamless cream) without harming real colors or
//! large intentional gray areas.

/// Returns `true` when `rgb` is a washed low-chroma neutral gray typical of
/// ink-on-white anti-aliasing or JPEG transition bands.
pub fn is_gray_halo_color(rgb: [u8; 3]) -> bool {
    let mx = rgb[0].max(rgb[1]).max(rgb[2]);
    let mn = rgb[0].min(rgb[1]).min(rgb[2]);
    let ch = mx - mn;
    let luma = (rgb[0] as u32 * 299 + rgb[1] as u32 * 587 + rgb[2] as u32 * 114) / 1000;
    ch <= 30 && (85..=244).contains(&luma)
}

/// Returns `true` if a traced path of `color` and `pixels` inside a `total_pixels`
/// image should be dropped as a redundant stacked gray-halo ribbon/blob.
///
/// Large intentional gray objects (>= 8% of the canvas or >= 1800 px) are preserved.
pub fn should_drop_gray_halo_path(color: [u8; 3], pixels: usize, total_pixels: usize) -> bool {
    if total_pixels == 0 || !is_gray_halo_color(color) {
        return false;
    }
    pixels < 1800 && pixels.saturating_mul(100) < total_pixels.saturating_mul(8)
}

/// Replaces stacked low-chroma gray transition bands sitting between dark ink
/// and near-white background in-place with the nearest local bright background RGB.
///
/// Safe on colored regions and large gray shapes away from ink↔white seams.
/// Returns the number of cleaned pixels.
pub fn clean_ink_white_gray_halos_rgba(rgba: &mut [u8], w: u32, h: u32) -> usize {
    let (wi, hi) = (w as usize, h as usize);
    let n = wi * hi;
    if wi < 5 || hi < 5 || rgba.len() != n * 4 {
        return 0;
    }

    let mut luma = vec![0u8; n];
    let mut chroma = vec![0u8; n];
    for i in 0..n {
        let p = i * 4;
        let (r, g, b) = (rgba[p], rgba[p + 1], rgba[p + 2]);
        luma[i] = ((r as u32 * 299 + g as u32 * 587 + b as u32 * 114) / 1000) as u8;
        chroma[i] = r.max(g).max(b) - r.min(g).min(b);
    }

    let mut updates: Vec<(usize, [u8; 3])> = Vec::new();
    for y in 0..hi {
        let y0 = y.saturating_sub(5);
        let y1 = (y + 5).min(hi - 1);
        for x in 0..wi {
            let i = y * wi + x;
            let l = luma[i];
            if l < 115 || l > 246 || chroma[i] > 32 {
                continue;
            }
            let x0 = x.saturating_sub(5);
            let x1 = (x + 5).min(wi - 1);
            let (mut has_ink, mut has_light) = (false, false);
            let (mut sum_r, mut sum_g, mut sum_b, mut cnt_l) = (0u32, 0u32, 0u32, 0u32);
            for ny in y0..=y1 {
                let row = ny * wi;
                for nx in x0..=x1 {
                    let ni = row + nx;
                    let nl = luma[ni];
                    let nch = chroma[ni];
                    if nl < 65 && nch <= 30 {
                        has_ink = true;
                    } else if nl >= 232 && nch <= 20 {
                        has_light = true;
                        let np = ni * 4;
                        sum_r += rgba[np] as u32;
                        sum_g += rgba[np + 1] as u32;
                        sum_b += rgba[np + 2] as u32;
                        cnt_l += 1;
                    }
                }
            }
            if has_ink && has_light && cnt_l > 0 {
                let avg = [
                    (sum_r / cnt_l) as u8,
                    (sum_g / cnt_l) as u8,
                    (sum_b / cnt_l) as u8,
                ];
                let avg_l = (avg[0] as u32 * 299 + avg[1] as u32 * 587 + avg[2] as u32 * 114) / 1000;
                // Snap very bright near-white cleanly to pure white; keep subtle cream seamless.
                let target = if avg_l >= 246 { [255, 255, 255] } else { avg };
                updates.push((i, target));
            }
        }
    }

    let cleaned = updates.len();
    for (i, rgb) in updates {
        let p = i * 4;
        rgba[p] = rgb[0];
        rgba[p + 1] = rgb[1];
        rgba[p + 2] = rgb[2];
    }
    cleaned
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn removes_stacked_gray_halo_and_preserves_colors_and_large_gray() {
        let (w, h) = (24usize, 24usize);
        let mut rgba = vec![255u8; w * h * 4];
        for y in 0..h {
            // Black ink wall at x=4..7
            for x in 4..7 {
                let p = (y * w + x) * 4;
                rgba[p..p + 4].copy_from_slice(&[10, 10, 10, 255]);
            }
            // Stacked gray halo at x=7..9
            let p7 = (y * w + 7) * 4;
            rgba[p7..p7 + 4].copy_from_slice(&[160, 154, 150, 255]);
            let p8 = (y * w + 8) * 4;
            rgba[p8..p8 + 4].copy_from_slice(&[218, 218, 218, 255]);
            // Saturated red fill far away at x=18..22
            for x in 18..22 {
                let pr = (y * w + x) * 4;
                rgba[pr..pr + 4].copy_from_slice(&[210, 48, 72, 255]);
            }
        }
        let cleaned = clean_ink_white_gray_halos_rgba(&mut rgba, w as u32, h as u32);
        assert!(cleaned >= 48);
        assert_eq!(&rgba[(12 * w + 7) * 4..(12 * w + 7) * 4 + 3], &[255, 255, 255]);
        assert_eq!(&rgba[(12 * w + 8) * 4..(12 * w + 8) * 4 + 3], &[255, 255, 255]);
        assert_eq!(&rgba[(12 * w + 20) * 4..(12 * w + 20) * 4 + 3], &[210, 48, 72]);

        // Post-trace path filter drops small gray halo ribbons but protects big gray objects.
        assert!(should_drop_gray_halo_path([170, 166, 164], 120, 256 * 256));
        assert!(!should_drop_gray_halo_path([170, 166, 164], 4000, 256 * 256));
        assert!(!should_drop_gray_halo_path([210, 48, 72], 120, 256 * 256));
    }

    #[test]
    fn preserves_cream_background_tone_without_harsh_white_band() {
        let (w, h) = (20usize, 20usize);
        let mut rgba = vec![0u8; w * h * 4];
        for i in 0..w * h {
            rgba[i * 4..i * 4 + 4].copy_from_slice(&[244, 240, 236, 255]);
        }
        for y in 0..h {
            for x in 3..6 {
                rgba[(y * w + x) * 4..(y * w + x) * 4 + 4].copy_from_slice(&[8, 8, 8, 255]);
            }
            rgba[(y * w + 6) * 4..(y * w + 6) * 4 + 4].copy_from_slice(&[182, 178, 174, 255]);
        }
        clean_ink_white_gray_halos_rgba(&mut rgba, w as u32, h as u32);
        let px = &rgba[(10 * w + 6) * 4..(10 * w + 6) * 4 + 3];
        assert_eq!(px, &[244, 240, 236]);
    }
}
