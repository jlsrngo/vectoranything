//! Interactive eyedropper & paint-bucket auto-weld helpers for vector layers.
//!
//! When the user picks a color and paints a contiguous region so it matches an
//! adjacent region with no ink barrier between them, `paint_and_weld_at` unifies
//! both regions to the exact same RGB and seals 1px AA fringe seams between them.
//! Re-tracing afterward via `trace_raw_layers` geometrically welds both regions
//! into a single `<path>` object.

use std::collections::VecDeque;

use crate::cleanup;

/// Parses `#rrggbb` or `rrggbb` into `[r, g, b]`.
pub fn parse_hex(hex: &str) -> Option<[u8; 3]> {
    let h = hex.trim().trim_start_matches('#');
    if h.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&h[0..2], 16).ok()?;
    let g = u8::from_str_radix(&h[2..4], 16).ok()?;
    let b = u8::from_str_radix(&h[4..6], 16).ok()?;
    Some([r, g, b])
}

/// Formats `[r, g, b]` as lowercase `#rrggbb`.
pub fn format_hex(rgb: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", rgb[0], rgb[1], rgb[2])
}

/// Samples the visible color at pixel `(x, y)`.
/// If `ink_rgba` is present and dark (`lum < 145`), returns `#000000`.
pub fn pick_color_at(
    flat_rgba: &[u8],
    ink_rgba: Option<&[u8]>,
    width: u32,
    height: u32,
    x: u32,
    y: u32,
) -> Option<[u8; 3]> {
    let (w, h) = (width as usize, height as usize);
    let (xi, yi) = (x as usize, y as usize);
    if w == 0 || h == 0 || xi >= w || yi >= h || flat_rgba.len() != w * h * 4 {
        return None;
    }
    let p = (yi * w + xi) * 4;
    if let Some(ink) = ink_rgba {
        if ink.len() == w * h * 4 {
            let lum = 0.299 * ink[p] as f32 + 0.587 * ink[p + 1] as f32 + 0.114 * ink[p + 2] as f32;
            if lum < 145.0 {
                return Some([0, 0, 0]);
            }
        }
    }
    Some([flat_rgba[p], flat_rgba[p + 1], flat_rgba[p + 2]])
}

/// Flood-fills the contiguous region around `(x, y)` matching the seed color within
/// `tolerance` (Euclidean RGB distance) without crossing closed dark ink walls, repaints
/// it to exact `target_rgb`, and seals 1px anti-aliased fringe seams touching adjacent
/// pixels that already have `target_rgb` (enabling seamless automatic vector welding).
///
/// Returns the number of pixels painted/welded.
pub fn paint_and_weld_at(
    flat_rgba: &mut [u8],
    ink_rgba: Option<&[u8]>,
    width: u32,
    height: u32,
    x: u32,
    y: u32,
    target_rgb: [u8; 3],
    tolerance: f32,
) -> usize {
    let (w, h) = (width as usize, height as usize);
    let n = w * h;
    let (xi, yi) = (x as usize, y as usize);
    if w == 0 || h == 0 || xi >= w || yi >= h || flat_rgba.len() != n * 4 {
        return 0;
    }

    let wall = match ink_rgba {
        Some(ink) if ink.len() == n * 4 => cleanup::close_ink_gaps_mask(ink, w, h, 175.0),
        _ => vec![false; n],
    };

    let start = yi * w + xi;
    if wall[start] {
        return 0;
    }

    let sp = start * 4;
    let seed = [flat_rgba[sp], flat_rgba[sp + 1], flat_rgba[sp + 2]];
    let tol2 = tolerance.max(2.0) * tolerance.max(2.0);
    let dist2 = |a: [u8; 3], b: [u8; 3]| -> f32 {
        let dr = a[0] as f32 - b[0] as f32;
        let dg = a[1] as f32 - b[1] as f32;
        let db = a[2] as f32 - b[2] as f32;
        dr * dr + dg * dg + db * db
    };

    // If the clicked region is already virtually identical to target_rgb, do nothing.
    if dist2(seed, target_rgb) <= 4.0 {
        return 0;
    }

    let mut visited = vec![false; n];
    let mut in_region = vec![false; n];
    let mut queue = VecDeque::new();
    visited[start] = true;
    queue.push_back(start);
    let mut painted = Vec::new();

    while let Some(i) = queue.pop_front() {
        in_region[i] = true;
        painted.push(i);
        let (cx, cy) = (i % w, i / w);
        let nbrs = [
            (cx > 0).then(|| i - 1),
            (cx + 1 < w).then(|| i + 1),
            (cy > 0).then(|| i - w),
            (cy + 1 < h).then(|| i + w),
        ];
        for nb in nbrs.into_iter().flatten() {
            if visited[nb] || wall[nb] {
                continue;
            }
            let p = nb * 4;
            let rgb = [flat_rgba[p], flat_rgba[p + 1], flat_rgba[p + 2]];
            if dist2(rgb, seed) <= tol2 {
                visited[nb] = true;
                queue.push_back(nb);
            }
        }
    }

    // Repaint the filled region to exact uniform target_rgb.
    for &i in &painted {
        let p = i * 4;
        flat_rgba[p] = target_rgb[0];
        flat_rgba[p + 1] = target_rgb[1];
        flat_rgba[p + 2] = target_rgb[2];
    }

    // Seal 1px anti-aliased fringe seams sitting between our painted region and an
    // adjacent region that already shares `target_rgb` (no ink wall in between), so
    // re-tracing welds both shapes cleanly into ONE single object with zero hairline gap.
    let mut seam_fixes = Vec::new();
    let is_target_close = |c: [u8; 3]| -> bool { dist2(c, target_rgb) <= 225.0 };
    for &i in &painted {
        let (cx, cy) = (i % w, i / w);
        let dirs = [
            (cx > 0).then(|| i - 1),
            (cx + 1 < w).then(|| i + 1),
            (cy > 0).then(|| i - w),
            (cy + 1 < h).then(|| i + w),
        ];
        for nb in dirs.into_iter().flatten() {
            if in_region[nb] || wall[nb] {
                continue;
            }
            let p = nb * 4;
            let c_nb = [flat_rgba[p], flat_rgba[p + 1], flat_rgba[p + 2]];
            if is_target_close(c_nb) {
                continue;
            }
            // Check if nb lies directly between our painted region and another target-colored pixel.
            let (nx, ny) = (nb % w, nb / w);
            let nbrs2 = [
                (nx > 0).then(|| nb - 1),
                (nx + 1 < w).then(|| nb + 1),
                (ny > 0).then(|| nb - w),
                (ny + 1 < h).then(|| nb + w),
            ];
            let touches_other_target = nbrs2.into_iter().flatten().any(|n2| {
                !in_region[n2] && !wall[n2] && {
                    let p2 = n2 * 4;
                    is_target_close([flat_rgba[p2], flat_rgba[p2 + 1], flat_rgba[p2 + 2]])
                }
            });
            // Only seal fringe pixels whose RGB lies reasonably close to the seed/target blend.
            if touches_other_target
                && (dist2(c_nb, seed) <= tol2 * 3.0 || dist2(c_nb, target_rgb) <= tol2 * 3.0)
            {
                seam_fixes.push(nb);
            }
        }
    }
    let mut count = painted.len();
    for i in seam_fixes {
        let p = i * 4;
        if flat_rgba[p] != target_rgb[0]
            || flat_rgba[p + 1] != target_rgb[1]
            || flat_rgba[p + 2] != target_rgb[2]
        {
            flat_rgba[p] = target_rgb[0];
            flat_rgba[p + 1] = target_rgb[1];
            flat_rgba[p + 2] = target_rgb[2];
            count += 1;
        }
    }

    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{TraceSettings, UiMode, trace_raw_layers};

    #[test]
    fn hex_roundtrip_and_pick_color_work() {
        assert_eq!(parse_hex("#d64865"), Some([0xd6, 0x48, 0x65]));
        assert_eq!(parse_hex("F2C4A1"), Some([0xf2, 0xc4, 0xa1]));
        assert_eq!(format_hex([0xd6, 0x48, 0x65]), "#d64865");

        let mut flat = vec![255u8; 8 * 8 * 4];
        let mut ink = vec![255u8; 8 * 8 * 4];
        let p_fill = (3 * 8 + 3) * 4;
        flat[p_fill..p_fill + 3].copy_from_slice(&[214, 72, 101]);
        let p_ink = (0 * 8 + 0) * 4;
        ink[p_ink..p_ink + 3].copy_from_slice(&[0, 0, 0]);

        assert_eq!(pick_color_at(&flat, Some(&ink), 8, 8, 3, 3), Some([214, 72, 101]));
        assert_eq!(pick_color_at(&flat, Some(&ink), 8, 8, 0, 0), Some([0, 0, 0]));
    }

    #[test]
    fn paint_and_weld_merges_adjacent_regions_and_stops_at_ink_wall() {
        let (w, h) = (64usize, 64usize);
        let mut flat = vec![255u8; w * h * 4];
        let mut ink = vec![255u8; w * h * 4];

        // Outer frame around (10..54, 10..54) + vertical divider wall at x=42..44 protecting rightmost cell.
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * 4;
                let outer = (10..54).contains(&x) && (10..54).contains(&y);
                let inner = (12..52).contains(&x) && (12..52).contains(&y);
                let wall_mid = inner && (42..44).contains(&x);
                if (outer && !inner) || wall_mid {
                    ink[p] = 0;
                    ink[p + 1] = 0;
                    ink[p + 2] = 0;
                } else if inner && x < 26 {
                    // Red half (#d64664)
                    flat[p] = 214;
                    flat[p + 1] = 70;
                    flat[p + 2] = 100;
                } else if inner && x == 26 {
                    // 1px AA transition fringe between red and maroon
                    flat[p] = 185;
                    flat[p + 1] = 60;
                    flat[p + 2] = 88;
                } else if inner && x < 42 {
                    // Maroon half touching red with NO wall
                    flat[p] = 157;
                    flat[p + 1] = 50;
                    flat[p + 2] = 75;
                } else if inner && x >= 44 {
                    // Separate maroon cell behind the ink wall — must NOT be painted!
                    flat[p] = 157;
                    flat[p + 1] = 50;
                    flat[p + 2] = 75;
                }
            }
        }

        let settings = TraceSettings {
            mode: UiMode::Color,
            colors: 8,
            detail: 80,
            smoothing: 20,
            remove_bg: false,
            gradients: false,
            ..TraceSettings::default()
        };

        let before = trace_raw_layers(&flat, Some(&ink), w as u32, h as u32, settings, 45).unwrap();
        let painted = paint_and_weld_at(
            &mut flat,
            Some(&ink),
            w as u32,
            h as u32,
            34,
            32,
            [214, 70, 100],
            34.0,
        );
        assert!(painted > 400, "expected maroon region painted, got {painted}");

        // 1px seam must now be red, and cell behind ink wall must still be maroon!
        let p_seam = (32 * w + 26) * 4;
        assert_eq!(&flat[p_seam..p_seam + 3], &[214, 70, 100], "1px AA seam should weld cleanly");
        let p_wall_right = (32 * w + 48) * 4;
        assert_eq!(&flat[p_wall_right..p_wall_right + 3], &[157, 50, 75], "ink wall must block paint");

        let after = trace_raw_layers(&flat, Some(&ink), w as u32, h as u32, settings, 45).unwrap();
        assert!(
            after.shapes < before.shapes,
            "welded SVG should have fewer shapes: before={} after={}",
            before.shapes,
            after.shapes
        );
    }
}
