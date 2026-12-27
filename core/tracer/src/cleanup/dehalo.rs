//! Smart upscale-artifact & halo detector (zero hardcoded color lists).
//!
//! Cleans three classes of ringing/degradation introduced by AI upscalers or
//! aggressive sharpening before vector tracing and OCR:
//! 1. Bright overshoot (e.g. yellow -> pale washed-out yellow/white near dark edges).
//! 2. Dark fringe (e.g. bright color -> muddy dark halo near contrasting edges).
//! 3. Transition bleed (`A <-> B` mixed edge pixels absent from the source image).
//!
//! Genuine details that already exist in `orig_rgba` (round white eye highlights,
//! dark shadows, distinct accent dots) are explicitly preserved.

use super::color_math::{rgb_dist, same_hue_family, segment_offset};

#[inline]
fn luma(c: [f64; 3]) -> f64 {
    0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
}

#[inline]
fn saturation(c: [f64; 3]) -> f64 {
    let mx = c[0].max(c[1]).max(c[2]);
    let mn = c[0].min(c[1]).min(c[2]);
    if mx <= 1e-6 {
        0.0
    } else {
        (mx - mn) / mx
    }
}

#[inline]
fn px_rgb(rgba: &[u8], idx: usize) -> [f64; 3] {
    [rgba[idx] as f64, rgba[idx + 1] as f64, rgba[idx + 2] as f64]
}

#[inline]
fn local_grad(rgba: &[u8], w: usize, h: usize, x: usize, y: usize) -> f64 {
    let c = px_rgb(rgba, (y * w + x) * 4);
    let mut mx = 0.0_f64;
    for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
        let nx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
        let ny = (y as isize + dy).clamp(0, h as isize - 1) as usize;
        let ni = (ny * w + nx) * 4;
        if rgba[ni + 3] < 128 {
            continue;
        }
        mx = mx.max(rgb_dist(c, px_rgb(rgba, ni)));
    }
    mx
}

/// Samples a `3x3` patch in `orig_rgba` around the coordinate corresponding to `(x, y)`
/// in the `(w, h)` image, returning `(min_rgb, max_rgb, min_luma, max_luma, patch_colors)`.
fn orig_patch_stats(
    orig: &[u8],
    ow: usize,
    oh: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
) -> Option<([f64; 3], [f64; 3], f64, f64, [[f64; 3]; 9], usize)> {
    let fx = ((x as f64 + 0.5) * ow as f64 / w as f64 - 0.5).clamp(0.0, (ow - 1) as f64);
    let fy = ((y as f64 + 0.5) * oh as f64 / h as f64 - 0.5).clamp(0.0, (oh - 1) as f64);
    let cx = fx.round() as isize;
    let cy = fy.round() as isize;

    let mut min_c = [255.0_f64; 3];
    let mut max_c = [0.0_f64; 3];
    let mut min_l = 255.0_f64;
    let mut max_l = 0.0_f64;
    let mut samples = [[0.0_f64; 3]; 9];
    let mut count = 0usize;

    for dy in -1..=1 {
        for dx in -1..=1 {
            let ox = (cx + dx).clamp(0, ow as isize - 1) as usize;
            let oy = (cy + dy).clamp(0, oh as isize - 1) as usize;
            let oi = (oy * ow + ox) * 4;
            if orig[oi + 3] < 128 {
                continue;
            }
            let c = px_rgb(orig, oi);
            let l = luma(c);
            for k in 0..3 {
                min_c[k] = min_c[k].min(c[k]);
                max_c[k] = max_c[k].max(c[k]);
            }
            min_l = min_l.min(l);
            max_l = max_l.max(l);
            samples[count] = c;
            count += 1;
        }
    }
    if count == 0 {
        None
    } else {
        Some((min_c, max_c, min_l, max_l, samples, count))
    }
}

/// Finds up to two distinct stable anchor colors (low-gradient flat pixels) in the
/// `5x5` neighborhood around `(x, y)` in `src`, returning `(closest_anchor, farthest_pair)`.
fn find_anchor_pair(
    src: &[u8],
    grads: &[f32],
    w: usize,
    h: usize,
    x: usize,
    y: usize,
    p: [f64; 3],
) -> (Option<[f64; 3]>, Option<([f64; 3], [f64; 3])>) {
    let mut anchors: Vec<[f64; 3]> = Vec::with_capacity(24);
    for dy in -2..=2isize {
        for dx in -2..=2isize {
            if dx == 0 && dy == 0 {
                continue;
            }
            let nx = x as isize + dx;
            let ny = y as isize + dy;
            if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                continue;
            }
            let (ux, uy) = (nx as usize, ny as usize);
            let gi = uy * w + ux;
            if grads[gi] > 18.0 {
                continue;
            }
            let ni = gi * 4;
            if src[ni + 3] < 128 {
                continue;
            }
            anchors.push(px_rgb(src, ni));
        }
    }
    if anchors.is_empty() {
        return (None, None);
    }

    let mut best_a = anchors[0];
    let mut best_d = rgb_dist(p, best_a);
    for &a in &anchors[1..] {
        let d = rgb_dist(p, a);
        if d < best_d {
            best_d = d;
            best_a = a;
        }
    }

    // Pick a second anchor that is well separated from `best_a` to detect A <-> B edges.
    let mut partner: Option<[f64; 3]> = None;
    let mut best_sep = 38.0_f64;
    for &a in &anchors {
        let sep = rgb_dist(best_a, a);
        if sep > best_sep {
            best_sep = sep;
            partner = Some(a);
        }
    }
    (Some(best_a), partner.map(|b| (best_a, b)))
}

/// Primary smart de-halo pass: compares post-AI `ai_rgba` against pre-AI `orig_rgba`.
///
/// Only pixels that do NOT exist near the corresponding `3x3` neighborhood of `orig_rgba`
/// are snapped back to the nearest stable anchor (or nearest original patch color).
/// Returns the number of pixels cleaned.
pub fn dehalo_against_original(
    ai_rgba: &mut [u8],
    width: usize,
    height: usize,
    orig_rgba: &[u8],
    orig_w: usize,
    orig_h: usize,
) -> usize {
    if width < 3 || height < 3 || orig_w == 0 || orig_h == 0 {
        return 0;
    }
    if ai_rgba.len() != width * height * 4 || orig_rgba.len() != orig_w * orig_h * 4 {
        return 0;
    }

    let src = ai_rgba.to_vec();
    let mut grads = vec![0.0_f32; width * height];
    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) * 4;
            if src[idx + 3] >= 128 {
                grads[y * width + x] = local_grad(&src, width, height, x, y) as f32;
            }
        }
    }

    let mut fixed = 0usize;
    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) * 4;
            if src[idx + 3] < 128 {
                continue;
            }
            let p = px_rgb(&src, idx);
            let Some((min_c, max_c, min_l, max_l, orig_samples, n_orig)) =
                orig_patch_stats(orig_rgba, orig_w, orig_h, x, y, width, height)
            else {
                continue;
            };

            let mut min_orig_dist = f64::MAX;
            let mut nearest_orig = orig_samples[0];
            for &sc in &orig_samples[..n_orig] {
                let d = rgb_dist(p, sc);
                if d < min_orig_dist {
                    min_orig_dist = d;
                    nearest_orig = sc;
                }
            }

            // Genuine detail already present in the source image: never touch.
            if min_orig_dist <= 22.0 {
                continue;
            }

            let lp = luma(p);
            let orig_span = rgb_dist(min_c, max_c);
            let bright_overshoot = lp > max_l + 15.0 && min_orig_dist > 24.0;
            let dark_fringe = lp < min_l - 15.0 && min_orig_dist > 24.0;
            let channel_overshoot = orig_span >= 28.0
                && (0..3).any(|k| p[k] > max_c[k] + 18.0 || p[k] < min_c[k] - 18.0);

            let (closest_anchor, pair) = find_anchor_pair(&src, &grads, width, height, x, y, p);
            let bleed_between = pair.is_some_and(|(a, b)| {
                let sep = rgb_dist(a, b);
                sep >= 42.0
                    && segment_offset(p, a, b, sep).is_some_and(|off| off <= 24.0)
                    && min_orig_dist > 26.0
            });
            let novel_edge_halo = grads[y * width + x] > 20.0 && orig_span >= 35.0 && min_orig_dist > 34.0;

            if !(bright_overshoot || dark_fringe || channel_overshoot || bleed_between || novel_edge_halo) {
                continue;
            }

            let target = match closest_anchor {
                Some(anc) if rgb_dist(p, anc) <= rgb_dist(p, nearest_orig) + 18.0 => anc,
                _ => nearest_orig,
            };

            let (nr, ng, nb) = (
                target[0].round().clamp(0.0, 255.0) as u8,
                target[1].round().clamp(0.0, 255.0) as u8,
                target[2].round().clamp(0.0, 255.0) as u8,
            );
            if ai_rgba[idx] != nr || ai_rgba[idx + 1] != ng || ai_rgba[idx + 2] != nb {
                ai_rgba[idx] = nr;
                ai_rgba[idx + 1] = ng;
                ai_rgba[idx + 2] = nb;
                fixed += 1;
            }
        }
    }
    fixed
}

/// Fallback structural de-halo pass when no pre-AI `orig_rgba` is available.
///
/// Targets only (a) 1-2px bright overshoot / dark fringe / `A <-> B` bleed along
/// strong contrast edges, and (b) small desaturated washed-out halo blobs attached
/// inside a dominant same-hue color region. Glossy circular white highlights are protected.
pub fn dehalo_structural(rgba: &mut [u8], width: usize, height: usize) -> usize {
    if width < 5 || height < 5 || rgba.len() != width * height * 4 {
        return 0;
    }

    let mut fixed = 0usize;
    let src = rgba.to_vec();
    let mut grads = vec![0.0_f32; width * height];
    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) * 4;
            if src[idx + 3] >= 128 {
                grads[y * width + x] = local_grad(&src, width, height, x, y) as f32;
            }
        }
    }

    // Pass 1: thin edge overshoot, dark fringe, and linear A <-> B bleed.
    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) * 4;
            if src[idx + 3] < 128 || grads[y * width + x] <= 18.0 {
                continue;
            }
            let p = px_rgb(&src, idx);
            let (_, Some((a, b))) = find_anchor_pair(&src, &grads, width, height, x, y, p) else {
                continue;
            };
            let sep = rgb_dist(a, b);
            if sep < 40.0 {
                continue;
            }
            let (da, db) = (rgb_dist(p, a), rgb_dist(p, b));
            if da < 16.0 || db < 16.0 {
                continue;
            }
            let lp = luma(p);
            let (la, lb) = (luma(a), luma(b));
            let overshoot = lp > la.max(lb) + 16.0;
            let fringe = lp < la.min(lb) - 16.0;
            let bleed = segment_offset(p, a, b, sep).is_some_and(|off| off <= 20.0)
                && da.min(db) >= 22.0;

            if !(overshoot || fringe || bleed) {
                continue;
            }
            let target = if da <= db { a } else { b };
            rgba[idx] = target[0].round().clamp(0.0, 255.0) as u8;
            rgba[idx + 1] = target[1].round().clamp(0.0, 255.0) as u8;
            rgba[idx + 2] = target[2].round().clamp(0.0, 255.0) as u8;
            fixed += 1;
        }
    }

    // Pass 2: small washed-out same-hue overshoot blobs embedded inside a dominant color.
    let snap = rgba.to_vec();
    let mut visited = vec![false; width * height];
    let mut queue = Vec::with_capacity(128);
    let mut comp = Vec::with_capacity(128);

    for sy in 0..height {
        for sx in 0..width {
            let si = sy * width + sx;
            if visited[si] || snap[si * 4 + 3] < 128 {
                continue;
            }
            let seed = px_rgb(&snap, si * 4);
            visited[si] = true;
            queue.clear();
            comp.clear();
            queue.push((sx, sy));

            let (mut min_x, mut max_x, mut min_y, mut max_y) = (sx, sx, sy, sy);
            let mut sum_rgb = [0.0_f64; 3];
            let mut neighbors: Vec<[f64; 3]> = Vec::new();
            let mut oversized = false;

            let mut head = 0usize;
            while head < queue.len() {
                let (x, y) = queue[head];
                head += 1;
                let idx = y * width + x;
                let c = px_rgb(&snap, idx * 4);
                comp.push(idx);
                if comp.len() > 140 {
                    oversized = true;
                }
                sum_rgb[0] += c[0];
                sum_rgb[1] += c[1];
                sum_rgb[2] += c[2];
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);

                for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx < 0 || ny < 0 || nx >= width as isize || ny >= height as isize {
                        continue;
                    }
                    let (ux, uy) = (nx as usize, ny as usize);
                    let ni = uy * width + ux;
                    if snap[ni * 4 + 3] < 128 {
                        continue;
                    }
                    let nc = px_rgb(&snap, ni * 4);
                    if rgb_dist(seed, nc) <= 22.0 {
                        if !visited[ni] {
                            visited[ni] = true;
                            queue.push((ux, uy));
                        }
                    } else if !oversized {
                        neighbors.push(nc);
                    }
                }
            }

            if oversized || comp.is_empty() || comp.len() > 120 || neighbors.len() < 4 {
                continue;
            }

            let inv = 1.0 / comp.len() as f64;
            let avg = [sum_rgb[0] * inv, sum_rgb[1] * inv, sum_rgb[2] * inv];

            // Cluster border neighbors by proximity to find the dominant surrounding color.
            let mut best_surr = neighbors[0];
            let mut best_cnt = 0usize;
            for &cand in &neighbors {
                let cnt = neighbors.iter().filter(|&&o| rgb_dist(cand, o) <= 24.0).count();
                if cnt > best_cnt {
                    best_cnt = cnt;
                    best_surr = cand;
                }
            }
            let ratio = best_cnt as f64 / neighbors.len() as f64;
            if ratio < 0.70 {
                continue;
            }

            let avg_u8 = [avg[0].round() as u8, avg[1].round() as u8, avg[2].round() as u8];
            let surr_u8 = [
                best_surr[0].round() as u8,
                best_surr[1].round() as u8,
                best_surr[2].round() as u8,
            ];
            let dist_surr = rgb_dist(avg, best_surr);
            if dist_surr < 14.0 || dist_surr > 155.0 {
                continue;
            }

            // Protect compact glossy pure-white highlights (eyes, nose, gloves).
            let bw = (max_x - min_x + 1) as f64;
            let bh = (max_y - min_y + 1) as f64;
            let fill_ratio = comp.len() as f64 / (bw * bh).max(1.0);
            let sat_avg = saturation(avg);
            let sat_surr = saturation(best_surr);
            let luma_avg = luma(avg);
            let luma_surr = luma(best_surr);
            if sat_avg < 0.08 && luma_avg > 230.0 && fill_ratio > 0.55 {
                continue;
            }

            let washed_out = same_hue_family(avg_u8, surr_u8, 35.0)
                && sat_surr >= 0.22
                && sat_avg < sat_surr * 0.85
                && luma_avg > luma_surr + 10.0;
            let muddy_fringe = same_hue_family(avg_u8, surr_u8, 35.0)
                && luma_avg < luma_surr - 12.0
                && sat_avg < sat_surr * 0.85
                && fill_ratio < 0.55;

            if !(washed_out || muddy_fringe) {
                continue;
            }

            let (nr, ng, nb) = (
                best_surr[0].round().clamp(0.0, 255.0) as u8,
                best_surr[1].round().clamp(0.0, 255.0) as u8,
                best_surr[2].round().clamp(0.0, 255.0) as u8,
            );
            for &pi in &comp {
                let off = pi * 4;
                rgba[off] = nr;
                rgba[off + 1] = ng;
                rgba[off + 2] = nb;
                fixed += 1;
            }
        }
    }
    fixed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid_buf(w: usize, h: usize, rgb: [u8; 3]) -> Vec<u8> {
        let mut out = vec![0u8; w * h * 4];
        for px in out.chunks_exact_mut(4) {
            px[0] = rgb[0];
            px[1] = rgb[1];
            px[2] = rgb[2];
            px[3] = 255;
        }
        out
    }

    fn set_px(buf: &mut [u8], w: usize, x: usize, y: usize, rgb: [u8; 3]) {
        let i = (y * w + x) * 4;
        buf[i] = rgb[0];
        buf[i + 1] = rgb[1];
        buf[i + 2] = rgb[2];
        buf[i + 3] = 255;
    }

    fn get_px(buf: &[u8], w: usize, x: usize, y: usize) -> [u8; 3] {
        let i = (y * w + x) * 4;
        [buf[i], buf[i + 1], buf[i + 2]]
    }

    #[test]
    fn cleans_upscale_bright_overshoot_and_dark_fringe_but_keeps_real_highlight() {
        let (ow, oh) = (16, 16);
        let mut orig = solid_buf(ow, oh, [18, 18, 22]);
        // Yellow letter bar on left/center.
        for y in 4..12 {
            for x in 2..10 {
                set_px(&mut orig, ow, x, y, [249, 216, 101]);
            }
        }
        // Genuine pure-white circular highlight on right.
        for y in 6..10 {
            for x in 11..15 {
                set_px(&mut orig, ow, x, y, [252, 252, 252]);
            }
        }

        // Upscaled 2x version with artificial pale overshoot and dark muddy fringe.
        let (w, h) = (32, 32);
        let mut ai = solid_buf(w, h, [18, 18, 22]);
        for y in 8..24 {
            for x in 4..20 {
                set_px(&mut ai, w, x, y, [249, 216, 101]);
            }
        }
        for y in 12..20 {
            for x in 22..30 {
                set_px(&mut ai, w, x, y, [252, 252, 252]);
            }
        }
        // Inject pale yellow-white overshoot pixel along the top edge of the yellow bar.
        set_px(&mut ai, w, 10, 8, [255, 252, 220]);
        // Inject dark muddy fringe just outside the yellow bar on the right.
        set_px(&mut ai, w, 19, 12, [120, 96, 40]);

        let fixed = dehalo_against_original(&mut ai, w, h, &orig, ow, oh);
        assert!(fixed >= 2, "expected overshoot & fringe to be fixed, got {fixed}");

        // Pale overshoot snapped back to yellow or dark outline, never left as washed-out white.
        let p_over = get_px(&ai, w, 10, 8);
        assert!(p_over != [255, 252, 220], "bright overshoot should be cleaned");
        // Dark muddy fringe snapped away.
        let p_fringe = get_px(&ai, w, 19, 12);
        assert!(p_fringe != [120, 96, 40], "dark fringe should be cleaned");
        // Genuine white highlight completely preserved.
        assert_eq!(get_px(&ai, w, 26, 16), [252, 252, 252]);
    }

    #[test]
    fn structural_cleans_edge_bleed_and_washed_blob_but_protects_eye_dot() {
        let (w, h) = (32, 32);
        let mut buf = solid_buf(w, h, [24, 102, 204]); // solid blue
        // Solid yellow patch
        for y in 4..20 {
            for x in 4..20 {
                set_px(&mut buf, w, x, y, [249, 210, 72]);
            }
        }
        // Small washed-out pale-yellow halo blob inside the yellow patch (elongated 1x4 strip).
        for x in 8..12 {
            set_px(&mut buf, w, x, 10, [252, 238, 178]);
        }
        // Compact circular pure-white eye highlight on blue region.
        for y in 23..28 {
            for x in 23..28 {
                set_px(&mut buf, w, x, y, [254, 254, 254]);
            }
        }

        // Single A <-> B bleed pixel at yellow-blue boundary.
        set_px(&mut buf, w, 20, 12, [136, 156, 138]);

        let fixed = dehalo_structural(&mut buf, w, h);
        assert!(fixed >= 4, "expected washed blob & bleed fixed, got {fixed}");
        assert_eq!(get_px(&buf, w, 9, 10), [249, 210, 72], "washed yellow blob should snap to yellow");
        assert_ne!(get_px(&buf, w, 20, 12), [136, 156, 138], "A<->B bleed should snap to neighbor");
        assert_eq!(get_px(&buf, w, 25, 25), [254, 254, 254], "circular white eye highlight must stay intact");
    }
}
