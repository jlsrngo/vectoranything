//! Edge flood-fill background removal with color tolerance.

use std::collections::VecDeque;

/// Returns `(has_opaque, has_transparent)`.
pub fn alpha_summary(rgba: &[u8]) -> (bool, bool) {
    let mut has_opaque = false;
    let mut has_transparent = false;
    for px in rgba.chunks_exact(4) {
        if px[3] >= 128 {
            has_opaque = true;
        } else {
            has_transparent = true;
        }
        if has_opaque && has_transparent {
            break;
        }
    }
    (has_opaque, has_transparent)
}

/// Returns `true` when the dominant opaque border color is white / near-white.
pub fn border_is_near_white(rgba: &[u8], w: u32, h: u32) -> bool {
    let (w, h) = (w as usize, h as usize);
    if w == 0 || h == 0 || rgba.len() != w * h * 4 {
        return false;
    }
    estimate_border_color(rgba, w, h)
        .is_some_and(|[r, g, b]| r >= 235 && g >= 235 && b >= 235)
}

/// Snaps near-black (`<= 6`) and near-white (`>= 249`) opaque pixels to exact
/// `#000000` / `#ffffff`, removing JPEG and AI-denoiser clamp residue (e.g. `#fdfefe`,
/// `#040203`) so background detection and color quantization stay crisp.
pub fn snap_extremes(rgba: &mut [u8]) {
    for px in rgba.chunks_exact_mut(4) {
        if px[3] < 128 {
            continue;
        }
        let (r, g, b) = (px[0], px[1], px[2]);
        if r >= 249 && g >= 249 && b >= 249 {
            px[0] = 255;
            px[1] = 255;
            px[2] = 255;
        } else if r <= 6 && g <= 6 && b <= 6 {
            px[0] = 0;
            px[1] = 0;
            px[2] = 0;
        }
    }
}

/// Computes Otsu's optimal bimodal luma threshold over opaque pixels, returned as a
/// UI percentage (`15..=85`). Falls back to `48` when the image has too little contrast.
pub fn otsu_threshold(rgba: &[u8]) -> u32 {
    let mut hist = [0u64; 256];
    let mut total = 0u64;
    for px in rgba.chunks_exact(4) {
        if px[3] < 128 {
            continue;
        }
        let luma = (299u32 * px[0] as u32 + 587u32 * px[1] as u32 + 114u32 * px[2] as u32 + 500) / 1000;
        hist[luma.min(255) as usize] += 1;
        total += 1;
    }
    if total == 0 {
        return 48;
    }
    let sum_all: f64 = hist
        .iter()
        .enumerate()
        .map(|(i, &c)| i as f64 * c as f64)
        .sum();
    let (mut w_bg, mut sum_bg, mut best_var) = (0u64, 0.0f64, -1.0f64);
    let (mut tie_sum, mut tie_count) = (0u64, 0u64);
    for (t, &c) in hist.iter().enumerate() {
        w_bg += c;
        if w_bg == 0 {
            continue;
        }
        let w_fg = total - w_bg;
        if w_fg == 0 {
            break;
        }
        sum_bg += t as f64 * c as f64;
        let mean_bg = sum_bg / w_bg as f64;
        let mean_fg = (sum_all - sum_bg) / w_fg as f64;
        let diff = mean_bg - mean_fg;
        let var = (w_bg as f64) * (w_fg as f64) * diff * diff;
        if var > best_var + 1e-6 {
            best_var = var;
            tie_sum = t as u64;
            tie_count = 1;
        } else if (var - best_var).abs() <= 1e-6 {
            // Take the midpoint across flat plateaus (e.g. crisp 0/255 art).
            tie_sum += t as u64;
            tie_count += 1;
        }
    }
    if best_var <= 0.0 || tie_count == 0 {
        return 48;
    }
    let best_t = tie_sum as f64 / tie_count as f64;
    ((best_t / 255.0) * 100.0).round().clamp(35.0, 68.0) as u32
}

/// Returns `true` when an image is genuinely black-and-white artwork (line art,
/// silhouette, stamp) rather than a color image or continuous-tone grayscale photo.
/// Tolerates anti-aliased edge grays and minor JPEG ringing.
pub fn looks_pure_bw(rgba: &[u8], w: u32, h: u32) -> bool {
    let (w, h) = (w as usize, h as usize);
    let total = w * h;
    if total == 0 || rgba.len() != total * 4 {
        return false;
    }
    let stride = (total / 4096).max(1);
    let (mut sampled, mut neutral, mut dark, mut light) = (0u64, 0u64, 0u64, 0u64);
    for idx in (0..total).step_by(stride) {
        let p = idx * 4;
        if rgba[p + 3] < 128 {
            continue;
        }
        let (r, g, b) = (rgba[p], rgba[p + 1], rgba[p + 2]);
        let sat = r.max(g).max(b) - r.min(g).min(b);
        if sat <= 20 {
            neutral += 1;
        }
        let luma = (299u32 * r as u32 + 587u32 * g as u32 + 114u32 * b as u32) / 1000;
        if luma <= 55 {
            dark += 1;
        } else if luma >= 200 {
            light += 1;
        }
        sampled += 1;
    }
    if sampled < 16 {
        return false;
    }
    let is_neutral = neutral * 100 >= sampled * 98;
    let has_both = dark * 100 >= sampled * 2 && light * 100 >= sampled * 5;
    let bimodal = (dark + light) * 100 >= sampled * 82;
    is_neutral && has_both && bimodal
}

/// Estimates dominant opaque border color and clears 4-connected regions matching
/// it within `tol` (0..=100) starting from the image perimeter.
///
/// Returns `true` if any pixels were cleared (or the input already had transparency).
pub fn remove_edge_background(rgba: &mut [u8], w: u32, h: u32, tol: u32) -> bool {
    let (w, h) = (w as usize, h as usize);
    if w == 0 || h == 0 || rgba.len() != w * h * 4 {
        return false;
    }
    let (_, already_transparent) = alpha_summary(rgba);
    let Some(seed_rgb) = estimate_border_color(rgba, w, h) else {
        return already_transparent;
    };

    // Map UI tolerance (0..=100) to RGB Euclidean distance (~10..=130).
    let max_dist = 10.0 + (tol.min(100) as f32) * 1.2;
    let max_dist_sq = max_dist * max_dist;
    let matches = |rgba: &[u8], idx: usize| -> bool {
        let p = idx * 4;
        if rgba[p + 3] < 128 {
            return false;
        }
        let dr = rgba[p] as f32 - seed_rgb[0] as f32;
        let dg = rgba[p + 1] as f32 - seed_rgb[1] as f32;
        let db = rgba[p + 2] as f32 - seed_rgb[2] as f32;
        dr * dr + dg * dg + db * db <= max_dist_sq
    };

    let mut visited = vec![false; w * h];
    let mut queue = VecDeque::new();
    let push = |x: usize, y: usize, visited: &mut [bool], queue: &mut VecDeque<usize>, rgba: &[u8]| {
        let idx = y * w + x;
        if !visited[idx] && matches(rgba, idx) {
            visited[idx] = true;
            queue.push_back(idx);
        }
    };

    for x in 0..w {
        push(x, 0, &mut visited, &mut queue, rgba);
        if h > 1 {
            push(x, h - 1, &mut visited, &mut queue, rgba);
        }
    }
    for y in 1..h.saturating_sub(1) {
        push(0, y, &mut visited, &mut queue, rgba);
        if w > 1 {
            push(w - 1, y, &mut visited, &mut queue, rgba);
        }
    }

    let mut cleared = 0usize;
    while let Some(idx) = queue.pop_front() {
        rgba[idx * 4 + 3] = 0;
        cleared += 1;
        let (x, y) = (idx % w, idx / w);
        if x > 0 {
            push(x - 1, y, &mut visited, &mut queue, rgba);
        }
        if x + 1 < w {
            push(x + 1, y, &mut visited, &mut queue, rgba);
        }
        if y > 0 {
            push(x, y - 1, &mut visited, &mut queue, rgba);
        }
        if y + 1 < h {
            push(x, y + 1, &mut visited, &mut queue, rgba);
        }
    }
    already_transparent || cleared > 0
}

/// Samples perimeter pixels into 4-bit buckets and returns the mean color of the
/// dominant bucket (handles JPEG-compressed borders cleanly).
fn estimate_border_color(rgba: &[u8], w: usize, h: usize) -> Option<[u8; 3]> {
    let mut counts: std::collections::HashMap<u16, (u64, u64, u64, u64)> =
        std::collections::HashMap::new();
    let mut sample = |x: usize, y: usize| {
        let p = (y * w + x) * 4;
        if rgba[p + 3] < 128 {
            return;
        }
        let (r, g, b) = (rgba[p], rgba[p + 1], rgba[p + 2]);
        let key = (((r >> 4) as u16) << 8) | (((g >> 4) as u16) << 4) | ((b >> 4) as u16);
        let entry = counts.entry(key).or_default();
        entry.0 += r as u64;
        entry.1 += g as u64;
        entry.2 += b as u64;
        entry.3 += 1;
    };

    for x in 0..w {
        sample(x, 0);
        if h > 1 {
            sample(x, h - 1);
        }
    }
    for y in 1..h.saturating_sub(1) {
        sample(0, y);
        if w > 1 {
            sample(w - 1, y);
        }
    }

    let &(sr, sg, sb, n) = counts.values().max_by_key(|v| v.3)?;
    if n == 0 {
        return None;
    }
    Some([(sr / n) as u8, (sg / n) as u8, (sb / n) as u8])
}
