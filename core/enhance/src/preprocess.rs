//! Pure-Rust image conditioning passes run *before* upscale (RGBA color bleeding)
//! and *after* upscale (hard-edge thresholding, OKLab solid quantization, grunge
//! morphological cleanup, ink-under-fill dilation, and SDF ink locking).

use std::collections::VecDeque;

/// Smoothing filter applied thinly before hard-edge thresholding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SmoothKind {
    None,
    /// Separable Gaussian blur (`sigma` typically `1.0..=2.0` after supersampling).
    Gaussian(f32),
    /// 3×3 median filter (preserves sharp right-angle corners while removing stair noise).
    Median3x3,
}

/// Hard binarization rule for 1-color artwork, ink masks, line art, or alpha channels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ThresholdMethod {
    Otsu,
    /// Adaptive integral-image threshold (`window` odd >= 7, `t_pct` e.g. `12.0`).
    BradleyRoth { window: usize, t_pct: f32 },
    /// Fixed threshold in `0..=255`.
    Manual(u8),
}

/// Local cleanup applied after OKLab quantization (dithering is always OFF).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SolidCleanup {
    /// 3×3 majority/mode filter passes on quantized palette labels.
    pub mode_passes: u8,
    /// Small morphological closing radius (`0` = off, `1` = 3×3) to fill white grunge pinholes.
    pub close_white_radius: u8,
    /// Small morphological opening pass to drop isolated 1-pixel specks.
    pub remove_specks: bool,
}

/// Dilates RGB colors from opaque pixels (`alpha >= alpha_cutoff`) outward into
/// transparent pixels (`alpha < alpha_cutoff`) via multi-source BFS.
///
/// Prevents white/dark fringes around transparent PNG silhouettes during upscale
/// and convolution passes while leaving every original alpha value untouched.
pub fn bleed_transparent_rgb_rgba(
    rgba: &mut [u8],
    width: u32,
    height: u32,
    alpha_cutoff: u8,
    max_radius: usize,
) -> usize {
    let (w, h) = (width as usize, height as usize);
    let n = w * h;
    if w == 0 || h == 0 || rgba.len() != n * 4 || max_radius == 0 {
        return 0;
    }
    let mut dist = vec![u32::MAX; n];
    let mut q = VecDeque::with_capacity(n / 4);
    let mut has_transparent = false;
    for i in 0..n {
        if rgba[i * 4 + 3] >= alpha_cutoff {
            dist[i] = 0;
            q.push_back(i);
        } else {
            has_transparent = true;
        }
    }
    if !has_transparent || q.is_empty() {
        return 0;
    }
    let max_d = max_radius as u32;
    let mut filled = 0usize;
    let dirs: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    while let Some(idx) = q.pop_front() {
        let d = dist[idx];
        if d >= max_d {
            continue;
        }
        let (x, y) = (idx % w, idx / w);
        let sp = idx * 4;
        let (sr, sg, sb) = (rgba[sp], rgba[sp + 1], rgba[sp + 2]);
        for (dx, dy) in dirs {
            let nx = x as isize + dx;
            let ny = y as isize + dy;
            if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                continue;
            }
            let ni = ny as usize * w + nx as usize;
            if dist[ni] != u32::MAX {
                continue;
            }
            dist[ni] = d + 1;
            let dp = ni * 4;
            rgba[dp] = sr;
            rgba[dp + 1] = sg;
            rgba[dp + 2] = sb;
            filled += 1;
            q.push_back(ni);
        }
    }
    filled
}

/// Computes an Otsu threshold (`0..=255`) over a grayscale slice.
pub fn otsu_u8(gray: &[u8]) -> u8 {
    let mut hist = [0u64; 256];
    for &v in gray {
        hist[v as usize] += 1;
    }
    let total = gray.len() as u64;
    if total == 0 {
        return 128;
    }
    let sum_all: f64 = hist
        .iter()
        .enumerate()
        .map(|(i, &c)| i as f64 * c as f64)
        .sum();
    let (mut w_bg, mut sum_bg, mut best_var) = (0u64, 0.0f64, -1.0f64);
    let (mut tie_sum, mut tie_cnt) = (0u64, 0u64);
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
        let mb = sum_bg / w_bg as f64;
        let mf = (sum_all - sum_bg) / w_fg as f64;
        let diff = mb - mf;
        let var = (w_bg as f64) * (w_fg as f64) * diff * diff;
        if var > best_var + 1e-6 {
            best_var = var;
            tie_sum = t as u64;
            tie_cnt = 1;
        } else if (var - best_var).abs() <= 1e-6 {
            tie_sum += t as u64;
            tie_cnt += 1;
        }
    }
    if best_var <= 0.0 || tie_cnt == 0 {
        128
    } else {
        (tie_sum / tie_cnt).clamp(16, 240) as u8
    }
}

/// Applies separable Gaussian blur on a single-channel `f32` plane.
pub fn gaussian_blur_plane(src: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    if sigma <= 0.1 || w < 2 || h < 2 {
        return src.to_vec();
    }
    let radius = (sigma * 2.5).ceil().clamp(1.0, 8.0) as usize;
    let mut kernel = Vec::with_capacity(radius * 2 + 1);
    let inv2 = 1.0 / (2.0 * sigma * sigma);
    let mut ksum = 0.0f32;
    for i in -(radius as isize)..=(radius as isize) {
        let v = (-(i * i) as f32 * inv2).exp();
        kernel.push(v);
        ksum += v;
    }
    for v in &mut kernel {
        *v /= ksum;
    }
    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = 0.0f32;
            for (ki, &kv) in kernel.iter().enumerate() {
                let dx = ki as isize - radius as isize;
                let sx = (x as isize + dx).clamp(0, (w - 1) as isize) as usize;
                acc += src[row + sx] * kv;
            }
            tmp[row + x] = acc;
        }
    }
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0f32;
            for (ki, &kv) in kernel.iter().enumerate() {
                let dy = ki as isize - radius as isize;
                let sy = (y as isize + dy).clamp(0, (h - 1) as isize) as usize;
                acc += tmp[sy * w + x] * kv;
            }
            out[y * w + x] = acc;
        }
    }
    out
}

/// Applies 3×3 median filter on a single-channel `f32` plane (keeps right-angle corners crisp).
pub fn median3x3_plane(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    if w < 3 || h < 3 {
        return src.to_vec();
    }
    let mut out = src.to_vec();
    let mut win = [0.0f32; 9];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let mut k = 0;
            for dy in 0..3 {
                for dx in 0..3 {
                    win[k] = src[(y + dy - 1) * w + (x + dx - 1)];
                    k += 1;
                }
            }
            win.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            out[y * w + x] = win[4];
        }
    }
    out
}

fn smooth_plane(plane: &[f32], w: usize, h: usize, smooth: SmoothKind) -> Vec<f32> {
    match smooth {
        SmoothKind::None => plane.to_vec(),
        SmoothKind::Gaussian(sigma) => gaussian_blur_plane(plane, w, h, sigma),
        SmoothKind::Median3x3 => median3x3_plane(plane, w, h),
    }
}

/// Thresholds a `0.0..=255.0` grayscale plane into a boolean foreground mask (`true` = dark ink).
/// For alpha channels where foreground is bright, invert caller side.
pub fn threshold_plane_dark_mask(plane: &[f32], w: usize, h: usize, method: ThresholdMethod) -> Vec<bool> {
    let n = w * h;
    match method {
        ThresholdMethod::Manual(t) => {
            let tf = t as f32;
            plane.iter().map(|&v| v < tf).collect()
        }
        ThresholdMethod::Otsu => {
            let gray_u8: Vec<u8> = plane
                .iter()
                .map(|&v| v.round().clamp(0.0, 255.0) as u8)
                .collect();
            let t = otsu_u8(&gray_u8) as f32;
            plane.iter().map(|&v| v < t).collect()
        }
        ThresholdMethod::BradleyRoth { window, t_pct } => {
            let half = (window.max(7) / 2).min(w.max(h));
            let iw = w + 1;
            let mut integral = vec![0.0f64; iw * (h + 1)];
            for y in 0..h {
                let mut row_sum = 0.0f64;
                for x in 0..w {
                    row_sum += plane[y * w + x] as f64;
                    integral[(y + 1) * iw + (x + 1)] = integral[y * iw + (x + 1)] + row_sum;
                }
            }
            let ratio = (1.0 - (t_pct.clamp(0.0, 60.0) as f64 / 100.0)).max(0.1);
            let mut mask = vec![false; n];
            for y in 0..h {
                let y0 = y.saturating_sub(half);
                let y1 = (y + half + 1).min(h);
                for x in 0..w {
                    let x0 = x.saturating_sub(half);
                    let x1 = (x + half + 1).min(w);
                    let count = ((x1 - x0) * (y1 - y0)).max(1) as f64;
                    let sum = integral[y1 * iw + x1]
                        - integral[y0 * iw + x1]
                        - integral[y1 * iw + x0]
                        + integral[y0 * iw + x0];
                    let mean = sum / count;
                    mask[y * w + x] = (plane[y * w + x] as f64) < mean * ratio;
                }
            }
            mask
        }
    }
}

/// Hardens ONLY the alpha channel of a transparent PNG after supersampling:
/// thin smoothing (Gaussian or Median3x3) → hard threshold (`Otsu`, `BradleyRoth`, or `Manual`).
/// RGB pixels of surviving opaque regions are kept untouched.
pub fn harden_alpha_channel_rgba(
    rgba: &mut [u8],
    width: u32,
    height: u32,
    smooth: SmoothKind,
    method: ThresholdMethod,
) {
    let (w, h) = (width as usize, height as usize);
    let n = w * h;
    if n == 0 || rgba.len() != n * 4 {
        return;
    }
    let alpha_f: Vec<f32> = rgba.chunks_exact(4).map(|p| p[3] as f32).collect();
    let smoothed = smooth_plane(&alpha_f, w, h, smooth);
    // Invert so `threshold_plane_dark_mask` marks opaque foreground (`alpha >= threshold`).
    let inv: Vec<f32> = smoothed.iter().map(|&v| 255.0 - v).collect();
    let fg_mask = threshold_plane_dark_mask(&inv, w, h, method);
    for (i, px) in rgba.chunks_exact_mut(4).enumerate() {
        px[3] = if fg_mask[i] { 255 } else { 0 };
    }
}

/// Smooths thinly and hard-thresholds a 1-color / B&W line art / ink mask image into
/// pure `#000000` ink on `#ffffff` background (zero semi-transparent gray pixels).
pub fn hard_edge_mono_rgba(
    rgba: &mut [u8],
    width: u32,
    height: u32,
    smooth: SmoothKind,
    method: ThresholdMethod,
) {
    let (w, h) = (width as usize, height as usize);
    let n = w * h;
    if n == 0 || rgba.len() != n * 4 {
        return;
    }
    let luma: Vec<f32> = rgba
        .chunks_exact(4)
        .map(|p| {
            let a = p[3] as f32 / 255.0;
            let l = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
            l * a + 255.0 * (1.0 - a)
        })
        .collect();
    let smoothed = smooth_plane(&luma, w, h, smooth);
    let ink = threshold_plane_dark_mask(&smoothed, w, h, method);
    for (i, px) in rgba.chunks_exact_mut(4).enumerate() {
        let v = if ink[i] { 0 } else { 255 };
        px[0] = v;
        px[1] = v;
        px[2] = v;
        px[3] = 255;
    }
}

/// Locks a soft grayscale `ink_rgba` layer (`0` = black ink, `255` = white paper) into a
/// razor-sharp hard-edge mask at high resolution before tracing using edge-preserving
/// 3×3 median smoothing so sharp right-angle corners never round off.
pub fn harden_ink_mask_sdf_rgba(
    ink_rgba: &mut [u8],
    width: u32,
    height: u32,
    threshold: u8,
    smooth_sigma: f32,
) {
    let smooth = if smooth_sigma >= 1.6 {
        SmoothKind::Gaussian(0.85)
    } else if smooth_sigma > 0.0 {
        SmoothKind::Median3x3
    } else {
        SmoothKind::None
    };
    hard_edge_mono_rgba(ink_rgba, width, height, smooth, ThresholdMethod::Manual(threshold));
}

/// Expands surrounding solid colors underneath an ink mask (multi-source BFS) so
/// 2-layer `InkFlat` / `Restore1x` compositions never leave thin white hairline gaps
/// between black outlines and color fills.
pub fn dilate_flat_under_ink_rgba(
    flat_rgba: &mut [u8],
    ink_mask: &[bool],
    width: u32,
    height: u32,
    radius: usize,
) -> usize {
    let (w, h) = (width as usize, height as usize);
    let n = w * h;
    if n == 0 || flat_rgba.len() != n * 4 || ink_mask.len() != n || radius == 0 {
        return 0;
    }
    let mut dist = vec![u32::MAX; n];
    let mut q = VecDeque::with_capacity(n / 2);
    for i in 0..n {
        if !ink_mask[i] && flat_rgba[i * 4 + 3] >= 128 {
            dist[i] = 0;
            q.push_back(i);
        }
    }
    if q.is_empty() {
        return 0;
    }
    let max_d = radius as u32;
    let mut painted = 0usize;
    let dirs: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    while let Some(idx) = q.pop_front() {
        let d = dist[idx];
        if d >= max_d {
            continue;
        }
        let (x, y) = (idx % w, idx / w);
        let sp = idx * 4;
        let (sr, sg, sb) = (flat_rgba[sp], flat_rgba[sp + 1], flat_rgba[sp + 2]);
        for (dx, dy) in dirs {
            let nx = x as isize + dx;
            let ny = y as isize + dy;
            if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                continue;
            }
            let ni = ny as usize * w + nx as usize;
            if dist[ni] != u32::MAX {
                continue;
            }
            dist[ni] = d + 1;
            let dp = ni * 4;
            flat_rgba[dp] = sr;
            flat_rgba[dp + 1] = sg;
            flat_rgba[dp + 2] = sb;
            painted += 1;
            q.push_back(ni);
        }
    }
    painted
}

// ---------------------------------------------------------------------------
// Perceptual OKLab conversion & K-Means solid quantization (dithering OFF)
// ---------------------------------------------------------------------------

#[inline]
fn srgb_to_linear(c: u8) -> f32 {
    let x = c as f32 / 255.0;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb(x: f32) -> u8 {
    let c = x.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

#[inline]
pub fn srgb_to_oklab(rgb: [u8; 3]) -> [f32; 3] {
    let r = srgb_to_linear(rgb[0]);
    let g = srgb_to_linear(rgb[1]);
    let b = srgb_to_linear(rgb[2]);
    let l = 0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b;
    let m = 0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b;
    let s = 0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b;
    let l_ = l.cbrt();
    let m_ = m.cbrt();
    let s_ = s.cbrt();
    [
        0.210_454_26 * l_ + 0.793_617_8 * m_ - 0.004_072_047 * s_,
        1.977_998_5 * l_ - 2.428_592_2 * m_ + 0.450_593_7 * s_,
        0.025_904_037 * l_ + 0.782_771_77 * m_ - 0.808_675_77 * s_,
    ]
}

#[inline]
pub fn oklab_to_srgb(lab: [f32; 3]) -> [u8; 3] {
    let l_ = lab[0] + 0.396_337_78 * lab[1] + 0.215_803_76 * lab[2];
    let m_ = lab[0] - 0.105_561_346 * lab[1] - 0.063_854_17 * lab[2];
    let s_ = lab[0] - 0.089_484_18 * lab[1] - 1.291_485_5 * lab[2];
    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;
    [
        linear_to_srgb(4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_94 * s),
        linear_to_srgb(-1.268_438 * l + 2.609_757_4 * m - 0.341_319_38 * s),
        linear_to_srgb(-0.004_196_086_3 * l - 0.703_418_6 * m + 1.707_614_7 * s),
    ]
}

#[inline]
fn lab_dist2(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dl = a[0] - b[0];
    let da = a[1] - b[1];
    let db = a[2] - b[2];
    dl * dl + da * da + db * db
}

/// Fast edge-preserving bilateral pre-filter for noisy/grunge screen-print artwork.
pub fn bilateral_filter_rgba(rgba: &mut [u8], width: u32, height: u32, sigma_color: f32) {
    let (w, h) = (width as usize, height as usize);
    if w < 5 || h < 5 || rgba.len() != w * h * 4 {
        return;
    }
    let src = rgba.to_vec();
    let inv_2sc = 1.0 / (2.0 * sigma_color.max(5.0) * sigma_color.max(5.0));
    let spatial = [
        [0.37f32, 0.61, 0.37],
        [0.61, 1.00, 0.61],
        [0.37, 0.61, 0.37],
    ];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let cp = (y * w + x) * 4;
            if src[cp + 3] < 64 {
                continue;
            }
            let (cr, cg, cb) = (src[cp] as f32, src[cp + 1] as f32, src[cp + 2] as f32);
            let (mut sr, mut sg, mut sb, mut sw) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for dy in 0..3 {
                for dx in 0..3 {
                    let np = ((y + dy - 1) * w + (x + dx - 1)) * 4;
                    if src[np + 3] < 64 {
                        continue;
                    }
                    let dr = src[np] as f32 - cr;
                    let dg = src[np + 1] as f32 - cg;
                    let db = src[np + 2] as f32 - cb;
                    let wt = spatial[dy][dx] * (-(dr * dr + dg * dg + db * db) * inv_2sc).exp();
                    sr += src[np] as f32 * wt;
                    sg += src[np + 1] as f32 * wt;
                    sb += src[np + 2] as f32 * wt;
                    sw += wt;
                }
            }
            if sw > 1e-6 {
                rgba[cp] = (sr / sw).round().clamp(0.0, 255.0) as u8;
                rgba[cp + 1] = (sg / sw).round().clamp(0.0, 255.0) as u8;
                rgba[cp + 2] = (sb / sw).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

/// Quantizes opaque pixels in perceptual **OKLab** color space (deterministic K-Means++
/// or fixed hex palette snap, **dithering OFF**) followed by optional mode/morph cleanup.
///
/// Returns the exact solid sRGB palette used.
pub fn oklab_quantize_solid_rgba(
    rgba: &mut [u8],
    width: u32,
    height: u32,
    max_colors: usize,
    fixed_palette: Option<&[[u8; 3]]>,
    cleanup: SolidCleanup,
) -> Vec<[u8; 3]> {
    let (w, h) = (width as usize, height as usize);
    let n = w * h;
    if n == 0 || rgba.len() != n * 4 {
        return Vec::new();
    }
    let k = max_colors.clamp(2, 64);

    // Build deterministic sample set of opaque pixels in OKLab for fast K-Means++.
    let centers_lab: Vec<[f32; 3]> = if let Some(pal) = fixed_palette {
        if pal.is_empty() {
            return Vec::new();
        }
        pal.iter().copied().map(srgb_to_oklab).collect()
    } else {
        let mut samples = Vec::with_capacity(8192);
        let step = (n / 8192).max(1);
        for i in (0..n).step_by(step) {
            let p = i * 4;
            if rgba[p + 3] >= 128 {
                samples.push(srgb_to_oklab([rgba[p], rgba[p + 1], rgba[p + 2]]));
            }
        }
        if samples.is_empty() {
            return Vec::new();
        }
        // Seed 0 = most dark/light-representative? Deterministic farthest-point K-Means++.
        let mut centers = Vec::with_capacity(k);
        centers.push(samples[0]);
        let mut min_d = vec![f32::INFINITY; samples.len()];
        while centers.len() < k {
            let last = *centers.last().unwrap();
            let mut best_i = 0usize;
            let mut best_d = -1.0f32;
            for (si, &s) in samples.iter().enumerate() {
                let d = lab_dist2(s, last);
                if d < min_d[si] {
                    min_d[si] = d;
                }
                if min_d[si] > best_d {
                    best_d = min_d[si];
                    best_i = si;
                }
            }
            if best_d <= 1e-5 {
                break;
            }
            centers.push(samples[best_i]);
        }
        // 10 Lloyd iterations in OKLab.
        for _ in 0..10 {
            let mut sums = vec![[0.0f64; 3]; centers.len()];
            let mut cnts = vec![0u64; centers.len()];
            for &s in &samples {
                let mut bi = 0usize;
                let mut bd = f32::INFINITY;
                for (ci, &c) in centers.iter().enumerate() {
                    let d = lab_dist2(s, c);
                    if d < bd {
                        bd = d;
                        bi = ci;
                    }
                }
                sums[bi][0] += s[0] as f64;
                sums[bi][1] += s[1] as f64;
                sums[bi][2] += s[2] as f64;
                cnts[bi] += 1;
            }
            let mut max_shift = 0.0f32;
            for (ci, c) in centers.iter_mut().enumerate() {
                if cnts[ci] > 0 {
                    let next = [
                        (sums[ci][0] / cnts[ci] as f64) as f32,
                        (sums[ci][1] / cnts[ci] as f64) as f32,
                        (sums[ci][2] / cnts[ci] as f64) as f32,
                    ];
                    max_shift = max_shift.max(lab_dist2(*c, next));
                    *c = next;
                }
            }
            if max_shift < 1e-6 {
                break;
            }
        }
        centers
    };

    let pal_rgb: Vec<[u8; 3]> = if let Some(pal) = fixed_palette {
        pal.to_vec()
    } else {
        centers_lab.iter().copied().map(oklab_to_srgb).collect()
    };
    let mut labels = vec![u8::MAX; n];
    for i in 0..n {
        let p = i * 4;
        if rgba[p + 3] < 128 {
            continue;
        }
        let lab = srgb_to_oklab([rgba[p], rgba[p + 1], rgba[p + 2]]);
        let mut bi = 0usize;
        let mut bd = f32::INFINITY;
        for (ci, &c) in centers_lab.iter().enumerate() {
            let d = lab_dist2(lab, c);
            if d < bd {
                bd = d;
                bi = ci;
            }
        }
        labels[i] = bi.min(254) as u8;
    }

    // Optional small white-pinhole closing (replaces tiny near-white grunge dots inside solid colors).
    if cleanup.close_white_radius > 0 && w >= 3 && h >= 3 {
        let white_idx: Vec<bool> = pal_rgb
            .iter()
            .map(|&[r, g, b]| r >= 232 && g >= 232 && b >= 232)
            .collect();
        for _ in 0..cleanup.close_white_radius {
            let prev = labels.clone();
            for y in 1..h - 1 {
                for x in 1..w - 1 {
                    let i = y * w + x;
                    let cur = prev[i];
                    if cur == u8::MAX || !white_idx.get(cur as usize).copied().unwrap_or(false) {
                        continue;
                    }
                    let mut non_white = [0u8; 8];
                    let mut nw_cnt = 0usize;
                    for dy in -1isize..=1 {
                        for dx in -1isize..=1 {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let nb = prev[(y as isize + dy) as usize * w + (x as isize + dx) as usize];
                            if nb != u8::MAX && !white_idx.get(nb as usize).copied().unwrap_or(false) {
                                non_white[nw_cnt] = nb;
                                nw_cnt += 1;
                            }
                        }
                    }
                    if nw_cnt >= 6 {
                        labels[i] = mode_label(&non_white[..nw_cnt]);
                    }
                }
            }
        }
    }

    // Optional 3×3 majority/mode filter passes for clean flat edges.
    for _ in 0..cleanup.mode_passes {
        let prev = labels.clone();
        let mut nbs = [0u8; 9];
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let i = y * w + x;
                if prev[i] == u8::MAX {
                    continue;
                }
                let mut cnt = 0usize;
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        let nb = prev[(y as isize + dy) as usize * w + (x as isize + dx) as usize];
                        if nb != u8::MAX {
                            nbs[cnt] = nb;
                            cnt += 1;
                        }
                    }
                }
                if cnt >= 5 {
                    let m = mode_label(&nbs[..cnt]);
                    let m_hits = nbs[..cnt].iter().filter(|&&v| v == m).count();
                    if m_hits >= 5 {
                        labels[i] = m;
                    }
                }
            }
        }
    }

    if cleanup.remove_specks && w >= 3 && h >= 3 {
        let prev = labels.clone();
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let i = y * w + x;
                let cur = prev[i];
                if cur == u8::MAX {
                    continue;
                }
                let adj = [
                    prev[i - 1],
                    prev[i + 1],
                    prev[i - w],
                    prev[i + w],
                ];
                let same = adj.iter().filter(|&&v| v == cur).count();
                if same == 0 {
                    let valid: Vec<u8> = adj.into_iter().filter(|&v| v != u8::MAX).collect();
                    if !valid.is_empty() {
                        labels[i] = mode_label(&valid);
                    }
                }
            }
        }
    }

    for i in 0..n {
        let li = labels[i];
        if li == u8::MAX {
            continue;
        }
        let rgb = pal_rgb[li as usize];
        let p = i * 4;
        rgba[p] = rgb[0];
        rgba[p + 1] = rgb[1];
        rgba[p + 2] = rgb[2];
    }

    // Deduplicate to surviving palette swatches.
    let mut used = vec![false; pal_rgb.len()];
    for &li in &labels {
        if li != u8::MAX {
            used[li as usize] = true;
        }
    }
    pal_rgb
        .into_iter()
        .enumerate()
        .filter_map(|(i, c)| used[i].then_some(c))
        .collect()
}

fn mode_label(vals: &[u8]) -> u8 {
    let mut best = vals[0];
    let mut best_c = 0usize;
    for &v in vals {
        let c = vals.iter().filter(|&&x| x == v).count();
        if c > best_c {
            best_c = c;
            best = v;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bleed_transparent_rgb_prevents_white_fringe() {
        let mut rgba = vec![0u8; 4 * 4 * 4];
        // Transparent background has pure white RGB (typical white-fringe trap)
        for px in rgba.chunks_exact_mut(4) {
            px.copy_from_slice(&[255, 255, 255, 0]);
        }
        // Center pixel is solid red
        let c = (1 * 4 + 1) * 4;
        rgba[c..c + 4].copy_from_slice(&[220, 20, 30, 255]);
        let filled = bleed_transparent_rgb_rgba(&mut rgba, 4, 4, 16, 2);
        assert!(filled > 0);
        // Neighboring transparent pixel now carries red RGB, alpha stays 0.
        let n = (1 * 4 + 2) * 4;
        assert_eq!(&rgba[n..n + 4], &[220, 20, 30, 0]);
    }

    #[test]
    fn harden_alpha_and_mono_produce_zero_semitransparent_pixels() {
        let mut rgba = vec![255u8; 8 * 8 * 4];
        for y in 0..8 {
            for x in 0..8 {
                let p = (y * 8 + x) * 4;
                rgba[p + 3] = if x < 3 { 20 } else if x == 3 { 120 } else { 245 };
            }
        }
        harden_alpha_channel_rgba(&mut rgba, 8, 8, SmoothKind::Median3x3, ThresholdMethod::Manual(128));
        assert!(rgba.chunks_exact(4).all(|px| px[3] == 0 || px[3] == 255));

        let mut mono = vec![128u8; 8 * 8 * 4];
        for y in 0..8 {
            for x in 0..8 {
                let p = (y * 8 + x) * 4;
                let v = if x < 4 { 20 } else { 240 };
                mono[p..p + 4].copy_from_slice(&[v, v, v, 255]);
            }
        }
        hard_edge_mono_rgba(&mut mono, 8, 8, SmoothKind::Gaussian(1.0), ThresholdMethod::Otsu);
        assert!(mono.chunks_exact(4).all(|px| px[0] == 0 || px[0] == 255));
    }

    #[test]
    fn oklab_quantize_snaps_without_dithering_and_fills_under_ink() {
        let mut rgba = vec![255u8; 16 * 16 * 4];
        for y in 0..16 {
            for x in 0..16 {
                let p = (y * 16 + x) * 4;
                let c = if x < 8 { [230, 40, 40, 255] } else { [30, 90, 220, 255] };
                rgba[p..p + 4].copy_from_slice(&c);
            }
        }
        // Single white grunge speck inside red region
        let sp = (4 * 16 + 4) * 4;
        rgba[sp..sp + 4].copy_from_slice(&[255, 255, 255, 255]);
        let pal = oklab_quantize_solid_rgba(
            &mut rgba,
            16,
            16,
            4,
            None,
            SolidCleanup {
                mode_passes: 1,
                close_white_radius: 1,
                remove_specks: true,
            },
        );
        assert!(!pal.is_empty() && pal.len() <= 4);
        assert!(rgba[sp] > 200 && rgba[sp + 1] < 80, "white pinhole should be closed to red");

        let mut ink_mask = vec![false; 16 * 16];
        for y in 0..16 {
            ink_mask[y * 16 + 7] = true;
            let p = (y * 16 + 7) * 4;
            rgba[p..p + 4].copy_from_slice(&[255, 255, 255, 255]);
        }
        let painted = dilate_flat_under_ink_rgba(&mut rgba, &ink_mask, 16, 16, 3);
        assert!(painted >= 16);
        let seam = (8 * 16 + 7) * 4;
        assert!(rgba[seam] != 255 || rgba[seam + 1] != 255, "seam under ink must be filled");
    }
}
