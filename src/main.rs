//! VectorAnything tracing engine.
//!
//! Pure Rust, zero dependencies. Compiled to WebAssembly (`cdylib`) and called
//! from the single-page front end with raw RGBA pixels. The engine performs
//! optional background removal, perceptual colour quantization, exact
//! pixel-boundary contour extraction, and Schneider-style cubic Bezier fitting.

use std::fmt::Write as _;

const TRANSPARENT: u8 = 255;

#[derive(Clone, Copy, Default)]
struct Lab {
    l: f32,
    a: f32,
    b: f32,
}

#[derive(Clone, Copy)]
struct Pt {
    x: f32,
    y: f32,
}

impl Pt {
    fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
}

impl std::ops::Add for Pt {
    type Output = Pt;
    fn add(self, o: Pt) -> Pt {
        Pt::new(self.x + o.x, self.y + o.y)
    }
}
impl std::ops::Sub for Pt {
    type Output = Pt;
    fn sub(self, o: Pt) -> Pt {
        Pt::new(self.x - o.x, self.y - o.y)
    }
}
impl std::ops::Mul<f32> for Pt {
    type Output = Pt;
    fn mul(self, s: f32) -> Pt {
        Pt::new(self.x * s, self.y * s)
    }
}

fn dot(a: Pt, b: Pt) -> f32 {
    a.x * b.x + a.y * b.y
}

fn dist(a: Pt, b: Pt) -> f32 {
    dot(a - b, a - b).sqrt()
}

fn norm(p: Pt) -> Option<Pt> {
    let l = (p.x * p.x + p.y * p.y).sqrt();
    if l > 1e-9 && l.is_finite() {
        Some(Pt::new(p.x / l, p.y / l))
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Colour science (sRGB <-> CIELAB, D65)
// ---------------------------------------------------------------------------

fn srgb_to_linear(v: u8) -> f32 {
    let c = v as f32 / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn rgb_to_lab(r: u8, g: u8, b: u8) -> Lab {
    let rl = srgb_to_linear(r) as f64;
    let gl = srgb_to_linear(g) as f64;
    let bl = srgb_to_linear(b) as f64;
    let x = (0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl) / 0.95047;
    let y = 0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl;
    let z = (0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl) / 1.08883;
    let f = |t: f64| {
        if t > 0.008856 {
            t.cbrt()
        } else {
            7.787 * t + 16.0 / 116.0
        }
    };
    let fx = f(x);
    let fy = f(y);
    let fz = f(z);
    Lab {
        l: (116.0 * fy - 16.0) as f32,
        a: (500.0 * (fx - fy)) as f32,
        b: (200.0 * (fy - fz)) as f32,
    }
}

fn lum_u8(r: u8, g: u8, b: u8) -> u8 {
    ((77 * r as u32 + 150 * g as u32 + 29 * b as u32) >> 8) as u8
}

// ---------------------------------------------------------------------------
// Random numbers (deterministic xorshift for stable palette selection)
// ---------------------------------------------------------------------------

struct Rng(u32);
impl Rng {
    fn new(seed: u32) -> Self {
        Rng(if seed == 0 { 0x9E37_79B9 } else { seed })
    }
    fn next(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }
}

// ---------------------------------------------------------------------------
// Background removal: flood fill from the image border, starting from the
// dominant border colour. Interior regions of the same colour are preserved.
// ---------------------------------------------------------------------------

fn remove_background(data: &mut [u8], w: usize, h: usize, tol_pct: u32) -> bool {
    if tol_pct == 0 || w < 2 || h < 2 {
        return false;
    }
    let tol = tol_pct as f32 * 0.9;
    let tol2 = tol * tol;
    let n = w * h;

    // Dominant border colour, estimated from a coarse 5-bit histogram.
    let mut bin_counts = vec![0u32; 32768];
    let mut bin_sums: Vec<[u32; 4]> = vec![[0; 4]; 32768];
    let mut add_border = |idx: usize| {
        let p = idx * 4;
        if data[p + 3] < 128 {
            return;
        }
        let (r, g, b) = (data[p] as u32, data[p + 1] as u32, data[p + 2] as u32);
        let bin = (((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3)) as usize;
        bin_counts[bin] += 1;
        let s = &mut bin_sums[bin];
        s[0] += r;
        s[1] += g;
        s[2] += b;
        s[3] += 1;
    };
    for x in 0..w {
        add_border(x);
        add_border((h - 1) * w + x);
    }
    for y in 1..h - 1 {
        add_border(y * w);
        add_border(y * w + w - 1);
    }
    let mut best_bin = 0usize;
    let mut best_count = 0u32;
    for (i, &c) in bin_counts.iter().enumerate() {
        if c > best_count {
            best_count = c;
            best_bin = i;
        }
    }
    if best_count == 0 {
        return false;
    }
    let s = bin_sums[best_bin];
    let bg = [
        s[0] as f32 / s[3] as f32,
        s[1] as f32 / s[3] as f32,
        s[2] as f32 / s[3] as f32,
    ];

    let mut queue: Vec<u32> = Vec::with_capacity(n.min(1 << 20));
    let try_push = |idx: usize, queue: &mut Vec<u32>, data: &mut [u8]| {
        let p = idx * 4;
        if data[p + 3] < 128 {
            return;
        }
        let dr = data[p] as f32 - bg[0];
        let dg = data[p + 1] as f32 - bg[1];
        let db = data[p + 2] as f32 - bg[2];
        if dr * dr + dg * dg + db * db <= tol2 {
            data[p + 3] = 0;
            queue.push(idx as u32);
        }
    };
    for x in 0..w {
        try_push(x, &mut queue, data);
        try_push((h - 1) * w + x, &mut queue, data);
    }
    for y in 1..h - 1 {
        try_push(y * w, &mut queue, data);
        try_push(y * w + w - 1, &mut queue, data);
    }
    let mut head = 0usize;
    while head < queue.len() {
        let idx = queue[head] as usize;
        head += 1;
        let x = idx % w;
        let y = idx / w;
        if x > 0 {
            try_push(idx - 1, &mut queue, data);
        }
        if x + 1 < w {
            try_push(idx + 1, &mut queue, data);
        }
        if y > 0 {
            try_push(idx - w, &mut queue, data);
        }
        if y + 1 < h {
            try_push(idx + w, &mut queue, data);
        }
    }
    !queue.is_empty()
}

// ---------------------------------------------------------------------------
// Quantization
// ---------------------------------------------------------------------------

fn sort_small(a: &mut [u8]) {
    for i in 1..a.len() {
        let v = a[i];
        let mut j = i;
        while j > 0 && a[j - 1] > v {
            a[j] = a[j - 1];
            j -= 1;
        }
        a[j] = v;
    }
}

/// Light edge-preserving denoise: 3x3 per-channel median over opaque pixels.
/// Removes gradient dithering, antialias fringes and single-pixel speckles
/// before palette extraction while keeping edges and small text mostly intact.
fn median_filter(data: &mut [u8], w: usize, h: usize) {
    if w < 3 || h < 3 {
        return;
    }
    let src = data.to_vec();
    for y in 0..h {
        for x in 0..w {
            let p = (y * w + x) * 4;
            if src[p + 3] < 128 {
                continue;
            }
            let mut r = [0u8; 9];
            let mut g = [0u8; 9];
            let mut b = [0u8; 9];
            let mut n = 0usize;
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            for yy in y0..=y1 {
                let row = yy * w;
                for xx in x0..=x1 {
                    let q = (row + xx) * 4;
                    if src[q + 3] < 128 {
                        continue;
                    }
                    r[n] = src[q];
                    g[n] = src[q + 1];
                    b[n] = src[q + 2];
                    n += 1;
                }
            }
            if n < 5 {
                continue;
            }
            sort_small(&mut r[..n]);
            sort_small(&mut g[..n]);
            sort_small(&mut b[..n]);
            let m = n / 2;
            data[p] = r[m];
            data[p + 1] = g[m];
            data[p + 2] = b[m];
        }
    }
}

struct Quantized {
    labels: Vec<u8>,
    palette: Vec<[u8; 3]>,
    transparent: bool,
}

fn nearest_lab(centers: &[Lab], c: Lab) -> (usize, f32) {
    let mut best = 0usize;
    let mut best_d = f32::MAX;
    for (i, cc) in centers.iter().enumerate() {
        let dl = c.l - cc.l;
        let da = c.a - cc.a;
        let db = c.b - cc.b;
        let d = dl * dl + da * da + db * db;
        if d < best_d {
            best_d = d;
            best = i;
        }
    }
    (best, best_d)
}

fn quantize_color(data: &[u8], w: usize, h: usize, k_req: usize, transparent: bool) -> Result<Quantized, String> {
    let mut counts = vec![0u32; 32768];
    let mut sums = vec![[0u32; 4]; 32768]; // r, g, b, count
    let mut opaque_total = 0u32;
    for px in data.chunks_exact(4) {
        if px[3] < 128 {
            continue;
        }
        opaque_total += 1;
        let (r, g, b) = (px[0] as u32, px[1] as u32, px[2] as u32);
        let bin = (((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3)) as usize;
        counts[bin] += 1;
        let s = &mut sums[bin];
        s[0] += r;
        s[1] += g;
        s[2] += b;
        s[3] += 1;
    }
    if opaque_total == 0 {
        return Err("Gambar kosong atau seluruhnya transparan.".into());
    }
    let mut bins: Vec<usize> = Vec::new();
    let mut weights: Vec<f64> = Vec::new();
    let mut labs: Vec<Lab> = Vec::new();
    let mut rgbs: Vec<[u8; 3]> = Vec::new();
    for (bin, &cnt) in counts.iter().enumerate() {
        if cnt == 0 {
            continue;
        }
        let s = sums[bin];
        let c = [
            (s[0] as f32 / s[3] as f32).round() as u8,
            (s[1] as f32 / s[3] as f32).round() as u8,
            (s[2] as f32 / s[3] as f32).round() as u8,
        ];
        bins.push(bin);
        weights.push(cnt as f64);
        labs.push(rgb_to_lab(c[0], c[1], c[2]));
        rgbs.push(c);
    }
    let m = bins.len();
    let k = k_req.clamp(2, 24).min(m);

    // Per-entry cluster assignment (no clustering needed when every bin fits).
    let mut assign = vec![0usize; m];
    let mut palette_rgb: Vec<[u8; 3]> = Vec::new();
    let mut cluster_counts: Vec<u32> = Vec::new();

    if m <= k_req.clamp(2, 24) {
        palette_rgb = rgbs.clone();
        cluster_counts = weights.iter().map(|&x| x as u32).collect();
        for (i, a) in assign.iter_mut().enumerate() {
            *a = i;
        }
    } else {
        // K-means++ seeding in Lab space (heaviest bin first for stable results).
        let mut centers: Vec<Lab> = Vec::with_capacity(k);
        let first = (0..m)
            .max_by(|&a, &b| weights[a].partial_cmp(&weights[b]).unwrap())
            .unwrap_or(0);
        centers.push(labs[first]);
        let mut rng = Rng::new(0xA53C_9E17 ^ (opaque_total.wrapping_mul(2654435761)));
        let mut min_d = vec![f32::MAX; m];
        while centers.len() < k {
            let last = *centers.last().unwrap();
            let mut total = 0f64;
            for i in 0..m {
                let dl = labs[i].l - last.l;
                let da = labs[i].a - last.a;
                let db = labs[i].b - last.b;
                let d = dl * dl + da * da + db * db;
                if d < min_d[i] {
                    min_d[i] = d;
                }
                total += weights[i] * (min_d[i] as f64);
            }
            let mut pick = 0usize;
            if total > 0.0 && total.is_finite() {
                let r = (rng.next() as f64 / u32::MAX as f64) * total;
                let mut acc = 0.0;
                for i in 0..m {
                    acc += weights[i] * (min_d[i] as f64);
                    if acc >= r {
                        pick = i;
                        break;
                    }
                }
            } else {
                pick = (0..m).max_by_key(|&i| weights[i] as u32).unwrap_or(0);
            }
            centers.push(labs[pick]);
        }

        // Lloyd iterations.
        for _ in 0..14 {
            let mut sum_lab = vec![[0f64; 3]; k];
            let mut sum_rgb = vec![[0f64; 3]; k];
            let mut sum_w = vec![0f64; k];
            let mut used = vec![0u32; k];
            for i in 0..m {
                let (c, _) = nearest_lab(&centers, labs[i]);
                assign[i] = c;
                let w_i = weights[i];
                sum_lab[c][0] += labs[i].l as f64 * w_i;
                sum_lab[c][1] += labs[i].a as f64 * w_i;
                sum_lab[c][2] += labs[i].b as f64 * w_i;
                sum_rgb[c][0] += rgbs[i][0] as f64 * w_i;
                sum_rgb[c][1] += rgbs[i][1] as f64 * w_i;
                sum_rgb[c][2] += rgbs[i][2] as f64 * w_i;
                sum_w[c] += w_i;
                used[c] = used[c].saturating_add(weights[i] as u32);
            }
            let mut shift = 0f32;
            // Re-seed empty clusters at the worst represented entry.
            let empties: Vec<usize> = (0..k).filter(|&c| sum_w[c] <= 0.0).collect();
            for (e, &c) in empties.iter().enumerate() {
                let mut far_i = 0usize;
                let mut far_score = -1.0f64;
                for i in 0..m {
                    let (_, d) = nearest_lab(&centers, labs[i]);
                    let score = d as f64 * weights[i];
                    if score > far_score && !empties[..e].iter().any(|&x| x == assign[i]) {
                        far_score = score;
                        far_i = i;
                    }
                }
                centers[c] = labs[far_i];
                assign[far_i] = c;
                let _ = &mut used;
                shift = shift.max(1.0);
            }
            let mut new_centers = centers.clone();
            for c in 0..k {
                if sum_w[c] > 0.0 {
                    let nl = Lab {
                        l: (sum_lab[c][0] / sum_w[c]) as f32,
                        a: (sum_lab[c][1] / sum_w[c]) as f32,
                        b: (sum_lab[c][2] / sum_w[c]) as f32,
                    };
                    let dl = nl.l - centers[c].l;
                    let da = nl.a - centers[c].a;
                    let db = nl.b - centers[c].b;
                    shift = shift.max(dl * dl + da * da + db * db);
                    new_centers[c] = nl;
                }
            }
            centers = new_centers;
            if shift < 0.0004 {
                break;
            }
        }

        // Final assignment and exact sRGB means.
        let mut sum_rgb = vec![[0f64; 3]; k];
        let mut cluster_w = vec![0f64; k];
        for i in 0..m {
            let (c, _) = nearest_lab(&centers, labs[i]);
            assign[i] = c;
            let w_i = weights[i];
            sum_rgb[c][0] += rgbs[i][0] as f64 * w_i;
            sum_rgb[c][1] += rgbs[i][1] as f64 * w_i;
            sum_rgb[c][2] += rgbs[i][2] as f64 * w_i;
            cluster_w[c] += w_i;
        }
        for c in 0..k {
            if cluster_w[c] > 0.0 {
                let rgb = [
                    (sum_rgb[c][0] / cluster_w[c]).round().clamp(0.0, 255.0) as u8,
                    (sum_rgb[c][1] / cluster_w[c]).round().clamp(0.0, 255.0) as u8,
                    (sum_rgb[c][2] / cluster_w[c]).round().clamp(0.0, 255.0) as u8,
                ];
                palette_rgb.push(rgb);
                cluster_counts.push(cluster_w[c].round() as u32);
            }
        }
        // Some palette slots may be empty; remap compact cluster indices to 0..n.
        let mut remap = vec![usize::MAX; k];
        let mut compact: Vec<usize> = Vec::new();
        for c in 0..k {
            if cluster_w[c] > 0.0 {
                remap[c] = compact.len();
                compact.push(c);
            }
        }
        for a in assign.iter_mut() {
            *a = remap[*a];
        }
        // palette_rgb / cluster_counts already follow the order of non-empty clusters.
    }

    let used_colors = palette_rgb.len();
    // Sort palette by coverage, descending.
    let mut order: Vec<usize> = (0..used_colors).collect();
    order.sort_by(|&a, &b| cluster_counts[b].cmp(&cluster_counts[a]));
    let mut old_to_new = vec![0usize; used_colors];
    let mut palette = Vec::with_capacity(used_colors);
    for (new_i, &old_i) in order.iter().enumerate() {
        old_to_new[old_i] = new_i;
        palette.push(palette_rgb[old_i]);
    }
    for a in assign.iter_mut() {
        *a = old_to_new[*a];
    }

    // Assign each pixel directly to the nearest final palette colour in Lab.
    // Mapping whole 5-bit histogram bins instead creates jagged, alternating
    // label boundaries along smooth gradients whenever neighbouring bins were
    // pulled toward different cluster means.
    let palette_labs: Vec<Lab> = palette.iter().map(|p| rgb_to_lab(p[0], p[1], p[2])).collect();
    let mut labels = vec![TRANSPARENT; w * h];
    for (i, px) in data.chunks_exact(4).enumerate() {
        if px[3] < 128 {
            continue;
        }
        let (c, _) = nearest_lab(&palette_labs, rgb_to_lab(px[0], px[1], px[2]));
        labels[i] = c as u8;
    }
    Ok(Quantized {
        labels,
        palette,
        transparent,
    })
}

fn quantize_gray(data: &[u8], w: usize, h: usize, k_req: usize, transparent: bool) -> Result<Quantized, String> {
    let mut hist = vec![0u32; 256];
    let mut opaque = 0u32;
    for px in data.chunks_exact(4) {
        if px[3] < 128 {
            continue;
        }
        opaque += 1;
        hist[lum_u8(px[0], px[1], px[2]) as usize] += 1;
    }
    if opaque == 0 {
        return Err("Gambar kosong atau seluruhnya transparan.".into());
    }
    let entries: Vec<usize> = (0..256).filter(|&l| hist[l] > 0).collect();
    let k = k_req.clamp(2, 24).min(entries.len());
    let total: f64 = opaque as f64;

    // Quantile initialization, then 1D Lloyd iterations.
    let mut centers: Vec<f32> = Vec::new();
    for j in 0..k {
        let target = (j as f64 + 0.5) / k as f64 * total;
        let mut acc = 0f64;
        let mut pick = entries[0] as f32;
        for &l in &entries {
            acc += hist[l] as f64;
            if acc >= target {
                pick = l as f32;
                break;
            }
        }
        if !centers.iter().any(|&c| (c - pick).abs() < 0.5) {
            centers.push(pick);
        }
    }
    while centers.len() < k {
        // Add the luminance level contributing the most error.
        let mut best_l = 0f32;
        let mut best_score = -1.0f64;
        for &l in &entries {
            let d = centers.iter().map(|&c| (c - l as f32).abs()).fold(f32::MAX, f32::min);
            let score = (d as f64).powi(2) * hist[l] as f64;
            if score > best_score {
                best_score = score;
                best_l = l as f32;
            }
        }
        centers.push(best_l);
    }
    for _ in 0..20 {
        let mut sums = vec![0f64; centers.len()];
        let mut ws = vec![0f64; centers.len()];
        for &l in &entries {
            let (c, _) = centers
                .iter()
                .enumerate()
                .map(|(i, &cc)| (i, (cc - l as f32).abs()))
                .fold((0usize, f32::MAX), |a, b| if b.1 < a.1 { b } else { a });
            sums[c] += l as f64 * hist[l] as f64;
            ws[c] += hist[l] as f64;
        }
        let mut shift = 0f32;
        for c in 0..centers.len() {
            if ws[c] > 0.0 {
                let nv = (sums[c] / ws[c]) as f32;
                shift = shift.max((nv - centers[c]).abs());
                centers[c] = nv;
            }
        }
        if shift < 0.02 {
            break;
        }
    }
    // Palette by coverage.
    let mut count_by_center = vec![0u32; centers.len()];
    let mut lut = vec![0u8; 256];
    for l in 0..256 {
        if hist[l] == 0 {
            continue;
        }
        let (c, _) = centers
            .iter()
            .enumerate()
            .map(|(i, &cc)| (i, (cc - l as f32).abs()))
            .fold((0usize, f32::MAX), |a, b| if b.1 < a.1 { b } else { a });
        lut[l] = c as u8;
        count_by_center[c] += hist[l];
    }
    let mut order: Vec<usize> = (0..centers.len()).filter(|&c| count_by_center[c] > 0).collect();
    order.sort_by(|&a, &b| count_by_center[b].cmp(&count_by_center[a]));
    let mut map = vec![255u8; centers.len()];
    let mut palette = Vec::new();
    for (new_i, &old) in order.iter().enumerate() {
        map[old] = new_i as u8;
        let v = centers[old].round().clamp(0.0, 255.0) as u8;
        palette.push([v, v, v]);
    }
    for l in 0..256 {
        if hist[l] > 0 {
            lut[l] = map[lut[l] as usize];
        }
    }
    let mut labels = vec![TRANSPARENT; w * h];
    for (i, px) in data.chunks_exact(4).enumerate() {
        if px[3] < 128 {
            continue;
        }
        labels[i] = lut[lum_u8(px[0], px[1], px[2]) as usize];
    }
    Ok(Quantized {
        labels,
        palette,
        transparent,
    })
}

fn quantize_ink(data: &[u8], w: usize, h: usize, threshold_pct: u32, remove_bg: bool) -> Result<Quantized, String> {
    let thr = (threshold_pct.clamp(5, 95) as f32 / 100.0) * 255.0;
    let core_thr = thr * 0.62;
    let mut ink_count = 0u64;
    let mut core_count = 0u64;
    let mut ink_sum = [0u64; 3];
    let mut core_sum = [0u64; 3];
    let mut any_transparent = false;
    for px in data.chunks_exact(4) {
        if px[3] < 128 {
            any_transparent = true;
            continue;
        }
        let r = px[0];
        let g = px[1];
        let b = px[2];
        if (lum_u8(r, g, b) as f32) < thr {
            ink_count += 1;
            ink_sum[0] += r as u64;
            ink_sum[1] += g as u64;
            ink_sum[2] += b as u64;
            if (lum_u8(r, g, b) as f32) < core_thr {
                core_count += 1;
                core_sum[0] += r as u64;
                core_sum[1] += g as u64;
                core_sum[2] += b as u64;
            }
        }
    }
    if ink_count == 0 {
        return Err("Tidak ada tinta yang terdeteksi. Coba naikkan ambang batas.".into());
    }
    let ink_rgb = if core_count > 0 {
        [
            (core_sum[0] as f64 / core_count as f64).round() as u8,
            (core_sum[1] as f64 / core_count as f64).round() as u8,
            (core_sum[2] as f64 / core_count as f64).round() as u8,
        ]
    } else {
        [
            (ink_sum[0] as f64 / ink_count as f64).round() as u8,
            (ink_sum[1] as f64 / ink_count as f64).round() as u8,
            (ink_sum[2] as f64 / ink_count as f64).round() as u8,
        ]
    };
    let mut ink_label = 0u8;
    let mut bg_label: u8 = TRANSPARENT;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    if remove_bg {
        palette.push(ink_rgb);
    } else if ink_count as u64 * 2 > (w * h) as u64 {
        palette.push(ink_rgb);
        palette.push([255, 255, 255]);
        ink_label = 0;
        bg_label = 1;
    } else {
        palette.push([255, 255, 255]);
        palette.push(ink_rgb);
        bg_label = 0;
        ink_label = 1;
    }
    let mut labels = vec![TRANSPARENT; w * h];
    for (i, px) in data.chunks_exact(4).enumerate() {
        if px[3] < 128 {
            continue;
        }
        let l = if (lum_u8(px[0], px[1], px[2]) as f32) < thr {
            ink_label
        } else {
            bg_label
        };
        if l != TRANSPARENT {
            labels[i] = l;
        }
    }
    Ok(Quantized {
        labels,
        palette,
        transparent: remove_bg || any_transparent,
    })
}

// ---------------------------------------------------------------------------
// Cubic Bezier fitting (Schneider, Graphics Gems)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Seg {
    Line(Pt),
    Cubic(Pt, Pt, Pt),
}

#[derive(Clone, Copy)]
struct FitParams {
    eps: f32,
    curve_err2: f32,
    corner_rad: f32,
    straight_tol: f32,
    min_area: f32,
}

fn normalize_or(v: Pt, fallback: Pt) -> Pt {
    norm(v)
        .or_else(|| norm(fallback))
        .unwrap_or(Pt::new(1.0, 0.0))
}

fn eval_cubic(b: &[Pt; 4], u: f32) -> Pt {
    let v = 1.0 - u;
    b[0] * (v * v * v) + b[1] * (3.0 * v * v * u) + b[2] * (3.0 * v * u * u) + b[3] * (u * u * u)
}

fn eval_cubic_d1(b: &[Pt; 4], u: f32) -> Pt {
    let v = 1.0 - u;
    (b[1] - b[0]) * (3.0 * v * v) + (b[2] - b[1]) * (6.0 * v * u) + (b[3] - b[2]) * (3.0 * u * u)
}

fn eval_cubic_d2(b: &[Pt; 4], u: f32) -> Pt {
    let v = 1.0 - u;
    (b[0] - b[1] * 2.0 + b[2]) * (6.0 * v) + (b[1] - b[2] * 2.0 + b[3]) * (6.0 * u)
}

fn chord_param(pts: &[Pt]) -> Vec<f32> {
    let n = pts.len();
    let mut u = vec![0f32; n];
    for i in 1..n {
        u[i] = u[i - 1] + dist(pts[i], pts[i - 1]);
    }
    let total = u[n - 1];
    if total > 1e-7 {
        for x in u.iter_mut() {
            *x /= total;
        }
    } else {
        for (i, x) in u.iter_mut().enumerate() {
            *x = i as f32 / (n - 1) as f32;
        }
    }
    u
}

fn compute_max_error(pts: &[Pt], bez: &[Pt; 4], u: &[f32]) -> (f32, usize) {
    let mut max_d = 0f32;
    let mut split = pts.len() / 2;
    for i in 1..pts.len() - 1 {
        let q = eval_cubic(bez, u[i]);
        let d = dot(q - pts[i], q - pts[i]);
        if d >= max_d {
            max_d = d;
            split = i;
        }
    }
    (max_d, split)
}

fn generate_bezier(pts: &[Pt], u: &[f32], t1: Pt, t2: Pt) -> ([Pt; 4], f32, usize) {
    let n = pts.len();
    let mut c00 = 0f64;
    let mut c01 = 0f64;
    let mut c11 = 0f64;
    let mut x0 = 0f64;
    let mut x1 = 0f64;
    for i in 1..n - 1 {
        let t = u[i] as f64;
        let s = 1.0 - t;
        let b0 = s * s * s;
        let b1 = 3.0 * t * s * s;
        let b2 = 3.0 * t * t * s;
        let b3 = t * t * t;
        let a0 = Pt::new(t1.x * b1 as f32, t1.y * b1 as f32);
        let a1 = Pt::new(t2.x * b2 as f32, t2.y * b2 as f32);
        c00 += dot(a0, a0) as f64;
        c01 += dot(a0, a1) as f64;
        c11 += dot(a1, a1) as f64;
        let w0 = (b0 + b1) as f32;
        let w3 = (b2 + b3) as f32;
        let tmp = pts[i] - (pts[0] * w0 + pts[n - 1] * w3);
        x0 += dot(a0, tmp) as f64;
        x1 += dot(a1, tmp) as f64;
    }
    let det = c00 * c11 - c01 * c01;
    let (mut al, mut ar) = if det.abs() > 1e-12 {
        ((x0 * c11 - x1 * c01) / det, (c00 * x1 - c01 * x0) / det)
    } else {
        (0.0, 0.0)
    };
    let seg_len = dist(pts[0], pts[n - 1]) as f64;
    let fallback = (seg_len / 3.0).max(1e-4);
    if !al.is_finite() || !ar.is_finite() || al <= 1e-4 || ar <= 1e-4 {
        al = fallback;
        ar = fallback;
    } else {
        // A control handle longer than the chord almost always makes the
        // cubic loop back on itself when samples are sparse (e.g. a long
        // straight run collapsed by RDP). Keep handles bounded so the error
        // check below can reject bad fits instead of accepting a loop.
        let cap = seg_len.max(1e-4);
        al = al.min(cap);
        ar = ar.min(cap);
    }
    let bez = [
        pts[0],
        pts[0] + t1 * al as f32,
        pts[n - 1] + t2 * ar as f32,
        pts[n - 1],
    ];
    let (max_err, split) = compute_max_error(pts, &bez, u);
    (bez, max_err, split)
}

fn reparameterize(pts: &[Pt], u: &[f32], bez: &[Pt; 4]) -> Vec<f32> {
    let n = pts.len();
    let mut u2 = u.to_vec();
    for i in 1..n - 1 {
        let t = u[i];
        let q = eval_cubic(bez, t);
        let q1 = eval_cubic_d1(bez, t);
        let q2 = eval_cubic_d2(bez, t);
        let diff = q - pts[i];
        let num = dot(diff, q1);
        let den = dot(q1, q1) + dot(diff, q2);
        if den.abs() > 1e-9 {
            let val = t - num / den;
            if val.is_finite() {
                u2[i] = val.clamp(0.0, 1.0);
            }
        }
    }
    for i in 1..n - 1 {
        let lo = u2[i - 1] + 1e-4;
        if !u2[i].is_finite() || u2[i] <= lo {
            u2[i] = lo.min(0.9999);
        }
    }
    u2
}

fn center_tangent(pts: &[Pt], center: usize) -> Pt {
    let v1 = pts[center - 1] - pts[center];
    let v2 = pts[center] - pts[center + 1];
    (v1 + v2) * 0.5
}

fn curve_near_polyline(pts: &[Pt], bez: &[Pt; 4], limit2: f32) -> bool {
    // Sample the interior of the cubic and make sure it stays close to the
    // simplified polyline. Checking only the original sample points is not
    // enough: RDP can leave a long straight run with samples only near its
    // ends, and a badly fitted cubic can bow far away in between.
    for s in 1..16 {
        let t = s as f32 / 16.0;
        let q = eval_cubic(bez, t);
        let mut best = f32::MAX;
        for w in pts.windows(2) {
            let a = w[0];
            let ab = w[1] - a;
            let len2 = dot(ab, ab);
            let u = if len2 > 1e-9 {
                (dot(q - a, ab) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let proj = a + ab * u;
            let d2 = dot(q - proj, q - proj);
            if d2 < best {
                best = d2;
            }
        }
        if best > limit2 {
            return false;
        }
    }
    true
}

fn fit_cubic(
    pts: &[Pt],
    t1: Pt,
    t2: Pt,
    err2: f32,
    guard2: f32,
    depth: u32,
    out: &mut Vec<Seg>,
) {
    let n = pts.len();
    if n <= 2 {
        out.push(Seg::Line(pts[n - 1]));
        return;
    }
    let mut u = chord_param(pts);
    let (mut bez, mut max_err, mut split) = generate_bezier(pts, &u, t1, t2);
    if max_err < err2 && curve_near_polyline(pts, &bez, guard2) {
        out.push(Seg::Cubic(bez[1], bez[2], bez[3]));
        return;
    }
    if max_err < err2 * 16.0 && depth < 12 {
        for _ in 0..7 {
            let u2 = reparameterize(pts, &u, &bez);
            let (b2, e2, s2) = generate_bezier(pts, &u2, t1, t2);
            u = u2;
            bez = b2;
            max_err = e2;
            split = s2;
            if max_err < err2 && curve_near_polyline(pts, &bez, guard2) {
                out.push(Seg::Cubic(bez[1], bez[2], bez[3]));
                return;
            }
        }
    }
    if depth >= 16 {
        // Never emit an unverified fit: fall back to the simplified polyline.
        for p in &pts[1..] {
            out.push(Seg::Line(*p));
        }
        return;
    }
    let split_idx = split.clamp(1, n - 2);
    let tc = normalize_or(center_tangent(pts, split_idx), pts[split_idx - 1] - pts[split_idx]);
    fit_cubic(&pts[..=split_idx], t1, tc, err2, guard2, depth + 1, out);
    let neg = Pt::new(-tc.x, -tc.y);
    fit_cubic(&pts[split_idx..], neg, t2, err2, guard2, depth + 1, out);
}

fn is_straight(pts: &[Pt], tol: f32) -> bool {
    let n = pts.len();
    if n <= 2 {
        return true;
    }
    let a = pts[0];
    let b = pts[n - 1];
    let ab = b - a;
    let len = (ab.x * ab.x + ab.y * ab.y).sqrt();
    let tol2 = tol * tol;
    for p in &pts[1..n - 1] {
        let d2 = if len > 1e-6 {
            let cross = (p.x - a.x) * ab.y - (p.y - a.y) * ab.x;
            (cross * cross) / (len * len)
        } else {
            dot(*p - a, *p - a)
        };
        if d2 > tol2 {
            return false;
        }
    }
    true
}

fn fit_section(pts: &[Pt], t1: Pt, t2: Pt, fit: &FitParams, out: &mut Vec<Seg>) {
    let n = pts.len();
    if n < 2 {
        return;
    }
    if n == 2 || is_straight(pts, fit.straight_tol) {
        out.push(Seg::Line(pts[n - 1]));
    } else {
        let curve_tol = fit.curve_err2.sqrt();
        let guard = curve_tol + fit.eps + 0.5;
        fit_cubic(pts, t1, t2, fit.curve_err2, guard * guard, 0, out);
    }
}

fn farthest_from(pts: &[Pt], from: usize) -> usize {
    let mut best = from;
    let mut best_d = -1.0f32;
    let p = pts[from];
    for (i, q) in pts.iter().enumerate() {
        let d = dot(*q - p, *q - p);
        if d > best_d {
            best_d = d;
            best = i;
        }
    }
    best
}

fn push_num(out: &mut String, v: f32) {
    if !v.is_finite() {
        out.push('0');
        return;
    }
    let r = (v * 100.0).round() / 100.0;
    if (r - r.round()).abs() < 1e-5 {
        let _ = write!(out, "{}", r.round() as i64);
    } else {
        let mut s = format!("{:.2}", r);
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
        if s == "-0" {
            s.clear();
            s.push('0');
        }
        out.push_str(&s);
    }
}

fn push_point(out: &mut String, p: Pt) {
    push_num(out, p.x);
    out.push(' ');
    push_num(out, p.y);
}

fn loop_to_path(pts: &[Pt], fit: &FitParams, out: &mut String) -> bool {
    let n = pts.len();
    if n < 3 {
        return false;
    }
    let mut corners: Vec<usize> = Vec::new();
    for i in 0..n {
        let prev = pts[(i + n - 1) % n];
        let next = pts[(i + 1) % n];
        let a = pts[i] - prev;
        let b = next - pts[i];
        let cross = (a.x * b.y - a.y * b.x).abs();
        let turn = cross.atan2(dot(a, b));
        if turn > fit.corner_rad {
            corners.push(i);
        }
    }
    let mut breaks: Vec<usize> = Vec::new();
    let mut is_corner: Vec<bool> = Vec::new();
    if corners.len() >= 2 {
        breaks = corners.clone();
        is_corner = vec![true; breaks.len()];
    } else if corners.len() == 1 {
        let c = corners[0];
        let far = farthest_from(pts, c);
        if far == c {
            return false;
        }
        let mut bps = vec![(c, true), (far, false)];
        bps.sort_by_key(|x| x.0);
        for (idx, corner) in bps {
            breaks.push(idx);
            is_corner.push(corner);
        }
    } else {
        let a = farthest_from(pts, 0);
        let b = farthest_from(pts, a);
        if a == b {
            return false;
        }
        let mut bps = vec![(a, false), (b, false)];
        bps.sort_by_key(|x| x.0);
        for (idx, corner) in bps {
            breaks.push(idx);
            is_corner.push(corner);
        }
    }
    if breaks.len() < 2 {
        return false;
    }
    let mut segs: Vec<Seg> = Vec::new();
    let nb = breaks.len();
    for bi in 0..nb {
        let start = breaks[bi];
        let end = breaks[(bi + 1) % nb];
        // Collect the points along the loop from start to end (inclusive).
        let mut idxs: Vec<usize> = vec![start];
        let mut cur = start;
        let mut guard = 0usize;
        loop {
            cur = (cur + 1) % n;
            idxs.push(cur);
            if cur == end || guard > n {
                break;
            }
            guard += 1;
        }
        if idxs.len() < 2 {
            continue;
        }
        let section: Vec<Pt> = idxs.iter().map(|&i| pts[i]).collect();
        let m = idxs.len();
        let chord = section[m - 1] - section[0];
        let t1_raw = if is_corner[bi] {
            section[1] - section[0]
        } else {
            pts[(start + 1) % n] - pts[(start + n - 1) % n]
        };
        let t2_raw = if is_corner[(bi + 1) % nb] {
            section[m - 2] - section[m - 1]
        } else {
            pts[(end + n - 1) % n] - pts[(end + 1) % n]
        };
        let t1 = normalize_or(t1_raw, chord);
        let t2 = normalize_or(t2_raw, Pt::new(-chord.x, -chord.y));
        fit_section(&section, t1, t2, fit, &mut segs);
    }
    if segs.is_empty() {
        return false;
    }
    out.push('M');
    push_point(out, pts[breaks[0]]);
    for seg in &segs {
        match *seg {
            Seg::Line(p) => {
                out.push('L');
                push_point(out, p);
            }
            Seg::Cubic(c1, c2, p) => {
                out.push('C');
                push_point(out, c1);
                out.push(' ');
                push_point(out, c2);
                out.push(' ');
                push_point(out, p);
            }
        }
    }
    out.push('Z');
    true
}

// ---------------------------------------------------------------------------
// Closed-loop RDP simplification
// ---------------------------------------------------------------------------

fn rdp_mark(pts: &[Pt], start: usize, end: usize, eps2: f32, keep: &mut [bool]) {
    let n = pts.len();
    let mut stack: Vec<(usize, usize)> = vec![(start, end)];
    while let Some((a, b)) = stack.pop() {
        if b <= a + 1 {
            continue;
        }
        let pa = pts[a % n];
        let pb = pts[b % n];
        let dx = pb.x - pa.x;
        let dy = pb.y - pa.y;
        let len2 = dx * dx + dy * dy;
        let mut max_d = -1.0f32;
        let mut idx = 0usize;
        for k in (a + 1)..b {
            let p = pts[k % n];
            let d2 = if len2 > 1e-9 {
                let cross = (p.x - pa.x) * dy - (p.y - pa.y) * dx;
                (cross * cross) / len2
            } else {
                let ex = p.x - pa.x;
                let ey = p.y - pa.y;
                ex * ex + ey * ey
            };
            if d2 > max_d {
                max_d = d2;
                idx = k;
            }
        }
        if max_d > eps2 {
            keep[idx % n] = true;
            stack.push((a, idx));
            stack.push((idx, b));
        }
    }
}

fn simplify_closed(pts: &[Pt], eps: f32) -> Vec<Pt> {
    let n = pts.len();
    if n <= 4 {
        return pts.to_vec();
    }
    let far = farthest_from(pts, 0);
    if far == 0 {
        return pts.to_vec();
    }
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[far] = true;
    let eps2 = eps * eps;
    rdp_mark(pts, 0, far, eps2, &mut keep);
    rdp_mark(pts, far, n, eps2, &mut keep);
    (0..n).filter(|&i| keep[i]).map(|i| pts[i]).collect()
}

// ---------------------------------------------------------------------------
// Pixel-boundary contour tracing per colour
// ---------------------------------------------------------------------------

fn dir_code(diff: i32, stride: i32) -> i32 {
    if diff == 1 {
        0 // east
    } else if diff == stride {
        1 // south
    } else if diff == -1 {
        2 // west
    } else {
        3 // north
    }
}

fn trace_color(
    c: u8,
    labels: &[u8],
    w: usize,
    h: usize,
    pixels: &[u32],
    fit: &FitParams,
    head: &mut [i32],
) -> (String, usize) {
    let stride = w + 1;
    let mut m = 0usize;
    for &pi in pixels {
        let p = pi as usize;
        let x = p % w;
        let y = p / w;
        if y == 0 || labels[p - w] != c {
            m += 1;
        }
        if x == w - 1 || labels[p + 1] != c {
            m += 1;
        }
        if y == h - 1 || labels[p + w] != c {
            m += 1;
        }
        if x == 0 || labels[p - 1] != c {
            m += 1;
        }
    }
    if m == 0 {
        return (String::new(), 0);
    }
    let mut from = vec![0i32; m];
    let mut to = vec![0i32; m];
    let mut next = vec![-1i32; m];
    let mut ei = 0usize;
    {
        let mut add_edge = |u: i32, v: i32| {
            from[ei] = u;
            to[ei] = v;
            next[ei] = head[u as usize];
            head[u as usize] = ei as i32;
            ei += 1;
        };
        for &pi in pixels {
            let p = pi as usize;
            let x = p % w;
            let y = p / w;
            let v0 = (y * stride + x) as i32;
            if y == 0 || labels[p - w] != c {
                add_edge(v0, v0 + 1); // top: east
            }
            if x == w - 1 || labels[p + 1] != c {
                add_edge(v0 + 1, v0 + 1 + stride as i32); // right: south
            }
            if y == h - 1 || labels[p + w] != c {
                add_edge(v0 + 1 + stride as i32, v0 + stride as i32); // bottom: west
            }
            if x == 0 || labels[p - 1] != c {
                add_edge(v0 + stride as i32, v0); // left: north
            }
        }
    }
    let mut visited = vec![0u8; m];
    let mut path = String::new();
    let mut shapes = 0usize;
    let mut raw: Vec<i32> = Vec::new();
    let mut pts: Vec<Pt> = Vec::new();
    let stride_i = stride as i32;
    for e0 in 0..m {
        if visited[e0] != 0 {
            continue;
        }
        raw.clear();
        let mut area2: i64 = 0;
        let mut cur = e0 as i32;
        let mut closed = false;
        loop {
            visited[cur as usize] = 1;
            let u = from[cur as usize];
            let v = to[cur as usize];
            let uu = u as usize;
            let vv = v as usize;
            let ux = (uu % stride) as i64;
            let uy = (uu / stride) as i64;
            let vx = (vv % stride) as i64;
            let vy = (vv / stride) as i64;
            raw.push(ux as i32);
            raw.push(uy as i32);
            area2 += ux * vy - vx * uy;
            let out1 = head[vv];
            if out1 < 0 {
                break;
            }
            let out2 = next[out1 as usize];
            let chosen = if out2 < 0 {
                out1
            } else {
                let d_in = dir_code(v - u, stride_i);
                let d1 = dir_code(to[out1 as usize] - v, stride_i);
                let d2 = dir_code(to[out2 as usize] - v, stride_i);
                if (d1 - d_in) & 3 <= (d2 - d_in) & 3 {
                    out1
                } else {
                    out2
                }
            };
            if chosen == e0 as i32 {
                closed = true;
                break;
            }
            if chosen < 0 || visited[chosen as usize] != 0 {
                break;
            }
            cur = chosen;
        }
        if !closed {
            continue;
        }
        let area = area2.abs() as f32 * 0.5;
        if area + 1e-4 < fit.min_area {
            continue;
        }
        let nraw = raw.len() / 2;
        if nraw < 4 {
            continue;
        }
        // Drop collinear vertices along pixel-grid straight runs.
        pts.clear();
        for i in 0..nraw {
            let prev = (i + nraw - 1) % nraw;
            let nxt = (i + 1) % nraw;
            let ax = (raw[i * 2] - raw[prev * 2]) as i64;
            let ay = (raw[i * 2 + 1] - raw[prev * 2 + 1]) as i64;
            let bx = (raw[nxt * 2] - raw[i * 2]) as i64;
            let by = (raw[nxt * 2 + 1] - raw[i * 2 + 1]) as i64;
            if ax * by - ay * bx != 0 {
                pts.push(Pt::new(raw[i * 2] as f32, raw[i * 2 + 1] as f32));
            }
        }
        if pts.len() < 3 {
            continue;
        }
        let simplified = simplify_closed(&pts, fit.eps);
        if simplified.len() < 3 {
            continue;
        }
        let mut local = String::new();
        if loop_to_path(&simplified, fit, &mut local) {
            if shapes > 0 {
                path.push(' ');
            }
            path.push_str(&local);
            shapes += 1;
        }
    }
    for i in 0..m {
        head[from[i] as usize] = -1;
    }
    (path, shapes)
}

fn make_fit(detail: u32, smoothing: u32, w: usize, h: usize) -> FitParams {
    let d = detail.clamp(1, 100) as f32 / 100.0;
    let s = smoothing.clamp(0, 100) as f32 / 100.0;
    let base = 1.12 - 0.44 * d;
    let eps = base * (0.86 + 0.72 * s);
    let curve_tol = (0.30 + 1.25 * s.powf(1.2)) * (1.15 - 0.35 * d);
    let corner_deg = 30.0 + 62.0 * s;
    let straight_tol = (eps * 0.55).clamp(0.30, 0.85);
    let n = (w * h) as f32;
    let min_area = (((1.0 - d) * 12.0 + 2.0) * (n / 1_000_000.0).max(0.12))
        .max(1.1)
        .min(10.0);
    FitParams {
        eps,
        curve_err2: curve_tol * curve_tol,
        corner_rad: corner_deg.to_radians(),
        straight_tol,
        min_area,
    }
}

fn build_svg(
    labels: &[u8],
    palette: &[[u8; 3]],
    w: usize,
    h: usize,
    fit: &FitParams,
) -> (String, usize, usize) {
    let k = palette.len();
    let mut counts = vec![0u32; k];
    for &l in labels {
        if l != TRANSPARENT {
            counts[l as usize] += 1;
        }
    }
    let mut offsets = vec![0usize; k + 1];
    for c in 0..k {
        offsets[c + 1] = offsets[c] + counts[c] as usize;
    }
    let total = offsets[k];
    let mut by_color = vec![0u32; total];
    let mut cursor = offsets.clone();
    for (i, &l) in labels.iter().enumerate() {
        if l != TRANSPARENT {
            let c = l as usize;
            by_color[cursor[c]] = i as u32;
            cursor[c] += 1;
        }
    }
    let mut head = vec![-1i32; (w + 1) * (h + 1)];
    let mut body = String::new();
    let mut paths_used = 0usize;
    let mut shapes = 0usize;
    for c in 0..k {
        let pixels = &by_color[offsets[c]..offsets[c + 1]];
        if pixels.is_empty() {
            continue;
        }
        let (d, shape_count) = trace_color(c as u8, labels, w, h, pixels, fit, &mut head);
        if shape_count == 0 {
            continue;
        }
        let [r, g, b] = palette[c];
        let _ = writeln!(
            body,
            "<path fill=\"#{:02x}{:02x}{:02x}\" fill-rule=\"evenodd\" stroke=\"#{:02x}{:02x}{:02x}\" stroke-width=\"2\" stroke-linejoin=\"round\" d=\"{}\"/>",
            r, g, b, r, g, b, d
        );
        paths_used += 1;
        shapes += shape_count;
    }
    let svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {w} {h}\" width=\"{w}\" height=\"{h}\">\n{body}</svg>"
    );
    (svg, shapes, paths_used)
}

// ---------------------------------------------------------------------------
// Main pipeline
// ---------------------------------------------------------------------------

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn error_response(message: &str) -> Vec<u8> {
    format!("{{\"ok\":false,\"error\":\"{}\"}}\n", json_escape(message)).into_bytes()
}

#[allow(clippy::too_many_arguments)]
fn run_trace(
    input: &[u8],
    w: usize,
    h: usize,
    mode: u32,
    colors: u32,
    detail: u32,
    smoothing: u32,
    threshold: u32,
    remove_bg: bool,
    tol: u32,
) -> Vec<u8> {
    if w == 0 || h == 0 || w > 4096 || h > 4096 || w.saturating_mul(h) > 4_500_000 {
        return error_response("Ukuran gambar terlalu besar untuk diproses.");
    }
    if input.len() != w * h * 4 {
        return error_response("Data piksel tidak lengkap.");
    }
    let mut data = input.to_vec();
    let mut transparent = data.chunks_exact(4).any(|px| px[3] < 128);
    if !data.chunks_exact(4).any(|px| px[3] >= 128) {
        return error_response("Gambar kosong atau seluruhnya transparan.");
    }
    if remove_bg && mode != 2 {
        if remove_background(&mut data, w, h, tol) {
            transparent = true;
        }
    }
    if mode != 2 {
        median_filter(&mut data, w, h);
    }
    let quantized = match mode {
        1 => quantize_gray(&data, w, h, colors as usize, transparent),
        2 => quantize_ink(&data, w, h, threshold, remove_bg),
        _ => quantize_color(&data, w, h, colors as usize, transparent),
    };
    let q = match quantized {
        Ok(q) => q,
        Err(msg) => return error_response(&msg),
    };
    let fit = make_fit(detail, smoothing, w, h);
    let (svg, shapes, paths) = build_svg(&q.labels, &q.palette, w, h, &fit);
    if shapes == 0 || paths == 0 {
        return error_response("Tidak ada bentuk yang bisa dijiplak. Coba naikkan detail atau ubah pengaturan.");
    }
    // Actual palette usage after quantization.
    let mut used_counts = vec![0u32; q.palette.len()];
    let mut opaque = 0u64;
    for &l in &q.labels {
        if l != TRANSPARENT {
            used_counts[l as usize] += 1;
            opaque += 1;
        }
    }
    let opaque_total = opaque.max(1) as f64;
    let mut pal_json = String::new();
    let mut used_colors = 0usize;
    for (i, [r, g, b]) in q.palette.iter().enumerate() {
        if used_counts[i] == 0 {
            continue;
        }
        if used_colors > 0 {
            pal_json.push(',');
        }
        let pct = used_counts[i] as f64 / opaque_total * 100.0;
        let _ = write!(pal_json, "[\"#{:02x}{:02x}{:02x}\",{:.1}]", r, g, b, pct);
        used_colors += 1;
    }
    let meta = format!(
        "{{\"ok\":true,\"width\":{},\"height\":{},\"colors\":{},\"paths\":{},\"shapes\":{},\"bytes\":{},\"transparent\":{},\"palette\":[{}]}}\n",
        w, h, used_colors, paths, shapes, svg.len(), if q.transparent { "true" } else { "false" }, pal_json
    );
    let mut out = Vec::with_capacity(meta.len() + svg.len());
    out.extend_from_slice(meta.as_bytes());
    out.extend_from_slice(svg.as_bytes());
    out
}

// ---------------------------------------------------------------------------
// WebAssembly ABI
// ---------------------------------------------------------------------------

static mut RESULT_PTR: *mut u8 = std::ptr::null_mut();
static mut RESULT_LEN: usize = 0;
static mut RESULT_CAP: usize = 0;

fn store_result(bytes: Vec<u8>) -> *mut u8 {
    unsafe {
        if !RESULT_PTR.is_null() {
            let old = Vec::from_raw_parts(RESULT_PTR, RESULT_LEN, RESULT_CAP);
            drop(old);
        }
        let mut v = bytes;
        let ptr = v.as_mut_ptr();
        let len = v.len();
        let cap = v.capacity();
        std::mem::forget(v);
        RESULT_PTR = ptr;
        RESULT_LEN = len;
        RESULT_CAP = cap;
        ptr
    }
}

#[no_mangle]
pub extern "C" fn va_alloc(len: usize) -> *mut u8 {
    let mut v = vec![0u8; len].into_boxed_slice();
    let ptr = v.as_mut_ptr();
    std::mem::forget(v);
    ptr
}

#[no_mangle]
pub extern "C" fn va_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        let slice = std::ptr::slice_from_raw_parts_mut(ptr, len);
        drop(Box::from_raw(slice));
    }
}

#[no_mangle]
pub extern "C" fn va_result_len() -> u32 {
    unsafe { RESULT_LEN as u32 }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn va_trace(
    ptr: *const u8,
    width: u32,
    height: u32,
    mode: u32,
    colors: u32,
    detail: u32,
    smoothing: u32,
    threshold: u32,
    remove_bg: u32,
    tol: u32,
) -> *mut u8 {
    if ptr.is_null() {
        return store_result(error_response("Data gambar tidak ditemukan."));
    }
    let len = (width as usize).saturating_mul(height as usize).saturating_mul(4);
    let input = unsafe { std::slice::from_raw_parts(ptr, len) };
    let out = run_trace(
        input,
        width as usize,
        height as usize,
        mode,
        colors,
        detail,
        smoothing,
        threshold,
        remove_bg != 0,
        tol,
    );
    store_result(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta_of(out: &[u8]) -> String {
        let s = std::str::from_utf8(out).unwrap();
        s.split('\n').next().unwrap().to_string()
    }

    fn svg_of(out: &[u8]) -> String {
        let s = std::str::from_utf8(out).unwrap();
        s.splitn(2, '\n').nth(1).unwrap_or("").to_string()
    }

    fn canvas(w: usize, h: usize, color: [u8; 4]) -> Vec<u8> {
        let mut v = Vec::with_capacity(w * h * 4);
        for _ in 0..w * h {
            v.extend_from_slice(&color);
        }
        v
    }

    fn paint_rect(buf: &mut [u8], w: usize, x0: usize, y0: usize, x1: usize, y1: usize, color: [u8; 4]) {
        for y in y0..y1 {
            for x in x0..x1 {
                let p = (y * w + x) * 4;
                buf[p..p + 4].copy_from_slice(&color);
            }
        }
    }

    #[test]
    fn traces_simple_shapes() {
        let (w, h) = (48usize, 48usize);
        let mut img = canvas(w, h, [245, 240, 230, 255]);
        paint_rect(&mut img, w, 8, 8, 28, 28, [230, 57, 70, 255]);
        paint_rect(&mut img, w, 24, 20, 42, 40, [29, 53, 87, 255]);
        let out = run_trace(&img, w, h, 0, 4, 80, 30, 50, false, 38);
        let meta = meta_of(&out);
        let svg = svg_of(&out);
        assert!(meta.contains("\"ok\":true"), "meta: {meta}");
        assert!(meta.contains("\"transparent\":false"), "meta: {meta}");
        assert!(svg.starts_with("<svg"), "svg: {svg}");
        assert!(svg.contains("<path"), "svg: {svg}");
        assert!(svg.contains("fill-rule=\"evenodd\""), "svg: {svg}");
    }

    #[test]
    fn removes_uniform_background() {
        let (w, h) = (64usize, 48usize);
        let mut img = canvas(w, h, [255, 255, 255, 255]);
        paint_rect(&mut img, w, 16, 8, 48, 40, [255, 90, 40, 255]);
        paint_rect(&mut img, w, 26, 16, 38, 32, [255, 255, 255, 255]);
        let out = run_trace(&img, w, h, 0, 4, 75, 40, 50, true, 38);
        let meta = meta_of(&out);
        assert!(meta.contains("\"ok\":true"), "meta: {meta}");
        assert!(meta.contains("\"transparent\":true"), "meta: {meta}");
        // Interior white must survive as a hole, not be flood-filled away.
        assert!(meta.contains("#ffffff") || meta.contains("#feffff") || meta.contains("#fefefe"), "meta: {meta}");
    }

    #[test]
    fn ink_mode_produces_dark_strokes() {
        let (w, h) = (64usize, 64usize);
        let mut img = canvas(w, h, [248, 246, 242, 255]);
        paint_rect(&mut img, w, 10, 28, 54, 36, [24, 24, 22, 255]);
        let out = run_trace(&img, w, h, 2, 2, 80, 20, 55, true, 38);
        let meta = meta_of(&out);
        assert!(meta.contains("\"ok\":true"), "meta: {meta}");
        assert!(meta.contains("\"transparent\":true"), "meta: {meta}");
        assert!(meta.contains("\"colors\":1"), "meta: {meta}");
    }

    #[test]
    fn rejects_empty_ink() {
        let (w, h) = (16usize, 16usize);
        let img = canvas(w, h, [250, 250, 250, 255]);
        let out = run_trace(&img, w, h, 2, 2, 80, 20, 55, true, 38);
        assert!(meta_of(&out).contains("\"ok\":false"));
    }

    #[test]
    fn rdp_reduces_collinear_points() {
        let mut pts = Vec::new();
        for i in 0..=20 {
            pts.push(Pt::new(i as f32, 0.0));
        }
        for i in 1..=20 {
            pts.push(Pt::new(20.0, i as f32));
        }
        for i in 1..=20 {
            pts.push(Pt::new(20.0 - i as f32, 20.0));
        }
        for i in 1..=19 {
            pts.push(Pt::new(0.0, 20.0 - i as f32));
        }
        let s = simplify_closed(&pts, 0.8);
        assert!(s.len() <= 8, "got {} points", s.len());
    }

    #[test]
    fn cubic_fit_approximates_circle() {
        let n = 60usize;
        let mut pts = Vec::new();
        for i in 0..n {
            let a = i as f32 / n as f32 * std::f32::consts::TAU;
            pts.push(Pt::new(100.0 + 40.0 * a.cos(), 100.0 + 40.0 * a.sin()));
        }
        let fit = make_fit(85, 45, 400, 400);
        let mut d = String::new();
        assert!(loop_to_path(&pts, &fit, &mut d));
        assert!(d.contains('C'), "expected cubic curves, got {d}");
        assert!(d.ends_with('Z'));
    }

    #[test]
    fn gray_mode_returns_gray_palette() {
        let (w, h) = (40usize, 40usize);
        let mut img = canvas(w, h, [20, 20, 20, 255]);
        paint_rect(&mut img, w, 0, 20, 40, 40, [230, 230, 230, 255]);
        let out = run_trace(&img, w, h, 1, 4, 70, 40, 50, false, 38);
        let meta = meta_of(&out);
        assert!(meta.contains("\"ok\":true"), "meta: {meta}");
        let svg = svg_of(&out);
        for path in svg.split("<path fill=\"#").skip(1) {
            let hex = &path[..6];
            assert_eq!(&hex[0..2], &hex[2..4]);
            assert_eq!(&hex[2..4], &hex[4..6]);
        }
    }
}
