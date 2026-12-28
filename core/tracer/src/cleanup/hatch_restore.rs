//! Pure-math comic hatching restoration kernel (zero AI, zero external deps).
//!
//! Uses Morphological Black-Hat + 2×2 Structure Tensor coherency + 1D Hessian ridge NMS
//! + PCA stroke fitting + parallel-sibling clustering to:
//!   1. Turn blurry gray/beige comic hatching streaks into crisp tapered black G-pen vector strokes.
//!   2. Restore the muddy neutral background underneath back to clean flat base color (`#ffffff` / cream).
//!   3. Leave solid outlines, eyes, and saturated fills (e.g. red spots, coins, blocks) untouched.

/// One extracted comic hatching stroke in pixel coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HatchStroke {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub width: f32,
}

impl HatchStroke {
    /// Serializes this stroke as a tapered G-pen comic ink SVG `<path>` element.
    pub fn to_tapered_svg_path(&self) -> String {
        let (dx, dy) = (self.x1 - self.x0, self.y1 - self.y0);
        let len = dx.hypot(dy);
        if len < 1e-3 {
            return String::new();
        }
        let (nx, ny) = (-dy / len, dx / len);
        let profile: [(f32, f32); 5] = [
            (0.0, 0.18),
            (0.18, 0.85),
            (0.50, 1.00),
            (0.82, 0.85),
            (1.0, 0.18),
        ];
        let mut left = Vec::with_capacity(5);
        let mut right = Vec::with_capacity(5);
        for (t, f) in profile {
            let (cx, cy) = (self.x0 + dx * t, self.y0 + dy * t);
            let hw = self.width * 0.5 * f;
            left.push((cx + nx * hw, cy + ny * hw));
            right.push((cx - nx * hw, cy - ny * hw));
        }
        use std::fmt::Write;
        let mut d = String::with_capacity(128);
        for (i, (px, py)) in left.iter().chain(right.iter().rev()).enumerate() {
            if i == 0 {
                let _ = write!(d, "M{px:.2} {py:.2}");
            } else {
                let _ = write!(d, " L{px:.2} {py:.2}");
            }
        }
        d.push_str(" Z");
        format!(r##"<path d="{d}" fill="#111111"/>"##)
    }
}

/// Output from [`restore_comic_hatching_rgba`].
#[derive(Clone, Debug, Default)]
pub struct HatchRestoreReport {
    pub candidates: usize,
    pub strokes: Vec<HatchStroke>,
    pub restored_bg_pixels: usize,
}

fn luma_of(r: f32, g: f32, b: f32) -> f32 {
    0.299 * r + 0.587 * g + 0.114 * b
}

fn disk_offsets(radius: isize) -> Vec<(isize, isize)> {
    let r2 = (radius * radius) as f32 + 0.5;
    let mut out = Vec::new();
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            if (dx * dx + dy * dy) as f32 <= r2 {
                out.push((dx, dy));
            }
        }
    }
    out
}

fn gaussian_kernel_1d(sigma: f32) -> Vec<f32> {
    let r = (sigma * 2.5).ceil() as isize;
    let mut k = Vec::with_capacity((2 * r + 1) as usize);
    let mut sum = 0.0f32;
    for i in -r..=r {
        let v = (-0.5 * (i as f32 / sigma).powi(2)).exp();
        k.push(v);
        sum += v;
    }
    for v in &mut k {
        *v /= sum;
    }
    k
}

fn blur_separable(src: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    let k = gaussian_kernel_1d(sigma);
    let r = (k.len() / 2) as isize;
    let mut tmp = vec![0.0f32; w * h];
    let mut dst = vec![0.0f32; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = 0.0f32;
            for (ki, &kv) in k.iter().enumerate() {
                let sx = (x as isize + ki as isize - r).clamp(0, (w - 1) as isize) as usize;
                acc += src[row + sx] * kv;
            }
            tmp[row + x] = acc;
        }
    }
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0f32;
            for (ki, &kv) in k.iter().enumerate() {
                let sy = (y as isize + ki as isize - r).clamp(0, (h - 1) as isize) as usize;
                acc += tmp[sy * w + x] * kv;
            }
            dst[y * w + x] = acc;
        }
    }
    dst
}

fn dilate_bool(src: &[bool], w: usize, h: usize, radius: isize) -> Vec<bool> {
    let offs = disk_offsets(radius);
    let mut out = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            if !src[y * w + x] {
                continue;
            }
            for &(dx, dy) in &offs {
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                    out[ny as usize * w + nx as usize] = true;
                }
            }
        }
    }
    out
}

fn sample_bilinear(src: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
    let xc = x.clamp(0.0, (w - 1) as f32);
    let yc = y.clamp(0.0, (h - 1) as f32);
    let x0 = xc.floor() as usize;
    let y0 = yc.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = xc - x0 as f32;
    let ty = yc - y0 as f32;
    let a = src[y0 * w + x0] * (1.0 - tx) + src[y0 * w + x1] * tx;
    let b = src[y1 * w + x0] * (1.0 - tx) + src[y1 * w + x1] * tx;
    a * (1.0 - ty) + b * ty
}

fn connected_components(mask: &[bool], w: usize, h: usize) -> (Vec<usize>, Vec<Vec<(usize, usize)>>) {
    let n = w * h;
    let mut labels = vec![0usize; n];
    let mut comps: Vec<Vec<(usize, usize)>> = Vec::new();
    let mut stack = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if !mask[idx] || labels[idx] != 0 {
                continue;
            }
            let cid = comps.len() + 1;
            let mut pts = Vec::new();
            labels[idx] = cid;
            stack.push((x, y));
            while let Some((cx, cy)) = stack.pop() {
                pts.push((cx, cy));
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = cx as isize + dx;
                        let ny = cy as isize + dy;
                        if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                            let ni = ny as usize * w + nx as usize;
                            if mask[ni] && labels[ni] == 0 {
                                labels[ni] = cid;
                                stack.push((nx as usize, ny as usize));
                            }
                        }
                    }
                }
            }
            comps.push(pts);
        }
    }
    (labels, comps)
}

/// Filters candidate strokes keeping only side-by-side parallel hatching groups of size >= 3.
fn filter_parallel_clusters(cands: &[(HatchStroke, usize)]) -> Vec<(HatchStroke, usize)> {
    let m = cands.len();
    if m < 3 {
        return Vec::new();
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); m];
    for i in 0..m {
        let a = cands[i].0;
        let (ax, ay) = ((a.x0 + a.x1) * 0.5, (a.y0 + a.y1) * 0.5);
        let (adx, ady) = (a.x1 - a.x0, a.y1 - a.y0);
        let al = adx.hypot(ady);
        if al < 1e-3 {
            continue;
        }
        let (aux, auy) = (adx / al, ady / al);
        for j in (i + 1)..m {
            let b = cands[j].0;
            let (bx, by) = ((b.x0 + b.x1) * 0.5, (b.y0 + b.y1) * 0.5);
            let (bdx, bdy) = (b.x1 - b.x0, b.y1 - b.y0);
            let bl = bdx.hypot(bdy);
            if bl < 1e-3 {
                continue;
            }
            let (bux, buy) = (bdx / bl, bdy / bl);
            let cos_ang = (aux * bux + auy * buy).abs();
            if cos_ang < 0.82 {
                continue;
            }
            let dist = (bx - ax).hypot(by - ay);
            if dist > 11.5 {
                continue;
            }
            let perp = ((bx - ax) * (-auy) + (by - ay) * aux).abs();
            if perp >= 1.8 {
                adj[i].push(j);
                adj[j].push(i);
            }
        }
    }
    // Keep only connected parallel clusters containing at least 3 hatching strokes.
    let mut visited = vec![false; m];
    let mut kept = Vec::new();
    for start in 0..m {
        if visited[start] || adj[start].is_empty() {
            continue;
        }
        let mut cluster = Vec::new();
        let mut stack = vec![start];
        visited[start] = true;
        while let Some(u) = stack.pop() {
            cluster.push(u);
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    stack.push(v);
                }
            }
        }
        if cluster.len() >= 3 {
            for idx in cluster {
                kept.push(cands[idx]);
            }
        }
    }
    kept
}

/// Detects muddy gray/beige comic hatching on light flat fills, cleans the muddy background
/// in-place in `rgba` back to clean flat base color, and returns crisp tapered black vector strokes.
///
/// Safe on non-hatched images (coins, logos, flat UI icons): parallel-cluster size >= 3 yields
/// zero false positives and zero pixel edits when no hatching exists.
pub fn restore_comic_hatching_rgba(rgba: &mut [u8], w: u32, h: u32) -> HatchRestoreReport {
    let (wi, hi) = (w as usize, h as usize);
    let n = wi * hi;
    if wi < 12 || hi < 12 || rgba.len() != n * 4 {
        return HatchRestoreReport::default();
    }

    let mut luma = vec![0.0f32; n];
    let mut chroma = vec![0.0f32; n];
    let mut is_neutral = vec![false; n];
    let mut strong_color = vec![false; n];
    let mut dark_mask = vec![false; n];

    for i in 0..n {
        let p = i * 4;
        let (r, g, b) = (rgba[p] as f32, rgba[p + 1] as f32, rgba[p + 2] as f32);
        let l = luma_of(r, g, b);
        let mx = r.max(g).max(b);
        let mn = r.min(g).min(b);
        let ch = mx - mn;
        let sat = if mx > 1e-4 { ch / mx } else { 0.0 };
        luma[i] = l;
        chroma[i] = ch;
        is_neutral[i] = ch < 72.0 && sat < 0.36;
        strong_color[i] = ch > 75.0 && l < 205.0;
        dark_mask[i] = l < 80.0 && ch < 55.0;
    }

    // 1. Local bright background (radius-5 disk dilation removes thin dark strokes).
    let bg_offs = disk_offsets(5);
    let mut bg_luma = vec![0.0f32; n];
    let mut bg_rgb = vec![[0.0f32; 3]; n];
    let mut blackhat = vec![0.0f32; n];
    for y in 0..hi {
        for x in 0..wi {
            let mut max_l = 0.0f32;
            let mut max_rgb = [0.0f32; 3];
            for &(dx, dy) in &bg_offs {
                let nx = (x as isize + dx).clamp(0, (wi - 1) as isize) as usize;
                let ny = (y as isize + dy).clamp(0, (hi - 1) as isize) as usize;
                let ni = ny * wi + nx;
                let nl = luma[ni];
                if nl > max_l {
                    max_l = nl;
                    let p = ni * 4;
                    max_rgb = [rgba[p] as f32, rgba[p + 1] as f32, rgba[p + 2] as f32];
                }
            }
            let idx = y * wi + x;
            bg_luma[idx] = max_l;
            bg_rgb[idx] = max_rgb;
            blackhat[idx] = (max_l - luma[idx]).max(0.0);
        }
    }

    // Thick solid ink mask via 3x3 morphological open (erode then dilate).
    let mut eroded_dark = vec![false; n];
    for y in 1..(hi - 1) {
        for x in 1..(wi - 1) {
            let all = (y - 1..=y + 1).all(|ny| (x - 1..=x + 1).all(|nx| dark_mask[ny * wi + nx]));
            eroded_dark[y * wi + x] = all;
        }
    }
    let thick_ink = dilate_bool(&eroded_dark, wi, hi, 1);
    let thick_ink_pad = dilate_bool(&thick_ink, wi, hi, 1);
    let strong_color_pad = dilate_bool(&strong_color, wi, hi, 1);

    // 2. Structure Tensor on smoothed Black-Hat response.
    let bh_s = blur_separable(&blackhat, wi, hi, 0.65);
    let mut gx = vec![0.0f32; n];
    let mut gy = vec![0.0f32; n];
    let mut gxx = vec![0.0f32; n];
    let mut gxy = vec![0.0f32; n];
    let mut gyy = vec![0.0f32; n];
    for y in 1..(hi - 1) {
        for x in 1..(wi - 1) {
            let idx = y * wi + x;
            let dx = (bh_s[(y - 1) * wi + x + 1] + 2.0 * bh_s[y * wi + x + 1] + bh_s[(y + 1) * wi + x + 1])
                - (bh_s[(y - 1) * wi + x - 1] + 2.0 * bh_s[y * wi + x - 1] + bh_s[(y + 1) * wi + x - 1]);
            let dy = (bh_s[(y + 1) * wi + x - 1] + 2.0 * bh_s[(y + 1) * wi + x] + bh_s[(y + 1) * wi + x + 1])
                - (bh_s[(y - 1) * wi + x - 1] + 2.0 * bh_s[(y - 1) * wi + x] + bh_s[(y - 1) * wi + x + 1]);
            gx[idx] = dx;
            gy[idx] = dy;
            gxx[idx] = dx * dx;
            gxy[idx] = dx * dy;
            gyy[idx] = dy * dy;
        }
    }
    let jxx = blur_separable(&gxx, wi, hi, 3.0);
    let jxy = blur_separable(&gxy, wi, hi, 3.0);
    let jyy = blur_separable(&gyy, wi, hi, 3.0);

    // 3. Coherency + directional Hessian ridge NMS.
    let mut ridge_mask = vec![false; n];
    let mut hatch_zone = vec![false; n];
    for y in 1..(hi - 1) {
        for x in 1..(wi - 1) {
            let idx = y * wi + x;
            if !is_neutral[idx] || bg_luma[idx] <= 165.0 || strong_color_pad[idx] || thick_ink_pad[idx] {
                continue;
            }
            let tr = jxx[idx] + jyy[idx];
            let df = ((jxx[idx] - jyy[idx]).powi(2) + 4.0 * jxy[idx] * jxy[idx]).max(0.0).sqrt();
            let lam1 = 0.5 * (tr + df);
            let lam2 = 0.5 * (tr - df);
            let coh = (lam1 - lam2) / (lam1 + lam2 + 1e-4);
            if coh <= 0.38 || blackhat[idx] <= 14.0 {
                continue;
            }
            hatch_zone[idx] = true;
            if blackhat[idx] <= 18.0 {
                continue;
            }
            let ang = 0.5 * (2.0 * jxy[idx]).atan2(jxx[idx] - jyy[idx]);
            let (nx, ny) = (ang.cos(), ang.sin());
            let bp = sample_bilinear(&bh_s, wi, hi, x as f32 + nx, y as f32 + ny);
            let bm = sample_bilinear(&bh_s, wi, hi, x as f32 - nx, y as f32 - ny);
            if bh_s[idx] < bp - 1.2 || bh_s[idx] < bm - 1.2 {
                continue;
            }
            // Fast 2nd directional derivative along normal using central differences of bh_s.
            let d2n = bp - 2.0 * bh_s[idx] + bm;
            if -d2n > 2.2 {
                ridge_mask[idx] = true;
            }
        }
    }

    // 4. Connected components + closed-form 2x2 PCA stroke fitting.
    let (_labels, comps) = connected_components(&ridge_mask, wi, hi);
    let mut candidates: Vec<(HatchStroke, usize)> = Vec::new();
    for (ci, pts) in comps.iter().enumerate() {
        if pts.len() < 3 {
            continue;
        }
        let m = pts.len() as f32;
        let (mut mx, mut my) = (0.0f32, 0.0f32);
        for &(x, y) in pts {
            mx += x as f32;
            my += y as f32;
        }
        mx /= m;
        my /= m;
        let (mut cxx, mut cxy, mut cyy) = (0.0f32, 0.0f32, 0.0f32);
        let mut bh_sum = 0.0f32;
        for &(x, y) in pts {
            let dx = x as f32 - mx;
            let dy = y as f32 - my;
            cxx += dx * dx;
            cxy += dx * dy;
            cyy += dy * dy;
            bh_sum += blackhat[y * wi + x];
        }
        let tr = cxx + cyy;
        let df = ((cxx - cyy).powi(2) + 4.0 * cxy * cxy).max(0.0).sqrt();
        let l_maj = (0.5 * (tr + df)).max(0.0);
        let l_min = (0.5 * (tr - df)).max(0.0);
        if l_maj.sqrt() < 1.2 * l_min.sqrt() {
            continue;
        }
        let ang = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
        let (ax, ay) = (ang.cos(), ang.sin());
        let (mut t_min, mut t_max) = (f32::MAX, f32::MIN);
        for &(x, y) in pts {
            let t = (x as f32 - mx) * ax + (y as f32 - my) * ay;
            t_min = t_min.min(t);
            t_max = t_max.max(t);
        }
        if t_max - t_min < 3.0 {
            continue;
        }
        let mean_bh = bh_sum / m;
        let sw = (0.95 + (mean_bh - 20.0) / 105.0).clamp(1.0, 1.9);
        candidates.push((
            HatchStroke {
                x0: mx + ax * (t_min - 0.5),
                y0: my + ay * (t_min - 0.5),
                x1: mx + ax * (t_max + 0.5),
                y1: my + ay * (t_max + 0.5),
                width: sw,
            },
            ci,
        ));
    }

    let n_cands = candidates.len();
    let verified = filter_parallel_clusters(&candidates);
    if verified.is_empty() {
        return HatchRestoreReport {
            candidates: n_cands,
            strokes: Vec::new(),
            restored_bg_pixels: 0,
        };
    }

    // 5. Restore muddy neutral background beneath verified hatching clusters cleanly to flat base.
    let mut verified_px = vec![false; n];
    for &(_, ci) in &verified {
        for &(x, y) in &comps[ci] {
            verified_px[y * wi + x] = true;
        }
    }
    let clean_pad = dilate_bool(&verified_px, wi, hi, 4);
    let mut restored_bg_pixels = 0usize;
    for i in 0..n {
        if (clean_pad[i] || hatch_zone[i]) && is_neutral[i] && bg_luma[i] > 165.0 && !strong_color_pad[i] && !thick_ink[i] {
            let brgb = bg_rgb[i];
            let bl = luma_of(brgb[0], brgb[1], brgb[2]);
            let bch = brgb[0].max(brgb[1]).max(brgb[2]) - brgb[0].min(brgb[1]).min(brgb[2]);
            let (rr, rg, rb) = if bl >= 220.0 && bch <= 30.0 {
                (255u8, 255u8, 255u8)
            } else {
                (brgb[0].round() as u8, brgb[1].round() as u8, brgb[2].round() as u8)
            };
            let p = i * 4;
            rgba[p] = rr;
            rgba[p + 1] = rg;
            rgba[p + 2] = rb;
            restored_bg_pixels += 1;
        }
    }

    HatchRestoreReport {
        candidates: n_cands,
        strokes: verified.into_iter().map(|(s, _)| s).collect(),
        restored_bg_pixels,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restores_parallel_gray_hatching_and_cleans_white_base() {
        let (w, h) = (64usize, 64usize);
        let mut rgba = vec![255u8; w * h * 4];
        // Draw 5 parallel blurred gray diagonal hatching lines across the center.
        for k in 0..5 {
            let off = (k as i32 - 2) * 5;
            for y in 18..46 {
                let x_center = 32 + off + ((y as i32 - 32) / 2);
                for dx in -1..=1 {
                    let x = (x_center + dx).clamp(0, (w - 1) as i32) as usize;
                    let p = (y * w + x) * 4;
                    let v = if dx == 0 { 115u8 } else { 195u8 };
                    rgba[p] = v;
                    rgba[p + 1] = v.saturating_sub(4);
                    rgba[p + 2] = v.saturating_sub(10);
                }
            }
        }
        let rep = restore_comic_hatching_rgba(&mut rgba, w as u32, h as u32);
        assert!(rep.strokes.len() >= 3, "expected parallel hatching detected, got {:?}", rep.strokes.len());
        assert!(rep.restored_bg_pixels > 50);
        assert!(rep.strokes[0].to_tapered_svg_path().contains("fill=\"#111111\""));
        // Verify muddy halo around hatching center was restored to pure white.
        let center_p = (32 * w + 32) * 4;
        assert_eq!(&rgba[center_p..center_p + 3], &[255, 255, 255]);
    }

    #[test]
    fn leaves_solid_flat_colored_shapes_untouched() {
        let (w, h) = (64usize, 64usize);
        let mut rgba = vec![255u8; w * h * 4];
        // Saturated red disc (like a mushroom spot).
        for y in 0..h {
            for x in 0..w {
                let d = ((x as f32 - 32.0).powi(2) + (y as f32 - 32.0).powi(2)).sqrt();
                if d <= 16.0 {
                    let p = (y * w + x) * 4;
                    rgba[p] = 210;
                    rgba[p + 1] = 52;
                    rgba[p + 2] = 75;
                }
            }
        }
        let before = rgba.clone();
        let rep = restore_comic_hatching_rgba(&mut rgba, w as u32, h as u32);
        assert!(rep.strokes.is_empty());
        assert_eq!(rgba, before);
    }
}
