//! Shared deterministic synthetic shape generator for `shape_dataset` and `shape_bench`.

#![allow(dead_code)]

use std::f64::consts::{PI, TAU};

use geom::{Affine, ParamCurve, PathData, Point, Rect, SubPath, shapes as gshapes};
use trace::shape_ai_dev::{CLASS_ELLIPSE, CLASS_FREE, CLASS_POLYGON, CLASS_RECT, CLASS_ROUNDED_RECT};
use trace::{Mode, Raster, TraceParams, TracedShape, trace};

pub const DEG_BLUR: u8 = 1;
pub const DEG_DOWNSCALE: u8 = 2;
pub const DEG_JPEG: u8 = 4;
pub const DEG_NOISE: u8 = 8;

/// Simple deterministic SplitMix64 RNG (no external crate needed).
#[derive(Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64, stream: u64) -> Self {
        let mut r = Self(seed ^ stream.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let _ = r.next_u64();
        let _ = r.next_u64();
        r
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    pub fn range_f64(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.f64()
    }

    pub fn range_u32(&mut self, lo: u32, hi_incl: u32) -> u32 {
        let span = (hi_incl - lo + 1) as u64;
        lo + (self.next_u64() % span) as u32
    }

    pub fn range_usize(&mut self, lo: usize, hi_incl: usize) -> usize {
        let span = (hi_incl - lo + 1) as u64;
        lo + (self.next_u64() % span) as usize
    }

    pub fn bool_p(&mut self, p: f64) -> bool {
        self.f64() < p
    }
}

#[derive(Clone, Debug)]
pub enum GtKind {
    Ellipse { rx: f64, ry: f64, rot_deg: f64 },
    Rect { w: f64, h: f64, rot_deg: f64 },
    RoundedRect { w: f64, h: f64, radius: f64, rot_deg: f64 },
    Polygon { radius: f64, sides: u32, rot_deg: f64 },
    Free { subtype: &'static str, pts_norm: Vec<Point> },
}

#[derive(Clone, Debug)]
pub struct Sample {
    pub id: u64,
    pub label: u8,
    pub img_w: u32,
    pub img_h: u32,
    pub cx: f64,
    pub cy: f64,
    pub size: f64,
    pub deg_flags: u8,
    pub fg: [u8; 3],
    pub bg: [u8; 3],
    pub gt: GtKind,
    pub traced_sp: SubPath,
    pub hard: bool,
}

impl Sample {
    pub fn gt_sides(&self) -> u32 {
        match self.gt {
            GtKind::Polygon { sides, .. } => sides,
            _ => 0,
        }
    }

    pub fn gt_subtype(&self) -> &'static str {
        match &self.gt {
            GtKind::Ellipse { rx, ry, .. } if (rx - ry).abs() < 1e-6 => "circle",
            GtKind::Ellipse { .. } => "ellipse",
            GtKind::Rect { .. } => "rect",
            GtKind::RoundedRect { .. } => "rounded_rect",
            GtKind::Polygon { .. } => "polygon",
            GtKind::Free { subtype, .. } => subtype,
        }
    }

    pub fn gt_points(&self, n: usize) -> Vec<Point> {
        let c = Point::new(self.cx, self.cy);
        match &self.gt {
            GtKind::Ellipse { rx, ry, rot_deg } => {
                let p = gshapes::ellipse(Rect::from_center_size(c, (2.0 * rx, 2.0 * ry)))
                    .transformed(Affine::rotate_about(rot_deg.to_radians(), c));
                sample_path_uniform(&p, n)
            }
            GtKind::Rect { w, h, rot_deg } => {
                let p = gshapes::rectangle(Rect::from_center_size(c, (*w, *h)))
                    .transformed(Affine::rotate_about(rot_deg.to_radians(), c));
                sample_path_uniform(&p, n)
            }
            GtKind::RoundedRect { w, h, radius, rot_deg } => {
                let p = gshapes::rounded_rectangle(Rect::from_center_size(c, (*w, *h)), *radius)
                    .transformed(Affine::rotate_about(rot_deg.to_radians(), c));
                sample_path_uniform(&p, n)
            }
            GtKind::Polygon { radius, sides, rot_deg } => {
                let p = gshapes::polygon(c, *radius, *sides, *rot_deg);
                sample_path_uniform(&p, n)
            }
            GtKind::Free { pts_norm, .. } => {
                let sp = SubPath::polyline(pts_norm, true);
                let p = PathData::new(vec![sp]);
                sample_path_uniform(&p, n)
            }
        }
    }
}

pub fn shape_class(s: &TracedShape) -> u8 {
    match *s {
        TracedShape::Ellipse { .. } => CLASS_ELLIPSE,
        TracedShape::Rectangle { radius, .. } if radius <= 0.0 => CLASS_RECT,
        TracedShape::Rectangle { .. } => CLASS_ROUNDED_RECT,
        TracedShape::Polygon { .. } => CLASS_POLYGON,
    }
}

pub fn shape_sides(s: &TracedShape) -> u32 {
    match *s {
        TracedShape::Polygon { sides, .. } => sides,
        _ => 0,
    }
}

fn luma(c: [u8; 3]) -> f64 {
    0.299 * c[0] as f64 + 0.587 * c[1] as f64 + 0.114 * c[2] as f64
}

fn random_colors(rng: &mut Rng) -> ([u8; 3], [u8; 3]) {
    let bg = [
        rng.range_u32(0, 255) as u8,
        rng.range_u32(0, 255) as u8,
        rng.range_u32(0, 255) as u8,
    ];
    let bg_l = luma(bg);
    for _ in 0..64 {
        let fg = [
            rng.range_u32(0, 255) as u8,
            rng.range_u32(0, 255) as u8,
            rng.range_u32(0, 255) as u8,
        ];
        if (luma(fg) - bg_l).abs() >= 60.0 {
            return (bg, fg);
        }
    }
    let fg = if bg_l > 127.0 { [20, 20, 20] } else { [235, 235, 235] };
    (bg, fg)
}

pub fn sample_path_uniform(path: &PathData, total: usize) -> Vec<Point> {
    let Some(sp) = path.subpaths.first() else {
        return Vec::new();
    };
    let seg_count = sp.segment_count();
    if seg_count == 0 {
        return Vec::new();
    }
    let mut dense = Vec::with_capacity(total.max(seg_count * 16));
    let per_seg = (total / seg_count).max(8);
    for i in 0..seg_count {
        let seg = sp.segment(i);
        for k in 0..per_seg {
            dense.push(seg.eval(k as f64 / per_seg as f64));
        }
    }
    dense
}

fn rotate_pts(pts: &mut [Point], cx: f64, cy: f64, deg: f64) {
    let (s, c) = deg.to_radians().sin_cos();
    for p in pts {
        let dx = p.x - cx;
        let dy = p.y - cy;
        p.x = cx + dx * c - dy * s;
        p.y = cy + dx * s + dy * c;
    }
}

fn make_free_shape(rng: &mut Rng, cx: f64, cy: f64, target_size: f64) -> (&'static str, Vec<Point>) {
    let kind = rng.range_u32(0, 8);
    let r = target_size * 0.5;
    let rot = rng.range_f64(0.0, 360.0);
    let mut pts = Vec::new();
    let subtype: &'static str;

    match kind {
        // Star
        0 => {
            subtype = "star";
            let n = rng.range_u32(5, 8) as usize;
            let inner = rng.range_f64(0.35, 0.62) * r;
            for i in 0..(n * 2) {
                let rad = if i % 2 == 0 { r } else { inner };
                let a = TAU * i as f64 / (n * 2) as f64;
                pts.push(Point::new(cx + rad * a.cos(), cy + rad * a.sin()));
            }
            rotate_pts(&mut pts, cx, cy, rot);
        }
        // L / T / plus shapes
        1 => {
            let sub = rng.range_u32(0, 2);
            let t = rng.range_f64(0.28, 0.45) * target_size;
            let h = r;
            match sub {
                0 => {
                    subtype = "l_shape";
                    pts = vec![
                        Point::new(cx - h, cy - h),
                        Point::new(cx - h + t, cy - h),
                        Point::new(cx - h + t, cy + h - t),
                        Point::new(cx + h, cy + h - t),
                        Point::new(cx + h, cy + h),
                        Point::new(cx - h, cy + h),
                    ];
                }
                1 => {
                    subtype = "t_shape";
                    let hw = t * 0.5;
                    pts = vec![
                        Point::new(cx - h, cy - h),
                        Point::new(cx + h, cy - h),
                        Point::new(cx + h, cy - h + t),
                        Point::new(cx + hw, cy - h + t),
                        Point::new(cx + hw, cy + h),
                        Point::new(cx - hw, cy + h),
                        Point::new(cx - hw, cy - h + t),
                        Point::new(cx - h, cy - h + t),
                    ];
                }
                _ => {
                    subtype = "plus";
                    let hw = t * 0.5;
                    pts = vec![
                        Point::new(cx - hw, cy - h),
                        Point::new(cx + hw, cy - h),
                        Point::new(cx + hw, cy - hw),
                        Point::new(cx + h, cy - hw),
                        Point::new(cx + h, cy + hw),
                        Point::new(cx + hw, cy + hw),
                        Point::new(cx + hw, cy + h),
                        Point::new(cx - hw, cy + h),
                        Point::new(cx - hw, cy + hw),
                        Point::new(cx - h, cy + hw),
                        Point::new(cx - h, cy - hw),
                        Point::new(cx - hw, cy - hw),
                    ];
                }
            }
            if rng.bool_p(0.5) {
                rotate_pts(&mut pts, cx, cy, rng.range_f64(-35.0, 35.0));
            }
        }
        // Random Fourier blob (3-6 harmonics, 5-25% amplitude)
        2 => {
            subtype = "fourier_blob";
            let h_count = rng.range_usize(3, 6);
            let mut amps = Vec::with_capacity(h_count);
            let mut phases = Vec::with_capacity(h_count);
            for k in 0..h_count {
                let freq = (k + 2) as u32;
                amps.push((freq, rng.range_f64(0.05, 0.25) / (1.0 + 0.35 * k as f64)));
                phases.push(rng.range_f64(0.0, TAU));
            }
            let n = 128;
            let mut max_r = 0.0f64;
            let mut raw = Vec::with_capacity(n);
            for i in 0..n {
                let a = TAU * i as f64 / n as f64;
                let mut rr = 1.0;
                for (j, &(freq, amp)) in amps.iter().enumerate() {
                    rr += amp * (freq as f64 * a + phases[j]).sin();
                }
                rr = rr.max(0.25);
                max_r = max_r.max(rr);
                raw.push((a, rr));
            }
            for (a, rr) in raw {
                let rad = rr / max_r * r;
                pts.push(Point::new(cx + rad * a.cos(), cy + rad * a.sin()));
            }
        }
        // Hard negative: egg (ellipse with 6-15% one-sided bulge)
        3 => {
            subtype = "egg";
            let aspect = rng.range_f64(1.05, 1.45);
            let rx = r / aspect;
            let ry = r;
            let k = rng.range_f64(0.06, 0.15) * if rng.bool_p(0.5) { 1.0 } else { -1.0 };
            let n = 128;
            for i in 0..n {
                let a = TAU * i as f64 / n as f64;
                let sy = a.sin();
                let scale_x = 1.0 + k * sy;
                pts.push(Point::new(cx + rx * scale_x * a.cos(), cy + ry * sy));
            }
            rotate_pts(&mut pts, cx, cy, rot);
        }
        // Hard negative: superellipse with exponent 3-5
        4 => {
            subtype = "superellipse";
            let p = rng.range_f64(3.0, 5.0);
            let inv_p = 2.0 / p;
            let rx = r;
            let ry = r * rng.range_f64(0.55, 1.0);
            let n = 128;
            for i in 0..n {
                let a = TAU * i as f64 / n as f64;
                let ca = a.cos();
                let sa = a.sin();
                let x = ca.abs().powf(inv_p).copysign(ca) * rx;
                let y = sa.abs().powf(inv_p).copysign(sa) * ry;
                pts.push(Point::new(cx + x, cy + y));
            }
            rotate_pts(&mut pts, cx, cy, if rng.bool_p(0.5) { 0.0 } else { rot });
        }
        // Hard negative: ellipse with a bump or notch
        5 => {
            subtype = "bump_ellipse";
            let rx = r;
            let ry = r * rng.range_f64(0.65, 1.0);
            let amp = rng.range_f64(0.08, 0.22) * if rng.bool_p(0.5) { 1.0 } else { -1.0 };
            let center_a = rng.range_f64(0.0, TAU);
            let width = rng.range_f64(0.18, 0.38);
            let n = 128;
            for i in 0..n {
                let a = TAU * i as f64 / n as f64;
                let mut da = (a - center_a).rem_euclid(TAU);
                if da > PI {
                    da -= TAU;
                }
                let bump = 1.0 + amp * (-(da * da) / (2.0 * width * width)).exp();
                pts.push(Point::new(cx + rx * bump * a.cos(), cy + ry * bump * a.sin()));
            }
            rotate_pts(&mut pts, cx, cy, rot);
        }
        // Hard negative: 9..=16-gon
        6 => {
            subtype = "high_gon";
            let sides = rng.range_u32(9, 16) as usize;
            for i in 0..sides {
                let a = TAU * i as f64 / sides as f64;
                pts.push(Point::new(cx + r * a.cos(), cy + r * a.sin()));
            }
            rotate_pts(&mut pts, cx, cy, rot);
        }
        // Hard negative: rectangle with one chamfered corner
        7 => {
            subtype = "chamfer_rect";
            let hw = r;
            let hh = r * rng.range_f64(0.55, 1.0);
            let ch = rng.range_f64(0.16, 0.38) * (2.0 * hh.min(hw));
            pts = vec![
                Point::new(cx - hw, cy - hh),
                Point::new(cx + hw - ch, cy - hh),
                Point::new(cx + hw, cy - hh + ch),
                Point::new(cx + hw, cy + hh),
                Point::new(cx - hw, cy + hh),
            ];
            if rng.bool_p(0.4) {
                rotate_pts(&mut pts, cx, cy, rng.range_f64(-35.0, 35.0));
            }
        }
        // Hard negative: semicircle
        _ => {
            subtype = "semicircle";
            let n = 64;
            for i in 0..=n {
                let a = PI * i as f64 / n as f64;
                pts.push(Point::new(cx + r * a.cos(), cy + r * 0.5 - r * a.sin()));
            }
            rotate_pts(&mut pts, cx, cy, rot);
        }
    }
    (subtype, pts)
}

fn poly_bbox(pts: &[Point]) -> (f64, f64, f64, f64) {
    pts.iter().fold(
        (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY),
        |a, p| (a.0.min(p.x), a.1.max(p.x), a.2.min(p.y), a.3.max(p.y)),
    )
}

fn point_in_poly(x: f64, y: f64, pts: &[Point]) -> bool {
    let mut inside = false;
    let n = pts.len();
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = (pts[i].x, pts[i].y);
        let (xj, yj) = (pts[j].x, pts[j].y);
        if (yi > y) != (yj > y) {
            let x_int = (xj - xi) * (y - yi) / (yj - yi) + xi;
            if x < x_int {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

fn render_poly_ss4(w: u32, h: u32, pts: &[Point], bg: [u8; 3], fg: [u8; 3]) -> Raster {
    let (bx0, bx1, by0, by1) = poly_bbox(pts);
    let x0 = (bx0.floor() as i32 - 2).clamp(0, w as i32);
    let x1 = (bx1.ceil() as i32 + 2).clamp(0, w as i32);
    let y0 = (by0.floor() as i32 - 2).clamp(0, h as i32);
    let y1 = (by1.ceil() as i32 + 2).clamp(0, h as i32);

    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for p in rgba.chunks_exact_mut(4) {
        p[0] = bg[0];
        p[1] = bg[1];
        p[2] = bg[2];
        p[3] = 255;
    }

    for y in y0..y1 {
        for x in x0..x1 {
            let mut hits = 0u32;
            for sy in 0..4 {
                let py = y as f64 + (sy as f64 + 0.5) * 0.25;
                for sx in 0..4 {
                    let px = x as f64 + (sx as f64 + 0.5) * 0.25;
                    if point_in_poly(px, py, pts) {
                        hits += 1;
                    }
                }
            }
            if hits > 0 {
                let cov = hits as f64 / 16.0;
                let inv = 1.0 - cov;
                let idx = ((y as u32 * w + x as u32) * 4) as usize;
                rgba[idx] = (bg[0] as f64 * inv + fg[0] as f64 * cov).round() as u8;
                rgba[idx + 1] = (bg[1] as f64 * inv + fg[1] as f64 * cov).round() as u8;
                rgba[idx + 2] = (bg[2] as f64 * inv + fg[2] as f64 * cov).round() as u8;
                rgba[idx + 3] = 255;
            }
        }
    }
    Raster::new(w, h, rgba).expect("raster")
}

fn gaussian_blur(img: &Raster, sigma: f64) -> Raster {
    let radius = (sigma * 2.5).ceil() as i32;
    if radius <= 0 {
        return img.clone();
    }
    let mut k = Vec::with_capacity((2 * radius + 1) as usize);
    let mut sum = 0.0;
    for i in -radius..=radius {
        let v = (-(i * i) as f64 / (2.0 * sigma * sigma)).exp();
        k.push(v);
        sum += v;
    }
    for v in &mut k {
        *v /= sum;
    }
    let (w, h) = (img.width as usize, img.height as usize);
    let mut tmp = vec![0.0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0f64; 3];
            for (ki, &kv) in k.iter().enumerate() {
                let xx = (x as i32 + ki as i32 - radius).clamp(0, w as i32 - 1) as usize;
                let idx = (y * w + xx) * 4;
                acc[0] += img.rgba[idx] as f64 * kv;
                acc[1] += img.rgba[idx + 1] as f64 * kv;
                acc[idx_c(2)] += img.rgba[idx + 2] as f64 * kv;
            }
            let out = (y * w + x) * 3;
            tmp[out] = acc[0] as f32;
            tmp[out + 1] = acc[1] as f32;
            tmp[out + 2] = acc[2] as f32;
        }
    }
    let mut rgba = vec![255u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0f64; 3];
            for (ki, &kv) in k.iter().enumerate() {
                let yy = (y as i32 + ki as i32 - radius).clamp(0, h as i32 - 1) as usize;
                let idx = (yy * w + x) * 3;
                acc[0] += tmp[idx] as f64 * kv;
                acc[1] += tmp[idx + 1] as f64 * kv;
                acc[2] += tmp[idx + 2] as f64 * kv;
            }
            let out = (y * w + x) * 4;
            rgba[out] = acc[0].round().clamp(0.0, 255.0) as u8;
            rgba[out + 1] = acc[1].round().clamp(0.0, 255.0) as u8;
            rgba[out + 2] = acc[2].round().clamp(0.0, 255.0) as u8;
            rgba[out + 3] = 255;
        }
    }
    Raster::new(img.width, img.height, rgba).expect("blur raster")
}

#[inline]
fn idx_c(i: usize) -> usize {
    i
}

fn bilinear_resize(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut dst = vec![255u8; dw * dh * 4];
    for y in 0..dh {
        let sy = ((y as f64 + 0.5) * sh as f64 / dh as f64 - 0.5).clamp(0.0, (sh - 1) as f64);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = sy - y0 as f64;
        for x in 0..dw {
            let sx = ((x as f64 + 0.5) * sw as f64 / dw as f64 - 0.5).clamp(0.0, (sw - 1) as f64);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let fx = sx - x0 as f64;
            let out = (y * dw + x) * 4;
            for c in 0..3 {
                let p00 = src[(y0 * sw + x0) * 4 + c] as f64;
                let p10 = src[(y0 * sw + x1) * 4 + c] as f64;
                let p01 = src[(y1 * sw + x0) * 4 + c] as f64;
                let p11 = src[(y1 * sw + x1) * 4 + c] as f64;
                let top = p00 * (1.0 - fx) + p10 * fx;
                let bot = p01 * (1.0 - fx) + p11 * fx;
                dst[out + c] = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
            }
            dst[out + 3] = 255;
        }
    }
    dst
}

fn downscale_upscale(img: &Raster, factor: f64) -> Raster {
    let (w, h) = (img.width as usize, img.height as usize);
    let sw = ((w as f64 * factor).round() as usize).max(16).min(w);
    let sh = ((h as f64 * factor).round() as usize).max(16).min(h);
    let small = bilinear_resize(&img.rgba, w, h, sw, sh);
    let back = bilinear_resize(&small, sw, sh, w, h);
    Raster::new(img.width, img.height, back).expect("down-up raster")
}

fn through_jpeg(img: &Raster, quality: u8) -> Raster {
    let mut rgb = Vec::with_capacity((img.width * img.height * 3) as usize);
    for px in img.rgba.chunks_exact(4) {
        rgb.extend_from_slice(&px[..3]);
    }
    let mut bytes = Vec::new();
    let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, quality);
    enc.encode(&rgb, img.width, img.height, image::ExtendedColorType::Rgb8).expect("encode jpeg");
    let decoded = image::load_from_memory_with_format(&bytes, image::ImageFormat::Jpeg)
        .expect("decode jpeg")
        .to_rgba8();
    Raster::new(decoded.width(), decoded.height(), decoded.into_raw()).expect("jpeg raster")
}

fn add_noise(img: &Raster, amp: i32, rng: &mut Rng) -> Raster {
    if amp <= 0 {
        return img.clone();
    }
    let mut rgba = img.rgba.clone();
    let span = (2 * amp + 1) as u64;
    for px in rgba.chunks_exact_mut(4) {
        for c in 0..3 {
            let delta = (rng.next_u64() % span) as i32 - amp;
            px[c] = (px[c] as i32 + delta).clamp(0, 255) as u8;
        }
    }
    Raster::new(img.width, img.height, rgba).expect("noise raster")
}

fn poly_abs_area(sp: &SubPath) -> f64 {
    let seg_count = sp.segment_count();
    if seg_count == 0 {
        return 0.0;
    }
    let mut pts = Vec::with_capacity(seg_count * 8);
    for i in 0..seg_count {
        let seg = sp.segment(i);
        for k in 0..8 {
            pts.push(seg.eval(k as f64 / 8.0));
        }
    }
    let n = pts.len();
    let mut area2 = 0.0;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        area2 += a.x * b.y - b.x * a.y;
    }
    area2.abs() * 0.5
}

fn color_dist2(a: [u8; 3], b: [u8; 3]) -> i32 {
    let dr = a[0] as i32 - b[0] as i32;
    let dg = a[1] as i32 - b[1] as i32;
    let db = a[2] as i32 - b[2] as i32;
    dr * dr + dg * dg + db * db
}

pub fn generate_sample(seed: u64, id: u64) -> Option<Sample> {
    let mut rng = Rng::new(seed, id);
    let img_w = rng.range_u32(64, 224);
    let img_h = rng.range_u32(64, 224);
    let (bg, fg) = random_colors(&mut rng);

    let min_dim = img_w.min(img_h) as f64;
    let target_size = rng.range_f64(0.18, 0.88) * min_dim;
    let max_margin_x = ((img_w as f64 - target_size) * 0.5 - 3.0).max(0.0);
    let max_margin_y = ((img_h as f64 - target_size) * 0.5 - 3.0).max(0.0);
    let cx = img_w as f64 * 0.5 + rng.range_f64(-max_margin_x, max_margin_x) * 0.5;
    let cy = img_h as f64 * 0.5 + rng.range_f64(-max_margin_y, max_margin_y) * 0.5;
    let c = Point::new(cx, cy);

    // Class balance: 35% Free, remaining 65% split equally across 4 primitive classes.
    let u = rng.f64();
    let (label, gt) = if u < 0.35 {
        let (subtype, pts_norm) = make_free_shape(&mut rng, cx, cy, target_size);
        (CLASS_FREE, GtKind::Free { subtype, pts_norm })
    } else if u < 0.5125 {
        let is_circle = rng.bool_p(0.30);
        let r = target_size * 0.5;
        let (rx, ry, rot_deg) = if is_circle {
            (r, r, 0.0)
        } else {
            let aspect = rng.range_f64(1.15, 2.1);
            let rot = rng.range_f64(0.0, 180.0);
            (r, r / aspect, rot)
        };
        (CLASS_ELLIPSE, GtKind::Ellipse { rx, ry, rot_deg })
    } else if u < 0.675 {
        let aspect = rng.range_f64(1.0, 2.2);
        let w = target_size;
        let h = target_size / aspect;
        let rot_deg = if rng.bool_p(0.60) { 0.0 } else { rng.range_f64(-45.0, 45.0) };
        (CLASS_RECT, GtKind::Rect { w, h, rot_deg })
    } else if u < 0.8375 {
        let aspect = rng.range_f64(1.0, 2.2);
        let w = target_size;
        let h = target_size / aspect;
        let radius = rng.range_f64(0.08, 0.40) * w.min(h);
        let rot_deg = if rng.bool_p(0.60) { 0.0 } else { rng.range_f64(-45.0, 45.0) };
        (CLASS_ROUNDED_RECT, GtKind::RoundedRect { w, h, radius, rot_deg })
    } else {
        let sides = rng.range_u32(3, 8);
        let radius = target_size * 0.5;
        let rot_deg = rng.range_f64(0.0, 360.0);
        (CLASS_POLYGON, GtKind::Polygon { radius, sides, rot_deg })
    };

    // Build dense GT polygon for 4×4 supersampled rasterisation.
    let gt_poly = match &gt {
        GtKind::Ellipse { rx, ry, rot_deg } => {
            let p = gshapes::ellipse(Rect::from_center_size(c, (2.0 * rx, 2.0 * ry)))
                .transformed(Affine::rotate_about(rot_deg.to_radians(), c));
            sample_path_uniform(&p, 256)
        }
        GtKind::Rect { w, h, rot_deg } => {
            let p = gshapes::rectangle(Rect::from_center_size(c, (*w, *h)))
                .transformed(Affine::rotate_about(rot_deg.to_radians(), c));
            sample_path_uniform(&p, 64)
        }
        GtKind::RoundedRect { w, h, radius, rot_deg } => {
            let p = gshapes::rounded_rectangle(Rect::from_center_size(c, (*w, *h)), *radius)
                .transformed(Affine::rotate_about(rot_deg.to_radians(), c));
            sample_path_uniform(&p, 192)
        }
        GtKind::Polygon { radius, sides, rot_deg } => {
            let p = gshapes::polygon(c, *radius, *sides, *rot_deg);
            sample_path_uniform(&p, (*sides as usize) * 8)
        }
        GtKind::Free { pts_norm, .. } => pts_norm.clone(),
    };

    let (bx0, bx1, by0, by1) = poly_bbox(&gt_poly);
    let size = (bx1 - bx0).max(by1 - by0);
    if size < 8.0 || bx0 < 1.0 || by0 < 1.0 || bx1 > (img_w - 1) as f64 || by1 > (img_h - 1) as f64 {
        return None;
    }

    let mut img = render_poly_ss4(img_w, img_h, &gt_poly, bg, fg);

    // Apply degradations: 20% clean, 80% 1..=3 random degradations.
    let mut deg_flags = 0u8;
    if !rng.bool_p(0.20) {
        let count = rng.range_usize(1, 3);
        let mut choices = [DEG_BLUR, DEG_DOWNSCALE, DEG_JPEG, DEG_NOISE];
        for i in (1..choices.len()).rev() {
            let j = rng.range_usize(0, i);
            choices.swap(i, j);
        }
        for &d in &choices[..count] {
            deg_flags |= d;
            match d {
                DEG_BLUR => {
                    let sigma = rng.range_f64(0.5, 1.5);
                    img = gaussian_blur(&img, sigma);
                }
                DEG_DOWNSCALE => {
                    let f = rng.range_f64(0.35, 0.70);
                    img = downscale_upscale(&img, f);
                }
                DEG_JPEG => {
                    let q = rng.range_u32(25, 90) as u8;
                    img = through_jpeg(&img, q);
                }
                DEG_NOISE => {
                    let amp = rng.range_u32(2, 12) as i32;
                    img = add_noise(&img, amp, &mut rng);
                }
                _ => {}
            }
        }
    }

    let params = TraceParams {
        mode: Mode::Color,
        colors: 2,
        shapes: false,
        noise: 10,
        ..TraceParams::default()
    };
    let result = trace(&img, &params);

    // Pick traced path nearest to foreground colour, then its largest closed subpath.
    let best_path = result
        .paths
        .iter()
        .min_by_key(|p| color_dist2(p.color, fg))?;
    if color_dist2(best_path.color, fg) > 90 * 90 {
        return None;
    }

    let traced_sp = best_path
        .path
        .subpaths
        .iter()
        .filter(|sp| sp.closed && sp.anchors.len() >= 2)
        .max_by(|a, b| poly_abs_area(a).total_cmp(&poly_abs_area(b)))?
        .clone();

    let hard = (deg_flags & (DEG_BLUR | DEG_DOWNSCALE | DEG_JPEG)) == 0;

    Some(Sample {
        id,
        label,
        img_w,
        img_h,
        cx,
        cy,
        size,
        deg_flags,
        fg,
        bg,
        gt,
        traced_sp,
        hard,
    })
}
