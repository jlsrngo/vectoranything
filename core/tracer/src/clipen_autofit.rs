//! Pure-Rust Pixel Auto-Fit geometry + color optimizer for `Clipen-Pipe`.
//!
//! Bridges semantic VLM blueprints (which may drift by ±5–15 px or snap hex colors)
//! to exact raster pixels:
//! 1. `autofit_clipen_geometry`: computes an edge distance transform + RGB field
//!    from `src_rgba` and optimizes `circle`, `ellipse`, `rect_center`, `polyline`,
//!    and `curve_through` parameters via multi-scale coordinate descent so clean
//!    Clipen primitives lock directly onto true raster boundaries without breaking
//!    `clipen --strict`.
//! 2. `autofit_clipen_colors`: samples real median interior RGB colors directly from
//!    the source artboard and rewrites `fill("#xxxxxx")` values inside strict-GBNF scripts.

use std::path::Path;

/// Runs geometric auto-fit followed by interior color auto-fit on a `Clipen-Pipe` script.
pub fn autofit_clipen_script(
    code: &str,
    src_rgba: &[u8],
    width: u32,
    height: u32,
    artboard_w: f64,
    artboard_h: f64,
) -> String {
    let geo = autofit_clipen_geometry(code, src_rgba, width, height, artboard_w, artboard_h);
    autofit_clipen_colors_rect(&geo, src_rgba, width, height, artboard_w, artboard_h)
}

/// Refines geometric parameters (`circle`, `ellipse`, `rect_center`, closed `polyline` /
/// `curve_through`) in a `Clipen-Pipe` script so shapes snap accurately onto the true
/// raster boundaries in `src_rgba` while preserving pure parametric Clipen primitives.
pub fn autofit_clipen_geometry(
    code: &str,
    src_rgba: &[u8],
    width: u32,
    height: u32,
    artboard_w: f64,
    artboard_h: f64,
) -> String {
    let (w, h) = (width as usize, height as usize);
    if w < 8 || h < 8 || src_rgba.len() < w * h * 4 {
        return code.to_string();
    }
    let (ab_w, ab_h) = parse_artboard_dims(code).unwrap_or((artboard_w, artboard_h));
    let field = RasterFitField::new(src_rgba, w, h, ab_w.max(1.0), ab_h.max(1.0));

    let mut out_lines = Vec::new();
    for raw in code.lines() {
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("//")
            || trimmed.starts_with('#')
            || trimmed.starts_with("artboard(")
            || raw.contains("hide()")
            || raw.contains("intersect(")
            || raw.contains("diff(")
            || raw.contains("union(")
            || raw.contains("repeat_grid(")
            || raw.contains("array_")
        {
            out_lines.push(raw.to_string());
            continue;
        }
        out_lines.push(fit_line_geometry(raw, &field));
    }
    out_lines.join("\n")
}

/// Refines a `Clipen-Pipe` script by snapping primitive `fill("#xxxxxx")` colors
/// to the real median interior color sampled from the `src_rgba` artboard (square artboard helper).
pub fn autofit_clipen_colors(
    code: &str,
    src_rgba: &[u8],
    width: u32,
    height: u32,
    artboard_size: f64,
) -> String {
    autofit_clipen_colors_rect(code, src_rgba, width, height, artboard_size, artboard_size)
}

/// Rectangular-artboard version of `autofit_clipen_colors`.
pub fn autofit_clipen_colors_rect(
    code: &str,
    src_rgba: &[u8],
    width: u32,
    height: u32,
    artboard_w: f64,
    artboard_h: f64,
) -> String {
    if width == 0 || height == 0 || src_rgba.len() < (width as usize * height as usize * 4) {
        return code.to_string();
    }
    let (ab_w, ab_h) = parse_artboard_dims(code).unwrap_or((artboard_w, artboard_h));
    let sx = width as f64 / ab_w.max(1.0);
    let sy = height as f64 / ab_h.max(1.0);
    let mut out_lines = Vec::new();

    for raw in code.lines() {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with("//") || trimmed.starts_with('#') {
            out_lines.push(raw.to_string());
            continue;
        }
        let updated = refine_line_fill(raw, src_rgba, width, height, sx, sy);
        out_lines.push(updated);
    }
    out_lines.join("\n")
}

struct RasterFitField<'a> {
    rgba: &'a [u8],
    w: usize,
    h: usize,
    ab_w: f64,
    ab_h: f64,
    sx: f64,
    sy: f64,
    edge_dist: Vec<f32>,
}

impl<'a> RasterFitField<'a> {
    fn new(rgba: &'a [u8], w: usize, h: usize, ab_w: f64, ab_h: f64) -> Self {
        let mut edge_dist = vec![32.0f32; w * h];
        // Mark strong color/ink gradient pixels as distance 0.
        for y in 1..(h - 1) {
            for x in 1..(w - 1) {
                let i = y * w + x;
                let gx = rgb_l1(rgba, i - 1, i + 1);
                let gy = rgb_l1(rgba, i - w, i + w);
                if gx.max(gy) >= 62 {
                    edge_dist[i] = 0.0;
                }
            }
        }
        // Two-pass Chamfer 3-4 distance transform (normalized to pixels).
        let ortho = 1.0f32;
        let diag = 1.414f32;
        for y in 1..h {
            for x in 1..(w - 1) {
                let i = y * w + x;
                let mut d = edge_dist[i];
                d = d.min(edge_dist[i - 1] + ortho);
                d = d.min(edge_dist[i - w] + ortho);
                d = d.min(edge_dist[i - w - 1] + diag);
                d = d.min(edge_dist[i - w + 1] + diag);
                edge_dist[i] = d;
            }
        }
        for y in (0..(h - 1)).rev() {
            for x in (1..(w - 1)).rev() {
                let i = y * w + x;
                let mut d = edge_dist[i];
                d = d.min(edge_dist[i + 1] + ortho);
                d = d.min(edge_dist[i + w] + ortho);
                d = d.min(edge_dist[i + w - 1] + diag);
                d = d.min(edge_dist[i + w + 1] + diag);
                edge_dist[i] = d;
            }
        }
        Self {
            rgba,
            w,
            h,
            ab_w,
            ab_h,
            sx: w as f64 / ab_w,
            sy: h as f64 / ab_h,
            edge_dist,
        }
    }

    #[inline]
    fn sample_edge_dist(&self, ax: f64, ay: f64) -> f64 {
        let px = (ax * self.sx).clamp(0.0, (self.w - 1) as f64);
        let py = (ay * self.sy).clamp(0.0, (self.h - 1) as f64);
        let x0 = px.floor() as usize;
        let y0 = py.floor() as usize;
        let x1 = (x0 + 1).min(self.w - 1);
        let y1 = (y0 + 1).min(self.h - 1);
        let fx = px - x0 as f64;
        let fy = py - y0 as f64;
        let d00 = self.edge_dist[y0 * self.w + x0] as f64;
        let d10 = self.edge_dist[y0 * self.w + x1] as f64;
        let d01 = self.edge_dist[y1 * self.w + x0] as f64;
        let d11 = self.edge_dist[y1 * self.w + x1] as f64;
        let top = d00 * (1.0 - fx) + d10 * fx;
        let bot = d01 * (1.0 - fx) + d11 * fx;
        (top * (1.0 - fy) + bot * fy) / self.sx.max(self.sy).max(1.0)
    }

    #[inline]
    fn sample_rgb(&self, ax: f64, ay: f64) -> Option<(u8, u8, u8)> {
        if ax < 0.0 || ay < 0.0 || ax >= self.ab_w || ay >= self.ab_h {
            return None;
        }
        let x = (ax * self.sx).floor().clamp(0.0, (self.w - 1) as f64) as usize;
        let y = (ay * self.sy).floor().clamp(0.0, (self.h - 1) as f64) as usize;
        let p = (y * self.w + x) * 4;
        if self.rgba[p + 3] < 128 {
            return None;
        }
        Some((self.rgba[p], self.rgba[p + 1], self.rgba[p + 2]))
    }
}

#[inline]
fn rgb_l1(rgba: &[u8], i: usize, j: usize) -> i32 {
    let a = i * 4;
    let b = j * 4;
    (rgba[a] as i32 - rgba[b] as i32).abs()
        + (rgba[a + 1] as i32 - rgba[b + 1] as i32).abs()
        + (rgba[a + 2] as i32 - rgba[b + 2] as i32).abs()
}

#[inline]
fn color_l1(a: (u8, u8, u8), b: (u8, u8, u8)) -> i32 {
    (a.0 as i32 - b.0 as i32).abs()
        + (a.1 as i32 - b.1 as i32).abs()
        + (a.2 as i32 - b.2 as i32).abs()
}

fn fit_line_geometry(line: &str, field: &RasterFitField<'_>) -> String {
    let Some(fill_rgb) = parse_fill_rgb(line) else {
        return line.to_string();
    };
    let rot_deg = parse_rot_deg(line).unwrap_or(0.0);

    // 1. Circle: `circle(r=R, at=(CX, CY))` or `circle(R, at=(CX, CY))`
    if let Some((span_start, span_end, kw_r, r0, cx0, cy0)) = parse_circle_call(line) {
        if r0 >= 4.0 && r0 <= field.ab_w.max(field.ab_h) * 0.45 {
            let (cx, cy, r) = optimize_circle(field, fill_rgb, cx0, cy0, r0);
            let replacement = if kw_r {
                format!("circle(r={r:.1}, at=({cx:.1}, {cy:.1}))")
            } else {
                format!("circle({r:.1}, at=({cx:.1}, {cy:.1}))")
            };
            return format!("{}{}{}", &line[..span_start], replacement, &line[span_end..]);
        }
    }

    // 2. Ellipse: `ellipse(RX, RY, at=(CX, CY))`
    if let Some((span_start, span_end, rx0, ry0, cx0, cy0)) = parse_ellipse_call(line) {
        if rx0 >= 4.0 && ry0 >= 4.0 {
            let (cx, cy, rx, ry) =
                optimize_ellipse(field, fill_rgb, cx0, cy0, rx0, ry0, rot_deg);
            let replacement = format!("ellipse({rx:.1}, {ry:.1}, at=({cx:.1}, {cy:.1}))");
            return format!("{}{}{}", &line[..span_start], replacement, &line[span_end..]);
        }
    }

    // 3. Star: `star(N, R_OUT, R_IN, rot=DEG, at=(CX, CY))` (with optional `scale(sx, sy)`)
    if let Some((span_start, span_end, n_pts, r_out0, r_in0, s_rot0, cx0, cy0)) =
        parse_star_call(line)
    {
        if n_pts >= 3 && r_out0 >= 4.0 && r_in0 >= 1.5 {
            let (sx, sy) = parse_scale_pair(line).unwrap_or((1.0, 1.0));
            let (cx, cy, r_out, r_in, s_rot) =
                optimize_star(field, fill_rgb, n_pts, cx0, cy0, r_out0, r_in0, s_rot0, sx, sy);
            let replacement = format!(
                "star({n_pts}, {r_out:.1}, {r_in:.1}, rot={s_rot:.1}, at=({cx:.1}, {cy:.1}))"
            );
            return format!("{}{}{}", &line[..span_start], replacement, &line[span_end..]);
        }
    }

    // 4. Closed `sketch([...], closed=true)`, `curve_through([...], closed=true)`, or `polyline([...], closed=true)`
    if line.contains("closed=true") {
        for kw in ["sketch([", "curve_through([", "polyline(["] {
            if let Some((pts_start, pts_end, pts0)) = parse_point_list(line, kw) {
                if pts0.len() >= 4 && pts0.len() <= 40 {
                    let fitted_pts = optimize_closed_contour(field, fill_rgb, &pts0);
                    let pts_str = fitted_pts
                        .iter()
                        .map(|(x, y)| format!("({x:.1}, {y:.1})"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    return format!("{}{}{}", &line[..pts_start], pts_str, &line[pts_end..]);
                }
            }
        }
    }

    line.to_string()
}

fn score_ellipse_fit(
    field: &RasterFitField<'_>,
    fill_rgb: (u8, u8, u8),
    cx: f64,
    cy: f64,
    rx: f64,
    ry: f64,
    rot_rad: f64,
) -> f64 {
    let cos_r = rot_rad.cos();
    let sin_r = rot_rad.sin();
    let n_ang = 32usize;
    let mut edge_sum = 0.0f64;
    let mut inside_miss = 0.0f64;
    let mut outside_same = 0.0f64;
    let mut inside_cnt = 0.0f64;
    let mut outside_cnt = 0.0f64;

    for i in 0..n_ang {
        let t = (i as f64 / n_ang as f64) * std::f64::consts::TAU;
        let ct = t.cos();
        let st = t.sin();

        // Perimeter edge distance
        let lx = rx * ct;
        let ly = ry * st;
        let bx = cx + lx * cos_r - ly * sin_r;
        let by = cy + lx * sin_r + ly * cos_r;
        edge_sum += field.sample_edge_dist(bx, by);

        // Interior samples at 0.55 and 0.80 radius
        for frac in [0.55, 0.80] {
            let ix = cx + (lx * frac) * cos_r - (ly * frac) * sin_r;
            let iy = cy + (lx * frac) * sin_r + (ly * frac) * cos_r;
            if let Some(rgb) = field.sample_rgb(ix, iy) {
                inside_cnt += 1.0;
                let d = color_l1(rgb, fill_rgb);
                if d > 82 {
                    inside_miss += 1.0;
                }
            }
        }

        // Exterior sample just outside boundary (+2.5 px)
        let ox = cx + (lx + 2.5 * ct) * cos_r - (ly + 2.5 * st) * sin_r;
        let oy = cy + (lx + 2.5 * ct) * sin_r + (ly + 2.5 * st) * cos_r;
        if let Some(rgb) = field.sample_rgb(ox, oy) {
            outside_cnt += 1.0;
            if color_l1(rgb, fill_rgb) < 48 {
                outside_same += 1.0;
            }
        }
    }

    let edge_term = edge_sum / n_ang as f64;
    let in_term = if inside_cnt > 0.0 {
        inside_miss / inside_cnt
    } else {
        1.0
    };
    let out_term = if outside_cnt > 0.0 {
        outside_same / outside_cnt
    } else {
        0.0
    };
    edge_term * 0.55 + in_term * 7.5 + out_term * 5.0
}

fn ellipse_interior_purity(
    field: &RasterFitField<'_>,
    fill_rgb: (u8, u8, u8),
    cx: f64,
    cy: f64,
    rx: f64,
    ry: f64,
    rot_rad: f64,
) -> f64 {
    let cos_r = rot_rad.cos();
    let sin_r = rot_rad.sin();
    let mut hits = 0.0f64;
    let mut total = 0.0f64;
    for i in 0..24 {
        let t = (i as f64 / 24.0) * std::f64::consts::TAU;
        let ct = t.cos();
        let st = t.sin();
        for frac in [0.45, 0.78] {
            let lx = rx * ct * frac;
            let ly = ry * st * frac;
            let ix = cx + lx * cos_r - ly * sin_r;
            let iy = cy + lx * sin_r + ly * cos_r;
            if let Some(rgb) = field.sample_rgb(ix, iy) {
                total += 1.0;
                if color_l1(rgb, fill_rgb) <= 82 {
                    hits += 1.0;
                }
            }
        }
    }
    if total > 0.0 { hits / total } else { 0.0 }
}

fn optimize_circle(
    field: &RasterFitField<'_>,
    fill_rgb: (u8, u8, u8),
    cx0: f64,
    cy0: f64,
    r0: f64,
) -> (f64, f64, f64) {
    // Do not drift occluded background containers (e.g. disco ball base covered by tiles/face).
    if ellipse_interior_purity(field, fill_rgb, cx0, cy0, r0, r0, 0.0) < 0.52 {
        return (cx0, cy0, r0);
    }
    let mut cx = cx0;
    let mut cy = cy0;
    let mut r = r0;
    let mut best = score_ellipse_fit(field, fill_rgb, cx, cy, r, r, 0.0);
    let max_shift = (r0 * 0.45).clamp(3.0, 9.0);
    let r_min = (r0 * 0.82).max(2.0);
    let r_max = r0 * 1.20;

    for step in [4.0, 2.0, 1.0, 0.5] {
        for _ in 0..2 {
            let mut improved = false;
            for (dx, dy, dr) in [
                (step, 0.0, 0.0),
                (-step, 0.0, 0.0),
                (0.0, step, 0.0),
                (0.0, -step, 0.0),
                (0.0, 0.0, step),
                (0.0, 0.0, -step),
            ] {
                let ncx = cx + dx;
                let ncy = cy + dy;
                let nr = (r + dr).clamp(r_min, r_max);
                if (ncx - cx0).hypot(ncy - cy0) > max_shift {
                    continue;
                }
                let s = score_ellipse_fit(field, fill_rgb, ncx, ncy, nr, nr, 0.0);
                if s + 1e-4 < best {
                    best = s;
                    cx = ncx;
                    cy = ncy;
                    r = nr;
                    improved = true;
                }
            }
            if !improved {
                break;
            }
        }
    }
    (cx, cy, r)
}

fn optimize_ellipse(
    field: &RasterFitField<'_>,
    fill_rgb: (u8, u8, u8),
    cx0: f64,
    cy0: f64,
    rx0: f64,
    ry0: f64,
    rot_deg: f64,
) -> (f64, f64, f64, f64) {
    let rot_rad = rot_deg.to_radians();
    if ellipse_interior_purity(field, fill_rgb, cx0, cy0, rx0, ry0, rot_rad) < 0.52 {
        return (cx0, cy0, rx0, ry0);
    }
    let mut cx = cx0;
    let mut cy = cy0;
    let mut rx = rx0;
    let mut ry = ry0;
    let mut best = score_ellipse_fit(field, fill_rgb, cx, cy, rx, ry, rot_rad);
    let max_shift = (rx0.min(ry0) * 0.45).clamp(3.0, 9.0);

    for step in [4.0, 2.0, 1.0, 0.5] {
        for _ in 0..2 {
            let mut improved = false;
            for (dx, dy, drx, dry) in [
                (step, 0.0, 0.0, 0.0),
                (-step, 0.0, 0.0, 0.0),
                (0.0, step, 0.0, 0.0),
                (0.0, -step, 0.0, 0.0),
                (0.0, 0.0, step, 0.0),
                (0.0, 0.0, -step, 0.0),
                (0.0, 0.0, 0.0, step),
                (0.0, 0.0, 0.0, -step),
            ] {
                let ncx = cx + dx;
                let ncy = cy + dy;
                let nrx = (rx + drx).clamp((rx0 * 0.82).max(2.0), rx0 * 1.20);
                let nry = (ry + dry).clamp((ry0 * 0.82).max(2.0), ry0 * 1.20);
                if (ncx - cx0).hypot(ncy - cy0) > max_shift {
                    continue;
                }
                let s = score_ellipse_fit(field, fill_rgb, ncx, ncy, nrx, nry, rot_rad);
                if s + 1e-4 < best {
                    best = s;
                    cx = ncx;
                    cy = ncy;
                    rx = nrx;
                    ry = nry;
                    improved = true;
                }
            }
            if !improved {
                break;
            }
        }
    }
    (cx, cy, rx, ry)
}

fn score_contour_fit(
    field: &RasterFitField<'_>,
    fill_rgb: (u8, u8, u8),
    pts: &[(f64, f64)],
) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 1e9;
    }
    let mut cx = 0.0f64;
    let mut cy = 0.0f64;
    for &(x, y) in pts {
        cx += x;
        cy += y;
    }
    cx /= n as f64;
    cy /= n as f64;

    let mut edge_sum = 0.0f64;
    let mut edge_cnt = 0.0f64;
    let mut in_miss = 0.0f64;
    let mut in_cnt = 0.0f64;
    let mut out_same = 0.0f64;
    let mut out_cnt = 0.0f64;

    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        // Sample vertex & midpoint along each edge.
        for t in [0.0, 0.5] {
            let px = a.0 + (b.0 - a.0) * t;
            let py = a.1 + (b.1 - a.1) * t;
            // Skip border-clamped vertices (e.g. y == 0 or y == ab_h) from edge penalty.
            if px > 2.0 && py > 2.0 && px < field.ab_w - 2.0 && py < field.ab_h - 2.0 {
                edge_sum += field.sample_edge_dist(px, py);
                edge_cnt += 1.0;

                // Inward & outward probes relative to centroid direction
                let vx = px - cx;
                let vy = py - cy;
                let vlen = vx.hypot(vy).max(1.0);
                let ux = vx / vlen;
                let uy = vy / vlen;
                if let Some(rgb) = field.sample_rgb(px - ux * 3.0, py - uy * 3.0) {
                    in_cnt += 1.0;
                    if color_l1(rgb, fill_rgb) > 85 {
                        in_miss += 1.0;
                    }
                }
                if let Some(rgb) = field.sample_rgb(px + ux * 3.0, py + uy * 3.0) {
                    out_cnt += 1.0;
                    if color_l1(rgb, fill_rgb) < 48 {
                        out_same += 1.0;
                    }
                }
            }
        }
    }

    let edge_term = if edge_cnt > 0.0 {
        edge_sum / edge_cnt
    } else {
        0.0
    };
    let in_term = if in_cnt > 0.0 { in_miss / in_cnt } else { 0.0 };
    let out_term = if out_cnt > 0.0 {
        out_same / out_cnt
    } else {
        0.0
    };
    edge_term * 0.65 + in_term * 6.5 + out_term * 4.5
}

fn contour_interior_purity(
    field: &RasterFitField<'_>,
    fill_rgb: (u8, u8, u8),
    pts: &[(f64, f64)],
) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut cx = 0.0f64;
    let mut cy = 0.0f64;
    for &(x, y) in pts {
        cx += x;
        cy += y;
    }
    cx /= n as f64;
    cy /= n as f64;
    let mut hits = 0.0f64;
    let mut total = 0.0f64;
    for &(x, y) in pts {
        for frac in [0.45, 0.78] {
            let ix = cx + (x - cx) * frac;
            let iy = cy + (y - cy) * frac;
            if let Some(rgb) = field.sample_rgb(ix, iy) {
                total += 1.0;
                if color_l1(rgb, fill_rgb) <= 85 {
                    hits += 1.0;
                }
            }
        }
    }
    if total > 0.0 { hits / total } else { 0.0 }
}

fn optimize_closed_contour(
    field: &RasterFitField<'_>,
    fill_rgb: (u8, u8, u8),
    pts0: &[(f64, f64)],
) -> Vec<(f64, f64)> {
    // Do not drift occluded background walls/containers covered by foreground objects.
    if contour_interior_purity(field, fill_rgb, pts0) < 0.55 {
        return pts0.to_vec();
    }
    let mut pts = pts0.to_vec();
    let mut best = score_contour_fit(field, fill_rgb, &pts);

    // Check which vertices are pinned to artboard edges (keep border-anchored vertices pinned!).
    let pinned: Vec<bool> = pts0
        .iter()
        .map(|&(x, y)| {
            x <= 1.5 || y <= 1.5 || x >= field.ab_w - 1.5 || y >= field.ab_h - 1.5
        })
        .collect();

    // Stage 1: rigid translation of non-pinned contours within ±8 px.
    if pinned.iter().all(|&p| !p) {
        let (mut ox, mut oy) = (0.0f64, 0.0f64);
        for step in [4.0, 2.0, 1.0] {
            for (dx, dy) in [(step, 0.0), (-step, 0.0), (0.0, step), (0.0, -step)] {
                let nox = ox + dx;
                let noy = oy + dy;
                if nox.hypot(noy) > 8.0 {
                    continue;
                }
                let cand: Vec<(f64, f64)> = pts0.iter().map(|&(x, y)| (x + nox, y + noy)).collect();
                let s = score_contour_fit(field, fill_rgb, &cand);
                if s + 1e-4 < best {
                    best = s;
                    ox = nox;
                    oy = noy;
                    pts = cand;
                }
            }
        }
    }

    // Stage 2: gentle per-vertex local snapping (±3.5 px) guarded against self-intersection.
    let n = pts.len();
    for step in [2.0, 1.0] {
        for i in 0..n {
            if pinned[i] {
                continue;
            }
            let base = pts[i];
            let orig = pts0[i];
            for (dx, dy) in [(step, 0.0), (-step, 0.0), (0.0, step), (0.0, -step)] {
                let nx = (base.0 + dx).clamp(1.0, field.ab_w - 1.0);
                let ny = (base.1 + dy).clamp(1.0, field.ab_h - 1.0);
                if (nx - orig.0).hypot(ny - orig.1) > 4.5 {
                    continue;
                }
                // Keep safe spacing from adjacent vertices so curves never kink/self-intersect.
                let prev = pts[(i + n - 1) % n];
                let next = pts[(i + 1) % n];
                if (nx - prev.0).hypot(ny - prev.1) < 4.0
                    || (nx - next.0).hypot(ny - next.1) < 4.0
                {
                    continue;
                }
                let old = pts[i];
                pts[i] = (nx, ny);
                let s = score_contour_fit(field, fill_rgb, &pts);
                if s + 1e-4 < best {
                    best = s;
                } else {
                    pts[i] = old;
                }
            }
        }
    }

    // Monotonic True-Pixel-IoU gate: only accept contour edits that genuinely raise raster IoU.
    let base_iou = polygon_pixel_iou(field, fill_rgb, pts0);
    let new_iou = polygon_pixel_iou(field, fill_rgb, &pts);
    if new_iou > base_iou + 0.008 {
        pts
    } else {
        pts0.to_vec()
    }
}

/// Computes exact bounding-box Pixel-IoU of a closed polygon against pixels matching `fill_rgb`.
fn polygon_pixel_iou(
    field: &RasterFitField<'_>,
    fill_rgb: (u8, u8, u8),
    pts: &[(f64, f64)],
) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
    let mut min_x = f64::MAX;
    let mut min_y = f64::MAX;
    let mut max_x = f64::MIN;
    let mut max_y = f64::MIN;
    for &(x, y) in pts {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    let pad = 6.0;
    let x0 = ((min_x - pad).max(0.0) * field.sx).floor() as usize;
    let y0 = ((min_y - pad).max(0.0) * field.sy).floor() as usize;
    let x1 = ((max_x + pad).min(field.ab_w - 1.0) * field.sx).ceil() as usize;
    let y1 = ((max_y + pad).min(field.ab_h - 1.0) * field.sy).ceil() as usize;
    if x1 <= x0 || y1 <= y0 {
        return 0.0;
    }
    let step = (((x1 - x0).max(y1 - y0)) / 64).max(1);
    let mut inter = 0usize;
    let mut uni = 0usize;
    let mut y = y0;
    while y <= y1.min(field.h - 1) {
        let ay = (y as f64 + 0.5) / field.sy;
        let mut x = x0;
        while x <= x1.min(field.w - 1) {
            let ax = (x as f64 + 0.5) / field.sx;
            let p = (y * field.w + x) * 4;
            let target_hit = field.rgba[p + 3] >= 128
                && color_l1((field.rgba[p], field.rgba[p + 1], field.rgba[p + 2]), fill_rgb) <= 78;
            let poly_hit = point_in_polygon(ax, ay, pts);
            if target_hit && poly_hit {
                inter += 1;
                uni += 1;
            } else if target_hit || poly_hit {
                uni += 1;
            }
            x += step;
        }
        y += step;
    }
    if uni > 0 {
        inter as f64 / uni as f64
    } else {
        0.0
    }
}

#[inline]
fn point_in_polygon(px: f64, py: f64, pts: &[(f64, f64)]) -> bool {
    let mut inside = false;
    let n = pts.len();
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = pts[i];
        let (xj, yj) = pts[j];
        let cross = ((yi > py) != (yj > py))
            && (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi);
        if cross {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn star_polygon(
    n_pts: usize,
    cx: f64,
    cy: f64,
    r_out: f64,
    r_in: f64,
    rot_deg: f64,
    sx: f64,
    sy: f64,
) -> Vec<(f64, f64)> {
    let total = n_pts * 2;
    let base_rad = (rot_deg - 90.0).to_radians();
    let mut out = Vec::with_capacity(total);
    for i in 0..total {
        let r = if i % 2 == 0 { r_out } else { r_in };
        let ang = base_rad + (i as f64 / total as f64) * std::f64::consts::TAU;
        out.push((cx + r * ang.cos() * sx, cy + r * ang.sin() * sy));
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn optimize_star(
    field: &RasterFitField<'_>,
    fill_rgb: (u8, u8, u8),
    n_pts: usize,
    cx0: f64,
    cy0: f64,
    r_out0: f64,
    r_in0: f64,
    rot0: f64,
    sx: f64,
    sy: f64,
) -> (f64, f64, f64, f64, f64) {
    let mut cx = cx0;
    let mut cy = cy0;
    let mut r_out = r_out0;
    let mut r_in = r_in0;
    let mut rot = rot0;
    let eval = |cx: f64, cy: f64, ro: f64, ri: f64, rt: f64| -> f64 {
        let poly = star_polygon(n_pts, cx, cy, ro, ri, rt, sx, sy);
        polygon_pixel_iou(field, fill_rgb, &poly)
    };
    let base_iou = eval(cx, cy, r_out, r_in, rot);
    let mut best = base_iou;

    for step in [3.0, 1.5, 0.7] {
        for _ in 0..2 {
            let mut improved = false;
            for (dcx, dcy, dro, dri, drt) in [
                (step, 0.0, 0.0, 0.0, 0.0),
                (-step, 0.0, 0.0, 0.0, 0.0),
                (0.0, step, 0.0, 0.0, 0.0),
                (0.0, -step, 0.0, 0.0, 0.0),
                (0.0, 0.0, step, 0.0, 0.0),
                (0.0, 0.0, -step, 0.0, 0.0),
                (0.0, 0.0, 0.0, step * 0.7, 0.0),
                (0.0, 0.0, 0.0, -step * 0.7, 0.0),
                (0.0, 0.0, 0.0, 0.0, step * 2.5),
                (0.0, 0.0, 0.0, 0.0, -step * 2.5),
            ] {
                let ncx = cx + dcx;
                let ncy = cy + dcy;
                if (ncx - cx0).hypot(ncy - cy0) > 10.0 {
                    continue;
                }
                let nro = (r_out + dro).clamp((r_out0 * 0.75).max(3.0), r_out0 * 1.30);
                let nri = (r_in + dri).clamp(1.5, nro * 0.78);
                let nrt = (rot + drt).clamp(rot0 - 20.0, rot0 + 20.0);
                let iou = eval(ncx, ncy, nro, nri, nrt);
                if iou > best + 1e-4 {
                    best = iou;
                    cx = ncx;
                    cy = ncy;
                    r_out = nro;
                    r_in = nri;
                    rot = nrt;
                    improved = true;
                }
            }
            if !improved {
                break;
            }
        }
    }

    if best > base_iou + 0.008 {
        (cx, cy, r_out, r_in, rot)
    } else {
        (cx0, cy0, r_out0, r_in0, rot0)
    }
}

fn parse_star_call(line: &str) -> Option<(usize, usize, usize, f64, f64, f64, f64, f64)> {
    let start = line.find("star(")?;
    let inner_start = start + 5;
    let mut depth = 1i32;
    let mut end = None;
    for (off, ch) in line[inner_start..].char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    end = Some(inner_start + off + 1);
                    break;
                }
            }
            _ => {}
        }
    }
    let end = end?;
    let call = &line[start..end];
    let args = &call[5..call.len() - 1];
    let (cx, cy) = parse_at_tuple(call)?;
    let nums = leading_numbers(args, 3);
    if nums.len() >= 3 {
        let rot = extract_named_num(args, "rot=").unwrap_or(0.0);
        return Some((start, end, nums[0].round().max(3.0) as usize, nums[1], nums[2], rot, cx, cy));
    }
    None
}

fn parse_scale_pair(line: &str) -> Option<(f64, f64)> {
    let args = extract_call_args(line, "scale(")?;
    let nums = leading_numbers(args, 2);
    match nums.len() {
        0 => None,
        1 => Some((nums[0], nums[0])),
        _ => Some((nums[0], nums[1])),
    }
}

fn parse_artboard_dims(code: &str) -> Option<(f64, f64)> {
    for line in code.lines() {
        let t = line.trim();
        if let Some(args) = extract_call_args(t, "artboard(") {
            let w = extract_named_num(args, "w=")?;
            let h = extract_named_num(args, "h=")?;
            if w > 0.0 && h > 0.0 {
                return Some((w, h));
            }
        }
    }
    None
}

fn extract_named_num(args: &str, key: &str) -> Option<f64> {
    let start = args.find(key)? + key.len();
    let rest = &args[start..];
    let end = rest
        .find(|c: char| !c.is_ascii_digit() && c != '.' && c != '-')
        .unwrap_or(rest.len());
    rest[..end].trim().parse::<f64>().ok()
}

fn parse_fill_rgb(line: &str) -> Option<(u8, u8, u8)> {
    let fill_pos = line.find("fill(\"#")?;
    let hex_start = fill_pos + 6;
    if hex_start + 7 > line.len() {
        return None;
    }
    parse_hex_rgb(&line[hex_start..hex_start + 7])
}

fn parse_rot_deg(line: &str) -> Option<f64> {
    let args = extract_call_args(line, "rot(")?;
    args.trim().parse::<f64>().ok()
}

fn parse_circle_call(line: &str) -> Option<(usize, usize, bool, f64, f64, f64)> {
    let start = line.find("circle(")?;
    let inner_start = start + 7;
    let mut depth = 1i32;
    let mut end = None;
    for (off, ch) in line[inner_start..].char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    end = Some(inner_start + off + 1);
                    break;
                }
            }
            _ => {}
        }
    }
    let end = end?;
    let call = &line[start..end];
    let args = &call[7..call.len() - 1];
    let (cx, cy) = parse_at_tuple(call)?;
    if let Some(r) = extract_named_num(args, "r=") {
        return Some((start, end, true, r, cx, cy));
    }
    let r = first_number(args)?;
    Some((start, end, false, r, cx, cy))
}

fn parse_ellipse_call(line: &str) -> Option<(usize, usize, f64, f64, f64, f64)> {
    let start = line.find("ellipse(")?;
    let inner_start = start + 8;
    let mut depth = 1i32;
    let mut end = None;
    for (off, ch) in line[inner_start..].char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    end = Some(inner_start + off + 1);
                    break;
                }
            }
            _ => {}
        }
    }
    let end = end?;
    let call = &line[start..end];
    let args = &call[8..call.len() - 1];
    let (cx, cy) = parse_at_tuple(call)?;
    let nums = leading_numbers(args, 2);
    if nums.len() >= 2 {
        return Some((start, end, nums[0], nums[1], cx, cy));
    }
    None
}

fn parse_point_list(line: &str, prefix: &str) -> Option<(usize, usize, Vec<(f64, f64)>)> {
    let start = line.find(prefix)? + prefix.len();
    let end = line[start..].find(']')? + start;
    let raw = &line[start..end];
    let mut pts = Vec::new();
    let mut i = 0usize;
    let bytes = raw.as_bytes();
    while i < bytes.len() {
        if bytes[i] == b'(' {
            let close = raw[i..].find(')')? + i;
            let mut parts = raw[i + 1..close].split(',');
            let x = parts.next()?.trim().parse::<f64>().ok()?;
            let y = parts.next()?.trim().parse::<f64>().ok()?;
            pts.push((x, y));
            i = close + 1;
        } else {
            i += 1;
        }
    }
    Some((start, end, pts))
}

fn refine_line_fill(
    line: &str,
    rgba: &[u8],
    w: u32,
    h: u32,
    sx: f64,
    sy: f64,
) -> String {
    // Skip lines that use boolean intersect/diff clips (their center may be masked).
    if line.contains("intersect(") || line.contains("diff(") || line.contains("union(") {
        return line.to_string();
    }
    let Some(fill_pos) = line.find("fill(\"#") else {
        return line.to_string();
    };
    let hex_start = fill_pos + 6;
    if hex_start + 7 > line.len() {
        return line.to_string();
    }
    let orig_hex = &line[hex_start..hex_start + 7];
    let Some((or, og, ob)) = parse_hex_rgb(orig_hex) else {
        return line.to_string();
    };
    // Protect crisp dark ink and pure white highlights/eyes.
    let orig_max = or.max(og).max(ob);
    let orig_min = or.min(og).min(ob);
    if orig_max <= 36 || orig_min >= 240 {
        return line.to_string();
    }

    let Some((cx, cy, rx, ry)) = parse_primitive_bbox(line) else {
        return line.to_string();
    };
    let px_cx = cx * sx;
    let px_cy = cy * sy;
    let px_rx = (rx * sx * 0.55).max(2.0);
    let px_ry = (ry * sy * 0.55).max(2.0);

    let x0 = (px_cx - px_rx).floor().max(0.0) as u32;
    let x1 = (px_cx + px_rx).ceil().min((w - 1) as f64) as u32;
    let y0 = (px_cy - px_ry).floor().max(0.0) as u32;
    let y1 = (px_cy + px_ry).ceil().min((h - 1) as f64) as u32;

    let mut rs = Vec::new();
    let mut gs = Vec::new();
    let mut bs = Vec::new();
    for y in y0..=y1 {
        for x in x0..=x1 {
            let nx = (x as f64 - px_cx) / px_rx;
            let ny = (y as f64 - px_cy) / px_ry;
            if nx * nx + ny * ny > 1.0 {
                continue;
            }
            let idx = (y * w + x) as usize * 4;
            if rgba[idx + 3] < 200 {
                continue;
            }
            let r = rgba[idx];
            let g = rgba[idx + 1];
            let b = rgba[idx + 2];
            // Skip ink pixels and pure white border background.
            if r.max(g).max(b) < 42 || r.min(g).min(b) > 246 {
                continue;
            }
            // Stay within reasonable distance of the predicted hue/color to avoid cross-feature drift.
            let dist = (r as i32 - or as i32).abs()
                + (g as i32 - og as i32).abs()
                + (b as i32 - ob as i32).abs();
            if dist <= 135 {
                rs.push(r);
                gs.push(g);
                bs.push(b);
            }
        }
    }
    if rs.len() < 12 {
        return line.to_string();
    }
    rs.sort_unstable();
    gs.sort_unstable();
    bs.sort_unstable();
    let mid = rs.len() / 2;
    let new_hex = format!("#{:02x}{:02x}{:02x}", rs[mid], gs[mid], bs[mid]);
    format!("{}{}{}", &line[..hex_start], new_hex, &line[hex_start + 7..])
}

fn parse_hex_rgb(hex: &str) -> Option<(u8, u8, u8)> {
    let h = hex.strip_prefix('#')?;
    if h.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&h[0..2], 16).ok()?;
    let g = u8::from_str_radix(&h[2..4], 16).ok()?;
    let b = u8::from_str_radix(&h[4..6], 16).ok()?;
    Some((r, g, b))
}

fn parse_primitive_bbox(line: &str) -> Option<(f64, f64, f64, f64)> {
    let (cx, cy) = parse_at_tuple(line)?;
    if let Some(args) = extract_call_args(line, "circle(") {
        let r = extract_named_num(args, "r=").or_else(|| first_number(args))?;
        return Some((cx, cy, r, r));
    }
    if let Some(args) = extract_call_args(line, "ellipse(") {
        let nums = leading_numbers(args, 2);
        if nums.len() >= 2 {
            return Some((cx, cy, nums[0], nums[1]));
        }
    }
    if let Some(args) = extract_call_args(line, "rect_center(") {
        let nums = leading_numbers(args, 2);
        if nums.len() >= 2 {
            return Some((cx, cy, nums[0] * 0.5, nums[1] * 0.5));
        }
    }
    if let Some(args) = extract_call_args(line, "poly(") {
        let nums = leading_numbers(args, 2);
        if nums.len() >= 2 {
            return Some((cx, cy, nums[1] * 0.75, nums[1] * 0.75));
        }
    }
    if let Some(args) = extract_call_args(line, "star(") {
        let nums = leading_numbers(args, 3);
        if nums.len() >= 3 {
            return Some((cx, cy, nums[2] * 0.8, nums[2] * 0.8));
        }
    }
    None
}

fn extract_call_args<'a>(line: &'a str, needle: &str) -> Option<&'a str> {
    let start = line.find(needle)? + needle.len();
    let mut depth = 1i32;
    for (off, ch) in line[start..].char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&line[start..start + off]);
                }
            }
            _ => {}
        }
    }
    None
}

fn parse_at_tuple(line: &str) -> Option<(f64, f64)> {
    let start = line.find("at=(")? + 4;
    let end = line[start..].find(')')? + start;
    let mut parts = line[start..end].split(',');
    let x = parts.next()?.trim().parse::<f64>().ok()?;
    let y = parts.next()?.trim().parse::<f64>().ok()?;
    Some((x, y))
}

fn first_number(args: &str) -> Option<f64> {
    leading_numbers(args, 1).into_iter().next()
}

fn leading_numbers(args: &str, count: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(count);
    for tok in args.split(',') {
        let t = tok.trim();
        if t.contains('=') {
            break;
        }
        if let Ok(v) = t.parse::<f64>() {
            out.push(v);
            if out.len() >= count {
                break;
            }
        }
    }
    out
}

/// Evaluates a `Clipen-Pipe` script with automatic geometry + color pixel auto-fit.
pub fn eval_clipen_with_autofit(
    clipen_bin: &Path,
    raw_code: &str,
    src_rgba: &[u8],
    width: u32,
    height: u32,
) -> Result<(String, crate::clipen_bridge::ClipenEvalResult), String> {
    let fitted = autofit_clipen_script(raw_code, src_rgba, width, height, 256.0, 256.0);
    let res = crate::clipen_bridge::eval_clipen_dsl(clipen_bin, &fitted, width, height)?;
    Ok((fitted, res))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snaps_drifted_fill_color_to_real_pixel_median() {
        let (w, h) = (64u32, 64u32);
        let mut rgba = vec![255u8; (w * h * 4) as usize];
        // Real orange coin center (#e0a354)
        for y in 16..48 {
            for x in 16..48 {
                let i = (y * w + x) as usize * 4;
                rgba[i] = 0xe0;
                rgba[i + 1] = 0xa3;
                rgba[i + 2] = 0x54;
            }
        }
        // Drifted LLM prediction (#f5b068) on 256x256 artboard
        let code =
            r##"face = ellipse(60.0, 60.0, at=(128.0, 128.0)) | fill("#f5b068") | no_stroke()"##;
        let out = autofit_clipen_colors(code, &rgba, w, h, 256.0);
        assert!(out.contains("#e0a354"), "expected snapped hex, got: {out}");
    }

    #[test]
    fn snaps_drifted_circle_geometry_onto_true_raster_circle() {
        let (w, h) = (200u32, 200u32);
        let mut rgba = vec![255u8; (w * h * 4) as usize];
        // True red circle at (100, 100), r = 36
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) as usize * 4;
                let dx = x as f64 + 0.5 - 100.0;
                let dy = y as f64 + 0.5 - 100.0;
                if dx * dx + dy * dy <= 36.0 * 36.0 {
                    rgba[i] = 0xdf;
                    rgba[i + 1] = 0x50;
                    rgba[i + 2] = 0x29;
                }
            }
        }
        // Drifted VLM guess: off by +6px in X, -5px in Y, and -5px in radius!
        let code = "artboard(\"t\", w=200, h=200, bg=\"#ffffff\")\n\
ball = circle(r=31.0, at=(106.0, 95.0)) | fill(\"#df5029\") | no_stroke()";
        let out = autofit_clipen_geometry(code, &rgba, w, h, 200.0, 200.0);
        let (_, _, _, r, cx, cy) = parse_circle_call(&out).expect("circle call");
        assert!(
            (cx - 100.0).abs() <= 1.5 && (cy - 100.0).abs() <= 1.5 && (r - 36.0).abs() <= 1.5,
            "expected circle snapped near (100,100) r=36, got ({cx},{cy}) r={r} in:\n{out}"
        );
    }

    #[test]
    fn snaps_drifted_star_parameters_via_pixel_iou() {
        let (w, h) = (160u32, 160u32);
        let mut rgba = vec![255u8; (w * h * 4) as usize];
        let gt_poly = star_polygon(4, 80.0, 80.0, 32.0, 12.0, 0.0, 1.0, 1.0);
        for y in 0..h {
            for x in 0..w {
                if point_in_polygon(x as f64 + 0.5, y as f64 + 0.5, &gt_poly) {
                    let i = (y * w + x) as usize * 4;
                    rgba[i] = 0xf6;
                    rgba[i + 1] = 0xc5;
                    rgba[i + 2] = 0x6e;
                }
            }
        }
        // Drifted star: off in cx, cy, r_out, and r_in
        let code = "artboard(\"s\", w=160, h=160, bg=\"#ffffff\")\n\
st = star(4, 25.0, 7.0, rot=0.0, at=(85.0, 76.0)) | fillet(\"all\", 3.5, shape=\"g2\") | fill(\"#f6c56e\") | no_stroke()";
        let out = autofit_clipen_geometry(code, &rgba, w, h, 160.0, 160.0);
        let (_, _, _, ro, ri, _, cx, cy) = parse_star_call(&out).expect("star call");
        assert!(
            (cx - 80.0).abs() <= 2.0
                && (cy - 80.0).abs() <= 2.0
                && (ro - 32.0).abs() <= 2.5
                && (ri - 12.0).abs() <= 2.0,
            "expected star snapped near (80,80) ro=32 ri=12, got ({cx},{cy}) ro={ro} ri={ri} in:\n{out}"
        );
    }

    #[test]
    fn protects_dark_ink_and_white_highlights() {
        let rgba = vec![120u8; 32 * 32 * 4];
        let code = r##"eye = circle(20.0, at=(128.0, 128.0)) | fill("#080808") | no_stroke()
gl = circle(10.0, at=(128.0, 128.0)) | fill("#ffffff") | no_stroke()"##;
        let out = autofit_clipen_colors(code, &rgba, 32, 32, 256.0);
        assert!(out.contains("#080808"));
        assert!(out.contains("#ffffff"));
    }
}
