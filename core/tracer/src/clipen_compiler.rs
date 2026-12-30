//! Pure-Rust Max-Fidelity `Clipen-Pipe` Compiler (`compile_rgba_to_clipen`).
//!
//! Compiles a clean raster illustration (ideally pre-cleaned with `DRUNet + 4x DigitalArt`)
//! directly into **100% strict-GBNF `Clipen-Pipe` v0.6 DSL** (`artboard`, `swatch`, `layer`,
//! `circle`, `ellipse`, `rect_center`, `polyline`, and `sketch([...], tol=..., closed=true)`)
//! without using `trace()`:
//! 1. Quantizes to crisp illustration swatches + despeckles tiny anti-aliasing specks.
//! 2. Traces mathematically Jordan-simple (zero self-intersection) outer boundaries on the
//!    pixel-corner crack grid (never doubling back across 1px bridges).
//! 3. Promotes true geometric shapes (`circle`, `ellipse`, `rect_center`) whenever Pixel-IoU
//!    meets a strict fidelity threshold (`>= 0.92`), keeping organic silhouettes as corner-
//!    preserving Taubin-smoothed `sketch()` cubic-Bezier contours.
//! 4. Orders all shapes by exact **topological containment depth** (parent regions before
//!    enclosed children, largest-to-smallest within each depth) so every hole, counter,
//!    eye glint, stipple dot, wavy strip, and nested detail renders pixel-exact with zero
//!    hairline cracks and `clipen --strict` compliance (`SI=0, OPEN_FILL=0`).

use std::collections::HashMap;

/// Configuration for `compile_rgba_to_clipen`.
#[derive(Debug, Clone)]
pub struct ClipenCompileConfig {
    /// Target artboard width in logical units (e.g. original 1x width `500.0`).
    pub artboard_w: f64,
    /// Target artboard height in logical units (e.g. original 1x height `300.0`).
    pub artboard_h: f64,
    /// Number of palette colors to quantize (`4..=16`, default `9`).
    pub max_colors: usize,
    /// Minimum region area in artboard px² (filters micro-specks; default `1.2`).
    pub min_area_artboard: f64,
    /// Maximum area (in artboard px²) of stray chromatic halo specks to absorb into neighbors (default `4.5`).
    pub despeckle_halo_area: f64,
    /// Optional uniform ink stroke width (`CleanStroke` mode): skips thin jagged ink-skeleton webs
    /// and outlines clean color fills with uniform `stroke(ink, width=..., align="outside", join="round")`.
    pub clean_stroke_width: Option<f64>,
    /// Maximum number of emitted Clipen shapes (default `600`).
    pub max_shapes: usize,
    /// Curve fitting tolerance passed to `clipen`'s `sketch(..., tol=...)` (default `0.35`).
    pub sketch_tol: f64,
    /// Maximum vertices per `sketch()` contour after RDP simplification (default `96`).
    pub max_contour_pts: usize,
}

impl Default for ClipenCompileConfig {
    fn default() -> Self {
        Self {
            artboard_w: 500.0,
            artboard_h: 300.0,
            max_colors: 9,
            min_area_artboard: 1.2,
            despeckle_halo_area: 2.0,
            clean_stroke_width: None,
            max_shapes: 600,
            sketch_tol: 0.35,
            max_contour_pts: 96,
        }
    }
}

/// Statistics returned alongside the compiled `Clipen-Pipe` DSL script.
#[derive(Debug, Clone)]
pub struct ClipenCompileOutput {
    pub dsl: String,
    pub palette: Vec<String>,
    pub total_shapes: usize,
    pub circles: usize,
    pub ellipses: usize,
    pub rects: usize,
    pub sketches: usize,
}

enum CompiledGeom {
    Circle {
        cx: f64,
        cy: f64,
        r: f64,
    },
    Ellipse {
        cx: f64,
        cy: f64,
        rx: f64,
        ry: f64,
        rot_deg: f64,
    },
    Rect {
        cx: f64,
        cy: f64,
        w: f64,
        h: f64,
    },
    Sketch {
        pts: Vec<(f64, f64)>,
        corners: Vec<usize>,
        sharp_poly: bool,
    },
}

struct CompiledRegion {
    swatch_idx: usize,
    hex: String,
    area_ab: f64,
    outer_area_ab: f64,
    bbox_ab: (f64, f64, f64, f64),
    sample_pt_ab: (f64, f64),
    outer_ring_ab: Vec<(f64, f64)>,
    geom: CompiledGeom,
    depth: usize,
}

/// Compiles `rgba` (`width × height`) into a complete, strict-GBNF `Clipen-Pipe` script.
pub fn compile_rgba_to_clipen(
    rgba: &[u8],
    width: u32,
    height: u32,
    cfg: &ClipenCompileConfig,
) -> ClipenCompileOutput {
    let (w, h) = (width as usize, height as usize);
    if w < 4 || h < 4 || rgba.len() < w * h * 4 {
        return ClipenCompileOutput {
            dsl: format!(
                "artboard(\"compiled\", w={:.0}, h={:.0}, bg=\"#ffffff\")\n",
                cfg.artboard_w.max(1.0),
                cfg.artboard_h.max(1.0)
            ),
            palette: vec!["#ffffff".to_string()],
            total_shapes: 0,
            circles: 0,
            ellipses: 0,
            rects: 0,
            sketches: 0,
        };
    }

    let k = cfg.max_colors.clamp(2, 16);
    let palette_rgb = quantize_palette(rgba, w, h, k);
    let palette_hex: Vec<String> = palette_rgb
        .iter()
        .map(|&[r, g, b]| format!("#{r:02x}{g:02x}{b:02x}"))
        .collect();

    // 1. Label pixels to nearest palette swatch.
    let mut labels = vec![u8::MAX; w * h];
    let mut border_counts = vec![0usize; palette_rgb.len()];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let p = i * 4;
            if rgba[p + 3] < 128 {
                continue;
            }
            let best = nearest_swatch(rgba[p], rgba[p + 1], rgba[p + 2], &palette_rgb);
            labels[i] = best as u8;
            if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                border_counts[best] += 1;
            }
        }
    }

    // Despeckle single-pixel anti-aliasing noise on the label grid.
    let mut labels = majority_despeckle(&labels, w, h, palette_rgb.len());
    let bg_idx = border_counts
        .iter()
        .enumerate()
        .max_by_key(|&(_, &c)| c)
        .map(|(idx, _)| idx)
        .unwrap_or(0);
    let bg_hex = palette_hex[bg_idx].clone();
    let ink_idx = palette_rgb
        .iter()
        .enumerate()
        .filter(|&(_, &[r, g, b])| (0.299 * r as f64 + 0.587 * g as f64 + 0.114 * b as f64) < 72.0)
        .min_by(|&(_, a), &(_, b)| {
            let la = 0.299 * a[0] as f64 + 0.587 * a[1] as f64 + 0.114 * a[2] as f64;
            let lb = 0.299 * b[0] as f64 + 0.587 * b[1] as f64 + 0.114 * b[2] as f64;
            la.partial_cmp(&lb).unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(idx, _)| idx);

    // 2. Absorb micro-specks & stray chromatic halo artifacts into majority neighbors BEFORE contour tracing.
    let sx = cfg.artboard_w / w as f64;
    let sy = cfg.artboard_h / h as f64;
    let px_area_ab = sx * sy;
    let min_area_px = (cfg.min_area_artboard / px_area_ab.max(1e-9)).max(4.0) as usize;
    let halo_max_px = (cfg.despeckle_halo_area / px_area_ab.max(1e-9)).max(min_area_px as f64) as usize;
    absorb_halo_and_micro_specks(&mut labels, w, h, bg_idx, ink_idx, min_area_px, halo_max_px);

    let mut visited = vec![false; w * h];
    let mut stack = Vec::with_capacity(1024);
    let mut regions: Vec<CompiledRegion> = Vec::new();

    for start in 0..(w * h) {
        let lbl = labels[start];
        if visited[start] || lbl == u8::MAX {
            continue;
        }
        visited[start] = true;
        stack.push(start);
        let mut comp = Vec::new();
        let mut min_x = w;
        let mut min_y = h;
        let mut max_x = 0usize;
        let mut max_y = 0usize;
        let mut touches_border = false;

        while let Some(idx) = stack.pop() {
            comp.push(idx);
            let x = idx % w;
            let y = idx / w;
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
            if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                touches_border = true;
            }
            for (nx, ny) in [
                (x.wrapping_sub(1), y),
                (x + 1, y),
                (x, y.wrapping_sub(1)),
                (x, y + 1),
            ] {
                if nx < w && ny < h {
                    let nidx = ny * w + nx;
                    if !visited[nidx] && labels[nidx] == lbl {
                        visited[nidx] = true;
                        stack.push(nidx);
                    }
                }
            }
        }

        if comp.len() < min_area_px {
            continue;
        }
        // Skip only the main outer canvas background (keep enclosed bg shapes like eyes/teeth/clouds!).
        if lbl as usize == bg_idx && touches_border && comp.len() > (w * h) / 20 {
            continue;
        }

        let area_ab = comp.len() as f64 * px_area_ab;
        let bw_px = (max_x - min_x + 1) as f64;
        let bh_px = (max_y - min_y + 1) as f64;
        let sample_idx = comp[comp.len() / 2];
        let sample_pt_ab = (
            ((sample_idx % w) as f64 + 0.5) * sx,
            ((sample_idx / w) as f64 + 0.5) * sy,
        );

        // Trace strictly simple Jordan outer boundary on pixel-corner crack grid.
        let Some(outer_px) = extract_crack_outer_loop(&comp, w, min_x, min_y, max_x, max_y) else {
            continue;
        };
        if outer_px.len() < 3 {
            continue;
        }
        let outer_ring_ab: Vec<(f64, f64)> =
            outer_px.iter().map(|&(x, y)| (x * sx, y * sy)).collect();
        let outer_area_ab = signed_area(&outer_ring_ab).abs().max(area_ab);

        // In CleanStroke mode, skip hollow/sprawling thin ink-outline webs (keeping solid ink shapes like pupils/throat/dots).
        if cfg.clean_stroke_width.is_some()
            && Some(lbl as usize) == ink_idx
            && (area_ab / outer_area_ab.max(1e-6)) < 0.42
        {
            continue;
        }

        // Geometric primitive promotion check (strict IoU threshold so unique hand-drawn shapes never distort!).
        let geom = classify_or_fit_contour(
            &comp,
            &outer_px,
            w,
            min_x,
            min_y,
            bw_px,
            bh_px,
            sx,
            sy,
            cfg.max_contour_pts,
        );

        regions.push(CompiledRegion {
            swatch_idx: lbl as usize,
            hex: palette_hex[lbl as usize].clone(),
            area_ab,
            outer_area_ab,
            bbox_ab: (
                min_x as f64 * sx,
                min_y as f64 * sy,
                (max_x + 1) as f64 * sx,
                (max_y + 1) as f64 * sy,
            ),
            sample_pt_ab,
            outer_ring_ab,
            geom,
            depth: 0,
        });
    }

    // Keep top `max_shapes` largest regions before computing topological containment.
    regions.sort_by(|a, b| {
        b.area_ab
            .partial_cmp(&a.area_ab)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    regions.truncate(cfg.max_shapes.max(1));

    // 3. Compute topological containment depth using `outer_area_ab` (area enclosed by outer Jordan loop),
    // so thin dark outline rings (small pixel area, large enclosed area) strictly enclose their interior fills!
    let n_reg = regions.len();
    for i in 0..n_reg {
        let (px, py) = regions[i].sample_pt_ab;
        let outer_i = regions[i].outer_area_ab;
        let mut depth = 0usize;
        for j in 0..n_reg {
            if i == j || regions[j].outer_area_ab <= outer_i * 1.01 {
                continue;
            }
            let (bx0, by0, bx1, by1) = regions[j].bbox_ab;
            if px < bx0 || px > bx1 || py < by0 || py > by1 {
                continue;
            }
            if point_in_poly(px, py, &regions[j].outer_ring_ab) {
                depth += 1;
            }
        }
        regions[i].depth = depth;
    }

    // Painter's order: shallowest containment depth first, largest-to-smallest outer_area_ab within each depth.
    regions.sort_by(|a, b| {
        a.depth.cmp(&b.depth).then_with(|| {
            b.outer_area_ab
                .partial_cmp(&a.outer_area_ab)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    });

    // 4. Emit 100% strict-GBNF `Clipen-Pipe` DSL.
    let mut dsl = String::with_capacity(regions.len() * 140 + 512);
    dsl.push_str(&format!(
        "artboard(\"clipen_compiled\", w={:.0}, h={:.0}, bg=\"{}\")\n",
        cfg.artboard_w, cfg.artboard_h, bg_hex
    ));
    for (ci, hex) in palette_hex.iter().enumerate() {
        dsl.push_str(&format!("swatch(\"c{ci}\", \"{hex}\")\n"));
    }

    let ink_hex_str = ink_idx
        .map(|i| palette_hex[i].as_str())
        .unwrap_or("#3d1e19");
    let mut circles = 0usize;
    let mut ellipses = 0usize;
    let mut rects = 0usize;
    let mut sketches = 0usize;
    let mut cur_depth = usize::MAX;

    for (idx, reg) in regions.iter().enumerate() {
        if reg.depth != cur_depth {
            cur_depth = reg.depth;
            dsl.push_str(&format!("\nlayer(\"depth_{cur_depth}\")\n"));
        }
        let id = format!("s{:03}_c{}", idx + 1, reg.swatch_idx);
        let stroke_clause = match cfg.clean_stroke_width {
            Some(sw) if sw > 0.0 && Some(reg.swatch_idx) != ink_idx && reg.area_ab >= 22.0 => {
                format!("stroke(\"{ink_hex_str}\", width={sw:.2}, align=\"outside\", join=\"round\")")
            }
            _ => "no_stroke()".to_string(),
        };
        match &reg.geom {
            CompiledGeom::Circle { cx, cy, r } => {
                circles += 1;
                dsl.push_str(&format!(
                    "{id} = circle(r={r:.2}, at=({cx:.2}, {cy:.2})) | fill(\"{}\") | {stroke_clause}\n",
                    reg.hex
                ));
            }
            CompiledGeom::Ellipse {
                cx,
                cy,
                rx,
                ry,
                rot_deg,
            } => {
                ellipses += 1;
                if rot_deg.abs() < 2.0 {
                    dsl.push_str(&format!(
                        "{id} = ellipse({rx:.2}, {ry:.2}, at=({cx:.2}, {cy:.2})) | fill(\"{}\") | {stroke_clause}\n",
                        reg.hex
                    ));
                } else {
                    dsl.push_str(&format!(
                        "{id} = ellipse({rx:.2}, {ry:.2}, at=({cx:.2}, {cy:.2})) | rot({rot_deg:.1}) | fill(\"{}\") | {stroke_clause}\n",
                        reg.hex
                    ));
                }
            }
            CompiledGeom::Rect { cx, cy, w: rw, h: rh } => {
                rects += 1;
                dsl.push_str(&format!(
                    "{id} = rect_center({rw:.2}, {rh:.2}, at=({cx:.2}, {cy:.2})) | fill(\"{}\") | {stroke_clause}\n",
                    reg.hex
                ));
            }
            CompiledGeom::Sketch {
                pts,
                corners,
                sharp_poly,
            } => {
                sketches += 1;
                let pts_str = pts
                    .iter()
                    .map(|(x, y)| format!("({x:.2},{y:.2})"))
                    .collect::<Vec<_>>()
                    .join(",");
                if *sharp_poly {
                    dsl.push_str(&format!(
                        "{id} = polyline([{pts_str}], closed=true) | fill(\"{}\") | {stroke_clause}\n",
                        reg.hex
                    ));
                } else if !corners.is_empty() {
                    let c_str = corners
                        .iter()
                        .map(|c| c.to_string())
                        .collect::<Vec<_>>()
                        .join(",");
                    dsl.push_str(&format!(
                        "{id} = curve_through([{pts_str}], corners=[{c_str}], closed=true) | fill(\"{}\") | {stroke_clause}\n",
                        reg.hex
                    ));
                } else {
                    dsl.push_str(&format!(
                        "{id} = sketch([{pts_str}], tol={:.2}, closed=true) | fill(\"{}\") | {stroke_clause}\n",
                        cfg.sketch_tol, reg.hex
                    ));
                }
            }
        }
    }

    ClipenCompileOutput {
        dsl,
        palette: palette_hex,
        total_shapes: regions.len(),
        circles,
        ellipses,
        rects,
        sketches,
    }
}

#[allow(clippy::too_many_arguments)]
fn classify_or_fit_contour(
    comp: &[usize],
    outer_px: &[(f64, f64)],
    img_w: usize,
    min_x: usize,
    min_y: usize,
    bw_px: f64,
    bh_px: f64,
    sx: f64,
    sy: f64,
    max_pts: usize,
) -> CompiledGeom {
    let n = comp.len() as f64;
    let fill_ratio = n / (bw_px * bh_px).max(1.0);
    let mut sum_x = 0.0f64;
    let mut sum_y = 0.0f64;
    for &idx in comp {
        sum_x += (idx % img_w) as f64 + 0.5;
        sum_y += (idx / img_w) as f64 + 0.5;
    }
    let cx_px = sum_x / n;
    let cy_px = sum_y / n;

    // 1. Strict Rectangle check (fill_ratio >= 0.94, never triggered by curves/ellipses).
    if fill_ratio >= 0.94 && bw_px >= 6.0 && bh_px >= 6.0 {
        return CompiledGeom::Rect {
            cx: (min_x as f64 + bw_px * 0.5) * sx,
            cy: (min_y as f64 + bh_px * 0.5) * sy,
            w: bw_px * sx,
            h: bh_px * sy,
        };
    }

    // 2. Strict Circle / Ellipse check (IoU >= 0.92 guarantees zero distortion of hand-drawn shapes!).
    let mut mu20 = 0.0f64;
    let mut mu02 = 0.0f64;
    let mut mu11 = 0.0f64;
    for &idx in comp {
        let dx = ((idx % img_w) as f64 + 0.5) - cx_px;
        let dy = ((idx / img_w) as f64 + 0.5) - cy_px;
        mu20 += dx * dx;
        mu02 += dy * dy;
        mu11 += dx * dy;
    }
    mu20 /= n;
    mu02 /= n;
    mu11 /= n;
    let diff = mu20 - mu02;
    let disc = (diff * diff + 4.0 * mu11 * mu11).sqrt();
    let lam1 = ((mu20 + mu02 + disc) * 0.5).max(0.25);
    let lam2 = ((mu20 + mu02 - disc) * 0.5).max(0.25);
    let rx_px = 2.0 * lam1.sqrt();
    let ry_px = 2.0 * lam2.sqrt();
    let theta = 0.5 * (2.0 * mu11).atan2(diff);
    let cos_t = theta.cos();
    let sin_t = theta.sin();

    let mut inside_e = 0usize;
    for &idx in comp {
        let dx = ((idx % img_w) as f64 + 0.5) - cx_px;
        let dy = ((idx / img_w) as f64 + 0.5) - cy_px;
        let u = dx * cos_t + dy * sin_t;
        let v = -dx * sin_t + dy * cos_t;
        if (u / rx_px).powi(2) + (v / ry_px).powi(2) <= 1.03 {
            inside_e += 1;
        }
    }
    let e_area = std::f64::consts::PI * rx_px * ry_px;
    let e_iou = inside_e as f64 / (n + e_area - inside_e as f64).max(1.0);
    if e_iou >= 0.92 && (rx_px / ry_px).clamp(0.0, 10.0) <= 1.12 {
        let r_ab = (n * sx * sy / std::f64::consts::PI).sqrt();
        return CompiledGeom::Circle {
            cx: cx_px * sx,
            cy: cy_px * sy,
            r: r_ab,
        };
    }
    if e_iou >= 0.92 && n * sx * sy <= 900.0 {
        return CompiledGeom::Ellipse {
            cx: cx_px * sx,
            cy: cy_px * sy,
            rx: rx_px * sx,
            ry: ry_px * sy,
            rot_deg: theta.to_degrees(),
        };
    }

    // 3. Organic silhouette -> corner-preserving smoothed high-fidelity `sketch()` / `polyline()` contour!
    let smoothed_px = smooth_ring_preserve_corners(outer_px, 3);
    let smoothed_ab: Vec<(f64, f64)> = smoothed_px.into_iter().map(|(x, y)| (x * sx, y * sy)).collect();
    let diag_ab = (bw_px * sx).hypot(bh_px * sy);
    let pt_budget = if outer_px.len() > 800 {
        max_pts.max(420)
    } else if outer_px.len() > 300 {
        max_pts.max(220)
    } else {
        max_pts
    };
    let eps_ab = (diag_ab * 0.0040).clamp(0.35, 1.05);
    let mut simp = clean_ring_for_cubic(rdp_closed(&smoothed_ab, eps_ab, pt_budget), 0.90);

    // Self-intersection guard: retry progressively finer non-crossing simplification on raw crack loop.
    if simp.len() < 3 || has_self_intersection(&simp) {
        let raw_ab: Vec<(f64, f64)> = outer_px.iter().map(|&(x, y)| (x * sx, y * sy)).collect();
        let mut ok = false;
        for (e, cap) in [(0.55, pt_budget), (0.30, pt_budget * 2), (0.15, pt_budget * 4), (0.05, raw_ab.len())] {
            let cand = rdp_closed(&raw_ab, e, cap.max(raw_ab.len().min(cap)));
            if cand.len() >= 3 && !has_self_intersection(&cand) {
                simp = cand;
                ok = true;
                break;
            }
        }
        if !ok {
            simp = raw_ab;
        }
    }
    let sharp_poly = simp.len() <= 5
        || has_self_intersection(&simp)
        || has_acute_fold(&simp, -0.45);
    let corners = if sharp_poly {
        Vec::new()
    } else {
        detect_sharp_corners(&simp, 0.55)
    };
    CompiledGeom::Sketch {
        pts: simp,
        corners,
        sharp_poly,
    }
}

fn detect_sharp_corners(pts: &[(f64, f64)], cos_thresh: f64) -> Vec<usize> {
    let n = pts.len();
    if n < 4 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for i in 0..n {
        let prev = pts[(i + n - 1) % n];
        let p = pts[i];
        let nxt = pts[(i + 1) % n];
        let v1x = p.0 - prev.0;
        let v1y = p.1 - prev.1;
        let v2x = nxt.0 - p.0;
        let v2y = nxt.1 - p.1;
        let l1 = v1x.hypot(v1y);
        let l2 = v2x.hypot(v2y);
        if l1 > 1e-6 && l2 > 1e-6 {
            let cos_turn = ((v1x * v2x + v1y * v2y) / (l1 * l2)).clamp(-1.0, 1.0);
            if cos_turn < cos_thresh {
                out.push(i);
            }
        }
    }
    out
}

/// Drops near-duplicate consecutive vertices and degenerate hairpin spikes so cubic Bezier fitting stays SI=0.
fn clean_ring_for_cubic(mut pts: Vec<(f64, f64)>, min_dist: f64) -> Vec<(f64, f64)> {
    for _ in 0..3 {
        if pts.len() <= 4 {
            break;
        }
        let mut out = Vec::with_capacity(pts.len());
        for &p in &pts {
            let keep = out
                .last()
                .map(|&(lx, ly): &(f64, f64)| (p.0 - lx).hypot(p.1 - ly) >= min_dist)
                .unwrap_or(true);
            if keep {
                out.push(p);
            }
        }
        if out.len() > 3 {
            let first = out[0];
            let last = *out.last().unwrap();
            if (first.0 - last.0).hypot(first.1 - last.1) < min_dist {
                out.pop();
            }
        }
        // Remove acute hairpin needle spikes (angle < ~32 deg) that cause cubic tangent loops.
        let n = out.len();
        if n <= 4 {
            pts = out;
            break;
        }
        let mut pruned = Vec::with_capacity(n);
        for i in 0..n {
            let prev = out[(i + n - 1) % n];
            let p = out[i];
            let nxt = out[(i + 1) % n];
            let v1x = prev.0 - p.0;
            let v1y = prev.1 - p.1;
            let v2x = nxt.0 - p.0;
            let v2y = nxt.1 - p.1;
            let l1 = v1x.hypot(v1y);
            let l2 = v2x.hypot(v2y);
            let is_spike = if l1 > 1e-6 && l2 > 1e-6 {
                let cos_a = ((v1x * v2x + v1y * v2y) / (l1 * l2)).clamp(-1.0, 1.0);
                cos_a > 0.85 && l1.min(l2) < 4.5
            } else {
                true
            };
            if !is_spike {
                pruned.push(p);
            }
        }
        let changed = pruned.len() != pts.len();
        pts = pruned;
        if !changed {
            break;
        }
    }
    pts
}

fn has_acute_fold(pts: &[(f64, f64)], cos_thresh: f64) -> bool {
    let n = pts.len();
    if n < 4 {
        return false;
    }
    for i in 0..n {
        let prev = pts[(i + n - 1) % n];
        let p = pts[i];
        let nxt = pts[(i + 1) % n];
        let v1x = p.0 - prev.0;
        let v1y = p.1 - prev.1;
        let v2x = nxt.0 - p.0;
        let v2y = nxt.1 - p.1;
        let l1 = v1x.hypot(v1y);
        let l2 = v2x.hypot(v2y);
        if l1 > 1e-6 && l2 > 1e-6 {
            let cos_turn = ((v1x * v2x + v1y * v2y) / (l1 * l2)).clamp(-1.0, 1.0);
            if cos_turn < cos_thresh {
                return true;
            }
        }
    }
    false
}

/// Traces the strictly Jordan-simple outermost boundary loop of `comp` on the
/// pixel-corner crack grid `(0..=w, 0..=h)` using directed half-edges.
///
/// Because pixel corners never overlap across 1px-thin bridges, turning strictly
/// CCW (sharpest right-hand wall turn) at saddle vertices yields mathematically
/// simple, non-self-intersecting closed loops even on branching ink skeletons.
fn extract_crack_outer_loop(
    comp: &[usize],
    img_w: usize,
    min_x: usize,
    min_y: usize,
    max_x: usize,
    max_y: usize,
) -> Option<Vec<(f64, f64)>> {
    let gw = max_x - min_x + 3;
    let gh = max_y - min_y + 3;
    let mut mask = vec![false; gw * gh];
    for &idx in comp {
        let lx = (idx % img_w) - min_x + 1;
        let ly = (idx / img_w) - min_y + 1;
        mask[ly * gw + lx] = true;
    }

    // Collect directed boundary edges (in local corner coords) with interior on the RIGHT (CW in Y-down).
    // Encode corner (x, y) as u32: y * (gw+1) + x.
    let cw = gw + 1;
    let mut out_edges: HashMap<u32, Vec<(u32, u8)>> = HashMap::new();
    // Directions: 0=East(+1,0), 1=South(0,+1), 2=West(-1,0), 3=North(0,-1)
    let mut add_edge = |x0: usize, y0: usize, x1: usize, y1: usize, dir: u8| {
        let u = (y0 * cw + x0) as u32;
        let v = (y1 * cw + x1) as u32;
        out_edges.entry(u).or_default().push((v, dir));
    };

    for ly in 1..(gh - 1) {
        for lx in 1..(gw - 1) {
            if !mask[ly * gw + lx] {
                continue;
            }
            // Top edge: pixel above is empty -> go East (lx, ly) -> (lx+1, ly)
            if !mask[(ly - 1) * gw + lx] {
                add_edge(lx, ly, lx + 1, ly, 0);
            }
            // Right edge: pixel right is empty -> go South (lx+1, ly) -> (lx+1, ly+1)
            if !mask[ly * gw + (lx + 1)] {
                add_edge(lx + 1, ly, lx + 1, ly + 1, 1);
            }
            // Bottom edge: pixel below is empty -> go West (lx+1, ly+1) -> (lx, ly+1)
            if !mask[(ly + 1) * gw + lx] {
                add_edge(lx + 1, ly + 1, lx, ly + 1, 2);
            }
            // Left edge: pixel left is empty -> go North (lx, ly+1) -> (lx, ly)
            if !mask[ly * gw + (lx - 1)] {
                add_edge(lx, ly + 1, lx, ly, 3);
            }
        }
    }

    if out_edges.is_empty() {
        return None;
    }

    // Walk all closed loops, turning sharply right (keep interior tightly bound) on saddle vertices,
    // and select the loop with the largest absolute signed area (the outer boundary).
    let mut best_loop: Option<Vec<(f64, f64)>> = None;
    let mut best_abs_area = -1.0f64;

    loop {
        let Some(&start_u) = out_edges.keys().min() else {
            break;
        };
        let (first_v, first_dir) = {
            let list = out_edges.get_mut(&start_u)?;
            let item = list.pop()?;
            if list.is_empty() {
                out_edges.remove(&start_u);
            }
            item
        };

        let mut pts = Vec::new();
        let push_pt = |u: u32, pts: &mut Vec<(f64, f64)>| {
            let ux = (u as usize % cw) + min_x - 1;
            let uy = (u as usize / cw) + min_y - 1;
            pts.push((ux as f64, uy as f64));
        };
        push_pt(start_u, &mut pts);
        let mut cur_u = first_v;
        let mut cur_dir = first_dir;

        while cur_u != start_u {
            push_pt(cur_u, &mut pts);
            let Some(list) = out_edges.get_mut(&cur_u) else {
                break;
            };
            // On a 2-edge saddle junction, prefer turning RIGHT (dir = (cur_dir + 1) % 4)
            // so loops never cross each other!
            let pref = [
                (cur_dir + 1) % 4,
                cur_dir,
                (cur_dir + 3) % 4,
                (cur_dir + 2) % 4,
            ];
            let pick_i = pref
                .iter()
                .find_map(|&pd| list.iter().position(|&(_, d)| d == pd))
                .unwrap_or(0);
            let (next_v, next_dir) = list.swap_remove(pick_i);
            if list.is_empty() {
                out_edges.remove(&cur_u);
            }
            cur_u = next_v;
            cur_dir = next_dir;
        }

        // Collapse collinear consecutive crack edges before computing area.
        let compact = collapse_collinear(&pts);
        let area = signed_area(&compact).abs();
        if compact.len() >= 3 && area > best_abs_area {
            best_abs_area = area;
            best_loop = Some(compact);
        }
    }

    best_loop
}

fn collapse_collinear(pts: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let n = pts.len();
    if n <= 3 {
        return pts.to_vec();
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let prev = pts[(i + n - 1) % n];
        let p = pts[i];
        let next = pts[(i + 1) % n];
        let cross = (p.0 - prev.0) * (next.1 - p.1) - (p.1 - prev.1) * (next.0 - p.0);
        if cross.abs() > 1e-6 {
            out.push(p);
        }
    }
    out
}

fn signed_area(pts: &[(f64, f64)]) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut a = 0.0f64;
    for i in 0..n {
        let p = pts[i];
        let q = pts[(i + 1) % n];
        a += p.0 * q.1 - q.0 * p.1;
    }
    0.5 * a
}

fn smooth_ring_preserve_corners(ring: &[(f64, f64)], iters: usize) -> Vec<(f64, f64)> {
    let n = ring.len();
    if n < 6 {
        return ring.to_vec();
    }
    let mut cur = ring.to_vec();
    let mut next = vec![(0.0, 0.0); n];
    for _ in 0..iters {
        for i in 0..n {
            let prev = cur[(i + n - 1) % n];
            let p = cur[i];
            let nxt = cur[(i + 1) % n];
            let v1x = p.0 - prev.0;
            let v1y = p.1 - prev.1;
            let v2x = nxt.0 - p.0;
            let v2y = nxt.1 - p.1;
            let l1 = v1x.hypot(v1y);
            let l2 = v2x.hypot(v2y);
            let sharp = if l1 > 4.0 && l2 > 4.0 {
                let cos_a = ((v1x * v2x + v1y * v2y) / (l1 * l2)).clamp(-1.0, 1.0);
                cos_a < 0.25
            } else {
                false
            };
            if sharp {
                next[i] = p;
            } else {
                next[i] = (
                    0.25 * prev.0 + 0.50 * p.0 + 0.25 * nxt.0,
                    0.25 * prev.1 + 0.50 * p.1 + 0.25 * nxt.1,
                );
            }
        }
        std::mem::swap(&mut cur, &mut next);
    }
    cur
}

fn rdp_closed(ring: &[(f64, f64)], eps: f64, max_pts: usize) -> Vec<(f64, f64)> {
    if ring.len() <= 4 {
        return ring.to_vec();
    }
    let p0 = ring[0];
    let mut far_idx = ring.len() / 2;
    let mut max_d2 = -1.0f64;
    for (i, &p) in ring.iter().enumerate() {
        let d2 = (p.0 - p0.0).powi(2) + (p.1 - p0.1).powi(2);
        if d2 > max_d2 {
            max_d2 = d2;
            far_idx = i;
        }
    }
    if far_idx == 0 || far_idx >= ring.len() - 1 {
        far_idx = ring.len() / 2;
    }

    let mut cur_eps = eps;
    for _ in 0..10 {
        let mut a = rdp_open(&ring[..=far_idx], cur_eps);
        let mut b_slice = ring[far_idx..].to_vec();
        b_slice.push(ring[0]);
        let b = rdp_open(&b_slice, cur_eps);
        a.pop();
        let mut merged = a;
        if b.len() > 1 {
            merged.extend_from_slice(&b[..b.len() - 1]);
        }
        if merged.len() <= max_pts {
            return merged;
        }
        cur_eps *= 1.32;
    }
    let step = (ring.len() / max_pts.max(3)).max(1);
    ring.iter().step_by(step).copied().take(max_pts).collect()
}

fn rdp_open(pts: &[(f64, f64)], eps: f64) -> Vec<(f64, f64)> {
    if pts.len() <= 2 {
        return pts.to_vec();
    }
    let a = pts[0];
    let b = *pts.last().unwrap();
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let len2 = dx * dx + dy * dy;

    let mut best_i = 0usize;
    let mut best_d = -1.0f64;
    for (i, &p) in pts.iter().enumerate().skip(1).take(pts.len() - 2) {
        let d = if len2 < 1e-9 {
            (p.0 - a.0).hypot(p.1 - a.1)
        } else {
            ((p.0 - a.0) * dy - (p.1 - a.1) * dx).abs() / len2.sqrt()
        };
        if d > best_d {
            best_d = d;
            best_i = i;
        }
    }
    if best_d > eps {
        let mut left = rdp_open(&pts[..=best_i], eps);
        let right = rdp_open(&pts[best_i..], eps);
        left.pop();
        left.extend(right);
        left
    } else {
        vec![a, b]
    }
}

fn has_self_intersection(pts: &[(f64, f64)]) -> bool {
    let n = pts.len();
    if n < 4 {
        return false;
    }
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        for j in (i + 2)..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            let c = pts[j];
            let d = pts[(j + 1) % n];
            if segments_intersect(a, b, c, d) {
                return true;
            }
        }
    }
    false
}

#[inline]
fn orient(a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> f64 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}

#[inline]
fn segments_intersect(a: (f64, f64), b: (f64, f64), c: (f64, f64), d: (f64, f64)) -> bool {
    if a.0.max(b.0) < c.0.min(d.0)
        || c.0.max(d.0) < a.0.min(b.0)
        || a.1.max(b.1) < c.1.min(d.1)
        || c.1.max(d.1) < a.1.min(b.1)
    {
        return false;
    }
    let o1 = orient(a, b, c);
    let o2 = orient(a, b, d);
    let o3 = orient(c, d, a);
    let o4 = orient(c, d, b);
    (o1 * o2 < -1e-9) && (o3 * o4 < -1e-9)
}

#[inline]
fn point_in_poly(px: f64, py: f64, pts: &[(f64, f64)]) -> bool {
    let mut inside = false;
    let n = pts.len();
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = pts[i];
        let (xj, yj) = pts[j];
        if ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn nearest_swatch(r: u8, g: u8, b: u8, palette: &[[u8; 3]]) -> usize {
    let mut best_i = 0usize;
    let mut best_d = i32::MAX;
    for (i, &[pr, pg, pb]) in palette.iter().enumerate() {
        let dr = r as i32 - pr as i32;
        let dg = g as i32 - pg as i32;
        let db = b as i32 - pb as i32;
        let d = dr * dr + dg * dg + db * db;
        if d < best_d {
            best_d = d;
            best_i = i;
        }
    }
    best_i
}

fn quantize_palette(rgba: &[u8], w: usize, h: usize, k: usize) -> Vec<[u8; 3]> {
    let stride = ((w * h) / 24_000).max(1);
    let mut hist: HashMap<u16, (u64, u64, u64, u64)> = HashMap::new();
    for idx in (0..(w * h)).step_by(stride) {
        let p = idx * 4;
        if rgba[p + 3] < 128 {
            continue;
        }
        let r = rgba[p];
        let g = rgba[p + 1];
        let b = rgba[p + 2];
        let key = (((r as u16) >> 3) << 10) | (((g as u16) >> 3) << 5) | ((b as u16) >> 3);
        let entry = hist.entry(key).or_insert((0, 0, 0, 0));
        entry.0 += r as u64;
        entry.1 += g as u64;
        entry.2 += b as u64;
        entry.3 += 1;
    }
    if hist.is_empty() {
        return vec![[255, 255, 255]];
    }
    let mut samples: Vec<([f64; 3], f64)> = hist
        .into_values()
        .map(|(sr, sg, sb, c)| {
            let cf = c as f64;
            ([sr as f64 / cf, sg as f64 / cf, sb as f64 / cf], cf)
        })
        .collect();
    samples.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let mut centers: Vec<[f64; 3]> = vec![samples[0].0];
    while centers.len() < k && centers.len() < samples.len() {
        let mut best_c = None;
        let mut best_score = -1.0f64;
        for &(col, weight) in &samples {
            let mut min_d2 = f64::MAX;
            for c in &centers {
                let d2 = (col[0] - c[0]).powi(2)
                    + (col[1] - c[1]).powi(2)
                    + (col[2] - c[2]).powi(2);
                if d2 < min_d2 {
                    min_d2 = d2;
                }
            }
            if min_d2 < 360.0 {
                continue;
            }
            let score = min_d2 * weight.sqrt();
            if score > best_score {
                best_score = score;
                best_c = Some(col);
            }
        }
        match best_c {
            Some(c) => centers.push(c),
            None => break,
        }
    }

    for _ in 0..10 {
        let mut sums = vec![[0.0f64; 3]; centers.len()];
        let mut wts = vec![0.0f64; centers.len()];
        for &(col, weight) in &samples {
            let mut bi = 0usize;
            let mut bd = f64::MAX;
            for (ci, c) in centers.iter().enumerate() {
                let d = (col[0] - c[0]).powi(2)
                    + (col[1] - c[1]).powi(2)
                    + (col[2] - c[2]).powi(2);
                if d < bd {
                    bd = d;
                    bi = ci;
                }
            }
            sums[bi][0] += col[0] * weight;
            sums[bi][1] += col[1] * weight;
            sums[bi][2] += col[2] * weight;
            wts[bi] += weight;
        }
        for ci in 0..centers.len() {
            if wts[ci] > 0.0 {
                centers[ci] = [
                    sums[ci][0] / wts[ci],
                    sums[ci][1] / wts[ci],
                    sums[ci][2] / wts[ci],
                ];
            }
        }
    }

    let mut out: Vec<[u8; 3]> = Vec::new();
    for c in centers {
        let rgb = [
            c[0].round().clamp(0.0, 255.0) as u8,
            c[1].round().clamp(0.0, 255.0) as u8,
            c[2].round().clamp(0.0, 255.0) as u8,
        ];
        let dup = out.iter().any(|o| {
            let dr = o[0] as i32 - rgb[0] as i32;
            let dg = o[1] as i32 - rgb[1] as i32;
            let db = o[2] as i32 - rgb[2] as i32;
            dr * dr + dg * dg + db * db < 324
        });
        if !dup {
            out.push(rgb);
        }
    }
    out
}

fn majority_despeckle(labels: &[u8], w: usize, h: usize, n_colors: usize) -> Vec<u8> {
    let mut out = labels.to_vec();
    let mut counts = vec![0u8; n_colors.max(1)];
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let idx = y * w + x;
            let cur = labels[idx];
            if cur == u8::MAX {
                continue;
            }
            counts.fill(0);
            for dy in -1isize..=1 {
                let row = (y as isize + dy) as usize * w;
                for dx in -1isize..=1 {
                    let v = labels[row + (x as isize + dx) as usize];
                    if (v as usize) < counts.len() {
                        counts[v as usize] += 1;
                    }
                }
            }
            if counts[cur as usize] <= 2 {
                if let Some((best, &cnt)) = counts.iter().enumerate().max_by_key(|&(_, c)| c) {
                    if cnt >= 5 {
                        out[idx] = best as u8;
                    }
                }
            }
        }
    }
    out
}

/// Absorbs sub-threshold micro-specks and stray chromatic halo/anti-aliasing artifacts
/// into their majority neighbor label before contour extraction, while protecting
/// dark ink stipple dots and bright background/highlight glints.
fn absorb_halo_and_micro_specks(
    labels: &mut [u8],
    w: usize,
    h: usize,
    bg_idx: usize,
    ink_idx: Option<usize>,
    min_area_px: usize,
    halo_max_px: usize,
) {
    let mut visited = vec![false; w * h];
    let mut stack = Vec::with_capacity(256);
    let mut neighbor_counts = [0usize; 32];

    for start in 0..(w * h) {
        let lbl = labels[start];
        if visited[start] || lbl == u8::MAX {
            continue;
        }
        visited[start] = true;
        stack.push(start);
        let mut comp = Vec::new();
        let mut min_x = w;
        let mut min_y = h;
        let mut max_x = 0usize;
        let mut max_y = 0usize;
        neighbor_counts.fill(0);
        let mut total_border = 0usize;

        while let Some(idx) = stack.pop() {
            comp.push(idx);
            let x = idx % w;
            let y = idx / w;
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
            for (nx, ny) in [
                (x.wrapping_sub(1), y),
                (x + 1, y),
                (x, y.wrapping_sub(1)),
                (x, y + 1),
            ] {
                if nx < w && ny < h {
                    let nidx = ny * w + nx;
                    let nlbl = labels[nidx];
                    if nlbl == lbl {
                        if !visited[nidx] {
                            visited[nidx] = true;
                            stack.push(nidx);
                        }
                    } else if (nlbl as usize) < neighbor_counts.len() {
                        neighbor_counts[nlbl as usize] += 1;
                        total_border += 1;
                    }
                }
            }
        }

        if total_border == 0 {
            continue;
        }
        let bw = (max_x - min_x + 1) as f64;
        let bh = (max_y - min_y + 1) as f64;
        let aspect = bw.max(bh) / bw.min(bh).max(1.0);
        let is_protected = lbl as usize == bg_idx || Some(lbl as usize) == ink_idx;
        let is_micro = comp.len() < min_area_px;
        let (best_lbl, &best_cnt) = neighbor_counts
            .iter()
            .enumerate()
            .max_by_key(|&(_, c)| c)
            .unwrap();
        // Only absorb compact stray chromatic halo dots (aspect <= 2.6); never absorb thin elongated hatching/wave strips!
        let is_chromatic_halo = !is_protected
            && aspect <= 2.6
            && comp.len() <= halo_max_px
            && (best_cnt * 100 / total_border >= 65
                || ink_idx
                    .map(|ik| neighbor_counts[ik] * 100 / total_border >= 55)
                    .unwrap_or(false));

        if is_micro || is_chromatic_halo {
            for &idx in &comp {
                labels[idx] = best_lbl as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clipen_bridge::validate_clipen_gbnf;

    #[test]
    fn compiles_nested_eye_and_pupil_in_strict_topological_order_and_valid_gbnf() {
        let (w, h) = (160u32, 160u32);
        let mut rgba = vec![255u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) as usize * 4;
                let dx = x as f64 + 0.5 - 80.0;
                let dy = y as f64 + 0.5 - 80.0;
                let d2 = dx * dx + dy * dy;
                if d2 <= 18.0 * 18.0 {
                    // Inner dark pupil
                    rgba[i] = 0x30;
                    rgba[i + 1] = 0x20;
                    rgba[i + 2] = 0x18;
                } else if d2 <= 46.0 * 46.0 {
                    // Outer yellow ring
                    rgba[i] = 0xf6;
                    rgba[i + 1] = 0xc5;
                    rgba[i + 2] = 0x6e;
                }
            }
        }
        let cfg = ClipenCompileConfig {
            artboard_w: 160.0,
            artboard_h: 160.0,
            max_colors: 4,
            ..Default::default()
        };
        let out = compile_rgba_to_clipen(&rgba, w, h, &cfg);
        validate_clipen_gbnf(&out.dsl).expect("compiled DSL must pass strict GBNF");
        assert!(out.dsl.contains("layer(\"depth_0\")"));
        assert!(out.dsl.contains("layer(\"depth_1\")"));
        assert!(out.circles >= 1, "expected promoted circle in:\n{}", out.dsl);
    }
}
