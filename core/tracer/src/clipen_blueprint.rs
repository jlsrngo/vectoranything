//! Pure-Rust Structural Blueprint Extractor for Engine v2 (`Clipen-Pipe`).
//!
//! Measures exact artboard-space geometry directly from raster RGBA pixels BEFORE
//! calling the Vision-Language "Brain", so the VLM does not have to eyeball raw
//! `(x, y, r, w, h)` numbers from compressed vision tokens:
//! - Extracts clean quantized palette swatches (identifying `bg` and `ink`).
//! - Segments connected color regions and classifies exact geometric primitives
//!   (`Circle`, `Ellipse`, `Rect`, or RDP-simplified `Contour` keypoints).
//! - Emits a compact, token-efficient structural blueprint table ready for injection
//!   into the VLM prompt alongside the raster image.

use std::collections::HashMap;

/// Detected geometric primitive type for a measured raster region.
#[derive(Debug, Clone, PartialEq)]
pub enum BlueprintShape {
    Circle {
        cx: f64,
        cy: f64,
        r: f64,
        fit_iou: f64,
    },
    Ellipse {
        cx: f64,
        cy: f64,
        rx: f64,
        ry: f64,
        rot_deg: f64,
        fit_iou: f64,
    },
    Rect {
        cx: f64,
        cy: f64,
        w: f64,
        h: f64,
        fill_ratio: f64,
    },
    Contour {
        keypoints: Vec<(f64, f64)>,
    },
}

/// One measured region in artboard coordinates.
#[derive(Debug, Clone)]
pub struct BlueprintRegion {
    pub id: usize,
    pub hex: String,
    pub area_artboard: f64,
    pub bbox: (f64, f64, f64, f64),
    pub centroid: (f64, f64),
    pub shape: BlueprintShape,
}

/// Complete measured structural blueprint of an artboard image.
#[derive(Debug, Clone)]
pub struct ClipenBlueprint {
    pub artboard_w: f64,
    pub artboard_h: f64,
    pub bg_hex: String,
    pub ink_hex: Option<String>,
    pub palette: Vec<String>,
    pub regions: Vec<BlueprintRegion>,
}

impl ClipenBlueprint {
    /// Formats the measured blueprint as a concise, deterministic prompt block
    /// that grounds VLM coordinate predictions to sub-pixel accuracy.
    pub fn to_prompt_text(&self) -> String {
        let mut out = String::with_capacity(self.regions.len() * 96 + 256);
        out.push_str(&format!(
            "MEASURED BLUEPRINT (artboard {:.0}x{:.0}, bg=\"{}\"",
            self.artboard_w, self.artboard_h, self.bg_hex
        ));
        if let Some(ink) = &self.ink_hex {
            out.push_str(&format!(", ink=\"{ink}\""));
        }
        out.push_str("):\n");
        out.push_str("PALETTE: ");
        out.push_str(&self.palette.join(", "));
        out.push('\n');
        out.push_str("REGIONS (exact measured coordinates; use directly for Clipen-Pipe primitives):\n");

        for reg in &self.regions {
            let (x0, y0, x1, y1) = reg.bbox;
            match &reg.shape {
                BlueprintShape::Circle { cx, cy, r, .. } => {
                    out.push_str(&format!(
                        "R{:02} {} circle(r={:.1}, at=({:.1}, {:.1})) area={:.0}\n",
                        reg.id, reg.hex, r, cx, cy, reg.area_artboard
                    ));
                }
                BlueprintShape::Ellipse {
                    cx,
                    cy,
                    rx,
                    ry,
                    rot_deg,
                    ..
                } => {
                    if rot_deg.abs() < 4.0 {
                        out.push_str(&format!(
                            "R{:02} {} ellipse({:.1}, {:.1}, at=({:.1}, {:.1})) area={:.0}\n",
                            reg.id, reg.hex, rx, ry, cx, cy, reg.area_artboard
                        ));
                    } else {
                        out.push_str(&format!(
                            "R{:02} {} ellipse({:.1}, {:.1}, at=({:.1}, {:.1})) | rot({:.1}) area={:.0}\n",
                            reg.id, reg.hex, rx, ry, cx, cy, rot_deg, reg.area_artboard
                        ));
                    }
                }
                BlueprintShape::Rect { cx, cy, w, h, .. } => {
                    out.push_str(&format!(
                        "R{:02} {} rect_center({:.1}, {:.1}, at=({:.1}, {:.1})) area={:.0}\n",
                        reg.id, reg.hex, w, h, cx, cy, reg.area_artboard
                    ));
                }
                BlueprintShape::Contour { keypoints } => {
                    let pts = keypoints
                        .iter()
                        .map(|(x, y)| format!("({:.1},{:.1})", x, y))
                        .collect::<Vec<_>>()
                        .join(",");
                    out.push_str(&format!(
                        "R{:02} {} bbox=({:.1},{:.1}..{:.1},{:.1}) area={:.0} sketch([{}], tol=0.6, closed=true)\n",
                        reg.id, reg.hex, x0, y0, x1, y1, reg.area_artboard, pts
                    ));
                }
            }
        }
        out
    }
}

/// Extracts a measured structural blueprint directly from `rgba` pixels.
///
/// - `max_colors`: number of quantized palette clusters (recommended `6..=12`).
/// - `max_regions`: maximum number of regions emitted, ordered largest-first.
pub fn extract_clipen_blueprint(
    rgba: &[u8],
    width: u32,
    height: u32,
    artboard_w: f64,
    artboard_h: f64,
    max_colors: usize,
    max_regions: usize,
) -> ClipenBlueprint {
    let empty = ClipenBlueprint {
        artboard_w,
        artboard_h,
        bg_hex: "#ffffff".to_string(),
        ink_hex: None,
        palette: vec!["#ffffff".to_string()],
        regions: Vec::new(),
    };
    let (w, h) = (width as usize, height as usize);
    if w < 4 || h < 4 || rgba.len() < w * h * 4 {
        return empty;
    }

    let k = max_colors.clamp(2, 16);
    let palette_rgb = quantize_palette_kmeans(rgba, w, h, k);
    if palette_rgb.is_empty() {
        return empty;
    }
    let palette_hex: Vec<String> = palette_rgb
        .iter()
        .map(|&[r, g, b]| format!("#{r:02x}{g:02x}{b:02x}"))
        .collect();

    // Assign every opaque pixel to its nearest palette swatch; transparent -> u8::MAX.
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

    // Light 3x3 majority despeckle so single-pixel anti-aliasing specks do not fragment regions.
    let clean_labels = majority_filter_3x3(&labels, w, h, palette_rgb.len());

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
        .filter(|&(_, &[r, g, b])| luma(r, g, b) < 72.0)
        .min_by(|&(_, a), &(_, b)| {
            luma(a[0], a[1], a[2])
                .partial_cmp(&luma(b[0], b[1], b[2]))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(idx, _)| idx);
    let ink_hex = ink_idx.map(|i| palette_hex[i].clone());

    // Connected components per palette label.
    let sx = artboard_w / w as f64;
    let sy = artboard_h / h as f64;
    let min_area_px = ((w * h) as f64 * 0.00055).max(20.0) as usize;

    let mut visited = vec![false; w * h];
    let mut stack = Vec::with_capacity(512);
    let mut regions: Vec<BlueprintRegion> = Vec::new();

    for start in 0..(w * h) {
        let lbl = clean_labels[start];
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
                    if !visited[nidx] && clean_labels[nidx] == lbl {
                        visited[nidx] = true;
                        stack.push(nidx);
                    }
                }
            }
        }

        if comp.len() < min_area_px {
            continue;
        }
        // Skip the large outer background canvas region itself (keep enclosed bg-colored shapes like eyes/teeth/clouds!).
        if lbl as usize == bg_idx && touches_border && comp.len() > (w * h) / 14 {
            continue;
        }

        let area_ab = comp.len() as f64 * sx * sy;
        let bw_px = (max_x - min_x + 1) as f64;
        let bh_px = (max_y - min_y + 1) as f64;
        let mut sum_x = 0.0f64;
        let mut sum_y = 0.0f64;
        for &idx in &comp {
            sum_x += (idx % w) as f64 + 0.5;
            sum_y += (idx / w) as f64 + 0.5;
        }
        let n = comp.len() as f64;
        let cx_px = sum_x / n;
        let cy_px = sum_y / n;

        // Second central moments for ellipse fitting.
        let mut mu20 = 0.0f64;
        let mut mu02 = 0.0f64;
        let mut mu11 = 0.0f64;
        for &idx in &comp {
            let dx = ((idx % w) as f64 + 0.5) - cx_px;
            let dy = ((idx / w) as f64 + 0.5) - cy_px;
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

        // Compute true ellipse IoU against the component pixels.
        let mut inside_ellipse = 0usize;
        for &idx in &comp {
            let dx = ((idx % w) as f64 + 0.5) - cx_px;
            let dy = ((idx / w) as f64 + 0.5) - cy_px;
            let u = dx * cos_t + dy * sin_t;
            let v = -dx * sin_t + dy * cos_t;
            if (u / rx_px).powi(2) + (v / ry_px).powi(2) <= 1.04 {
                inside_ellipse += 1;
            }
        }
        let ellipse_area = std::f64::consts::PI * rx_px * ry_px;
        let ellipse_union = (n + ellipse_area - inside_ellipse as f64).max(1.0);
        let ellipse_iou = inside_ellipse as f64 / ellipse_union;
        let fill_ratio = n / (bw_px * bh_px).max(1.0);

        let shape = if fill_ratio >= 0.90 && bw_px >= 6.0 && bh_px >= 6.0 {
            BlueprintShape::Rect {
                cx: (min_x as f64 + max_x as f64 + 1.0) * 0.5 * sx,
                cy: (min_y as f64 + max_y as f64 + 1.0) * 0.5 * sy,
                w: bw_px * sx,
                h: bh_px * sy,
                fill_ratio,
            }
        } else if ellipse_iou >= 0.88 && (rx_px / ry_px).clamp(0.0, 10.0) <= 1.14 {
            let r_ab = (n * sx * sy / std::f64::consts::PI).sqrt();
            BlueprintShape::Circle {
                cx: cx_px * sx,
                cy: cy_px * sy,
                r: r_ab,
                fit_iou: ellipse_iou,
            }
        } else if ellipse_iou >= 0.86 {
            BlueprintShape::Ellipse {
                cx: cx_px * sx,
                cy: cy_px * sy,
                rx: rx_px * sx,
                ry: ry_px * sy,
                rot_deg: theta.to_degrees(),
                fit_iou: ellipse_iou,
            }
        } else {
            let contour_px = extract_outer_contour(&comp, w, min_x, min_y, max_x, max_y);
            let smooth_px = smooth_closed_ring(&contour_px, 2);
            let eps_px = (bw_px.hypot(bh_px) * 0.011).clamp(0.85, 2.2);
            let simp = rdp_closed(&smooth_px, eps_px, 36);
            let keypoints: Vec<(f64, f64)> = simp
                .into_iter()
                .map(|(x, y)| (x * sx, y * sy))
                .collect();
            BlueprintShape::Contour { keypoints }
        };

        regions.push(BlueprintRegion {
            id: 0,
            hex: palette_hex[lbl as usize].clone(),
            area_artboard: area_ab,
            bbox: (
                min_x as f64 * sx,
                min_y as f64 * sy,
                (max_x + 1) as f64 * sx,
                (max_y + 1) as f64 * sy,
            ),
            centroid: (cx_px * sx, cy_px * sy),
            shape,
        });
    }

    regions.sort_by(|a, b| {
        b.area_artboard
            .partial_cmp(&a.area_artboard)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    regions.truncate(max_regions.max(1));
    for (i, reg) in regions.iter_mut().enumerate() {
        reg.id = i + 1;
    }

    ClipenBlueprint {
        artboard_w,
        artboard_h,
        bg_hex,
        ink_hex,
        palette: palette_hex,
        regions,
    }
}

fn luma(r: u8, g: u8, b: u8) -> f64 {
    0.299 * r as f64 + 0.587 * g as f64 + 0.114 * b as f64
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

/// Deterministic farthest-point seeding + 8-iteration k-means quantization in pure Rust.
fn quantize_palette_kmeans(rgba: &[u8], w: usize, h: usize, k: usize) -> Vec<[u8; 3]> {
    let stride = ((w * h) / 12_000).max(1);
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
        return Vec::new();
    }

    let mut samples: Vec<([f64; 3], f64)> = hist
        .into_values()
        .map(|(sr, sg, sb, c)| {
            let cf = c as f64;
            ([sr as f64 / cf, sg as f64 / cf, sb as f64 / cf], cf)
        })
        .collect();
    samples.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    // Seed 1: highest-weight color; remaining seeds: max(min_dist^2 * sqrt(weight)).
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
            if min_d2 < 320.0 {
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

    for _ in 0..8 {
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

    // Deduplicate any centers that converged within RGB distance 18.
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

fn majority_filter_3x3(labels: &[u8], w: usize, h: usize, n_colors: usize) -> Vec<u8> {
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

/// Traces the outer boundary ring of a connected component using Moore-neighbor tracing.
fn extract_outer_contour(
    comp: &[usize],
    img_w: usize,
    min_x: usize,
    min_y: usize,
    max_x: usize,
    max_y: usize,
) -> Vec<(f64, f64)> {
    let gw = max_x - min_x + 3;
    let gh = max_y - min_y + 3;
    let mut mask = vec![false; gw * gh];
    let mut start_x = gw;
    let mut start_y = gh;
    for &idx in comp {
        let lx = (idx % img_w) - min_x + 1;
        let ly = (idx / img_w) - min_y + 1;
        mask[ly * gw + lx] = true;
        if ly < start_y || (ly == start_y && lx < start_x) {
            start_x = lx;
            start_y = ly;
        }
    }
    if start_x >= gw {
        return Vec::new();
    }

    // 8-neighborhood clockwise starting from West.
    const DIRS: [(isize, isize); 8] = [
        (-1, 0),
        (-1, -1),
        (0, -1),
        (1, -1),
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
    ];

    let mut pts = Vec::new();
    let (mut cx, mut cy) = (start_x, start_y);
    let mut back_dir = 0usize; // entered from West (guaranteed empty since start is top-leftmost)
    let max_steps = (gw + gh) * 8 + 64;

    for _ in 0..max_steps {
        pts.push((
            (cx + min_x - 1) as f64 + 0.5,
            (cy + min_y - 1) as f64 + 0.5,
        ));
        let mut found = None;
        for step in 1..=8 {
            let d = (back_dir + step) % 8;
            let nx = (cx as isize + DIRS[d].0) as usize;
            let ny = (cy as isize + DIRS[d].1) as usize;
            if mask[ny * gw + nx] {
                found = Some((nx, ny, (d + 4) % 8));
                break;
            }
        }
        let Some((nx, ny, nb)) = found else {
            break;
        };
        if nx == start_x && ny == start_y && pts.len() >= 3 {
            break;
        }
        cx = nx;
        cy = ny;
        back_dir = nb;
    }
    pts
}

/// Removes 1px staircase jitter from a Moore-traced closed ring while preserving sharp corners.
fn smooth_closed_ring(ring: &[(f64, f64)], iters: usize) -> Vec<(f64, f64)> {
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
            let sharp = if l1 > 1e-6 && l2 > 1e-6 {
                let cos_a = ((v1x * v2x + v1y * v2y) / (l1 * l2)).clamp(-1.0, 1.0);
                cos_a < 0.35 // sharp corner (> ~70 deg turn)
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

/// Closed-ring Ramer-Douglas-Peucker simplification capped at `max_pts` vertices.
fn rdp_closed(ring: &[(f64, f64)], eps: f64, max_pts: usize) -> Vec<(f64, f64)> {
    if ring.len() <= 4 {
        return ring.to_vec();
    }
    // Split ring at the two farthest vertices so RDP stays symmetric.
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
    for _ in 0..8 {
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
        cur_eps *= 1.38;
    }
    // Uniform stride fallback if still above cap.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_exact_circle_and_rect_in_artboard_coords() {
        let (w, h) = (200u32, 200u32);
        let mut rgba = vec![255u8; (w * h * 4) as usize];
        // Red circle at (60, 70) r=28
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) as usize * 4;
                let dx = x as f64 + 0.5 - 60.0;
                let dy = y as f64 + 0.5 - 70.0;
                if dx * dx + dy * dy <= 28.0 * 28.0 {
                    rgba[i] = 0xdf;
                    rgba[i + 1] = 0x50;
                    rgba[i + 2] = 0x29;
                } else if (120..176).contains(&x) && (110..162).contains(&y) {
                    rgba[i] = 0x48;
                    rgba[i + 1] = 0x5f;
                    rgba[i + 2] = 0xc7;
                }
            }
        }
        let bp = extract_clipen_blueprint(&rgba, w, h, 200.0, 200.0, 4, 10);
        let has_circle = bp.regions.iter().any(|r| match r.shape {
            BlueprintShape::Circle { cx, cy, r: rad, .. } => {
                (cx - 60.0).abs() < 1.5 && (cy - 70.0).abs() < 1.5 && (rad - 28.0).abs() < 1.5
            }
            _ => false,
        });
        let has_rect = bp.regions.iter().any(|r| match r.shape {
            BlueprintShape::Rect { cx, cy, w: rw, h: rh, .. } => {
                (cx - 148.0).abs() < 1.5
                    && (cy - 136.0).abs() < 1.5
                    && (rw - 56.0).abs() < 2.0
                    && (rh - 52.0).abs() < 2.0
            }
            _ => false,
        });
        assert!(has_circle, "expected circle in blueprint: {:?}", bp.regions);
        assert!(has_rect, "expected rect in blueprint: {:?}", bp.regions);
        assert!(bp.to_prompt_text().contains("circle(r="));
    }
}
