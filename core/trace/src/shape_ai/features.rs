//! Rotation- and start-point-invariant outline features for the tiny shape classifier MLP.

use std::f64::consts::PI;

use geom::{ParamCurve, Point, SubPath};

/// Number of input features fed to the shape MLP.
pub const N_FEAT: usize = 40;
/// Equal-arc-length resampling count around a closed outline.
pub const N_SAMPLES: usize = 64;
/// Number of DFT harmonic magnitudes taken for each periodic signature (`k = 1..=16`).
const N_HARMONICS: usize = 16;
/// Points sampled per curve segment (matches `shapes::recognise_with_rapikan`).
const SAMPLES_PER_SEG: usize = 24;

/// Computes a 40-element feature vector describing a closed `SubPath`.
///
/// Returns `None` if the subpath is open, has fewer than 2 anchors, contains non-finite
/// coordinates, has area `< 20 px²`, or bounding box largest side `< 6 px`.
pub fn outline_features(sp: &SubPath) -> Option<[f32; N_FEAT]> {
    if !sp.closed || sp.anchors.len() < 2 {
        return None;
    }
    let seg_count = sp.segment_count();
    if seg_count == 0 {
        return None;
    }

    let mut dense = Vec::with_capacity(seg_count * SAMPLES_PER_SEG);
    let mut line_seg_count = 0usize;
    let mut total_seg_len = 0.0f64;
    let mut line_seg_len = 0.0f64;

    for i in 0..seg_count {
        let seg = sp.segment(i);
        let is_line = sp.segment_is_line(i);
        if is_line {
            line_seg_count += 1;
        }
        let mut prev = seg.eval(0.0);
        if !prev.x.is_finite() || !prev.y.is_finite() {
            return None;
        }
        dense.push(prev);
        let mut seg_len = 0.0f64;
        for k in 1..SAMPLES_PER_SEG {
            let p = seg.eval(k as f64 / SAMPLES_PER_SEG as f64);
            if !p.x.is_finite() || !p.y.is_finite() {
                return None;
            }
            seg_len += prev.distance(p);
            dense.push(p);
            prev = p;
        }
        let end = seg.eval(1.0);
        if !end.x.is_finite() || !end.y.is_finite() {
            return None;
        }
        seg_len += prev.distance(end);
        total_seg_len += seg_len;
        if is_line {
            line_seg_len += seg_len;
        }
    }

    if dense.len() < 8 {
        return None;
    }

    let (min_x, max_x, min_y, max_y) = dense.iter().fold(
        (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY),
        |acc, p| (acc.0.min(p.x), acc.1.max(p.x), acc.2.min(p.y), acc.3.max(p.y)),
    );
    let size_px = (max_x - min_x).max(max_y - min_y);
    if !size_px.is_finite() || size_px < 6.0 {
        return None;
    }

    let (raw_area, _) = polygon_area_centroid(&dense);
    if !raw_area.is_finite() || raw_area < 20.0 {
        return None;
    }

    let resampled = resample_closed(&dense, N_SAMPLES)?;
    let (area, centroid) = polygon_area_centroid(&resampled);
    if !area.is_finite() || area < 1e-6 {
        return None;
    }
    let scale = area.sqrt();

    let norm: Vec<Point> = resampled
        .iter()
        .map(|p| Point::new((p.x - centroid.x) / scale, (p.y - centroid.y) / scale))
        .collect();

    // Perimeter of the normalised 64-point polygon.
    let mut perim = 0.0f64;
    for i in 0..N_SAMPLES {
        perim += norm[i].distance(norm[(i + 1) % N_SAMPLES]);
    }
    if perim < 1e-6 {
        return None;
    }

    // Radial signature normalised by mean radius.
    let mut radii = [0.0f64; N_SAMPLES];
    let mut r_sum = 0.0f64;
    for (i, p) in norm.iter().enumerate() {
        let r = p.x.hypot(p.y);
        radii[i] = r;
        r_sum += r;
    }
    let r_mean = r_sum / N_SAMPLES as f64;
    if r_mean < 1e-6 {
        return None;
    }
    for r in &mut radii {
        *r /= r_mean;
    }

    // Absolute turning angle at each resampled vertex (wrapped to [-π, π]).
    let mut abs_turn = [0.0f64; N_SAMPLES];
    let mut turn_sum = 0.0f64;
    for i in 0..N_SAMPLES {
        let prev = norm[(i + N_SAMPLES - 1) % N_SAMPLES];
        let curr = norm[i];
        let next = norm[(i + 1) % N_SAMPLES];
        let v1 = curr - prev;
        let v2 = next - curr;
        let cross = v1.x * v2.y - v1.y * v2.x;
        let dot = v1.x * v2.x + v1.y * v2.y;
        let ang = cross.atan2(dot).abs();
        abs_turn[i] = ang;
        turn_sum += ang;
    }
    let turn_dc = turn_sum / N_SAMPLES as f64 + 1e-6;

    let mut feat = [0.0f32; N_FEAT];

    // f[0..16]: radial DFT magnitudes (harmonics 1..=16) / DC.
    // Since radii is already divided by mean(r), DC magnitude == N_SAMPLES.
    let rad_dc = N_SAMPLES as f64;
    for k in 1..=N_HARMONICS {
        let mag = dft_magnitude(&radii, k) / rad_dc;
        feat[k - 1] = mag as f32;
    }

    // f[16..32]: |turning angle| DFT magnitudes (harmonics 1..=16) / (sum|turn|/64 + 1e-6).
    for k in 1..=N_HARMONICS {
        let mag = dft_magnitude(&abs_turn, k) / (turn_dc * N_SAMPLES as f64);
        feat[N_HARMONICS + k - 1] = mag as f32;
    }

    // Second moments around origin (centroid is already at origin, area == 1).
    let (mut ixx, mut iyy, mut ixy) = (0.0f64, 0.0f64, 0.0f64);
    let mut area2 = 0.0f64;
    for i in 0..N_SAMPLES {
        let a = norm[i];
        let b = norm[(i + 1) % N_SAMPLES];
        let cross = a.x * b.y - b.x * a.y;
        area2 += cross;
        ixx += (a.x * a.x + a.x * b.x + b.x * b.x) * cross;
        iyy += (a.y * a.y + a.y * b.y + b.y * b.y) * cross;
        ixy += (a.x * b.y + 2.0 * a.x * a.y + 2.0 * b.x * b.y + b.x * a.y) * cross;
    }
    let norm_area = area2.abs() / 2.0;
    let (sxx, syy, sxy) = (ixx / (6.0 * area2), iyy / (6.0 * area2), ixy / (12.0 * area2));
    let mean = (sxx + syy) / 2.0;
    let spread = ((sxx - syy) / 2.0).hypot(sxy);
    let major = (mean + spread).max(1e-12);
    let minor = (mean - spread).max(0.0);
    let axis = if spread < 0.01 * mean { 0.0 } else { 0.5 * (2.0 * sxy).atan2(sxx - syy) };
    let (cos_a, sin_a) = (axis.cos(), axis.sin());

    let (mut ox_min, mut ox_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut oy_min, mut oy_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in &norm {
        let ox = p.x * cos_a + p.y * sin_a;
        let oy = p.y * cos_a - p.x * sin_a;
        ox_min = ox_min.min(ox);
        ox_max = ox_max.max(ox);
        oy_min = oy_min.min(oy);
        oy_max = oy_max.max(oy);
    }
    let obbox_area = ((ox_max - ox_min) * (oy_max - oy_min)).max(1e-9);
    let hull_area = convex_hull_area(&norm).max(1e-9);

    let iso = (4.0 * PI * norm_area) / (perim * perim);
    let eigen_ratio = (minor / major).clamp(0.0, 1.0);
    let bbox_fill = (norm_area / obbox_area).clamp(0.0, 1.5);
    let solidity = (norm_area / hull_area).clamp(0.0, 1.05);
    let line_seg_frac = line_seg_count as f64 / seg_count as f64;
    let line_len_frac = if total_seg_len > 1e-9 {
        (line_seg_len / total_seg_len).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let log_anchors = ((1.0 + sp.anchors.len() as f64).ln() / 5.0) as f32;
    let log_size = (size_px.ln() / 7.0) as f32;

    feat[32] = iso.clamp(0.0, 1.2) as f32;
    feat[33] = eigen_ratio as f32;
    feat[34] = bbox_fill as f32;
    feat[35] = solidity as f32;
    feat[36] = line_seg_frac as f32;
    feat[37] = line_len_frac as f32;
    feat[38] = log_anchors;
    feat[39] = log_size;

    if feat.iter().all(|v| v.is_finite()) {
        Some(feat)
    } else {
        None
    }
}

fn dft_magnitude(sig: &[f64; N_SAMPLES], k: usize) -> f64 {
    let mut re = 0.0f64;
    let mut im = 0.0f64;
    let factor = 2.0 * PI * k as f64 / N_SAMPLES as f64;
    for (n, &x) in sig.iter().enumerate() {
        let ang = factor * n as f64;
        re += x * ang.cos();
        im -= x * ang.sin();
    }
    re.hypot(im)
}

fn polygon_area_centroid(pts: &[Point]) -> (f64, Point) {
    let n = pts.len();
    let (mut area2, mut cx, mut cy) = (0.0, 0.0, 0.0);
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let cross = a.x * b.y - b.x * a.y;
        area2 += cross;
        cx += (a.x + b.x) * cross;
        cy += (a.y + b.y) * cross;
    }
    if area2.abs() < 1e-12 {
        return (0.0, Point::ZERO);
    }
    (area2.abs() / 2.0, Point::new(cx / (3.0 * area2), cy / (3.0 * area2)))
}

fn resample_closed(pts: &[Point], count: usize) -> Option<Vec<Point>> {
    let n = pts.len();
    if n < 3 || count < 3 {
        return None;
    }
    let mut cum = Vec::with_capacity(n + 1);
    cum.push(0.0f64);
    let mut total = 0.0f64;
    for i in 0..n {
        total += pts[i].distance(pts[(i + 1) % n]);
        cum.push(total);
    }
    if !total.is_finite() || total < 1e-6 {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    let mut seg = 0usize;
    for i in 0..count {
        let target = total * (i as f64 / count as f64);
        while seg + 1 < n && cum[seg + 1] < target {
            seg += 1;
        }
        let s0 = cum[seg];
        let s1 = cum[seg + 1];
        let t = if s1 > s0 { ((target - s0) / (s1 - s0)).clamp(0.0, 1.0) } else { 0.0 };
        let a = pts[seg];
        let b = pts[(seg + 1) % n];
        out.push(Point::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t));
    }
    Some(out)
}

fn convex_hull_area(pts: &[Point]) -> f64 {
    let mut p = pts.to_vec();
    p.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    if p.len() < 3 {
        return 0.0;
    }
    let cross = |o: Point, a: Point, b: Point| (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    let mut lower = Vec::with_capacity(p.len());
    for &pt in &p {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], pt) <= 0.0 {
            lower.pop();
        }
        lower.push(pt);
    }
    let mut upper = Vec::with_capacity(p.len());
    for &pt in p.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], pt) <= 0.0 {
            upper.pop();
        }
        upper.push(pt);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    polygon_area_centroid(&lower).0
}

#[cfg(test)]
mod tests {
    use super::*;
    use geom::{Affine, Rect, shapes};

    #[test]
    fn circle_isoperimetric_near_one() {
        let p = shapes::ellipse(Rect::from_center_size(Point::new(60.0, 60.0), (80.0, 80.0)));
        let f = outline_features(&p.subpaths[0]).expect("circle features");
        assert!((f[32] - 1.0).abs() < 0.01, "isoperimetric = {}", f[32]);
        assert!((f[33] - 1.0).abs() < 0.01, "eigen ratio = {}", f[33]);
        assert!((f[35] - 1.0).abs() < 0.01, "solidity = {}", f[35]);
    }

    #[test]
    fn features_invariant_to_rotation_shift_and_reverse() {
        let base = shapes::rectangle(Rect::from_center_size(Point::new(100.0, 100.0), (120.0, 70.0)));
        let f_base = outline_features(&base.subpaths[0]).expect("base");

        // Rotated 30°
        let rot = base.transformed(Affine::rotate_about(30.0f64.to_radians(), Point::new(100.0, 100.0)));
        let f_rot = outline_features(&rot.subpaths[0]).expect("rot");

        // Start anchor shifted
        let mut shifted = base.subpaths[0].clone();
        shifted.anchors.rotate_left(1);
        let f_shift = outline_features(&shifted).expect("shift");

        // Reversed winding
        let mut rev = base.subpaths[0].clone();
        rev.reverse();
        let f_rev = outline_features(&rev).expect("rev");

        // DFT + geometric ratios (0..38) should be invariant; allow tiny slack for rotated bbox size.
        for i in 0..38 {
            assert!((f_base[i] - f_rot[i]).abs() < 1e-3, "rot feat[{i}]: {} vs {}", f_base[i], f_rot[i]);
            assert!((f_base[i] - f_shift[i]).abs() < 1e-3, "shift feat[{i}]: {} vs {}", f_base[i], f_shift[i]);
            assert!((f_base[i] - f_rev[i]).abs() < 1e-3, "rev feat[{i}]: {} vs {}", f_base[i], f_rev[i]);
        }
    }

    #[test]
    fn open_path_returns_none() {
        let mut sp = shapes::rectangle(Rect::new(0.0, 0.0, 40.0, 40.0)).subpaths[0].clone();
        sp.closed = false;
        assert!(outline_features(&sp).is_none());
    }
}
