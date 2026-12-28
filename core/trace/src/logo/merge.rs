//! Post-fit curve consolidation: merges collinear straight pieces, collapses nearly-straight
//! cubics into exact lines, and greedily merges adjacent G1-smooth cubics when a single least-squares
//! cubic stays within tolerance (both symmetrically and in signed area).

use super::bezier::{fit_one, reparam};
use super::geom::{Cubic, bez};
use geom::Point;
use kurbo::{CubicBez, ParamCurveArea, ParamCurveNearest, Vec2};

/// Distance from `p` to segment `a..=b`.
fn seg_dist(p: Point, a: Point, b: Point) -> f64 {
    let ab = b - a;
    let l2 = ab.hypot2();
    if l2 < 1e-18 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / l2).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

fn line_cubic(a: Point, b: Point) -> Cubic {
    let d = b - a;
    [a, a + d / 3.0, a + d * (2.0 / 3.0), b]
}

fn is_line(c: &Cubic, eps: f64) -> bool {
    seg_dist(c[1], c[0], c[3]) <= eps && seg_dist(c[2], c[0], c[3]) <= eps
}

fn chord_params(p: &[Point]) -> Vec<f64> {
    let mut d = Vec::with_capacity(p.len());
    d.push(0.0);
    for w in p.windows(2) {
        d.push(d.last().copied().unwrap_or(0.0) + w[0].distance(w[1]));
    }
    let total = d.last().copied().unwrap_or(0.0);
    if total > 0.0 {
        for v in &mut d {
            *v /= total;
        }
    }
    d
}

fn unit_or(v: Vec2, fallback: Vec2) -> Vec2 {
    let l = v.hypot();
    if l > 1e-9 && l.is_finite() { v / l } else { fallback }
}

fn start_tangent(c: &Cubic) -> Vec2 {
    let d = c[3] - c[0];
    let v = c[1] - c[0];
    if v.hypot() > 1e-6 { unit_or(v, unit_or(d, Vec2::new(1.0, 0.0))) } else { unit_or(d, Vec2::new(1.0, 0.0)) }
}

fn end_tangent_in(c: &Cubic) -> Vec2 {
    let d = c[3] - c[0];
    let v = c[3] - c[2];
    if v.hypot() > 1e-6 { unit_or(v, unit_or(d, Vec2::new(1.0, 0.0))) } else { unit_or(d, Vec2::new(1.0, 0.0)) }
}

fn local_area(c: &Cubic, origin: Point) -> f64 {
    let [a, b, cc, d] = c.map(|p| kurbo::Point::new(p.x - origin.x, p.y - origin.y));
    kurbo::PathSeg::Cubic(kurbo::CubicBez::new(a, b, cc, d)).signed_area()
}

fn approx_len(c: &Cubic) -> f64 {
    let mut sum = 0.0;
    let mut prev = c[0];
    for k in 1..=8 {
        let p = bez(c, f64::from(k) / 8.0);
        sum += p.distance(prev);
        prev = p;
    }
    sum
}

/// Attempts to merge two adjacent G1-smooth cubics `a` and `b` into one cubic within `tol`.
fn try_merge_pair(a: &Cubic, b: &Cubic, tol: f64) -> Option<Cubic> {
    if a[3].distance(b[0]) > 1e-5 {
        return None;
    }
    let len_a = a[0].distance(a[3]);
    let len_b = b[0].distance(b[3]);
    let chord = a[0].distance(b[3]);
    if len_a < 1e-4 || len_b < 1e-4 || chord < 1e-4 {
        return None;
    }
    // Check G1 tangent continuity at the join (<= ~12 deg turn).
    let va = end_tangent_in(a);
    let vb = start_tangent(b);
    if va.dot(vb) <= 0.0 || va.cross(vb).abs() > 0.21 {
        return None;
    }

    // Try exact straight line first if both curves stay tightly on chord a[0]..b[3].
    let mut pts = Vec::with_capacity(33);
    for k in 0..=16 {
        pts.push(bez(a, f64::from(k) / 16.0));
    }
    for k in 1..=16 {
        pts.push(bez(b, f64::from(k) / 16.0));
    }
    if pts.iter().all(|&p| seg_dist(p, a[0], b[3]) <= tol * 0.8) {
        return Some(line_cubic(a[0], b[3]));
    }

    let t1 = start_tangent(a);
    let t2 = -end_tangent_in(b);
    let mut u = chord_params(&pts);
    let mut c = fit_one(&pts, &u, t1, t2)?;
    for _ in 0..6 {
        u = reparam(&c, &pts, &u);
        c = fit_one(&pts, &u, t1, t2)?;
    }

    // Guard 1: keep handles well-behaved (no wild overshoots or loops).
    let h1 = (c[1] - c[0]).hypot();
    let h2 = (c[2] - c[3]).hypot();
    let max_h = chord * 1.15;
    if !h1.is_finite() || !h2.is_finite() || h1 <= 1e-5 * chord || h2 <= 1e-5 * chord || h1 > max_h || h2 > max_h {
        return None;
    }
    // Also ensure handles don't flip backward against end tangents.
    if (c[1] - c[0]).dot(t1) <= 0.0 || (c[2] - c[3]).dot(t2) <= 0.0 {
        return None;
    }

    // Guard 2: forward deviation from all 33 original samples to merged cubic.
    let cb = CubicBez::new(c[0], c[1], c[2], c[3]);
    let tol_sq = tol * tol;
    if pts.iter().any(|&q| cb.nearest(q, 1e-5).distance_sq > tol_sq) {
        return None;
    }
    // Guard 3: reverse deviation from 17 samples of merged cubic back to (a, b).
    let ba = CubicBez::new(a[0], a[1], a[2], a[3]);
    let bb = CubicBez::new(b[0], b[1], b[2], b[3]);
    let rev_tol_sq = (tol * 1.1).powi(2);
    for k in 1..16 {
        let q = bez(&c, f64::from(k) / 16.0);
        let d_sq = ba.nearest(q, 1e-5).distance_sq.min(bb.nearest(q, 1e-5).distance_sq);
        if d_sq > rev_tol_sq {
            return None;
        }
    }
    // Guard 4: preserve enclosed area along thin crescents, fangs, and coin rims.
    let origin = a[0];
    let orig_area = local_area(a, origin) + local_area(b, origin);
    let new_area = local_area(&c, origin);
    let arc_len = approx_len(a) + approx_len(b);
    if (new_area - orig_area).abs() > tol * arc_len * 0.65 {
        return None;
    }
    Some(c)
}

/// Consolidates a fitted cubic chain: snaps near-straight cubics to exact lines, merges collinear
/// adjacent lines, and greedily merges adjacent G1-smooth cubics within `tol`.
/// On open chains, both endpoints remain pinned exactly.
pub(crate) fn consolidate_cubics(mut segs: Vec<Cubic>, closed: bool, tol: f64) -> Vec<Cubic> {
    if segs.len() < 2 || !tol.is_finite() || tol <= 0.0 {
        return segs;
    }
    let min_segs = if closed { 2 } else { 1 };
    let line_eps = (tol * 0.45).clamp(1e-4, 0.25);

    // 1. Simplify nearly-straight cubics into exact line segments (keeps endpoints exact).
    for c in &mut segs {
        if is_line(c, line_eps) {
            // Double-check midpoint deviation so curved arcs don't collapse.
            let mid = bez(c, 0.5);
            let q1 = bez(c, 0.25);
            let q3 = bez(c, 0.75);
            if seg_dist(mid, c[0], c[3]) <= line_eps
                && seg_dist(q1, c[0], c[3]) <= line_eps
                && seg_dist(q3, c[0], c[3]) <= line_eps
            {
                *c = line_cubic(c[0], c[3]);
            }
        }
    }

    // 2. Greedy consolidation passes: collinear lines + G1-smooth cubics.
    for _pass in 0..3 {
        let before = segs.len();
        let mut out: Vec<Cubic> = Vec::with_capacity(segs.len());
        let mut i = 0usize;
        while i < segs.len() {
            if out.is_empty() {
                out.push(segs[i]);
                i += 1;
                continue;
            }
            let remaining = segs.len() - i - 1;
            let can_shrink = out.len() + remaining >= min_segs;
            if !can_shrink {
                out.push(segs[i]);
                i += 1;
                continue;
            }
            let prev = out[out.len() - 1];
            let curr = segs[i];
            // Fast collinear straight-line merge.
            let both_line = is_line(&prev, 1e-5) && is_line(&curr, 1e-5);
            if both_line && prev[3].distance(curr[0]) <= 1e-5 {
                let d1 = prev[3] - prev[0];
                let d2 = curr[3] - curr[0];
                if d1.dot(d2) > 0.0 && seg_dist(prev[3], prev[0], curr[3]) <= tol * 0.85 {
                    let last = out.len() - 1;
                    out[last] = line_cubic(prev[0], curr[3]);
                    i += 1;
                    continue;
                }
            }
            // G1-smooth cubic merge.
            if let Some(merged) = try_merge_pair(&prev, &curr, tol) {
                let last = out.len() - 1;
                out[last] = merged;
                i += 1;
                continue;
            }
            out.push(curr);
            i += 1;
        }
        // Closed-loop wrap-around merge (last + first) when loop stays >= min_segs.
        if closed && out.len() > min_segs {
            let last_idx = out.len() - 1;
            let prev = out[last_idx];
            let curr = out[0];
            let both_line = is_line(&prev, 1e-5) && is_line(&curr, 1e-5);
            let merged = if both_line
                && prev[3].distance(curr[0]) <= 1e-5
                && (prev[3] - prev[0]).dot(curr[3] - curr[0]) > 0.0
                && seg_dist(prev[3], prev[0], curr[3]) <= tol * 0.85
            {
                Some(line_cubic(prev[0], curr[3]))
            } else {
                try_merge_pair(&prev, &curr, tol)
            };
            if let Some(m) = merged {
                out[0] = m;
                out.pop();
            }
        }
        segs = out;
        if segs.len() == before {
            break;
        }
    }
    segs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logo::geom::arc_cubics;

    #[test]
    fn merges_collinear_lines_preserving_endpoints() {
        let segs = vec![
            line_cubic(Point::new(0.0, 0.0), Point::new(5.0, 0.05)),
            line_cubic(Point::new(5.0, 0.05), Point::new(10.0, 0.0)),
            line_cubic(Point::new(10.0, 0.0), Point::new(15.0, 0.0)),
        ];
        let out = consolidate_cubics(segs, false, 0.15);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0][0], Point::new(0.0, 0.0));
        assert_eq!(out[0][3], Point::new(15.0, 0.0));
    }

    #[test]
    fn merges_split_smooth_arc_into_fewer_cubics() {
        // Two 30-degree arcs (60 deg total) fit cleanly into one single cubic within 0.05 px!
        let mut segs = arc_cubics(Point::new(0.0, 0.0), 40.0, 0.0, 0.52);
        segs.extend(arc_cubics(Point::new(0.0, 0.0), 40.0, 0.52, 1.04));
        assert_eq!(segs.len(), 2);
        let out = consolidate_cubics(segs, false, 0.12);
        assert_eq!(out.len(), 1);
    }

    #[test]
    fn preserves_sharp_corner() {
        let segs = vec![
            line_cubic(Point::new(0.0, 0.0), Point::new(10.0, 0.0)),
            line_cubic(Point::new(10.0, 0.0), Point::new(10.0, 10.0)),
        ];
        let out = consolidate_cubics(segs, false, 0.25);
        assert_eq!(out.len(), 2);
    }
}
