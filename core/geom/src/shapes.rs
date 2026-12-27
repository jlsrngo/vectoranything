//! Shape generators matching Illustrator's anchor layouts (so later edits behave the same).

use std::f64::consts::{PI, TAU};

use kurbo::{Point, Rect, Vec2};
use serde::{Deserialize, Serialize};

use crate::path::{Anchor, AnchorKind, PathData, SubPath};

/// Circle-approximation handle ratio for a quarter arc.
pub const KAPPA: f64 = 0.552_284_749_830_793_6;

/// Rectangle with 4 corner anchors, clockwise from the top-left.
pub fn rectangle(r: Rect) -> PathData {
    let r = r.abs();
    PathData::single(SubPath::polyline(&[Point::new(r.x0, r.y0), Point::new(r.x1, r.y0), Point::new(r.x1, r.y1), Point::new(r.x0, r.y1)], true))
}

/// Rounded rectangle (8 anchors). The radius is clamped to half the shorter side.
pub fn rounded_rectangle(r: Rect, radius: f64) -> PathData {
    rectangle_with_corners(r, [radius; 4], [CornerKind::Round; 4])
}

/// How a rectangle's corner is cut (Live Corners).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum CornerKind {
    /// A quarter circle, bulging outwards.
    #[default]
    Round,
    /// A quarter circle cut into the shape, centred on the corner.
    InvertedRound,
    /// A straight bevel.
    Chamfer,
}

impl CornerKind {
    pub const ALL: [CornerKind; 3] = [CornerKind::Round, CornerKind::InvertedRound, CornerKind::Chamfer];

    /// The kind after this one (Alt-clicking a corner widget cycles through them).
    pub fn next(self) -> Self {
        match self {
            CornerKind::Round => CornerKind::InvertedRound,
            CornerKind::InvertedRound => CornerKind::Chamfer,
            CornerKind::Chamfer => CornerKind::Round,
        }
    }

    /// The kind before this one (the Down arrow while dragging a corner widget).
    pub fn previous(self) -> Self {
        match self {
            CornerKind::Round => CornerKind::Chamfer,
            CornerKind::InvertedRound => CornerKind::Round,
            CornerKind::Chamfer => CornerKind::InvertedRound,
        }
    }
}

/// The largest corner radius a `w` × `h` rectangle draws: half its shorter side.
pub fn max_corner_radius(w: f64, h: f64) -> f64 {
    w.abs().min(h.abs()) / 2.0
}

/// The radii the corners of a `w` × `h` rectangle (top-left, top-right, bottom-right,
/// bottom-left) are drawn with: each its own, no larger than leaves room for its neighbours'
/// cuts ([`crate::corners::fitted_radii`]): half the shorter side when they are all as large, up
/// to a whole side when its neighbours are square (#2332); 0 when negative or not a number.
pub fn fitted_corner_radii(w: f64, h: f64, radii: [f64; 4]) -> [f64; 4] {
    let corners = crate::corners::path_corners(&rectangle(Rect::new(0.0, 0.0, w, h)));
    let mut out = [0.0; 4];
    for (c, r) in corners.iter().zip(crate::corners::fitted_radii(&corners, &radii)) {
        if let Some(o) = out.get_mut(c.index) {
            *o = r;
        }
    }
    out
}

/// Rectangle whose corners (top-left, top-right, bottom-right, bottom-left, y down) each have
/// their own radius and kind, every radius no larger than [`fitted_corner_radii`] leaves. A corner without a
/// radius is one anchor, the others two (where the cut meets each side). Clockwise from the
/// top-left corner, its anchor on the top side first. Cut as any path's corners are
/// ([`crate::corners::cut_corners`]).
pub fn rectangle_with_corners(r: Rect, radii: [f64; 4], kinds: [CornerKind; 4]) -> PathData {
    crate::corners::cut_corners(&rectangle(r), &radii, &kinds).0
}

/// Ellipse inscribed in `r` with 4 smooth anchors (left, top, right, bottom).
pub fn ellipse(r: Rect) -> PathData {
    let r = r.abs();
    let c = r.center();
    let rx = r.width() / 2.0;
    let ry = r.height() / 2.0;
    let kx = rx * KAPPA;
    let ky = ry * KAPPA;
    let s = |p: Point, hin: Vec2| Anchor { p, h_in: p + hin, h_out: p - hin, kind: AnchorKind::Smooth };
    let anchors = vec![
        s(Point::new(c.x - rx, c.y), Vec2::new(0.0, ky)),
        s(Point::new(c.x, c.y - ry), Vec2::new(-kx, 0.0)),
        s(Point::new(c.x + rx, c.y), Vec2::new(0.0, -ky)),
        s(Point::new(c.x, c.y + ry), Vec2::new(kx, 0.0)),
    ];
    PathData::single(SubPath::new(anchors, true))
}

/// Ellipse inscribed in `r` with `n` smooth anchors (2 to 1000) spaced evenly by angle, clockwise
/// on screen from the left one, as [`ellipse`] runs. Each segment is a cubic whose handles are
/// 4/3·tan(θ/4) of the tangent at its ends (θ = 360°/`n`), scaled along each axis; the path is then
/// fitted to `r`, so its bounds are `r` whatever the count. 4 anchors give [`ellipse`].
pub fn ellipse_with_anchors(r: Rect, n: u32) -> PathData {
    let n = n.clamp(2, 1000);
    let r = r.abs();
    let c = r.center();
    let (rx, ry) = (r.width() / 2.0, r.height() / 2.0);
    let step = TAU / f64::from(n);
    let k = 4.0 / 3.0 * (step / 4.0).tan();
    let anchors = (0..n)
        .map(|i| {
            // From the left anchor (angle π). With y down, sin is negative just past π, so the next
            // anchor is above the centre: left, then top, then right, as `ellipse` runs.
            let a = PI + step * f64::from(i);
            let (cos, sin) = (a.cos(), a.sin());
            let p = Point::new(c.x + rx * cos, c.y + ry * sin);
            let d = Vec2::new(-rx * sin, ry * cos) * k;
            Anchor { p, h_in: p - d, h_out: p + d, kind: AnchorKind::Smooth }
        })
        .collect();
    let path = PathData::single(SubPath::new(anchors, true));
    // Between anchors a curve can reach a little past the ellipse or stop short of it (0.15% of
    // the height with 3 anchors): fit the bounds to `r` along each axis that has a size.
    let Some(b) = path.bounds() else { return path };
    let fit = |want: f64, got: f64| if want > 0.0 && got > 0.0 { want / got } else { 1.0 };
    let (sx, sy) = (fit(r.width(), b.width()), fit(r.height(), b.height()));
    path.transformed(
        kurbo::Affine::translate(r.origin().to_vec2()) * kurbo::Affine::scale_non_uniform(sx, sy) * kurbo::Affine::translate(-b.origin().to_vec2()),
    )
}

/// How an ellipse or shape arc is closed or left open when cut between start and end angles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum EllipseMode {
    /// Closed sector through the centre (pie slice).
    #[default]
    Slice,
    /// Open arc curve without closing segments.
    Arc,
    /// Closed arc with a straight chord connecting the end back to the start.
    Chord,
    /// Whole closed shape (ignores start/end cut).
    Whole,
}

/// The ellipse inscribed in `r` cut as a pie: from `start` to `end` degrees, measured
/// counterclockwise on screen from 3 o'clock (as Illustrator's Pie Start and End Angle are), then
/// back through the centre. A pie spanning the whole turn (or nothing) is the whole [`ellipse`].
/// The arc is one cubic per quarter turn at most: the centre, then the arc's anchors.
pub fn ellipse_pie(r: Rect, start: f64, end: f64) -> PathData {
    ellipse_arc(r, start, end, EllipseMode::Slice)
}

/// The ellipse inscribed in `r` cut from `start` to `end` degrees according to `mode`:
/// - [`EllipseMode::Slice`]: closed through the centre (pie chart).
/// - [`EllipseMode::Chord`]: closed with a straight chord between the endpoints.
/// - [`EllipseMode::Arc`]: open elliptical arc (no centre lines, `closed = false`).
/// - [`EllipseMode::Whole`]: full closed [`ellipse`].
pub fn ellipse_arc(r: Rect, start: f64, end: f64, mode: EllipseMode) -> PathData {
    if mode == EllipseMode::Whole || !(start.is_finite() && end.is_finite()) {
        return ellipse(r);
    }
    let raw_span = (end - start).rem_euclid(360.0);
    let full = raw_span < 1e-9 || 360.0 - raw_span < 1e-9;
    if full && mode != EllipseMode::Arc {
        return ellipse(r);
    }
    let span = if full { 360.0 } else { raw_span };
    let r = r.abs();
    let c = r.center();
    let (rx, ry) = (r.width() / 2.0, r.height() / 2.0);
    let pieces = if span <= 90.0 {
        1
    } else if span <= 180.0 {
        2
    } else if span <= 270.0 {
        3
    } else {
        4
    };
    let step = span / f64::from(pieces);
    let k = 4.0 / 3.0 * (step.to_radians() / 4.0).tan();
    let mut anchors = Vec::with_capacity(pieces as usize + 2);
    if mode == EllipseMode::Slice {
        anchors.push(Anchor::corner(c));
    }
    for i in 0..=pieces {
        let a = (start + step * f64::from(i)).to_radians();
        let (cos, sin) = (a.cos(), a.sin());
        // Screen y runs down: counterclockwise on screen is a falling y.
        let p = Point::new(c.x + rx * cos, c.y - ry * sin);
        let d = Vec2::new(-rx * sin, -ry * cos) * k;
        let h_in = if i == 0 { p } else { p - d };
        let h_out = if i == pieces { p } else { p + d };
        let kind = if i == 0 || i == pieces { AnchorKind::Corner } else { AnchorKind::Smooth };
        anchors.push(Anchor { p, h_in, h_out, kind });
    }
    let closed = mode != EllipseMode::Arc;
    PathData::single(SubPath::new(anchors, closed))
}

/// Cut or open any closed single-subpath `path` around `center` from `start_deg` to `end_deg`
/// according to `mode` ([`EllipseMode::Slice`], [`EllipseMode::Arc`], [`EllipseMode::Chord`],
/// [`EllipseMode::Whole`]).
pub fn apply_shape_arc(path: PathData, center: Point, start_deg: f64, end_deg: f64, mode: EllipseMode) -> PathData {
    use kurbo::{BezPath, CubicBez, ParamCurve};
    if mode == EllipseMode::Whole || !(start_deg.is_finite() && end_deg.is_finite()) {
        return path;
    }
    let Some(sp) = path.subpaths.first() else {
        return path;
    };
    let n = sp.segment_count();
    if !sp.closed || n == 0 {
        return path;
    }
    let raw_span = (end_deg - start_deg).rem_euclid(360.0);
    let full = raw_span < 1e-9 || 360.0 - raw_span < 1e-9;
    if full {
        if mode == EllipseMode::Arc {
            let mut open_sp = sp.clone();
            open_sp.closed = false;
            return PathData::single(open_sp);
        }
        return path;
    }
    let u0 = start_deg.rem_euclid(360.0) / 360.0;
    let du = (raw_span / 360.0).clamp(1e-6, 1.0 - 1e-6);
    let s0 = u0 * (n as f64);
    let s1 = (u0 + du) * (n as f64);
    let k0 = (s0.floor() as usize).min(n.saturating_sub(1));
    let t0 = (s0 - k0 as f64).clamp(0.0, 1.0);
    let k1 = s1.floor() as usize;
    let t1 = (s1 - k1 as f64).clamp(0.0, 1.0);
    let mut bp = BezPath::new();
    let mut append = |c: CubicBez| {
        if bp.elements().is_empty() {
            if mode == EllipseMode::Slice {
                bp.move_to(center);
                bp.line_to(c.p0);
            } else {
                bp.move_to(c.p0);
            }
        }
        if c.p0.distance(c.p1) <= 1e-9 && c.p3.distance(c.p2) <= 1e-9 {
            bp.line_to(c.p3);
        } else {
            bp.curve_to(c.p1, c.p2, c.p3);
        }
    };
    if k0 == k1 {
        if t1 > t0 + 1e-9 {
            append(sp.segment(k0 % n).subsegment(t0..t1));
        }
    } else {
        if t0 < 1.0 - 1e-9 {
            append(sp.segment(k0 % n).subsegment(t0..1.0));
        }
        for k in (k0 + 1)..k1 {
            append(sp.segment(k % n));
        }
        if t1 > 1e-9 {
            append(sp.segment(k1 % n).subsegment(0.0..t1));
        }
    }
    if bp.elements().is_empty() {
        return path;
    }
    if mode != EllipseMode::Arc {
        bp.close_path();
    }
    PathData::from_bezpath(&bp)
}

/// Deterministic vertex jitter for `randomized` polygons and stars (`(dr, da)` in `[-1, 1]`).
fn vertex_jitter(index: u32, total: u32) -> (f64, f64) {
    let mut s = 0x9e37_79b9_7f4a_7c15_u64
        .wrapping_add((u64::from(index) + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9))
        .wrapping_add(u64::from(total).wrapping_mul(0x94d0_49bb_1331_11eb));
    let mut next = || {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let v = s.wrapping_mul(0x2545_f491_4f6c_dd1d);
        ((v >> 11) as f64 / ((1u64 << 53) as f64)) * 2.0 - 1.0
    };
    (next(), next())
}

/// Build a closed subpath from polygon/star vertices with optional smooth bezier `rounded`
/// tangents (`-10..=10`).
fn contour_with_rounding(pts: &[Point], rounded: f64) -> PathData {
    let n = pts.len();
    if n == 0 || !rounded.is_finite() || rounded.abs() < 1e-9 {
        return PathData::single(SubPath::polyline(pts, true));
    }
    let r_factor = rounded.clamp(-10.0, 10.0) * 0.4;
    let mut anchors = Vec::with_capacity(n);
    for i in 0..n {
        let p_prev = pts[(i + n - 1) % n];
        let p = pts[i];
        let p_next = pts[(i + 1) % n];
        let v_in = p - p_prev;
        let v_out = p_next - p;
        let len_in = v_in.hypot();
        let len_out = v_out.hypot();
        let u_in = if len_in > 1e-9 { v_in / len_in } else { Vec2::ZERO };
        let u_out = if len_out > 1e-9 { v_out / len_out } else { Vec2::ZERO };
        let sum = u_in + u_out;
        let sum_len = sum.hypot();
        let tangent = if sum_len > 1e-9 { sum / sum_len } else { Vec2::new(-u_in.y, u_in.x) };
        let h_in = p - tangent * (len_in * r_factor);
        let h_out = p + tangent * (len_out * r_factor);
        anchors.push(Anchor { p, h_in, h_out, kind: AnchorKind::Smooth });
    }
    PathData::single(SubPath::new(anchors, true))
}

/// The circle through the points `a`, `b` and `c`: its center and radius. `None` when two of the
/// points are the same or the three lie on one line, which this takes to be when twice the
/// triangle's area is at most 10⁻¹⁰ of its longest side squared.
pub fn circle_through(a: Point, b: Point, c: Point) -> Option<(Point, f64)> {
    // The corner opposite the longest side is the origin, so the two shorter sides are used.
    let (ab, bc, ca) = ((b - a).hypot2(), (c - b).hypot2(), (a - c).hypot2());
    let (o, p, q, longest) = if bc >= ab && bc >= ca {
        (a, b, c, bc)
    } else if ca >= ab {
        (b, c, a, ca)
    } else {
        (c, a, b, ab)
    };
    let (u, v) = (p - o, q - o);
    let cross = u.cross(v);
    // Not a number, or nearly zero: no circle (a not-a-number side fails the finite check below).
    if cross.is_nan() || cross.abs() <= 1e-10 * longest {
        return None;
    }
    let (uu, vv) = (u.hypot2(), v.hypot2());
    let d = 2.0 * cross;
    let offset = Vec2::new((v.y * uu - u.y * vv) / d, (u.x * vv - v.x * uu) / d);
    let center = o + offset;
    let radius = offset.hypot();
    (center.is_finite() && radius.is_finite()).then_some((center, radius))
}

/// The circle through two or three points: two are the ends of a diameter, and three lie on its
/// edge ([`circle_through`]). Its center and radius; `None` for any other number of points, for
/// points that are the same, for three on one line, and for a center or radius that is not finite.
pub fn circle_through_points(points: &[Point]) -> Option<(Point, f64)> {
    let circle = match *points {
        [a, b] if a != b => Some((a.midpoint(b), a.distance(b) / 2.0)),
        [a, b, c] => circle_through(a, b, c),
        _ => None,
    };
    circle.filter(|(c, r)| c.is_finite() && r.is_finite() && *r > 0.0)
}

/// The circle at `center` with `radius` as a closed path whose anchors are `points` (points on the
/// circle, as [`circle_through_points`] gives it) plus as many more as split each arc between two
/// of them into equal parts of at most a quarter turn. The path starts at the first point and runs
/// as [`ellipse`] does (left, top, right on the page); each curve's handles are 4/3·tan(θ/4) of
/// the radius along the tangents at its ends (θ, its turn). Two points with `center` at their
/// midpoint give four anchors. A point given twice is one anchor; with no points it starts at the
/// left, as [`ellipse`] does.
pub fn circle_with_anchors_at(center: Point, radius: f64, points: &[Point]) -> PathData {
    let quarter = PI / 2.0;
    let angle = |p: Point| (p.y - center.y).atan2(p.x - center.x);
    let start = points.first().map_or(PI, |p| angle(*p));
    // (turn from the first point, the point itself).
    let mut placed: Vec<(f64, Point)> = points.iter().map(|p| ((angle(*p) - start).rem_euclid(TAU), *p)).collect();
    placed.sort_by(|a, b| a.0.total_cmp(&b.0));
    placed.dedup_by(|a, b| a.1 == b.1);
    // Two points with the center at their midpoint are the ends of a diameter: the second is half a
    // turn from the first, also where rounding moves the angle from the center off it.
    if let [(_, a), (turn, b)] = placed.as_mut_slice()
        && a.midpoint(*b) == center
    {
        *turn = PI;
    }
    if placed.is_empty() {
        placed.push((0.0, Point::new(center.x - radius, center.y)));
    }
    let on_circle = |t: f64| Point::new(center.x + radius * (start + t).cos(), center.y + radius * (start + t).sin());
    // Every anchor: (turn, position), the given points where they are and the others on the circle.
    let mut turns: Vec<(f64, Point)> = Vec::new();
    for (i, &(t, p)) in placed.iter().enumerate() {
        turns.push((t, p));
        let next = placed.get(i + 1).map_or(TAU, |n| n.0);
        let gap = next - t;
        // At most 4 parts for the whole turn: a gap is never more than a full turn.
        let parts = (gap / quarter - 1e-9).ceil().clamp(1.0, 4.0);
        for k in 1..parts as u32 {
            let tk = t + gap * f64::from(k) / parts;
            turns.push((tk, on_circle(tk)));
        }
    }
    let n = turns.len();
    let anchors = (0..n)
        .filter_map(|i| {
            let &(t, p) = turns.get(i)?;
            let prev = if i == 0 { turns.last()?.0 - TAU } else { turns.get(i - 1)?.0 };
            let next = turns.get(i + 1).map_or(TAU, |n| n.0);
            // The unit tangent along the run (y down: increasing angle).
            let a = start + t;
            let tangent = Vec2::new(-a.sin(), a.cos());
            let handle = |turn: f64| radius * 4.0 / 3.0 * (turn / 4.0).tan();
            Some(Anchor { p, h_in: p - tangent * handle(t - prev), h_out: p + tangent * handle(next - t), kind: AnchorKind::Smooth })
        })
        .collect();
    PathData::single(SubPath::new(anchors, true))
}

/// Regular polygon with `sides` (3 to 1000), first vertex straight up from the centre.
pub fn polygon(center: Point, radius: f64, sides: u32, rotation_deg: f64) -> PathData {
    let n = sides.clamp(3, 1000);
    let rot = rotation_deg.to_radians();
    let pts: Vec<Point> = (0..n)
        .map(|i| {
            let a = -PI / 2.0 + rot + TAU * i as f64 / n as f64;
            Point::new(center.x + radius * a.cos(), center.y + radius * a.sin())
        })
        .collect();
    PathData::single(SubPath::polyline(&pts, true))
}

/// Regular polygon with `sides` (≥ 3), bezier tangent `rounded` factor and deterministic
/// `randomized` vertex jitter.
pub fn polygon_configured(center: Point, radius: f64, sides: u32, rotation_deg: f64, rounded: f64, randomized: f64) -> PathData {
    let rotation_deg = if rotation_deg.is_finite() { rotation_deg } else { 0.0 };
    if (!rounded.is_finite() || rounded.abs() < 1e-9) && (!randomized.is_finite() || randomized.abs() < 1e-9) {
        return polygon(center, radius, sides.clamp(3, 1000), rotation_deg);
    }
    let n = sides.clamp(3, 1000);
    let rot = rotation_deg.to_radians();
    let rand_amt = if randomized.is_finite() { randomized.clamp(0.0, 10.0) } else { 0.0 };
    let pts: Vec<Point> = (0..n)
        .map(|i| {
            let (dr, da) = if rand_amt > 1e-9 { vertex_jitter(i, n) } else { (0.0, 0.0) };
            let r = (radius * (1.0 + rand_amt * 0.45 * dr)).max(0.01);
            let a = -PI / 2.0 + rot + TAU * (i as f64 / n as f64) + rand_amt * (PI / n as f64) * da;
            Point::new(center.x + r * a.cos(), center.y + r * a.sin())
        })
        .collect();
    contour_with_rounding(&pts, rounded)
}

/// Star with `points` tips (2–1000), outer radius `r1`, inner radius `r2`, first tip up.
pub fn star(center: Point, r1: f64, r2: f64, points: u32, rotation_deg: f64) -> PathData {
    let n = points.clamp(2, 1000) * 2;
    let rot = rotation_deg.to_radians();
    let pts: Vec<Point> = (0..n)
        .map(|i| {
            let r = if i % 2 == 0 { r1 } else { r2 };
            let a = -PI / 2.0 + rot + TAU * i as f64 / n as f64;
            Point::new(center.x + r * a.cos(), center.y + r * a.sin())
        })
        .collect();
    PathData::single(SubPath::polyline(&pts, true))
}

/// Star with `points` tips (≥ 2), outer radius `r1`, inner radius `r2`, bezier tangent `rounded`
/// factor and deterministic `randomized` vertex jitter.
pub fn star_configured(center: Point, r1: f64, r2: f64, points: u32, rotation_deg: f64, rounded: f64, randomized: f64) -> PathData {
    let rotation_deg = if rotation_deg.is_finite() { rotation_deg } else { 0.0 };
    if (!rounded.is_finite() || rounded.abs() < 1e-9) && (!randomized.is_finite() || randomized.abs() < 1e-9) {
        return star(center, r1, r2, points.clamp(2, 1000), rotation_deg);
    }
    let n = points.clamp(2, 1000) * 2;
    let rot = rotation_deg.to_radians();
    let rand_amt = if randomized.is_finite() { randomized.clamp(0.0, 10.0) } else { 0.0 };
    let pts: Vec<Point> = (0..n)
        .map(|i| {
            let base_r = if i % 2 == 0 { r1 } else { r2 };
            let (dr, da) = if rand_amt > 1e-9 { vertex_jitter(i, n) } else { (0.0, 0.0) };
            let r = (base_r * (1.0 + rand_amt * 0.45 * dr)).max(0.01);
            let a = -PI / 2.0 + rot + TAU * (i as f64 / n as f64) + rand_amt * (PI / n as f64) * da;
            Point::new(center.x + r * a.cos(), center.y + r * a.sin())
        })
        .collect();
    contour_with_rounding(&pts, rounded)
}

/// Inner radius of a "straight-armed" star (Illustrator's Alt-drag behaviour): shoulders aligned.
pub fn straight_star_inner_radius(r1: f64, points: u32) -> f64 {
    let n = points.max(3) as f64;
    r1 * (PI / n * 2.0).cos() / (PI / n).cos()
}

/// The smallest circle that holds every one of `points`: its center and radius. Points that are
/// not finite are skipped; `None` when no finite point is left. One point gives a circle of
/// radius 0 around it.
pub fn enclosing_circle(points: &[Point]) -> Option<(Point, f64)> {
    let mut world = convex_hull(points.iter().copied().filter(|p| p.is_finite()).collect());
    // A fixed shuffle keeps the expected work linear for any order of the points, and the same
    // points always give the same circle.
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    for i in (1..world.len()).rev() {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        world.swap(i, (seed % (i as u64 + 1)) as usize);
    }
    // The work is done relative to one of the points, so the rounding allowance in `holds` scales
    // with the size of the points' spread, not with their distance from the origin.
    let origin = *world.first()?;
    let rel = |p: &Point| (*p - origin).to_point();
    let first = Point::ORIGIN;
    let holds = |(c, r): (Point, f64), p: Point| (p - c).hypot() <= r + 1e-12 * (r + c.to_vec2().hypot());
    let diameter = |a: Point, b: Point| (a.midpoint(b), (b - a).hypot() / 2.0);
    let mut circle = (first, 0.0);
    for (i, pi) in world.iter().map(rel).enumerate().skip(1) {
        if holds(circle, pi) {
            continue;
        }
        circle = (pi, 0.0);
        for (j, pj) in world.iter().map(rel).enumerate().take(i) {
            if holds(circle, pj) {
                continue;
            }
            circle = diameter(pi, pj);
            for pk in world[..j].iter().map(rel) {
                if holds(circle, pk) {
                    continue;
                }
                circle = circle_through(pi, pj, pk).unwrap_or_else(|| {
                    // Three points on one line: the circle on the two farthest apart.
                    let pairs = [(pi, pj), (pj, pk), (pk, pi)];
                    let far = pairs.into_iter().fold((pi, pj), |a, b| if (b.1 - b.0).hypot2() > (a.1 - a.0).hypot2() { b } else { a });
                    diameter(far.0, far.1)
                });
            }
        }
    }
    // The radius reaches the farthest point from the center returned, whatever rounding the steps
    // above and the move back from `origin` left.
    let center = circle.0 + origin.to_vec2();
    let radius = world.iter().map(|p| (*p - center).hypot()).fold(0.0, f64::max);
    (center.is_finite() && radius.is_finite()).then_some((center, radius))
}

/// The corners of the convex hull of `points`, counter-clockwise in a y-up frame, without points
/// on its edges. Fewer than three points, or points on one line, give their ends. Points that are
/// not finite are left out.
pub fn convex_hull(mut points: Vec<Point>) -> Vec<Point> {
    points.retain(|p| p.is_finite());
    // -0.0 and 0.0 are one coordinate: adding 0.0 turns -0.0 into 0.0, so the sort below puts
    // points with the same x in y order.
    for p in &mut points {
        *p = Point::new(p.x + 0.0, p.y + 0.0);
    }
    points.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    points.dedup();
    if points.len() < 3 {
        return points;
    }
    // Andrew's monotone chain: the lower chain left to right, then the upper chain right to left.
    let mut hull: Vec<Point> = Vec::with_capacity(points.len() + 1);
    chain(&mut hull, points.iter().copied());
    chain(&mut hull, points.iter().rev().copied());
    hull
}

/// Adds to `hull` the chain of `points` that turns left at every corner, without its last point,
/// which starts the next chain.
fn chain(hull: &mut Vec<Point>, points: impl Iterator<Item = Point>) {
    let start = hull.len();
    for p in points {
        while let [.., o, a] = hull[start..] {
            if (a - o).cross(p - o) > 0.0 {
                break;
            }
            hull.pop();
        }
        hull.push(p);
    }
    hull.pop();
}

/// Open straight line.
pub fn line(a: Point, b: Point) -> PathData {
    PathData::single(SubPath::polyline(&[a, b], false))
}

/// Bounding box of an arc segment when reference point `reference` (0…8) is placed on `anchor`.
pub fn arc_bbox(anchor: Point, reference: usize, length_x: f64, length_y: f64) -> Rect {
    let w = length_x.abs().max(1e-9);
    let h = length_y.abs().max(1e-9);
    let rp = crate::reference_point(Rect::new(0.0, 0.0, w, h), reference.min(8));
    Rect::new(anchor.x - rp.x, anchor.y - rp.y, anchor.x - rp.x + w, anchor.y - rp.y + h)
}

/// Arc segment from the Arc tool dialog: lengths, reference point, base axis, slope and open/closed.
pub fn arc_segment(anchor: Point, reference: usize, length_x: f64, length_y: f64, base_along_x: bool, slope: f64, closed: bool) -> PathData {
    let r = arc_bbox(anchor, reference, length_x, length_y).abs();
    let (a, b) = if base_along_x { (Point::new(r.x0, r.y0), Point::new(r.x1, r.y1)) } else { (Point::new(r.x0, r.y1), Point::new(r.x1, r.y0)) };
    arc(a, b, slope, closed, base_along_x)
}

/// Quarter-ellipse arc from `a` to `b` (Arc tool default: open). `slope` is −100…100
/// (concave…convex); 0 is a straight chord. A convex arc bulges toward the corner `(b.x, a.y)`,
/// and a closed arc closes through the corner `(a.x, b.y)`, so a closed arc at slope 100 is the
/// quarter-ellipse sector. The shape does not depend on `_base_along_x`: for a Y-base arc,
/// [`arc_segment`] passes ends on the box mirrored top to bottom.
pub fn arc(a: Point, b: Point, slope: f64, closed: bool, _base_along_x: bool) -> PathData {
    let t = slope.clamp(-100.0, 100.0) / 100.0;
    let corner = if t >= 0.0 { Point::new(b.x, a.y) } else { Point::new(a.x, b.y) };
    let k = KAPPA * t.abs();
    let h1 = if k == 0.0 { a } else { a + (corner - a) * k };
    let h2 = if k == 0.0 { b } else { b + (corner - b) * k };
    let mut anchors =
        vec![Anchor { p: a, h_in: a, h_out: h1, kind: AnchorKind::Corner }, Anchor { p: b, h_in: h2, h_out: b, kind: AnchorKind::Corner }];
    if closed {
        anchors.push(Anchor::corner(Point::new(a.x, b.y)));
    }
    PathData::single(SubPath::new(anchors, closed))
}

/// A circular arc from `start` to `end`: its circle's `center` and `radius`, and the turn from
/// `start` to `end` about the center in radians, positive the way the angle `atan2(y, x)` grows
/// (clockwise on the y-down page). The turn is never 0 and never a whole turn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CircularArc {
    pub start: Point,
    pub end: Point,
    pub center: Point,
    pub radius: f64,
    pub sweep: f64,
}

impl CircularArc {
    /// The arc from `start` to `end` that passes through `through`. `None` when two of the points
    /// are the same or the three lie on one line ([`circle_through`]).
    pub fn through(start: Point, end: Point, through: Point) -> Option<Self> {
        let (center, radius) = circle_through(start, end, through)?;
        let angle = |p: Point| (p.y - center.y).atan2(p.x - center.x);
        let a = angle(start);
        let to_end = (angle(end) - a).rem_euclid(TAU);
        let to_through = (angle(through) - a).rem_euclid(TAU);
        // The turn that goes past `through` on its way to `end`.
        let sweep = if to_through < to_end { to_end } else { to_end - TAU };
        Self::checked(start, end, center, radius, sweep)
    }

    /// The arc that leaves `start` heading along `direction` (its tangent there) and ends at
    /// `end`. `None` when `start` and `end` are the same, `direction` is zero, or `end` lies on the
    /// line through `start` along `direction` (no circle touches that line at `start` and passes
    /// through `end`). The same test as [`circle_through`] decides that: twice the area of the
    /// triangle `start`, `end` and `start + direction` scaled to the chord's length is at most
    /// 10⁻¹⁰ of the chord's length squared.
    pub fn leaving(start: Point, direction: Vec2, end: Point) -> Option<Self> {
        let len = direction.hypot();
        let chord = end - start;
        let c2 = chord.hypot2();
        if !(len.is_finite() && len > 0.0 && c2.is_finite() && c2 > 0.0) {
            return None;
        }
        let t = direction / len;
        // Twice the triangle's area with the tangent as long as the chord.
        let cross = t.cross(chord);
        if cross.is_nan() || (cross * c2.sqrt()).abs() <= 1e-10 * c2 {
            return None;
        }
        // The center lies on the normal at `start` on the side `end` is: `start + n * s` with
        // `|n * s - chord| = |s|`, so `s = |chord|² / (2 n·chord)`.
        let n = Vec2::new(-t.y, t.x);
        let s = c2 / (2.0 * n.dot(chord));
        let center = start + n * s;
        let radius = s.abs();
        let angle = |p: Point| (p.y - center.y).atan2(p.x - center.x);
        let a = angle(start);
        let to_end = (angle(end) - a).rem_euclid(TAU);
        // Leaving along `t`: the turn grows when `t` points the way the angle grows at `start`.
        let grows = Vec2::new(-(start.y - center.y), start.x - center.x).dot(t) > 0.0;
        let sweep = if grows { to_end } else { to_end - TAU };
        Self::checked(start, end, center, radius, sweep)
    }

    /// The arc that ends at `end` arriving along `direction` and starts at `start`: [`Self::leaving`]
    /// from `end` back along `-direction`, turned round.
    pub fn arriving(start: Point, end: Point, direction: Vec2) -> Option<Self> {
        let back = Self::leaving(end, -direction, start)?;
        Some(Self { start, end, center: back.center, radius: back.radius, sweep: -back.sweep })
    }

    fn checked(start: Point, end: Point, center: Point, radius: f64, sweep: f64) -> Option<Self> {
        let ok = center.is_finite() && radius.is_finite() && radius > 0.0 && sweep.is_finite() && sweep != 0.0 && sweep.abs() < TAU;
        ok.then_some(Self { start, end, center, radius, sweep })
    }

    /// The point at `t` (0 at `start`, 1 at `end`) along the arc.
    pub fn at(&self, t: f64) -> Point {
        let a = (self.start.y - self.center.y).atan2(self.start.x - self.center.x) + self.sweep * t;
        Point::new(self.center.x + self.radius * a.cos(), self.center.y + self.radius * a.sin())
    }

    /// The open path of the arc: an anchor at `start`, at `end`, and between them as many smooth
    /// anchors, evenly spaced, as keep each cubic piece to a quarter turn at most. The ends are the
    /// given points exactly.
    pub fn to_path(&self) -> PathData {
        let quarter = std::f64::consts::FRAC_PI_2;
        // A quarter turn and a hair more is still one piece.
        let pieces = ((self.sweep.abs() / quarter) - 1e-9).ceil().clamp(1.0, 4.0) as u32;
        let step = self.sweep / f64::from(pieces);
        // The handle length of a cubic that follows a circle through the turn `step`, per unit
        // of radius; negative when the arc runs the other way.
        let k = 4.0 / 3.0 * (step / 4.0).tan();
        let a0 = (self.start.y - self.center.y).atan2(self.start.x - self.center.x);
        let mut anchors = Vec::with_capacity(pieces as usize + 1);
        for i in 0..=pieces {
            let a = a0 + step * f64::from(i);
            let (cos, sin) = (a.cos(), a.sin());
            let p = if i == 0 {
                self.start
            } else if i == pieces {
                self.end
            } else {
                Point::new(self.center.x + self.radius * cos, self.center.y + self.radius * sin)
            };
            // The handle along the tangent the way the arc runs.
            let d = Vec2::new(-sin, cos) * (self.radius * k);
            let h_in = if i == 0 { p } else { p - d };
            let h_out = if i == pieces { p } else { p + d };
            let kind = if i == 0 || i == pieces { AnchorKind::Corner } else { AnchorKind::Smooth };
            anchors.push(Anchor { p, h_in, h_out, kind });
        }
        PathData::single(SubPath::new(anchors, false))
    }

    /// [`Self::to_path`] with a smooth anchor at `via`, a point on the arc such as the one
    /// [`Self::through`] passes through, so the path passes through it exactly: the arc to `via`
    /// and the arc on from it, each cut into quarter turns at most. A `via` at an end, or off the
    /// stretch between the ends, gives [`Self::to_path`].
    pub fn to_path_via(&self, via: Point) -> PathData {
        let angle = |p: Point| (p.y - self.center.y).atan2(p.x - self.center.x);
        let turn = (angle(via) - angle(self.start)).rem_euclid(TAU);
        // The turn from `start` to `via` the way the arc runs.
        let to_via = if self.sweep > 0.0 { turn } else { turn - TAU };
        let share = to_via / self.sweep;
        if !(share > 0.0 && share < 1.0) || via == self.start || via == self.end {
            return self.to_path();
        }
        let first = Self { end: via, sweep: to_via, ..*self }.to_path();
        let second = Self { start: via, sweep: self.sweep - to_via, ..*self }.to_path();
        let (Some(a), Some(b)) = (first.subpaths.into_iter().next(), second.subpaths.into_iter().next()) else { return self.to_path() };
        let mut anchors: Vec<Anchor> = a.anchors.iter().copied().collect();
        let mut rest = b.anchors.iter().copied();
        if let (Some(joint), Some(next)) = (anchors.last_mut(), rest.next()) {
            joint.h_out = next.h_out;
            joint.kind = AnchorKind::Smooth;
        }
        anchors.extend(rest);
        PathData::single(SubPath::new(anchors, false))
    }
}

/// Logarithmic spiral with decay per full wind (`segments` quarter turns, at most 1000).
pub fn spiral(center: Point, radius: f64, decay_percent: f64, segments: u32, clockwise: bool) -> PathData {
    let segments = segments.min(1000);
    let decay = (decay_percent / 100.0).clamp(0.05, 0.9999);
    let step_decay = decay.powf(0.25);
    let dir = if clockwise { 1.0 } else { -1.0 };
    // The radius shrinks by `decay` each full wind: r(φ) = radius · e^(kφ).
    let k = decay.ln() / TAU;
    // Handle lengths per unit of the derivative below, at a segment's outer and inner end: √r
    // changes evenly with the curve's parameter along each quarter turn. Both are KAPPA when the
    // radius does not shrink, and the curve stays within 0.8% of the spiral's radius at 20% decay.
    let outer = 2.0 * KAPPA * (step_decay.sqrt() - 1.0) / step_decay.ln();
    let inner = outer / step_decay.sqrt();
    let mut anchors = Vec::new();
    let mut r = radius;
    for i in 0..=segments {
        let a = dir * (i as f64) * PI / 2.0;
        let (cos, sin) = (a.cos(), a.sin());
        let p = Point::new(center.x + r * cos, center.y + r * sin);
        // The spiral's derivative by the angle turned: the radius changes along the radial
        // direction while the point turns along the circle's tangent.
        let d = Vec2::new(cos, sin) * (r * k) + Vec2::new(-sin, cos) * (r * dir);
        let h_in = p - d * inner;
        let h_out = p + d * outer;
        anchors.push(Anchor { p, h_in: if i == 0 { p } else { h_in }, h_out: if i == segments { p } else { h_out }, kind: AnchorKind::Smooth });
        r *= step_decay;
    }
    // Illustrator spirals wind inward from the outer point; reverse so the path starts at the centre end.
    let mut sp = SubPath::new(anchors, false);
    sp.reverse();
    PathData::single(sp)
}

/// Configurable spiral with `turns` revolutions (`0.25..=50.0`), `divergence` radial growth power
/// (`0.05..=20.0`, `1.0` = uniform Archimedean spacing) and `inner_radius` fraction (`0.0..=0.99`).
pub fn spiral_configured(center: Point, radius: f64, turns: f64, divergence: f64, inner_radius: f64, clockwise: bool) -> PathData {
    let turns = if turns.is_finite() { turns.clamp(0.25, 50.0) } else { 3.0 };
    let div = if divergence.is_finite() { divergence.clamp(0.05, 20.0) } else { 1.0 };
    let inner_frac = if inner_radius.is_finite() { inner_radius.clamp(0.0, 0.99) } else { 0.0 };
    let r_outer = if radius.is_finite() { radius.abs().max(0.01) } else { 50.0 };
    let r_inner = r_outer * inner_frac;
    let steps = (turns * 4.0).round().clamp(1.0, 200.0) as usize;
    let dir = if clockwise { 1.0 } else { -1.0 };
    let total_angle = dir * turns * TAU;
    let dtheta = (turns * TAU) / (steps as f64);
    let k = if dtheta > 1e-6 { KAPPA / dtheta } else { KAPPA };
    let mut anchors = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let u = (i as f64) / (steps as f64);
        let theta = u * total_angle;
        let f = if u <= 0.0 { 0.0 } else { u.powf(div) };
        let r = r_inner + (r_outer - r_inner) * f;
        let (cos, sin) = (theta.cos(), theta.sin());
        let p = Point::new(center.x + r * cos, center.y + r * sin);
        let dr_du = if u > 1e-9 {
            (r_outer - r_inner) * div * u.powf(div - 1.0)
        } else if (div - 1.0).abs() < 1e-9 {
            r_outer - r_inner
        } else {
            0.0
        };
        let dx_du = dr_du * cos - r * sin * total_angle;
        let dy_du = dr_du * sin + r * cos * total_angle;
        let d = Vec2::new(dx_du, dy_du) * (k / (steps as f64));
        let h_in = if i == 0 { p } else { p - d };
        let h_out = if i == steps { p } else { p + d };
        anchors.push(Anchor { p, h_in, h_out, kind: AnchorKind::Smooth });
    }
    PathData::single(SubPath::new(anchors, false))
}

/// Rotatable 3D box inscribed in `r`, rotated by `(angle_x, angle_y, angle_z)` degrees and using
/// orthographic parallel projection per axis when `parallel_*` is true or perspective foreshortening
/// when false. Emits the visible front-facing quad faces with clockwise winding.
pub fn box3d(r: Rect, angle_x: f64, angle_y: f64, angle_z: f64, parallel_x: bool, parallel_y: bool, parallel_z: bool) -> PathData {
    let r = r.abs();
    if r.width() <= 1e-9 || r.height() <= 1e-9 {
        return rectangle(r);
    }
    let rx = if angle_x.is_finite() { angle_x.to_radians() } else { 30.0_f64.to_radians() };
    let ry = if angle_y.is_finite() { angle_y.to_radians() } else { 35.0_f64.to_radians() };
    let rz = if angle_z.is_finite() { angle_z.to_radians() } else { 0.0 };
    let (sx, cx) = rx.sin_cos();
    let (sy, cy) = ry.sin_cos();
    let (sz, cz) = rz.sin_cos();

    let transform_pt = |mut x: f64, mut y: f64, mut z: f64| -> (f64, f64, f64) {
        if !parallel_x {
            let k = 1.0 - 0.22 * x;
            y *= k;
            z *= k;
        }
        if !parallel_y {
            let k = 1.0 - 0.22 * y;
            x *= k;
            z *= k;
        }
        // Rotate around X
        let (y1, z1) = (y * cx - z * sx, y * sx + z * cx);
        // Rotate around Y
        let (x2, z2) = (x * cy + z1 * sy, -x * sy + z1 * cy);
        // Rotate around Z
        let (x3, y3) = (x2 * cz - y1 * sz, x2 * sz + y1 * cz);
        let persp = if parallel_z { 1.0 } else { 1.0 / (1.0 - 0.25 * z2).max(0.2) };
        (x3 * persp, y3 * persp, z2)
    };

    let raw_verts: [(f64, f64, f64); 8] = [
        transform_pt(-1.0, -1.0, -1.0),
        transform_pt(1.0, -1.0, -1.0),
        transform_pt(1.0, 1.0, -1.0),
        transform_pt(-1.0, 1.0, -1.0),
        transform_pt(-1.0, -1.0, 1.0),
        transform_pt(1.0, -1.0, 1.0),
        transform_pt(1.0, 1.0, 1.0),
        transform_pt(-1.0, 1.0, 1.0),
    ];

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &(vx, vy, _) in &raw_verts {
        min_x = min_x.min(vx);
        max_x = max_x.max(vx);
        min_y = min_y.min(vy);
        max_y = max_y.max(vy);
    }
    let span_x = (max_x - min_x).max(1e-6);
    let span_y = (max_y - min_y).max(1e-6);
    let proj = |i: usize| -> Point {
        let (vx, vy, _) = raw_verts[i];
        Point::new(r.x0 + (vx - min_x) / span_x * r.width(), r.y0 + (vy - min_y) / span_y * r.height())
    };

    // 6 cube faces with outward-pointing vertex order in 3D.
    const FACES: [[usize; 4]; 6] = [
        [4, 5, 6, 7], // +Z front
        [1, 0, 3, 2], // -Z back
        [0, 4, 7, 3], // -X left
        [5, 1, 2, 6], // +X right
        [0, 1, 5, 4], // -Y top
        [7, 6, 2, 3], // +Y bottom
    ];

    let mut faces_with_depth: Vec<(f64, SubPath)> = Vec::new();
    for idx in FACES {
        let z_avg = (raw_verts[idx[0]].2 + raw_verts[idx[1]].2 + raw_verts[idx[2]].2 + raw_verts[idx[3]].2) * 0.25;
        let pts = [proj(idx[0]), proj(idx[1]), proj(idx[2]), proj(idx[3])];
        let sp = SubPath::polyline(&pts, true);
        // Outward face in camera space has positive signed area (clockwise on screen, y down). A
        // face with negative area faces away from the viewer and is hidden behind the others.
        if sp.signed_area() > 1e-4 {
            faces_with_depth.push((z_avg, sp));
        }
    }
    faces_with_depth.sort_by(|a, b| a.0.total_cmp(&b.0));
    let subpaths: Vec<SubPath> = faces_with_depth.into_iter().map(|(_, sp)| sp).collect();
    if subpaths.is_empty() { rectangle(r) } else { PathData::new(subpaths) }
}

/// The largest grid divider skew, in percent either way.
pub const GRID_SKEW_MAX: f64 = 500.0;

/// Where a divider at fraction `t` (0..1) of a grid's extent lands under `skew` percent: evenly
/// spaced at 0, crowded toward 1 by a positive skew and toward 0 by a negative one (`t` raised to
/// 1 + |skew| / 100 from the far end).
fn skewed(t: f64, skew: f64) -> f64 {
    // NaN reads as no skew.
    let k = 1.0 + skew.abs().min(GRID_SKEW_MAX) / 100.0;
    if skew > 0.0 {
        1.0 - (1.0 - t).powf(k)
    } else if skew < 0.0 {
        t.powf(k)
    } else {
        t
    }
}

/// Rectangular grid, bottom object first: the outside as one rectangle (`frame`) or as its four
/// sides (top, bottom, left, right), then the horizontal and the vertical dividers as open lines.
/// A positive `h_skew` crowds the horizontal dividers toward the top and a positive `v_skew` the
/// vertical ones toward the right (percent, see [`GRID_SKEW_MAX`]). Each divider count is at most 1000.
pub fn rectangular_grid(r: Rect, (h_dividers, h_skew): (u32, f64), (v_dividers, v_skew): (u32, f64), frame: bool) -> Vec<PathData> {
    let (h_dividers, v_dividers) = (h_dividers.min(1000), v_dividers.min(1000));
    let r = r.abs();
    let (tl, tr, br, bl) = (Point::new(r.x0, r.y0), Point::new(r.x1, r.y0), Point::new(r.x1, r.y1), Point::new(r.x0, r.y1));
    let mut out = if frame { vec![rectangle(r)] } else { vec![line(tl, tr), line(bl, br), line(tl, bl), line(tr, br)] };
    for i in 1..=h_dividers {
        // From the top down: toward the top is toward 0.
        let y = r.y0 + r.height() * skewed(i as f64 / (h_dividers + 1) as f64, -h_skew);
        out.push(line(Point::new(r.x0, y), Point::new(r.x1, y)));
    }
    for i in 1..=v_dividers {
        let x = r.x0 + r.width() * skewed(i as f64 / (v_dividers + 1) as f64, v_skew);
        out.push(line(Point::new(x, r.y0), Point::new(x, r.y1)));
    }
    out
}

/// Polar grid, bottom object first: the concentric ellipses from the outside in, then the radial
/// dividers from the top one clockwise. A positive `c_skew` crowds the ellipses toward the outside
/// and a positive `r_skew` the radial dividers clockwise of the top one (percent, see
/// [`GRID_SKEW_MAX`]). With `compound`, the ellipses pair up from the outside in into rings (two
/// subpaths, the inner one reversed so that it is a hole under either fill rule); an odd one out
/// is the innermost ellipse alone. Each count is at most 1000.
pub fn polar_grid(r: Rect, (concentric, c_skew): (u32, f64), (radial, r_skew): (u32, f64), compound: bool) -> Vec<PathData> {
    let (concentric, radial) = (concentric.min(1000), radial.min(1000));
    let r = r.abs();
    let c = r.center();
    let mut out: Vec<PathData> = Vec::new();
    for i in (1..=concentric + 1).rev() {
        let f = skewed(i as f64 / (concentric + 1) as f64, c_skew);
        let mut e = ellipse(Rect::from_center_size(c, (r.width() * f, r.height() * f)));
        // Every second ellipse from the outside is the hole of the one before it.
        match out.last_mut().filter(|_| compound && (concentric + 1 - i) % 2 == 1) {
            Some(ring) => {
                e.reverse();
                ring.subpaths.append(&mut e.subpaths);
            }
            None => out.push(e),
        }
    }
    // Solve in unit-circle coordinates so the same rays stay well conditioned for thin ellipses.
    // The outer ellipse uses this exact four-cubic geometry, scaled independently on each axis.
    let unit = ellipse(Rect::new(-1.0, -1.0, 1.0, 1.0));
    let outer = &unit.subpaths[0];
    // No dividers at 0 (the loop never divides by it).
    for i in 0..radial {
        // The turn runs clockwise on screen: clockwise of the top is toward its start.
        let a = -PI / 2.0 + TAU * skewed(i as f64 / radial as f64, -r_skew);
        let direction = Vec2::new(a.cos(), a.sin());
        let segment = ((a + PI).rem_euclid(TAU) / (PI / 2.0)) as usize;
        let curve = outer.segment(segment.min(3));
        use kurbo::ParamCurve as _;
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..48 {
            let mid = (lo + hi) / 2.0;
            if direction.cross(curve.eval(mid).to_vec2()) < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let tip = curve.eval((lo + hi) / 2.0);
        out.push(line(c, Point::new(c.x + r.width() / 2.0 * tip.x, c.y + r.height() / 2.0 * tip.y)));
    }
    out
}


#[cfg(test)]
#[path = "shapes_tests.rs"]
mod tests;
