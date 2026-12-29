//! Shapes: traced outlines that are a circle, an ellipse, a rectangle (its corners square or
//! rounded) or a regular polygon are told so, and come out as exactly that shape.
//!
//! An outline is a shape when every point of it lies within a small tolerance of the shape that
//! its own area, middle and extents describe: nothing is taken for a shape that it merely
//! resembles.

use geom::{Affine, ParamCurve, PathData, Point, Rect, SubPath, shapes};

/// A shape an outline was found to be (pixel coordinates; angles in degrees, clockwise on screen).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TracedShape {
    /// A rectangle `width` × `height` about `center`, turned by `rotation`, its corners rounded
    /// with `radius` (0: square corners).
    Rectangle { center: Point, width: f64, height: f64, radius: f64, rotation: f64 },
    /// An ellipse with radii `rx` and `ry` about `center`, turned by `rotation` (a circle: equal
    /// radii, no rotation).
    Ellipse { center: Point, rx: f64, ry: f64, rotation: f64 },
    /// A regular polygon: its first corner `rotation` from straight up.
    Polygon { center: Point, radius: f64, sides: u32, rotation: f64 },
}

impl TracedShape {
    /// The shape's outline.
    pub fn path(&self) -> PathData {
        let turned = |p: PathData, c: Point, deg: f64| p.transformed(Affine::rotate_about(deg.to_radians(), c));
        match *self {
            TracedShape::Rectangle { center, width, height, radius, rotation } => {
                let r = Rect::from_center_size(center, (width, height));
                turned(if radius > 0.0 { shapes::rounded_rectangle(r, radius) } else { shapes::rectangle(r) }, center, rotation)
            }
            TracedShape::Ellipse { center, rx, ry, rotation } => {
                turned(shapes::ellipse(Rect::from_center_size(center, (2.0 * rx, 2.0 * ry))), center, rotation)
            }
            TracedShape::Polygon { center, radius, sides, rotation } => shapes::polygon(center, radius, sides, rotation),
        }
    }
}

/// How near (px) a sharp corner the outline may fall short of it, and by how much more than
/// elsewhere: anti-aliasing and blur take that much off a corner.
const CORNER: f64 = 3.0;
const CORNER_SLACK: f64 = 0.75;

/// How far a point may lie from the shape: half a pixel, and for large shapes 0.2% of their size.
fn tolerance(size: f64) -> f64 {
    (0.002 * size).max(0.5)
}

/// Shape tolerance scaled by `rapikan` (`0.0..=100.0`):
/// - `0.0` reproduces [`tolerance`] identically (`0.2%`, min `0.5 px`).
/// - `100.0` allows up to `1.0%` of the shape size.
fn tolerance_with_rapikan(size: f64, rapikan: f64) -> f64 {
    let u = if rapikan.is_finite() { (rapikan / 100.0).clamp(0.0, 1.0) } else { 0.0 };
    if u <= 0.0 {
        return tolerance(size);
    }
    let frac = 0.002 + 0.008 * u;
    (frac * size).max(0.5)
}

/// Relaxed verification tolerance applied only after a high-confidence MLP proposal.
pub(crate) struct Relax {
    pub frac: f64,
    pub min_px: f64,
}

fn traced_shape_class(shape: &TracedShape) -> u8 {
    match *shape {
        TracedShape::Ellipse { .. } => crate::shape_ai::CLASS_ELLIPSE,
        TracedShape::Rectangle { radius, .. } if radius <= 0.0 => crate::shape_ai::CLASS_RECT,
        TracedShape::Rectangle { .. } => crate::shape_ai::CLASS_ROUNDED_RECT,
        TracedShape::Polygon { .. } => crate::shape_ai::CLASS_POLYGON,
    }
}

/// The shape the closed outline `sp` is, if it is one (and at least 6 px across), using default
/// legacy tolerance (`rapikan = 0`).
#[allow(dead_code)]
pub(crate) fn recognise(sp: &SubPath, hard: bool) -> Option<TracedShape> {
    recognise_with_rapikan(sp, hard, 0.0)
}

/// Runs strict pure-logic shape recognition first; only when it returns `None` and
/// `params.smart_shapes` is enabled does it ask the tiny MLP for a class proposal, then re-runs
/// geometric verification with bounded tolerance and accepts only if the fitted class matches.
pub(crate) fn recognise_smart(sp: &SubPath, hard: bool, params: &crate::TraceParams) -> Option<TracedShape> {
    let strict = recognise_with_rapikan(sp, hard, params.rapikan);
    if strict.is_some() || !params.smart_shapes {
        return strict;
    }
    let feat = crate::shape_ai::features::outline_features(sp)?;
    let (cls, prob) = crate::shape_ai::mlp::classify(&feat)?;
    if cls == crate::shape_ai::CLASS_FREE || prob < crate::shape_ai::SMART_MIN_PROB {
        return None;
    }
    let relax = Relax {
        frac: crate::shape_ai::SMART_RELAX_FRAC,
        min_px: crate::shape_ai::SMART_RELAX_MIN_PX,
    };
    let cand = recognise_inner(sp, hard, params.rapikan.max(50.0), Some(relax))?;
    (traced_shape_class(&cand) == cls).then_some(cand)
}

/// The shape the closed outline `sp` is, if it is one (and at least 6 px across), with
/// tolerance scaled smoothly by `rapikan` (`0.0..=100.0`, max ~1% of shape size).
pub(crate) fn recognise_with_rapikan(sp: &SubPath, hard: bool, rapikan: f64) -> Option<TracedShape> {
    recognise_inner(sp, hard, rapikan, None)
}

fn recognise_inner(sp: &SubPath, hard: bool, rapikan: f64, relax: Option<Relax>) -> Option<TracedShape> {
    if !sp.closed || sp.anchors.len() < 2 {
        return None;
    }
    // Points all along the outline.
    let pts: Vec<Point> = (0..sp.segment_count()).flat_map(|i| (0..24).map(move |k| sp.segment(i).eval(f64::from(k) / 24.0))).collect();
    let n = pts.len();
    if n < 8 || !pts.iter().all(|p| p.x.is_finite() && p.y.is_finite()) {
        return None;
    }
    // Area, middle and second moments of the polygon through them.
    let (mut area2, mut cx, mut cy) = (0.0, 0.0, 0.0);
    for i in 0..n {
        let (a, b) = (pts[i], pts[(i + 1) % n]);
        let cross = a.x * b.y - b.x * a.y;
        area2 += cross;
        cx += (a.x + b.x) * cross;
        cy += (a.y + b.y) * cross;
    }
    let area = area2.abs() / 2.0;
    if area < 20.0 {
        return None;
    }
    let c = Point::new(cx / (3.0 * area2), cy / (3.0 * area2));
    let (mut ixx, mut iyy, mut ixy) = (0.0, 0.0, 0.0);
    for i in 0..n {
        let (a, b) = (pts[i] - c, pts[(i + 1) % n] - c);
        let cross = a.x * b.y - b.x * a.y;
        ixx += (a.x * a.x + a.x * b.x + b.x * b.x) * cross;
        iyy += (a.y * a.y + a.y * b.y + b.y * b.y) * cross;
        ixy += (a.x * b.y + 2.0 * a.x * a.y + 2.0 * b.x * b.y + b.x * a.y) * cross;
    }
    // Per unit of area: the variances of x and y and their covariance.
    let (sxx, syy, sxy) = (ixx / (6.0 * area2), iyy / (6.0 * area2), ixy / (12.0 * area2));
    let mean = (sxx + syy) / 2.0;
    let spread = ((sxx - syy) / 2.0).hypot(sxy);
    let (major, minor) = (mean + spread, (mean - spread).max(0.0));
    // The direction of the longer axis (none when the shape is as wide every way).
    let axis = if spread < 0.01 * mean { 0.0 } else { 0.5 * (2.0 * sxy).atan2(sxx - syy) };
    let size = 4.0 * major.sqrt();
    // (An outline without anti-aliasing is only known to about half a pixel.)
    let base_tol = tolerance_with_rapikan(size, rapikan);
    // Keep non-AA slack from pushing shape tolerance past ~1% when rapikan is active.
    let tol = if rapikan > 0.0 {
        (base_tol * if hard { 1.15 } else { 1.0 }).min((0.010 * size).max(0.75))
    } else {
        base_tol * if hard { 1.5 } else { 1.0 }
    };
    let tol = if let Some(r) = relax {
        tol.max(r.frac * size).max(r.min_px)
    } else {
        tol
    };
    if size < 6.0 || !size.is_finite() {
        return None;
    }
    let local = |p: Point, angle: f64| {
        let d = p - c;
        (d.x * angle.cos() + d.y * angle.sin(), d.y * angle.cos() - d.x * angle.sin())
    };

    // An ellipse: its radii are twice the roots of its variances.
    let (rx, ry) = (2.0 * major.sqrt(), 2.0 * minor.sqrt());
    if ry > 2.0 {
        let off = pts.iter().map(|&p| {
            let (x, y) = local(p, axis);
            // Scaled to a circle: how far from it, in pixels of the larger radius (no nearer than
            // that to the ellipse: a long thin bar is no flat ellipse).
            ((x / rx).hypot(y / ry) - 1.0).abs() * rx
        });
        if off.fold(0.0, f64::max) <= tol {
            // Protect clean regular polygons (e.g. a small octagon with straight sides & corners)
            // from being swallowed by the looser ellipse/circle tolerance.
            let straight_sides = (0..sp.segment_count())
                .filter(|&i| sp.segment_is_line(i) && sp.segment(i).p0.distance(sp.segment(i).p3) >= 4.0)
                .count();
            let looks_like_polygon = rapikan > 0.0 && straight_sides >= 5;
            if !looks_like_polygon {
                // Radii this close are a circle's, of the outline's area: a circle without anti-aliasing
                // is fitted a little wider one way than the other.
                let circle = (rx - ry).abs() <= 2.0 * tol;
                let (rx, ry) = if circle { ((rx * ry).sqrt(), (rx * ry).sqrt()) } else { (rx, ry) };
                return Some(TracedShape::Ellipse { center: c, rx, ry, rotation: if circle { 0.0 } else { axis.to_degrees() } });
            }
        }
    }

    // A rectangle. Its sides run along its longest straight side if it has one, else along the
    // longer axis of its area (a blurred one may have no side that is straight), or the pixels.
    let quarter = std::f64::consts::FRAC_PI_2;
    let folded = |a: f64| a - quarter * (a / quarter).round();
    let side = (0..sp.segment_count())
        .filter(|&i| sp.segment_is_line(i))
        .map(|i| sp.segment(i))
        .max_by(|a, b| a.p0.distance(a.p3).total_cmp(&b.p0.distance(b.p3)))
        .map(|s| folded((s.p3 - s.p0).y.atan2((s.p3 - s.p0).x)));
    let mut best_rect: Option<(f64, TracedShape)> = None;
    let angles: [Option<f64>; 3] = if rapikan > 0.0 {
        [Some(0.0), side, Some(folded(axis))]
    } else {
        [side, Some(0.0), Some(folded(axis))]
    };
    for angle in angles.into_iter().flatten() {
        let xy: Vec<(f64, f64)> = pts.iter().map(|&p| local(p, angle)).collect();
        let (hw, hh) = xy.iter().fold((0.0f64, 0.0f64), |m, p| (m.0.max(p.0.abs()), m.1.max(p.1.abs())));
        // (Its half sizes: where its sides lie on average, not where their farthest points do.)
        let side = |far: f64, upright: bool, other: f64| {
            let on: Vec<f64> = xy
                .iter()
                .map(|p| if upright { (p.0, p.1) } else { (p.1, p.0) })
                .filter(|&(a, b)| a.abs() >= far - 0.5 && b.abs() <= other - CORNER)
                .map(|(a, _)| a.abs())
                .collect();
            if on.len() >= 4 { on.iter().sum::<f64>() / on.len() as f64 } else { far }
        };
        let (hw, hh) = (side(hw, true, hh), side(hh, false, hw));
        if hw <= 2.0 || hh <= 2.0 {
            continue;
        }
        // How far the outline is from the rectangle with corners of `radius`, at worst; the points
        // by its corners `slack` nearer than they are.
        let off = |radius: f64, slack: f64| {
            let each = xy.iter().map(|&(x, y)| {
                let (qx, qy) = (x.abs() - hw + radius, y.abs() - hh + radius);
                let d = (qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0) - radius).abs();
                if x.abs() > hw - CORNER && y.abs() > hh - CORNER { (d - slack).max(0.0) } else { d }
            });
            each.fold(0.0, f64::max)
        };
        let rectangle = |radius: f64| TracedShape::Rectangle { center: c, width: 2.0 * hw, height: 2.0 * hh, radius, rotation: angle.to_degrees() };
        let improves = |best: &Option<(f64, TracedShape)>, err: f64| match best {
            None => true,
            Some((best_err, TracedShape::Rectangle { rotation, .. })) if *rotation == 0.0 && angle.abs() > 0.0 => {
                // Only tilt away from an already-valid upright fit if the tilted angle is much better.
                err + 0.35 < *best_err
            }
            Some((best_err, _)) => err + 0.05 < *best_err,
        };
        // Square corners (anti-aliasing and blur take a little off a corner: that is no radius).
        // (Not of a thin bar: it is all corners, and would pass for a rectangle whatever it is.)
        let sq_err = off(0.0, if hw.min(hh) >= 2.0 * CORNER { CORNER_SLACK } else { 0.0 });
        if sq_err <= tol {
            let cand = (sq_err, rectangle(0.0));
            if rapikan <= 0.0 {
                return Some(cand.1);
            }
            if improves(&best_rect, cand.0) {
                best_rect = Some(cand);
            }
            continue;
        }
        // Rounded ones: the radius that fits best, near the one the area says ((4 − π) r² is missing).
        let by_area = ((4.0 * hw * hh - area) / (4.0 - std::f64::consts::PI)).max(0.0).sqrt();
        let radii = (0..=40).map(|k| by_area + (f64::from(k) - 20.0) * 0.15).filter(|r| (CORNER..=hw.min(hh)).contains(r));
        if let Some((err, radius)) = radii.map(|r| (off(r, 0.0), r)).min_by(|a, b| a.0.total_cmp(&b.0)).filter(|best| best.0 <= tol) {
            let cand = (err, rectangle(radius));
            if rapikan <= 0.0 {
                return Some(cand.1);
            }
            if improves(&best_rect, cand.0) {
                best_rect = Some(cand);
            }
        }
    }
    if let Some((_, rect)) = best_rect {
        return Some(rect);
    }

    // A regular polygon: going round it, its outline is nearest its middle once a side and farthest
    // once a corner. The sides are as many as that happens most strongly for, the corners where
    // it is farthest, the size what the area says.
    let polar: Vec<(f64, f64)> = pts.iter().map(|&p| ((p - c).hypot(), (p - c).y.atan2((p - c).x))).collect();
    let weights: Vec<f64> = (0..n).map(|i| (polar[(i + 1) % n].1 - polar[i].1).sin().abs()).collect();
    let mean = polar.iter().zip(&weights).map(|(p, w)| p.0 * w).sum::<f64>() / weights.iter().sum::<f64>().max(1e-9);
    let wave = |sides: u32| {
        polar.iter().zip(&weights).fold((0.0, 0.0), |m, (p, w)| {
            (m.0 + (p.0 - mean) * w * (f64::from(sides) * p.1).cos(), m.1 + (p.0 - mean) * w * (f64::from(sides) * p.1).sin())
        })
    };
    let (sides, re, im, _) = (3..=12u32)
        .map(|sides| {
            let (re, im) = wave(sides);
            (sides, re, im, re.hypot(im))
        })
        .max_by(|a, b| a.3.total_cmp(&b.3))?;
    let corner = im.atan2(re) / f64::from(sides);
    // (More exactly: by the outline's own corners, where it has them there.)
    let step = 2.0 * std::f64::consts::PI / f64::from(sides);
    let turns: Vec<f64> = sp
        .anchors
        .iter()
        .map(|a| ((a.p - c).y.atan2((a.p - c).x) - corner, (a.p - c).hypot()))
        .map(|(d, far)| (d - step * (d / step).round(), far))
        .filter(|&(d, far)| (d * far).abs() <= CORNER && far > 0.9 * mean)
        .map(|(d, _)| d)
        .collect();
    let corner = corner + turns.iter().sum::<f64>() / turns.len().max(1) as f64;
    let radius = (2.0 * area / (f64::from(sides) * (2.0 * std::f64::consts::PI / f64::from(sides)).sin())).sqrt();
    let rotation = (corner.to_degrees() + 90.0).rem_euclid(360.0 / f64::from(sides));
    let shape = TracedShape::Polygon { center: c, radius, sides, rotation };
    let ideal: Vec<Point> = shape.path().subpaths.first()?.anchors.iter().map(|a| a.p).collect();
    // Every point of the outline lies on one of the polygon's sides (by its corners, nearly).
    let side_length = 2.0 * radius * (std::f64::consts::PI / f64::from(sides)).sin();
    let on_a_side = |p: Point| {
        let slack = if side_length >= 4.0 * CORNER && ideal.iter().any(|q| q.distance(p) <= CORNER) { CORNER_SLACK } else { 0.0 };
        (0..ideal.len()).any(|i| {
            let (a, b) = (ideal[i], ideal[(i + 1) % ideal.len()]);
            let t = ((p - a).dot(b - a) / (b - a).hypot2()).clamp(0.0, 1.0);
            p.distance(a + (b - a) * t) <= tol + slack
        })
    };
    if radius > 3.0 && pts.iter().all(|&p| on_a_side(p)) {
        // Four equal sides are a square: a rectangle, its sides half a right angle from its corners.
        let side = radius * std::f64::consts::SQRT_2;
        let turned = (rotation + 45.0).rem_euclid(90.0);
        let square = TracedShape::Rectangle {
            center: c,
            width: side,
            height: side,
            radius: 0.0,
            rotation: if turned > 45.0 { turned - 90.0 } else { turned },
        };
        return Some(if sides == 4 { square } else { shape });
    }

    // Compact small-dot restoration (when `rapikan >= 25`): turns lumpy raster-traced
    // polka/stipple/splatter dots (`size <= 54 px`) into crisp analytical circles or
    // smooth ellipses, while strictly rejecting irregular shapes (crescents, V-splashes,
    // stars, sharp polygons).
    if rapikan >= 25.0 && size <= 54.0 && ry > 2.0 && rx / ry <= 1.85 {
        let perim: f64 = (0..n).map(|i| pts[i].distance(pts[(i + 1) % n])).sum();
        let circularity = if perim > 1e-6 { 4.0 * std::f64::consts::PI * area / (perim * perim) } else { 0.0 };
        if circularity >= 0.72 {
            let mut sum_sq = 0.0;
            let mut max_rel = 0.0f64;
            for &p in &pts {
                let (x, y) = local(p, axis);
                let rel = ((x / rx).hypot(y / ry) - 1.0).abs();
                sum_sq += rel * rel;
                max_rel = max_rel.max(rel);
            }
            let rms_rel = (sum_sq / n as f64).sqrt();
            if rms_rel <= 0.16 && max_rel <= 0.34 {
                let snap_circle = (rx / ry) <= 1.32;
                let (out_rx, out_ry, rot) = if snap_circle {
                    let r = (rx * ry).sqrt();
                    (r, r, 0.0)
                } else {
                    (rx, ry, axis.to_degrees())
                };
                return Some(TracedShape::Ellipse { center: c, rx: out_rx, ry: out_ry, rotation: rot });
            }
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is(shape: TracedShape) -> Option<TracedShape> {
        recognise(shape.path().subpaths.first().unwrap(), false)
    }

    #[test]
    fn each_shape_is_told_from_its_own_outline() {
        let c = Point::new(60.3, 45.6);
        match is(TracedShape::Ellipse { center: c, rx: 20.0, ry: 20.0, rotation: 0.0 }) {
            Some(TracedShape::Ellipse { center, rx, ry, rotation }) => {
                assert!(center.distance(c) < 0.05 && (rx - 20.0).abs() < 0.05 && rx == ry && rotation == 0.0, "{center:?} {rx} {ry}")
            }
            other => panic!("{other:?}"),
        }
        match is(TracedShape::Ellipse { center: c, rx: 30.0, ry: 12.0, rotation: 25.0 }) {
            Some(TracedShape::Ellipse { rx, ry, rotation, .. }) => {
                assert!((rx - 30.0).abs() < 0.3 && (ry - 12.0).abs() < 0.3 && (rotation - 25.0).abs() < 0.5, "{rx} {ry} {rotation}")
            }
            other => panic!("{other:?}"),
        }
        match is(TracedShape::Rectangle { center: c, width: 50.0, height: 20.0, radius: 0.0, rotation: 10.0 }) {
            Some(TracedShape::Rectangle { width, height, radius, rotation, .. }) => {
                assert!((width - 50.0).abs() < 0.1 && (height - 20.0).abs() < 0.1 && radius == 0.0 && (rotation - 10.0).abs() < 0.1)
            }
            other => panic!("{other:?}"),
        }
        match is(TracedShape::Rectangle { center: c, width: 50.0, height: 30.0, radius: 8.0, rotation: 0.0 }) {
            Some(TracedShape::Rectangle { width, radius, .. }) => {
                assert!((width - 50.0).abs() < 0.2 && (radius - 8.0).abs() < 0.5, "{width} {radius}")
            }
            other => panic!("{other:?}"),
        }
        for sides in [3, 5, 6, 8] {
            match is(TracedShape::Polygon { center: c, radius: 25.0, sides, rotation: 7.0 }) {
                Some(TracedShape::Polygon { radius, sides: n, rotation, .. }) => {
                    assert!(n == sides && (radius - 25.0).abs() < 0.1 && (rotation - 7.0).abs() < 0.1, "{sides}: {radius} {rotation}")
                }
                other => panic!("{sides} sides: {other:?}"),
            }
        }
    }

    #[test]
    fn what_only_resembles_a_shape_is_none() {
        // A star, an L, a rectangle with one corner cut, an egg.
        let star = shapes::star(Point::new(50.0, 50.0), 30.0, 12.0, 5, 0.0);
        assert_eq!(recognise(&star.subpaths[0], false), None);
        let poly = |pts: &[(f64, f64)]| SubPath::polyline(&pts.iter().map(|&p| Point::from(p)).collect::<Vec<_>>(), true);
        assert_eq!(recognise(&poly(&[(0.0, 0.0), (40.0, 0.0), (40.0, 15.0), (15.0, 15.0), (15.0, 40.0), (0.0, 40.0)]), false), None);
        assert_eq!(recognise(&poly(&[(0.0, 0.0), (40.0, 0.0), (40.0, 22.0), (34.0, 30.0), (0.0, 30.0)]), false), None);
        let mut egg = shapes::ellipse(Rect::new(10.0, 10.0, 70.0, 50.0));
        egg.subpaths[0].anchors[2].p.x += 4.0;
        assert_eq!(recognise(&egg.subpaths[0], false), None);
        // Too small to say, open, or not a number.
        assert_eq!(is(TracedShape::Ellipse { center: Point::new(5.0, 5.0), rx: 2.0, ry: 2.0, rotation: 0.0 }), None);
        let mut open = shapes::rectangle(Rect::new(0.0, 0.0, 30.0, 20.0)).subpaths[0].clone();
        open.closed = false;
        assert_eq!(recognise(&open, false), None);
        let mut bad = shapes::rectangle(Rect::new(0.0, 0.0, 30.0, 20.0)).subpaths[0].clone();
        bad.anchors[1].p.x = f64::NAN;
        assert_eq!(recognise(&bad, false), None);
    }

    #[test]
    fn compact_lumpy_dot_restores_to_circle_while_v_splatter_stays_freeform() {
        // Lumpy 24px dot with ~12% radial bumps -> must restore to a true circle at rapikan=40.
        let mut pts = Vec::new();
        for i in 0..16 {
            let a = (i as f64) * std::f64::consts::TAU / 16.0;
            let bump = match i % 4 {
                0 => 1.12,
                1 => 0.90,
                2 => 1.07,
                _ => 0.93,
            };
            let r = 11.0 * bump;
            pts.push(Point::new(50.0 + r * a.cos(), 50.0 + r * a.sin()));
        }
        let lumpy = SubPath::polyline(&pts, true);
        match recognise_with_rapikan(&lumpy, true, 40.0) {
            Some(TracedShape::Ellipse { rx, ry, rotation, .. }) => {
                assert!((rx - ry).abs() < 1e-6 && rotation == 0.0, "expected circle, got rx={rx} ry={ry} rot={rotation}");
                assert!((rx - 11.0).abs() < 1.5, "expected radius ~11, got {rx}");
            }
            other => panic!("expected restored circle, got {other:?}"),
        }
        // Irregular V-shaped paint splatter -> must NOT become a circle.
        let v_splat = SubPath::polyline(
            &[
                Point::new(10.0, 10.0),
                Point::new(26.0, 10.0),
                Point::new(20.0, 18.0),
                Point::new(28.0, 28.0),
                Point::new(16.0, 22.0),
                Point::new(8.0, 26.0),
            ],
            true,
        );
        assert_eq!(recognise_with_rapikan(&v_splat, true, 40.0), None);
    }
}
