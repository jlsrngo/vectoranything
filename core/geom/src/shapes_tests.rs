use super::*;

/// The corner (index into `radii`) of each anchor of [`rectangle_with_corners`].
fn corner_sources(r: Rect, radii: [f64; 4]) -> Vec<usize> {
    crate::corners::cut_corners(&rectangle(r), &radii, &[]).1.concat()
}

/// A pie is the arc from its start to its end angle, counterclockwise on screen, closed through
/// the centre; a whole turn (or none) is the ellipse.
#[test]
fn a_pie_is_its_arc_closed_through_the_centre() {
    let r = Rect::new(0.0, 0.0, 200.0, 100.0);
    assert_eq!(ellipse_pie(r, 0.0, 360.0), ellipse(r));
    assert_eq!(ellipse_pie(r, 90.0, 90.0), ellipse(r));
    // A quarter, from 3 o'clock up to 12: the centre, then the arc's two ends.
    let q = ellipse_pie(r, 0.0, 90.0);
    let a: Vec<Point> = q.subpaths[0].anchors.iter().map(|a| a.p).collect();
    assert_eq!(a.len(), 3);
    assert!(a[0].distance(Point::new(100.0, 50.0)) < 1e-9 && a[1].distance(Point::new(200.0, 50.0)) < 1e-9);
    assert!(a[2].distance(Point::new(100.0, 0.0)) < 1e-9, "counterclockwise on screen: up");
    assert_eq!(q.bounds().map(|b| (b.x0.round(), b.y0.round(), b.x1.round(), b.y1.round())), Some((100.0, 0.0, 200.0, 50.0)));
    // Three quarters, from 12 round to 3 o'clock: four pieces at most, the whole box covered.
    let big = ellipse_pie(r, 90.0, 0.0);
    assert!(big.subpaths[0].anchors.len() <= 6 && big.subpaths[0].closed);
    assert_eq!(big.bounds().map(|b| (b.x0.round(), b.y0.round(), b.x1.round(), b.y1.round())), Some((0.0, 0.0, 200.0, 100.0)));
    assert!(ellipse_pie(r, f64::NAN, 10.0).anchor_count() == 4, "not a number: the whole ellipse");
}

/// The circle through three points against the closed form: (0, 0), (8, 0) and (0, 6) lie on
/// the circle with the hypotenuse (8, 0)–(0, 6) as its diameter, center (4, 3) and radius 5.
#[test]
fn the_circle_through_three_points_has_the_closed_form_center_and_radius() {
    let (o, a, b) = (Point::ORIGIN, Point::new(8.0, 0.0), Point::new(0.0, 6.0));
    for (p, q, r) in [(o, a, b), (a, b, o), (b, o, a), (b, a, o)] {
        let (c, radius) = circle_through(p, q, r).unwrap();
        assert!(c.distance(Point::new(4.0, 3.0)) < 1e-12 && (radius - 5.0).abs() < 1e-12, "{c:?} {radius}");
    }
    // Moved far from the origin, the answer moves with the points.
    let far = Vec2::new(3.0e6, -2.0e6);
    let (c, radius) = circle_through(o + far, a + far, b + far).unwrap();
    assert!(c.distance(Point::new(4.0, 3.0) + far) < 1e-6 && (radius - 5.0).abs() < 1e-6, "{c:?} {radius}");
}

/// Every point of `path`'s cubics lies on the arc's circle (to 3·10⁻⁴ of the radius, the
/// quarter-turn cubic's error), and the path runs from the arc's start to its end.
fn assert_on_circle(arc: &CircularArc) {
    use kurbo::ParamCurve;
    let path = arc.to_path();
    let sp = &path.subpaths[0];
    assert!(!sp.closed);
    assert_eq!(sp.anchors.first().map(|a| a.p), Some(arc.start));
    assert_eq!(sp.anchors.last().map(|a| a.p), Some(arc.end));
    for seg in path.to_bezpath().segments() {
        for i in 0..=8 {
            let p = seg.eval(f64::from(i) / 8.0);
            assert!((p.distance(arc.center) - arc.radius).abs() <= 3e-4 * arc.radius, "{p:?} off the circle");
        }
    }
}

/// The arc through a third point: from (0, 0) to (8, 0) through (4, -2) (above the chord on the
/// page) bulges up; through (4, 2) it bulges down; each has the circle through the three points
/// and goes past the third point. Through (4, 10) it is the larger part of its circle.
#[test]
fn the_arc_through_a_point_passes_through_it() {
    let (a, b) = (Point::ORIGIN, Point::new(8.0, 0.0));
    for (c, major) in
        [(Point::new(4.0, -2.0), false), (Point::new(4.0, 2.0), false), (Point::new(4.0, 10.0), true), (Point::new(-1.0, -3.0), true)]
    {
        let arc = CircularArc::through(a, b, c).unwrap();
        let (center, radius) = circle_through(a, b, c).unwrap();
        assert!(arc.center.distance(center) < 1e-12 && (arc.radius - radius).abs() < 1e-12);
        assert_eq!(arc.sweep.abs() > PI, major, "{c:?}: {}", arc.sweep);
        // The third point is on the arc: some point along it is the third point.
        let nearest = (0..=10_000).map(|i| arc.at(f64::from(i) / 10_000.0).distance(c)).fold(f64::INFINITY, f64::min);
        assert!(nearest < 0.01, "{c:?}: {nearest}");
        assert!(arc.at(0.0).distance(a) < 1e-12 && arc.at(1.0).distance(b) < 1e-9);
        assert_on_circle(&arc);
    }
    // A half circle: two pieces, its middle anchor at the third point.
    let arc = CircularArc::through(a, b, Point::new(4.0, -4.0)).unwrap();
    let path = arc.to_path();
    assert_eq!(path.subpaths[0].anchors.len(), 3);
    assert!(path.subpaths[0].anchors[1].p.distance(Point::new(4.0, -4.0)) < 1e-12);
    assert_eq!(path.subpaths[0].anchors[1].kind, AnchorKind::Smooth);
    // Almost a whole circle: four pieces.
    let arc = CircularArc::through(a, Point::new(0.0, 0.01), Point::new(8.0, 0.0)).unwrap();
    assert_eq!(arc.to_path().subpaths[0].anchors.len(), 5);
    assert_on_circle(&arc);
}

/// With an anchor at the third point, the path passes through it exactly, whichever way the
/// arc runs, even where one cubic would miss it (a quarter turn of radius 1000 misses a point
/// 20° along by about 0.27). Each part keeps to a quarter turn, the anchor there is smooth, and
/// a point at an end leaves the path as `to_path` makes it.
#[test]
fn the_path_via_the_third_point_passes_through_it_exactly() {
    let center = Point::new(0.0, 0.0);
    let on = |deg: f64| Point::new(1000.0 * deg.to_radians().cos(), 1000.0 * deg.to_radians().sin());
    for (a, b, c) in [(0.0, 90.0, 20.0), (90.0, 0.0, 20.0), (0.0, 300.0, 170.0), (300.0, 0.0, 10.0)] {
        let arc = CircularArc::through(on(a), on(b), on(c)).unwrap();
        assert!(arc.center.distance(center) < 1e-6);
        let path = arc.to_path_via(on(c));
        let sp = &path.subpaths[0];
        let joint = sp.anchors.iter().find(|x| x.p == on(c)).expect("an anchor at the third point");
        assert_eq!(joint.kind, AnchorKind::Smooth);
        assert_eq!((sp.anchors.first().map(|x| x.p), sp.anchors.last().map(|x| x.p)), (Some(arc.start), Some(arc.end)));
        // No piece turns more than a quarter turn.
        let points: Vec<Point> = sp.anchors.iter().map(|x| x.p).collect();
        for w in points.windows(2) {
            let (u, v) = (w[0] - arc.center, w[1] - arc.center);
            assert!(u.cross(v).atan2(u.dot(v)).abs() <= std::f64::consts::FRAC_PI_2 + 1e-9, "{a} {b} {c}");
        }
        use kurbo::ParamCurve;
        for seg in path.to_bezpath().segments() {
            for i in 0..=8 {
                let p = seg.eval(f64::from(i) / 8.0);
                assert!((p.distance(arc.center) - arc.radius).abs() <= 0.3, "{p:?} off the circle");
            }
        }
    }
    // A third point a hair from an end is still an anchor.
    let near = Point::new(1000.0, 0.0000005);
    let arc = CircularArc::through(on(0.0), on(90.0), near).unwrap();
    assert!(arc.to_path_via(near).subpaths[0].anchors.iter().any(|x| x.p == near));
    let arc = CircularArc::through(on(0.0), on(90.0), on(20.0)).unwrap();
    assert_eq!(arc.to_path_via(on(0.0)), arc.to_path());
    assert_eq!(arc.to_path_via(on(180.0)), arc.to_path());
}

/// The arc that leaves its start along a direction: from (0, 0) heading up the page (-y) to
/// (8, 0) is the upper half circle about (4, 0); heading down, the lower one. Its tangent at the
/// start is the direction, and arriving at the end mirrors it.
#[test]
fn the_arc_leaving_along_a_direction_has_that_tangent() {
    let (a, b) = (Point::ORIGIN, Point::new(8.0, 0.0));
    let up = CircularArc::leaving(a, Vec2::new(0.0, -3.0), b).unwrap();
    assert!(up.center.distance(Point::new(4.0, 0.0)) < 1e-12 && (up.radius - 4.0).abs() < 1e-12);
    assert!(up.at(0.5).distance(Point::new(4.0, -4.0)) < 1e-9, "{:?}", up.at(0.5));
    let down = CircularArc::leaving(a, Vec2::new(0.0, 3.0), b).unwrap();
    assert!(down.at(0.5).distance(Point::new(4.0, 4.0)) < 1e-9, "{:?}", down.at(0.5));
    // Leaving at 45° up and right: a quarter circle, tangent along the direction.
    for d in [Vec2::new(1.0, -1.0), Vec2::new(1.0, 1.0), Vec2::new(-1.0, -0.2), Vec2::new(-1.0, 3.0)] {
        let arc = CircularArc::leaving(a, d, b).unwrap();
        let first = &arc.to_path().subpaths[0].anchors[0];
        let tangent = first.h_out - first.p;
        assert!((tangent.normalize().dot(d.normalize()) - 1.0).abs() < 1e-12, "{d:?}: {tangent:?}");
        assert_on_circle(&arc);
        // Arriving along a direction at the end: the tangent into the end is the direction.
        let arc = CircularArc::arriving(a, b, d).unwrap();
        let last = arc.to_path().subpaths[0].anchors.last().copied().unwrap();
        let tangent = last.p - last.h_in;
        assert!((tangent.normalize().dot(d.normalize()) - 1.0).abs() < 1e-12, "{d:?}: {tangent:?}");
        assert_eq!((arc.start, arc.end), (a, b));
        assert_on_circle(&arc);
    }
}

/// No arc for points that are the same, a third point on the chord's line, a zero or not
/// finite direction, or a direction along the chord's line.
#[test]
fn degenerate_points_give_no_arc() {
    let (a, b) = (Point::new(1.0, 2.0), Point::new(5.0, 7.0));
    assert_eq!(CircularArc::through(a, a, b), None);
    assert_eq!(CircularArc::through(a, b, b), None);
    assert_eq!(CircularArc::through(a, b, a.midpoint(b)), None);
    assert_eq!(CircularArc::through(a, b, a + (b - a) * 3.0), None);
    assert_eq!(CircularArc::through(a, b, Point::new(f64::INFINITY, 0.0)), None);
    assert_eq!(CircularArc::leaving(a, Vec2::new(1.0, 0.0), a), None);
    assert_eq!(CircularArc::leaving(a, Vec2::ZERO, b), None);
    assert_eq!(CircularArc::leaving(a, Vec2::new(f64::NAN, 1.0), b), None);
    assert_eq!(CircularArc::leaving(a, b - a, b), None);
    assert_eq!(CircularArc::leaving(a, a - b, b), None);
    assert_eq!(CircularArc::arriving(a, b, b - a), None);
    // Off the line by 10⁻⁴ over a chord of 2000 still makes an arc.
    let (p, q) = (Point::new(-1000.0, 0.0), Point::new(1000.0, 0.0));
    assert!(CircularArc::leaving(p, Vec2::new(2000.0, 1e-4), q).is_some());
    // Off the line by 10⁻¹² of the chord is in line: no arc, rather than a circle 10¹² chords wide.
    assert_eq!(CircularArc::leaving(p, Vec2::new(1.0, 1e-12), q), None);
}

/// Two points that are the same, or three on one line, give no circle.
#[test]
fn coincident_or_collinear_points_give_no_circle() {
    let (a, b) = (Point::new(1.0, 2.0), Point::new(5.0, 7.0));
    assert_eq!(circle_through(a, a, b), None);
    assert_eq!(circle_through(a, b, b), None);
    assert_eq!(circle_through(a, a, a), None);
    assert_eq!(circle_through(a, b, a.midpoint(b)), None);
    assert_eq!(circle_through(a, b, a + (b - a) * 3.0), None);
    assert_eq!(circle_through(a, b, Point::new(f64::NAN, 0.0)), None);
}

/// Two points are the ends of a diameter, three are on the edge; one, four, two that are the
/// same and a point that is not finite give no circle.
#[test]
fn the_circle_through_two_or_three_points() {
    let (a, b, c) = (Point::new(8.0, 0.0), Point::new(0.0, 6.0), Point::ORIGIN);
    assert_eq!(circle_through_points(&[a, b]), Some((Point::new(4.0, 3.0), 5.0)));
    let (center, r) = circle_through_points(&[a, b, c]).unwrap();
    assert!(center.distance(Point::new(4.0, 3.0)) < 1e-12 && (r - 5.0).abs() < 1e-12, "{center:?} {r}");
    for points in [&[a][..], &[a, b, c, a], &[a, a], &[a, Point::new(f64::INFINITY, 0.0)], &[], &[a, b, a.midpoint(b)]] {
        assert_eq!(circle_through_points(points), None, "{points:?}");
    }
}

/// The anchors are the given points exactly, plus enough more that no curve turns more than a
/// quarter; every anchor and every curve's middle lies on the circle, and the path starts at
/// the first point.
#[test]
fn a_circle_with_its_anchors_at_given_points() {
    use kurbo::ParamCurve;
    let (a, b, c) = (Point::new(8.0, 0.0), Point::new(0.0, 6.0), Point::ORIGIN);
    let center = Point::new(4.0, 3.0);
    for (points, count) in [(&[a, b][..], 4), (&[a, b, c][..], 5), (&[b, a, c, b][..], 5), (&[][..], 4)] {
        let path = circle_with_anchors_at(center, 5.0, points);
        let sub = &path.subpaths[0];
        assert!(sub.closed, "{points:?}");
        assert_eq!(sub.anchors.len(), count, "{points:?}: {sub:?}");
        for p in points {
            assert!(sub.anchors.iter().any(|q| q.p == *p), "{p:?} is an anchor: {sub:?}");
        }
        if let Some(first) = points.first() {
            assert_eq!(sub.anchors[0].p, *first);
        }
        for q in &sub.anchors {
            assert!((q.p.distance(center) - 5.0).abs() < 1e-9, "{q:?}");
        }
        for seg in path.to_bezpath().segments() {
            let turn = {
                let (p0, p1) = (seg.start() - center, seg.end() - center);
                p0.cross(p1).atan2(p0.dot(p1))
            };
            assert!(turn > 0.0 && turn <= PI / 2.0 + 1e-9, "{turn} for {seg:?}");
            assert!((seg.eval(0.5).distance(center) - 5.0).abs() < 5.0 * 1e-3, "{seg:?}");
        }
    }
}

/// The two ends of a diameter give four anchors, also where the midpoint rounds off it: at
/// x = 10⁶, steps of 2⁻³³ put the second point more than half a turn from the first, seen from
/// the rounded center.
#[test]
fn a_diameter_gives_four_anchors_where_its_midpoint_rounds() {
    let u = 2f64.powi(-33);
    let (a, b) = (Point::new(1_000_000.0, 0.0), Point::new(1_000_000.0 + 9.0 * u, 8.0 * u));
    let (center, radius) = circle_through_points(&[a, b]).expect("a circle");
    let path = circle_with_anchors_at(center, radius, &[a, b]);
    let sub = &path.subpaths[0];
    assert_eq!(sub.anchors.len(), 4, "{sub:?}");
    assert_eq!((sub.anchors[0].p, sub.anchors[2].p), (a, b));
}

/// Nearly on one line: a point 10⁻⁴ off a chord 2000 long still gives the circle (its sagitta
/// formula `r = (h² + (L/2)²) / 2h`), and its center sits on the chord's perpendicular
/// bisector; a point 10⁻¹² off it does not.
#[test]
fn nearly_collinear_points_give_a_stable_circle() {
    let (a, b) = (Point::new(-1000.0, 0.0), Point::new(1000.0, 0.0));
    let h = 1e-4;
    let (c, radius) = circle_through(a, b, Point::new(0.0, h)).unwrap();
    let want = (h * h + 1000.0 * 1000.0) / (2.0 * h);
    assert!((radius - want).abs() / want < 1e-9, "{radius} vs {want}");
    assert!(c.x.abs() < 1e-6 && (c.y - (h - want)).abs() / want < 1e-9, "{c:?}");
    assert_eq!(circle_through(a, b, Point::new(0.0, 1e-12)), None);
}

/// The smallest circle around a set of points: two points far apart are its diameter and the
/// points between them change nothing; an acute triangle's corners lie on it; a right triangle
/// is held by the circle on its hypotenuse; and points on one line give the circle on the two
/// ends.
#[test]
fn the_enclosing_circle_is_the_smallest_that_holds_every_point() {
    let near = |(c, r): (Point, f64), want: Point, wr: f64| c.distance(want) < 1e-9 && (r - wr).abs() < 1e-9;
    let pts = [Point::new(0.0, 0.0), Point::new(10.0, 0.0), Point::new(5.0, 1.0), Point::new(4.0, -2.0)];
    let got = enclosing_circle(&pts).unwrap();
    assert!(near(got, Point::new(5.0, 0.0), 5.0), "{got:?}");
    // An equilateral triangle of side 6: radius 6 / √3, center at its centroid.
    let h = 27.0_f64.sqrt();
    let tri = [Point::new(0.0, 0.0), Point::new(6.0, 0.0), Point::new(3.0, h), Point::new(3.0, 1.0)];
    let got = enclosing_circle(&tri).unwrap();
    assert!(near(got, Point::new(3.0, h / 3.0), 6.0 / 3.0_f64.sqrt()), "{got:?}");
    let right = [Point::new(0.0, 0.0), Point::new(8.0, 0.0), Point::new(0.0, 6.0)];
    assert!(near(enclosing_circle(&right).unwrap(), Point::new(4.0, 3.0), 5.0));
    let line: Vec<Point> = (0..20).map(|i| Point::new(f64::from(i), 2.0 * f64::from(i))).collect();
    let got = enclosing_circle(&line).unwrap();
    assert!(near(got, Point::new(9.5, 19.0), Point::new(19.0, 38.0).distance(Point::ORIGIN) / 2.0), "{got:?}");
}

/// Many points on a circle, in any order and far from the origin, give that circle; every
/// point is held. One point gives a circle of radius 0, and no finite point gives none.
#[test]
fn the_enclosing_circle_holds_every_point_in_any_order() {
    let c = Point::new(4.0e5, -3.0e5);
    let mut pts: Vec<Point> = (0..997).map(|i| c + Vec2::from_angle(f64::from(i) * 0.37) * 120.0).collect();
    pts.extend((0..500).map(|i| c + Vec2::from_angle(f64::from(i)) * (f64::from(i % 97) + 1.0)));
    for order in 0..3 {
        if order == 1 {
            pts.reverse();
        } else if order == 2 {
            pts.sort_by(|a, b| a.x.total_cmp(&b.x));
        }
        let (center, r) = enclosing_circle(&pts).unwrap();
        assert!(center.distance(c) < 1e-6 && (r - 120.0).abs() < 1e-6, "{center:?} {r}");
        assert!(pts.iter().all(|p| p.distance(center) <= r + 1e-9), "a point is outside");
    }
    // Small art far from the origin keeps its smallest circle.
    let far = [Point::new(1.0e12, 5.0), Point::new(1.0e12 + 1.0, 5.0)];
    assert_eq!(enclosing_circle(&far), Some((Point::new(1.0e12 + 0.5, 5.0), 0.5)));
    // Where the center rounds on its way back from the first point, the radius still reaches
    // every point from the center returned.
    let wide = [Point::new(2f64.powi(53), 0.0), Point::new(2f64.powi(53) + 2.0, 0.0)];
    let (center, r) = enclosing_circle(&wide).unwrap();
    assert!(wide.iter().all(|p| p.distance(center) <= r), "{center:?} {r}");
    let one = Point::new(3.0, 4.0);
    assert_eq!(enclosing_circle(&[one, one, Point::new(f64::NAN, 1.0)]), Some((one, 0.0)));
    assert_eq!(enclosing_circle(&[]), None);
    assert_eq!(enclosing_circle(&[Point::new(f64::INFINITY, 0.0)]), None);
}

/// The hull keeps a square's corners counter-clockwise (y up) from the lowest-leftmost one,
/// without points inside, points on its edges, repeated corners or points that are not finite;
/// points on one line give their ends, and one or two points give themselves.
#[test]
fn the_convex_hull_keeps_only_the_corners() {
    let p = Point::new;
    let pts = vec![
        p(5.0, 5.0),
        p(10.0, 10.0),
        p(0.0, 10.0),
        p(5.0, 0.0),
        p(0.0, 0.0),
        p(10.0, 0.0),
        p(10.0, 10.0),
        p(0.0, 5.0),
        p(f64::NAN, 3.0),
        p(2.0, 7.0),
    ];
    assert_eq!(convex_hull(pts), vec![p(0.0, 0.0), p(10.0, 0.0), p(10.0, 10.0), p(0.0, 10.0)]);
    let line: Vec<Point> = (0..9).rev().map(|i| p(f64::from(i), 2.0 * f64::from(i))).collect();
    assert_eq!(convex_hull(line), vec![p(0.0, 0.0), p(8.0, 16.0)]);
    assert_eq!(convex_hull(vec![p(3.0, 1.0), p(1.0, 2.0)]), vec![p(1.0, 2.0), p(3.0, 1.0)]);
    assert_eq!(convex_hull(vec![p(1.0, 1.0), p(1.0, 1.0)]), vec![p(1.0, 1.0)]);
    assert_eq!(convex_hull(vec![p(f64::INFINITY, 1.0)]), vec![]);
    // -0.0 is 0.0: the three points lie on one line, and the hull is its two ends.
    assert_eq!(convex_hull(vec![p(-0.0, 10.0), p(0.0, 0.0), p(0.0, 5.0)]), vec![p(0.0, 0.0), p(0.0, 10.0)]);
}

#[test]
fn rect_is_4_corners_clockwise() {
    let p = rectangle(Rect::new(0.0, 0.0, 100.0, 50.0));
    assert_eq!(p.anchor_count(), 4);
    assert!(p.subpaths[0].area() > 0.0);
    assert_eq!(p.bounds(), Some(Rect::new(0.0, 0.0, 100.0, 50.0)));
}

#[test]
fn rect_normalizes_negative() {
    let p = rectangle(Rect::new(10.0, 10.0, 0.0, 0.0));
    assert_eq!(p.bounds(), Some(Rect::new(0.0, 0.0, 10.0, 10.0)));
}

#[test]
fn ellipse_bounds_and_area() {
    let p = ellipse(Rect::new(0.0, 0.0, 100.0, 60.0));
    let b = p.bounds().unwrap();
    assert!((b.width() - 100.0).abs() < 1e-6 && (b.height() - 60.0).abs() < 1e-6);
    let area = p.subpaths[0].area().abs();
    assert!((area - PI * 50.0 * 30.0).abs() / area < 0.001);
}

#[test]
fn ellipse_with_four_anchors_is_the_ellipse_and_others_fit_the_box() {
    let r = Rect::new(10.0, 20.0, 110.0, 80.0);
    let (four, plain) = (ellipse_with_anchors(r, 4), ellipse(r));
    for (a, b) in four.subpaths[0].anchors.iter().zip(&plain.subpaths[0].anchors) {
        assert!(a.p.distance(b.p) < 1e-9 && a.h_in.distance(b.h_in) < 1e-9 && a.h_out.distance(b.h_out) < 1e-9, "{a:?} {b:?}");
    }
    for n in [2, 3, 5, 7, 9, 1000] {
        let p = ellipse_with_anchors(r, n);
        assert_eq!(p.anchor_count(), n as usize);
        let b = p.bounds().unwrap();
        assert!(
            (b.x0 - r.x0).abs() < 1e-9 && (b.y0 - r.y0).abs() < 1e-9 && (b.x1 - r.x1).abs() < 1e-9 && (b.y1 - r.y1).abs() < 1e-9,
            "{n}: {b:?}"
        );
        let area = p.subpaths[0].area().abs();
        if n == 2 {
            // Two cubics with handles 4/3 of the half height long: each encloses 2/5 of the box.
            assert!((area - 0.8 * 100.0 * 60.0).abs() < 1e-8, "{n}: {area}");
        } else {
            assert!((area - PI * 50.0 * 30.0).abs() / area < 0.01, "{n}: {area}");
        }
    }
    // A box with no height leaves the path flat rather than dividing by zero.
    let flat = ellipse_with_anchors(Rect::new(0.0, 5.0, 40.0, 5.0), 6);
    assert!(flat.subpaths[0].anchors.iter().all(|a| a.p.y == 5.0 && a.p.x.is_finite()));
}

#[test]
fn rounded_rect_clamps() {
    let p = rounded_rectangle(Rect::new(0.0, 0.0, 20.0, 10.0), 100.0);
    assert_eq!(p.anchor_count(), 8);
    assert_eq!(p.bounds(), Some(Rect::new(0.0, 0.0, 20.0, 10.0)));
    assert_eq!(rounded_rectangle(Rect::new(0.0, 0.0, 20.0, 10.0), 0.0).anchor_count(), 4);
}

#[test]
fn uniform_corners_keep_the_rounded_rectangle_layout() {
    // The 8 anchors a rounded rectangle always had, from the top side's first one.
    let (r, rad) = (Rect::new(10.0, 20.0, 110.0, 70.0), 7.5);
    let (x0, y0, x1, y1, k) = (10.0, 20.0, 110.0, 70.0, rad * KAPPA);
    let a =
        |p: (f64, f64), hin: (f64, f64), hout: (f64, f64)| Anchor { p: p.into(), h_in: hin.into(), h_out: hout.into(), kind: AnchorKind::Corner };
    let want = vec![
        a((x0 + rad, y0), (x0 + rad - k, y0), (x0 + rad, y0)),
        a((x1 - rad, y0), (x1 - rad, y0), (x1 - rad + k, y0)),
        a((x1, y0 + rad), (x1, y0 + rad - k), (x1, y0 + rad)),
        a((x1, y1 - rad), (x1, y1 - rad), (x1, y1 - rad + k)),
        a((x1 - rad, y1), (x1 - rad + k, y1), (x1 - rad, y1)),
        a((x0 + rad, y1), (x0 + rad, y1), (x0 + rad - k, y1)),
        a((x0, y1 - rad), (x0, y1 - rad + k), (x0, y1 - rad)),
        a((x0, y0 + rad), (x0, y0 + rad), (x0, y0 + rad - k)),
    ];
    assert_eq!(rounded_rectangle(r, rad).subpaths[0].anchors, want);
    assert_eq!(corner_sources(r, [rad; 4]), [0, 1, 1, 2, 2, 3, 3, 0]);
    assert_eq!(rounded_rectangle(r, 0.0), rectangle(r));
}

#[test]
fn each_corner_takes_its_own_radius_and_kind() {
    let r = Rect::new(0.0, 0.0, 100.0, 60.0);
    // Only the top-right corner rounded: 5 anchors, the corner's two on its sides.
    let radii = [0.0, 10.0, 0.0, 0.0];
    let p = rectangle_with_corners(r, radii, [CornerKind::Round; 4]);
    let pts: Vec<Point> = p.subpaths[0].anchors.iter().map(|a| a.p).collect();
    assert_eq!(pts, [Point::new(0.0, 0.0), Point::new(90.0, 0.0), Point::new(100.0, 10.0), Point::new(100.0, 60.0), Point::new(0.0, 60.0)]);
    assert_eq!(corner_sources(r, radii), [0, 1, 1, 2, 3]);
    let quarter = PI * 25.0;
    assert!((p.subpaths[0].area() - (6000.0 - 100.0 + quarter)).abs() < 0.1, "a quarter circle off one corner");
    // The top-left corner rounded: its top-side anchor first, its left-side one last.
    assert_eq!(corner_sources(r, [10.0, 0.0, 0.0, 200.0]), [0, 1, 2, 3, 3, 0]);
    // Inverted round cuts a quarter circle out; a chamfer cuts a triangle.
    let inverted = rectangle_with_corners(r, radii, [CornerKind::InvertedRound; 4]);
    assert!((inverted.subpaths[0].area() - (6000.0 - quarter)).abs() < 0.1);
    let chamfer = rectangle_with_corners(r, radii, [CornerKind::Chamfer; 4]);
    assert!((chamfer.subpaths[0].area() - (6000.0 - 50.0)).abs() < 1e-9);
    assert!(chamfer.subpaths[0].anchors.iter().all(|a| !a.has_in() && !a.has_out()), "straight");
    // Radii clamp to what their neighbours leave, the whole shorter side when they are
    // square (#2332): the cut reaches the bottom-left corner. Negative and NaN radii are none.
    let p = rectangle_with_corners(r, [500.0, -5.0, f64::NAN, 0.0], [CornerKind::Round; 4]);
    assert_eq!(p.subpaths[0].anchors[0].p, Point::new(60.0, 0.0));
    assert_eq!(p.subpaths[0].anchors.last().map(|a| a.p), Some(Point::new(0.0, 60.0)));
    assert_eq!(p.anchor_count(), 5);
    assert_eq!(CornerKind::ALL.map(CornerKind::next), [CornerKind::InvertedRound, CornerKind::Chamfer, CornerKind::Round]);
}

/// #442: on a rectangle that isn't square, every corner is a circular arc of the same radius,
/// and radii past the limit stop at half the shorter side, whichever side a corner is on.
#[test]
fn corners_of_a_non_square_rectangle_are_alike() {
    let r = Rect::new(0.0, 0.0, 200.0, 80.0);
    assert_eq!(max_corner_radius(-200.0, 80.0), 40.0);
    for (radius, drawn) in [(30.0, 30.0), (60.0, 40.0)] {
        for kinds in [[CornerKind::Round; 4], [CornerKind::Chamfer, CornerKind::InvertedRound, CornerKind::Round, CornerKind::Chamfer]] {
            let a: Vec<Point> = rectangle_with_corners(r, [radius; 4], kinds).subpaths[0].anchors.iter().map(|a| a.p).collect();
            for (i, j) in [(7, 0), (1, 2), (3, 4), (5, 6)] {
                let (x, y) = ((a[j].x - a[i].x).abs(), (a[j].y - a[i].y).abs());
                assert!((x - drawn).abs() < 1e-9 && (y - drawn).abs() < 1e-9, "radius {radius}: a corner spans {x} × {y}");
            }
        }
    }
}

#[test]
fn polygon_first_vertex_up() {
    let p = polygon(Point::new(0.0, 0.0), 10.0, 6, 0.0);
    assert_eq!(p.anchor_count(), 6);
    let a = p.subpaths[0].anchors[0].p;
    assert!(a.x.abs() < 1e-9 && (a.y + 10.0).abs() < 1e-9);
}

#[test]
fn star_alternates_radii() {
    let p = star(Point::ZERO, 10.0, 5.0, 5, 0.0);
    assert_eq!(p.anchor_count(), 10);
    let d: Vec<f64> = p.subpaths[0].anchors.iter().map(|a| a.p.to_vec2().hypot()).collect();
    assert!((d[0] - 10.0).abs() < 1e-9 && (d[1] - 5.0).abs() < 1e-9);
}

#[test]
fn star_keeps_to_a_thousand_points() {
    assert_eq!(star(Point::ZERO, 10.0, 5.0, 5000, 0.0).anchor_count(), 2000);
    assert_eq!(star(Point::ZERO, 10.0, 5.0, 1, 0.0).anchor_count(), 4);
}

#[test]
fn straight_star_five_points() {
    let r2 = straight_star_inner_radius(100.0, 5);
    assert!((r2 - 38.196_601).abs() < 1e-3);
}

/// The largest counts give a bounded shape at finite points instead of overflowing or
/// building billions of anchors (#5745). The grids go first: before the fix their `count + 1`
/// overflows.
#[test]
fn the_largest_counts_give_bounded_finite_shapes() {
    let r = Rect::new(0.0, 0.0, 100.0, 50.0);
    let finite =
        |p: &PathData| p.subpaths.iter().flat_map(|s| s.anchors.iter()).all(|a| a.p.is_finite() && a.h_in.is_finite() && a.h_out.is_finite());
    let grids = [rectangular_grid(r, (u32::MAX, 0.0), (u32::MAX, 0.0), true), polar_grid(r, (u32::MAX, 0.0), (u32::MAX, 0.0), true)];
    for grid in grids {
        assert!(grid.len() < 3000, "{}", grid.len());
        assert!(grid.iter().all(finite));
    }
    let shapes = [
        polygon(Point::new(50.0, 50.0), 40.0, u32::MAX, 0.0),
        ellipse_with_anchors(r, u32::MAX),
        spiral(Point::ZERO, 100.0, 80.0, u32::MAX, true),
    ];
    for shape in shapes {
        assert!(shape.anchor_count() <= 1001, "{}", shape.anchor_count());
        assert!(finite(&shape));
    }
}

#[test]
fn spiral_has_segments() {
    let p = spiral(Point::ZERO, 100.0, 80.0, 10, true);
    assert_eq!(p.anchor_count(), 11);
    assert!(!p.subpaths[0].closed);
}

#[test]
fn spiral_decay_is_per_full_wind() {
    let p = spiral(Point::ZERO, 100.0, 80.0, 8, true);
    let radii: Vec<_> = p.subpaths[0].anchors.iter().map(|a| (a.p - Point::ZERO).hypot()).collect();
    assert!((radii[8] - 100.0).abs() < 1e-9);
    assert!((radii[4] - 80.0).abs() < 1e-9);
    assert!((radii[0] - 64.0).abs() < 1e-9);
}

/// #3437: every segment stays on the spiral through its anchors, whose radius shrinks by
/// `decay` each full wind, for strong and weak decay and both directions.
#[test]
fn spiral_segments_follow_the_spiral() {
    let center = Point::new(40.0, -25.0);
    for decay in [20.0, 30.0, 50.0, 80.0, 95.0] {
        for clockwise in [true, false] {
            let p = spiral(center, 100.0, decay, 8, clockwise);
            let anchors = &p.subpaths[0].anchors.to_vec();
            let k = (decay / 100.0_f64).ln() / TAU;
            let mut worst = 0.0_f64;
            for pair in anchors.windows(2) {
                let c = kurbo::CubicBez::new(pair[0].p, pair[0].h_out, pair[1].h_in, pair[1].p);
                let r0 = (pair[0].p - center).hypot();
                let a0 = (pair[0].p - center).atan2();
                for step in 1..20 {
                    let q = kurbo::ParamCurve::eval(&c, f64::from(step) / 20.0) - center;
                    // The angle turned from the segment's start, toward the outer end.
                    let turned = (q.atan2() - a0 + 3.0 * PI).rem_euclid(TAU) - PI;
                    let want = r0 * (-k * turned.abs()).exp();
                    worst = worst.max((q.hypot() - want).abs() / want);
                }
            }
            assert!(worst < 0.008, "decay {decay} clockwise {clockwise}: radius off by {:.2}%", worst * 100.0);
        }
    }
}

#[test]
fn grids() {
    let r = Rect::new(0.0, 0.0, 10.0, 10.0);
    assert_eq!(rectangular_grid(r, (5, 0.0), (5, 0.0), true).len(), 11);
    assert_eq!(polar_grid(r, (5, 0.0), (5, 0.0), false).len(), 11);
    // #1008: no radial dividers is none, only the outer ellipse without concentric ones.
    for (radial, len) in [(0, 1), (1, 2), (2, 3)] {
        assert_eq!(polar_grid(r, (0, 0.0), (radial, 0.0), false).len(), len, "{radial}");
    }
}

fn close(got: &[f64], want: &[f64]) -> bool {
    got.len() == want.len() && got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-9)
}

/// The first anchor of each of `paths`.
fn starts(paths: &[PathData]) -> Vec<Point> {
    paths.iter().map(|p| p.subpaths[0].anchors[0].p).collect()
}

/// #1377: the frame is one rectangle or its four sides, at the bottom; a skew moves the
/// dividers toward the top / right (positive) or the bottom / left, in order and inside the
/// grid, and none leaves them evenly spaced.
#[test]
fn a_rectangular_grid_frames_and_skews_its_dividers() {
    let r = Rect::new(0.0, 0.0, 100.0, 100.0);
    let framed = rectangular_grid(r, (3, 0.0), (1, 0.0), true);
    assert!(framed[0].is_closed() && framed[1..].iter().all(|p| !p.is_closed()));
    assert_eq!(starts(&framed[1..]), [Point::new(0.0, 25.0), Point::new(0.0, 50.0), Point::new(0.0, 75.0), Point::new(50.0, 0.0)]);
    let sides = rectangular_grid(r, (3, 0.0), (1, 0.0), false);
    assert_eq!(sides.len(), 8);
    assert!(sides.iter().all(|p| !p.is_closed() && p.anchor_count() == 2));
    assert_eq!(sides[4..], framed[1..]);
    for (skew, toward_start) in [(100.0, true), (-100.0, false), (GRID_SKEW_MAX, true), (-1e9, false), (f64::INFINITY, true)] {
        let g = rectangular_grid(r, (3, skew), (3, -skew), true);
        let ys: Vec<f64> = starts(&g[1..4]).iter().map(|p| p.y).collect();
        let xs: Vec<f64> = starts(&g[4..]).iter().map(|p| p.x).collect();
        for v in [&ys, &xs] {
            assert!(v.windows(2).all(|w| w[0] < w[1]) && v[0] > 0.0 && v[2] < 100.0, "{skew}: {v:?}");
            // Toward the top (y) and the left (x) is toward 0: the middle divider passes the middle.
            assert_eq!(v[1] < 50.0, toward_start, "{skew}: {v:?}");
        }
        assert_eq!(ys, xs, "one curve for both axes");
    }
    // 100 % squares the fraction from the side the dividers crowd to: 1/4, 1/2 and 3/4 from the top.
    let g = rectangular_grid(r, (3, 100.0), (0, 0.0), true);
    assert!(close(&starts(&g[1..]).iter().map(|p| p.y).collect::<Vec<_>>(), &[6.25, 25.0, 56.25]), "{g:?}");
    assert_eq!(rectangular_grid(r, (3, f64::NAN), (1, f64::NAN), true), framed);
}

/// #1377: the ellipses come from the outside in and skew toward the outside (positive) or the
/// centre; the radial dividers keep the top one and skew clockwise (positive) of it or
/// counterclockwise; as compound paths the ellipses pair up into rings.
#[test]
fn a_polar_grid_skews_its_dividers_and_pairs_ellipses_into_rings() {
    let r = Rect::new(0.0, 0.0, 100.0, 100.0);
    let widths = |g: &[PathData], n: usize| g[..n].iter().map(|p| p.bounds().unwrap().width()).collect::<Vec<_>>();
    for (skew, want) in [(0.0, [100.0, 75.0, 50.0, 25.0]), (100.0, [100.0, 93.75, 75.0, 43.75]), (-100.0, [100.0, 56.25, 25.0, 6.25])] {
        let got = widths(&polar_grid(r, (3, skew), (0, 0.0), false), 4);
        assert!(close(&got, &want), "{skew}: {got:?}");
    }
    // Radial: four dividers point up, right, down and left; skewed, the first stays up and the
    // other three all point to the right (clockwise of it) or to the left.
    let ends = |skew: f64| polar_grid(r, (0, 0.0), (4, skew), false)[1..].iter().map(|p| p.subpaths[0].anchors[1].p).collect::<Vec<_>>();
    let even = ends(0.0);
    for (p, want) in even.iter().zip([(50.0, 0.0), (100.0, 50.0), (50.0, 100.0), (0.0, 50.0)]) {
        assert!(p.distance(Point::new(want.0, want.1)) < 1e-9, "{even:?}");
    }
    for (skew, right) in [(GRID_SKEW_MAX, true), (-GRID_SKEW_MAX, false)] {
        let e = ends(skew);
        assert!(e[0].distance(even[0]) < 1e-9);
        assert!(e[1..].iter().all(|p| (p.x > 50.0) == right && (p.x - 50.0).abs() > 1e-6), "{skew}: {e:?}");
    }
    // Compound: 4 ellipses are 2 rings, 5 are 2 rings and the innermost ellipse; each ring's
    // hole runs against its outside.
    for (concentric, shapes) in [(3, vec![2, 2]), (4, vec![2, 2, 1]), (0, vec![1])] {
        let g = polar_grid(r, (concentric, 0.0), (2, 0.0), true);
        assert_eq!(g.len(), shapes.len() + 2);
        assert_eq!(g[..shapes.len()].iter().map(|p| p.subpaths.len()).collect::<Vec<_>>(), shapes);
        for ring in g.iter().filter(|p| p.subpaths.len() == 2) {
            assert!(ring.is_closed());
            assert!(ring.subpaths[0].signed_area() * ring.subpaths[1].signed_area() < 0.0);
            assert!(ring.subpaths[0].signed_area().abs() > ring.subpaths[1].signed_area().abs());
        }
    }
}

/// An arc with Base Along Y, open or closed, convex or concave, is the arc with Base Along X in
/// the same box mirrored top to bottom, anchor for anchor and handle for handle.
#[test]
fn a_y_base_arc_is_the_x_base_arc_mirrored_top_to_bottom() {
    let mirror = |p: Point| Point::new(p.x, 20.0 + 70.0 - p.y);
    for closed in [false, true] {
        for slope in [100.0, 50.0, -50.0, -100.0] {
            let x = arc_segment(Point::new(10.0, 20.0), 0, 100.0, 50.0, true, slope, closed);
            let y = arc_segment(Point::new(10.0, 20.0), 0, 100.0, 50.0, false, slope, closed);
            let (xs, ys) = (&x.subpaths[0], &y.subpaths[0]);
            assert_eq!(ys.closed, closed);
            assert_eq!(xs.anchors.len(), ys.anchors.len(), "slope {slope}, closed {closed}");
            for (i, (p, q)) in xs.anchors.iter().zip(&ys.anchors).enumerate() {
                for (u, v) in [(p.p, q.p), (p.h_in, q.h_in), (p.h_out, q.h_out)] {
                    assert!(mirror(u).distance(v) < 1e-9, "slope {slope}, closed {closed}, anchor {i}: {u:?} mirrored is not {v:?}");
                }
            }
        }
    }
}

/// A closed convex arc is the quarter-ellipse sector of its box with either base: its area is
/// a quarter of the ellipse's, π/4 of the box's.
#[test]
fn a_closed_convex_arc_is_a_quarter_ellipse_sector_with_either_base() {
    for base_along_x in [true, false] {
        let a = arc_segment(Point::ZERO, 0, 100.0, 50.0, base_along_x, 100.0, true).subpaths[0].signed_area().abs();
        assert!((a / (100.0 * 50.0) - PI / 4.0).abs() < 0.01, "base along x {base_along_x}: area {a}");
    }
}

#[test]
fn arc_open_and_closed() {
    assert_eq!(arc(Point::ZERO, Point::new(10.0, 10.0), 0.0, false, true).anchor_count(), 2);
    assert!(arc(Point::ZERO, Point::new(10.0, 10.0), 0.0, true, true).subpaths[0].closed);
    let seg = arc_segment(Point::ZERO, 0, 100.0, 50.0, true, 50.0, false);
    assert_eq!(seg.anchor_count(), 2);
}

#[test]
fn ellipse_arc_modes_and_configured_shapes() {
    let r = Rect::new(0.0, 0.0, 100.0, 100.0);
    let slice = ellipse_arc(r, 0.0, 90.0, EllipseMode::Slice);
    assert!(slice.is_closed() && slice.anchor_count() == 3);
    assert_eq!(slice, ellipse_pie(r, 0.0, 90.0), "ellipse_pie matches Slice mode");
    let chord = ellipse_arc(r, 0.0, 90.0, EllipseMode::Chord);
    assert!(chord.is_closed() && chord.anchor_count() == 2);
    let open_arc = ellipse_arc(r, 0.0, 90.0, EllipseMode::Arc);
    assert!(!open_arc.is_closed() && open_arc.anchor_count() == 2);
    let whole = ellipse_arc(r, 0.0, 90.0, EllipseMode::Whole);
    assert_eq!(whole, ellipse(r));

    // Rectangle opened/cut with apply_shape_arc
    let rect_open = apply_shape_arc(rectangle(r), r.center(), 30.0, 300.0, EllipseMode::Arc);
    assert!(!rect_open.is_closed());
    let rect_slice = apply_shape_arc(rectangle(r), r.center(), 30.0, 300.0, EllipseMode::Slice);
    assert!(rect_slice.is_closed() && rect_slice.subpaths[0].anchors[0].p == r.center());

    // Polygon and Star with rounded and randomized, and unconfigured parity
    for rotation in [0.0, 30.0] {
        assert_eq!(polygon_configured(Point::ZERO, 50.0, 6, rotation, 0.0, 0.0), polygon(Point::ZERO, 50.0, 6, rotation));
        assert_eq!(star_configured(Point::ZERO, 50.0, 25.0, 5, rotation, 0.0, 0.0), star(Point::ZERO, 50.0, 25.0, 5, rotation));
    }
    let poly_round = polygon_configured(Point::ZERO, 50.0, 6, 0.0, 0.5, 0.1);
    assert_eq!(poly_round.anchor_count(), 6);
    assert!(poly_round.subpaths[0].anchors.iter().all(|a| a.has_in() && a.has_out()));
    let star_round = star_configured(Point::ZERO, 50.0, 25.0, 5, 0.0, 0.5, 0.1);
    assert_eq!(star_round.anchor_count(), 10);

    // Spiral configured
    let sp = spiral_configured(Point::ZERO, 100.0, 3.0, 1.5, 0.25, true);
    assert!(!sp.is_closed() && sp.anchor_count() == 13);

    // 3D Box
    let b3d = box3d(r, 30.0, 35.0, 0.0, true, true, true);
    assert!(!b3d.subpaths.is_empty() && b3d.subpaths.iter().all(|s| s.closed && s.anchors.len() == 4));
}

#[test]
fn configured_polygon_and_star_treat_non_finite_rotation_as_zero() {
    for (rounded, randomized) in [(0.0, 0.0), (f64::NAN, f64::INFINITY), (0.5, 0.25)] {
        let polygon_at = |rotation| polygon_configured(Point::ZERO, 50.0, 6, rotation, rounded, randomized);
        let star_at = |rotation| star_configured(Point::ZERO, 50.0, 25.0, 5, rotation, rounded, randomized);
        let zero_polygon = polygon_at(0.0);
        let zero_star = star_at(0.0);
        for rotation in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(polygon_at(rotation), zero_polygon, "polygon rotation: {rotation}");
            assert_eq!(star_at(rotation), zero_star, "star rotation: {rotation}");
        }
        assert_ne!(polygon_at(30.0), zero_polygon);
        assert_ne!(star_at(30.0), zero_star);
    }
}

/// Rounded with no Randomize still builds the rounded contour, for stars and polygons alike.
#[test]
fn rounded_shapes_without_randomize_have_handles_on_every_anchor() {
    let star = star_configured(Point::ZERO, 50.0, 25.0, 5, 0.0, 0.5, 0.0);
    assert_eq!(star.anchor_count(), 10);
    assert!(star.subpaths[0].anchors.iter().all(|a| a.has_in() && a.has_out()), "star: {star:?}");
    let poly = polygon_configured(Point::ZERO, 50.0, 6, 0.0, 0.5, 0.0);
    assert_eq!(poly.anchor_count(), 6);
    assert!(poly.subpaths[0].anchors.iter().all(|a| a.has_in() && a.has_out()), "polygon: {poly:?}");
}

/// A rounded square's handles run along the unit tangent at each corner: 0.4 × Rounded of the
/// side long, at right angles to the radius.
#[test]
fn rounding_handles_are_their_share_of_the_side_along_the_tangent() {
    let radius = 50.0;
    let path = polygon_configured(Point::ZERO, radius, 4, 0.0, 1.0, 0.0);
    let side = radius * 2.0_f64.sqrt();
    let want = 0.4 * side;
    assert_eq!(path.anchor_count(), 4);
    for a in &path.subpaths[0].anchors {
        let (h_out, h_in, out_from_center) = (a.h_out - a.p, a.p - a.h_in, a.p.to_vec2());
        assert!((h_out.hypot() - want).abs() < 1e-9, "out handle {} long, want {want}", h_out.hypot());
        assert!((h_in.hypot() - want).abs() < 1e-9, "in handle {} long, want {want}", h_in.hypot());
        assert!(h_out.dot(out_from_center).abs() < 1e-9, "out handle {h_out:?} is not at right angles to {out_from_center:?}");
        assert!(h_in.dot(out_from_center).abs() < 1e-9, "in handle {h_in:?} is not at right angles to {out_from_center:?}");
    }
}

/// A spiral starts at its center (inner radius 0) and ends a radius away, at the angle its turns
/// reach: an eighth past three whole turns, clockwise on screen, is down and to the right.
#[test]
fn a_spiral_runs_from_its_center_to_the_radius_at_its_last_angle() {
    let (center, radius) = (Point::new(50.0, 60.0), 100.0);
    let sp = spiral_configured(center, radius, 3.125, 1.0, 0.0, true);
    let anchors = &sp.subpaths[0].anchors;
    let (first, last) = (anchors[0].p, anchors[anchors.len() - 1].p);
    assert!(first.distance(center) < 1e-9, "first anchor {first:?}, center {center:?}");
    let diagonal = radius / 2.0_f64.sqrt();
    let want = Point::new(center.x + diagonal, center.y + diagonal);
    assert!(last.distance(want) < 1e-9, "last anchor {last:?}, want {want:?}");
    assert!((last.distance(center) - radius).abs() < 1e-9);
}

/// Randomize moves each vertex out or in by at most 45% of its radius per unit of Randomize,
/// and does move some.
#[test]
fn randomize_keeps_vertex_radii_within_their_range() {
    let distances = |p: &PathData| p.subpaths[0].anchors.iter().map(|a| a.p.distance(Point::ZERO)).collect::<Vec<_>>();
    let within = |d: f64, base: f64| d >= base * 0.55 - 1e-9 && d <= base * 1.45 + 1e-9;

    let poly = distances(&polygon_configured(Point::ZERO, 50.0, 8, 0.0, 0.0, 1.0));
    assert_eq!(poly.len(), 8);
    assert!(poly.iter().all(|&d| within(d, 50.0)), "polygon radii {poly:?}");
    assert!(poly.iter().any(|&d| (d - 50.0).abs() > 1e-6), "Randomize moved no vertex: {poly:?}");

    let star = distances(&star_configured(Point::ZERO, 50.0, 25.0, 5, 0.0, 0.0, 1.0));
    assert_eq!(star.len(), 10);
    let (tips, inner): (Vec<_>, Vec<_>) = star.iter().enumerate().partition(|(i, _)| i % 2 == 0);
    assert!(tips.iter().all(|&(_, &d)| within(d, 50.0)), "star tips {tips:?}");
    assert!(inner.iter().all(|&(_, &d)| within(d, 25.0)), "star inner points {inner:?}");
    assert!(star.iter().zip([50.0, 25.0].iter().cycle()).any(|(d, base)| (d - base).abs() > 1e-6), "{star:?}");
}

/// Every face of a box drawn without perspective is a parallelogram with four distinct
/// corners, seen from each side of the box.
#[test]
fn a_parallel_box_draws_its_faces_as_parallelograms() {
    let r = Rect::new(0.0, 0.0, 100.0, 80.0);
    for (ax, ay) in [(30.0, 35.0), (-30.0, 35.0), (30.0, -35.0), (-30.0, -35.0), (150.0, 215.0)] {
        let b = box3d(r, ax, ay, 0.0, true, true, true);
        assert!(!b.subpaths.is_empty());
        for sp in &b.subpaths {
            let p: Vec<Point> = sp.anchors.iter().map(|a| a.p).collect();
            assert_eq!(p.len(), 4);
            let gap = (p[0].to_vec2() + p[2].to_vec2() - p[1].to_vec2() - p[3].to_vec2()).hypot();
            assert!(gap < 1e-6, "angles ({ax}, {ay}): face {p:?} is not a parallelogram");
            for i in 0..4 {
                for j in i + 1..4 {
                    assert!(p[i].distance(p[j]) > 1e-6, "angles ({ax}, {ay}): face {p:?} repeats a corner");
                }
            }
        }
    }
}

/// A box draws only the faces that look toward the viewer: they cover its outline without
/// overlapping, so their areas add up to the area of the outline, from every side, with and
/// without perspective. A face turned away (the front face past 90 degrees on Y) is not drawn.
#[test]
fn a_box_draws_only_the_faces_toward_the_viewer() {
    fn hull_area(mut pts: Vec<Point>) -> f64 {
        pts.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
        let cross = |o: Point, a: Point, b: Point| (a - o).cross(b - o);
        let mut hull: Vec<Point> = Vec::new();
        for pass in 0..2 {
            let start = hull.len();
            let iter: Box<dyn Iterator<Item = &Point>> = if pass == 0 { Box::new(pts.iter()) } else { Box::new(pts.iter().rev()) };
            for &p in iter {
                while hull.len() >= start + 2 && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0 {
                    hull.pop();
                }
                hull.push(p);
            }
            hull.pop();
        }
        SubPath::polyline(&hull, true).signed_area().abs()
    }
    let r = Rect::new(0.0, 0.0, 100.0, 80.0);
    for (ax, ay, az) in [(30.0, 35.0, 0.0), (30.0, 105.0, 0.0), (30.0, 180.0, 0.0), (-30.0, 250.0, 40.0), (200.0, -100.0, 15.0)] {
        for parallel in [true, false] {
            let b = box3d(r, ax, ay, az, parallel, parallel, parallel);
            assert!(
                !b.subpaths.is_empty() && b.subpaths.len() <= 3,
                "angles ({ax}, {ay}, {az}), parallel {parallel}: {} faces",
                b.subpaths.len()
            );
            if parallel && (ay == 35.0 || ay == 105.0) && (ax, az) == (30.0, 0.0) {
                assert_eq!(b.subpaths.len(), 3, "a parallel box turned ({ax}, {ay}, {az}) shows three faces");
            }
            let faces: f64 = b.subpaths.iter().map(|s| s.signed_area()).sum();
            let outline = hull_area(b.subpaths.iter().flat_map(|s| s.anchors.iter().map(|a| a.p)).collect());
            assert!(
                (faces - outline).abs() < 1e-6 * outline,
                "angles ({ax}, {ay}, {az}), parallel {parallel}: faces cover {faces}, outline {outline}"
            );
        }
    }
}

/// An end angle a hair short of a full turn opens the whole shape for Arc instead of cutting it.
#[test]
fn a_span_within_rounding_of_a_full_turn_opens_the_whole_shape() {
    let r = Rect::new(0.0, 0.0, 100.0, 60.0);
    let mut opened = ellipse(r);
    opened.subpaths[0].closed = false;
    assert_eq!(apply_shape_arc(ellipse(r), r.center(), 0.0, -1e-10, EllipseMode::Arc), opened);
}
