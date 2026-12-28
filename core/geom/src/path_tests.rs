use super::*;

/// #9225: a straight segment bent from its middle bows evenly: its handles leave from along the
/// line, toward the middle, not straight out of its anchors, and the grabbed point follows.
#[test]
fn bending_a_straight_segment_pulls_its_handles_from_along_the_line() {
    for t in [0.5, 0.3, 0.1] {
        let mut sp = SubPath::polyline(&[Point::new(0.0, 0.0), Point::new(300.0, 0.0)], false);
        let grabbed = sp.segment(0).eval(t);
        let dv = kurbo::Vec2::new(0.0, 60.0);
        assert!(sp.bend_segment(0, t, dv));
        let (a, b) = (sp.anchors[0], sp.anchors[1]);
        assert!(a.h_out.x > a.p.x + 1.0 && b.h_in.x < b.p.x - 1.0, "t {t}: {a:?} {b:?}");
        let landed = sp.segment(0).nearest(grabbed + dv, 1e-9).distance_sq.sqrt();
        assert!(landed < 1e-6, "t {t}: the grabbed point is {landed} off the pointer");
    }
    // No move leaves it as it was, a smooth end's other handle included.
    let mut sp = SubPath::polyline(&[Point::new(0.0, 0.0), Point::new(300.0, 0.0)], false);
    sp.anchors[1].h_out = Point::new(300.0, 50.0);
    sp.anchors[1].kind = AnchorKind::Smooth;
    let before = sp.clone();
    assert!(sp.bend_segment(0, 0.5, kurbo::Vec2::ZERO));
    assert_eq!(sp.anchors, before.anchors);
}
use super::*;
use kurbo::Shape;

/// `bounds` walks the anchors in place: bit for bit what the kurbo path it stands for gives,
/// joined with the point of each lone anchor, for lines, curves, open and closed subpaths, lone
/// anchors and empty subpaths.
#[test]
fn bounds_match_the_bezpath_bit_for_bit() {
    use proptest::prelude::*;
    fn reference(pd: &PathData) -> Option<Rect> {
        if pd.is_empty() {
            return None;
        }
        let bp = pd.to_bezpath();
        let segments = bp.segments().next().is_some().then(|| curve_bounds(&bp));
        let lone = pd.subpaths.iter().filter(|s| s.segment_count() == 0).filter_map(|s| s.anchors.first()).map(|a| Rect::from_points(a.p, a.p));
        lone.chain(segments).reduce(|bb, r| bb.union(r))
    }
    let bits = |r: Option<Rect>| r.map(|r| [r.x0, r.y0, r.x1, r.y1].map(f64::to_bits));
    let coord = || prop_oneof![(-1e3f64..1e3), Just(0.0), Just(1e-300), Just(-7.25)];
    let pt = move || (coord(), coord()).prop_map(|(x, y)| Point::new(x, y));
    // Handles retracted (equal to the anchor) a third of the time: lines and curves mix.
    let handle = move || prop_oneof![Just(None), pt().prop_map(Some)];
    let anchor =
        (pt(), handle(), handle()).prop_map(|(p, i, o)| Anchor { p, h_in: i.unwrap_or(p), h_out: o.unwrap_or(p), kind: AnchorKind::Corner });
    let sub = (proptest::collection::vec(anchor, 0..6), any::<bool>()).prop_map(|(a, c)| SubPath::new(a, c));
    let path = proptest::collection::vec(sub, 0..4).prop_map(PathData::new);
    proptest!(ProptestConfig::with_cases(2000), |(pd in path)| {
        prop_assert_eq!(bits(pd.bounds()), bits(reference(&pd)));
        // The kurbo path the anchors stand for draws and measures the same boxes.
        for dots in [false, true] {
            prop_assert_eq!(bits(drawn_curve_bounds(&pd.to_bezpath(), dots)), bits(pd.drawn_bounds(dots)));
        }
        prop_assert_eq!(bits(anchored_curve_bounds(&pd.to_bezpath())), bits(pd.bounds()));
    });
    // Two lone anchors: the path has no segment, and the box spans the two points.
    let lone = PathData::new(vec![SubPath::polyline(&[Point::new(5.0, 5.0)], false), SubPath::polyline(&[Point::new(9.0, 1.0)], true)]);
    assert_eq!(lone.bounds(), Some(Rect::new(5.0, 1.0, 9.0, 5.0)));
    assert_eq!(bits(lone.bounds()), bits(reference(&lone)));
    // A lone anchor beside a segment widens the segment's box to reach it.
    let line = SubPath::polyline(&[Point::new(0.0, 0.0), Point::new(4.0, 2.0)], false);
    let beside = PathData::new(vec![line.clone(), SubPath::polyline(&[Point::new(20.0, -3.0)], false)]);
    let segment_only = PathData::single(line).bounds().unwrap_or_default();
    let both = beside.bounds().unwrap_or_default();
    assert!(both.x1 >= 20.0 && both.y0 <= -3.0, "{both:?} leaves out the lone anchor at (20, -3)");
    assert_eq!(both.union(segment_only), both, "{both:?} leaves out part of the segment's box {segment_only:?}");
    // What a stroke draws leaves out the open lone anchor, and a closed one without dots.
    assert_eq!(beside.drawn_bounds(true), Some(segment_only), "an open lone anchor draws nothing");
    let dot = PathData::new(vec![beside.subpaths[0].clone(), SubPath::polyline(&[Point::new(20.0, -3.0)], true)]);
    assert_eq!(dot.drawn_bounds(true), dot.bounds(), "a closed lone anchor draws a dot");
    assert_eq!(dot.drawn_bounds(false), Some(segment_only), "without dots, a closed lone anchor draws nothing");
    assert_eq!(lone.drawn_bounds(false), None, "lone anchors alone draw nothing");
    // A NaN anchor differs from itself: kurbo closes such a subpath with a line of its own.
    let nan = Point::new(f64::NAN, 1.0);
    let closed = |pts: &[Point]| SubPath::polyline(pts, true);
    for pd in [
        PathData::new(vec![closed(&[nan]), closed(&[Point::new(5.0, 5.0)])]),
        PathData::new(vec![closed(&[nan, Point::new(3.0, 4.0), Point::new(6.0, 1.0)])]),
    ] {
        assert_eq!(bits(pd.bounds()), bits(reference(&pd)));
        assert_eq!(bits(anchored_curve_bounds(&pd.to_bezpath())), bits(pd.bounds()));
    }
    // kurbo's own box leaves out the lone anchor, and measures a path of one anchor at the origin.
    assert_eq!(anchored_curve_bounds(&beside.to_bezpath()), beside.bounds());
    assert_ne!(Some(beside.to_bezpath().bounding_box()), beside.bounds());
    let one = PathData::single(SubPath::polyline(&[Point::new(7.0, 8.0)], false));
    assert_eq!(anchored_curve_bounds(&one.to_bezpath()), Some(Rect::new(7.0, 8.0, 7.0, 8.0)));
    assert_eq!(anchored_curve_bounds(&BezPath::new()), None);
}

fn square() -> PathData {
    PathData::single(SubPath::polyline(&[Point::new(0.0, 0.0), Point::new(10.0, 0.0), Point::new(10.0, 10.0), Point::new(0.0, 10.0)], true))
}

#[test]
fn anchors_serialize_compactly_and_read_v1_maps() {
    let corner = Anchor::corner(Point::new(1.0, 2.0));
    assert_eq!(serde_json::to_string(&corner).unwrap(), r#"{"p":[1.0,2.0]}"#);
    let smooth = Anchor { p: Point::new(1.0, 2.0), h_in: Point::new(0.0, 2.0), h_out: Point::new(2.0, 2.0), kind: AnchorKind::Smooth };
    let back: Anchor = serde_json::from_str(&serde_json::to_string(&smooth).unwrap()).unwrap();
    assert_eq!(back, smooth);
    let v1 = r#"{"p":{"x":1.0,"y":2.0},"in":{"x":0.0,"y":2.0},"out":{"x":2.0,"y":2.0},"kind":"Smooth"}"#;
    assert_eq!(serde_json::from_str::<Anchor>(v1).unwrap(), smooth);
    let v1_corner = r#"{"p":{"x":1.0,"y":2.0},"in":{"x":1.0,"y":2.0},"out":{"x":1.0,"y":2.0},"kind":"Corner"}"#;
    assert_eq!(serde_json::from_str::<Anchor>(v1_corner).unwrap(), corner);
}

#[test]
fn square_bounds_and_area() {
    let p = square();
    assert_eq!(p.bounds(), Some(Rect::new(0.0, 0.0, 10.0, 10.0)));
    assert!((p.subpaths[0].area().abs() - 100.0).abs() < 1e-9);
    assert_eq!(p.subpaths[0].segment_count(), 4);
}

#[test]
fn subpath_area_matches_bezpath_for_open_and_closed_paths() {
    // An open path's area here is the sum along its drawn segments without a closing line.
    let mut bp = BezPath::new();
    bp.move_to((7.0, 8.0));
    bp.curve_to((12.0, 17.0), (21.0, -4.0), (30.0, 13.0));
    bp.line_to((42.0, 15.0));
    let mixed = PathData::from_bezpath(&bp).subpaths.remove(0);
    for closed in [false, true] {
        for mut sp in [mixed.clone(), SubPath::polyline(&[Point::new(5.0, 19.0)], closed), SubPath::new(Vec::new(), closed)] {
            sp.closed = closed;
            let mut reference = BezPath::new();
            sp.to_bezpath_into(&mut reference);
            assert_eq!(sp.area().to_bits(), reference.area().to_bits());
        }
    }
}

#[test]
fn bezpath_roundtrip_polyline() {
    let p = square();
    let bp = p.to_bezpath();
    let back = PathData::from_bezpath(&bp);
    assert_eq!(back.subpaths.len(), 1);
    assert_eq!(back.subpaths[0].anchors.len(), 4);
    assert!(back.subpaths[0].closed);
    assert_eq!(back.bounds(), p.bounds());
}

#[test]
fn bezpath_roundtrip_curves() {
    let c = kurbo::Circle::new((50.0, 50.0), 20.0);
    let bp = c.to_path(1e-3);
    let pd = PathData::from_bezpath(&bp);
    assert_eq!(pd.subpaths.len(), 1);
    assert!(pd.subpaths[0].closed);
    let b = pd.bounds().unwrap();
    assert!((b.width() - 40.0).abs() < 1e-3);
    // All anchors of a circle are smooth.
    assert!(pd.subpaths[0].anchors.iter().all(|a| a.kind == AnchorKind::Smooth));
}

#[test]
fn insert_anchor_on_line_keeps_shape() {
    let mut p = square();
    let before = p.bounds();
    let idx = p.subpaths[0].insert_anchor(0, 0.5);
    assert_eq!(idx, 1);
    assert_eq!(p.subpaths[0].anchors[1].p, Point::new(5.0, 0.0));
    assert_eq!(p.bounds(), before);
    assert_eq!(p.anchor_count(), 5);
}

#[test]
fn insert_anchor_on_curve_keeps_shape() {
    let bp = kurbo::Circle::new((0.0, 0.0), 10.0).to_path(1e-3);
    let mut pd = PathData::from_bezpath(&bp);
    let area0 = pd.subpaths[0].area();
    pd.subpaths[0].insert_anchor(1, 0.3);
    assert!((pd.subpaths[0].area() - area0).abs() < 1e-6);
}

#[test]
fn nearest_on_edge() {
    let p = square();
    let (_, seg, _, q, d) = p.nearest(Point::new(5.0, -3.0)).unwrap();
    assert_eq!(seg, 0);
    assert!((q.x - 5.0).abs() < 1e-6 && q.y.abs() < 1e-6);
    assert!((d - 3.0).abs() < 1e-6);
}

/// [`PathData::nearest`] without skipping any segment: every segment projected, the first of
/// equal distances kept.
fn nearest_exhaustive(pd: &PathData, p: Point) -> Option<(usize, usize, f64, Point, f64)> {
    let mut best: Option<(usize, usize, f64, Point, f64)> = None;
    for (si, sp) in pd.subpaths.iter().enumerate() {
        for seg in 0..sp.segment_count() {
            let c = sp.segment(seg);
            let n = c.nearest(p, 1e-6);
            let d = n.distance_sq.sqrt();
            if best.is_none_or(|b| d < b.4) {
                best = Some((si, seg, n.t, c.eval(n.t), d));
            }
        }
    }
    best
}

#[test]
fn nearest_matches_every_segment_projected() {
    // A fixed linear congruential sequence, so each run tests the same paths and points.
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = move |n: u64| {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % n
    };
    let mut compared = 0;
    for _ in 0..400 {
        // Anchors and handles on a coarse grid, so that many points are equally near two
        // segments and the first of them has to win.
        let subpaths = (0..next(4))
            .map(|_| {
                let anchors = (0..next(9))
                    .map(|_| {
                        let p = Point::new(next(9) as f64 * 5.0, next(9) as f64 * 5.0);
                        if next(3) == 0 {
                            let h = |v: u64| (v as f64 - 3.0) * 5.0;
                            Anchor::with_handles(p, p + kurbo::Vec2::new(h(next(7)), h(next(7))), p + kurbo::Vec2::new(h(next(7)), h(next(7))))
                        } else {
                            Anchor::corner(p)
                        }
                    })
                    .collect();
                SubPath::new(anchors, next(2) == 0)
            })
            .collect();
        let pd = PathData { subpaths };
        for _ in 0..30 {
            let p = Point::new(next(101) as f64 * 0.5 - 5.0, next(101) as f64 * 0.5 - 5.0);
            assert_eq!(pd.nearest(p), nearest_exhaustive(&pd, p), "{pd:?} at {p:?}");
            compared += 1;
        }
    }
    assert_eq!(compared, 12_000);
}

#[test]
fn nearest_on_open_closed_compound_one_anchor_and_empty_paths() {
    let pts = [Point::new(0.0, 0.0), Point::new(10.0, 0.0), Point::new(10.0, 10.0), Point::new(0.0, 10.0)];
    let open = PathData::single(SubPath::polyline(&pts, false));
    let closed = square();
    let mut compound = square();
    compound.subpaths.push(SubPath::polyline(&[Point::new(20.0, 0.0), Point::new(30.0, 0.0)], false));
    let one = PathData::single(SubPath::new(vec![Anchor::corner(Point::new(5.0, 5.0))], true));
    let empty = PathData::default();
    let probes = [Point::new(5.0, 5.0), Point::new(-2.0, 5.0), Point::new(25.0, 1.0), Point::new(10.0, 10.0), Point::new(1e6, -1e6)];
    for pd in [&open, &closed, &compound, &one, &empty] {
        for p in probes {
            assert_eq!(pd.nearest(p), nearest_exhaustive(pd, p), "{pd:?} at {p:?}");
        }
    }
    // The center of the square is 5 from every side, and the first side wins.
    assert_eq!(closed.nearest(Point::new(5.0, 5.0)).map(|n| (n.0, n.1, n.4)), Some((0, 0, 5.0)));
    // The closing side of the closed square is nearer than the open path's segments.
    assert_eq!(closed.nearest(Point::new(-2.0, 5.0)).map(|n| (n.1, n.4)), Some((3, 2.0)));
    assert_eq!(open.nearest(Point::new(-2.0, 5.0)).map(|n| n.1), Some(0));
    assert_eq!(compound.nearest(Point::new(25.0, 1.0)).map(|n| (n.0, n.1, n.4)), Some((1, 0, 1.0)));
    assert_eq!(one.nearest(Point::new(5.0, 5.0)), None);
    assert_eq!(empty.nearest(Point::new(5.0, 5.0)), None);
}

#[test]
fn nearest_with_huge_or_non_finite_coordinates_matches_every_segment_projected() {
    let far = [1e200, -1e300, f64::INFINITY, f64::NAN];
    for v in far {
        // A far segment first, then the segments with the huge coordinate, then nearer ones.
        let mut pd = PathData::single(SubPath::polyline(&[Point::new(100.0, 100.0), Point::new(110.0, 100.0)], false));
        pd.subpaths.push(SubPath::polyline(&[Point::new(20.0, 0.0), Point::new(v, 5.0), Point::new(30.0, 0.0)], false));
        pd.subpaths.extend(square().subpaths);
        pd.subpaths.push(SubPath::polyline(&[Point::new(40.0, 0.0), Point::new(50.0, 0.0)], false));
        for p in [Point::new(5.0, -1.0), Point::new(45.0, 1.0), Point::new(25.0, 0.0), Point::new(v, 0.0), Point::new(1e150, 1e150)] {
            // Debug output, so that a NaN distance compares equal to itself.
            assert_eq!(format!("{:?}", pd.nearest(p)), format!("{:?}", nearest_exhaustive(&pd, p)), "{v} at {p:?}");
        }
    }
}

#[test]
fn reverse_flips_area_sign() {
    let mut p = square();
    let a = p.subpaths[0].area();
    p.reverse();
    assert!((p.subpaths[0].area() + a).abs() < 1e-9);
}

#[test]
fn transform_moves_bounds() {
    let p = square().transformed(Affine::translate((5.0, 5.0)));
    assert_eq!(p.bounds(), Some(Rect::new(5.0, 5.0, 15.0, 15.0)));
}

/// A curve from (100, 100) to (300, 100) with the given out and in handles.
fn curve(h_out: Point, h_in: Point) -> PathData {
    let a = Anchor::with_handles(Point::new(100.0, 100.0), Point::new(100.0, 100.0), h_out);
    let b = Anchor::with_handles(Point::new(300.0, 100.0), h_in, Point::new(300.0, 100.0));
    PathData::single(SubPath::new(vec![a, b], false))
}

/// A curve whose handles are at ±1e308 or infinite is measured by its control points: its box
/// holds every finite point of the curve, and an infinite handle makes the box infinite. Handles
/// at ±`f64::MAX / 16` are measured by the curve's extrema, and that box holds the curve too.
#[test]
fn bounds_hold_a_curve_whose_handles_are_huge() {
    // `eval` rounds: a point may sit a few ulps outside the box.
    let within = |v: f64, lo: f64, hi: f64| {
        let e = 1e-12 * v.abs().max(1.0);
        lo - e <= v && v <= hi + e
    };
    let holds_curve = |h_out: Point, h_in: Point, b: Rect| {
        let c = CubicBez::new(Point::new(100.0, 100.0), h_out, h_in, Point::new(300.0, 100.0));
        for i in 0..=20 {
            let q = c.eval(f64::from(i) / 20.0);
            if q.is_finite() {
                assert!(within(q.x, b.x0, b.x1) && within(q.y, b.y0, b.y1), "{h_out:?} {h_in:?}: {q:?} is outside {b:?}");
            }
        }
    };
    let cases = [
        (Point::new(100.0, 1e308), Point::new(300.0, 1e308)),
        (Point::new(100.0, -1e308), Point::new(300.0, 1e308)),
        (Point::new(-1.7e308, 100.0), Point::new(1.7e308, 100.0)),
        (Point::new(f64::INFINITY, 100.0), Point::new(250.0, 100.0)),
    ];
    for (h_out, h_in) in cases {
        let p = curve(h_out, h_in);
        let b = p.bounds().unwrap();
        assert_eq!(Some(b), p.control_bounds(), "{h_out:?} {h_in:?}");
        holds_curve(h_out, h_in, b);
    }
    assert!(!curve(Point::new(f64::INFINITY, 100.0), Point::new(250.0, 100.0)).bounds().unwrap().x1.is_finite());
    let m = f64::MAX / 16.0;
    for (h_out, h_in) in [(Point::new(100.0, m), Point::new(300.0, m)), (Point::new(100.0, -m), Point::new(300.0, m))] {
        let b = curve(h_out, h_in).bounds().unwrap();
        assert!(b.y0.is_finite() && b.y1.is_finite() && b.y1 < m, "{h_out:?} {h_in:?}: {b:?}");
        holds_curve(h_out, h_in, b);
    }
}

/// Ordinary paths, and curves whose handles are large but below `f64::MAX / 16`, measure as
/// kurbo's `bounding_box` measures them, bit for bit.
#[test]
fn bounds_of_ordinary_paths_match_kurbo_bit_for_bit() {
    let circle = PathData::from_bezpath(&kurbo::Circle::new((50.0, 50.0), 20.0).to_path(1e-3));
    let s_curve = curve(Point::new(180.0, -40.0), Point::new(220.0, 240.0));
    let mut two = square();
    two.subpaths.extend(circle.transformed(Affine::translate((-75.5, 30.25))).subpaths);
    let lone = PathData::new(vec![SubPath::new(vec![Anchor::corner(Point::new(1.0, 2.0))], false), square().subpaths[0].clone()]);
    let quad = PathData::from_bezpath(&BezPath::from_svg("M0 0 Q 50 -80 100 0 Q 150 80 200 0").unwrap());
    for p in [square(), circle, s_curve, two, lone, quad, curve(Point::new(100.0, 1e300), Point::new(300.0, -1e300))] {
        let ours = p.bounds().unwrap();
        let kurbo = p.to_bezpath().bounding_box();
        let bits = |r: Rect| [r.x0, r.y0, r.x1, r.y1].map(f64::to_bits);
        assert_eq!(bits(ours), bits(kurbo), "{ours:?} {kurbo:?}");
    }
}

#[test]
fn smooth_detection() {
    let a = Anchor::with_handles(Point::new(0.0, 0.0), Point::new(-1.0, 0.0), Point::new(2.0, 0.0));
    assert_eq!(a.kind, AnchorKind::Smooth);
    let c = Anchor::with_handles(Point::new(0.0, 0.0), Point::new(-1.0, 0.0), Point::new(0.0, 2.0));
    assert_eq!(c.kind, AnchorKind::Corner);
}

/// Handles too large to measure give the curve no length instead of subdividing it without end.
#[test]
fn anchor_positions_of_an_unmeasurable_curve_are_finite() {
    let p = curve(Point::new(100.0, 1e300), Point::new(300.0, -1e300));
    assert_eq!(p.subpaths[0].anchor_arc_positions(), [0.0, 0.0]);
}

#[test]
fn length_of_square() {
    assert!((square().length() - 40.0).abs() < 1e-6);
}

#[test]
fn streamed_length_matches_bezpath_of_mixed_subpaths() {
    let lone = Point::new(1.0, 1.0);
    let triangle = [Point::ZERO, Point::new(10.0, 0.0), Point::new(10.0, 10.0)];
    let start = Point::new(20.0, 20.0);
    let end = Point::new(30.0, 20.0);
    let h_out = Point::new(23.0, 30.0);
    let h_in = Point::new(27.0, 30.0);
    let path = PathData::new(vec![
        SubPath::new(vec![], true),
        SubPath::polyline(&[lone], true),
        SubPath::polyline(&triangle, true),
        SubPath::new(vec![Anchor::with_handles(start, start, h_out), Anchor::with_handles(end, h_in, end)], false),
    ]);
    let mut expected = BezPath::new();
    expected.move_to(lone);
    expected.close_path();
    expected.move_to(triangle[0]);
    expected.line_to(triangle[1]);
    expected.line_to(triangle[2]);
    expected.line_to(triangle[0]);
    expected.close_path();
    expected.move_to(start);
    expected.curve_to(h_out, h_in, end);
    assert_eq!(path.to_bezpath().elements(), expected.elements());
    assert_eq!(path.path_segments().collect::<Vec<_>>(), expected.segments().collect::<Vec<_>>());
    let old_length: f64 = expected.segments().map(|s| measured_arclen(&s, 1e-6)).sum();
    assert_eq!(path.length().to_bits(), old_length.to_bits());
}

/// A quadratic segment whose three points coincide measures 0, not NaN; quadratic segments
/// with only two points together, and an ordinary one, keep kurbo's length.
#[test]
fn measured_arclen_of_a_quad_whose_points_coincide_is_zero() {
    let quad = |a: (f64, f64), b: (f64, f64), c: (f64, f64)| PathSeg::Quad(kurbo::QuadBez::new(a, b, c));
    assert_eq!(measured_arclen(&quad((5.0, 5.0), (5.0, 5.0), (5.0, 5.0)), 1e-6), 0.0);
    assert_eq!(measured_arclen(&quad((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)), 1e-3), 0.0);
    assert!((measured_arclen(&quad((0.0, 0.0), (0.0, 0.0), (10.0, 0.0)), 1e-6) - 10.0).abs() < 1e-6);
    assert!((measured_arclen(&quad((0.0, 0.0), (10.0, 0.0), (0.0, 0.0)), 1e-6) - 10.0).abs() < 1e-6);
    let ordinary = quad((0.0, 0.0), (10.0, 0.0), (10.0, 10.0));
    assert_eq!(measured_arclen(&ordinary, 1e-6), kurbo::ParamCurveArclen::arclen(&ordinary, 1e-6));
}

#[test]
fn serde_roundtrip() {
    let p = square();
    let s = serde_json::to_string(&p).unwrap();
    let back: PathData = serde_json::from_str(&s).unwrap();
    assert_eq!(p, back);
}

/// A nested budget reads within the outer scope's balance, and what it reads counts against
/// the outer scope: without both, nested scopes multiply the document limit.
#[test]
fn nested_anchor_budgets_share_the_outer_balance() {
    let path = |n: usize| {
        let anchors: Vec<String> = (0..n).map(|i| format!("{{\"p\":[{i},0]}}")).collect();
        format!("{{\"subpaths\":[{{\"anchors\":[{}]}}]}}", anchors.join(","))
    };
    let read = |n: usize| serde_json::from_str::<PathData>(&path(n)).is_ok();
    with_anchor_budget(3, || {
        assert!(read(1));
        with_anchor_budget(10, || {
            // The nested scope has the outer balance, not its own max.
            assert!(read(2));
            assert!(!read(1));
        });
        // What the nested scope read is spent from the outer scope too.
        assert!(!read(1));
    });
    // A single scope reads exactly its budget, and no scope is no limit.
    with_anchor_budget(2, || {
        assert!(read(2));
        assert!(!read(1));
    });
    assert!(read(4));
}

/// A read past the budget names the limit in force, the scope's own or the outer scope's
/// balance, not the default [`MAX_READ_ANCHORS`].
#[test]
fn a_refused_read_names_the_limit_in_force() {
    let path = |n: usize| {
        let anchors: Vec<String> = (0..n).map(|i| format!("{{\"p\":[{i},0]}}")).collect();
        format!("{{\"subpaths\":[{{\"anchors\":[{}]}}]}}", anchors.join(","))
    };
    let refusal = |n: usize| serde_json::from_str::<PathData>(&path(n)).err().map(|e| e.to_string()).unwrap_or_default();
    let names = |msg: &str, limit: usize| msg.contains(&format!(" {limit} anchors")) && !msg.contains(&MAX_READ_ANCHORS.to_string());
    with_anchor_budget(4, || {
        let msg = refusal(5);
        assert!(names(&msg, 4), "{msg}");
    });
    with_anchor_budget(5, || {
        assert!(refusal(3).is_empty());
        with_anchor_budget(10, || {
            // The nested scope reads within the 2 the outer scope has left.
            let msg = refusal(3);
            assert!(names(&msg, 2), "{msg}");
        });
        let msg = refusal(1);
        assert!(names(&msg, 5), "{msg}");
    });
}

/// At an end the inner control points cannot move the point at `t`: the bend reports false
/// and writes nothing, rather than dividing by zero into non-finite handles.
#[test]
fn bends_at_an_endpoint_change_nothing_and_report_false() {
    let mut sp = SubPath::polyline(&[Point::new(0.0, 0.0), Point::new(10.0, 0.0)], false);
    let old = sp.clone();
    for t in [0.0, 1.0, f64::NAN] {
        assert!(!sp.bend_segment(0, t, kurbo::Vec2::new(0.0, 30.0)), "{t}");
        assert!(!sp.bend_segment_perpendicular(0, t, kurbo::Vec2::new(0.0, 30.0)), "{t}");
        assert_eq!(sp, old);
    }
    assert!(sp.bend_segment(0, 0.5, kurbo::Vec2::new(0.0, 30.0)));
    assert!(sp.anchors.iter().all(|a| a.h_out.is_finite() && a.h_in.is_finite()));
}

/// A closed loop drawn by one curve has only two anchors: merging its closing duplicate
/// would leave no segment, erasing the loop on import.
#[test]
fn a_closed_loop_of_one_curve_keeps_its_geometry() {
    use kurbo::Shape as _;
    let bp = kurbo::BezPath::from_svg("M 0 0 C 10 0 10 10 0 0 Z").unwrap();
    let pd = PathData::from_bezpath(&bp);
    let sp = pd.subpaths.first().unwrap();
    assert_eq!((sp.anchors.len(), sp.segment_count()), (2, 2));
    assert!((pd.to_bezpath().area().abs() - bp.area().abs()).abs() < 1e-9);
    // An explicit closing duplicate of a polygon still merges.
    let poly = kurbo::BezPath::from_svg("M 0 0 L 10 0 L 10 10 L 0 0 Z").unwrap();
    assert_eq!(PathData::from_bezpath(&poly).subpaths.first().unwrap().anchors.len(), 3);
}

/// A closed contour of zero length, such as a line drawn back to its start, is one anchor
/// with no segment, as a lone point is: a fill or a stroke without dots draws nothing for it.
#[test]
fn a_closed_contour_of_zero_length_is_one_anchor() {
    for svg in ["M 5 5 L 5 5 Z", "M 5 5 C 5 5 5 5 5 5 Z", "M 5 5 L 5 5 L 5 5 Z"] {
        let pd = PathData::from_bezpath(&kurbo::BezPath::from_svg(svg).unwrap());
        let sp = pd.subpaths.first().unwrap();
        assert_eq!((sp.anchors.len(), sp.segment_count()), (1, 0), "{svg}");
    }
    // Beside a shape, the contour is one anchor and the shape keeps its own.
    let pd = PathData::from_bezpath(&kurbo::BezPath::from_svg("M 0 0 L 10 0 L 10 10 Z M 50 50 L 50 50 Z").unwrap());
    let counts: Vec<_> = pd.subpaths.iter().map(|s| (s.anchors.len(), s.segment_count())).collect();
    assert_eq!(counts, [(3, 3), (1, 0)]);
    assert_eq!(pd.drawn_bounds(false), Some(kurbo::Rect::new(0.0, 0.0, 10.0, 10.0)));
    assert_eq!(pd.drawn_bounds(true), Some(kurbo::Rect::new(0.0, 0.0, 50.0, 50.0)));
    // A contour with any length keeps both anchors, however short.
    let short = PathData::from_bezpath(&kurbo::BezPath::from_svg("M 0 0 L 0.00000005 0 Z").unwrap());
    assert_eq!(short.subpaths.first().unwrap().anchors.len(), 2);
}

/// `link_handle` makes a corner smooth: the other handle turns onto the far side of the anchor
/// at its own length; a retracted one is pulled out to the moved handle's length only when
/// asked, and a handle placed on the anchor changes nothing else.
#[test]
fn link_handle_makes_a_corner_smooth_keeping_the_other_length() {
    let p = Point::new(10.0, 10.0);
    let mut a = Anchor { p, h_in: Point::new(10.0, 0.0), h_out: Point::new(13.0, 10.0), kind: AnchorKind::Corner };
    a.link_handle(true, Point::new(14.0, 13.0), false);
    assert_eq!(a.kind, AnchorKind::Smooth);
    assert_eq!(a.h_out, Point::new(14.0, 13.0));
    // The in handle keeps its length of 10, opposite the out handle's direction (4, 3) / 5.
    assert!(a.h_in.distance(Point::new(2.0, 4.0)) < 1e-9, "{:?}", a.h_in);

    let retracted = Anchor { p, h_in: p, h_out: Point::new(13.0, 10.0), kind: AnchorKind::Corner };
    let mut pulled = retracted;
    pulled.link_handle(true, Point::new(13.0, 14.0), true);
    assert_eq!((pulled.kind, pulled.h_in), (AnchorKind::Smooth, Point::new(7.0, 6.0)));
    let mut kept = retracted;
    kept.link_handle(true, Point::new(13.0, 14.0), false);
    assert_eq!((kept.kind, kept.h_in), (AnchorKind::Smooth, p));

    let mut on_anchor = Anchor { p, h_in: Point::new(10.0, 0.0), h_out: Point::new(13.0, 10.0), kind: AnchorKind::Corner };
    on_anchor.link_handle(false, p, true);
    assert_eq!(on_anchor, Anchor { p, h_in: p, h_out: Point::new(13.0, 10.0), kind: AnchorKind::Corner });

    // A handle so far away that its distance overflows leaves the other handle finite.
    let far = Point::new(1.7e308, 1.7e308);
    let mut overflow = retracted;
    overflow.link_handle(true, far, true);
    assert_eq!(overflow, Anchor { p, h_in: p, h_out: far, kind: AnchorKind::Corner });
    // A very long other handle turned by a very short one stays finite, at its own length.
    let mut long = Anchor { p: Point::ZERO, h_in: Point::new(1e308, 0.0), h_out: Point::ZERO, kind: AnchorKind::Corner };
    long.link_handle(true, Point::new(0.0, 1e-8), false);
    assert_eq!((long.kind, long.h_in), (AnchorKind::Smooth, Point::new(0.0, -1e308)));
    // One whose turned end would leave the finite range is left where it is.
    let edge = Point::new(-1.5e308, 0.0);
    let mut beyond = Anchor { p: edge, h_in: Point::new(1.5e308, 0.0), h_out: edge, kind: AnchorKind::Corner };
    beyond.link_handle(true, Point::new(-1.5e308 + 1e300, 0.0), false);
    assert_eq!((beyond.kind, beyond.h_in), (AnchorKind::Corner, Point::new(1.5e308, 0.0)));
}

/// `set_handle` on a smooth anchor turns a very long other handle without overflowing, and
/// leaves it where it is when its turned end would not be a finite point.
#[test]
fn set_handle_on_a_smooth_anchor_keeps_long_handles_finite() {
    let mut long = Anchor { p: Point::ZERO, h_in: Point::new(-1e308, 0.0), h_out: Point::new(1.0, 0.0), kind: AnchorKind::Smooth };
    long.set_handle(true, Point::new(0.0, 1e-8), false);
    assert_eq!(long.h_in, Point::new(0.0, -1e308));
    let edge = Point::new(-1.5e308, 0.0);
    let mut beyond = Anchor { p: edge, h_in: Point::new(-1.6e308, 0.0), h_out: Point::new(1.5e308, 0.0), kind: AnchorKind::Smooth };
    beyond.set_handle(false, Point::new(-1.5e308 + 1e300, 0.0), false);
    assert_eq!(beyond.h_out, Point::new(1.5e308, 0.0));
}

/// `has_segment` sees a segment on each side of an inner anchor, none past an open path's ends,
/// and both sides on a closed path of two anchors or more.
#[test]
fn has_segment_follows_the_open_ends() {
    let pts = [Point::ZERO, Point::new(10.0, 0.0), Point::new(10.0, 10.0)];
    let open = SubPath::polyline(&pts, false);
    assert!(!open.has_segment(0, false) && open.has_segment(0, true));
    assert!(open.has_segment(1, false) && open.has_segment(1, true));
    assert!(open.has_segment(2, false) && !open.has_segment(2, true));
    assert!(!open.has_segment(3, false));
    let closed = SubPath::polyline(&pts, true);
    assert!(closed.has_segment(0, false) && closed.has_segment(2, true));
    assert!(!SubPath::polyline(&pts[..1], true).has_segment(0, true));
}

/// A curve from (0, 0) to (300, 0) with handles to (60, -90) and (260, -40), between smooth
/// anchors whose other handles lead on to the segments beside it.
fn smooth_curve() -> SubPath {
    SubPath::new(
        vec![
            Anchor::smooth(Point::new(-100.0, 50.0), Point::new(-100.0, 0.0)),
            Anchor::smooth(Point::new(0.0, 0.0), Point::new(60.0, -90.0)),
            Anchor::smooth(Point::new(300.0, 0.0), Point::new(340.0, 40.0)),
            Anchor::corner(Point::new(400.0, 50.0)),
        ],
        false,
    )
}

fn handle_direction(anchor: Point, handle: Point) -> kurbo::Vec2 {
    (handle - anchor) / (handle - anchor).hypot()
}

/// Keeping the angles, both handles only change length, whatever the drag and wherever the
/// segment is grabbed: each keeps its direction, or is pushed through its anchor, which becomes
/// a corner. The grabbed point lands under the pointer (within the damping's small miss).
#[test]
fn bending_keeping_angles_keeps_the_handle_directions_and_lands_the_point() {
    let before = smooth_curve();
    let (u0, u1) =
        (handle_direction(before.anchors[1].p, before.anchors[1].h_out), handle_direction(before.anchors[2].p, before.anchors[2].h_in));
    for t in [0.1, 0.3, 0.5, 0.8] {
        for dv in [kurbo::Vec2::new(0.0, -30.0), kurbo::Vec2::new(25.0, 10.0), kurbo::Vec2::new(-15.0, -5.0)] {
            let mut sp = smooth_curve();
            let grabbed = sp.segment(1).eval(t);
            assert!(sp.bend_segment_keeping_angles(1, t, dv));
            let landed = sp.segment(1).eval(t).distance(grabbed + dv);
            assert!(landed < 0.05, "t {t}, {dv:?}: the grabbed point is {landed} off the pointer");
            for (anchor, handle, u) in [(sp.anchors[1], sp.anchors[1].h_out, u0), (sp.anchors[2], sp.anchors[2].h_in, u1)] {
                let direction = handle_direction(anchor.p, handle);
                assert!(direction.cross(u).abs() < 1e-9, "t {t}, {dv:?}: {anchor:?}");
                assert!(direction.dot(u) > 0.0 || anchor.kind == AnchorKind::Corner, "t {t}, {dv:?}: flipped, yet smooth: {anchor:?}");
            }
        }
    }
}

/// A handle that keeps pointing its way leaves its smooth anchor smooth, turning the handle
/// beside it as a smooth anchor does; one pushed through its anchor makes it a corner, and the
/// segment beside it stays as it was.
#[test]
fn bending_keeping_angles_makes_a_flipped_handles_anchor_a_corner() {
    let before = smooth_curve();
    let mut sp = smooth_curve();
    // Pulled down and back near the start, the start's handle (pointing up) flips; the end's
    // grows.
    assert!(sp.bend_segment_keeping_angles(1, 0.3, kurbo::Vec2::new(-47.0, 36.0)));
    let (a, b) = (sp.anchors[1], sp.anchors[2]);
    assert!((a.h_out - a.p).dot(before.anchors[1].h_out - a.p) < 0.0, "the start's handle flips: {a:?}");
    assert_eq!((a.kind, a.h_in), (AnchorKind::Corner, before.anchors[1].h_in));
    assert_eq!(b.kind, AnchorKind::Smooth, "{b:?}");
    assert!((b.h_out - b.p).cross(b.p - b.h_in).abs() < 1e-6, "the end stays smooth: {b:?}");
}

/// A straight segment has no handle angles to keep: it bends as `bend_segment` bends it.
#[test]
fn bending_a_straight_segment_keeping_angles_bends_it_evenly() {
    let line = || SubPath::polyline(&[Point::new(0.0, 0.0), Point::new(300.0, 0.0)], false);
    let (mut kept, mut bent) = (line(), line());
    assert!(kept.bend_segment_keeping_angles(0, 0.3, kurbo::Vec2::new(10.0, 60.0)));
    assert!(bent.bend_segment(0, 0.3, kurbo::Vec2::new(10.0, 60.0)));
    assert_eq!(kept.anchors, bent.anchors);
    assert!(!line().bend_segment_keeping_angles(1, 0.5, kurbo::Vec2::new(0.0, 1.0)), "no such segment");
}

/// At an end of the segment the handles cannot move the point, so a bend there, at a `t` that
/// is not a number or so near an end that the handles would not be finite, or by a drag that is
/// not finite, is refused and leaves the curve as it was.
#[test]
fn bending_keeping_angles_refuses_the_segment_ends_and_non_finite_drags() {
    let up = kurbo::Vec2::new(0.0, -30.0);
    let cases = [
        (0.0, up),
        (1.0, up),
        (f64::NAN, up),
        (f64::INFINITY, up),
        (1e-200, up),
        (0.5, kurbo::Vec2::new(f64::NAN, 0.0)),
        (0.5, kurbo::Vec2::new(0.0, f64::INFINITY)),
    ];
    for (t, dv) in cases {
        let mut sp = smooth_curve();
        assert!(!sp.bend_segment_keeping_angles(1, t, dv), "t {t}, {dv:?}");
        assert_eq!(sp.anchors, smooth_curve().anchors, "t {t}, {dv:?}");
    }
    let line = || SubPath::polyline(&[Point::new(0.0, 0.0), Point::new(300.0, 0.0)], false);
    let mut straight = line();
    for (t, dv) in [(0.5, kurbo::Vec2::new(f64::NAN, 0.0)), (1e-200, up)] {
        assert!(!straight.bend_segment_keeping_angles(0, t, dv), "a straight segment too, t {t}, {dv:?}");
        assert_eq!(straight.anchors, line().anchors, "t {t}, {dv:?}");
    }
    let mut one = SubPath::new(vec![Anchor::smooth(Point::new(0.0, 0.0), Point::new(10.0, 0.0))], false);
    assert!(!one.bend_segment_keeping_angles(0, 0.5, up), "a single anchor has no segment");
}

/// A drag by nothing leaves the curve as it was, however near an end it is grabbed.
#[test]
fn bending_keeping_angles_by_nothing_changes_nothing() {
    for t in [0.4, 1e-200] {
        let mut sp = smooth_curve();
        assert!(sp.bend_segment_keeping_angles(1, t, kurbo::Vec2::ZERO), "t {t}");
        assert_eq!(sp.anchors, smooth_curve().anchors, "t {t}");
    }
}

/// A retracted handle takes the direction to the other handle's end, as the arrow keys' bend
/// does, and grows out of its anchor along it, leaving that anchor a corner.
#[test]
fn bending_keeping_angles_grows_a_retracted_handle_toward_the_other_handle() {
    let mut sp = SubPath::polyline(&[Point::new(0.0, 0.0), Point::new(300.0, 0.0)], false);
    sp.anchors[1].h_in = Point::new(200.0, -100.0);
    let toward = handle_direction(Point::new(0.0, 0.0), Point::new(200.0, -100.0));
    assert!(sp.bend_segment_keeping_angles(0, 0.3, kurbo::Vec2::new(0.0, -40.0)));
    let a = sp.anchors[0];
    assert!(a.h_out.distance(a.p) > 1.0, "the start's handle grows: {a:?}");
    assert!(handle_direction(a.p, a.h_out).cross(toward).abs() < 1e-9, "{a:?}");
    assert_eq!(a.kind, AnchorKind::Corner);
}

/// An arch from (0, 0) to (300, 0) whose handles, 100 long, point up, the end's turned by
/// `degrees` toward the start.
fn arch(degrees: f64) -> SubPath {
    let mut sp = SubPath::polyline(&[Point::new(0.0, 0.0), Point::new(300.0, 0.0)], false);
    let (sin, cos) = degrees.to_radians().sin_cos();
    sp.anchors[0].h_out = Point::new(0.0, -100.0);
    sp.anchors[1].h_in = Point::new(300.0 - 100.0 * sin, -100.0 * cos);
    sp
}

/// How far each handle's end moved from `before` to `after`, in points.
fn handle_moves(before: &SubPath, after: &SubPath) -> [f64; 2] {
    let (b, a) = (before.segment(0), after.segment(0));
    [a.p1.distance(b.p1), a.p2.distance(b.p2)]
}

/// An arch whose handles both point straight up can only move its point up or down: it gets
/// there (within the damping's small miss), and a sideways drag leaves the handles upright and
/// of bounded length.
#[test]
fn bending_an_arch_with_parallel_handles_lands_as_close_as_it_can() {
    for (t, dv) in [(0.5, kurbo::Vec2::new(0.0, -40.0)), (0.2, kurbo::Vec2::new(30.0, 20.0))] {
        let mut sp = arch(0.0);
        let grabbed = sp.segment(0).eval(t);
        assert!(sp.bend_segment_keeping_angles(0, t, dv));
        let (a, b) = (sp.anchors[0], sp.anchors[1]);
        assert!(a.h_out.x == a.p.x && b.h_in.x == b.p.x, "t {t}: the handles stay upright, {a:?} {b:?}");
        let landed = sp.segment(0).eval(t);
        assert!((landed.y - (grabbed + dv).y).abs() < 0.05, "t {t}: the point lands at the pointer's height, {landed:?}");
        let moves = handle_moves(&arch(0.0), &sp);
        assert!(moves.iter().all(|m| *m < 10.0 * dv.hypot()), "t {t}: {moves:?}");
    }
}

#[test]
fn bending_keeping_angles_moves_very_long_finite_handles() {
    let mut sp = SubPath::polyline(&[Point::ZERO, Point::new(300.0, 0.0)], false);
    sp.anchors[0].h_out = Point::new(0.0, 1e200);
    sp.anchors[1].h_in = Point::new(300.0, 1e200);
    let original = sp.clone();
    let before = sp.segment(0).eval(0.5);
    let dv = kurbo::Vec2::new(0.0, -1e190);
    assert!(sp.bend_segment_keeping_angles(0, 0.5, dv));
    let moved = sp.segment(0).eval(0.5) - before;
    assert!(moved.y / dv.y > 0.99 && moved.y / dv.y < 1.01, "the grabbed point follows the finite drag: {moved:?}");
    assert_eq!(sp.anchors[0].h_out.x, original.anchors[0].h_out.x);
    assert_eq!(sp.anchors[1].h_in.x, original.anchors[1].h_in.x);
    assert!(sp.anchors[0].h_out.y.is_finite() && sp.anchors[1].h_in.y.is_finite());
    assert!(sp.bend_segment_keeping_angles(0, 0.5, -dv));
    let restored = sp.segment(0).eval(0.5) - before;
    assert!(restored.y.abs() < dv.y.abs() * 1e-5, "the following opposite drag restores the curve: {restored:?}");
    let (out, input) = original.nudged_handles(0, dv).unwrap();
    assert!(out.y < original.anchors[0].h_out.y && input.y < original.anchors[1].h_in.y);
    assert!(out.y.is_finite() && input.y.is_finite());
}

/// Handles 0.1° from parallel can barely move the point sideways: a sideways drag changes
/// their lengths by less than ten times the drag instead of shooting them off.
#[test]
fn a_sideways_drag_on_nearly_parallel_handles_keeps_them_bounded() {
    let dv = kurbo::Vec2::new(30.0, 0.0);
    for t in [0.2, 0.5, 0.8] {
        let mut sp = arch(0.1);
        assert!(sp.bend_segment_keeping_angles(0, t, dv));
        let moves = handle_moves(&arch(0.1), &sp);
        assert!(moves.iter().all(|m| *m < 10.0 * dv.hypot()), "t {t}: {moves:?}");
    }
}
