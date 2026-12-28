//! Unit tests for `TraceParams::rapikan` (0..=100), whole-shape recognition across both
//! `Color` and `Logo` pipelines, corner preservation, and large-tooth protection.

use geom::{ParamCurve, Point, Rect, SubPath, shapes as gshapes};

use crate::logo::{Stats, Style, fit_outline};
use crate::{Mode, Raster, TraceParams, TracedShape, shapes, trace};

fn make_wobbly_circle_subpath(cx: f64, cy: f64, r: f64, amp: f64, lobes: f64, n: usize) -> SubPath {
    let pts: Vec<Point> = (0..n)
        .map(|i| {
            let a = i as f64 / n as f64 * std::f64::consts::TAU;
            let rr = r + amp * (lobes * a).sin();
            Point::new(cx + rr * a.cos(), cy + rr * a.sin())
        })
        .collect();
    SubPath::polyline(&pts, true)
}

fn make_yellow_disc_on_red(w: u32, h: u32, r: f64, wobble_amp: f64) -> Raster {
    let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
    Raster::from_fn(w, h, |x, y| {
        let dx = x as f64 + 0.5 - cx;
        let dy = y as f64 + 0.5 - cy;
        let ang = dy.atan2(dx);
        let eff_r = r + wobble_amp * (9.0 * ang).sin();
        let d = dx.hypot(dy);
        let cov = (eff_r + 0.5 - d).clamp(0.0, 1.0);
        if cov <= 0.0 {
            [220, 40, 40, 255]
        } else if cov >= 1.0 {
            [250, 212, 48, 255]
        } else {
            let lerp = |a: f64, b: f64| (a * (1.0 - cov) + b * cov).round() as u8;
            [lerp(220.0, 250.0), lerp(40.0, 212.0), lerp(40.0, 48.0), 255]
        }
    })
}

fn check_radial_uniformity(sp: &SubPath, cx: f64, cy: f64, expected_r: f64, max_err: f64) {
    let segs = sp.segment_count();
    assert!(segs > 0);
    let mut worst = 0.0f64;
    let mut checked = 0usize;
    for i in 0..segs {
        let seg = sp.segment(i);
        for k in 0..18 {
            let t = k as f64 / 18.0;
            let p = seg.eval(t);
            let err = (p.distance(Point::new(cx, cy)) - expected_r).abs();
            worst = worst.max(err);
            checked += 1;
        }
    }
    assert!(checked >= 72);
    assert!(worst <= max_err, "max radial error {worst:.3} px > {max_err:.3} px across {checked} points");
}

#[test]
fn wobbly_circle_r140_becomes_true_circle_with_rapikan_100() {
    let sp = make_wobbly_circle_subpath(160.0, 180.0, 140.0, 2.0, 11.0, 360);
    // At rapikan=0 (legacy 0.2% = 0.56 px), a 2 px wobble must NOT be recognised as a circle.
    assert_eq!(shapes::recognise_with_rapikan(&sp, false, 0.0), None);
    // At rapikan=100 (1.0% = 2.8 px), it becomes an exact circle with uniform radius.
    let recognised = shapes::recognise_with_rapikan(&sp, false, 100.0).expect("should recognise circle");
    match recognised {
        TracedShape::Ellipse { center, rx, ry, rotation } => {
            assert!((rx - ry).abs() < 1e-9, "must be a circle: rx={rx}, ry={ry}");
            assert_eq!(rotation, 0.0);
            assert!(center.distance(Point::new(160.0, 180.0)) < 0.6);
            assert!((rx - 140.0).abs() < 0.6, "rx={rx}");
            let out_sp = recognised.path().subpaths.into_iter().next().unwrap();
            assert_eq!(out_sp.segment_count(), 4);
            check_radial_uniformity(&out_sp, center.x, center.y, rx, 0.15);
        }
        other => panic!("expected circle, got {other:?}"),
    }
}

#[test]
fn color_and_logo_paths_both_recognise_circle_when_shapes_enabled() {
    let raster = make_yellow_disc_on_red(317, 365, 118.0, 1.4);
    // Color mode (Overlapping)
    let color_params = TraceParams {
        mode: Mode::Color,
        colors: 2,
        method: crate::Method::Overlapping,
        shapes: true,
        rapikan: 100.0,
        ..TraceParams::default()
    };
    let color_res = trace(&raster, &color_params);
    let yellow_color = color_res
        .paths
        .iter()
        .find(|p| p.color[1] > 180)
        .expect("yellow disc in Color path");
    assert!(
        matches!(yellow_color.shape, Some(TracedShape::Ellipse { rx, ry, .. }) if (rx - ry).abs() < 1e-6),
        "Color path should recognise circle, got shape={:?}, segs={}",
        yellow_color.shape,
        yellow_color.path.subpaths[0].segment_count()
    );
    check_radial_uniformity(&yellow_color.path.subpaths[0], 158.5, 182.5, 118.0, 1.2);

    // Logo mode (previously never called shapes::recognise!)
    let logo_params = TraceParams {
        mode: Mode::Logo,
        colors: 4,
        shapes: true,
        rapikan: 100.0,
        ..TraceParams::default()
    };
    let logo_res = trace(&raster, &logo_params);
    let yellow_logo = logo_res
        .paths
        .iter()
        .find(|p| p.color[1] > 180)
        .expect("yellow disc in Logo path");
    assert!(
        matches!(yellow_logo.shape, Some(TracedShape::Ellipse { rx, ry, .. }) if (rx - ry).abs() < 1e-6),
        "Logo path should recognise circle, got shape={:?}, segs={}",
        yellow_logo.shape,
        yellow_logo.path.subpaths[0].segment_count()
    );
    check_radial_uniformity(&yellow_logo.path.subpaths[0], 158.5, 182.5, 118.0, 1.2);
}

#[test]
fn jagged_1px_line_becomes_straight_and_square_stays_90_deg() {
    // Closed rectangle whose long horizontal edges have alternating 1 px jags.
    let mut pts = Vec::new();
    for i in 0..=80 {
        let x = 20.0 + i as f64 * 1.5;
        let y = if i == 0 || i == 80 { 20.0 } else { 20.0 + if i % 2 == 0 { 0.9 } else { -0.9 } };
        pts.push(Point::new(x, y));
    }
    for i in 1..=40 {
        pts.push(Point::new(140.0, 20.0 + i as f64 * 1.5));
    }
    for i in 1..=80 {
        let x = 140.0 - i as f64 * 1.5;
        let y = if i == 80 { 80.0 } else { 80.0 + if i % 2 == 0 { 0.9 } else { -0.9 } };
        pts.push(Point::new(x, y));
    }
    for i in 1..40 {
        pts.push(Point::new(20.0, 80.0 - i as f64 * 1.5));
    }
    let style = Style {
        step: 0.25,
        tol: 0.35,
        line_tol: 0.35,
        corner_deg: 60.0,
        snap: true,
        arcs: true,
        rapikan: 100.0,
        ..Style::default()
    };
    let mut stats = Stats::default();
    let segs = fit_outline(&pts, &style, &mut stats).expect("fit jagged rect");
    assert_eq!(segs.len(), 4, "1px jagged rectangle must straighten to 4 exact lines, got {} (stats={stats:?})", segs.len());
    // Check all 4 corners remain crisp 90° angles.
    for i in 0..4 {
        let a = segs[i];
        let b = segs[(i + 1) % 4];
        let va = a[3] - a[0];
        let vb = b[3] - b[0];
        let deg = va.cross(vb).atan2(va.dot(vb)).abs().to_degrees();
        assert!((deg - 90.0).abs() < 2.0, "corner {i} angle {deg:.2}° drifted from 90°");
    }
}

#[test]
fn egg_octagon_rounded_rect_and_large_teeth_are_preserved() {
    // 1. Egg (asymmetric) must NOT be coerced into an ellipse/circle even at rapikan=100.
    let mut egg = gshapes::ellipse(Rect::new(20.0, 20.0, 180.0, 140.0));
    egg.subpaths[0].anchors[2].p.x += 12.0;
    assert_eq!(shapes::recognise_with_rapikan(&egg.subpaths[0], false, 100.0), None);

    // 2. Octagon must remain an 8-sided polygon, NOT a circle.
    let oct = gshapes::polygon(Point::new(100.0, 100.0), 80.0, 8, 0.0);
    match shapes::recognise_with_rapikan(&oct.subpaths[0], false, 100.0) {
        Some(TracedShape::Polygon { sides: 8, .. }) => {}
        other => panic!("octagon must stay Polygon(8), got {other:?}"),
    }

    // 3. Rounded rectangle must keep its rounded corners (radius > 0), NOT become sharp 90°.
    let rrect = gshapes::rounded_rectangle(Rect::new(20.0, 20.0, 180.0, 120.0), 18.0);
    match shapes::recognise_with_rapikan(&rrect.subpaths[0], false, 100.0) {
        Some(TracedShape::Rectangle { radius, .. }) => {
            assert!((radius - 18.0).abs() < 1.5, "rounded corner radius drifted: {radius}");
        }
        other => panic!("rounded rect must preserve corner radius, got {other:?}"),
    }

    // 4. Large teeth (grass/hair/hatching, amplitude 8 px >> 2 px) must NOT be flattened to a straight line.
    let mut grass = vec![Point::new(0.0, 40.0)];
    for i in 1..10 {
        let x = i as f64 * 12.0;
        let y = if i % 2 == 1 { 20.0 } else { 40.0 }; // 20 px tall teeth!
        grass.push(Point::new(x, y));
    }
    grass.push(Point::new(120.0, 40.0));
    grass.push(Point::new(120.0, 70.0));
    grass.push(Point::new(0.0, 70.0));
    let style = Style {
        step: 0.5,
        tol: 0.35,
        corner_deg: 60.0,
        snap: true,
        arcs: true,
        rapikan: 100.0,
        ..Style::default()
    };
    let segs = fit_outline(&grass, &style, &mut Stats::default()).expect("fit grass");
    let min_y = segs
        .iter()
        .flat_map(|c| [c[0].y, c[3].y])
        .fold(f64::INFINITY, f64::min);
    assert!(min_y <= 22.0, "large grass teeth were flattened (min_y={min_y:.2})");
    assert!(segs.len() >= 10, "large teeth segments collapsed ({})", segs.len());
}
