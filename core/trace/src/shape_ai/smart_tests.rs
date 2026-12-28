//! Integration tests for gated smart shape recognition.

use std::f64::consts::TAU;

use geom::{Point, Rect, SubPath, shapes as gshapes};

use crate::shape_ai::mlp::model_available;
use crate::{Mode, Raster, TraceParams, TracedShape, shapes, trace};

fn make_wobbly_circle(cx: f64, cy: f64, r: f64, amp: f64, lobes: f64, n: usize) -> SubPath {
    let pts: Vec<Point> = (0..n)
        .map(|i| {
            let a = i as f64 / n as f64 * TAU;
            let rr = r + amp * (lobes * a).sin();
            Point::new(cx + rr * a.cos(), cy + rr * a.sin())
        })
        .collect();
    SubPath::polyline(&pts, true)
}

fn make_egg(cx: f64, cy: f64, rx: f64, ry: f64, bulge: f64, n: usize) -> SubPath {
    let pts: Vec<Point> = (0..n)
        .map(|i| {
            let a = i as f64 / n as f64 * TAU;
            let sy = a.sin();
            Point::new(cx + rx * (1.0 + bulge * sy) * a.cos(), cy + ry * sy)
        })
        .collect();
    SubPath::polyline(&pts, true)
}

fn render_disc_96() -> Raster {
    let (w, h) = (96u32, 96u32);
    let (cx, cy, r) = (48.0, 48.0, 32.0);
    Raster::from_fn(w, h, |x, y| {
        let d = (x as f64 + 0.5 - cx).hypot(y as f64 + 0.5 - cy);
        let cov = (r + 0.5 - d).clamp(0.0, 1.0);
        let lerp = |a: f64, b: f64| (a * (1.0 - cov) + b * cov).round() as u8;
        [lerp(245.0, 30.0), lerp(245.0, 90.0), lerp(245.0, 200.0), 255]
    })
}

fn render_egg_96() -> Raster {
    let (w, h) = (96u32, 96u32);
    let (cx, cy, rx, ry, bulge) = (48.0, 48.0, 26.0, 34.0, 0.12);
    Raster::from_fn(w, h, |x, y| {
        let dx = x as f64 + 0.5 - cx;
        let dy = y as f64 + 0.5 - cy;
        let sy = (dy / ry).clamp(-1.0, 1.0);
        let eff_rx = rx * (1.0 + bulge * sy);
        let e = (dx / eff_rx).hypot(dy / ry);
        let cov = ((1.0 - e) * rx + 0.5).clamp(0.0, 1.0);
        let lerp = |a: f64, b: f64| (a * (1.0 - cov) + b * cov).round() as u8;
        [lerp(245.0, 210.0), lerp(245.0, 70.0), lerp(245.0, 40.0), 255]
    })
}

#[test]
fn smart_off_matches_strict_exactly() {
    let circle = gshapes::ellipse(Rect::from_center_size(Point::new(50.0, 50.0), (60.0, 60.0))).subpaths[0].clone();
    let wobbly = make_wobbly_circle(80.0, 80.0, 60.0, 1.2, 9.0, 128);
    let egg = make_egg(80.0, 80.0, 40.0, 55.0, 0.12, 128);

    let params = TraceParams {
        shapes: true,
        smart_shapes: false,
        rapikan: 0.0,
        ..TraceParams::default()
    };

    for sp in [&circle, &wobbly, &egg] {
        for hard in [false, true] {
            assert_eq!(
                shapes::recognise_smart(sp, hard, &params),
                shapes::recognise_with_rapikan(sp, hard, params.rapikan)
            );
        }
    }
}

#[test]
fn without_model_smart_on_falls_back_to_strict() {
    if model_available() {
        eprintln!("skipping no-model fallback test: shape_mlp.bin is embedded");
        return;
    }
    let wobbly = make_wobbly_circle(80.0, 80.0, 60.0, 0.9, 7.0, 128);
    let params = TraceParams {
        shapes: true,
        smart_shapes: true,
        rapikan: 0.0,
        ..TraceParams::default()
    };
    assert_eq!(
        shapes::recognise_smart(&wobbly, false, &params),
        shapes::recognise_with_rapikan(&wobbly, false, params.rapikan)
    );
}

#[test]
fn degraded_circle_and_egg_with_model() {
    if !model_available() {
        eprintln!("skipping degraded_circle_and_egg_with_model: shape_mlp.bin not present");
        return;
    }
    let disc = crate::tests::through_jpeg(&render_disc_96(), 35);
    let params = TraceParams {
        mode: Mode::Color,
        colors: 2,
        shapes: true,
        smart_shapes: true,
        noise: 10,
        ..TraceParams::default()
    };
    let res = trace(&disc, &params);
    let has_ellipse = res.paths.iter().any(|p| matches!(p.shape, Some(TracedShape::Ellipse { .. })));
    assert!(has_ellipse, "degraded 96px JPEG q35 disc should be recognised as Ellipse with smart_shapes");

    let egg = render_egg_96();
    let res_egg = trace(&egg, &params);
    let egg_as_ellipse = res_egg.paths.iter().any(|p| matches!(p.shape, Some(TracedShape::Ellipse { .. })));
    assert!(!egg_as_ellipse, "12% bulge egg hard negative must not be recognised as Ellipse");
}
