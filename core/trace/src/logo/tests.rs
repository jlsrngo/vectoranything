//! End-to-end tests: synthetic logos made in code, with known geometry, traced and measured.

use crate::{Method, Mode, Raster, TraceError, TraceParams, TraceResult, trace_within};
use geom::Point;
use kurbo::{ParamCurve, Shape};

/// A soft, anti-aliased render of `shade` (`Some(colour)` where the shape is), supersampled `ss × ss`
/// and blurred by `blur` pixels, on a transparent background.
fn render(w: u32, h: u32, blur: f64, shade: impl Fn(f64, f64) -> Option<[u8; 3]>) -> Raster {
    let ss = 8usize;
    let (wu, hu) = (w as usize, h as usize);
    let mut px = vec![[0.0f64; 4]; wu * hu];
    for y in 0..hu {
        for x in 0..wu {
            let mut acc = [0.0f64; 4];
            for sy in 0..ss {
                for sx in 0..ss {
                    let (fx, fy) = (x as f64 + (sx as f64 + 0.5) / ss as f64, y as f64 + (sy as f64 + 0.5) / ss as f64);
                    if let Some(c) = shade(fx, fy) {
                        acc[0] += f64::from(c[0]) / 255.0;
                        acc[1] += f64::from(c[1]) / 255.0;
                        acc[2] += f64::from(c[2]) / 255.0;
                        acc[3] += 1.0;
                    }
                }
            }
            let n = (ss * ss) as f64;
            px[y * wu + x] = [acc[0] / n, acc[1] / n, acc[2] / n, acc[3] / n];
        }
    }
    if blur > 0.0 {
        let r = (3.0 * blur).ceil() as i64;
        let k: Vec<f64> = (-r..=r).map(|i| (-0.5 * (i as f64 / blur).powi(2)).exp()).collect();
        let sum: f64 = k.iter().sum();
        let k: Vec<f64> = k.iter().map(|v| v / sum).collect();
        for horizontal in [true, false] {
            let src = px.clone();
            for y in 0..hu as i64 {
                for x in 0..wu as i64 {
                    let mut acc = [0.0f64; 4];
                    for (j, kv) in k.iter().enumerate() {
                        let d = j as i64 - r;
                        let (xx, yy) = if horizontal { ((x + d).clamp(0, wu as i64 - 1), y) } else { (x, (y + d).clamp(0, hu as i64 - 1)) };
                        let p = src[(yy as usize) * wu + xx as usize];
                        for c in 0..4 {
                            acc[c] += kv * p[c];
                        }
                    }
                    px[(y as usize) * wu + x as usize] = acc;
                }
            }
        }
    }
    let mut rgba = Vec::with_capacity(wu * hu * 4);
    for p in px {
        let a = p[3];
        let un = |v: f64| if a > 1e-9 { ((v / a) * 255.0).round().clamp(0.0, 255.0) as u8 } else { 0 };
        rgba.extend_from_slice(&[un(p[0]), un(p[1]), un(p[2]), (a * 255.0).round().clamp(0.0, 255.0) as u8]);
    }
    Raster::new(w, h, rgba).unwrap()
}

const RED: [u8; 3] = [210, 40, 50];
const BLUE: [u8; 3] = [40, 80, 200];
const LIGHT: [u8; 3] = [240, 240, 220];
const SKY: [u8; 3] = [40, 120, 240];
const WHITE: [u8; 3] = [255, 255, 255];

fn logo_params() -> TraceParams {
    TraceParams {
        mode: Mode::Logo,
        colors: 6,
        paths: 60.0,
        corners: 50.0,
        noise: 6,
        snap_curves_to_lines: true,
        method: Method::Abutting,
        ..TraceParams::default()
    }
}

fn trace(img: &Raster, p: &TraceParams) -> TraceResult {
    trace_within(img, p, 100_000).expect("trace")
}

fn samples(res: &TraceResult) -> Vec<Point> {
    let mut out = Vec::new();
    for p in &res.paths {
        for seg in p.path.to_bezpath().segments() {
            out.extend((0..=40).map(|i| seg.eval(f64::from(i) / 40.0)));
        }
    }
    out
}

fn covered(res: &TraceResult, p: Point) -> bool {
    res.paths.iter().any(|t| t.path.to_bezpath().winding(p) != 0)
}

fn near(a: [u8; 3], b: [u8; 3], tol: i32) -> bool {
    (0..3).all(|i| (i32::from(a[i]) - i32::from(b[i])).abs() <= tol)
}

#[test]
fn a_blurred_disc_becomes_a_true_circle_within_a_tenth_of_a_pixel() {
    let (cx, cy, r) = (31.7, 32.4, 19.3);
    let img = render(64, 64, 0.7, |x, y| ((x - cx).hypot(y - cy) <= r).then_some(RED));
    let res = trace(&img, &logo_params());
    assert_eq!(res.paths.len(), 1, "{} paths", res.paths.len());
    assert!(near(res.paths[0].color, RED, 3), "colour {:?}", res.paths[0].color);
    let errs: Vec<f64> = samples(&res).iter().map(|p| (p.distance(Point::new(cx, cy)) - r).abs()).collect();
    let mean = errs.iter().sum::<f64>() / errs.len() as f64;
    let max = errs.iter().copied().fold(0.0, f64::max);
    assert!(mean < 0.06 && max < 0.15, "mean {mean:.3} max {max:.3}");
    assert!(res.anchor_count() <= 6, "{} anchors for a circle", res.anchor_count());
}

#[test]
fn a_blurred_rectangle_keeps_square_corners_and_four_anchors() {
    let (x0, x1, y0, y1) = (10.4, 77.9, 8.7, 38.2);
    let img = render(90, 48, 0.8, |x, y| ((x0..=x1).contains(&x) && (y0..=y1).contains(&y)).then_some(BLUE));
    let res = trace(&img, &logo_params());
    assert_eq!(res.paths.len(), 1);
    assert_eq!(res.anchor_count(), 4, "a rectangle is four corners");
    let b = res.paths[0].path.bounds().expect("bounds");
    for (got, want, what) in [(b.x0, x0, "left"), (b.x1, x1, "right"), (b.y0, y0, "top"), (b.y1, y1, "bottom")] {
        // Sub-pixel: within 0.15 px of the true edge, from a blurred 90 px image.
        assert!((got - want).abs() < 0.15, "{what} edge {got:.3} vs {want}");
    }
}

#[test]
fn touching_colours_leave_no_gap_between_them() {
    let edge = 40.35;
    let img = render(80, 50, 0.7, |x, y| {
        if !(10.2..=40.6).contains(&y) {
            None
        } else if (10.3..=edge).contains(&x) {
            Some(RED)
        } else if (edge..=70.6).contains(&x) {
            Some(BLUE)
        } else {
            None
        }
    });
    let res = trace(&img, &logo_params());
    assert_eq!(res.paths.len(), 2);
    assert!(!near(res.paths[0].color, res.paths[1].color, 20));
    for i in 0..200 {
        let y = 12.0 + 27.0 * f64::from(i) / 199.0;
        for dx in [-0.03, 0.0, 0.03] {
            assert!(covered(&res, Point::new(edge + dx, y)), "gap at ({}, {y})", edge + dx);
        }
    }
}

#[test]
fn letters_knocked_out_of_a_badge_become_white_or_holes() {
    let ring = |x: f64, y: f64| {
        let d = (x - 32.0).hypot(y - 32.0);
        (12.0..=25.0).contains(&d).then_some(BLUE)
    };
    let img = render(64, 64, 0.7, ring);
    // Default: the knockout is painted white, on top of the badge.
    let res = trace(&img, &logo_params());
    assert_eq!(res.paths.len(), 2, "badge + white knockout");
    assert!(res.paths.iter().any(|p| p.color == [255, 255, 255]));
    assert!(covered(&res, Point::new(32.0, 32.0)));
    // Ignore white: the knockout is a real hole in the badge.
    let res = trace(&img, &TraceParams { ignore_white: true, ..logo_params() });
    assert_eq!(res.paths.len(), 1);
    assert_eq!(res.paths[0].path.subpaths.len(), 2, "outer outline and a hole");
    assert!(!covered(&res, Point::new(32.0, 32.0)), "the hole must be empty");
    assert!(covered(&res, Point::new(32.0, 32.0 + 18.0)), "the ring itself is filled");
}

#[test]
fn a_gradient_is_refused_not_posterised() {
    let img = Raster::from_fn(64, 32, |x, y| [(x * 4) as u8, 255 - (x * 4) as u8, (y * 6) as u8, 255]);
    match trace_within(&img, &logo_params(), 100_000) {
        Err(TraceError::NotFlat { fraction }) => assert!(fraction < 0.93),
        other => panic!("expected NotFlat, got {other:?}"),
    }
    let msg = TraceError::NotFlat { fraction: 0.69 }.to_string();
    assert!(msg.contains("69%") && msg.contains("Color mode"), "{msg}");
}

#[test]
fn a_white_background_logo_drops_the_white_when_asked() {
    let img = Raster::from_fn(80, 60, |x, y| {
        let d = (x as f64 + 0.5 - 40.0).hypot(y as f64 + 0.5 - 30.0);
        if (10.0..=24.0).contains(&d) { [20, 20, 20, 255] } else { [255, 255, 255, 255] }
    });
    let kept = trace(&img, &logo_params());
    assert!(kept.paths.iter().any(|p| p.color == [255, 255, 255]), "white background kept by default");
    let dropped = trace(&img, &TraceParams { ignore_white: true, ..logo_params() });
    assert!(dropped.paths.iter().all(|p| p.color != [255, 255, 255]));
    assert!(!dropped.paths.is_empty());
}

#[test]
fn the_named_palette_is_used_exactly_and_a_bad_one_is_an_error() {
    let img = render(64, 64, 0.7, |x, y| ((x - 32.0).hypot(y - 32.0) <= 20.0).then_some(RED));
    let named = TraceParams { logo_colors: vec!["#d22832".into()], ..logo_params() };
    let res = trace(&img, &named);
    assert_eq!(res.paths[0].color, [0xd2, 0x28, 0x32]);
    let bad = TraceParams { logo_colors: vec!["red".into()], ..logo_params() };
    assert!(matches!(trace_within(&img, &bad, 1000), Err(TraceError::BadPalette(s)) if s == "red"));
}

/// The color of the topmost path at `p` (paths are listed bottom first).
fn top_color(res: &TraceResult, p: Point) -> Option<[u8; 3]> {
    res.paths.iter().rev().find(|t| t.path.to_bezpath().winding(p) != 0).map(|t| t.color)
}

#[test]
fn logo_white_off_traces_only_the_named_colors() {
    // A light disc in a black ring, a blue square on it, and two white spots.
    let img = render(120, 120, 0.7, |x, y| {
        let d = (x - 60.0).hypot(y - 60.0);
        if (x - 32.0).hypot(y - 40.0) <= 6.0 || (x - 78.0).hypot(y - 86.0) <= 6.0 {
            Some(WHITE)
        } else if (45.0..=75.0).contains(&x) && (45.0..=75.0).contains(&y) {
            Some(SKY)
        } else if d <= 46.0 {
            Some(LIGHT)
        } else if d <= 50.0 {
            Some([0, 0, 0])
        } else {
            None
        }
    });
    let named = TraceParams { logo_colors: vec!["#000000".into(), "#F0F0DC".into(), "#2878F0".into()], ..logo_params() };
    // By default white is a fourth color.
    let res = trace(&img, &named);
    assert_eq!(res.palette.len(), 4, "{:?}", res.palette);
    assert_eq!(top_color(&res, Point::new(32.0, 40.0)), Some(WHITE));
    // Without it, the three named colors only: the white spots take the light color.
    let res = trace(&img, &TraceParams { logo_white: false, ..named.clone() });
    assert_eq!(res.palette.len(), 3, "{:?}", res.palette);
    assert!(!res.palette.contains(&WHITE));
    for p in [Point::new(32.0, 40.0), Point::new(78.0, 86.0), Point::new(20.0, 60.0)] {
        assert_eq!(top_color(&res, p), Some(LIGHT), "at {p:?}");
    }
    assert_eq!(top_color(&res, Point::new(60.0, 60.0)), Some(SKY));
    assert_eq!(top_color(&res, Point::new(60.0, 12.0)), Some([0, 0, 0]));
    assert!(!covered(&res, Point::new(5.0, 5.0)));
    // Ignore White still leaves the white spots out.
    let res = trace(&img, &TraceParams { logo_white: false, ignore_white: true, ..named.clone() });
    for p in [Point::new(32.0, 40.0), Point::new(78.0, 86.0)] {
        assert!(!covered(&res, p), "at {p:?}");
    }
    assert_eq!(top_color(&res, Point::new(20.0, 60.0)), Some(LIGHT));
}

#[test]
fn logo_white_off_keeps_a_named_white_and_knockouts_as_holes() {
    let disc = render(64, 64, 0.7, |x, y| ((x - 32.0).hypot(y - 32.0) <= 20.0).then_some(WHITE));
    let only_white = TraceParams { logo_colors: vec!["#ffffff".into()], logo_white: false, ..logo_params() };
    let res = trace(&disc, &only_white);
    assert_eq!(res.paths.len(), 1);
    assert_eq!(res.paths[0].color, WHITE);
    // An enclosed transparent area stays a hole: there is no white to paint it with.
    let ring = render(64, 64, 0.7, |x, y| (12.0..=25.0).contains(&(x - 32.0).hypot(y - 32.0)).then_some(BLUE));
    let res = trace(&ring, &TraceParams { logo_colors: vec!["#2850c8".into()], logo_white: false, ..logo_params() });
    assert_eq!(res.paths.len(), 1);
    assert_eq!(res.paths[0].path.subpaths.len(), 2, "outer outline and a hole");
    assert!(!covered(&res, Point::new(32.0, 32.0)), "the hole must be empty");
    assert!(covered(&res, Point::new(32.0, 32.0 + 18.0)), "the ring itself is filled");
}

#[test]
fn logo_white_off_gives_each_white_the_nearest_named_color() {
    // Red and blue are equally far from white: the white disc takes the first one named.
    let disc = render(64, 64, 0.7, |x, y| ((x - 32.0).hypot(y - 32.0) <= 20.0).then_some(WHITE));
    let params = TraceParams { logo_colors: vec!["#ff0000".into(), "#0000ff".into()], logo_white: false, ..logo_params() };
    let res = trace(&disc, &params);
    assert_eq!(top_color(&res, Point::new(32.0, 32.0)), Some([255, 0, 0]));
    assert!(!covered(&res, Point::new(5.0, 5.0)));
    // Each white takes the named color nearest it, so two named whites both stay.
    const OFF: [u8; 3] = [245, 245, 245];
    let two = render(96, 64, 0.7, |x, y| {
        if (x - 24.0).hypot(y - 32.0) <= 16.0 {
            Some(OFF)
        } else if (x - 72.0).hypot(y - 32.0) <= 16.0 {
            Some(WHITE)
        } else {
            None
        }
    });
    let params = TraceParams { logo_colors: vec!["#f5f5f5".into(), "#ffffff".into()], logo_white: false, ..logo_params() };
    let res = trace(&two, &params);
    assert_eq!(top_color(&res, Point::new(24.0, 32.0)), Some(OFF));
    assert_eq!(top_color(&res, Point::new(72.0, 32.0)), Some(WHITE));
    // A white square on blue keeps its edges where they are when it turns red.
    let square = render(100, 100, 0.7, |x, y| Some(if (30.0..70.0).contains(&x) && (30.0..70.0).contains(&y) { WHITE } else { [0, 0, 255] }));
    let res = trace(&square, &TraceParams { logo_colors: vec!["#ff0000".into(), "#0000ff".into()], logo_white: false, ..logo_params() });
    for (inside, outside) in [(30.3, 29.7), (69.7, 70.3)] {
        assert_eq!(top_color(&res, Point::new(inside, 50.0)), Some([255, 0, 0]), "at x {inside}");
        assert_eq!(top_color(&res, Point::new(outside, 50.0)), Some([0, 0, 255]), "at x {outside}");
    }
}

#[test]
fn a_large_image_is_traced_at_reduced_size_and_scaled_back() {
    let (cx, cy, r) = (1200.0, 600.0, 400.0);
    let img = Raster::from_fn(2400, 1200, |x, y| {
        if (f64::from(x) + 0.5 - cx).hypot(f64::from(y) + 0.5 - cy) <= r { [RED[0], RED[1], RED[2], 255] } else { [0, 0, 0, 0] }
    });
    let res = trace(&img, &logo_params());
    assert_eq!(res.paths.len(), 1);
    let b = res.paths[0].path.bounds().expect("bounds");
    for (got, want) in [(b.x0, cx - r), (b.x1, cx + r), (b.y0, cy - r), (b.y1, cy + r)] {
        assert!((got - want).abs() < 2.0, "{got} vs {want}");
    }
}

/// A light square inset 50 px with slanted 2 px black lines across it, on a transparent background.
fn lined_square(n: u32) -> Raster {
    Raster::from_fn(n, n, |x, y| {
        if !(50..n - 50).contains(&x) || !(50..n - 50).contains(&y) {
            [0, 0, 0, 0]
        } else if (i64::from(x) - i64::from(y) / 8).rem_euclid(40) < 2 {
            [0, 0, 0, 255]
        } else {
            [240, 240, 220, 255]
        }
    })
}

#[test]
fn a_trace_averaged_down_says_the_size_it_worked_at() {
    let named = TraceParams { logo_colors: vec!["#000000".into(), "#F0F0DC".into()], ..logo_params() };
    // 1025 px is over the working size: averaged down by 2, to 513 px.
    let res = trace(&lined_square(1025), &named);
    assert!(!res.paths.is_empty());
    assert_eq!(res.worked_at, Some((513, 513)));
    let res = trace(&lined_square(1024), &named);
    assert!(!res.paths.is_empty());
    assert_eq!(res.worked_at, None);
}

#[test]
fn named_colors_a_few_levels_off_trace_an_image_up_to_1024_px_at_full_size() {
    // A light disc in a dark ring with a blue square on it, hard edges, 800 px square, and a dark
    // 2 px dot on the disc at odd pixels: averaged down by 2, the dot would be a quarter of each of
    // four pixels and leave no shape.
    let img = Raster::from_fn(800, 800, |x, y| {
        let (fx, fy) = (f64::from(x) / 5.0, f64::from(y) / 5.0);
        let d = (fx - 80.0).hypot(fy - 80.0);
        if (401..=402).contains(&x) && (201..=202).contains(&y) {
            [4, 4, 3, 255]
        } else if (70.0..=110.0).contains(&fx) && (70.0..=110.0).contains(&fy) {
            [34, 124, 250, 255]
        } else if d <= 60.0 {
            [252, 248, 227, 255]
        } else if d <= 68.0 {
            [4, 4, 3, 255]
        } else {
            [0, 0, 0, 0]
        }
    });
    for (off, names) in [(8, ["#0C0C0B", "#F4F0DB", "#1A74F2"]), (12, ["#10100F", "#F0ECD7", "#1670EE"])] {
        let p = TraceParams { logo_colors: names.iter().map(|s| s.to_string()).collect(), ..logo_params() };
        let res = trace(&img, &p);
        let color_at = |p: Point| res.paths.iter().rev().find(|t| t.path.to_bezpath().winding(p) != 0).map(|t| t.color);
        assert_eq!(res.paths.len(), 4, "names {off} levels off");
        let (dark, cream, blue) = ([4 + off, 4 + off, 3 + off], [252 - off, 248 - off, 227 - off], [34 - off, 124 - off, 250 - off]);
        assert_eq!(color_at(Point::new(402.0, 202.0)), Some(dark), "names {off} levels off");
        assert_eq!(color_at(Point::new(450.0, 450.0)), Some(blue), "names {off} levels off");
        assert_eq!(color_at(Point::new(200.0, 400.0)), Some(cream), "names {off} levels off");
    }
}

/// A dark ring around a tan disc with a blue square on it, hard edges, on a transparent background.
fn hard_badge() -> Raster {
    Raster::from_fn(160, 160, |x, y| {
        let (fx, fy) = (f64::from(x) + 0.5, f64::from(y) + 0.5);
        let d = (fx - 80.0).hypot(fy - 80.0);
        if (60.0..=100.0).contains(&fx) && (60.0..=100.0).contains(&fy) {
            [34, 124, 250, 255]
        } else if d <= 60.0 {
            [200, 170, 120, 255]
        } else if d <= 68.0 {
            [4, 4, 3, 255]
        } else {
            [0, 0, 0, 0]
        }
    })
}

#[test]
fn flat_art_is_traced_with_named_colors_far_from_its_own() {
    // Every named color is 20 levels off the image's in each channel: the image is still flat art,
    // and each area takes the named color nearest it.
    let names = ["#181817", "#B49664", "#0E68E6"];
    let res = trace(&hard_badge(), &TraceParams { logo_colors: names.iter().map(|s| s.to_string()).collect(), ..logo_params() });
    assert_eq!(res.paths.len(), 3, "{:?}", res.paths.iter().map(|p| p.color).collect::<Vec<_>>());
    assert_eq!(top_color(&res, Point::new(80.0, 80.0)), Some([14, 104, 230]));
    assert_eq!(top_color(&res, Point::new(80.0, 30.0)), Some([180, 150, 100]));
    assert_eq!(top_color(&res, Point::new(80.0, 15.0)), Some([24, 24, 23]));
}

#[test]
fn art_that_is_not_flat_is_refused_by_its_own_colors_whatever_is_named() {
    let img = Raster::from_fn(64, 32, |x, y| [(x * 4) as u8, 255 - (x * 4) as u8, (y * 6) as u8, 255]);
    let refused = |p: &TraceParams| match trace_within(&img, p, 100_000) {
        Err(TraceError::NotFlat { fraction }) => fraction,
        other => panic!("expected NotFlat, got {other:?}"),
    };
    let own = refused(&logo_params());
    // Names close to some of the gradient's colors, and names far from all of them.
    for names in [["#08F710", "#80807F", "#F00C60"], ["#FF00FF", "#00FFFF", "#FFFF00"]] {
        let named = TraceParams { logo_colors: names.iter().map(|s| s.to_string()).collect(), ..logo_params() };
        assert_eq!(refused(&named), own, "names {names:?}");
        assert_eq!(refused(&TraceParams { logo_white: false, ..named }), own, "names {names:?} without white");
    }
}

#[test]
fn a_hatch_gives_the_same_result_with_close_and_far_named_colors() {
    // Black lines one pixel wide across, blue lines down, on a cream ground.
    let img = render(120, 120, 0.5, |x, y| {
        Some(if y.rem_euclid(8.0) < 1.0 {
            [12, 12, 12]
        } else if x.rem_euclid(8.0) < 1.0 {
            [30, 70, 200]
        } else {
            [236, 226, 196]
        })
    });
    let outcome = |names: [&str; 3]| match trace_within(
        &img,
        &TraceParams { logo_colors: names.iter().map(|s| s.to_string()).collect(), ..logo_params() },
        100_000,
    ) {
        Ok(res) => Ok(res.paths.len()),
        Err(TraceError::NotFlat { fraction }) => Err(fraction),
        Err(e) => panic!("{e:?}"),
    };
    let close = outcome(["#0C0C0C", "#1E46C8", "#ECE2C4"]);
    // Every channel 20 levels off.
    assert_eq!(outcome(["#202020", "#325ADC", "#D8CEB0"]), close);
}

#[test]
fn more_named_colors_than_the_colors_setting_do_not_make_the_refusal_depend_on_the_names() {
    let img = Raster::from_fn(64, 32, |x, y| [(x * 4) as u8, 255 - (x * 4) as u8, (y * 6) as u8, 255]);
    let refused = |p: &TraceParams| match trace_within(&img, p, 100_000) {
        Err(TraceError::NotFlat { fraction }) => fraction,
        other => panic!("expected NotFlat, got {other:?}"),
    };
    // Six names with Colors at 2: seven of the image's own colors are looked for (six and white), as
    // with Colors at 7.
    let own = refused(&TraceParams { colors: 7, ..logo_params() });
    for names in
        [["#00FF00", "#40BF3C", "#807F78", "#C03FB4", "#FC03BA", "#649B1E"], ["#FF00FF", "#00FFFF", "#FFFF00", "#000000", "#FF0000", "#0000FF"]]
    {
        let named = TraceParams { logo_colors: names.iter().map(|s| s.to_string()).collect(), colors: 2, ..logo_params() };
        assert_eq!(refused(&named), own, "names {names:?}");
    }
}

#[test]
fn areas_of_colors_that_are_not_named_are_traced_in_the_named_colors() {
    // Red, green, blue and yellow bands; only red and blue are named.
    const BANDS: [[u8; 3]; 4] = [[200, 30, 30], [30, 160, 60], [60, 70, 180], [230, 200, 40]];
    let img = Raster::from_fn(160, 40, |x, _| {
        let c = BANDS[(x / 40) as usize];
        [c[0], c[1], c[2], 255]
    });
    let res = trace(&img, &TraceParams { logo_colors: vec!["#C81E1E".into(), "#3C46B4".into()], ..logo_params() });
    for p in &res.paths {
        assert!([BANDS[0], BANDS[2], [255, 255, 255]].contains(&p.color), "{:?}", p.color);
    }
    assert_eq!(top_color(&res, Point::new(20.0, 20.0)), Some(BANDS[0]));
    assert_eq!(top_color(&res, Point::new(100.0, 20.0)), Some(BANDS[2]));
}

#[test]
fn flat_art_on_white_with_more_named_colors_than_the_colors_setting_is_flat() {
    // Red, green and blue bands and a white one, the three colors named, with Colors at 2: white
    // does not take the place of a named color while the image's colors are found.
    const BANDS: [[u8; 3]; 4] = [[220, 30, 30], [30, 180, 60], [40, 60, 210], [255, 255, 255]];
    let img = Raster::from_fn(160, 40, |x, _| {
        let c = BANDS[(x / 40) as usize];
        [c[0], c[1], c[2], 255]
    });
    let names = vec!["#DC1E1E".to_string(), "#1EB43C".to_string(), "#283CD2".to_string()];
    let res = trace(&img, &TraceParams { logo_colors: names, colors: 2, ..logo_params() });
    for (i, c) in BANDS.iter().enumerate() {
        assert_eq!(top_color(&res, Point::new(20.0 + 40.0 * i as f64, 20.0)), Some(*c), "band {i}");
    }
}

#[test]
fn flat_art_with_more_named_colors_than_the_colors_setting_is_flat() {
    // Eight flat bands, each color named, with Colors at 2: as many of the image's own colors are
    // looked for as are named, with white, so the art is still flat.
    const BANDS: [[u8; 3]; 8] =
        [[200, 30, 30], [30, 160, 60], [60, 70, 180], [230, 200, 40], [120, 40, 160], [20, 20, 20], [240, 130, 30], [40, 190, 200]];
    let img = Raster::from_fn(160, 40, |x, _| {
        let c = BANDS[(x / 20) as usize];
        [c[0], c[1], c[2], 255]
    });
    let names: Vec<String> = BANDS.iter().map(|c| format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])).collect();
    let res = trace(&img, &TraceParams { logo_colors: names, colors: 2, ..logo_params() });
    for (i, c) in BANDS.iter().enumerate() {
        assert_eq!(top_color(&res, Point::new(10.0 + 20.0 * i as f64, 20.0)), Some(*c), "band {i}");
    }
}

/// Every anchor of every path is finite and inside (a small margin around) the image.
fn assert_sane(res: &TraceResult, w: u32, h: u32) {
    for t in &res.paths {
        for sp in &t.path.subpaths {
            for a in &sp.anchors {
                assert!(a.p.x.is_finite() && a.p.y.is_finite() && a.h_in.x.is_finite() && a.h_out.y.is_finite(), "non-finite anchor");
                assert!(a.p.x > -2.0 && a.p.y > -2.0 && a.p.x < f64::from(w) + 2.0 && a.p.y < f64::from(h) + 2.0, "anchor {:?} outside {w}x{h}", a.p);
            }
        }
    }
}

#[test]
fn degenerate_images_are_fine() {
    let p = logo_params();
    for (w, h, img) in [
        (0, 0, Raster::new(0, 0, vec![]).unwrap()),
        (1, 1, Raster::new(1, 1, vec![200, 30, 30, 255]).unwrap()),
        (3, 3, Raster::new(3, 3, vec![0; 36]).unwrap()),
        (2, 2, Raster::new(2, 2, vec![255; 16]).unwrap()),
        (5, 1, Raster::new(5, 1, vec![9; 20]).unwrap()),
        (1, 7, Raster::new(1, 7, vec![130; 28]).unwrap()),
    ] {
        match trace_within(&img, &p, 1000) {
            Ok(res) => assert_sane(&res, w, h),
            Err(TraceError::NotFlat { .. }) => {}
            Err(e) => panic!("unexpected error for {w}x{h}: {e}"),
        }
    }
}

#[test]
fn extreme_parameters_never_panic() {
    let img = render(48, 48, 0.7, |x, y| ((x - 24.0).hypot(y - 24.0) <= 15.0).then_some(RED));
    let weird = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -50.0, 0.0, 100.0, 1e9];
    for &paths in &weird {
        for &corners in &weird {
            let p = TraceParams { paths, corners, ..logo_params() };
            let _ = trace_within(&img, &p, 10_000);
        }
    }
    for colors in [0, 1, 2, 300, u32::MAX] {
        for noise in [0, 1, 1_000_000, u32::MAX] {
            let p = TraceParams { colors, noise, ..logo_params() };
            let _ = trace_within(&img, &p, 10_000);
        }
    }
    // A tiny anchor budget is reported as too complex, not exceeded.
    let r = trace_within(&img, &logo_params(), 0);
    assert!(r.is_err() || r.is_ok_and(|t| t.anchor_count() == 0));
}

#[test]
fn noise_specks_are_dropped() {
    let img = render(64, 64, 0.5, |x, y| if (x - 32.0).hypot(y - 32.0) <= 18.0 || (x - 6.0).hypot(y - 6.0) <= 0.6 { Some(RED) } else { None });
    let res = trace(&img, &TraceParams { noise: 20, ..logo_params() });
    assert_eq!(res.paths.len(), 1, "the speck should be gone");
}

#[test]
fn nested_rings_keep_their_own_holes_under_ignore_white() {
    // Red ring, white band, red ring, white centre.
    let img = render(80, 80, 0.7, |x, y| {
        let d = (x - 40.0).hypot(y - 40.0);
        ((22.0..=28.0).contains(&d) || (8.0..=16.0).contains(&d)).then_some(RED)
    });
    let res = trace(&img, &TraceParams { ignore_white: true, ..logo_params() });
    assert_eq!(res.paths.len(), 2, "two red rings");
    for p in &res.paths {
        assert_eq!(p.path.subpaths.len(), 2, "each ring is an outline and its own hole, no more");
    }
    assert!(!covered(&res, Point::new(40.0, 40.0)), "centre is empty");
    assert!(covered(&res, Point::new(52.0, 40.0)), "inner ring is filled");
    assert!(!covered(&res, Point::new(59.0, 40.0)), "the band between the rings is empty");
    assert!(covered(&res, Point::new(65.0, 40.0)), "outer ring is filled");
}

#[test]
fn too_many_outlines_are_refused_not_silently_truncated() {
    let specks =
        |x: f64, y: f64| (x.rem_euclid(5.0) >= 1.0 && x.rem_euclid(5.0) < 4.0 && y.rem_euclid(5.0) >= 1.0 && y.rem_euclid(5.0) < 4.0).then_some(RED);
    let img = render(200, 200, 0.0, specks);
    assert!(matches!(trace_within(&img, &logo_params(), 1_000_000), Err(TraceError::TooComplex { .. })));
    // Specks under the noise threshold do not count towards the limit.
    let res = trace_within(&img, &TraceParams { noise: 200, ..logo_params() }, 1_000_000).expect("trace");
    assert!(res.paths.is_empty());
}

#[test]
fn holes_that_are_not_cut_do_not_count_towards_the_outline_limit() {
    // A blue field with 625 holes, each filled with red, white or green: more holes than the limit, fewer of each fill.
    const GREEN: [u8; 3] = [40, 170, 60];
    let img = render(125, 125, 0.0, |x, y| {
        let (cx, cy) = (x.rem_euclid(5.0), y.rem_euclid(5.0));
        if (1.0..4.0).contains(&cx) && (1.0..4.0).contains(&cy) {
            Some([RED, [255, 255, 255], GREEN][((x / 5.0) as usize + (y / 5.0) as usize) % 3])
        } else {
            Some(BLUE)
        }
    });
    let res = trace_within(&img, &logo_params(), 1_000_000).expect("trace");
    assert!(res.paths.iter().any(|p| near(p.color, BLUE, 3)), "the blue field is traced");
    // Under Ignore White the holes are cut, so they count.
    assert!(matches!(trace_within(&img, &TraceParams { ignore_white: true, ..logo_params() }, 1_000_000), Err(TraceError::TooComplex { .. })));
}

#[test]
fn a_large_odd_sized_image_never_overshoots_its_edges() {
    // 1025 wide: the last working pixel is narrower than the others.
    let img = Raster::from_fn(1025, 20, |x, y| if x >= 600 && (2..18).contains(&y) { [RED[0], RED[1], RED[2], 255] } else { [0, 0, 0, 0] });
    let res = trace(&img, &logo_params());
    assert_eq!(res.paths.len(), 1);
    let b = res.paths[0].path.bounds().expect("bounds");
    assert!(b.x1 <= 1025.15 && b.x1 >= 1024.7, "right edge {}", b.x1);
    assert!((b.x0 - 600.0).abs() < 0.6 && (b.y0 - 2.0).abs() < 0.6 && (b.y1 - 18.0).abs() < 0.6, "{b:?}");
    assert_sane(&res, 1025, 20);
}

#[test]
fn a_hostile_palette_is_bounded_and_near_duplicates_merge() {
    let img = render(64, 64, 0.7, |x, y| ((x - 32.0).hypot(y - 32.0) <= 20.0).then_some(RED));
    let many: Vec<String> = std::iter::once("#d22832".to_string()).chain((1..200_000u32).map(|i| format!("#{:06x}", i * 37 % 0xfffff0))).collect();
    let named = many.len();
    super::pipeline::NAMED_COMPARISONS.with(|n| n.set(0));
    let res = trace_within(&img, &TraceParams { logo_colors: many, ..logo_params() }, 100_000);
    // Each named color is compared with the ten or fewer kept so far, not with every one before it.
    let comparisons = super::pipeline::NAMED_COMPARISONS.with(|n| n.get());
    assert!(comparisons <= 10 * named, "{comparisons} comparisons for {named} named colors");
    if let Ok(r) = res {
        assert!(r.palette.len() <= 11);
    }
    // Ten shades within a couple of units of one red are one colour, so one path, not ten layers.
    let shades: Vec<String> = (0..10).map(|i| format!("#{:02x}{:02x}{:02x}", 210 + i % 3, 40 + i % 2, 50 + i % 3)).collect();
    let res = trace(&img, &TraceParams { logo_colors: shades, ..logo_params() });
    assert_eq!(res.paths.len(), 1, "{} paths", res.paths.len());
    // White cannot be named: naming only white leaves nothing to trace.
    assert!(trace(&img, &TraceParams { logo_colors: vec!["#ffffff".into()], ..logo_params() }).paths.is_empty());
}

#[test]
fn a_small_accent_colour_is_not_lost() {
    let img = render(100, 100, 0.6, |x, y| {
        if (x - 50.0).hypot(y - 50.0) <= 40.0 {
            Some(BLUE)
        } else if (x - 90.0).hypot(y - 90.0) <= 3.5 {
            Some(RED)
        } else {
            None
        }
    });
    let res = trace(&img, &logo_params());
    assert!(res.paths.iter().any(|p| near(p.color, RED, 12)), "palette {:?}", res.palette);
    assert!(res.paths.iter().any(|p| near(p.color, BLUE, 12)));
}

const YELLOW: [u8; 3] = [250, 215, 60];
/// Halfway from [`RED`] to [`YELLOW`].
const ORANGE: [u8; 3] = [230, 128, 55];
const GREEN: [u8; 3] = [20, 140, 70];

/// Two solid discs, red and yellow, and to their right three rings `wide` pixels wide, orange, green
/// and blue, on `ground`.
fn discs_and_thin_rings(ground: [u8; 3], wide: f64) -> Raster {
    render(200, 130, 0.0, |x, y| {
        let ring = |r: f64| ((x - 140.0).hypot(y - 65.0) - r).abs() <= wide / 2.0;
        Some(if (x - 35.0).hypot(y - 35.0) <= 24.0 {
            RED
        } else if (x - 35.0).hypot(y - 95.0) <= 24.0 {
            YELLOW
        } else if ring(50.0) {
            ORANGE
        } else if ring(35.0) {
            GREEN
        } else if ring(20.0) {
            BLUE
        } else {
            ground
        })
    })
}

/// How much of the ring of radius `r` in [`discs_and_thin_rings`] is painted within `tol` of `color`.
fn ring_share(res: &TraceResult, r: f64, color: [u8; 3], tol: i32) -> f64 {
    let on = |k: &i32| {
        let a = f64::from(*k).to_radians();
        top_color(res, Point::new(140.0 + r * a.cos(), 65.0 + r * a.sin())).is_some_and(|c| near(c, color, tol))
    };
    (0..360).filter(on).count() as f64 / 360.0
}

/// A ring under three pixels wide has no uniform 3 × 3 neighborhood, so its color gets no vote among
/// the solid ones. It is painted in its own color, also when that is a blend of two solid colors
/// elsewhere in the image.
#[test]
fn thin_rings_beside_solid_art_keep_their_colors() {
    for ground in [[255, 255, 255], [24, 28, 48]] {
        for wide in [1.6, 2.4] {
            let res = trace(&discs_and_thin_rings(ground, wide), &crate::preset("Flat Logo").unwrap());
            for (r, color) in [(50.0, ORANGE), (35.0, GREEN), (20.0, BLUE)] {
                let share = ring_share(&res, r, color, 24);
                // The faint pixels of a thinner ring go in part to the solid colors it blends.
                let least = if wide < 2.0 { 0.5 } else { 0.9 };
                assert!(share > least, "{color:?}, {wide} wide on {ground:?}: {share:.2} of the ring; palette {:?}", res.palette);
            }
        }
    }
}

/// The same rings keep their colors through a JPEG, and add no others.
#[test]
fn thin_rings_in_a_jpeg_keep_their_colors() {
    for quality in [90, 75] {
        let img = crate::tests::through_jpeg(&discs_and_thin_rings([255, 255, 255], 2.4), quality);
        let res = trace(&img, &crate::preset("Flat Logo").unwrap());
        for (r, color) in [(50.0, ORANGE), (35.0, GREEN), (20.0, BLUE)] {
            let share = ring_share(&res, r, color, 60);
            assert!(share > 0.5, "{color:?} at quality {quality}: {share:.2} of the ring; palette {:?}", res.palette);
        }
        assert!(res.palette.len() <= 6, "quality {quality}: palette {:?}", res.palette);
    }
}

/// Soft edges between solid colors, thin strokes of a color that is also solid, faint where they are
/// under a pixel wide, the rims that sharpening leaves, and the speckle of a JPEG are no colors of
/// their own.
#[test]
fn edges_faint_strokes_and_jpeg_speckle_add_no_color() {
    let art = |blur| {
        render(200, 130, blur, |x, y| {
            Some(if (x - 60.0).hypot(y - 65.0) <= 40.0 {
                if x < 60.0 { RED } else { YELLOW }
            } else if (x - 140.0).hypot(y - 65.0) <= 30.0 {
                BLUE
            } else if (y - 14.0 - 0.06 * x).abs() <= 0.35 || (y - 112.0 + 0.04 * x).abs() <= 0.8 {
                RED
            } else {
                [255, 255, 255]
            })
        })
    };
    let jpeg = |quality| crate::tests::through_jpeg(&art(0.0), quality);
    // Sharpening leaves a darker rim inside each edge.
    let (soft, softer) = (art(0.8), art(2.0));
    let sharpen = |(a, b): (&u8, &u8)| a.saturating_add(a.saturating_sub(*b) / 2).saturating_sub(b.saturating_sub(*a) / 2);
    let sharp = Raster::new(200, 130, soft.rgba.iter().zip(&softer.rgba).map(sharpen).collect()).unwrap();
    // Most JPEGs keep one hue for each two by two pixels.
    let plain = art(0.0);
    let luma = |p: &[u8]| 0.299 * f64::from(p[0]) + 0.587 * f64::from(p[1]) + 0.114 * f64::from(p[2]);
    let smeared = Raster::from_fn(200, 130, |x, y| {
        let at = |x: u32, y: u32| &plain.rgba[4 * (y * 200 + x) as usize..][..3];
        let four = [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(dx, dy)| at(x / 2 * 2 + dx, y / 2 * 2 + dy));
        let channel = |k: usize| luma(at(x, y)) + four.iter().map(|p| f64::from(p[k]) - luma(p)).sum::<f64>() / 4.0;
        let [r, g, b] = [0, 1, 2].map(|k| channel(k).round().clamp(0.0, 255.0) as u8);
        [r, g, b, 255]
    });
    let halved = |quality| crate::tests::through_jpeg(&smeared, quality);
    let cases = [
        ("clean", art(0.0)),
        ("soft", soft),
        ("sharpened", sharp),
        ("quality 75", jpeg(75)),
        ("quality 40", jpeg(40)),
        ("half the hue, quality 90", halved(90)),
        ("half the hue, quality 75", halved(75)),
    ];
    for (name, img) in cases {
        let res = trace(&img, &crate::preset("Flat Logo").unwrap());
        let inks: Vec<[u8; 3]> = res.palette.iter().copied().filter(|c| c.iter().any(|&v| v < 245)).collect();
        assert_eq!(inks.len(), 3, "{name}: palette {:?}", res.palette);
    }
}

/// A hairline between two fills, a gap narrower than a pixel, close stripes, and stems smoothed for a
/// screen's subpixels leave blends and tints of the solid colors, and no color of their own.
#[test]
fn hairlines_gaps_and_subpixel_stems_add_no_color() {
    const BLACK: [u8; 3] = [0, 0, 0];
    const WHITE: [u8; 3] = [255, 255, 255];
    let outline = |wide: f64| {
        render(200, 130, 0.0, |x, y| {
            let d = (x - 60.0).hypot(y - 65.0) - 40.0;
            Some(if d.abs() <= wide / 2.0 || (x > 150.0 && y < 60.0) {
                BLACK
            } else if d < 0.0 {
                YELLOW
            } else {
                WHITE
            })
        })
    };
    let gap = render(200, 130, 0.0, |x, y| {
        let d = x - 100.0 - 0.05 * y;
        Some(if d.abs() <= 0.3 || x < 20.0 {
            WHITE
        } else if d < 0.0 {
            RED
        } else {
            BLUE
        })
    });
    let stripes = render(200, 130, 0.0, |x, y| {
        let striped = x < 100.0 && (20.0..110.0).contains(&y);
        Some(match x.rem_euclid(3.0) {
            _ if x > 120.0 && y < 50.0 => RED,
            _ if x > 120.0 && y > 80.0 => BLUE,
            r if striped && r < 0.8 => RED,
            r if striped && (1.5..2.3).contains(&r) => BLUE,
            _ => WHITE,
        })
    });
    // Each channel of a pixel sees the stems a third of a pixel from the next channel.
    let stems = |shift: f64| {
        render(200, 130, 0.0, move |x, y| {
            let x = x + shift;
            let stem = (10.0..140.0).contains(&x) && (20.0..110.0).contains(&y) && x.rem_euclid(7.33) < 1.5;
            Some(if stem || (x > 150.0 && y > 40.0) { BLACK } else { WHITE })
        })
    };
    let (r, g, b) = (stems(-1.0 / 3.0), stems(0.0), stems(1.0 / 3.0));
    let subpixel = Raster::from_fn(200, 130, |x, y| {
        let i = 4 * (y * 200 + x) as usize;
        [r.rgba[i], g.rgba[i + 1], b.rgba[i + 2], 255]
    });
    let cases: [(&str, Raster, &[[u8; 3]]); 5] = [
        ("half a pixel of outline", outline(0.5), &[BLACK, YELLOW]),
        ("one pixel of outline", outline(1.0), &[BLACK, YELLOW]),
        ("gap", gap, &[RED, BLUE]),
        ("stripes", stripes, &[RED, BLUE]),
        ("subpixel stems", subpixel, &[BLACK]),
    ];
    for (name, img, inks) in cases {
        let res = trace(&img, &crate::preset("Flat Logo").unwrap());
        let strays: Vec<_> = res.palette.iter().filter(|c| **c != WHITE && !inks.iter().any(|k| near(**c, *k, 12))).collect();
        assert!(strays.is_empty(), "{name}: {strays:?} in {:?}", res.palette);
    }
}

/// Lines one pixel wide with hard edges are traced, in their color, along their whole length.
#[test]
fn hard_edged_lines_a_pixel_wide_keep_their_color() {
    let img = Raster::from_fn(200, 200, |x, y| match (x, y) {
        (20..90, 20..90) => [0, 0, 0, 255],
        (20..140, 110 | 134 | 158 | 182) => [GREEN[0], GREEN[1], GREEN[2], 255],
        _ => [255; 4],
    });
    let res = trace(&img, &crate::preset("Flat Logo").unwrap());
    for y in [110.5, 134.5, 158.5, 182.5] {
        let on = (22..138).filter(|x| top_color(&res, Point::new(f64::from(*x) + 0.5, y)).is_some_and(|c| near(c, GREEN, 12))).count();
        assert!(on > 110, "{on} of 116 pixels at {y}; palette {:?}", res.palette);
    }
}

/// Two close oranges become one color between them. Thin red arcs beside the discs get their color, and
/// the discs stay orange, although red and yellow mix to an orange that is nearer theirs.
#[test]
fn a_flat_area_is_no_mix_with_a_thin_color() {
    const GROUND: [u8; 3] = [245, 176, 62];
    const ORANGES: [[u8; 3]; 2] = [[237, 109, 48], [203, 108, 34]];
    const ARC: [u8; 3] = [219, 13, 39];
    let center = |i: usize| (32.0 + 45.0 * (i % 4) as f64, if i < 4 { 35.0 } else { 95.0 });
    let img = render(200, 130, 0.0, |x, y| {
        // The disc within `wider` pixels.
        let on = |wider: f64| (0..8).find(|&i| (x - center(i).0).hypot(y - center(i).1) <= [15.0, 8.0][i % 2] + wider);
        Some(on(0.0).map(|i| ORANGES[i % 2]).or(on(2.0).filter(|&i| y > center(i).1).map(|_| ARC)).unwrap_or(GROUND))
    });
    let res = trace(&img, &crate::preset("Flat Logo").unwrap());
    assert!(res.palette.len() == 3 && res.palette.iter().any(|c| near(*c, ARC, 24)), "palette {:?}", res.palette);
    for i in 0..8 {
        let (x, y) = center(i);
        // The middle, and the last whole pixels of the disc on the side without an arc.
        for up in [0.0, [15.0, 8.0][i % 2] - 1.2] {
            let color = top_color(&res, Point::new(x, y - up)).unwrap();
            assert!(near(color, ORANGES[i % 2], 40), "disc {i} is {color:?} {up} above its middle; palette {:?}", res.palette);
        }
    }
}

/// Thin dark red rings in an uneven image get their color, and a speckled disc well away from them stays
/// one color, although white and the dark red mix to the lighter spot in its middle.

#[path = "tests_more.rs"]
mod more;
