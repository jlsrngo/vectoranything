use super::*;

/// `f` of the layers of a `w × 8` image whose pixels in column `x` are the color `color(x)` and
/// have the label `label(x)`, with the palette `palette`, and of the cracks between columns
/// `split - 1` and `split`.
fn across<R>(
    w: u32,
    split: u32,
    color: impl Fn(u32) -> [u8; 3],
    label: impl Fn(u32) -> u16,
    palette: &[[u8; 3]],
    mode: Mode,
    f: impl FnOnce(&Layers, Vec<Crack>) -> R,
) -> R {
    let img = Raster::from_fn(w, 8, |x, _| {
        let [r, g, b] = color(x);
        [r, g, b, 255]
    });
    let (w, h) = (w as usize, 8);
    let q = Quantized { labels: (0..w * h).map(|i| label((i % w) as u32)).collect(), palette: palette.to_vec() };
    let params = TraceParams { mode, ..TraceParams::default() };
    let n = palette.len();
    let (rank, gradients): (Vec<usize>, Vec<Option<TracedGradient>>) = ((0..n).collect(), vec![None; n]);
    let job = Layers {
        q: &q,
        traced: &q.labels,
        rank: &rank,
        params: &params,
        img: &img,
        left_out: vec![false; n],
        boxes: vec![None; n],
        gradients: &gradients,
        bw_tones: [255.0, 0.0],
        style: params.outline_style(),
        w,
        h,
        anchors: AtomicUsize::new(0),
        max_anchors: usize::MAX,
    };
    let cracks = (0..h as i32).map(|y| Crack::new((split as i32 - 1, y), (1, 0), w, h)).collect();
    f(&job, cracks)
}

/// [`steps_labeled`] with the label 0 left of column `split` and 1 from it.
fn steps(w: u32, split: u32, color: impl Fn(u32) -> [u8; 3], palette: &[[u8; 3]], mode: Mode) -> (Vec<[f64; 5]>, bool) {
    steps_labeled(w, split, color, |x| u16::from(x >= split), palette, mode)
}

/// [`Layers::step`] of every crack between columns `split - 1` and `split` of [`across`]'s image,
/// and whether `subpixel::low_contrast` calls them a contour. Each is read from both sides, which
/// must agree exactly.
fn steps_labeled(
    w: u32,
    split: u32,
    color: impl Fn(u32) -> [u8; 3],
    label: impl Fn(u32) -> u16,
    palette: &[[u8; 3]],
    mode: Mode,
) -> (Vec<[f64; 5]>, bool) {
    across(w, split, color, label, palette, mode, |job, cracks| {
        let shares: Vec<[f64; 5]> = cracks
            .into_iter()
            .map(|c| {
                assert_eq!(job.step(c).map(f64::to_bits), job.step(c.flipped()).map(f64::to_bits));
                job.step(c)
            })
            .collect();
        let contour = crate::subpixel::low_contrast(&shares);
        (shares, contour)
    })
}

#[test]
fn a_crack_in_a_smooth_area_shows_a_share_of_the_step_that_grows_further_out() {
    // Two levels a pixel between colors 40 apart: 135 and 143 two pixels either side (8 levels
    // in each channel), 131 and 147 four pixels either side.
    let ramp = |x: u32| [(100 + 2 * x) as u8; 3];
    for mode in [Mode::Color, Mode::Grayscale] {
        let (shares, contour) = steps(40, 20, ramp, &[[120; 3], [160; 3]], mode);
        // (The image changes along the line between the two colors, so its whole change is
        // the change along that line; it changes by 2 levels a channel from pixel to pixel.)
        let fits = |s: &[f64; 5]| {
            (s[0] - 0.2).abs() < 1e-9
                && (s[1] - 0.4).abs() < 1e-9
                && [s[2], s[3]].iter().all(|v| (v - 8.0 * 3f64.sqrt()).abs() < 1e-9)
                && (s[4] - 2.0 * 3f64.sqrt()).abs() < 1e-9
        };
        assert_eq!(shares.len(), 8, "{mode:?}: one crack for each row");
        assert!(shares.iter().all(fits), "{mode:?}: {shares:?}");
        assert!(contour);
    }
    // Black and White's tones are no area's colors.
    let (shares, contour) = steps(40, 20, ramp, &[[120; 3], [160; 3]], Mode::BlackAndWhite);
    assert_eq!(shares.len(), 8);
    assert!(shares.iter().all(|s| s[0] == 1.0 && s[1] == 1.0 && s[2..].iter().all(|v| v.is_nan())) && !contour, "{shares:?}");
    // By the image's border there is nothing further out.
    let (shares, contour) = steps(6, 3, ramp, &[[90; 3], [130; 3]], Mode::Color);
    assert_eq!(shares.len(), 8);
    assert!(shares.iter().all(|s| s[1].is_nan()) && contour, "{shares:?}");
}

#[test]
fn an_edge_between_flat_colors_is_an_edge_however_far_their_palette_entries_are() {
    // A flat gray beside white, the gray in an entry with black: 115 of 245 levels, less than
    // half the step between the two entries, but the same further out.
    let flat = |x: u32| if x < 10 { [140; 3] } else { [255; 3] };
    let (shares, contour) = steps(20, 10, flat, &[[10; 3], [255; 3]], Mode::Color);
    assert_eq!(shares.len(), 8, "one crack for each row");
    assert!(shares.iter().all(|s| s[0] < 0.5 && s[0] == s[1] && s[4] == 0.0), "{shares:?}");
    assert!(!contour);
    // Two flat grays 6 levels apart, in entries 25 apart: under a half of the step and a
    // change of under `FLAT`, but nothing changes within either side.
    let close = |split: u32| move |x: u32| if x < split { [100; 3] } else { [106; 3] };
    let (shares, contour) = steps(20, 10, close(10), &[[90; 3], [115; 3]], Mode::Color);
    assert_eq!(shares.len(), 8);
    assert!(shares.iter().all(|s| (s[0] - 0.24).abs() < 1e-9 && s[0] == s[1] && s[4] == 0.0), "{shares:?}");
    assert!(!contour);
    // The same by the image's border, where there is nothing further out.
    let (shares, contour) = steps(6, 3, close(3), &[[90; 3], [115; 3]], Mode::Color);
    assert_eq!(shares.len(), 8);
    assert!(shares.iter().all(|s| s[1].is_nan() && s[4] == 0.0), "{shares:?}");
    assert!(!contour);
    // Two flat colors whose difference is square to the line between their entries: none of
    // the step near the crack or further out.
    let square = |x: u32| if x < 10 { [100, 100, 100] } else { [100, 106, 94] };
    let (shares, contour) = steps(20, 10, square, &[[90; 3], [115; 3]], Mode::Color);
    assert_eq!(shares.len(), 8);
    assert!(shares.iter().all(|s| s[0] == 0.0 && s[1] == 0.0 && s[4] == 0.0), "{shares:?}");
    assert!(!contour);
}

#[test]
fn an_edge_beside_a_thin_flat_stroke_is_an_edge() {
    // White, then a gray stroke two pixels wide in an entry far darker than it (under a half
    // of the step from white), then black: four pixels out from the crack the image reaches
    // black, more than the whole step.
    let color = |x: u32| match x {
        0..10 => [255; 3],
        10..12 => [200; 3],
        _ => [0; 3],
    };
    let label = |x: u32| match x {
        0..10 => 0,
        10..12 => 1,
        _ => 2,
    };
    let (shares, contour) = steps_labeled(20, 10, color, label, &[[255; 3], [140; 3], [0; 3]], Mode::Color);
    assert_eq!(shares.len(), 8, "one crack for each row");
    assert!(shares.iter().all(|s| s[0] < 0.5 && s[1] > 1.25 * s[0] && s[4] == 0.0), "{shares:?}");
    assert!(!contour);
}

#[test]
fn grayscale_reads_an_edge_between_two_colors_by_their_grays() {
    // Red beside green: grays 60 and 117 (the palette's entries), whose channels add up to the
    // same 200, so read as colors the image would make none of the step between them.
    let flat = |x: u32| if x < 10 { [200, 0, 0] } else { [0, 200, 0] };
    let (shares, contour) = steps(20, 10, flat, &[[60; 3], [117; 3]], Mode::Grayscale);
    assert_eq!(shares.len(), 8, "one crack for each row");
    assert!(shares.iter().all(|s| s[0] == 1.0 && s[1] == 1.0), "{shares:?}");
    assert!(!contour);
}

#[test]
fn grayscale_places_an_edge_between_two_colors_by_their_grays() {
    // The same red and green: by their grays, each is all of its own entry, so the edge lies on
    // the crack. Read as colors, each would be mostly the other's.
    let flat = |x: u32| if x < 10 { [200, 0, 0] } else { [0, 200, 0] };
    let shifts: Vec<f64> = across(
        20,
        10,
        flat,
        |x| u16::from(x >= 10),
        &[[60; 3], [117; 3]],
        Mode::Grayscale,
        |job, cracks| cracks.into_iter().map(|c| job.shift(c)).collect(),
    );
    assert_eq!(shifts.len(), 8, "one crack for each row");
    assert!(shifts.iter().all(|&s| s == 0.0), "{shifts:?}");
}

#[test]
fn an_edge_between_colors_off_the_line_between_the_palettes_two_is_an_edge() {
    // Red beside green traced with black and white entries: a change of 226 levels, none of it
    // from black towards white.
    let flat = |x: u32| if x < 10 { [160, 0, 0] } else { [0, 160, 0] };
    let (shares, contour) = steps(20, 10, flat, &[[0; 3], [255; 3]], Mode::Color);
    assert_eq!(shares.len(), 8, "one crack for each row");
    assert!(shares.iter().all(|s| s[0] == 0.0 && s[1] == 0.0 && (s[3] - 160.0 * 2f64.sqrt()).abs() < 1e-9), "{shares:?}");
    assert!(!contour);
}

#[test]
fn fit_in_chunks_keeps_the_order_and_stops_at_the_first_refusal() {
    let items: Vec<usize> = (0..1000).collect();
    let fitted = AtomicUsize::new(0);
    let mut seen = vec![];
    let all = fit_in_chunks(
        &items,
        16,
        |&i| {
            fitted.fetch_add(1, Ordering::Relaxed);
            i * 2
        },
        |&i, r| {
            assert_eq!(r, i * 2);
            seen.push(i);
            seen.len() <= 10
        },
    );
    assert!(!all);
    // Items come in order, up to and including the one refused.
    assert_eq!(seen, (0..=10).collect::<Vec<_>>());
    // The early stop is kept: only the chunk holding the refusal was fitted, not the other 984 items.
    assert_eq!(fitted.load(Ordering::Relaxed), 16);
}

#[test]
fn fit_in_chunks_accepts_everything_in_order() {
    let items: Vec<usize> = (0..1000).collect();
    let mut out = vec![];
    assert!(fit_in_chunks(
        &items,
        7,
        |&i| i + 1,
        |_, r| {
            out.push(r);
            true
        }
    ));
    assert_eq!(out, (1..=1000).collect::<Vec<_>>());
    assert!(fit_in_chunks(&[] as &[usize], 7, |&i| i, |_, _| false));
}

/// Seeded 23 × 17 masks of several densities.
fn masks() -> impl Iterator<Item = (u32, Vec<bool>)> {
    (0..200u32).map(|seed| {
        let mask = (0..23 * 17)
            .map(|i| ((i as u32).wrapping_mul(2_654_435_761) ^ seed.wrapping_mul(40_503)).wrapping_mul(2_246_822_519) >> 28 < (seed % 15) + 1)
            .collect();
        (seed, mask)
    })
}

/// `interior` visits each pixel a loop encloses once, outer loops and holes alike, and stops when told to;
/// `pixels_of` visits a component's own pixels.
#[test]
fn interior_visits_each_enclosed_pixel_once() {
    let (w, h) = (23, 17);
    for (seed, mask) in masks() {
        for comp in trace_mask(&mask, w, h) {
            for l in std::iter::once(&comp.outer).chain(&comp.holes) {
                let mut seen = vec![false; w * h];
                let mut n = 0;
                assert!(interior(l, |x, y| {
                    assert!(!std::mem::replace(&mut seen[y * w + x], true), "seed {seed}: ({x}, {y}) twice");
                    n += 1;
                    true
                }));
                assert_eq!(n, l.area2.abs() / 2, "seed {seed}");
            }
            let mut visits = 0;
            assert!(!interior(&comp.outer, |_, _| {
                visits += 1;
                false
            }));
            assert_eq!(visits, 1);
            let mut own = 0;
            assert!(pixels_of(&comp, |x, y| {
                assert!(mask[y * w + x], "seed {seed}: ({x}, {y}) is not in the mask");
                own += 1;
                true
            }));
            assert_eq!(own, comp.pixels, "seed {seed}");
        }
    }
}

/// `shapes_in_hole` gives what `trace_mask` finds in a mask of the pixels inside a hole, holes that touch
/// themselves at a corner included.
#[test]
fn shapes_in_a_hole_are_those_traced() {
    let (w, h) = (23, 17);
    let (mut holes, mut touching) = (0, 0);
    for (seed, mask) in masks() {
        for hole in trace_mask(&mask, w, h).iter().flat_map(|c| &c.holes) {
            let mut inside = vec![false; w * h];
            interior(hole, |x, y| {
                inside[y * w + x] = true;
                true
            });
            assert_eq!(shapes_in_hole(hole), trace_mask(&inside, w, h), "seed {seed}: {hole:?}");
            holes += 1;
            let mut corners = hole.pts.clone();
            corners.sort_unstable();
            touching += usize::from(corners.windows(2).any(|p| p[0] == p[1]));
        }
    }
    assert!(holes > 500 && touching > 20, "{holes} holes, {touching} touching themselves");
}

/// A component left out of the traced components (as `contours` leaves out those without the layer's own color)
/// gives the same loops as leaving its pixels out of the mask.
#[test]
fn leaving_a_component_out_keeps_the_other_loops() {
    let (w, h) = (23, 17);
    for (seed, mask) in masks() {
        let (labels, _) = contour::label(&mask, w, h);
        let rules: [fn(u32) -> bool; 2] = [|c| c % 2 == 0, |c| c % 3 != 1];
        for keep in rules {
            let fewer: Vec<bool> = mask.iter().zip(&labels).map(|(&m, &c)| m && keep(c)).collect();
            let kept: Vec<contour::Component> =
                trace_mask(&mask, w, h).into_iter().enumerate().filter(|&(c, _)| keep(c as u32)).map(|(_, comp)| comp).collect();
            assert_eq!(kept, trace_mask(&fewer, w, h), "seed {seed}");
        }
    }
}

/// `row_runs` gives the pixels inside an outline and inside none of the covered loops, clipped to the box.
#[test]
fn row_runs_keep_the_outline_less_what_is_covered() {
    let (w, h) = (23, 17);
    for (seed, mask) in masks() {
        let comps = trace_mask(&mask, w, h);
        let Some(outline) = comps.iter().max_by_key(|c| c.outer.area2).map(|c| &c.outer) else { continue };
        let covered: Vec<&Loop> = comps.iter().flat_map(|c| &c.holes).collect();
        let (x0, x1, y0, rows) = (2, 20, 1, 14);
        for outline in [Some(outline), None] {
            let mut want = vec![outline.is_none(); w * h];
            if let Some(outline) = outline {
                interior(outline, |x, y| {
                    want[y * w + x] = true;
                    true
                });
            }
            for l in &covered {
                interior(l, |x, y| {
                    want[y * w + x] = false;
                    true
                });
            }
            let (mut got, mut last) = (vec![false; w * h], None);
            row_runs(x0, x1, y0, rows, outline, &covered, |k, runs| {
                assert!(last.is_none_or(|l| l < k) && k < rows, "seed {seed}: row {k} after {last:?}");
                last = Some(k);
                for w2 in runs.windows(2) {
                    assert!(w2[0].1 <= w2[1].0, "seed {seed}: {runs:?}");
                }
                for &(a, b) in runs {
                    for x in a..b {
                        got[(y0 + k) * w + x] = true;
                    }
                }
            });
            for y in 0..h {
                for x in 0..w {
                    let inside = (x0..x1).contains(&x) && (y0..y0 + rows).contains(&y);
                    assert_eq!(got[y * w + x], want[y * w + x] && inside, "seed {seed}: ({x}, {y}), outline {}", outline.is_some());
                }
            }
        }
    }
}
