//! Pure-math Multi-Scale Anti-Jag (sawtooth / staircase / JPEG-ringing) boundary kernel.
//!
//! Distinguishes oscillating *jags* from real *smooth curves* and *sharp corners* using
//! local curvature sign-flip counting and oscillation energy at two scales:
//!   - Fine scale (`±3.5 px`): catches 1–3 px pixel staircase / AA wobble.
//!   - Medium scale (`±9.0 px`): catches 4–12 px sawtooth / scalloped teeth.
//!
//! Rules:
//!   - Smooth curve: curvature keeps a single sign -> `osc ≈ 0`, `flips < 2` -> untouched.
//!   - Sharp corner (fang, star spike, box corner): one dominant monotonic turn -> untouched.
//!   - Jagged edge (`+ - + -` oscillation): projected onto an orthogonal local degree-2
//!     Savitzky-Golay curve spanning >1 tooth period so teeth vanish with zero O(σ²)
//!     radial shrinkage on arcs and zero drift on pinned endpoints.

use geom::{Point, Vec2};

/// Minimum back-and-forth oscillation angle (radians) to flag a jag.
const MIN_OSC_RAD: f64 = 0.22;
/// Oscillation angle (radians) where jag smoothing reaches full strength.
const FULL_OSC_RAD: f64 = 0.85;
/// Minimum absolute turning angle (radians, ~4.5°) for a sample to count as a curvature flip.
const FLIP_EPS_RAD: f64 = 0.08;
/// Maximum single-vertex shift (px) at fine scale vs medium scale.
const FINE_MAX_SHIFT_PX: f64 = 0.90;
const MED_MAX_SHIFT_PX: f64 = 2.60;

/// Diagnostic summary returned by the Anti-Jag kernel.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct JagStats {
    pub flagged_samples: usize,
    pub max_weight: f64,
    pub mean_shift_px: f64,
}

fn turn_angle(prev: Point, cur: Point, next: Point) -> f64 {
    let v1 = cur - prev;
    let v2 = next - cur;
    if v1.hypot2() < 1e-12 || v2.hypot2() < 1e-12 {
        return 0.0;
    }
    v1.cross(v2).atan2(v1.dot(v2))
}

/// Computes per-sample jag strength in `[0.0, 1.0]` at one physical scale (`chord_px`, `win_px`).
/// Smooth arcs and crisp monotonic corners receive `0.0`.
fn jag_weights_scale(
    p: &[Point],
    closed: bool,
    step: f64,
    chord_px: f64,
    win_px: f64,
    min_flips: usize,
    protect_corners: bool,
) -> Vec<f64> {
    let n = p.len();
    if n < 10 || !step.is_finite() || step <= 0.0 {
        return vec![0.0; n];
    }
    let k = ((chord_px / step).round() as usize).clamp(1, (n / 8).max(1));
    let half = ((win_px / step).round() as usize).clamp(k + 2, (n / 3).max(k + 2));

    let mut theta = vec![0.0f64; n];
    for i in 0..n {
        let (a, b) = if closed {
            (p[(i + n - k) % n], p[(i + k) % n])
        } else {
            if i < k || i + k >= n {
                continue;
            }
            (p[i - k], p[i + k])
        };
        theta[i] = turn_angle(a, p[i], b);
    }

    let mut raw = vec![0.0f64; n];
    // Sample every `k` along the window so each tooth contributes cleanly rather than over-counting.
    let stride = k.max(1);
    for i in 0..n {
        let (start, end) = if closed {
            (i as isize - half as isize, i as isize + half as isize)
        } else {
            if i < half || i + half >= n {
                continue;
            }
            ((i - half) as isize, (i + half) as isize)
        };
        let mut sum_abs = 0.0f64;
        let mut sum_signed = 0.0f64;
        let mut max_abs = 0.0f64;
        let mut flips = 0usize;
        let mut last_sign = 0i8;
        let mut count = 0usize;

        let mut j = start;
        while j <= end {
            let idx = if closed {
                j.rem_euclid(n as isize) as usize
            } else {
                j as usize
            };
            let t = theta[idx];
            let at = t.abs();
            sum_abs += at;
            sum_signed += t;
            if at > max_abs {
                max_abs = at;
            }
            if at >= FLIP_EPS_RAD {
                let s = if t > 0.0 { 1i8 } else { -1i8 };
                if last_sign != 0 && s != last_sign {
                    flips += 1;
                }
                last_sign = s;
            }
            count += 1;
            j += stride as isize;
        }
        if count < 4 || flips < min_flips {
            continue;
        }
        let net_abs = sum_signed.abs();
        // Protect genuine sharp corners (one dominant monotonic turn, e.g. star tip or fang).
        if protect_corners && max_abs >= 0.65 && net_abs >= 0.55 * sum_abs {
            continue;
        }
        let osc = sum_abs - net_abs;
        if osc <= MIN_OSC_RAD {
            continue;
        }
        let osc_w = ((osc - MIN_OSC_RAD) / (FULL_OSC_RAD - MIN_OSC_RAD)).clamp(0.0, 1.0);
        let flip_w = ((flips + 1 - min_flips) as f64 / 2.0).clamp(0.0, 1.0);
        let ratio_w = ((osc / sum_abs.max(1e-6)) * 1.45).clamp(0.0, 1.0);
        raw[i] = (osc_w * flip_w * ratio_w).clamp(0.0, 1.0);
    }

    // Smooth the weight mask so transitions into/out of jagged stretches never kink.
    let blur = (k * 2).clamp(1, 10);
    let mut out = vec![0.0f64; n];
    for i in 0..n {
        let mut acc = 0.0f64;
        let mut cnt = 0usize;
        for d in -(blur as isize)..=(blur as isize) {
            if closed {
                let idx = (i as isize + d).rem_euclid(n as isize) as usize;
                acc += raw[idx];
                cnt += 1;
            } else {
                let j = i as isize + d;
                if j >= 0 && (j as usize) < n {
                    acc += raw[j as usize];
                    cnt += 1;
                }
            }
        }
        out[i] = if cnt > 0 { acc / cnt as f64 } else { 0.0 };
    }
    if !closed {
        let pin = k.min(n / 2);
        for v in &mut out[..pin] {
            *v = 0.0;
        }
        for v in &mut out[n - pin..] {
            *v = 0.0;
        }
    }
    out
}

/// Evaluates the centered orthogonal degree-2 Savitzky-Golay value at `t = 0` over
/// symmetric indices `[-m..=m]` around `center`. Preserves lines and circular arcs
/// with zero O(σ²) radial shrinkage while cancelling alternating sawtooth jags.
fn savgol_quad_center(p: &[Point], center: usize, m: usize, closed: bool) -> Point {
    let n = p.len();
    let count = (2 * m + 1) as f64;
    let m_f = m as f64;
    let mut s2 = 0.0f64;
    let mut s4 = 0.0f64;
    for d in -(m as isize)..=(m as isize) {
        let t = d as f64 / m_f;
        let t2 = t * t;
        s2 += t2;
        s4 += t2 * t2;
    }
    let mean_t2 = s2 / count;
    let denom = s4 - mean_t2 * s2;
    if denom.abs() < 1e-12 {
        return p[center];
    }
    let mut c0 = Vec2::ZERO;
    let mut c2 = Vec2::ZERO;
    let origin = p[center];
    for d in -(m as isize)..=(m as isize) {
        let idx = if closed {
            (center as isize + d).rem_euclid(n as isize) as usize
        } else {
            let j = center as isize + d;
            if j < 0 || (j as usize) >= n {
                return origin;
            }
            j as usize
        };
        let t = d as f64 / m_f;
        let v = p[idx] - origin;
        c0 += v / count;
        c2 += v * ((t * t - mean_t2) / denom);
    }
    origin + (c0 - c2 * mean_t2)
}

fn apply_scale(
    cur: &mut Vec<Point>,
    orig_first: Point,
    orig_last: Point,
    closed: bool,
    step: f64,
    chord_px: f64,
    win_px: f64,
    sg_px: f64,
    min_flips: usize,
    max_shift: f64,
    passes: usize,
    stats: &mut JagStats,
) {
    let n = cur.len();
    let m = ((sg_px / step).round() as usize).clamp(3, (n / 4).max(3));
    if n < 2 * m + 2 {
        return;
    }
    // Compute mask once before fairing so severe teeth keep getting flattened across passes
    // rather than stopping halfway once the residual turns shrink slightly.
    let weights = jag_weights_scale(cur, closed, step, chord_px, win_px, min_flips, true);
    let mut total_shift = 0.0f64;
    let mut moved_samples = 0usize;

    for pass in 0..passes {
        let mut next = cur.clone();
        let mut moved_any = false;
        for i in 0..n {
            let w = weights[i];
            if w <= 0.04 {
                continue;
            }
            if !closed && (i < m || i + m >= n) {
                continue;
            }
            // Boost strongly flagged oscillating stretches smoothly to full projection.
            let strength = (w * 1.35).clamp(0.0, 1.0);
            let target = savgol_quad_center(cur, i, m, closed);
            let mut delta = (target - cur[i]) * strength;
            let len = delta.hypot();
            if len > max_shift {
                delta *= max_shift / len;
            }
            if len > 1e-4 {
                next[i] = cur[i] + delta;
                moved_any = true;
                if pass == 0 {
                    moved_samples += 1;
                    stats.max_weight = stats.max_weight.max(w);
                }
                total_shift += delta.hypot();
            }
        }
        if !closed {
            next[0] = orig_first;
            next[n - 1] = orig_last;
        }
        *cur = next;
        if !moved_any {
            break;
        }
    }
    stats.flagged_samples += moved_samples;
    if moved_samples > 0 {
        stats.mean_shift_px = stats.mean_shift_px.max(total_shift / moved_samples as f64);
    }
}

/// Runs the pure-math Multi-Scale Anti-Jag fairing kernel on a resampled contour.
/// Returns the cleaned contour and diagnostics. Leaves smooth curves and sharp corners intact,
/// and keeps open endpoints pinned exactly.
pub(crate) fn antijag_fair(p: &[Point], closed: bool, step: f64, passes: usize) -> (Vec<Point>, JagStats) {
    let n = p.len();
    if n < 12 || passes == 0 || !step.is_finite() || step <= 0.0 {
        return (p.to_vec(), JagStats::default());
    }
    let mut cur = p.to_vec();
    let (first, last) = (p[0], p[n - 1]);
    let mut stats = JagStats::default();

    // Scale 1 (medium sawtooth teeth, ~4–12 px period): only activates on strong repeating
    // oscillation (`flips >= 3` inside ±9 px) so gentle organic curves & sharp tips stay untouched.
    apply_scale(
        &mut cur,
        first,
        last,
        closed,
        step,
        2.0,
        10.0,
        6.5,
        3,
        MED_MAX_SHIFT_PX,
        passes.max(3),
        &mut stats,
    );

    // Scale 2 (fine staircase / JPEG ringing, ~1–4 px period).
    apply_scale(
        &mut cur,
        first,
        last,
        closed,
        step,
        0.9,
        3.5,
        2.6,
        2,
        FINE_MAX_SHIFT_PX,
        passes,
        &mut stats,
    );

    (cur, stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logo::geom::resample_closed;

    fn make_noisy_line() -> Vec<Point> {
        (0..90)
            .map(|i| {
                let x = i as f64 * 0.6;
                let y = 1.4 * (x * 0.85).sin();
                Point::new(x, 10.0 + y)
            })
            .collect()
    }

    fn make_sharp_square() -> Vec<Point> {
        let mut pts = Vec::new();
        for i in 0..40 { pts.push(Point::new(i as f64, 0.0)); }
        for i in 0..40 { pts.push(Point::new(40.0, i as f64)); }
        for i in 0..40 { pts.push(Point::new(40.0 - i as f64, 40.0)); }
        for i in 0..40 { pts.push(Point::new(0.0, 40.0 - i as f64)); }
        pts
    }

    #[test]
    fn flattens_medium_sawtooth_teeth_on_edge() {
        let raw = make_noisy_line();
        let (clean, stats) = antijag_fair(&raw, false, 0.6, 3);
        assert!(stats.flagged_samples > 15, "expected jags flagged: {stats:?}");
        let raw_dev: f64 = raw[16..74].iter().map(|p| (p.y - 10.0).abs()).sum::<f64>() / 58.0;
        let clean_dev: f64 = clean[16..74].iter().map(|p| (p.y - 10.0).abs()).sum::<f64>() / 58.0;
        assert!(clean_dev < raw_dev * 0.35, "dev {raw_dev:.3} -> {clean_dev:.3}");
        assert_eq!(clean[0], raw[0]);
        assert_eq!(clean[clean.len() - 1], raw[raw.len() - 1]);
    }

    #[test]
    fn leaves_sharp_square_corners_completely_untouched() {
        let raw = make_sharp_square();
        let (r, step) = resample_closed(&raw, 0.5).unwrap();
        let (clean, stats) = antijag_fair(&r, true, step, 2);
        assert_eq!(stats.flagged_samples, 0, "clean square must not be altered: {stats:?}");
        let max_move = r.iter().zip(&clean).map(|(a, b)| a.distance(*b)).fold(0.0, f64::max);
        assert!(max_move < 1e-9);
    }

    #[test]
    fn leaves_smooth_circle_completely_untouched() {
        let raw: Vec<Point> = (0..180)
            .map(|i| {
                let a = i as f64 / 180.0 * std::f64::consts::TAU;
                Point::new(50.0 + 25.0 * a.cos(), 50.0 + 25.0 * a.sin())
            })
            .collect();
        let (r, step) = resample_closed(&raw, 0.5).unwrap();
        let (_, stats) = antijag_fair(&r, true, step, 2);
        assert_eq!(stats.flagged_samples, 0, "smooth circle must not be flagged: {stats:?}");
    }
}
