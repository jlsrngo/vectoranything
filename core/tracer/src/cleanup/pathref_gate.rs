//! Selective gating for `PathRefiner` (`pathrefiner_128_fp16.onnx`).
//!
//! Because `PathRefiner` sees only a local 128 px window, running it blindly across
//! long slanted strokes can bend or distort global geometry. Callers should first run
//! global RDP simplification (`1.0..=2.5 px`), then invoke `PathRefiner` strictly on
//! short, high-density, jagged corner windows returned by [`select_jaggy_refiner_windows`].

/// Bounding window (`128×128` max) around a locally jagged/high-node contour cluster.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RefinerWindow {
    pub cx: f64,
    pub cy: f64,
    pub node_count: usize,
    pub turning_oscillation: f64,
}

/// Simplifies an open polyline globally via Ramer-Douglas-Peucker (`tol_px` in `1.0..=2.5`).
pub fn rdp_simplify(points: &[(f64, f64)], tol_px: f64) -> Vec<(f64, f64)> {
    let n = points.len();
    if n <= 2 || tol_px <= 0.0 {
        return points.to_vec();
    }
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;
    let mut stack = vec![(0usize, n - 1)];
    let tol2 = tol_px * tol_px;
    while let Some((start, end)) = stack.pop() {
        if end <= start + 1 {
            continue;
        }
        let (ax, ay) = points[start];
        let (bx, by) = points[end];
        let dx = bx - ax;
        let dy = by - ay;
        let len2 = dx * dx + dy * dy;
        let mut max_d2 = -1.0f64;
        let mut max_i = start;
        for (i, &(px, py)) in points.iter().enumerate().take(end).skip(start + 1) {
            let d2 = if len2 < 1e-12 {
                (px - ax).powi(2) + (py - ay).powi(2)
            } else {
                let t = (((px - ax) * dx + (py - ay) * dy) / len2).clamp(0.0, 1.0);
                let proj_x = ax + t * dx;
                let proj_y = ay + t * dy;
                (px - proj_x).powi(2) + (py - proj_y).powi(2)
            };
            if d2 > max_d2 {
                max_d2 = d2;
                max_i = i;
            }
        }
        if max_d2 > tol2 {
            keep[max_i] = true;
            stack.push((start, max_i));
            stack.push((max_i, end));
        }
    }
    points
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| keep[i].then_some(p))
        .collect()
}

/// Runs global simplification first, then identifies local jagged/node-dense windows
/// safe for `PathRefiner` 128 px patches (long clean slanted spans are skipped).
pub fn select_jaggy_refiner_windows(
    points: &[(f64, f64)],
    simplify_tol_px: f64,
    window_px: f64,
) -> (Vec<(f64, f64)>, Vec<RefinerWindow>) {
    let tol = simplify_tol_px.clamp(1.0, 2.5);
    let simplified = rdp_simplify(points, tol);
    if simplified.len() < 5 {
        return (simplified, Vec::new());
    }
    let half = (window_px.clamp(48.0, 128.0)) * 0.5;
    let mut windows = Vec::new();
    let mut last_cx = f64::NEG_INFINITY;
    let mut last_cy = f64::NEG_INFINITY;

    for i in 1..simplified.len() - 1 {
        let (cx, cy) = simplified[i];
        let mut node_count = 0usize;
        let mut osc = 0.0f64;
        let mut prev_turn = 0.0f64;
        for j in 1..simplified.len() - 1 {
            let (px, py) = simplified[j];
            if (px - cx).abs() > half || (py - cy).abs() > half {
                continue;
            }
            node_count += 1;
            let v1 = (px - simplified[j - 1].0, py - simplified[j - 1].1);
            let v2 = (simplified[j + 1].0 - px, simplified[j + 1].1 - py);
            let cross = v1.0 * v2.1 - v1.1 * v2.0;
            let dot = v1.0 * v2.0 + v1.1 * v2.1;
            let ang = cross.atan2(dot).abs();
            if j > 1 && prev_turn * cross < 0.0 && ang > 0.20 {
                osc += ang;
            }
            prev_turn = cross;
        }
        // Only patch genuinely dense, oscillating corner clusters; skip long slanted edges.
        if node_count >= 5 && osc >= 0.45 {
            let dist = (cx - last_cx).hypot(cy - last_cy);
            if dist >= half * 0.85 {
                windows.push(RefinerWindow {
                    cx,
                    cy,
                    node_count,
                    turning_oscillation: osc,
                });
                last_cx = cx;
                last_cy = cy;
            }
        }
    }
    (simplified, windows)
}

/// Same as [`select_jaggy_refiner_windows`], except any vertex marked `true` in `locked_vertices`
/// (e.g. promoted straight `L` segments or locked hard corners) is skipped so `pathrefiner_128_fp16.onnx`
/// cannot re-introduce wobble into long straight strokes or round off sharp corners.
pub fn select_jaggy_refiner_windows_unlocked(
    points: &[(f64, f64)],
    locked_vertices: &[bool],
    simplify_tol_px: f64,
    window_px: f64,
) -> Vec<RefinerWindow> {
    if points.len() < 5 || points.len() != locked_vertices.len() {
        return select_jaggy_refiner_windows(points, simplify_tol_px, window_px).1;
    }
    let half = (window_px.clamp(48.0, 128.0)) * 0.5;
    let mut windows = Vec::new();
    let mut last_cx = f64::NEG_INFINITY;
    let mut last_cy = f64::NEG_INFINITY;
    for i in 1..points.len() - 1 {
        if locked_vertices[i] {
            continue;
        }
        let (cx, cy) = points[i];
        let mut node_count = 0usize;
        let mut osc = 0.0f64;
        let mut prev_turn = 0.0f64;
        for j in 1..points.len() - 1 {
            if locked_vertices[j] {
                continue;
            }
            let (px, py) = points[j];
            if (px - cx).abs() > half || (py - cy).abs() > half {
                continue;
            }
            node_count += 1;
            let v1 = (px - points[j - 1].0, py - points[j - 1].1);
            let v2 = (points[j + 1].0 - px, points[j + 1].1 - py);
            let cross = v1.0 * v2.1 - v1.1 * v2.0;
            let dot = v1.0 * v2.0 + v1.1 * v2.1;
            let ang = cross.atan2(dot).abs();
            if j > 1 && prev_turn * cross < 0.0 && ang > 0.20 {
                osc += ang;
            }
            prev_turn = cross;
        }
        if node_count >= 5 && osc >= 0.45 && (cx - last_cx).hypot(cy - last_cy) >= half * 0.85 {
            windows.push(RefinerWindow { cx, cy, node_count, turning_oscillation: osc });
            last_cx = cx;
            last_cy = cy;
        }
    }
    windows
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skips_long_clean_slanted_line_and_flags_jaggy_cluster() {
        let long_slant: Vec<(f64, f64)> = (0..20).map(|i| (i as f64 * 12.0, i as f64 * 8.0)).collect();
        let (simp, wins) = select_jaggy_refiner_windows(&long_slant, 1.5, 128.0);
        assert_eq!(simp.len(), 2, "clean slanted line simplifies to 2 endpoints");
        assert!(wins.is_empty(), "clean slanted line must not trigger PathRefiner");

        let mut jaggy = vec![(0.0, 0.0)];
        for i in 1..10 {
            let x = i as f64 * 8.0;
            let y = if i % 2 == 0 { 0.0 } else { 9.0 };
            jaggy.push((x, y));
        }
        jaggy.push((180.0, 0.0));
        let (_, wins2) = select_jaggy_refiner_windows(&jaggy, 1.5, 128.0);
        assert!(!wins2.is_empty(), "oscillating sawtooth corner cluster should be flagged");
    }
}
