//! Shared RGB, hue-family, and linear-segment distance helpers for cleanup passes.

#[inline]
pub(super) fn same_hue_family(a: [u8; 3], b: [u8; 3], max_deg: f64) -> bool {
    let hue = |c: [u8; 3]| -> Option<f64> {
        let (r, g, bl) = (c[0] as f64 / 255.0, c[1] as f64 / 255.0, c[2] as f64 / 255.0);
        let mx = r.max(g).max(bl);
        let mn = r.min(g).min(bl);
        let d = mx - mn;
        if d < 0.08 {
            return None;
        }
        let h = if (mx - r).abs() < 1e-9 {
            ((g - bl) / d).rem_euclid(6.0)
        } else if (mx - g).abs() < 1e-9 {
            (bl - r) / d + 2.0
        } else {
            (r - g) / d + 4.0
        };
        Some(h * 60.0)
    };
    match (hue(a), hue(b)) {
        (Some(ha), Some(hb)) => {
            let diff = (ha - hb).abs();
            diff.min(360.0 - diff) <= max_deg
        }
        _ => false,
    }
}

/// Absorbs thin AA slivers and false-hue mixed-pixel patches into their true neighboring
/// palette colors using original RGB pixel values as ground truth.
///

#[inline]
pub(super) fn rgb_dist2(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dr = a[0] - b[0];
    let dg = a[1] - b[1];
    let db = a[2] - b[2];
    dr * dr + dg * dg + db * db
}

#[inline]
pub(super) fn rgb_dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    rgb_dist2(a, b).sqrt()
}

/// Returns perpendicular RGB distance from `p` to the interior of segment `a -> b`
/// (`t` strictly in `(0.05, 0.95)`), or `None` if `p` projects outside the interior.
#[inline]
pub(super) fn segment_offset(p: [f64; 3], a: [f64; 3], b: [f64; 3], seg_len: f64) -> Option<f64> {
    let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let len2 = seg_len * seg_len;
    let t = ((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1] + (p[2] - a[2]) * d[2]) / len2;
    if t <= 0.05 || t >= 0.95 {
        return None;
    }
    let proj = [a[0] + t * d[0], a[1] + t * d[1], a[2] + t * d[2]];
    Some(rgb_dist(p, proj))
}

