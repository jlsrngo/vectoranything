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

/// Returns Euclidean RGB distance from `p` to the closed segment `a -> b` (`t` clamped to `[0, 1]`).
#[inline]
pub(super) fn segment_dist_clamped(p: [f64; 3], a: [f64; 3], b: [f64; 3], seg_len: f64) -> f64 {
    if seg_len <= 1e-9 {
        return rgb_dist(p, a);
    }
    let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let len2 = seg_len * seg_len;
    let t = (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1] + (p[2] - a[2]) * d[2]) / len2)
        .clamp(0.0, 1.0);
    let proj = [a[0] + t * d[0], a[1] + t * d[1], a[2] + t * d[2]];
    rgb_dist(p, proj)
}

#[inline]
fn srgb_to_linear(c: u8) -> f64 {
    let x = c as f64 / 255.0;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub(super) fn rgb_to_oklab(c: [u8; 3]) -> [f64; 3] {
    let r = srgb_to_linear(c[0]);
    let g = srgb_to_linear(c[1]);
    let b = srgb_to_linear(c[2]);
    let l = (0.412_221_470_8 * r + 0.536_332_536_3 * g + 0.051_445_992_9 * b).cbrt();
    let m = (0.211_903_498_2 * r + 0.680_699_545_1 * g + 0.107_396_956_6 * b).cbrt();
    let s = (0.088_302_461_9 * r + 0.281_718_837_6 * g + 0.629_978_700_5 * b).cbrt();
    [
        0.210_454_255_3 * l + 0.793_617_785_0 * m - 0.004_072_046_8 * s,
        1.977_998_495_1 * l - 2.428_592_205_0 * m + 0.450_593_709_9 * s,
        0.025_904_037_1 * l + 0.782_771_766_2 * m - 0.808_675_766_0 * s,
    ]
}

#[inline]
pub(super) fn oklab_dist2(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dl = a[0] - b[0];
    let da = a[1] - b[1];
    let db = a[2] - b[2];
    dl * dl + da * da + db * db
}

