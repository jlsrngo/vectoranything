//! SVG post-processing for anti-wobble straight-line promotion, sharp corner locking,
//! OKLab ΔE fill-color consolidation, and micro-speck path elimination.

use std::collections::HashMap;
use std::fmt::Write as _;

use crate::cleanup::pathref_gate::rdp_simplify;

/// Configurable thresholds for [`optimize_svg_geometry_and_colors`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SvgPostConfig {
    /// Local tangent turning angle (`degrees`) above which a vertex is locked as a hard corner.
    pub corner_angle_deg: f64,
    /// Maximum orthogonal deviation (working SVG px) allowed when promoting a curve stretch
    /// between two corners into a pure SVG `L` line segment (`0.8..=1.5 px` at 2× scale).
    pub line_fit_tolerance: f64,
    /// Minimum stretch length (px) eligible for curve -> `L` promotion.
    pub min_line_len: f64,
    /// Merge two solid `fill` colors whose OKLab ΔE distance is `<= merge_color_delta_e`.
    pub merge_color_delta_e: f64,
    /// Drop filled `<path>` elements whose absolute bbox/polygon area is strictly smaller than this.
    pub min_path_area: f64,
    /// Optional global RDP simplification tolerance (px) used for curve-only inspection.
    pub simplify_tol_px: f64,
}

impl Default for SvgPostConfig {
    fn default() -> Self {
        Self {
            corner_angle_deg: 36.0,
            line_fit_tolerance: 1.15,
            min_line_len: 3.5,
            merge_color_delta_e: 0.045,
            min_path_area: 18.0,
            simplify_tol_px: 1.1,
        }
    }
}

/// Diagnostic metrics reported before and after SVG post-processing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SvgPostStats {
    pub unique_colors_before: usize,
    pub unique_colors_after: usize,
    pub paths_before: usize,
    pub paths_after: usize,
    pub dropped_micro_paths: usize,
    pub merged_color_swatches: usize,
    pub line_segments: usize,
    pub curve_segments: usize,
    pub promoted_lines: usize,
    pub locked_corners: usize,
    pub nodes: usize,
}

#[derive(Debug, Clone, Copy)]
enum RawSeg {
    Move((f64, f64)),
    Line((f64, f64)),
    Quad((f64, f64), (f64, f64)),
    Cubic((f64, f64), (f64, f64), (f64, f64)),
    Close,
}

#[derive(Debug, Clone)]
struct Subpath {
    segs: Vec<RawSeg>,
    closed: bool,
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
fn rgb_to_oklab(rgb: [u8; 3]) -> [f64; 3] {
    let r = srgb_to_linear(rgb[0]);
    let g = srgb_to_linear(rgb[1]);
    let b = srgb_to_linear(rgb[2]);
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
fn oklab_delta_e(a: [u8; 3], b: [u8; 3]) -> f64 {
    let la = rgb_to_oklab(a);
    let lb = rgb_to_oklab(b);
    ((la[0] - lb[0]).powi(2) + (la[1] - lb[1]).powi(2) + (la[2] - lb[2]).powi(2)).sqrt()
}

fn parse_hex_color(s: &str) -> Option<[u8; 3]> {
    let h = s.trim().strip_prefix('#')?;
    if h.len() != 6 {
        return None;
    }
    Some([
        u8::from_str_radix(&h[0..2], 16).ok()?,
        u8::from_str_radix(&h[2..4], 16).ok()?,
        u8::from_str_radix(&h[4..6], 16).ok()?,
    ])
}

fn format_hex(rgb: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", rgb[0], rgb[1], rgb[2])
}

fn extract_attr<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let needle = format!(r#"{name}=""#);
    let start = tag.find(&needle)? + needle.len();
    let end = tag[start..].find('"')? + start;
    Some(&tag[start..end])
}

fn replace_fill_attr(tag: &str, new_fill: &str) -> String {
    let needle = r#"fill=""#;
    if let Some(pos) = tag.find(needle) {
        let val_start = pos + needle.len();
        if let Some(rel_end) = tag[val_start..].find('"') {
            let mut out = String::with_capacity(tag.len() + 4);
            out.push_str(&tag[..val_start]);
            out.push_str(new_fill);
            out.push_str(&tag[val_start + rel_end..]);
            return out;
        }
    }
    tag.to_string()
}

fn replace_d_attr(tag: &str, new_d: &str) -> String {
    let needle = r#"d=""#;
    if let Some(pos) = tag.find(needle) {
        let val_start = pos + needle.len();
        if let Some(rel_end) = tag[val_start..].find('"') {
            let mut out = String::with_capacity(tag.len() + new_d.len());
            out.push_str(&tag[..val_start]);
            out.push_str(new_d);
            out.push_str(&tag[val_start + rel_end..]);
            return out;
        }
    }
    tag.to_string()
}

fn tokenize_d(d: &str) -> Vec<&str> {
    let bytes = d.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() || b == b',' {
            i += 1;
            continue;
        }
        if b.is_ascii_alphabetic() {
            out.push(&d[i..i + 1]);
            i += 1;
            continue;
        }
        let start = i;
        if b == b'-' || b == b'+' {
            i += 1;
        }
        let mut seen_dot = false;
        while i < bytes.len() {
            let c = bytes[i];
            if c.is_ascii_digit() {
                i += 1;
            } else if c == b'.' && !seen_dot {
                seen_dot = true;
                i += 1;
            } else if (c == b'e' || c == b'E') && i > start {
                i += 1;
                if i < bytes.len() && (bytes[i] == b'-' || bytes[i] == b'+') {
                    i += 1;
                }
            } else {
                break;
            }
        }
        if i > start {
            out.push(&d[start..i]);
        } else {
            i += 1;
        }
    }
    out
}

fn parse_subpaths(d: &str) -> Vec<Subpath> {
    let toks = tokenize_d(d);
    let mut subs = Vec::new();
    let mut cur_sub = Subpath { segs: Vec::new(), closed: false };
    let mut i = 0usize;
    let mut cmd = b'M';
    let mut cur = (0.0f64, 0.0f64);
    let mut start = (0.0f64, 0.0f64);

    let next_f = |toks: &[&str], idx: &mut usize| -> Option<f64> {
        let t = toks.get(*idx)?;
        if t.len() == 1 && t.as_bytes()[0].is_ascii_alphabetic() {
            return None;
        }
        *idx += 1;
        t.parse::<f64>().ok()
    };

    while i < toks.len() {
        let t = toks[i];
        if t.len() == 1 && t.as_bytes()[0].is_ascii_alphabetic() {
            cmd = t.as_bytes()[0];
            i += 1;
            if cmd == b'Z' || cmd == b'z' {
                cur_sub.segs.push(RawSeg::Close);
                cur_sub.closed = true;
                cur = start;
                if !cur_sub.segs.is_empty() {
                    subs.push(cur_sub);
                    cur_sub = Subpath { segs: Vec::new(), closed: false };
                }
                continue;
            }
        }
        match cmd {
            b'M' | b'm' => {
                let (Some(x), Some(y)) = (next_f(&toks, &mut i), next_f(&toks, &mut i)) else { break };
                let p = if cmd == b'm' { (cur.0 + x, cur.1 + y) } else { (x, y) };
                if !cur_sub.segs.is_empty() {
                    subs.push(cur_sub);
                    cur_sub = Subpath { segs: Vec::new(), closed: false };
                }
                cur_sub.segs.push(RawSeg::Move(p));
                cur = p;
                start = p;
                cmd = if cmd == b'm' { b'l' } else { b'L' };
            }
            b'L' | b'l' => {
                let (Some(x), Some(y)) = (next_f(&toks, &mut i), next_f(&toks, &mut i)) else { break };
                let p = if cmd == b'l' { (cur.0 + x, cur.1 + y) } else { (x, y) };
                cur_sub.segs.push(RawSeg::Line(p));
                cur = p;
            }
            b'H' | b'h' => {
                let Some(x) = next_f(&toks, &mut i) else { break };
                let p = (if cmd == b'h' { cur.0 + x } else { x }, cur.1);
                cur_sub.segs.push(RawSeg::Line(p));
                cur = p;
            }
            b'V' | b'v' => {
                let Some(y) = next_f(&toks, &mut i) else { break };
                let p = (cur.0, if cmd == b'v' { cur.1 + y } else { y });
                cur_sub.segs.push(RawSeg::Line(p));
                cur = p;
            }
            b'Q' | b'q' => {
                let (Some(x1), Some(y1), Some(x), Some(y)) = (
                    next_f(&toks, &mut i),
                    next_f(&toks, &mut i),
                    next_f(&toks, &mut i),
                    next_f(&toks, &mut i),
                ) else {
                    break;
                };
                let c = if cmd == b'q' { (cur.0 + x1, cur.1 + y1) } else { (x1, y1) };
                let p = if cmd == b'q' { (cur.0 + x, cur.1 + y) } else { (x, y) };
                cur_sub.segs.push(RawSeg::Quad(c, p));
                cur = p;
            }
            b'C' | b'c' => {
                let (Some(x1), Some(y1), Some(x2), Some(y2), Some(x), Some(y)) = (
                    next_f(&toks, &mut i),
                    next_f(&toks, &mut i),
                    next_f(&toks, &mut i),
                    next_f(&toks, &mut i),
                    next_f(&toks, &mut i),
                    next_f(&toks, &mut i),
                ) else {
                    break;
                };
                let c1 = if cmd == b'c' { (cur.0 + x1, cur.1 + y1) } else { (x1, y1) };
                let c2 = if cmd == b'c' { (cur.0 + x2, cur.1 + y2) } else { (x2, y2) };
                let p = if cmd == b'c' { (cur.0 + x, cur.1 + y) } else { (x, y) };
                cur_sub.segs.push(RawSeg::Cubic(c1, c2, p));
                cur = p;
            }
            _ => return Vec::new(), // Unsupported arc/smooth shorthand -> leave path untouched.
        }
    }
    if !cur_sub.segs.is_empty() {
        subs.push(cur_sub);
    }
    subs
}

#[inline]
fn eval_cubic(p0: (f64, f64), c1: (f64, f64), c2: (f64, f64), p3: (f64, f64), t: f64) -> (f64, f64) {
    let mt = 1.0 - t;
    let (a, b, c, d) = (mt * mt * mt, 3.0 * mt * mt * t, 3.0 * mt * t * t, t * t * t);
    (
        a * p0.0 + b * c1.0 + c * c2.0 + d * p3.0,
        a * p0.1 + b * c1.1 + c * c2.1 + d * p3.1,
    )
}

#[inline]
fn eval_quad(p0: (f64, f64), c: (f64, f64), p2: (f64, f64), t: f64) -> (f64, f64) {
    let mt = 1.0 - t;
    (
        mt * mt * p0.0 + 2.0 * mt * t * c.0 + t * t * p2.0,
        mt * mt * p0.1 + 2.0 * mt * t * c.1 + t * t * p2.1,
    )
}

fn seg_end(seg: RawSeg) -> Option<(f64, f64)> {
    match seg {
        RawSeg::Move(p) | RawSeg::Line(p) | RawSeg::Quad(_, p) | RawSeg::Cubic(_, _, p) => Some(p),
        RawSeg::Close => None,
    }
}

fn sample_seg(start: (f64, f64), seg: RawSeg) -> Vec<(f64, f64)> {
    match seg {
        RawSeg::Line(p) => vec![p],
        RawSeg::Quad(c, p) => (1..=8).map(|k| eval_quad(start, c, p, k as f64 / 8.0)).collect(),
        RawSeg::Cubic(c1, c2, p) => (1..=10).map(|k| eval_cubic(start, c1, c2, p, k as f64 / 10.0)).collect(),
        RawSeg::Move(_) | RawSeg::Close => Vec::new(),
    }
}

fn subpath_area(sub: &Subpath) -> f64 {
    let mut pts = Vec::new();
    let mut cur = (0.0, 0.0);
    for &seg in &sub.segs {
        match seg {
            RawSeg::Move(p) => {
                cur = p;
                pts.push(p);
            }
            RawSeg::Close => break,
            _ => {
                pts.extend(sample_seg(cur, seg));
                if let Some(end) = seg_end(seg) {
                    cur = end;
                }
            }
        }
    }
    if pts.len() < 3 {
        return 0.0;
    }
    let mut area2 = 0.0;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        area2 += a.0 * b.1 - b.0 * a.1;
    }
    (area2 * 0.5).abs()
}

fn total_path_area(subs: &[Subpath]) -> f64 {
    subs.iter().map(subpath_area).sum()
}

#[inline]
fn point_to_line_dist(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let l2 = dx * dx + dy * dy;
    if l2 < 1e-12 {
        return (p.0 - a.0).hypot(p.1 - a.1);
    }
    ((dy * p.0 - dx * p.1 + b.0 * a.1 - b.1 * a.0).abs()) / l2.sqrt()
}

/// Checks if a dense point run fits a straight line under BOTH chord deviation and
/// orthogonal least-squares (PCA) within `tol`, and passes RDP simplification cleanly.
fn is_straight_run(pts: &[(f64, f64)], tol: f64, min_len: f64) -> bool {
    if pts.len() < 2 {
        return false;
    }
    let a = pts[0];
    let b = *pts.last().unwrap();
    let len = (b.0 - a.0).hypot(b.1 - a.1);
    if len < min_len {
        return false;
    }
    // 1) Chord deviation check against exact pinned endpoints.
    let chord_max = pts.iter().map(|&p| point_to_line_dist(p, a, b)).fold(0.0f64, f64::max);
    if chord_max > tol {
        return false;
    }
    // 2) Orthogonal least-squares (PCA) check ensures no subtle S-curve/bulge hides inside tol.
    if pts.len() >= 4 {
        let inv_n = 1.0 / pts.len() as f64;
        let mx = pts.iter().map(|p| p.0).sum::<f64>() * inv_n;
        let my = pts.iter().map(|p| p.1).sum::<f64>() * inv_n;
        let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
        for &(x, y) in pts {
            let dx = x - mx;
            let dy = y - my;
            sxx += dx * dx;
            syy += dy * dy;
            sxy += dx * dy;
        }
        let theta = 0.5 * (2.0 * sxy).atan2(sxx - syy);
        let nx = -theta.sin();
        let ny = theta.cos();
        let ols_max = pts
            .iter()
            .map(|&(x, y)| ((x - mx) * nx + (y - my) * ny).abs())
            .fold(0.0f64, f64::max);
        if ols_max > tol * 0.92 {
            return false;
        }
    }
    // 3) RDP confirmation: simplifies strictly to its 2 endpoints.
    rdp_simplify(pts, tol).len() <= 2
}

fn start_tangent(p0: (f64, f64), seg: RawSeg) -> (f64, f64) {
    let v = match seg {
        RawSeg::Line(p) => (p.0 - p0.0, p.1 - p0.1),
        RawSeg::Quad(c, p) => {
            let d = (c.0 - p0.0, c.1 - p0.1);
            if d.0.hypot(d.1) > 1e-6 { d } else { (p.0 - p0.0, p.1 - p0.1) }
        }
        RawSeg::Cubic(c1, c2, p) => {
            let d1 = (c1.0 - p0.0, c1.1 - p0.1);
            if d1.0.hypot(d1.1) > 1e-6 {
                d1
            } else {
                let d2 = (c2.0 - p0.0, c2.1 - p0.1);
                if d2.0.hypot(d2.1) > 1e-6 { d2 } else { (p.0 - p0.0, p.1 - p0.1) }
            }
        }
        _ => (1.0, 0.0),
    };
    let l = v.0.hypot(v.1);
    if l > 1e-9 { (v.0 / l, v.1 / l) } else { (1.0, 0.0) }
}

fn end_tangent(p0: (f64, f64), seg: RawSeg) -> (f64, f64) {
    let v = match seg {
        RawSeg::Line(p) => (p.0 - p0.0, p.1 - p0.1),
        RawSeg::Quad(c, p) => {
            let d = (p.0 - c.0, p.1 - c.1);
            if d.0.hypot(d.1) > 1e-6 { d } else { (p.0 - p0.0, p.1 - p0.1) }
        }
        RawSeg::Cubic(c1, c2, p) => {
            let d2 = (p.0 - c2.0, p.1 - c2.1);
            if d2.0.hypot(d2.1) > 1e-6 {
                d2
            } else {
                let d1 = (p.0 - c1.0, p.1 - c1.1);
                if d1.0.hypot(d1.1) > 1e-6 { d1 } else { (p.0 - p0.0, p.1 - p0.1) }
            }
        }
        _ => (1.0, 0.0),
    };
    let l = v.0.hypot(v.1);
    if l > 1e-9 { (v.0 / l, v.1 / l) } else { (1.0, 0.0) }
}

fn seg_chord_len(p0: (f64, f64), seg: RawSeg) -> f64 {
    let Some(end) = seg_end(seg) else {
        return 0.0;
    };
    (end.0 - p0.0).hypot(end.1 - p0.1)
}

/// Shaves small collinear micro-thorns (2–3 segment bumps protruding from a straight/gentle
/// flanking edge, such as halftone dots fused onto a hoodie drawstring).
fn shave_collinear_thorns(
    draw: Vec<((f64, f64), RawSeg)>,
    tol: f64,
) -> Vec<((f64, f64), RawSeg)> {
    if draw.len() < 4 {
        return draw;
    }
    let scale = (tol / 0.75).clamp(0.75, 2.5);
    let mut out = Vec::with_capacity(draw.len());
    out.push(draw[0]);
    let mut i = 1usize;
    while i < draw.len() {
        let mut replaced = false;
        let prev = out.last().copied().unwrap();
        let len_in = seg_chord_len(prev.0, prev.1);
        if len_in >= 6.5 * scale {
            for &k in &[2usize, 3usize] {
                if i + k >= draw.len() {
                    continue;
                }
                let next = draw[i + k];
                let len_out = seg_chord_len(next.0, next.1);
                if len_out < 6.5 * scale {
                    continue;
                }
                let t_in = end_tangent(prev.0, prev.1);
                let t_out = start_tangent(next.0, next.1);
                if t_in.0 * t_out.0 + t_in.1 * t_out.1 < 0.90 {
                    continue;
                }
                let p_prev = prev.0;
                let a = draw[i].0;
                let Some(c) = seg_end(draw[i + k - 1].1) else {
                    continue;
                };
                let Some(p_next) = seg_end(next.1) else {
                    continue;
                };
                if point_to_line_dist(a, p_prev, p_next) > 1.6 * scale
                    || point_to_line_dist(c, p_prev, p_next) > 1.6 * scale
                {
                    continue;
                }
                let chord = (c.0 - a.0).hypot(c.1 - a.1);
                if chord > 15.0 * scale {
                    continue;
                }
                let total_len: f64 = draw[i..i + k]
                    .iter()
                    .map(|&(p0, s)| seg_chord_len(p0, s))
                    .sum();
                if total_len > 26.0 * scale {
                    continue;
                }
                let mut max_h = 0.0f64;
                for &(p0, s) in &draw[i..i + k] {
                    for pt in sample_seg(p0, s) {
                        max_h = max_h.max(point_to_line_dist(pt, a, c));
                    }
                }
                if max_h >= 0.45 * scale && max_h <= 5.5 * scale {
                    out.push((a, RawSeg::Line(c)));
                    i += k;
                    replaced = true;
                    break;
                }
            }
        }
        if !replaced {
            out.push(draw[i]);
            i += 1;
        }
    }
    out
}

/// Smooths contiguous runs of alternating sharp micro-segments (`\/\/\/` melted-halftone
/// sawtooth teeth) using `rdp_simplify`, without touching long folds, cuff ribs, smooth
/// curves, or single large spikes (such as hair tips or Godzilla dorsal fins).
fn smooth_alternating_sawtooth(
    draw: Vec<((f64, f64), RawSeg)>,
    tol: f64,
) -> Vec<((f64, f64), RawSeg)> {
    let n = draw.len();
    if n < 3 {
        return draw;
    }
    let scale = (tol / 0.75).clamp(0.75, 2.5);
    let max_seg = 8.5 * scale;
    let lens: Vec<f64> = draw.iter().map(|&(p0, s)| seg_chord_len(p0, s)).collect();
    let mut turns = vec![0.0f64; n];
    for j in 1..n {
        let ta = end_tangent(draw[j - 1].0, draw[j - 1].1);
        let tb = start_tangent(draw[j].0, draw[j].1);
        let cross = ta.0 * tb.1 - ta.1 * tb.0;
        let dot = ta.0 * tb.0 + ta.1 * tb.1;
        turns[j] = cross.atan2(dot).to_degrees();
    }

    let mut out = Vec::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        if lens[i] > max_seg {
            out.push(draw[i]);
            i += 1;
            continue;
        }
        let mut end = i + 1;
        while end < n && lens[end] <= max_seg {
            end += 1;
        }
        // Scan within [i..end) for maximal sub-runs of >=3 segments with alternating sharp turns.
        let mut sub_start = i;
        while sub_start < end {
            let mut sub_end = sub_start + 1;
            let mut saw_alt = false;
            if sub_start + 2 < end {
                let mut k = sub_start + 1;
                while k + 1 < end {
                    let t0 = turns[k];
                    let t1 = turns[k + 1];
                    if t0.abs() >= 28.0 && t1.abs() >= 28.0 && t0 * t1 < 0.0 {
                        saw_alt = true;
                        sub_end = k + 2;
                        k += 1;
                    } else if saw_alt {
                        break;
                    } else {
                        break;
                    }
                }
            }
            if saw_alt && sub_end - sub_start >= 3 {
                let mut pts = Vec::with_capacity(sub_end - sub_start + 1);
                pts.push(draw[sub_start].0);
                for j in sub_start..sub_end {
                    if let Some(p_end) = seg_end(draw[j].1) {
                        pts.push(p_end);
                    }
                }
                let simp = rdp_simplify(&pts, 2.6 * scale);
                if simp.len() >= 2 && simp.len() < pts.len() {
                    for win in simp.windows(2) {
                        out.push((win[0], RawSeg::Line(win[1])));
                    }
                    sub_start = sub_end;
                    continue;
                }
            }
            out.push(draw[sub_start]);
            sub_start += 1;
        }
        i = end;
    }
    out
}

fn promote_subpath(sub: &Subpath, cfg: &SvgPostConfig, stats: &mut SvgPostStats) -> String {
    let Some(RawSeg::Move(start)) = sub.segs.first().copied() else {
        return String::new();
    };
    let mut draw: Vec<((f64, f64), RawSeg)> = Vec::new();
    let mut cur = start;
    for &seg in sub.segs.iter().skip(1) {
        match seg {
            RawSeg::Close => break,
            _ => {
                draw.push((cur, seg));
                if let Some(end) = seg_end(seg) {
                    cur = end;
                }
            }
        }
    }
    if draw.is_empty() {
        return String::new();
    }

    draw = shave_collinear_thorns(draw, cfg.line_fit_tolerance);
    draw = smooth_alternating_sawtooth(draw, cfg.line_fit_tolerance);
    if draw.is_empty() {
        return String::new();
    }

    // 1. Detect hard corners between consecutive segments based on local tangent turn angle.
    let m = draw.len();
    let mut is_corner = vec![false; m + 1];
    is_corner[0] = true;
    is_corner[m] = true;
    for idx in 1..m {
        let (p0_a, sa) = draw[idx - 1];
        let (p0_b, sb) = draw[idx];
        let len_a = seg_chord_len(p0_a, sa);
        let len_b = seg_chord_len(p0_b, sb);
        if len_a <= 5.0 && len_b <= 5.0 {
            if let Some(end_b) = seg_end(sb) {
                if point_to_line_dist(p0_b, p0_a, end_b) <= cfg.line_fit_tolerance {
                    continue;
                }
            }
        }
        let ta = end_tangent(p0_a, sa);
        let tb = start_tangent(p0_b, sb);
        let cross = ta.0 * tb.1 - ta.1 * tb.0;
        let dot = ta.0 * tb.0 + ta.1 * tb.1;
        let deg = cross.atan2(dot).abs().to_degrees();
        if deg >= cfg.corner_angle_deg {
            is_corner[idx] = true;
            stats.locked_corners += 1;
        }
    }

    // 2. Group stretches between locked corners and promote straight stretches to exact `L`.
    let mut out_segs: Vec<RawSeg> = Vec::new();
    let mut seg_start = 0usize;
    while seg_start < m {
        let mut seg_end_idx = seg_start + 1;
        while seg_end_idx < m && !is_corner[seg_end_idx] {
            seg_end_idx += 1;
        }
        let slice = &draw[seg_start..seg_end_idx];
        let run_start = slice[0].0;
        let mut dense = Vec::with_capacity(slice.len() * 10 + 1);
        dense.push(run_start);
        for &(p0, s) in slice {
            dense.extend(sample_seg(p0, s));
        }
        let end_pt = *dense.last().unwrap();
        let chord_len = (end_pt.0 - run_start.0).hypot(end_pt.1 - run_start.1);
        let eff_tol = if chord_len >= 28.0 {
            cfg.line_fit_tolerance
                .max((chord_len * 0.015).min(cfg.line_fit_tolerance * 2.0))
        } else {
            cfg.line_fit_tolerance
        };
        let has_curve = slice.iter().any(|&(_, s)| matches!(s, RawSeg::Cubic(..) | RawSeg::Quad(..)));
        if has_curve && is_straight_run(&dense, eff_tol, cfg.min_line_len) {
            out_segs.push(RawSeg::Line(end_pt));
            stats.promoted_lines += 1;
        } else {
            // Even inside a curved stretch, snap any single nearly-straight cubic/quad to exact `L`.
            for &(p0, s) in slice {
                match s {
                    RawSeg::Cubic(c1, c2, p) => {
                        let d1 = point_to_line_dist(c1, p0, p);
                        let d2 = point_to_line_dist(c2, p0, p);
                        if d1 <= cfg.line_fit_tolerance * 0.48 && d2 <= cfg.line_fit_tolerance * 0.48 {
                            out_segs.push(RawSeg::Line(p));
                            stats.promoted_lines += 1;
                        } else {
                            out_segs.push(s);
                        }
                    }
                    RawSeg::Quad(c, p) => {
                        if point_to_line_dist(c, p0, p) <= cfg.line_fit_tolerance * 0.48 {
                            out_segs.push(RawSeg::Line(p));
                            stats.promoted_lines += 1;
                        } else {
                            out_segs.push(s);
                        }
                    }
                    other => out_segs.push(other),
                }
            }
        }
        seg_start = seg_end_idx;
    }

    // 3. Merge collinear consecutive `L` commands.
    let mut merged: Vec<RawSeg> = Vec::with_capacity(out_segs.len());
    let mut p_cur = start;
    for s in out_segs {
        if let RawSeg::Line(next_pt) = s {
            if let Some(RawSeg::Line(prev_end)) = merged.last().copied() {
                let prev_start = if merged.len() == 1 {
                    start
                } else {
                    seg_end(merged[merged.len() - 2]).unwrap_or(start)
                };
                if point_to_line_dist(prev_end, prev_start, next_pt) <= cfg.line_fit_tolerance * 0.40 {
                    let v1 = (prev_end.0 - prev_start.0, prev_end.1 - prev_start.1);
                    let v2 = (next_pt.0 - prev_end.0, next_pt.1 - prev_end.1);
                    if v1.0 * v2.0 + v1.1 * v2.1 > 0.0 {
                        *merged.last_mut().unwrap() = RawSeg::Line(next_pt);
                        p_cur = next_pt;
                        continue;
                    }
                }
            }
            if (next_pt.0 - p_cur.0).hypot(next_pt.1 - p_cur.1) <= 0.02 {
                continue;
            }
            merged.push(RawSeg::Line(next_pt));
            p_cur = next_pt;
        } else {
            merged.push(s);
            if let Some(end) = seg_end(s) {
                p_cur = end;
            }
        }
    }

    let mut d = String::new();
    let _ = write!(d, "M{} {}", fmt_n(start.0), fmt_n(start.1));
    stats.nodes += 1;
    for s in merged {
        match s {
            RawSeg::Line(p) => {
                if sub.closed && (p.0 - start.0).hypot(p.1 - start.1) <= 0.05 {
                    continue;
                }
                let _ = write!(d, " L{} {}", fmt_n(p.0), fmt_n(p.1));
                stats.line_segments += 1;
                stats.nodes += 1;
            }
            RawSeg::Quad(c, p) => {
                let _ = write!(d, " Q{} {} {} {}", fmt_n(c.0), fmt_n(c.1), fmt_n(p.0), fmt_n(p.1));
                stats.curve_segments += 1;
                stats.nodes += 1;
            }
            RawSeg::Cubic(c1, c2, p) => {
                let _ = write!(
                    d,
                    " C{} {} {} {} {} {}",
                    fmt_n(c1.0),
                    fmt_n(c1.1),
                    fmt_n(c2.0),
                    fmt_n(c2.1),
                    fmt_n(p.0),
                    fmt_n(p.1)
                );
                stats.curve_segments += 1;
                stats.nodes += 1;
            }
            RawSeg::Move(_) | RawSeg::Close => {}
        }
    }
    if sub.closed {
        d.push('Z');
    }
    d
}

fn fmt_n(v: f64) -> String {
    let r = (v * 100.0).round() / 100.0;
    let c = if r == -0.0 { 0.0 } else { r };
    if (c - c.round()).abs() < 1e-6 {
        format!("{}", c.round() as i64)
    } else {
        let s = format!("{c:.2}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// Counts `L`, `C`/`Q`, and vertex nodes plus unique hex `fill` colors in any SVG string.
pub fn inspect_svg_stats(svg: &str) -> SvgPostStats {
    let mut stats = SvgPostStats::default();
    let mut colors: HashMap<String, usize> = HashMap::new();
    let mut rest = svg;
    while let Some(pos) = rest.find('<') {
        let after = &rest[pos..];
        let Some(end) = after.find('>') else { break };
        let tag = &after[..=end];
        if tag.starts_with("<path ") {
            stats.paths_before += 1;
            if let Some(fill) = extract_attr(tag, "fill") {
                if fill.starts_with('#') {
                    *colors.entry(fill.to_ascii_lowercase()).or_insert(0) += 1;
                }
            }
            if let Some(d) = extract_attr(tag, "d") {
                for b in d.bytes() {
                    match b {
                        b'L' | b'H' | b'V' => {
                            stats.line_segments += 1;
                            stats.nodes += 1;
                        }
                        b'C' | b'Q' => {
                            stats.curve_segments += 1;
                            stats.nodes += 1;
                        }
                        b'M' => stats.nodes += 1,
                        _ => {}
                    }
                }
            }
        } else if tag.starts_with("<circle ")
            || tag.starts_with("<ellipse ")
            || tag.starts_with("<rect ")
            || tag.starts_with("<polygon ")
        {
            if let Some(fill) = extract_attr(tag, "fill") {
                if fill.starts_with('#') {
                    *colors.entry(fill.to_ascii_lowercase()).or_insert(0) += 1;
                }
            }
        }
        rest = &after[end + 1..];
    }
    stats.unique_colors_before = colors.len();
    stats.unique_colors_after = colors.len();
    stats.paths_after = stats.paths_before;
    stats
}

/// Runs SVG post-processing:
/// 1. Drops micro-speck `<path>` elements with area `< min_path_area`,
/// 2. Merges near-identical `fill` colors by OKLab ΔE (dominant area color wins),
/// 3. Detects sharp corners and promotes straight stretches between corners to pure `L`.
pub fn optimize_svg_geometry_and_colors(svg: &str, cfg: &SvgPostConfig) -> (String, SvgPostStats) {
    let mut stats = SvgPostStats::default();
    let mut color_area: HashMap<[u8; 3], f64> = HashMap::new();

    // Pass 1: collect total area per hex fill color across surviving <path> & shape tags.
    let mut rest = svg;
    while let Some(pos) = rest.find('<') {
        let after = &rest[pos..];
        let Some(end) = after.find('>') else { break };
        let tag = &after[..=end];
        if tag.starts_with("<path ") && tag.contains("/>") {
            let area = extract_attr(tag, "d")
                .map(parse_subpaths)
                .map(|s| total_path_area(&s))
                .unwrap_or(0.0);
            if let Some(rgb) = extract_attr(tag, "fill").and_then(parse_hex_color) {
                *color_area.entry(rgb).or_insert(0.0) += area.max(1.0);
            }
        } else if (tag.starts_with("<circle ")
            || tag.starts_with("<ellipse ")
            || tag.starts_with("<rect ")
            || tag.starts_with("<polygon "))
            && tag.contains("/>")
        {
            if let Some(rgb) = extract_attr(tag, "fill").and_then(parse_hex_color) {
                *color_area.entry(rgb).or_insert(0.0) += 500.0;
            }
        }
        rest = &after[end + 1..];
    }

    stats.unique_colors_before = color_area.len();
    let mut ranked: Vec<([u8; 3], f64)> = color_area.into_iter().collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    // Build canonical OKLab merge map (dominant colors win).
    let mut canon: Vec<[u8; 3]> = Vec::new();
    let mut remap: HashMap<[u8; 3], [u8; 3]> = HashMap::new();
    for (rgb, _) in ranked {
        if cfg.merge_color_delta_e > 0.0 {
            if let Some(&target) = canon.iter().find(|&&c| oklab_delta_e(c, rgb) <= cfg.merge_color_delta_e) {
                remap.insert(rgb, target);
                stats.merged_color_swatches += 1;
                continue;
            }
        }
        canon.push(rgb);
        remap.insert(rgb, rgb);
    }

    // Pass 2: rewrite SVG tags cleanly.
    let mut out = String::with_capacity(svg.len());
    let mut final_colors: HashMap<[u8; 3], usize> = HashMap::new();
    rest = svg;
    while let Some(pos) = rest.find('<') {
        out.push_str(&rest[..pos]);
        let after = &rest[pos..];
        let Some(end) = after.find('>') else {
            out.push_str(after);
            rest = "";
            break;
        };
        let tag = &after[..=end];
        if tag.starts_with("<path ") && tag.ends_with("/>") {
            stats.paths_before += 1;
            let has_stroke = extract_attr(tag, "stroke").is_some();
            let d_opt = extract_attr(tag, "d");
            let subs = d_opt.map(parse_subpaths).unwrap_or_default();
            let area = total_path_area(&subs);
            if !has_stroke && !subs.is_empty() && area > 0.0 && area < cfg.min_path_area {
                stats.dropped_micro_paths += 1;
                rest = &after[end + 1..];
                continue;
            }
            let mut updated = tag.to_string();
            if let Some(fill_rgb) = extract_attr(tag, "fill").and_then(parse_hex_color) {
                let target = remap.get(&fill_rgb).copied().unwrap_or(fill_rgb);
                *final_colors.entry(target).or_insert(0) += 1;
                if target != fill_rgb {
                    updated = replace_fill_attr(&updated, &format_hex(target));
                }
            }
            if !subs.is_empty() {
                let mut rebuilt_d = String::new();
                for sub in &subs {
                    let s = promote_subpath(sub, cfg, &mut stats);
                    if !s.is_empty() {
                        if !rebuilt_d.is_empty() {
                            rebuilt_d.push(' ');
                        }
                        rebuilt_d.push_str(&s);
                    }
                }
                if !rebuilt_d.is_empty() {
                    updated = replace_d_attr(&updated, &rebuilt_d);
                }
            }
            stats.paths_after += 1;
            out.push_str(&updated);
        } else if (tag.starts_with("<circle ")
            || tag.starts_with("<ellipse ")
            || tag.starts_with("<rect ")
            || tag.starts_with("<polygon "))
            && tag.ends_with("/>")
        {
            let mut updated = tag.to_string();
            if let Some(fill_rgb) = extract_attr(tag, "fill").and_then(parse_hex_color) {
                let target = remap.get(&fill_rgb).copied().unwrap_or(fill_rgb);
                *final_colors.entry(target).or_insert(0) += 1;
                if target != fill_rgb {
                    updated = replace_fill_attr(&updated, &format_hex(target));
                }
            }
            out.push_str(&updated);
        } else {
            out.push_str(tag);
        }
        rest = &after[end + 1..];
    }
    out.push_str(rest);
    stats.unique_colors_after = final_colors.len();
    (out, stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn promotes_wobbly_diagonal_cubic_to_straight_line_and_locks_box_corners() {
        // Wobbly diagonal edge + sharp 90° box corner + tiny micro-speck + near-duplicate orange.
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 100"><path d="M10 10 C25 10.6 40 9.4 55 10 L55 55 L10 55Z" fill="#f08020"/><path d="M12 12 L14 12 L14 14 L12 14Z" fill="#f18322"/></svg>"##;
        let (out, stats) = optimize_svg_geometry_and_colors(svg, &SvgPostConfig::default());
        assert_eq!(stats.dropped_micro_paths, 1, "4px² micro speck must be removed");
        assert_eq!(stats.unique_colors_before, 2);
        assert_eq!(stats.unique_colors_after, 1, "near-identical oranges must merge via OKLab ΔE");
        assert!(stats.promoted_lines >= 1, "wobbly top edge must be promoted to pure L");
        assert!(out.contains("L55 10") && !out.contains("C25"), "got: {out}");
    }

    #[test]
    fn shaves_collinear_micro_thorn_off_straight_drawstring_edge() {
        // Straight vertical edge y=0..100 with a 3px triangular thorn jutting out at y=45..52.
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" width="120" height="120" viewBox="0 0 120 120"><path d="M50 0 L50 45 L53 48.5 L50 52 L50 100 L60 100 L60 0Z" fill="#101010"/></svg>"##;
        let cfg = SvgPostConfig {
            line_fit_tolerance: 0.75,
            min_line_len: 4.0,
            ..SvgPostConfig::default()
        };
        let (out, _stats) = optimize_svg_geometry_and_colors(svg, &cfg);
        assert!(
            !out.contains("53 ") && !out.contains("L53"),
            "3px micro-thorn along drawstring edge must be shaved cleanly, got: {out}"
        );
        assert!(out.contains("L50 100"), "straight vertical edge must stay clean, got: {out}");
    }

    #[test]
    fn smooths_alternating_halftone_sawtooth_without_touching_large_spike() {
        // Alternating 4px sawtooth (x=10..30) followed by a large 20px intentional spike (x=50..60).
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" width="120" height="120" viewBox="0 0 120 120"><path d="M0 50 L10 50 L13 47.5 L16 50 L19 47.5 L22 50 L25 47.5 L28 50 L50 50 L55 30 L60 50 L100 50 L100 90 L0 90Z" fill="#080808"/></svg>"##;
        let cfg = SvgPostConfig {
            line_fit_tolerance: 0.75,
            min_line_len: 4.0,
            ..SvgPostConfig::default()
        };
        let (out, _stats) = optimize_svg_geometry_and_colors(svg, &cfg);
        assert!(
            !out.contains("47.5"),
            "alternating melted-halftone sawtooth must be smoothed out, got: {out}"
        );
        assert!(
            out.contains("55 30"),
            "large 20px intentional spike must remain intact, got: {out}"
        );
    }

    #[test]
    fn preserves_clean_circle_and_short_curves() {
        // Quarter-circle arc and smooth cubic should not collapse into straight diagonal chords.
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" width="120" height="120" viewBox="0 0 120 120"><path d="M60 10 C87.6 10 110 32.4 110 60 C110 87.6 87.6 110 60 110 C32.4 110 10 87.6 10 60 C10 32.4 32.4 10 60 10Z" fill="#306090"/></svg>"##;
        let cfg = SvgPostConfig {
            line_fit_tolerance: 0.75,
            min_line_len: 4.0,
            ..SvgPostConfig::default()
        };
        let (out, stats) = optimize_svg_geometry_and_colors(svg, &cfg);
        assert_eq!(stats.promoted_lines, 0, "circle arcs must stay curved");
        assert!(out.contains('C'), "circle must retain cubic commands, got: {out}");
    }
}
