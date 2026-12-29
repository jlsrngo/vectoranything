//! Pure SVG serializer for `trace::TraceResult`.

use std::collections::HashMap;
use std::fmt::Write as _;

use geom::{PathData, PathEl};
use trace::{SeamFills, TraceResult, TracedGradient, TracedShape};

use crate::{PaletteSwatch, TraceOutput};

/// Serializes a `TraceResult` into a standalone pure SVG document (no `<image>`).
#[allow(dead_code)]
pub fn serialize(result: &TraceResult, width: u32, height: u32, transparent: bool) -> TraceOutput {
    serialize_with_seams(result, None, width, height, transparent)
}

/// Serializes a `TraceResult` with optional [`SeamFills`] under-strokes so abutting shared-seam
/// paths never display anti-aliased hairline gaps when zoomed in.
pub fn serialize_with_seams(
    result: &TraceResult,
    seams: Option<&SeamFills>,
    width: u32,
    height: u32,
    transparent: bool,
) -> TraceOutput {
    let mut defs = String::new();
    let mut color_pixels: HashMap<[u8; 3], usize> = HashMap::new();
    let mut total_pixels: usize = 0;
    let mut grad_id = 0usize;

    let mut seam_layer = String::new();
    if let Some(sf) = seams.filter(|s| !s.strokes.is_empty()) {
        let clip_d = path_to_d(&sf.clip);
        let has_clip = !clip_d.is_empty();
        if has_clip {
            let _ = write!(defs, r#"<clipPath id="va-seam-clip"><path d="{clip_d}"/></clipPath>"#);
            seam_layer.push_str(r#"<g id="SeamFills" clip-path="url(#va-seam-clip)">"#);
        } else {
            seam_layer.push_str(r#"<g id="SeamFills">"#);
        }
        for sp in &sf.strokes {
            let d = path_to_d(&sp.path);
            if d.is_empty() {
                continue;
            }
            let stroke_attr = if let Some(grad) = &sp.gradient {
                grad_id += 1;
                let id = format!("va-sg{grad_id}");
                write_gradient_def(&mut defs, &id, grad);
                format!("url(#{id})")
            } else {
                hex_color(sp.color)
            };
            let sw = sp.stroke.unwrap_or(1.5).max(0.5);
            let _ = write!(
                seam_layer,
                r#"<path d="{d}" fill="none" stroke="{stroke_attr}" stroke-width="{}" stroke-linecap="round" stroke-linejoin="round"/>"#,
                fmt_num(sw)
            );
        }
        seam_layer.push_str("</g>");
    }

    let mut elements: Vec<String> = Vec::with_capacity(result.paths.len());
    for tp in &result.paths {
        *color_pixels.entry(tp.color).or_default() += tp.pixels;
        total_pixels += tp.pixels;

        let fill_attr = if let Some(grad) = &tp.gradient {
            grad_id += 1;
            let id = format!("va-g{grad_id}");
            write_gradient_def(&mut defs, &id, grad);
            format!("url(#{id})")
        } else {
            hex_color(tp.color)
        };

        let mut el = String::new();
        if let Some(stroke_w) = tp.stroke {
            let d = path_to_d(&tp.path);
            if !d.is_empty() {
                let cap = if tp.square_caps { "square" } else { "round" };
                let _ = write!(
                    el,
                    r#"<path d="{d}" fill="none" stroke="{}" stroke-width="{}" stroke-linecap="{cap}" stroke-linejoin="round"/>"#,
                    hex_color(tp.color),
                    fmt_num(stroke_w.max(0.25))
                );
            }
            elements.push(el);
            continue;
        }

        if let Some(shape) = tp.shape {
            if write_shape(&mut el, shape, &fill_attr) {
                elements.push(el);
                continue;
            }
        }

        let d = path_to_d(&tp.path);
        if !d.is_empty() {
            let _ = write!(el, r#"<path d="{d}" fill="{fill_attr}"/>"#);
        }
        elements.push(el);
    }

    let mut body = String::new();
    let has_groups = result.parents.len() == result.paths.len()
        && result.parents.iter().any(Option::is_some);
    if has_groups {
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); result.paths.len()];
        let mut roots: Vec<usize> = Vec::new();
        for (i, &parent) in result.parents.iter().enumerate() {
            if let Some(p) = parent.filter(|&p| p < result.paths.len() && p != i) {
                children[p].push(i);
            } else {
                roots.push(i);
            }
        }
        let mut visited = vec![false; result.paths.len()];
        for root in roots {
            emit_grouped(root, &elements, &children, &mut visited, &mut body);
        }
        // Guard against any hypothetical cycle in parents.
        for i in 0..result.paths.len() {
            if !visited[i] {
                body.push_str(&elements[i]);
            }
        }
    } else {
        for el in &elements {
            body.push_str(el);
        }
    }

    let mut svg = String::with_capacity(defs.len() + seam_layer.len() + body.len() + 160);
    let _ = write!(
        svg,
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">"#
    );
    if !defs.is_empty() {
        let _ = write!(svg, "<defs>{defs}</defs>");
    }
    if !seam_layer.is_empty() {
        svg.push_str(&seam_layer);
    }
    svg.push_str(&body);
    svg.push_str("</svg>");

    let mut palette_entries: Vec<([u8; 3], usize)> = color_pixels.into_iter().collect();
    palette_entries.sort_by(|a, b| b.1.cmp(&a.1));
    let palette: Vec<PaletteSwatch> = palette_entries
        .iter()
        .map(|&(rgb, px)| PaletteSwatch {
            hex: hex_color(rgb),
            pct: if total_pixels > 0 {
                (px as f64 / total_pixels as f64) * 100.0
            } else {
                0.0
            },
        })
        .collect();

    let shapes = result.paths.len();
    let paths = result.paths.iter().map(|p| p.path.subpaths.len().max(1)).sum();
    let bytes = svg.len();

    TraceOutput {
        svg,
        width,
        height,
        colors: palette.len(),
        paths,
        shapes,
        bytes,
        transparent,
        palette,
    }
}

fn emit_grouped(
    idx: usize,
    elements: &[String],
    children: &[Vec<usize>],
    visited: &mut [bool],
    out: &mut String,
) {
    if visited[idx] {
        return;
    }
    visited[idx] = true;
    let kids = &children[idx];
    if kids.is_empty() {
        out.push_str(&elements[idx]);
        return;
    }
    out.push_str("<g>");
    out.push_str(&elements[idx]);
    for &c in kids {
        emit_grouped(c, elements, children, visited, out);
    }
    out.push_str("</g>");
}

fn write_gradient_def(out: &mut String, id: &str, grad: &TracedGradient) {
    let _ = write!(
        out,
        r#"<linearGradient id="{id}" gradientUnits="userSpaceOnUse" x1="{}" y1="{}" x2="{}" y2="{}">"#,
        fmt_num(grad.start.x),
        fmt_num(grad.start.y),
        fmt_num(grad.end.x),
        fmt_num(grad.end.y)
    );
    for &(offset, rgb) in &grad.stops {
        let _ = write!(
            out,
            r#"<stop offset="{}" stop-color="{}"/>"#,
            fmt_num(offset.clamp(0.0, 1.0)),
            hex_color(rgb)
        );
    }
    out.push_str("</linearGradient>");
}

fn write_shape(out: &mut String, shape: TracedShape, fill: &str) -> bool {
    match shape {
        TracedShape::Rectangle { center, width, height, radius, rotation } => {
            if !center.x.is_finite() || !center.y.is_finite() || width <= 0.0 || height <= 0.0 {
                return false;
            }
            let x = center.x - width * 0.5;
            let y = center.y - height * 0.5;
            let rx = if radius > 0.0 {
                format!(r#" rx="{}" ry="{}""#, fmt_num(radius), fmt_num(radius))
            } else {
                String::new()
            };
            let tr = if rotation.abs() > 0.05 {
                format!(
                    r#" transform="rotate({} {} {})""#,
                    fmt_num(rotation),
                    fmt_num(center.x),
                    fmt_num(center.y)
                )
            } else {
                String::new()
            };
            let _ = write!(
                out,
                r#"<rect x="{}" y="{}" width="{}" height="{}"{rx}{tr} fill="{fill}"/>"#,
                fmt_num(x),
                fmt_num(y),
                fmt_num(width),
                fmt_num(height)
            );
            true
        }
        TracedShape::Ellipse { center, rx, ry, rotation } => {
            if !center.x.is_finite() || !center.y.is_finite() || rx <= 0.0 || ry <= 0.0 {
                return false;
            }
            if (rx - ry).abs() <= 0.05 && rotation.abs() <= 0.05 {
                let _ = write!(
                    out,
                    r#"<circle cx="{}" cy="{}" r="{}" fill="{fill}"/>"#,
                    fmt_num(center.x),
                    fmt_num(center.y),
                    fmt_num((rx + ry) * 0.5)
                );
            } else {
                let tr = if rotation.abs() > 0.05 {
                    format!(
                        r#" transform="rotate({} {} {})""#,
                        fmt_num(rotation),
                        fmt_num(center.x),
                        fmt_num(center.y)
                    )
                } else {
                    String::new()
                };
                let _ = write!(
                    out,
                    r#"<ellipse cx="{}" cy="{}" rx="{}" ry="{}"{tr} fill="{fill}"/>"#,
                    fmt_num(center.x),
                    fmt_num(center.y),
                    fmt_num(rx),
                    fmt_num(ry)
                );
            }
            true
        }
        TracedShape::Polygon { center, radius, sides, rotation } => {
            if sides < 3 || radius <= 0.0 || !center.x.is_finite() || !center.y.is_finite() {
                return false;
            }
            let mut pts = String::new();
            for i in 0..sides {
                let angle = (rotation - 90.0).to_radians()
                    + (i as f64) * std::f64::consts::TAU / (sides as f64);
                let px = center.x + radius * angle.cos();
                let py = center.y + radius * angle.sin();
                if i > 0 {
                    pts.push(' ');
                }
                let _ = write!(pts, "{},{}", fmt_num(px), fmt_num(py));
            }
            let _ = write!(out, r#"<polygon points="{pts}" fill="{fill}"/>"#);
            true
        }
    }
}

fn path_to_d(path: &PathData) -> String {
    let mut out = String::new();
    let mut cur = geom::Point::ZERO;
    let mut start = geom::Point::ZERO;
    let bez = path.to_bezpath();
    let elements = bez.elements();
    for (i, el) in elements.iter().enumerate() {
        match *el {
            PathEl::MoveTo(p) => {
                if !out.is_empty() {
                    out.push(' ');
                }
                let _ = write!(out, "M{} {}", fmt_num(p.x), fmt_num(p.y));
                cur = p;
                start = p;
            }
            PathEl::LineTo(p) => {
                // Skip zero-length moves and redundant closing lines directly before `Z`.
                if points_close(cur, p) || (tail_closes_at_start(&elements[i + 1..], start) && points_close(p, start)) {
                    cur = p;
                    continue;
                }
                let _ = write!(out, " L{} {}", fmt_num(p.x), fmt_num(p.y));
                cur = p;
            }
            PathEl::QuadTo(c, p) => {
                if point_line_dist(c, cur, p) <= 0.05 {
                    if !points_close(cur, p) && !(tail_closes_at_start(&elements[i + 1..], start) && points_close(p, start)) {
                        let _ = write!(out, " L{} {}", fmt_num(p.x), fmt_num(p.y));
                    }
                } else {
                    let _ = write!(
                        out,
                        " Q{} {} {} {}",
                        fmt_num(c.x),
                        fmt_num(c.y),
                        fmt_num(p.x),
                        fmt_num(p.y)
                    );
                }
                cur = p;
            }
            PathEl::CurveTo(c1, c2, p) => {
                // Convert virtually straight cubics into crisp SVG line segments.
                if point_line_dist(c1, cur, p) <= 0.05 && point_line_dist(c2, cur, p) <= 0.05 {
                    if !points_close(cur, p) && !(tail_closes_at_start(&elements[i + 1..], start) && points_close(p, start)) {
                        let _ = write!(out, " L{} {}", fmt_num(p.x), fmt_num(p.y));
                    }
                } else {
                    let _ = write!(
                        out,
                        " C{} {} {} {} {} {}",
                        fmt_num(c1.x),
                        fmt_num(c1.y),
                        fmt_num(c2.x),
                        fmt_num(c2.y),
                        fmt_num(p.x),
                        fmt_num(p.y)
                    );
                }
                cur = p;
            }
            PathEl::ClosePath => {
                out.push('Z');
                cur = start;
            }
        }
    }
    out
}

fn points_close(a: geom::Point, b: geom::Point) -> bool {
    (a.x - b.x).abs() <= 0.01 && (a.y - b.y).abs() <= 0.01
}

/// True when `rest` reaches `ClosePath` with only zero-length moves at `start`.
fn tail_closes_at_start(rest: &[PathEl], start: geom::Point) -> bool {
    for el in rest {
        match *el {
            PathEl::ClosePath => return true,
            PathEl::LineTo(p) if points_close(p, start) => continue,
            _ => return false,
        }
    }
    false
}

fn point_line_dist(p: geom::Point, a: geom::Point, b: geom::Point) -> f64 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let len_sq = dx * dx + dy * dy;
    if len_sq <= 1e-12 {
        return ((p.x - a.x).powi(2) + (p.y - a.y).powi(2)).sqrt();
    }
    ((dy * p.x - dx * p.y + b.x * a.y - b.y * a.x).abs()) / len_sq.sqrt()
}

fn hex_color(rgb: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", rgb[0], rgb[1], rgb[2])
}

fn fmt_num(v: f64) -> String {
    if !v.is_finite() {
        return "0".to_string();
    }
    let rounded = (v * 100.0).round() / 100.0;
    let clean = if rounded == -0.0 { 0.0 } else { rounded };
    if (clean - clean.round()).abs() < 1e-6 {
        format!("{}", clean.round() as i64)
    } else {
        let s = format!("{clean:.2}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use geom::{Point, SubPath};

    #[test]
    fn drops_redundant_closing_line_and_duplicate_points() {
        let sp = SubPath::polyline(
            &[
                Point::new(0.0, 0.0),
                Point::new(10.0, 0.0),
                Point::new(10.0, 0.0),
                Point::new(10.0, 10.0),
                Point::new(0.0, 0.0),
            ],
            true,
        );
        let d = path_to_d(&PathData { subpaths: vec![sp] });
        assert_eq!(d, "M0 0 L10 0 L10 10Z");
    }

    #[test]
    fn emits_clipped_seam_fills_under_paths() {
        let mut r = TraceResult::default();
        let rect = PathData {
            subpaths: vec![SubPath::polyline(
                &[
                    Point::new(0.0, 0.0),
                    Point::new(20.0, 0.0),
                    Point::new(20.0, 20.0),
                    Point::new(0.0, 20.0),
                ],
                true,
            )],
        };
        r.paths.push(trace::TracedPath {
            path: rect.clone(),
            color: [228, 78, 42],
            pixels: 400,
            stroke: None,
            widths: Vec::new(),
            shape: None,
            gradient: None,
            square_caps: false,
        });
        let seams = SeamFills {
            strokes: vec![trace::TracedPath {
                path: PathData {
                    subpaths: vec![SubPath::polyline(
                        &[Point::new(20.0, 0.0), Point::new(20.0, 20.0)],
                        false,
                    )],
                },
                color: [228, 78, 42],
                pixels: 0,
                stroke: Some(1.5),
                widths: Vec::new(),
                shape: None,
                gradient: None,
                square_caps: false,
            }],
            clip: rect,
        };
        let out = serialize_with_seams(&r, Some(&seams), 40, 20, false);
        let seam_pos = out
            .svg
            .find(r#"<g id="SeamFills" clip-path="url(#va-seam-clip)">"#)
            .expect("SeamFills");
        let fill_pos = out.svg.find(r##"fill="#e44e2a""##).expect("fill path");
        assert!(out.svg.contains(r#"<clipPath id="va-seam-clip">"#));
        assert!(seam_pos < fill_pos, "SeamFills must render underneath filled paths");
        let plain = serialize(&r, 40, 20, false);
        assert!(!plain.svg.contains("SeamFills"));
    }
}
