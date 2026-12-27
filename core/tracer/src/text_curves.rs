//! Pure `<path>` Bézier curve emitter for verified OCR text replacements.
//!
//! Enforces the project rule that OCR output MUST ALWAYS be vector curves
//! (`<path d="...">`), **never** SVG `<text>` elements. Regions that fail the
//! 3-Gate Font Match Guard are left untouched so the normal tracer converts
//! their authentic glyph pixels.

use std::fmt::Write as _;

/// One drawing command in a verified glyph outline (in SVG document coordinates).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CurveCmd {
    MoveTo(f64, f64),
    LineTo(f64, f64),
    QuadTo { cx: f64, cy: f64, x: f64, y: f64 },
    CubicTo { cx1: f64, cy1: f64, cx2: f64, cy2: f64, x: f64, y: f64 },
    Close,
}

/// One verified OCR word/line converted strictly into `<path>` Bézier contours.
#[derive(Debug, Clone)]
pub struct TextCurvePath {
    pub fill_hex: String,
    pub commands: Vec<CurveCmd>,
    pub source_text: String,
}

impl TextCurvePath {
    /// Serializes glyph outline commands into an SVG `d="..."` path string.
    pub fn to_svg_d(&self) -> String {
        let mut d = String::with_capacity(self.commands.len() * 18);
        for cmd in &self.commands {
            match *cmd {
                CurveCmd::MoveTo(x, y) => {
                    let _ = write!(d, "M{x:.2} {y:.2} ");
                }
                CurveCmd::LineTo(x, y) => {
                    let _ = write!(d, "L{x:.2} {y:.2} ");
                }
                CurveCmd::QuadTo { cx, cy, x, y } => {
                    let _ = write!(d, "Q{cx:.2} {cy:.2} {x:.2} {y:.2} ");
                }
                CurveCmd::CubicTo {
                    cx1,
                    cy1,
                    cx2,
                    cy2,
                    x,
                    y,
                } => {
                    let _ = write!(d, "C{cx1:.2} {cy1:.2} {cx2:.2} {cy2:.2} {x:.2} {y:.2} ");
                }
                CurveCmd::Close => {
                    d.push_str("Z ");
                }
            }
        }
        d.trim_end().to_string()
    }
}

/// Builds a `<g id="TeksKurva">...</g>` SVG fragment containing ONLY `<path>` elements.
/// Returns an empty string if `paths` is empty.
pub fn render_text_curves_group(paths: &[TextCurvePath]) -> String {
    let mut inner = String::new();
    for item in paths {
        let d = item.to_svg_d();
        if d.is_empty() {
            continue;
        }
        let fill = sanitize_hex(&item.fill_hex);
        let _ = write!(inner, r#"<path fill="{fill}" d="{d}"/>"#);
    }
    if inner.is_empty() {
        String::new()
    } else {
        format!(r#"<g id="TeksKurva">{inner}</g>"#)
    }
}

/// Injects verified `<g id="TeksKurva">` `<path>` elements directly before `</svg>`.
/// Guarantees zero `<text>` tags are introduced.
pub fn append_text_curves_to_svg(svg: &str, paths: &[TextCurvePath]) -> String {
    let group = render_text_curves_group(paths);
    if group.is_empty() {
        return svg.to_string();
    }
    if let Some(pos) = svg.rfind("</svg>") {
        let mut out = String::with_capacity(svg.len() + group.len());
        out.push_str(&svg[..pos]);
        out.push_str(&group);
        out.push_str(&svg[pos..]);
        out
    } else {
        svg.to_string()
    }
}

fn sanitize_hex(raw: &str) -> &str {
    if raw.len() == 7
        && raw.starts_with('#')
        && raw.bytes().skip(1).all(|b| b.is_ascii_hexdigit())
    {
        raw
    } else {
        "#000000"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_pure_path_curves_without_any_text_tag() {
        let glyph = TextCurvePath {
            fill_hex: "#f9d865".to_string(),
            source_text: "A".to_string(),
            commands: vec![
                CurveCmd::MoveTo(10.0, 40.0),
                CurveCmd::LineTo(20.0, 10.0),
                CurveCmd::QuadTo {
                    cx: 25.0,
                    cy: 5.0,
                    x: 30.0,
                    y: 10.0,
                },
                CurveCmd::LineTo(40.0, 40.0),
                CurveCmd::Close,
            ],
        };
        let base_svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="60" height="50"></svg>"#;
        let out = append_text_curves_to_svg(base_svg, &[glyph]);
        assert!(out.contains(r#"<g id="TeksKurva">"#));
        assert!(out.contains(r##"<path fill="#f9d865" d="M10.00 40.00 L20.00 10.00 Q25.00 5.00 30.00 10.00 L40.00 40.00 Z"/>"##));
        assert!(!out.contains("<text"), "OCR curves must never emit <text> elements");
    }
}
