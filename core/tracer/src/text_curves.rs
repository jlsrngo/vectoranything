//! OCR SVG emitter supporting both pure `<path>` Bézier curves and guarded `<text>` elements.
//!
//! - [`OcrOutputMode::Curve`] (default): emits ONLY `<path d="...">` elements inside
//!   `<g id="TeksKurva">` — **zero** `<text>` tags.
//! - [`OcrOutputMode::Text`]: emits XML-escaped `<text>` elements inside `<g id="Teks">`
//!   preserving exact `font-weight` (`bold`/`normal`) and `font-style` (`italic`/`normal`)
//!   verified by `FontDNA-V2`. Regions that fail confidence/style checks stay traced from
//!   authentic glyph pixels.

use std::fmt::Write as _;

/// Controls whether verified OCR text is emitted as vector curves or editable SVG `<text>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OcrOutputMode {
    /// Emit `<path>` Bézier outlines (`<g id="TeksKurva">`), zero `<text>` tags.
    #[default]
    Curve,
    /// Emit editable SVG `<text>` elements (`<g id="Teks">`) preserving bold/italic style.
    Text,
}

impl OcrOutputMode {
    pub const ALL: &'static [OcrOutputMode] = &[OcrOutputMode::Curve, OcrOutputMode::Text];

    pub fn label(self) -> &'static str {
        match self {
            OcrOutputMode::Curve => "Kurva",
            OcrOutputMode::Text => "Teks",
        }
    }
}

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

/// One high-confidence OCR text line emitted as an SVG `<text>` element.
#[derive(Debug, Clone)]
pub struct OcrTextElement {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
    pub text: String,
    pub fill_hex: String,
    /// Optional flat background mask hex painted behind `<text>` only on solid banners.
    pub cover_bg_hex: Option<String>,
    pub font_family: String,
    pub font_weight: &'static str,
    pub font_style: &'static str,
    pub font_size: f64,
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

/// Builds a `<g id="Teks">...</g>` SVG fragment containing XML-escaped `<text>` elements.
/// Only emits optional background cover `<rect>` when `cover_bg_hex` is `Some(...)`.
pub fn render_text_elements_group(elements: &[OcrTextElement]) -> String {
    let mut inner = String::new();
    for el in elements {
        let trimmed = el.text.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(bg) = el.cover_bg_hex.as_deref() {
            let bg_hex = sanitize_hex(bg);
            let _ = write!(
                inner,
                r#"<rect x="{:.2}" y="{:.2}" width="{:.2}" height="{:.2}" fill="{bg_hex}"/>"#,
                el.x, el.y, el.width, el.height
            );
        }
        let fill = sanitize_hex(&el.fill_hex);
        let esc_text = xml_escape(trimmed);
        let esc_fam = xml_escape(&el.font_family);
        let baseline_y = el.y + el.height * 0.80;
        let _ = write!(
            inner,
            r#"<text x="{:.2}" y="{baseline_y:.2}" fill="{fill}" font-family="{esc_fam}" font-size="{:.2}" font-weight="{}" font-style="{}">{esc_text}</text>"#,
            el.x, el.font_size, el.font_weight, el.font_style
        );
    }
    if inner.is_empty() {
        String::new()
    } else {
        format!(r#"<g id="Teks">{inner}</g>"#)
    }
}

/// Injects verified `<g id="TeksKurva">` `<path>` elements directly before `</svg>`.
/// Guarantees zero `<text>` tags are introduced.
pub fn append_text_curves_to_svg(svg: &str, paths: &[TextCurvePath]) -> String {
    let group = render_text_curves_group(paths);
    splice_before_svg_end(svg, &group)
}

/// Injects verified `<g id="Teks">` `<text>` elements directly before `</svg>`.
pub fn append_text_elements_to_svg(svg: &str, elements: &[OcrTextElement]) -> String {
    let group = render_text_elements_group(elements);
    splice_before_svg_end(svg, &group)
}

fn splice_before_svg_end(svg: &str, fragment: &str) -> String {
    if fragment.is_empty() {
        return svg.to_string();
    }
    if let Some(pos) = svg.rfind("</svg>") {
        let mut out = String::with_capacity(svg.len() + fragment.len());
        out.push_str(&svg[..pos]);
        out.push_str(fragment);
        out.push_str(&svg[pos..]);
        out
    } else {
        svg.to_string()
    }
}

fn xml_escape(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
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

/// Estimates foreground text hex and optional solid-banner background hex from an RGBA box.
/// Returns `(fg_hex, Some(bg_hex))` only when the border color is uniform (flat banner),
/// otherwise `(fg_hex, None)` so complex backgrounds are never painted over with a box.
pub fn sample_ocr_box_colors(
    rgba: &[u8],
    src_w: u32,
    src_h: u32,
    bx: u32,
    by: u32,
    bw: u32,
    bh: u32,
) -> (String, Option<String>) {
    let (sw, sh) = (src_w as usize, src_h as usize);
    let x0 = (bx as usize).min(sw.saturating_sub(1));
    let y0 = (by as usize).min(sh.saturating_sub(1));
    let x1 = x0.saturating_add(bw as usize).min(sw);
    let y1 = y0.saturating_add(bh as usize).min(sh);
    if x1 <= x0 + 2 || y1 <= y0 + 2 || rgba.len() != sw * sh * 4 {
        return ("#111111".to_string(), None);
    }

    let mut border_rs = Vec::new();
    let mut border_gs = Vec::new();
    let mut border_bs = Vec::new();
    for x in x0..x1 {
        for y in [y0, y1 - 1] {
            let p = (y * sw + x) * 4;
            if rgba[p + 3] >= 128 {
                border_rs.push(rgba[p]);
                border_gs.push(rgba[p + 1]);
                border_bs.push(rgba[p + 2]);
            }
        }
    }
    if border_rs.is_empty() {
        return ("#111111".to_string(), None);
    }
    border_rs.sort_unstable();
    border_gs.sort_unstable();
    border_bs.sort_unstable();
    let mid = border_rs.len() / 2;
    let bg = [border_rs[mid], border_gs[mid], border_bs[mid]];

    let mut close_cnt = 0usize;
    for ((&r, &g), &b) in border_rs.iter().zip(&border_gs).zip(&border_bs) {
        let dr = r as i32 - bg[0] as i32;
        let dg = g as i32 - bg[1] as i32;
        let db = b as i32 - bg[2] as i32;
        if dr * dr + dg * dg + db * db <= 36 * 36 {
            close_cnt += 1;
        }
    }
    let flat_banner = close_cnt as f32 / border_rs.len() as f32 >= 0.72;

    // Pick foreground color as average of the most-contrasting 15% of interior pixels.
    let mut cands: Vec<(i32, [u8; 3])> = Vec::new();
    for y in (y0 + 1)..(y1 - 1) {
        for x in (x0 + 1)..(x1 - 1) {
            let p = (y * sw + x) * 4;
            if rgba[p + 3] < 128 {
                continue;
            }
            let dr = rgba[p] as i32 - bg[0] as i32;
            let dg = rgba[p + 1] as i32 - bg[1] as i32;
            let db = rgba[p + 2] as i32 - bg[2] as i32;
            cands.push((dr * dr + dg * dg + db * db, [rgba[p], rgba[p + 1], rgba[p + 2]]));
        }
    }
    let fg_hex = if cands.is_empty() {
        "#111111".to_string()
    } else {
        cands.sort_unstable_by_key(|c| std::cmp::Reverse(c.0));
        let take = (cands.len() / 7).max(1).min(cands.len());
        let (mut sr, mut sg, mut sb) = (0u64, 0u64, 0u64);
        for &(_, c) in &cands[..take] {
            sr += c[0] as u64;
            sg += c[1] as u64;
            sb += c[2] as u64;
        }
        format!(
            "#{:02x}{:02x}{:02x}",
            (sr / take as u64) as u8,
            (sg / take as u64) as u8,
            (sb / take as u64) as u8
        )
    };
    let bg_hex = flat_banner.then(|| format!("#{:02x}{:02x}{:02x}", bg[0], bg[1], bg[2]));
    (fg_hex, bg_hex)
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

    #[test]
    fn emits_escaped_text_elements_with_exact_style() {
        let el = OcrTextElement {
            x: 12.0,
            y: 20.0,
            width: 140.0,
            height: 24.0,
            text: "A & B <PRO>".to_string(),
            fill_hex: "#101010".to_string(),
            cover_bg_hex: Some("#f4c48a".to_string()),
            font_family: "sans-serif".to_string(),
            font_weight: "bold",
            font_style: "normal",
            font_size: 19.0,
        };
        let base_svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="200" height="60"></svg>"#;
        let out = append_text_elements_to_svg(base_svg, &[el]);
        assert!(out.contains(r#"<g id="Teks">"#));
        assert!(out.contains(r#"font-weight="bold" font-style="normal""#));
        assert!(out.contains("A &amp; B &lt;PRO&gt;"));
        assert!(out.contains(r##"<rect x="12.00" y="20.00" width="140.00" height="24.00" fill="#f4c48a"/>"##));
    }

    #[test]
    fn samples_solid_banner_fg_and_bg() {
        let (w, h) = (20u32, 10u32);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let p = ((y * w + x) * 4) as usize;
                let dark = (4..16).contains(&x) && (3..7).contains(&y);
                let c = if dark { [16, 16, 16, 255] } else { [244, 196, 138, 255] };
                rgba[p..p + 4].copy_from_slice(&c);
            }
        }
        let (fg, bg) = sample_ocr_box_colors(&rgba, w, h, 0, 0, w, h);
        assert_eq!(fg, "#101010");
        assert_eq!(bg.as_deref(), Some("#f4c48a"));
    }
}
