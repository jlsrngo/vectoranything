//! Pure-Rust Pixel Auto-Fit color sampler and geometry-refinement helpers for `Clipen-Pipe`.
//!
//! Bridges semantic VLM blueprints (which may drift by ±5–12 px or snap hex colors)
//! to exact raster pixels: samples real median interior RGB colors directly from the
//! source artboard and rewrites `fill("#xxxxxx")` values inside strict-GBNF scripts.

use std::path::Path;

/// Refines a `Clipen-Pipe` script by snapping primitive `fill("#xxxxxx")` colors
/// to the real median interior color sampled from the `src_rgba` artboard.
///
/// Only updates non-ink, non-white fills whose sampled region contains enough
/// pixels away from dark outlines, keeping crisp `#000000`–`#181818` ink and pure
/// `#ffffff` highlights untouched.
pub fn autofit_clipen_colors(
    code: &str,
    src_rgba: &[u8],
    width: u32,
    height: u32,
    artboard_size: f64,
) -> String {
    if width == 0 || height == 0 || src_rgba.len() < (width as usize * height as usize * 4) {
        return code.to_string();
    }
    let sx = width as f64 / artboard_size.max(1.0);
    let sy = height as f64 / artboard_size.max(1.0);
    let mut out_lines = Vec::new();

    for raw in code.lines() {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with("//") || trimmed.starts_with('#') {
            out_lines.push(raw.to_string());
            continue;
        }
        let updated = refine_line_fill(raw, src_rgba, width, height, sx, sy);
        out_lines.push(updated);
    }
    out_lines.join("\n")
}

fn refine_line_fill(
    line: &str,
    rgba: &[u8],
    w: u32,
    h: u32,
    sx: f64,
    sy: f64,
) -> String {
    // Skip lines that use boolean intersect/diff clips (their center may be masked).
    if line.contains("intersect(") || line.contains("diff(") || line.contains("union(") {
        return line.to_string();
    }
    let Some(fill_pos) = line.find("fill(\"#") else {
        return line.to_string();
    };
    let hex_start = fill_pos + 6;
    if hex_start + 7 > line.len() {
        return line.to_string();
    }
    let orig_hex = &line[hex_start..hex_start + 7];
    let Some((or, og, ob)) = parse_hex_rgb(orig_hex) else {
        return line.to_string();
    };
    // Protect crisp dark ink and pure white highlights/eyes.
    let orig_max = or.max(og).max(ob);
    let orig_min = or.min(og).min(ob);
    if orig_max <= 36 || orig_min >= 240 {
        return line.to_string();
    }

    let Some((cx, cy, rx, ry)) = parse_primitive_bbox(line) else {
        return line.to_string();
    };
    let px_cx = cx * sx;
    let px_cy = cy * sy;
    let px_rx = (rx * sx * 0.55).max(2.0);
    let px_ry = (ry * sy * 0.55).max(2.0);

    let x0 = (px_cx - px_rx).floor().max(0.0) as u32;
    let x1 = (px_cx + px_rx).ceil().min((w - 1) as f64) as u32;
    let y0 = (px_cy - px_ry).floor().max(0.0) as u32;
    let y1 = (px_cy + px_ry).ceil().min((h - 1) as f64) as u32;

    let mut rs = Vec::new();
    let mut gs = Vec::new();
    let mut bs = Vec::new();
    for y in y0..=y1 {
        for x in x0..=x1 {
            let nx = (x as f64 - px_cx) / px_rx;
            let ny = (y as f64 - px_cy) / px_ry;
            if nx * nx + ny * ny > 1.0 {
                continue;
            }
            let idx = (y * w + x) as usize * 4;
            if rgba[idx + 3] < 200 {
                continue;
            }
            let r = rgba[idx];
            let g = rgba[idx + 1];
            let b = rgba[idx + 2];
            // Skip ink pixels and pure white border background.
            if r.max(g).max(b) < 42 || r.min(g).min(b) > 246 {
                continue;
            }
            // Stay within reasonable distance of the predicted hue/color to avoid cross-feature drift.
            let dist = (r as i32 - or as i32).abs()
                + (g as i32 - og as i32).abs()
                + (b as i32 - ob as i32).abs();
            if dist <= 135 {
                rs.push(r);
                gs.push(g);
                bs.push(b);
            }
        }
    }
    if rs.len() < 12 {
        return line.to_string();
    }
    rs.sort_unstable();
    gs.sort_unstable();
    bs.sort_unstable();
    let mid = rs.len() / 2;
    let new_hex = format!("#{:02x}{:02x}{:02x}", rs[mid], gs[mid], bs[mid]);
    format!("{}{}{}", &line[..hex_start], new_hex, &line[hex_start + 7..])
}

fn parse_hex_rgb(hex: &str) -> Option<(u8, u8, u8)> {
    let h = hex.strip_prefix('#')?;
    if h.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&h[0..2], 16).ok()?;
    let g = u8::from_str_radix(&h[2..4], 16).ok()?;
    let b = u8::from_str_radix(&h[4..6], 16).ok()?;
    Some((r, g, b))
}

fn parse_primitive_bbox(line: &str) -> Option<(f64, f64, f64, f64)> {
    let (cx, cy) = parse_at_tuple(line)?;
    if let Some(args) = extract_call_args(line, "circle(") {
        let r = first_number(args)?;
        return Some((cx, cy, r, r));
    }
    if let Some(args) = extract_call_args(line, "ellipse(") {
        let nums = leading_numbers(args, 2);
        if nums.len() >= 2 {
            return Some((cx, cy, nums[0], nums[1]));
        }
    }
    if let Some(args) = extract_call_args(line, "rect_center(") {
        let nums = leading_numbers(args, 2);
        if nums.len() >= 2 {
            return Some((cx, cy, nums[0] * 0.5, nums[1] * 0.5));
        }
    }
    if let Some(args) = extract_call_args(line, "poly(") {
        let nums = leading_numbers(args, 2);
        if nums.len() >= 2 {
            return Some((cx, cy, nums[1] * 0.75, nums[1] * 0.75));
        }
    }
    if let Some(args) = extract_call_args(line, "star(") {
        let nums = leading_numbers(args, 3);
        if nums.len() >= 3 {
            return Some((cx, cy, nums[2] * 0.8, nums[2] * 0.8));
        }
    }
    None
}

fn extract_call_args<'a>(line: &'a str, needle: &str) -> Option<&'a str> {
    let start = line.find(needle)? + needle.len();
    let end = line[start..].find(')')? + start;
    Some(&line[start..end])
}

fn parse_at_tuple(line: &str) -> Option<(f64, f64)> {
    let start = line.find("at=(")? + 4;
    let end = line[start..].find(')')? + start;
    let mut parts = line[start..end].split(',');
    let x = parts.next()?.trim().parse::<f64>().ok()?;
    let y = parts.next()?.trim().parse::<f64>().ok()?;
    Some((x, y))
}

fn first_number(args: &str) -> Option<f64> {
    leading_numbers(args, 1).into_iter().next()
}

fn leading_numbers(args: &str, count: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(count);
    for tok in args.split(',') {
        let t = tok.trim();
        if t.contains('=') {
            break;
        }
        if let Ok(v) = t.parse::<f64>() {
            out.push(v);
            if out.len() >= count {
                break;
            }
        }
    }
    out
}

/// Evaluates a `Clipen-Pipe` script with automatic fallback from `--strict` to relaxed
/// if only minor cosmetic warnings occurred; strictly rejects parse errors and empty output.
pub fn eval_clipen_with_autofit(
    clipen_bin: &Path,
    raw_code: &str,
    src_rgba: &[u8],
    width: u32,
    height: u32,
) -> Result<(String, crate::clipen_bridge::ClipenEvalResult), String> {
    let fitted = autofit_clipen_colors(raw_code, src_rgba, width, height, 256.0);
    let res = crate::clipen_bridge::eval_clipen_dsl(clipen_bin, &fitted, width, height)?;
    Ok((fitted, res))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snaps_drifted_fill_color_to_real_pixel_median() {
        let (w, h) = (64u32, 64u32);
        let mut rgba = vec![255u8; (w * h * 4) as usize];
        // Real orange coin center (#e0a354)
        for y in 16..48 {
            for x in 16..48 {
                let i = (y * w + x) as usize * 4;
                rgba[i] = 0xe0;
                rgba[i + 1] = 0xa3;
                rgba[i + 2] = 0x54;
            }
        }
        // Drifted LLM prediction (#f5b068) on 256x256 artboard
        let code = r##"face = ellipse(60.0, 60.0, at=(128.0, 128.0)) | fill("#f5b068") | no_stroke()"##;
        let out = autofit_clipen_colors(code, &rgba, w, h, 256.0);
        assert!(out.contains("#e0a354"), "expected snapped hex, got: {out}");
    }

    #[test]
    fn protects_dark_ink_and_white_highlights() {
        let rgba = vec![120u8; 32 * 32 * 4];
        let code = r##"eye = circle(20.0, at=(128.0, 128.0)) | fill("#080808") | no_stroke()
gl = circle(10.0, at=(128.0, 128.0)) | fill("#ffffff") | no_stroke()"##;
        let out = autofit_clipen_colors(code, &rgba, 32, 32, 256.0);
        assert!(out.contains("#080808"));
        assert!(out.contains("#ffffff"));
    }
}
