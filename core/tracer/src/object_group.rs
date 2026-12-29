//! Semantic SVG object grouping kernel.
//!
//! Consumes instance masks (e.g. from `SAM 2.1` or `EdgeSAM`) and wraps top-level
//! graphic elements inside `<g id="obj-{id}" data-label="{label}">...</g>` while
//! preserving `<defs>`, existing named `<g id="...">` layers, and original element
//! markup verbatim.

use std::collections::HashMap;
use std::fmt::Write as _;

/// A binary/soft foreground object mask aligned with the traced SVG dimensions.
#[derive(Debug, Clone)]
pub struct ObjectMask {
    pub id: usize,
    pub label: String,
    /// Bounding box `[x0, y0, x1, y1]` in pixel coordinates.
    pub bbox: [u32; 4],
    /// Row-major alpha/confidence mask (`width * height`, foreground `>= 128`).
    pub mask: Vec<u8>,
}

impl ObjectMask {
    fn fg_area(&self, width: usize, height: usize) -> usize {
        if self.mask.len() != width * height {
            return 0;
        }
        self.mask.iter().filter(|&&v| v >= 128).count()
    }

    fn contains(&self, x: f64, y: f64, width: usize, height: usize) -> bool {
        if self.mask.len() != width * height {
            return false;
        }
        let xi = x.round() as isize;
        let yi = y.round() as isize;
        if xi < 0 || yi < 0 || xi >= width as isize || yi >= height as isize {
            return false;
        }
        self.mask[yi as usize * width + xi as usize] >= 128
    }
}

fn escape_xml_attr(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '"' => out.push_str("&quot;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(ch),
        }
    }
    out
}

fn extract_attr<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let pat = format!("{name}=\"");
    let start = tag.find(&pat)? + pat.len();
    let rest = &tag[start..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

fn parse_numbers(s: &str) -> Vec<f64> {
    let bytes = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len()
            && !(bytes[i].is_ascii_digit()
                || bytes[i] == b'-'
                || bytes[i] == b'+'
                || bytes[i] == b'.')
        {
            i += 1;
        }
        let start = i;
        if i < bytes.len() && (bytes[i] == b'-' || bytes[i] == b'+') {
            i += 1;
        }
        let mut saw_digit = false;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
            saw_digit = true;
        }
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
                saw_digit = true;
            }
        }
        if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
            let exp_s = i;
            i += 1;
            if i < bytes.len() && (bytes[i] == b'-' || bytes[i] == b'+') {
                i += 1;
            }
            let mut exp_d = false;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
                exp_d = true;
            }
            if !exp_d {
                i = exp_s;
            }
        }
        if saw_digit {
            if let Ok(tok) = std::str::from_utf8(&bytes[start..i]) {
                if let Ok(v) = tok.parse::<f64>() {
                    if v.is_finite() {
                        out.push(v);
                    }
                }
            }
        } else if i == start {
            i += 1;
        }
    }
    out
}

fn estimate_element_geometry(el: &str) -> (Option<(f64, f64)>, Option<[f64; 4]>, Vec<(f64, f64)>) {
    let mut pts = Vec::new();
    if el.starts_with("<circle ") || el.starts_with("<ellipse ") {
        let cx = extract_attr(el, "cx").and_then(|s| s.parse::<f64>().ok());
        let cy = extract_attr(el, "cy").and_then(|s| s.parse::<f64>().ok());
        if let (Some(cx), Some(cy)) = (cx, cy) {
            let rx = extract_attr(el, "r")
                .or_else(|| extract_attr(el, "rx"))
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(1.0)
                .abs();
            let ry = extract_attr(el, "r")
                .or_else(|| extract_attr(el, "ry"))
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(rx)
                .abs();
            pts.push((cx, cy));
            return (Some((cx, cy)), Some([cx - rx, cy - ry, cx + rx, cy + ry]), pts);
        }
    }
    if el.starts_with("<rect ") {
        let x = extract_attr(el, "x").and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
        let y = extract_attr(el, "y").and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
        let w = extract_attr(el, "width").and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
        let h = extract_attr(el, "height").and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
        let c = (x + w * 0.5, y + h * 0.5);
        pts.push(c);
        pts.push((x + w * 0.25, y + h * 0.25));
        pts.push((x + w * 0.75, y + h * 0.75));
        return (Some(c), Some([x, y, x + w.max(0.0), y + h.max(0.0)]), pts);
    }
    if el.starts_with("<polygon ") {
        if let Some(pstr) = extract_attr(el, "points") {
            let nums = parse_numbers(pstr);
            for pair in nums.chunks_exact(2) {
                pts.push((pair[0], pair[1]));
            }
        }
    } else if el.starts_with("<path ") {
        if let Some(d) = extract_attr(el, "d") {
            let nums = parse_numbers(d);
            // Sample coordinate pairs (works well for M/L/C/Q absolute paths emitted by our tracer).
            let step = (nums.len() / 2 / 32).max(1) * 2;
            let mut idx = 0usize;
            while idx + 1 < nums.len() {
                pts.push((nums[idx], nums[idx + 1]));
                idx += step;
            }
        }
    }
    if pts.is_empty() {
        return (None, None, pts);
    }
    let (mut min_x, mut max_x, mut min_y, mut max_y) =
        (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for &(x, y) in &pts {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    (
        Some(((min_x + max_x) * 0.5, (min_y + max_y) * 0.5)),
        Some([min_x, min_y, max_x, max_y]),
        pts,
    )
}

#[inline]
fn bboxes_disjoint(a: [f64; 4], b: [f64; 4]) -> bool {
    a[2] < b[0] || b[2] < a[0] || a[3] < b[1] || b[3] < a[1]
}

#[derive(Debug)]
enum BodyItem<'a> {
    Raw(&'a str),
    Graphic(&'a str),
}

/// Splits top-level SVG body children while keeping nested `<defs>...</defs>` and `<g>...</g>`
/// intact as `Raw` blocks.
fn parse_top_level_items(body: &str) -> Vec<BodyItem<'_>> {
    let mut items = Vec::new();
    let mut pos = 0usize;
    let bytes = body.as_bytes();
    while pos < body.len() {
        let Some(rel_lt) = body[pos..].find('<') else {
            let tail = &body[pos..];
            if !tail.is_empty() {
                items.push(BodyItem::Raw(tail));
            }
            break;
        };
        let lt = pos + rel_lt;
        if lt > pos {
            items.push(BodyItem::Raw(&body[pos..lt]));
        }
        let rest = &body[lt..];
        let is_graphic = rest.starts_with("<path ")
            || rest.starts_with("<circle ")
            || rest.starts_with("<ellipse ")
            || rest.starts_with("<rect ")
            || rest.starts_with("<polygon ");
        let Some(rel_gt) = rest.find('>') else {
            items.push(BodyItem::Raw(rest));
            break;
        };
        let gt = lt + rel_gt;
        let self_closing = gt > lt && bytes[gt - 1] == b'/';

        if rest.starts_with("<defs") && !self_closing {
            if let Some(end_rel) = rest.find("</defs>") {
                let end = lt + end_rel + "</defs>".len();
                items.push(BodyItem::Raw(&body[lt..end]));
                pos = end;
                continue;
            }
        }
        if rest.starts_with("<g") && (rest.as_bytes().get(2).is_some_and(|b| b.is_ascii_whitespace() || *b == b'>')) && !self_closing {
            // Walk nested <g> depth.
            let mut depth = 1usize;
            let mut cur = gt + 1;
            let mut end = body.len();
            while cur < body.len() && depth > 0 {
                let Some(n_rel) = body[cur..].find('<') else { break };
                let n = cur + n_rel;
                let nrest = &body[n..];
                let Some(n_gt_rel) = nrest.find('>') else { break };
                let n_gt = n + n_gt_rel;
                if nrest.starts_with("</g>") {
                    depth -= 1;
                    cur = n_gt + 1;
                    if depth == 0 {
                        end = n_gt + 1;
                    }
                } else if nrest.starts_with("<g")
                    && nrest.as_bytes().get(2).is_some_and(|b| b.is_ascii_whitespace() || *b == b'>')
                    && bytes[n_gt - 1] != b'/'
                {
                    depth += 1;
                    cur = n_gt + 1;
                } else {
                    cur = n_gt + 1;
                }
            }
            items.push(BodyItem::Raw(&body[lt..end]));
            pos = end;
            continue;
        }

        if is_graphic && self_closing {
            items.push(BodyItem::Graphic(&body[lt..=gt]));
            pos = gt + 1;
            continue;
        }

        // Non-self-closing tag or other raw markup.
        items.push(BodyItem::Raw(&body[lt..=gt]));
        pos = gt + 1;
    }
    items
}

/// Groups top-level SVG graphic elements into `<g id="obj-{id}" data-label="{label}">`
/// wrappers based on `masks`. Preserves `<defs>`, existing `<g>` blocks, and exact
/// painter Z-order (never reorders overlapping elements across one another).
pub fn group_svg_by_object_masks(
    svg: &str,
    width: u32,
    height: u32,
    masks: &[ObjectMask],
) -> String {
    if masks.is_empty() || width == 0 || height == 0 {
        return svg.to_string();
    }
    let Some(open_start) = svg.find("<svg") else {
        return svg.to_string();
    };
    let Some(open_end_rel) = svg[open_start..].find('>') else {
        return svg.to_string();
    };
    let body_start = open_start + open_end_rel + 1;
    let Some(close_start) = svg.rfind("</svg>") else {
        return svg.to_string();
    };
    if close_start < body_start {
        return svg.to_string();
    }

    let (w, h) = (width as usize, height as usize);
    let mask_areas: Vec<usize> = masks.iter().map(|m| m.fg_area(w, h)).collect();
    if mask_areas.iter().all(|&a| a == 0) {
        return svg.to_string();
    }

    struct TaggedItem<'a> {
        item: BodyItem<'a>,
        owner: Option<usize>,
        bbox: Option<[f64; 4]>,
    }

    let items = parse_top_level_items(&svg[body_start..close_start]);
    let mut tagged: Vec<TaggedItem<'_>> = Vec::with_capacity(items.len());
    let mut any_grouped = false;

    for item in items {
        match item {
            BodyItem::Raw(raw) => {
                tagged.push(TaggedItem {
                    item: BodyItem::Raw(raw),
                    owner: None,
                    bbox: None,
                });
            }
            BodyItem::Graphic(el) => {
                let (center, bbox, pts) = estimate_element_geometry(el);
                let mut best_mask: Option<(usize, usize)> = None; // (mask_idx, area)
                for (mi, mask) in masks.iter().enumerate() {
                    let area = mask_areas[mi];
                    if area == 0 {
                        continue;
                    }
                    let center_hit = center.is_some_and(|(cx, cy)| mask.contains(cx, cy, w, h));
                    let overlap_hit = if center_hit {
                        true
                    } else if !pts.is_empty() {
                        let hits = pts.iter().filter(|&&(x, y)| mask.contains(x, y, w, h)).count();
                        hits * 2 >= pts.len()
                    } else {
                        false
                    };
                    if overlap_hit {
                        // Prefer smallest containing mask so nested objects keep their own group.
                        if best_mask.is_none_or(|(_, best_area)| area < best_area) {
                            best_mask = Some((mi, area));
                        }
                    }
                }
                let owner = best_mask.map(|(mi, _)| mi);
                if owner.is_some() {
                    any_grouped = true;
                }
                tagged.push(TaggedItem {
                    item: BodyItem::Graphic(el),
                    owner,
                    bbox,
                });
            }
        }
    }

    if !any_grouped {
        return svg.to_string();
    }

    // Safe Z-order-preserving compaction: slide a grouped graphic earlier to join its
    // object's previous element ONLY when every intervening item is a graphic with a
    // strictly disjoint bounding box (so rendered pixels remain 100% identical).
    for i in 1..tagged.len() {
        let Some(mi) = tagged[i].owner else {
            continue;
        };
        let Some(b_cur) = tagged[i].bbox else {
            continue;
        };
        let mut target = None;
        for j in (0..i).rev() {
            if tagged[j].owner == Some(mi) {
                target = Some(j + 1);
                break;
            }
            match (&tagged[j].item, tagged[j].bbox) {
                (BodyItem::Graphic(_), Some(b_prev)) if bboxes_disjoint(b_cur, b_prev) => continue,
                _ => break,
            }
        }
        if let Some(dst) = target {
            if dst < i {
                let moved = tagged.remove(i);
                tagged.insert(dst, moved);
            }
        }
    }

    let mut seen_masks: HashMap<usize, usize> = HashMap::new();
    let mut out = String::with_capacity(svg.len() + masks.len() * 64);
    out.push_str(&svg[..body_start]);

    let mut idx = 0usize;
    while idx < tagged.len() {
        if let Some(mi) = tagged[idx].owner {
            let start = idx;
            while idx < tagged.len() && tagged[idx].owner == Some(mi) {
                idx += 1;
            }
            let mask = &masks[mi];
            let run_no = seen_masks.entry(mi).and_modify(|c| *c += 1).or_insert(0);
            if *run_no == 0 {
                let _ = write!(
                    out,
                    r#"<g id="obj-{}" data-label="{}">"#,
                    mask.id,
                    escape_xml_attr(&mask.label)
                );
            } else {
                let _ = write!(
                    out,
                    r#"<g id="obj-{}-{}" data-obj="obj-{}" data-label="{}">"#,
                    mask.id,
                    *run_no,
                    mask.id,
                    escape_xml_attr(&mask.label)
                );
            }
            for t in &tagged[start..idx] {
                if let BodyItem::Graphic(el) = t.item {
                    out.push_str(el);
                }
            }
            out.push_str("</g>");
        } else {
            match tagged[idx].item {
                BodyItem::Raw(raw) => out.push_str(raw),
                BodyItem::Graphic(el) => out.push_str(el),
            }
            idx += 1;
        }
    }

    out.push_str(&svg[close_start..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect_mask(w: usize, h: usize, id: usize, label: &str, x0: u32, y0: u32, x1: u32, y1: u32) -> ObjectMask {
        let mut mask = vec![0u8; w * h];
        for y in y0 as usize..y1 as usize {
            for x in x0 as usize..x1 as usize {
                mask[y * w + x] = 255;
            }
        }
        ObjectMask {
            id,
            label: label.to_string(),
            bbox: [x0, y0, x1, y1],
            mask,
        }
    }

    #[test]
    fn empty_masks_returns_identical_svg() {
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100"><rect x="10" y="10" width="20" height="20" fill="#ff0000"/></svg>"##;
        assert_eq!(group_svg_by_object_masks(svg, 100, 100, &[]), svg);
    }

    #[test]
    fn groups_disjoint_elements_and_preserves_markup() {
        let svg = concat!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">"#,
            r#"<defs><linearGradient id="g1"/></defs>"#,
            r##"<rect x="5" y="5" width="30" height="30" fill="#ff0000"/>"##,
            r##"<path d="M60 60 L90 60 L90 90 L60 90 Z" fill="#00ff00"/>"##,
            r##"<g id="Halftone"><circle cx="10" cy="80" r="2" fill="#111111"/></g>"##,
            r#"</svg>"#
        );
        let masks = vec![
            rect_mask(100, 100, 1, "botol", 0, 0, 45, 45),
            rect_mask(100, 100, 2, "smiley", 55, 55, 98, 98),
        ];
        let grouped = group_svg_by_object_masks(svg, 100, 100, &masks);
        assert!(grouped.contains(r#"<defs><linearGradient id="g1"/></defs>"#));
        assert!(grouped.contains(r##"<g id="Halftone"><circle cx="10" cy="80" r="2" fill="#111111"/></g>"##));
        assert!(grouped.contains(r##"<g id="obj-1" data-label="botol"><rect x="5" y="5" width="30" height="30" fill="#ff0000"/></g>"##));
        assert!(grouped.contains(r##"<g id="obj-2" data-label="smiley"><path d="M60 60 L90 60 L90 90 L60 90 Z" fill="#00ff00"/></g>"##));
    }

    #[test]
    fn overlapping_shapes_preserve_painter_z_order() {
        // Large background rect (matches outer obj-2) MUST stay behind inner eye circle (matches obj-1),
        // and an ungrouped top outline MUST stay after both.
        let svg = concat!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">"#,
            r##"<rect x="10" y="10" width="80" height="80" fill="#ffcc00"/>"##,
            r##"<circle cx="50" cy="50" r="10" fill="#ffffff"/>"##,
            r##"<path d="M10 10 L90 10 L90 90 L10 90 Z" fill="#111111"/>"##,
            r#"</svg>"#
        );
        let masks = vec![
            rect_mask(100, 100, 1, "eye", 35, 35, 65, 65),
            rect_mask(100, 100, 2, "body", 5, 5, 95, 95),
        ];
        let grouped = group_svg_by_object_masks(svg, 100, 100, &masks);
        let p_bg = grouped.find("#ffcc00").expect("bg");
        let p_eye = grouped.find("#ffffff").expect("eye");
        let p_outline = grouped.find("#111111").expect("outline");
        assert!(p_bg < p_eye, "background must remain behind overlapping eye");
        assert!(p_eye < p_outline, "outline must remain above overlapping eye");
    }
}
