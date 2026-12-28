//! Pure-math parametric halftone `<circle>` reconstruction kernel.
//!
//! Consumes a soft or binary halftone mask (e.g. produced by an ONNX `DeHalftone`
//! perception model) plus the source RGBA image, runs 4-connected component analysis,
//! filters out non-dot streaks via fill-ratio and aspect checks, samples each dot's
//! dominant ink color, and emits compact `<circle cx cy r fill/>` SVG primitives.

use std::collections::VecDeque;
use std::f32::consts::PI;
use std::fmt::Write as _;

/// A single reconstructed parametric halftone dot in image coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HalftoneDot {
    pub cx: f32,
    pub cy: f32,
    pub r: f32,
    pub color: [u8; 3],
}

/// Filtering and sizing parameters for [`extract_halftone_dots`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HalftoneConfig {
    /// Minimum mask value (`0..=255`) considered part of a halftone dot.
    pub mask_threshold: u8,
    /// Minimum connected component area in pixels.
    pub min_area_px: usize,
    /// Maximum connected component area in pixels.
    pub max_area_px: usize,
    /// Minimum `area / (bbox_w * bbox_h)` fill ratio (a circle in a square is `~0.785`).
    pub min_circularity: f32,
    /// Multiplier applied to the equivalent-circle radius `sqrt(area / pi)`.
    pub radius_scale: f32,
}

impl Default for HalftoneConfig {
    fn default() -> Self {
        Self {
            mask_threshold: 110,
            min_area_px: 3,
            max_area_px: 600,
            min_circularity: 0.45,
            radius_scale: 1.0,
        }
    }
}

/// Extracts parametric halftone dots from a grayscale mask (`width * height`) aligned
/// with `src_rgba` (`width * height * 4`).
pub fn extract_halftone_dots(
    halftone_mask: &[u8],
    src_rgba: &[u8],
    width: u32,
    height: u32,
    cfg: &HalftoneConfig,
) -> Vec<HalftoneDot> {
    let w = width as usize;
    let h = height as usize;
    let n = w * h;
    if w == 0 || h == 0 || halftone_mask.len() != n || src_rgba.len() != n * 4 {
        return Vec::new();
    }

    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    let mut comp = Vec::new();
    let mut dots = Vec::new();
    let thr = cfg.mask_threshold;

    for start in 0..n {
        if visited[start] || halftone_mask[start] < thr {
            continue;
        }
        visited[start] = true;
        queue.clear();
        comp.clear();
        queue.push_back(start);

        let mut min_x = w;
        let mut max_x = 0usize;
        let mut min_y = h;
        let mut max_y = 0usize;
        let mut sum_w = 0.0f64;
        let mut sum_wx = 0.0f64;
        let mut sum_wy = 0.0f64;
        let mut peak = 0u8;

        while let Some(idx) = queue.pop_front() {
            let x = idx % w;
            let y = idx / w;
            let mv = halftone_mask[idx];
            comp.push(idx);
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
            peak = peak.max(mv);

            let wt = mv as f64;
            sum_w += wt;
            sum_wx += (x as f64 + 0.5) * wt;
            sum_wy += (y as f64 + 0.5) * wt;

            if x > 0 {
                let ni = idx - 1;
                if !visited[ni] && halftone_mask[ni] >= thr {
                    visited[ni] = true;
                    queue.push_back(ni);
                }
            }
            if x + 1 < w {
                let ni = idx + 1;
                if !visited[ni] && halftone_mask[ni] >= thr {
                    visited[ni] = true;
                    queue.push_back(ni);
                }
            }
            if y > 0 {
                let ni = idx - w;
                if !visited[ni] && halftone_mask[ni] >= thr {
                    visited[ni] = true;
                    queue.push_back(ni);
                }
            }
            if y + 1 < h {
                let ni = idx + w;
                if !visited[ni] && halftone_mask[ni] >= thr {
                    visited[ni] = true;
                    queue.push_back(ni);
                }
            }
        }

        let area = comp.len();
        if area < cfg.min_area_px || area > cfg.max_area_px || sum_w <= 0.0 {
            continue;
        }
        let bw = (max_x - min_x + 1) as f32;
        let bh = (max_y - min_y + 1) as f32;
        let aspect = bw.max(bh) / bw.min(bh).max(1.0);
        let fill_ratio = area as f32 / (bw * bh).max(1.0);
        if aspect > 2.2 || fill_ratio < cfg.min_circularity {
            continue;
        }

        let cx = (sum_wx / sum_w) as f32;
        let cy = (sum_wy / sum_w) as f32;
        let r = ((area as f32 / PI).sqrt() * cfg.radius_scale).max(0.5);

        let core_thr = ((peak as f32) * 0.70).round() as u8;
        let (mut sr, mut sg, mut sb, mut sc) = (0u64, 0u64, 0u64, 0u64);
        for &idx in &comp {
            if halftone_mask[idx] >= core_thr {
                let p = idx * 4;
                sr += src_rgba[p] as u64;
                sg += src_rgba[p + 1] as u64;
                sb += src_rgba[p + 2] as u64;
                sc += 1;
            }
        }
        let color = if sc > 0 {
            let avg = [(sr / sc) as u8, (sg / sc) as u8, (sb / sc) as u8];
            let lum = 0.299 * avg[0] as f32 + 0.587 * avg[1] as f32 + 0.114 * avg[2] as f32;
            let chroma = avg[0].max(avg[1]).max(avg[2]) - avg[0].min(avg[1]).min(avg[2]);
            if lum < 45.0 && chroma < 24 {
                [17, 17, 17]
            } else {
                avg
            }
        } else {
            [17, 17, 17]
        };

        dots.push(HalftoneDot { cx, cy, r, color });
    }

    dots
}

/// Serializes reconstructed dots as a compact `<g id="Halftone">` SVG layer.
/// Returns an empty string when `dots` is empty.
pub fn render_halftone_svg_group(dots: &[HalftoneDot]) -> String {
    if dots.is_empty() {
        return String::new();
    }
    let mut xml = String::with_capacity(dots.len() * 64 + 32);
    xml.push_str(r#"<g id="Halftone">"#);
    for d in dots {
        let _ = write!(
            xml,
            r##"<circle cx="{:.2}" cy="{:.2}" r="{:.2}" fill="#{:02x}{:02x}{:02x}"/>"##,
            d.cx, d.cy, d.r, d.color[0], d.color[1], d.color[2]
        );
    }
    xml.push_str("</g>");
    xml
}

/// Inserts an XML group snippet right before the closing `</svg>` tag.
pub fn inject_svg_layer(svg: &str, group_xml: &str) -> String {
    if group_xml.is_empty() {
        return svg.to_string();
    }
    if let Some(pos) = svg.rfind("</svg>") {
        let mut out = String::with_capacity(svg.len() + group_xml.len());
        out.push_str(&svg[..pos]);
        out.push_str(group_xml);
        out.push_str(&svg[pos..]);
        out
    } else {
        svg.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_synthetic_5x5_dot_grid_and_rejects_line() {
        let (w, h) = (100u32, 100u32);
        let mut mask = vec![0u8; (w * h) as usize];
        let mut rgba = vec![255u8; (w * h * 4) as usize];
        let radius = 2.6f32;
        let expected_centers: Vec<(f32, f32)> = (0..5)
            .flat_map(|ry| (0..5).map(move |rx| (12.5 + rx as f32 * 16.0, 12.5 + ry as f32 * 16.0)))
            .collect();

        for &(cx, cy) in &expected_centers {
            for y in 0..h {
                for x in 0..w {
                    let dx = x as f32 + 0.5 - cx;
                    let dy = y as f32 + 0.5 - cy;
                    if dx * dx + dy * dy <= radius * radius {
                        let i = (y * w + x) as usize;
                        mask[i] = 240;
                        rgba[i * 4] = 200;
                        rgba[i * 4 + 1] = 30;
                        rgba[i * 4 + 2] = 40;
                    }
                }
            }
        }

        // Add a long thin horizontal stroke that must be rejected as non-dot.
        for x in 10..70 {
            let i = (92 * w + x) as usize;
            mask[i] = 250;
            mask[i + w as usize] = 250;
        }

        let dots = extract_halftone_dots(&mask, &rgba, w, h, &HalftoneConfig::default());
        assert_eq!(dots.len(), 25, "expected 25 dots, got {}", dots.len());

        for &(ecx, ecy) in &expected_centers {
            let best = dots
                .iter()
                .min_by(|a, b| {
                    let da = (a.cx - ecx).hypot(a.cy - ecy);
                    let db = (b.cx - ecx).hypot(b.cy - ecy);
                    da.total_cmp(&db)
                })
                .unwrap();
            let dist = (best.cx - ecx).hypot(best.cy - ecy);
            assert!(dist <= 0.6, "centroid drift {dist:.2} px for ({ecx},{ecy})");
            assert!((best.r - radius).abs() <= 0.5, "radius drift {:.2} vs {radius:.2}", best.r);
            assert_eq!(best.color, [200, 30, 40]);
        }

        let xml = render_halftone_svg_group(&dots);
        assert!(xml.starts_with(r#"<g id="Halftone">"#));
        assert!(xml.ends_with("</g>"));
        assert_eq!(xml.matches("<circle ").count(), 25);

        let base_svg = r##"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100"><path d="M0 0 L10 0 Z" fill="#ffffff"/></svg>"##;
        let merged = inject_svg_layer(base_svg, &xml);
        assert!(merged.contains(r#"<g id="Halftone">"#) && merged.ends_with("</svg>"));
    }
}
