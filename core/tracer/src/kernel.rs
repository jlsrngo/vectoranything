//! Region-aware kernel orchestrator: ONNX perception in, pure-Rust SVG geometry out.
//!
//! ONNX models only supply perceptual signals (foreground mask, de-grained / de-halftoned
//! rasters, halftone dot mask, 6-class pixel region map, object instance masks). This kernel
//! performs 100% of background normalization, hatching restoration, vector path tracing,
//! parametric halftone `<circle>` emission, and semantic SVG object grouping.

use std::collections::VecDeque;

use crate::cleanup::{SvgPostConfig, optimize_svg_geometry_and_colors, restore_comic_hatching_rgba};
use crate::halftone_kernel::{
    HalftoneConfig, extract_halftone_dots, inject_svg_layer, render_halftone_svg_group,
};
use crate::object_group::{ObjectMask, group_svg_by_object_masks};
use crate::region_map::{RegionKind, RegionMap, analyze_regions};
use crate::{TraceOptions, TraceOutput, TraceSettings, trace_rgba_with_options};

/// Optional ONNX perception outputs fed into [`trace_with_kernel`].
/// Every field is optional; when all are `None`, the kernel runs in pure-math mode.
#[derive(Default)]
pub struct PerceptionBundle<'a> {
    /// Foreground alpha/mask (`0..=255`, length `w*h`) from `BiRefNet` / `RemoveBg`.
    pub fg_mask: Option<&'a [u8]>,
    /// Cleaned 1× RGBA buffer from `NAFNet` / `SCUNet` / `SwinIR` (`DeGrain`).
    pub degrained_rgba: Option<&'a [u8]>,
    /// Flat base RGBA buffer from `DeHalftone` clean head.
    pub dehalftone_clean_rgba: Option<&'a [u8]>,
    /// Halftone dot mask (`0..=255`, length `w*h`) from `DeHalftone` mask head.
    pub halftone_mask: Option<&'a [u8]>,
    /// Per-pixel semantic region class (`0..=5`, length `w*h`) from `RegionSeg`.
    pub region_classes: Option<&'a [u8]>,
    /// Instance segmentation masks from `SAM 2.1` / `EdgeSAM`.
    pub object_masks: Option<&'a [ObjectMask]>,
}

/// Execution policy for [`trace_with_kernel`].
#[derive(Debug, Clone)]
pub struct KernelConfig {
    pub base_settings: TraceSettings,
    pub base_options: TraceOptions,
    /// When `true` and a `halftone_mask` is supplied, emits parametric `<circle>` dots
    /// in `<g id="Halftone">`. When `false`, leaves the vector clean & flat.
    pub emit_halftone_circles: bool,
    /// When `true`, gates comic hatching restoration strictly inside `Hatching` tiles.
    pub restore_hatching: bool,
    /// When `true`, cleans crumpled paper background via `fg_mask`, `region_classes`,
    /// or border-connected pure-math `BgPaper` tiles (preserving interior whites!).
    pub normalize_paper_bg: bool,
    /// When `true`, promotes near-straight curve stretches to exact `L` lines, locks hard
    /// corners, and consolidates near-duplicate fill colors via OKLab ΔE.
    pub optimize_geometry: bool,
    pub halftone: HalftoneConfig,
}

impl Default for KernelConfig {
    fn default() -> Self {
        Self {
            base_settings: TraceSettings::default(),
            base_options: TraceOptions::default(),
            emit_halftone_circles: true,
            restore_hatching: true,
            normalize_paper_bg: true,
            optimize_geometry: true,
            halftone: HalftoneConfig::default(),
        }
    }
}

/// Combined tracing result and perceptual kernel diagnostics.
#[derive(Debug, Clone)]
pub struct KernelOutput {
    pub trace: TraceOutput,
    pub region_map: RegionMap,
    pub halftone_dots: usize,
    pub hatching_strokes: usize,
    pub paper_pixels_cleaned: usize,
    pub object_groups: usize,
}

#[inline]
fn luma_chroma(r: u8, g: u8, b: u8) -> (f32, u8) {
    let l = 0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32;
    let c = r.max(g).max(b) - r.min(g).min(b);
    (l, c)
}

/// Finds `BgPaper` tiles connected to the image border via 4-neighbor BFS so interior
/// white elements (eyes, ice cubes, shirts) are never mistaken for outer paper background.
fn border_connected_paper_tiles(rmap: &RegionMap) -> Vec<bool> {
    let n = rmap.cols * rmap.rows;
    let mut connected = vec![false; n];
    if rmap.cols == 0 || rmap.rows == 0 || rmap.tiles.len() != n {
        return connected;
    }
    let mut q = VecDeque::new();
    let push_if_paper = |c: usize, r: usize, conn: &mut [bool], q: &mut VecDeque<(usize, usize)>| {
        let idx = r * rmap.cols + c;
        if !conn[idx] && rmap.tiles[idx].kind == RegionKind::BgPaper {
            conn[idx] = true;
            q.push_back((c, r));
        }
    };
    for c in 0..rmap.cols {
        push_if_paper(c, 0, &mut connected, &mut q);
        push_if_paper(c, rmap.rows - 1, &mut connected, &mut q);
    }
    for r in 0..rmap.rows {
        push_if_paper(0, r, &mut connected, &mut q);
        push_if_paper(rmap.cols - 1, r, &mut connected, &mut q);
    }
    while let Some((c, r)) = q.pop_front() {
        if c > 0 {
            push_if_paper(c - 1, r, &mut connected, &mut q);
        }
        if c + 1 < rmap.cols {
            push_if_paper(c + 1, r, &mut connected, &mut q);
        }
        if r > 0 {
            push_if_paper(c, r - 1, &mut connected, &mut q);
        }
        if r + 1 < rmap.rows {
            push_if_paper(c, r + 1, &mut connected, &mut q);
        }
    }
    connected
}

/// Runs the full region-aware Rust kernel pipeline using any available ONNX perception maps.
pub fn trace_with_kernel(
    src_rgba: &[u8],
    width: u32,
    height: u32,
    perception: &PerceptionBundle<'_>,
    cfg: &KernelConfig,
) -> Result<KernelOutput, String> {
    let w = width as usize;
    let h = height as usize;
    let expected = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| "Dimensi gambar tidak valid.".to_string())?;
    if width == 0 || height == 0 || src_rgba.len() != expected {
        return Err("Data piksel sumber tidak valid.".to_string());
    }
    let n_px = w * h;

    // 1. Build spatial RegionMap (prefer ONNX pixel classes when provided).
    let region_map = if let Some(cls) = perception.region_classes.filter(|c| c.len() == n_px) {
        RegionMap::from_pixel_classes(cls, width, height)
    } else {
        analyze_regions(src_rgba, width, height)
    };

    // 2. Select cleanest base RGBA buffer without mutating caller memory.
    let base_slice = perception
        .dehalftone_clean_rgba
        .filter(|b| b.len() == expected)
        .or_else(|| perception.degrained_rgba.filter(|b| b.len() == expected))
        .unwrap_or(src_rgba);
    let mut work = base_slice.to_vec();

    // 3. Paper background normalization.
    let mut paper_pixels_cleaned = 0usize;
    let mut bg_already_transparent = false;
    let make_transparent = cfg.base_settings.remove_bg;

    if cfg.normalize_paper_bg {
        if let Some(fg) = perception.fg_mask.filter(|m| m.len() == n_px) {
            // Estimate outer paper background color from border pixels marked background (`fg < 96`)
            // so warm cream/vintage paper (e.g. RGB(251,238,218), chroma ~33) is cleaned cleanly
            // while dark ink or vibrant text missed by the mask stays protected.
            let mut br_sum = 0u64;
            let mut bg_sum = 0u64;
            let mut bb_sum = 0u64;
            let mut b_cnt = 0u64;
            let border_band = 6usize.min(w.min(h) / 4).max(1);
            for y in 0..h {
                for x in 0..w {
                    if y >= border_band && y + border_band < h && x >= border_band && x + border_band < w {
                        continue;
                    }
                    let idx = y * w + x;
                    if fg[idx] < 96 {
                        let p = idx * 4;
                        if work[p + 3] >= 128 {
                            let (lum, chr) = luma_chroma(work[p], work[p + 1], work[p + 2]);
                            if lum >= 195.0 && chr <= 52 {
                                br_sum += work[p] as u64;
                                bg_sum += work[p + 1] as u64;
                                bb_sum += work[p + 2] as u64;
                                b_cnt += 1;
                            }
                        }
                    }
                }
            }
            let border_paper = (b_cnt >= 16).then(|| {
                (
                    (br_sum / b_cnt) as i32,
                    (bg_sum / b_cnt) as i32,
                    (bb_sum / b_cnt) as i32,
                )
            });

            for i in 0..n_px {
                if fg[i] < 96 {
                    let p = i * 4;
                    if work[p + 3] != 0 {
                        // Safety gate: never erase ink/colored text or logos (e.g. phone numbers / checkerboards)
                        // that a salient-object mask might miss. Only drop pixels that actually look like paper/bg.
                        let (r, g, b) = (work[p], work[p + 1], work[p + 2]);
                        let (lum, chr) = luma_chroma(r, g, b);
                        let is_neutral_paper = lum >= 200.0 && chr <= 28;
                        let is_warm_border_paper = border_paper.is_some_and(|(pr, pg, pb)| {
                            lum >= 195.0
                                && chr <= 52
                                && (r as i32 - pr).abs()
                                    .max((g as i32 - pg).abs())
                                    .max((b as i32 - pb).abs())
                                    <= 32
                        });
                        if is_neutral_paper || is_warm_border_paper {
                            work[p + 3] = 0;
                            paper_pixels_cleaned += 1;
                        }
                    }
                }
            }
            if paper_pixels_cleaned > 0 {
                bg_already_transparent = true;
            }
        } else if let Some(cls) = perception.region_classes.filter(|c| c.len() == n_px) {
            for i in 0..n_px {
                if cls[i] == RegionKind::BgPaper as u8 {
                    let p = i * 4;
                    let (lum, chr) = luma_chroma(work[p], work[p + 1], work[p + 2]);
                    if lum >= 200.0 && chr <= 28 {
                        if make_transparent {
                            work[p + 3] = 0;
                        } else {
                            work[p] = 255;
                            work[p + 1] = 255;
                            work[p + 2] = 255;
                        }
                        paper_pixels_cleaned += 1;
                    }
                }
            }
        } else {
            // Pure-math fallback: only snap border-connected BgPaper tiles so interior whites stay safe.
            let paper_tiles = border_connected_paper_tiles(&region_map);
            let ts = region_map.tile_size as usize;
            if ts > 0 && !paper_tiles.is_empty() {
                for y in 0..h {
                    let tr = (y / ts).min(region_map.rows - 1);
                    for x in 0..w {
                        let tc = (x / ts).min(region_map.cols - 1);
                        if !paper_tiles[tr * region_map.cols + tc] {
                            continue;
                        }
                        let p = (y * w + x) * 4;
                        if work[p + 3] < 128 {
                            continue;
                        }
                        let (lum, chr) = luma_chroma(work[p], work[p + 1], work[p + 2]);
                        if lum >= 210.0 && chr <= 24 {
                            if make_transparent {
                                if work[p + 3] != 0 {
                                    work[p + 3] = 0;
                                    paper_pixels_cleaned += 1;
                                }
                            } else if work[p] != 255 || work[p + 1] != 255 || work[p + 2] != 255 {
                                work[p] = 255;
                                work[p + 1] = 255;
                                work[p + 2] = 255;
                                paper_pixels_cleaned += 1;
                            }
                        }
                    }
                }
            }
        }
    }

    // 4. Optional hatching restoration gated strictly to Hatching tiles.
    let mut hatching_xml = String::new();
    let mut hatching_strokes = 0usize;
    if cfg.restore_hatching && region_map.summary().has_hatching {
        let mut hatch_buf = work.clone();
        let report = restore_comic_hatching_rgba(&mut hatch_buf, width, height);
        let kept: Vec<_> = report
            .strokes
            .into_iter()
            .filter(|st| {
                let mx = ((st.x0 + st.x1) * 0.5).clamp(0.0, width.saturating_sub(1) as f32) as u32;
                let my = ((st.y0 + st.y1) * 0.5).clamp(0.0, height.saturating_sub(1) as f32) as u32;
                region_map.kind_at(mx, my) == Some(RegionKind::Hatching)
            })
            .collect();
        if !kept.is_empty() {
            // Only swap in restored background where hatching actually produced kept strokes.
            work = hatch_buf;
            hatching_strokes = kept.len();
            hatching_xml.push_str(r#"<g id="Arsir">"#);
            for st in &kept {
                hatching_xml.push_str(&st.to_tapered_svg_path());
            }
            hatching_xml.push_str("</g>");
        }
    }

    // 5. Trace cleaned working buffer with the deterministic Rust vector engine.
    let mut trace_settings = cfg.base_settings;
    if bg_already_transparent {
        trace_settings.remove_bg = false;
    }
    let mut trace = trace_rgba_with_options(&work, width, height, trace_settings, &cfg.base_options)?;
    if bg_already_transparent {
        trace.transparent = true;
    }

    // 5b. Pure-Rust straight-line promotion, sharp corner locking & OKLab swatch dedup.
    // Run before semantic `<g id="obj-...">` grouping and halftone/hatching injection.
    // Skip if `trace_rgba_with_options` already ran it (`rapikan >= 15 && mode != Gray`).
    let already_optimized = trace_settings.rapikan >= 15 && trace_settings.mode != crate::UiMode::Gray;
    if cfg.optimize_geometry && !already_optimized {
        let scale = (width.max(height) as f64 / 1200.0).clamp(0.75, 2.5);
        let post_cfg = SvgPostConfig {
            corner_angle_deg: 36.0,
            line_fit_tolerance: 0.75 * scale,
            min_line_len: 4.0 * scale,
            merge_color_delta_e: 0.028,
            min_path_area: 4.0 * scale * scale,
            simplify_tol_px: 0.9 * scale,
        };
        let (opt_svg, post_stats) = optimize_svg_geometry_and_colors(&trace.svg, &post_cfg);
        trace.svg = opt_svg;
        trace.paths = trace.paths.saturating_sub(post_stats.dropped_micro_paths);
    }

    // 6. Optional parametric semantic object grouping (run before injecting overlay layers
    //    so `<g id="Arsir">` and `<g id="Halftone">` stay cleanly separated).
    let mut object_groups = 0usize;
    if let Some(masks) = perception.object_masks.filter(|m| !m.is_empty()) {
        let grouped = group_svg_by_object_masks(&trace.svg, width, height, masks);
        object_groups = grouped.matches(r#"<g id="obj-"#).count();
        trace.svg = grouped;
    }

    // 7. Inject gated hatching layer if any.
    if !hatching_xml.is_empty() {
        trace.svg = inject_svg_layer(&trace.svg, &hatching_xml);
    }

    // 8. Optional parametric halftone `<circle>` layer.
    let mut halftone_dots = 0usize;
    if cfg.emit_halftone_circles {
        if let Some(hmask) = perception.halftone_mask.filter(|m| m.len() == n_px) {
            let dots = extract_halftone_dots(hmask, src_rgba, width, height, &cfg.halftone);
            halftone_dots = dots.len();
            if halftone_dots > 0 {
                let ht_xml = render_halftone_svg_group(&dots);
                trace.svg = inject_svg_layer(&trace.svg, &ht_xml);
            }
        }
    }

    trace.bytes = trace.svg.len();

    Ok(KernelOutput {
        trace,
        region_map,
        halftone_dots,
        hatching_strokes,
        paper_pixels_cleaned,
        object_groups,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Preset;

    #[test]
    fn kernel_cleans_crumpled_paper_and_emits_halftone_circles() {
        let (w, h) = (128u32, 128u32);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        let mut hmask = vec![0u8; (w * h) as usize];

        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) as usize;
                let wave = ((x as f32 * 0.14).sin() * 8.0 + (y as f32 * 0.11).cos() * 7.0).round();
                let pv = (238.0 + wave).clamp(220.0, 250.0) as u8;
                let mut rgb = [pv, pv, pv.saturating_sub(3)];
                // Solid red square inside center.
                if (32..96).contains(&x) && (32..96).contains(&y) {
                    rgb = [220, 45, 40];
                }
                rgba[i * 4] = rgb[0];
                rgba[i * 4 + 1] = rgb[1];
                rgba[i * 4 + 2] = rgb[2];
                rgba[i * 4 + 3] = 255;
            }
        }

        // 3x3 halftone dot mask inside the square.
        for ry in 0..3 {
            for rx in 0..3 {
                let cx = 48.5 + rx as f32 * 16.0;
                let cy = 48.5 + ry as f32 * 16.0;
                for y in 36..92 {
                    for x in 36..92 {
                        let d = (x as f32 + 0.5 - cx).hypot(y as f32 + 0.5 - cy);
                        if d <= 2.5 {
                            let i = (y * w + x) as usize;
                            hmask[i] = 235;
                            rgba[i * 4] = 20;
                            rgba[i * 4 + 1] = 20;
                            rgba[i * 4 + 2] = 20;
                        }
                    }
                }
            }
        }

        let cfg = KernelConfig {
            base_settings: Preset::SablonGrunge.settings(),
            base_options: Preset::SablonGrunge.options(),
            ..KernelConfig::default()
        };
        let perception = PerceptionBundle {
            halftone_mask: Some(&hmask),
            ..PerceptionBundle::default()
        };
        let out = trace_with_kernel(&rgba, w, h, &perception, &cfg).expect("kernel trace");
        assert!(out.paper_pixels_cleaned > 1000, "expected paper pixels cleaned");
        assert_eq!(out.halftone_dots, 9, "expected 9 halftone dots");
        assert!(out.trace.svg.contains(r#"<g id="Halftone">"#));
        assert_eq!(out.trace.svg.matches("<circle ").count(), 9);
        assert!(out.trace.svg.ends_with("</svg>"));
    }

    #[test]
    fn kernel_optimize_geometry_preserves_valid_svg_and_layers() {
        let (w, h) = (128u32, 128u32);
        let mut rgba = vec![255u8; (w * h * 4) as usize];
        let mut hmask = vec![0u8; (w * h) as usize];
        for y in 24..104 {
            for x in 24..104 {
                let i = (y * w + x) as usize;
                rgba[i * 4] = 98;
                rgba[i * 4 + 1] = 141;
                rgba[i * 4 + 2] = 165;
            }
        }
        // Single halftone dot mask.
        for y in 60..66 {
            for x in 60..66 {
                let d = (x as f32 + 0.5 - 63.0).hypot(y as f32 + 0.5 - 63.0);
                if d <= 2.4 {
                    let i = (y * w + x) as usize;
                    hmask[i] = 240;
                    rgba[i * 4] = 15;
                    rgba[i * 4 + 1] = 15;
                    rgba[i * 4 + 2] = 15;
                }
            }
        }
        let cfg = KernelConfig {
            base_settings: Preset::Ilustrasi.settings(),
            base_options: Preset::Ilustrasi.options(),
            optimize_geometry: true,
            ..KernelConfig::default()
        };
        let perception = PerceptionBundle {
            halftone_mask: Some(&hmask),
            ..PerceptionBundle::default()
        };
        let out = trace_with_kernel(&rgba, w, h, &perception, &cfg).expect("opt kernel trace");
        assert!(out.trace.svg.starts_with("<svg"));
        assert!(out.trace.svg.ends_with("</svg>"));
        assert!(out.trace.svg.contains(r#"<g id="Halftone">"#));
        assert_eq!(out.trace.svg.matches("<circle ").count(), 1);
        assert!(out.trace.paths >= 1);
    }
}
