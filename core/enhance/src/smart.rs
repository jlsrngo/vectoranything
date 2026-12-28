//! Smart image profiling, pipeline planning, and 2-layer Ink+Flat orchestration.
//!
//! Instead of blindly sharpening every image, [`inspect_image_profile`] measures
//! resolution, JPEG blockiness, edge softness, dark-ink presence, smooth gradient
//! shading, and flat-art vs photo statistics in a few milliseconds, then
//! [`plan_smart_pipeline`] selects only the stages and models that genuinely help.

use crate::{
    EnhanceError, Enhancer, ModelKind, has_soft_edges, jpeg_blockiness, looks_flat_or_mono, luma_at,
};

/// Fast statistical analysis (<5 ms) driving smart model orchestration and tracer settings.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageProfile {
    pub width: u32,
    pub height: u32,
    pub low_res: bool,
    pub jpeg_blocky: bool,
    pub soft_edges: bool,
    pub is_flat_art: bool,
    pub is_pure_bw: bool,
    /// Significant dark-neutral outlines, hatching, or small dark text.
    pub has_dark_ink: bool,
    /// Gentle continuous shading ramps (e.g. coin sheen, soft shadows) where
    /// flat-only quantization would crack into jagged color islands.
    pub has_gradients: bool,
    /// Fraction of sampled pixels belonging to smooth color ramps (`0.0..=1.0`).
    pub gradient_ratio: f32,
    /// Fraction of sampled pixels belonging to dark-neutral ink (`0.0..=1.0`).
    pub ink_ratio: f32,
    /// Mean saturation (`0.0..=1.0`) of chromatic sampled pixels.
    pub mean_sat: f32,
    /// Fraction of chromatic pixels already strongly saturated (`sat >= 0.65`).
    pub high_sat_ratio: f32,
    /// Number of significant coarse 16×16×16 RGB color bins (`>= 0.2%` coverage each).
    pub distinct_color_bins: u32,
    /// Fraction of high-contrast edge samples exhibiting overshoot/fringe/bleed (`0.0..=1.0`).
    pub halo_edge_ratio: f32,
}

/// High-level pipeline route selected automatically by the Smart Router.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RoutePreset {
    /// Pure monochrome/line-art input routed through `LineArtContour` (+ optional `SpanArt`).
    BwLineArt,
    /// Flat solid-color logo/icon routed through `SpanArt` / `Upscale4xExternal` / `VectorRefine`.
    FlatLogo,
    /// Colored inked cartoon/illustration routed through `Restore1x` / `InkFlat` + selective `PathRefiner`.
    Comic2Layer,
    /// Natural photograph / continuous shading routed through `SpanPhoto` with SVG gradients preserved.
    PhotoClean,
    /// Already large and sharp: skip AI raster preprocessing and trace directly.
    DirectTrace,
}

impl RoutePreset {
    pub fn label(self) -> &'static str {
        match self {
            RoutePreset::BwLineArt => "Line Art B&W",
            RoutePreset::FlatLogo => "Logo / Flat Solid",
            RoutePreset::Comic2Layer => "Kartun 2-Layer",
            RoutePreset::PhotoClean => "Foto / Gradasi",
            RoutePreset::DirectTrace => "Trace Langsung",
        }
    }
}

/// Availability snapshot of the optional OCR + Font Matching model stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct OcrStackPlan {
    pub det: bool,
    pub rec: bool,
    pub font_dna: bool,
    pub storia_font: bool,
}

impl OcrStackPlan {
    pub fn ready_for_ocr(&self) -> bool {
        self.det && self.rec
    }

    pub fn ready_for_font_match(&self) -> bool {
        self.ready_for_ocr() && (self.font_dna || self.storia_font)
    }
}

/// Actionable execution plan decided before running any AI model or tracer pass.
#[derive(Debug, Clone, PartialEq)]
pub struct SmartPlan {
    pub profile: ImageProfile,
    /// High-level route selected by the Smart Router.
    pub route_preset: RoutePreset,
    /// Optional 2×/4× sharpening / de-JPEG model (`None` when image is already sharp & large!).
    pub upscale: Option<ModelKind>,
    /// Optional B&W line art extractor (`LineArtContour` for monochrome line art / ink sketches).
    pub lineart_model: Option<ModelKind>,
    /// Exact 2-head separator selected (`Restore1x` preferred over `InkFlat`).
    pub ink_separator: Option<ModelKind>,
    /// True when `Restore1x` / `InkFlat` should run.
    pub separate_ink_flat: bool,
    /// Optional 1× raster artifact refiner fallback when `InkFlat` is unavailable.
    pub refine_raster: Option<ModelKind>,
    /// True when selective `PathRefiner` should straighten solid geometric contours
    /// (skipped automatically on ultra-fine comic cross-hatching!).
    pub refine_paths: bool,
    /// Availability of the optional OCR + FontDNA/Storia font matching stack.
    pub ocr_stack: OcrStackPlan,
    /// Ordered list of active ONNX models chosen by the router for this image.
    pub selected_models: Vec<ModelKind>,
    /// True when tracer should preserve smooth `<linearGradient>` shading instead of cracking it.
    pub use_gradients: bool,
    /// True when `dehalo_structural` should clean edge overshoots/bleeds before tracing.
    pub use_dehalo_structural: bool,
    /// Adaptive highlight-safe saturation factor (`1.00` = neutral, up to `1.22` for muted art).
    pub saturation_factor: f32,
    /// Recommended B&W ink threshold (0..=100) for separated ink layers.
    pub ink_threshold: u8,
    /// Algorithmically recommended palette count based on `distinct_color_bins`.
    pub recommended_colors: u32,
    /// Algorithmically recommended ColorMerge level (`0`=Ringan, `1`=Sedang, `2`=Maksimal).
    pub recommended_color_merge: u8,
    /// Algorithmically recommended smoothing level (`0..=100`).
    pub recommended_smoothing: u32,
    /// Concise Indonesian explanation of why each stage was enabled or skipped.
    pub reason: String,
}

/// Two pixel-aligned RGBA8 layers ready for `tracer::trace_separated_layers`.
#[derive(Debug, Clone)]
pub struct SeparatedLayers {
    pub flat_rgba: Vec<u8>,
    pub ink_rgba: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub backend: &'static str,
    pub model_name: String,
    pub plan: SmartPlan,
}

/// Inspects an RGBA8 image in `< 5 ms` without invoking any ONNX model.
pub fn inspect_image_profile(rgba: &[u8], width: u32, height: u32) -> ImageProfile {
    let (w, h) = (width as usize, height as usize);
    if w < 8 || h < 8 || rgba.len() != w * h * 4 {
        return ImageProfile {
            width,
            height,
            low_res: false,
            jpeg_blocky: false,
            soft_edges: false,
            is_flat_art: true,
            is_pure_bw: false,
            has_dark_ink: false,
            has_gradients: false,
            gradient_ratio: 0.0,
            ink_ratio: 0.0,
            mean_sat: 0.0,
            high_sat_ratio: 0.0,
            distinct_color_bins: 0,
            halo_edge_ratio: 0.0,
        };
    }

    let low_res = w.max(h) <= 480 || w.min(h) <= 320;
    let jpeg_blocky = jpeg_blockiness(rgba, w, h);
    let soft_edges = w.max(h) <= 1280 && has_soft_edges(rgba, w, h);
    let is_flat_art = looks_flat_or_mono(rgba, w, h);

    // Single fast strided pass for ink, B&W, gradients, saturation, histogram, and edge halos.
    let step = (w.max(h) / 220).max(1);
    let mut bins = [0u32; 4096];
    let (mut total, mut ink_cnt, mut chroma_cnt, mut grad_cnt) = (0u64, 0u64, 0u64, 0u64);
    let (mut sat_sum, mut high_sat_cnt) = (0.0_f64, 0u64);
    let (mut edge_cnt, mut halo_cnt) = (0u64, 0u64);

    for y in (4..h.saturating_sub(4)).step_by(step) {
        for x in (4..w.saturating_sub(4)).step_by(step) {
            let i = (y * w + x) * 4;
            if rgba[i + 3] < 64 {
                continue;
            }
            let (r, g, b) = (rgba[i], rgba[i + 1], rgba[i + 2]);
            let maxc = r.max(g).max(b);
            let minc = r.min(g).min(b);
            let chroma = maxc - minc;
            let lum = luma_at(rgba, w, x, y);
            total += 1;

            let bin_idx = (((r >> 4) as usize) << 8) | (((g >> 4) as usize) << 4) | ((b >> 4) as usize);
            bins[bin_idx] = bins[bin_idx].saturating_add(1);

            if chroma > 24 {
                chroma_cnt += 1;
                let sat = chroma as f64 / maxc.max(1) as f64;
                sat_sum += sat;
                if sat >= 0.65 {
                    high_sat_cnt += 1;
                }
            }
            if lum < 64.0 && chroma <= 32 {
                ink_cnt += 1;
            }
            // High-contrast edge overshoot / undershoot / ringing check.
            let lx_prev = luma_at(rgba, w, x - 1, y);
            let lx_next = luma_at(rgba, w, x + 1, y);
            let ly_prev = luma_at(rgba, w, x, y - 1);
            let ly_next = luma_at(rgba, w, x, y + 1);
            let span_x = (lx_next - lx_prev).abs();
            let span_y = (ly_next - ly_prev).abs();
            if span_x >= 55.0 || span_y >= 55.0 {
                edge_cnt += 1;
                let (p0, p1) = if span_x >= span_y {
                    (lx_prev, lx_next)
                } else {
                    (ly_prev, ly_next)
                };
                if lum > p0.max(p1) + 12.0 || lum < p0.min(p1) - 12.0 {
                    halo_cnt += 1;
                }
            }
            // Smooth ramp detector over +-4px: nonzero steady change (wide in [1.0, 48.0])
            // spread smoothly across the 8px window (1px step < 40% of wide) on non-ink pixels.
            if lum >= 70.0 && chroma >= 14 {
                let wx = (luma_at(rgba, w, x + 4, y) - luma_at(rgba, w, x - 4, y)).abs();
                let wy = (luma_at(rgba, w, x, y + 4) - luma_at(rgba, w, x, y - 4)).abs();
                let wide = wx.max(wy);
                if (1.0..=48.0).contains(&wide) {
                    let sx = (lx_next - lum).abs().max((lum - lx_prev).abs());
                    let sy = (ly_next - lum).abs().max((lum - ly_prev).abs());
                    let sharp = sx.max(sy);
                    if sharp <= wide * 0.42 + 0.5 && sharp <= 12.0 {
                        grad_cnt += 1;
                    }
                }
            }
        }
    }

    let denom = total.max(1) as f32;
    let ink_ratio = ink_cnt as f32 / denom;
    let grad_ratio = grad_cnt as f32 / denom;
    let is_pure_bw = total > 0 && chroma_cnt * 100 <= total * 3;
    let has_dark_ink = ink_ratio >= 0.035;
    let has_gradients = !is_pure_bw && grad_ratio >= 0.045;
    let mean_sat = if chroma_cnt > 0 {
        (sat_sum / chroma_cnt as f64) as f32
    } else {
        0.0
    };
    let high_sat_ratio = if chroma_cnt > 0 {
        high_sat_cnt as f32 / chroma_cnt as f32
    } else {
        0.0
    };
    let min_bin_hits = (total / 500).max(1) as u32;
    let distinct_color_bins = bins.iter().filter(|&&c| c >= min_bin_hits).count() as u32;
    let halo_edge_ratio = if edge_cnt > 0 {
        halo_cnt as f32 / edge_cnt as f32
    } else {
        0.0
    };

    ImageProfile {
        width,
        height,
        low_res,
        jpeg_blocky,
        soft_edges,
        is_flat_art,
        is_pure_bw,
        has_dark_ink,
        has_gradients,
        gradient_ratio: grad_ratio,
        ink_ratio,
        mean_sat,
        high_sat_ratio,
        distinct_color_bins,
        halo_edge_ratio,
    }
}

/// Decides the smartest preprocessing + tracing pipeline using only *installed* models.
///
/// Key rules:
/// - **Do not blindly sharpen:** crisp large images with no JPEG blocks skip 2× sharpening unless
///   thin dark ink on a compact (<1100 px) colored illustration benefits from 2× separation.
/// - **Separate Ink & Color** when `InkFlat` is available on colored ink-outlined artwork.
/// - **Preserve smooth gradients** instead of cracking coin/shading ramps into jagged islands.
/// - **Use `VectorRefine`** only as a fallback when `InkFlat` is absent (avoids over-flattening).
/// - **Keep `PathRefiner` selective** (`refine_paths`) — never distort fine comic cross-hatching.
pub fn plan_smart_pipeline(enhancer: &Enhancer, rgba: &[u8], width: u32, height: u32) -> SmartPlan {
    let p = inspect_image_profile(rgba, width, height);
    let has = |k: ModelKind| enhancer.model_path(k).is_file();

    let max_dim = width.max(height);
    let has_restore1x = has(ModelKind::Restore1x);
    let has_inkflat_only = has(ModelKind::InkFlat);
    let has_inkflat = has_restore1x || has_inkflat_only;
    let has_lineart_contour = has(ModelKind::LineArtContour);
    let has_pathref = has(ModelKind::PathRefiner);
    let has_vref = has(ModelKind::VectorRefine);
    let ocr_stack = OcrStackPlan {
        det: has(ModelKind::OcrDet),
        rec: has(ModelKind::OcrRec),
        font_dna: has(ModelKind::FontDna),
        storia_font: has(ModelKind::StoriaFont),
    };

    // 1. Decide whether 2×/4× sharpening / de-JPEG actually helps.
    let ultra_low_res = max_dim <= 200;
    let needs_2x_for_ink = p.has_dark_ink && !p.is_pure_bw && max_dim <= 1100;
    let needs_sr = p.low_res || p.jpeg_blocky || p.soft_edges || needs_2x_for_ink;

    // For pure B&W line art, prefer LineArtContour when available (skipping redundant 2× unless tiny/blocky).
    let lineart_model = if p.is_pure_bw && has_lineart_contour {
        Some(ModelKind::LineArtContour)
    } else {
        None
    };

    let upscale = if needs_sr && (lineart_model.is_none() || p.low_res || p.jpeg_blocky) {
        let candidates: &[ModelKind] = if p.is_flat_art || p.is_pure_bw {
            if ultra_low_res {
                &[
                    ModelKind::Upscale4xExternal,
                    ModelKind::SpanArt,
                    ModelKind::SpanPhoto,
                    ModelKind::RestoreLogo,
                ]
            } else if p.jpeg_blocky && !p.low_res && has(ModelKind::RestoreLogo) {
                &[ModelKind::SpanArt, ModelKind::RestoreLogo, ModelKind::SpanPhoto]
            } else {
                &[ModelKind::SpanArt, ModelKind::SpanPhoto, ModelKind::RestoreLogo]
            }
        } else if ultra_low_res {
            &[
                ModelKind::Upscale4xExternal,
                ModelKind::SpanPhoto,
                ModelKind::SpanArt,
                ModelKind::RestoreLogo,
            ]
        } else {
            &[ModelKind::SpanPhoto, ModelKind::SpanArt, ModelKind::RestoreLogo]
        };
        candidates.iter().copied().find(|&k| has(k))
    } else {
        None
    };

    // 2. Decide 2-layer Ink+Flat separation (explicitly naming Restore1x vs InkFlat).
    let ink_separator = if has_inkflat && p.has_dark_ink && !p.is_pure_bw && (p.is_flat_art || p.ink_ratio >= 0.06) {
        Some(if has_restore1x { ModelKind::Restore1x } else { ModelKind::InkFlat })
    } else {
        None
    };
    let separate_ink_flat = ink_separator.is_some();

    // 3. Fallback 1× raster refiner only when InkFlat is absent and image is damaged flat art.
    let refine_raster = if !separate_ink_flat && !p.is_pure_bw && has_vref && p.is_flat_art && (p.jpeg_blocky || p.soft_edges) {
        Some(ModelKind::VectorRefine)
    } else {
        None
    };

    // 4. Selective PathRefiner (safe only for non-hatching geometric shapes; tracer guards contours).
    let refine_paths = has_pathref && p.is_flat_art && !p.is_pure_bw;

    // 5. High-level route preset classification.
    let route_preset = if p.is_pure_bw {
        RoutePreset::BwLineArt
    } else if separate_ink_flat || (p.has_dark_ink && p.is_flat_art) {
        RoutePreset::Comic2Layer
    } else if p.is_flat_art {
        if upscale.is_none() && refine_raster.is_none() && !refine_paths {
            RoutePreset::DirectTrace
        } else {
            RoutePreset::FlatLogo
        }
    } else if upscale.is_some() || p.has_gradients {
        RoutePreset::PhotoClean
    } else {
        RoutePreset::DirectTrace
    };

    // 6. Ordered active model list for transparent logging & routing.
    let mut selected_models = Vec::new();
    if let Some(k) = upscale {
        selected_models.push(k);
    }
    if let Some(k) = lineart_model {
        selected_models.push(k);
    }
    if let Some(k) = ink_separator {
        selected_models.push(k);
    }
    if let Some(k) = refine_raster {
        selected_models.push(k);
    }
    if refine_paths {
        selected_models.push(ModelKind::PathRefiner);
    }

    // 7. Gradient preservation prevents cracked color islands inside coins/shading.
    let use_gradients = p.has_gradients && !p.is_pure_bw;

    // 8. Ink threshold tuned for fine cross-hatching vs bold logos.
    let ink_threshold = if p.ink_ratio >= 0.08 && !p.is_pure_bw {
        42 // rescues continuous thin cross-hatching & small banner text
    } else {
        52 // cleaner strokes for bold logos & silhouettes
    };

    // 9. Adaptive De-Halo Struktural (flat/inked art with edge halos/bleeds; skips B&W and real photos).
    let use_dehalo_structural = !p.is_pure_bw
        && (p.is_flat_art || p.has_dark_ink)
        && (p.halo_edge_ratio >= 0.03 || p.jpeg_blocky || p.soft_edges || p.has_dark_ink);

    // 10. Adaptive highlight-safe Vivid boost based on image type & existing saturation.
    let saturation_factor = if p.is_pure_bw {
        1.00
    } else if !p.is_flat_art && !p.has_dark_ink {
        // Natural photo: keep skin/foliage realistic; lift only visibly dull shots.
        if p.mean_sat < 0.28 { 1.06 } else { 1.00 }
    } else if p.mean_sat >= 0.50 || p.high_sat_ratio >= 0.45 {
        1.00 // already vibrant: preserve exact gold/amber/skin hues without orange shift
    } else if p.mean_sat >= 0.36 {
        1.10
    } else if p.mean_sat >= 0.22 {
        1.16 // gentle lift for muted/washed comic posters
    } else {
        1.20
    };

    // 11. Algorithmic palette count, ColorMerge level (0=Ringan, 1=Sedang, 2=Maksimal), and smoothing.
    let recommended_colors = if p.is_pure_bw {
        2
    } else if p.is_flat_art && !p.has_dark_ink {
        p.distinct_color_bins.saturating_add(2).clamp(6, 14)
    } else if p.has_dark_ink {
        p.distinct_color_bins.clamp(12, 24)
    } else {
        p.distinct_color_bins.clamp(24, 36)
    };
    let recommended_color_merge = if p.is_flat_art && !p.has_dark_ink {
        2 // Maksimal: clean flat logo/sticker
    } else if p.has_dark_ink {
        1 // Sedang: comic/illustration
    } else {
        0 // Ringan: photo/soft shading
    };
    let recommended_smoothing = if p.has_dark_ink && p.ink_ratio >= 0.08 {
        22 // preserves fine cross-hatching & tiny banner text
    } else if p.is_flat_art {
        38 // silky curves for flat logos/icons
    } else {
        30
    };

    let mut notes = vec![format!("[{}]", route_preset.label())];
    match upscale {
        Some(k) => notes.push(format!("{} (perlu penajaman/{}×)", k.label(), k.scale())),
        None => notes.push("lewati penajaman (resolusi sudah tajam/besar)".to_string()),
    }
    if let Some(lk) = lineart_model {
        notes.push(format!("ekstrak garis B&W via {}", lk.label()));
    }
    if let Some(sk) = ink_separator {
        let model_tag = if sk == ModelKind::Restore1x { "Restore 1×" } else { "InkFlat" };
        notes.push(format!("pisah/pulihkan via {model_tag}"));
    } else if refine_raster.is_some() {
        notes.push("rapikan bercak 1× via VectorRefine".to_string());
    }
    if use_dehalo_structural {
        notes.push(format!("De-Halo Struktural (halo {:.1}%)", p.halo_edge_ratio * 100.0));
    }
    if saturation_factor > 1.01 {
        notes.push(format!("Vivid {:.2}× (sat {:.0}%)", saturation_factor, p.mean_sat * 100.0));
    }
    if use_gradients {
        notes.push(format!("aktifkan gradasi SVG (ramp {:.1}%)", p.gradient_ratio * 100.0));
    }
    if refine_paths {
        notes.push("rapikan sudut geometris selektif via PathRefiner".to_string());
    }
    if ocr_stack.ready_for_font_match() {
        notes.push("OCR+Font siap".to_string());
    } else if ocr_stack.ready_for_ocr() {
        notes.push("OCR siap".to_string());
    }
    notes.push(format!("saran {} warna", recommended_colors));

    SmartPlan {
        profile: p,
        route_preset,
        upscale,
        lineart_model,
        ink_separator,
        separate_ink_flat,
        refine_raster,
        refine_paths,
        ocr_stack,
        selected_models,
        use_gradients,
        use_dehalo_structural,
        saturation_factor,
        ink_threshold,
        recommended_colors,
        recommended_color_merge,
        recommended_smoothing,
        reason: notes.join(" · "),
    }
}

/// Runs tiled `InkFlat ConvNeXt-Tiny` (512×512 tiles, 64px overlap, pad-32) with
/// hybrid color blending and dark-neutral ink-continuity rescue so:
/// - Fine cross-hatching lines never break into dashed dots,
/// - Pure fills outside ink fringes stay true to input colors (zero muddy bleed),
/// - Outlines/text/shadows sit cleanly on the separate `ink_rgba` layer.
pub fn separate_ink_flat_hybrid(
    enhancer: &Enhancer,
    rgba: &[u8],
    width: u32,
    height: u32,
    plan: SmartPlan,
) -> Result<SeparatedLayers, EnhanceError> {
    let restore_path = enhancer.model_path(ModelKind::Restore1x);
    let model_path = if restore_path.is_file() {
        restore_path
    } else {
        enhancer.model_path(ModelKind::InkFlat)
    };
    if !model_path.is_file() {
        return Err(EnhanceError::ModelMissing(model_path));
    }
    #[cfg(feature = "onnx")]
    {
        return run_inkflat_tiled_hybrid(rgba, width, height, &model_path, &enhancer.models_dir, plan);
    }
    #[cfg(not(feature = "onnx"))]
    {
        let _ = (rgba, width, height, plan);
        Err(EnhanceError::RuntimeUnavailable(
            "Fitur AI (ONNX) belum diaktifkan pada build ini. Aktifkan feature `onnx` pada crate `enhance`.",
        ))
    }
}

#[cfg(feature = "onnx")]
fn run_inkflat_tiled_hybrid(
    rgba: &[u8],
    width: u32,
    height: u32,
    model_path: &std::path::Path,
    models_dir: &std::path::Path,
    plan: SmartPlan,
) -> Result<SeparatedLayers, EnhanceError> {
    use ort::value::Tensor;

    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 || rgba.len() != w * h * 4 {
        return Err(EnhanceError::Inference("Ukuran RGBA tidak valid untuk InkFlat.".into()));
    }

    let tile_sz = 512usize;
    let overlap = 64usize;
    let step = tile_sz - overlap;
    let mut ys = Vec::new();
    let mut y = 0usize;
    loop {
        ys.push(y.min(h.saturating_sub(tile_sz)));
        if y + tile_sz >= h {
            break;
        }
        y += step;
    }
    ys.dedup();
    let mut xs = Vec::new();
    let mut x = 0usize;
    loop {
        xs.push(x.min(w.saturating_sub(tile_sz)));
        if x + tile_sz >= w {
            break;
        }
        x += step;
    }
    xs.dedup();

    let model_name = model_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("inkflat_convnext_tiny_v1_fp16.onnx")
        .to_string();

    let (ink_acc, flat_acc, backend) = {
        let res = crate::with_session(model_path, models_dir, |entry| {
            let mut ink_acc = vec![0.0f32; w * h];
            let mut flat_acc = vec![0.0f32; w * h * 3];
            let mut w_acc = vec![0.0f32; w * h];

            for &y0 in &ys {
                for &x0 in &xs {
                    let th = (h - y0).min(tile_sz);
                    let tw = (w - x0).min(tile_sz);
                    let ph = th.div_ceil(32) * 32;
                    let pw = tw.div_ceil(32) * 32;

                    let mut chw = vec![0.0f32; 3 * ph * pw];
                    let plane = ph * pw;
                    for dy in 0..ph {
                        let sy = (y0 + dy.min(th - 1)).min(h - 1);
                        for dx in 0..pw {
                            let sx = (x0 + dx.min(tw - 1)).min(w - 1);
                            let p = (sy * w + sx) * 4;
                            let di = dy * pw + dx;
                            chw[di] = rgba[p] as f32 / 255.0;
                            chw[plane + di] = rgba[p + 1] as f32 / 255.0;
                            chw[2 * plane + di] = rgba[p + 2] as f32 / 255.0;
                        }
                    }

                    let inp = Tensor::from_array(([1usize, 3, ph, pw], chw))
                        .map_err(|e| EnhanceError::Inference(e.to_string()))?;
                    let outs = entry
                        .session
                        .run(ort::inputs!["rgb" => inp])
                        .map_err(|e| EnhanceError::Inference(e.to_string()))?;
                    let (_, o_ink) = outs["ink_alpha"]
                        .try_extract_tensor::<f32>()
                        .map_err(|e| EnhanceError::Inference(e.to_string()))?;
                    let (_, o_flat) = outs["flat_rgb"]
                        .try_extract_tensor::<f32>()
                        .map_err(|e| EnhanceError::Inference(e.to_string()))?;

                    for dy in 0..th {
                        let top = if y0 == 0 { 1.0 } else { ((dy + 1) as f32 / overlap as f32).min(1.0) };
                        let bot = if y0 + th >= h { 1.0 } else { ((th - dy) as f32 / overlap as f32).min(1.0) };
                        let wy = top.min(bot).max(0.05);
                        for dx in 0..tw {
                            let lft = if x0 == 0 { 1.0 } else { ((dx + 1) as f32 / overlap as f32).min(1.0) };
                            let rgt = if x0 + tw >= w { 1.0 } else { ((tw - dx) as f32 / overlap as f32).min(1.0) };
                            let wt = lft.min(rgt).max(0.05) * wy;
                            let idx = (y0 + dy) * w + (x0 + dx);
                            let src_i = dy * pw + dx;
                            ink_acc[idx] += o_ink[src_i].clamp(0.0, 1.0) * wt;
                            flat_acc[idx * 3] += o_flat[src_i].clamp(0.0, 1.0) * wt;
                            flat_acc[idx * 3 + 1] += o_flat[plane + src_i].clamp(0.0, 1.0) * wt;
                            flat_acc[idx * 3 + 2] += o_flat[2 * plane + src_i].clamp(0.0, 1.0) * wt;
                            w_acc[idx] += wt;
                        }
                    }
                }
            }

            for i in 0..w * h {
                let inv = 1.0 / w_acc[i].max(1e-6);
                ink_acc[i] *= inv;
                flat_acc[i * 3] *= inv;
                flat_acc[i * 3 + 1] *= inv;
                flat_acc[i * 3 + 2] *= inv;
            }
            Ok((ink_acc, flat_acc, entry.backend))
        });
        // Release heavy ConvNeXt-Tiny (56 MB) / ConvNeXt-Base (187 MB) immediately to protect 12 GB RAM budget.
        crate::release_session(model_path);
        res?
    };

    // Build boosted continuous ink mask & replacement mask for clean hybrid flat layer.
    let mut raw_mask = vec![false; w * h];
    let mut ink_rgba = vec![255u8; w * h * 4];
    for i in 0..w * h {
        let p = i * 4;
        let (r, g, b, a_orig) = (rgba[p], rgba[p + 1], rgba[p + 2], rgba[p + 3]);
        let lum = (0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32) / 255.0;
        let chroma = (r.max(g).max(b) - r.min(g).min(b)) as f32 / 255.0;
        let a_lum = if chroma < 0.22 {
            ((0.52 - lum) / 0.36).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let a = ink_acc[i].max(a_lum * 0.92).clamp(0.0, 1.0);
        let iv = ((1.0 - a) * 255.0).round().clamp(0.0, 255.0) as u8;
        ink_rgba[p] = iv;
        ink_rgba[p + 1] = iv;
        ink_rgba[p + 2] = iv;
        ink_rgba[p + 3] = a_orig;
        raw_mask[i] = ink_acc[i] > 0.18 || (chroma < 0.22 && lum < 0.45);
    }

    let mut flat_rgba = vec![255u8; w * h * 4];
    for y in 0..h {
        let y0 = y.saturating_sub(2);
        let y1 = (y + 2).min(h - 1);
        for x in 0..w {
            let x0 = x.saturating_sub(2);
            let x1 = (x + 2).min(w - 1);
            let mut near_ink = false;
            'scan: for yy in y0..=y1 {
                for xx in x0..=x1 {
                    if raw_mask[yy * w + xx] {
                        near_ink = true;
                        break 'scan;
                    }
                }
            }
            let i = y * w + x;
            let p = i * 4;
            if near_ink {
                flat_rgba[p] = (flat_acc[i * 3] * 255.0).round().clamp(0.0, 255.0) as u8;
                flat_rgba[p + 1] = (flat_acc[i * 3 + 1] * 255.0).round().clamp(0.0, 255.0) as u8;
                flat_rgba[p + 2] = (flat_acc[i * 3 + 2] * 255.0).round().clamp(0.0, 255.0) as u8;
            } else {
                flat_rgba[p] = rgba[p];
                flat_rgba[p + 1] = rgba[p + 1];
                flat_rgba[p + 2] = rgba[p + 2];
            }
            flat_rgba[p + 3] = rgba[p + 3];
        }
    }

    // Dilate solid neighbor colors underneath the ink mask (multi-source BFS) so
    // 2-layer Ink+Flat compositions never exhibit white hairline gaps at line/fill joints.
    let dilate_radius = if w.max(h) >= 1200 { 4 } else { 3 };
    crate::preprocess::dilate_flat_under_ink_rgba(&mut flat_rgba, &raw_mask, width, height, dilate_radius);

    // Lock the soft grayscale ink output with SDF-style smoothing + hard threshold at high resolution.
    let hard_thr = ((plan.ink_threshold.clamp(20, 80) as f32 / 100.0) * 255.0).round() as u8;
    let sigma = if w.max(h) >= 1200 { 1.0 } else { 0.65 };
    crate::preprocess::harden_ink_mask_sdf_rgba(&mut ink_rgba, width, height, hard_thr, sigma);

    Ok(SeparatedLayers {
        flat_rgba,
        ink_rgba,
        width,
        height,
        backend,
        model_name,
        plan,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skips_sharpening_on_large_crisp_flat_image() {
        let (w, h) = (1200u32, 900u32);
        let mut img = vec![255u8; (w * h * 4) as usize];
        // Clean flat red rectangle on white background (no blur, no JPEG blocks, no gradients).
        for y in 200..700 {
            for x in 300..900 {
                let p = ((y * w + x) * 4) as usize;
                img[p] = 220;
                img[p + 1] = 40;
                img[p + 2] = 40;
            }
        }
        let prof = inspect_image_profile(&img, w, h);
        assert!(!prof.low_res);
        assert!(!prof.has_gradients);
        let plan = plan_smart_pipeline(&Enhancer::new(std::env::temp_dir().join("va-no-models")), &img, w, h);
        assert_eq!(plan.upscale, None, "large crisp flat art should skip sharpening");
        assert!(!plan.use_gradients);
    }

    #[test]
    fn detects_smooth_gradient_ramps_and_dark_ink() {
        let (w, h) = (512u32, 512u32);
        let mut img = vec![255u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let p = ((y * w + x) * 4) as usize;
                if y < 60 {
                    // Pure black ink band (~12%)
                    img[p] = 8;
                    img[p + 1] = 8;
                    img[p + 2] = 8;
                } else {
                    // Smooth golden gradient ramp across width (4px per step!)
                    let t = x as f32 / (w - 1) as f32;
                    img[p] = (250.0 - 50.0 * t) as u8;
                    img[p + 1] = (218.0 - 110.0 * t) as u8;
                    img[p + 2] = (100.0 - 40.0 * t) as u8;
                }
            }
        }
        let prof = inspect_image_profile(&img, w, h);
        assert!(prof.has_dark_ink, "expected dark ink detection (got {})", prof.ink_ratio);
        assert!(prof.has_gradients, "expected gradient ramp detection (got {})", prof.gradient_ratio);
        assert!(!prof.is_pure_bw);
    }

    #[test]
    fn saturation_boost_deepens_color_without_tinting_neutrals() {
        let mut rgba = vec![
            250, 250, 250, 255, // near-white -> untouched
            14, 14, 14, 255,    // near-black -> untouched
            210, 90, 110, 255,  // muted red -> richer red
        ];
        boost_saturation_rgba(&mut rgba, 1.18);
        assert_eq!(&rgba[0..4], &[250, 250, 250, 255]);
        assert_eq!(&rgba[4..8], &[14, 14, 14, 255]);
        let before_spread = 210i32 - 90i32;
        let after_spread = rgba[8] as i32 - rgba[9] as i32;
        assert!(after_spread > before_spread, "expected color spread to increase ({after_spread} > {before_spread})");
    }

    #[test]
    fn adaptive_planner_distinguishes_bw_neon_and_muted_art() {
        let enh = Enhancer::new(std::env::temp_dir().join("va-no-models-adaptive"));

        // 1. Pure B&W lineart -> neutral saturation, no de-halo, 2 colors.
        let mut bw = vec![255u8; 256 * 256 * 4];
        for y in 0..256 {
            for x in 0..256 {
                if (x + y) % 16 < 2 {
                    let p = (y * 256 + x) * 4;
                    bw[p..p + 4].copy_from_slice(&[10, 10, 10, 255]);
                }
            }
        }
        let p_bw = plan_smart_pipeline(&enh, &bw, 256, 256);
        assert_eq!(p_bw.saturation_factor, 1.00);
        assert!(!p_bw.use_dehalo_structural);
        assert_eq!(p_bw.recommended_colors, 2);

        // 2. Already-neon flat logo -> never over-saturate (1.00x), Maksimal merge (2).
        let mut neon = vec![255u8; 256 * 256 * 4];
        for y in 32..224 {
            for x in 32..224 {
                let p = (y * 256 + x) * 4;
                let c = if x < 128 { [255, 10, 30, 255] } else { [0, 240, 60, 255] };
                neon[p..p + 4].copy_from_slice(&c);
            }
        }
        let p_neon = plan_smart_pipeline(&enh, &neon, 256, 256);
        assert_eq!(p_neon.saturation_factor, 1.00);
        assert_eq!(p_neon.recommended_color_merge, 2);

        // 3. Muted inked illustration -> auto Vivid lift (> 1.10x), De-Halo Struktural on, Sedang merge (1).
        let mut muted = vec![245u8; 256 * 256 * 4];
        for y in 0..256 {
            for x in 0..256 {
                let p = (y * 256 + x) * 4;
                let c = if x < 24 || y < 24 || x > 232 {
                    [18, 18, 22, 255] // dark ink border
                } else if x < 128 {
                    [185, 130, 128, 255] // muted rose
                } else {
                    [132, 158, 182, 255] // muted blue
                };
                muted[p..p + 4].copy_from_slice(&c);
            }
        }
        let p_muted = plan_smart_pipeline(&enh, &muted, 256, 256);
        assert!(p_muted.saturation_factor >= 1.12, "got {}", p_muted.saturation_factor);
        assert!(p_muted.use_dehalo_structural);
        assert_eq!(p_muted.recommended_color_merge, 1);
    }

    #[test]
    fn smart_router_selects_models_per_route_and_ocr_stack() {
        let dir = std::env::temp_dir().join(format!("va_smart_router_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("lineart")).unwrap();
        for rel in [
            "vectorclean_2x_v2_fp16.onnx",
            "RealESRGAN_x4plus_anime_6B_fp16.onnx",
            "inkflat_convnext_tiny_v1_fp16.onnx",
            "restore_1x_convnext_base_2head_v1_fp16.onnx",
            "pathrefiner_128_fp16.onnx",
            "lineart/contour.onnx",
            "ppocrv5_mobile_det.onnx",
            "ppocrv5_latin_rec.onnx",
            "glyphdna_int8.onnx",
        ] {
            std::fs::write(dir.join(rel), b"stub").unwrap();
        }
        let enh = Enhancer::new(dir.clone());

        // 1. Pure B&W line art -> BwLineArt + LineArtContour + OCR stack ready.
        let mut bw = vec![255u8; 640 * 640 * 4];
        for y in 40..600 {
            for x in 40..600 {
                if x < 60 || y < 60 || x > 580 || y > 580 {
                    let p = (y * 640 + x) * 4;
                    bw[p..p + 4].copy_from_slice(&[0, 0, 0, 255]);
                }
            }
        }
        let p_bw = plan_smart_pipeline(&enh, &bw, 640, 640);
        assert_eq!(p_bw.route_preset, RoutePreset::BwLineArt);
        assert_eq!(p_bw.lineart_model, Some(ModelKind::LineArtContour));
        assert!(p_bw.selected_models.contains(&ModelKind::LineArtContour));
        assert!(p_bw.ocr_stack.ready_for_font_match());

        // 2. Ultra-low-res flat logo (128x128) -> FlatLogo + Upscale4xExternal + PathRefiner.
        let mut logo = vec![255u8; 128 * 128 * 4];
        for y in 20..108 {
            for x in 20..108 {
                let p = (y * 128 + x) * 4;
                logo[p..p + 4].copy_from_slice(&[240, 80, 30, 255]);
            }
        }
        let p_logo = plan_smart_pipeline(&enh, &logo, 128, 128);
        assert_eq!(p_logo.route_preset, RoutePreset::FlatLogo);
        assert_eq!(p_logo.upscale, Some(ModelKind::Upscale4xExternal));
        assert!(p_logo.selected_models.contains(&ModelKind::PathRefiner));

        // 3. Colored inked illustration -> Comic2Layer + Restore1x + PathRefiner.
        let mut comic = vec![245u8; 256 * 256 * 4];
        for y in 0..256 {
            for x in 0..256 {
                let p = (y * 256 + x) * 4;
                let c = if x < 24 || y < 24 || x > 232 {
                    [18, 18, 22, 255]
                } else if x < 128 {
                    [200, 120, 60, 255]
                } else {
                    [80, 140, 210, 255]
                };
                comic[p..p + 4].copy_from_slice(&c);
            }
        }
        let p_comic = plan_smart_pipeline(&enh, &comic, 256, 256);
        assert_eq!(p_comic.route_preset, RoutePreset::Comic2Layer);
        assert_eq!(p_comic.ink_separator, Some(ModelKind::Restore1x));
        assert!(p_comic.selected_models.contains(&ModelKind::Restore1x));
        assert!(p_comic.reason.starts_with("[Kartun 2-Layer]"));

        // 4. Empty models dir + crisp large flat logo -> DirectTrace (zero AI models).
        let empty = Enhancer::new(dir.join("empty"));
        let mut big = vec![255u8; 1400 * 1400 * 4];
        for y in 200..1200 {
            for x in 200..1200 {
                let p = (y * 1400 + x) * 4;
                big[p..p + 4].copy_from_slice(&[20, 120, 240, 255]);
            }
        }
        let p_big = plan_smart_pipeline(&empty, &big, 1400, 1400);
        assert_eq!(p_big.route_preset, RoutePreset::DirectTrace);
        assert!(p_big.selected_models.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Recomposes separated `flat_rgba` (colors) and `ink_rgba` (dark ink on white)
/// back into a single razor-sharp composite RGBA image (`flat * ink_lum`).
pub fn recompose_ink_flat_rgba(flat_rgba: &[u8], ink_rgba: &[u8], width: u32, height: u32) -> Vec<u8> {
    let n = (width as usize).saturating_mul(height as usize);
    let mut out = vec![255u8; n * 4];
    for i in 0..n {
        let p = i * 4;
        if p + 3 >= flat_rgba.len() || p + 3 >= ink_rgba.len() {
            break;
        }
        let lum = ink_rgba[p] as f32 / 255.0;
        out[p] = (flat_rgba[p] as f32 * lum).round().clamp(0.0, 255.0) as u8;
        out[p + 1] = (flat_rgba[p + 1] as f32 * lum).round().clamp(0.0, 255.0) as u8;
        out[p + 2] = (flat_rgba[p + 2] as f32 * lum).round().clamp(0.0, 255.0) as u8;
        out[p + 3] = flat_rgba[p + 3];
    }
    out
}

/// Luminance-preserving saturation boost that leaves near-white, gray, and near-black
/// pixels untouched (smooth ramp from chroma `0.04` to `0.12`).
pub fn boost_saturation_rgba(rgba: &mut [u8], factor: f32) {
    if (factor - 1.0).abs() < 1e-3 {
        return;
    }
    let extra = factor - 1.0;
    for px in rgba.chunks_exact_mut(4) {
        if px[3] < 16 {
            continue;
        }
        let r = px[0] as f32 / 255.0;
        let g = px[1] as f32 / 255.0;
        let b = px[2] as f32 / 255.0;
        let mx = r.max(g).max(b);
        let mn = r.min(g).min(b);
        let chroma = mx - mn;
        if chroma <= 0.04 {
            continue;
        }
        // Ramp smoothly so pure whites, grays, and blacks never pick up a color cast.
        let mask = ((chroma - 0.04) / 0.08).clamp(0.0, 1.0);
        let eff = 1.0 + extra * mask;
        let luma = 0.299 * r + 0.587 * g + 0.114 * b;
        px[0] = ((luma + (r - luma) * eff) * 255.0).round().clamp(0.0, 255.0) as u8;
        px[1] = ((luma + (g - luma) * eff) * 255.0).round().clamp(0.0, 255.0) as u8;
        px[2] = ((luma + (b - luma) * eff) * 255.0).round().clamp(0.0, 255.0) as u8;
    }
}
