use super::state::{AiEnhanceMode, AiEnhanceResult};
#[cfg(feature = "enhance")]
use image::imageops::FilterType;
use std::path::{Path, PathBuf};

#[cfg(feature = "enhance")]
pub(super) fn count_ai_models() -> (usize, usize) {
    let statuses = enhance::Enhancer::default().statuses();
    let total = statuses.len();
    let ready = statuses.into_iter().filter(|s| s.available).count();
    (ready, total)
}

#[cfg(not(feature = "enhance"))]
pub(super) fn count_ai_models() -> (usize, usize) {
    (0, 4)
}

#[cfg(feature = "enhance")]
pub(super) fn first_custom_ai_model() -> Option<PathBuf> {
    enhance::Enhancer::default().custom_models().into_iter().next()
}

#[cfg(not(feature = "enhance"))]
pub(super) fn first_custom_ai_model() -> Option<PathBuf> {
    None
}

#[cfg(feature = "enhance")]
pub(super) fn max_input_side_for_path(model_path: &Path, default_scale: u32) -> u32 {
    let lower = model_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if lower.contains("x4") || lower.contains("4x") {
        384
    } else if lower.contains("1x") || lower.contains("restorer") {
        1280
    } else if lower.contains("2x") || lower.contains("x2") {
        768
    } else {
        match default_scale {
            1 => 1280,
            2 => 768,
            _ => 384,
        }
    }
}

#[cfg(feature = "enhance")]
pub(super) fn cap_rgba_max_side(rgba: Vec<u8>, w: u32, h: u32, max_side: u32) -> Result<(Vec<u8>, u32, u32), String> {
    if w.max(h) <= max_side {
        return Ok((rgba, w, h));
    }
    let scale = max_side as f64 / w.max(h) as f64;
    let nw = (w as f64 * scale).round().max(1.0) as u32;
    let nh = (h as f64 * scale).round().max(1.0) as u32;
    let buf = image::RgbaImage::from_raw(w, h, rgba)
        .ok_or_else(|| "Data piksel tidak valid.".to_string())?;
    let resized = image::imageops::resize(&buf, nw, nh, FilterType::CatmullRom);
    Ok((resized.into_raw(), nw, nh))
}

#[cfg(feature = "enhance")]
pub(super) fn apply_ai_enhance(
    mut rgba: Vec<u8>,
    mut w: u32,
    mut h: u32,
    mode: AiEnhanceMode,
    custom_model: Option<&Path>,
    remove_bg: bool,
) -> Result<AiEnhanceResult, String> {
    use enhance::{Enhancer, ModelKind};

    let enhancer = Enhancer::default();
    let orig_rgba = rgba.clone();
    let (orig_w, orig_h) = (w, h);
    let mut ran_pixel_ai = false;
    let mut active_parts: Vec<String> = Vec::new();
    let mut ink_rgba: Option<Vec<u8>> = None;
    let mut ink_threshold: u8 = 45;
    let mut use_gradients: Option<bool> = None;

    match mode {
        AiEnhanceMode::Off => {}
        AiEnhanceMode::Custom => {
            let path = custom_model.ok_or_else(|| {
                "Belum ada model .onnx kustom yang dipilih. Klik 'Pilih model .onnx…'.".to_string()
            })?;
            let max_side = max_input_side_for_path(path, 2);
            (rgba, w, h) = cap_rgba_max_side(rgba, w, h, max_side)?;
            let res = enhancer
                .enhance_rgba_from_path(&rgba, w, h, path, false)
                .map_err(|e| e.to_string())?;
            active_parts.push(format!("{} {}× ({})", res.model_name, res.scale, res.backend));
            rgba = res.rgba;
            w = res.width;
            h = res.height;
            ran_pixel_ai = true;
        }
        AiEnhanceMode::Auto => {
            let plan = enhancer.plan_smart(&rgba, w, h);
            use_gradients = Some(plan.use_gradients);
            ink_threshold = plan.ink_threshold;

            if let Some(k) = plan.upscale {
                let model_path = enhancer.model_path(k);
                let max_side = max_input_side_for_path(&model_path, k.scale());
                (rgba, w, h) = cap_rgba_max_side(rgba, w, h, max_side)?;
                let res = enhancer
                    .enhance_rgba(&rgba, w, h, k)
                    .map_err(|e| e.to_string())?;
                active_parts.push(format!("{} {}× ({})", res.model_name, res.scale, res.backend));
                rgba = res.rgba;
                w = res.width;
                h = res.height;
                ran_pixel_ai = true;
            }
            if plan.separate_ink_flat {
                let sep = enhancer
                    .separate_ink_flat(&rgba, w, h, plan.clone())
                    .map_err(|e| e.to_string())?;
                let label = if enhancer.model_path(ModelKind::Restore1x).is_file() {
                    "Restore 1× 2-layer"
                } else {
                    "InkFlat 2-layer"
                };
                active_parts.push(format!("{label} ({})", sep.backend));
                rgba = sep.flat_rgba;
                ink_rgba = Some(sep.ink_rgba);
                w = sep.width;
                h = sep.height;
                ran_pixel_ai = true;
            } else if let Some(vk) = plan.refine_raster {
                let res = enhancer
                    .enhance_rgba(&rgba, w, h, vk)
                    .map_err(|e| e.to_string())?;
                active_parts.push(format!("{} 1× ({})", res.model_name, res.backend));
                rgba = res.rgba;
                w = res.width;
                h = res.height;
                ran_pixel_ai = true;
            }
            if plan.use_gradients {
                active_parts.push("Gradasi".to_string());
            }
        }
        AiEnhanceMode::SpanArt | AiEnhanceMode::SpanPhoto | AiEnhanceMode::RestoreLogo => {
            let k = match mode {
                AiEnhanceMode::SpanArt => ModelKind::SpanArt,
                AiEnhanceMode::SpanPhoto => ModelKind::SpanPhoto,
                AiEnhanceMode::RestoreLogo => ModelKind::RestoreLogo,
                _ => unreachable!(),
            };
            let model_path = enhancer.model_path(k);
            let max_side = max_input_side_for_path(&model_path, k.scale());
            (rgba, w, h) = cap_rgba_max_side(rgba, w, h, max_side)?;
            let res = enhancer
                .enhance_rgba(&rgba, w, h, k)
                .map_err(|e| e.to_string())?;
            active_parts.push(format!("{} {}× ({})", res.model_name, res.scale, res.backend));
            rgba = res.rgba;
            w = res.width;
            h = res.height;
            ran_pixel_ai = true;
        }
    }

    if ran_pixel_ai {
        let fixed = crate::tracer_client::dehalo_before_trace(
            &mut rgba,
            w,
            h,
            Some((&orig_rgba, orig_w, orig_h)),
        );
        if fixed > 0 {
            active_parts.push(format!("De-Halo ({fixed} px)"));
        }
    }

    if remove_bg {
        let res = enhancer
            .remove_background_rgba(&rgba, w, h)
            .map_err(|e| e.to_string())?;
        active_parts.push(format!("BG: {}", res.model_name));
        if res.width != w || res.height != h {
            ink_rgba = None;
        }
        rgba = res.rgba;
        w = res.width;
        h = res.height;
    }

    let info = if active_parts.is_empty() {
        None
    } else {
        Some(active_parts.join(" + "))
    };
    Ok(AiEnhanceResult {
        rgba,
        ink_rgba,
        ink_threshold,
        use_gradients,
        width: w,
        height: h,
        info,
    })
}

#[cfg(not(feature = "enhance"))]
pub(super) fn apply_ai_enhance(
    rgba: Vec<u8>,
    w: u32,
    h: u32,
    mode: AiEnhanceMode,
    _custom_model: Option<&Path>,
    remove_bg: bool,
) -> Result<AiEnhanceResult, String> {
    if mode == AiEnhanceMode::Auto && !remove_bg {
        return Ok(AiEnhanceResult {
            rgba,
            ink_rgba: None,
            ink_threshold: 45,
            use_gradients: None,
            width: w,
            height: h,
            info: None,
        });
    }
    Err("Fitur AI belum diaktifkan pada build ini.".into())
}

#[cfg(feature = "enhance")]
pub(super) fn apply_ocr_to_svg(
    svg: String,
    flat_rgba: &[u8],
    ink_rgba: Option<&[u8]>,
    width: u32,
    height: u32,
    output_mode: crate::tracer_client::OcrOutputMode,
) -> (String, Option<String>) {
    use crate::tracer_client::{
        OcrOutputMode, OcrTextElement, append_text_elements_to_svg, sample_ocr_box_colors,
    };
    use enhance::{Enhancer, FontCategory, ModelKind, crop_rgba_bbox, detect_and_read_text};

    let enhancer = Enhancer::default();
    if !enhancer.model_path(ModelKind::OcrDet).is_file()
        || !enhancer.model_path(ModelKind::OcrRec).is_file()
    {
        return (
            svg,
            Some("OCR: taruh ppocrv5_mobile_det.onnx + ppocrv5_latin_rec.onnx + ppocrv5_latin_dict.txt di models/".to_string()),
        );
    }

    // Composite ink over flat color so OCR sees crisp outlines & text.
    let ocr_buf: Vec<u8>;
    let src_rgba = if let Some(ink) = ink_rgba {
        if ink.len() == flat_rgba.len() {
            ocr_buf = flat_rgba
                .chunks_exact(4)
                .zip(ink.chunks_exact(4))
                .flat_map(|(f, k)| {
                    let lum = (k[0] as u16 + k[1] as u16 + k[2] as u16) / 3;
                    if lum < 120 {
                        [0u8, 0, 0, f[3]]
                    } else {
                        [f[0], f[1], f[2], f[3]]
                    }
                })
                .collect();
            &ocr_buf[..]
        } else {
            flat_rgba
        }
    } else {
        flat_rgba
    };

    let lines = match detect_and_read_text(&enhancer, src_rgba, width, height, None) {
        Ok(l) => l,
        Err(e) => return (svg, Some(format!("OCR dilewati: {e}"))),
    };
    let good_lines: Vec<_> = lines
        .into_iter()
        .filter(|l| l.det_score >= 0.70 && l.rec_confidence >= 0.80 && l.text.chars().count() >= 2)
        .collect();
    if good_lines.is_empty() {
        return (svg, Some("OCR: tidak ada teks Latin keyakinan tinggi (pakai trace piksel)".to_string()));
    }

    if output_mode == OcrOutputMode::Curve {
        return (
            svg,
            Some(format!(
                "OCR Kurva: {} teks terdeteksi (pakai trace piksel asli sampai loader .ttf lokal siap)",
                good_lines.len()
            )),
        );
    }

    let has_fontdna = enhancer.model_path(ModelKind::FontDna).is_file();
    let mut elements = Vec::new();
    for line in good_lines {
        let (mut font_family, mut font_weight, mut font_style) =
            ("sans-serif".to_string(), "normal", "normal");
        if has_fontdna {
            let crop = crop_rgba_bbox(src_rgba, width, height, line.bbox);
            if let Ok(prof) =
                enhance::font_match::analyze_word_font(&enhancer, &crop, line.bbox.width, line.bbox.height)
            {
                if prof.confidence < 0.50 {
                    // Unsure about bold/italic -> fall back to tracing real glyph pixels.
                    continue;
                }
                font_family = match prof.category {
                    FontCategory::Serif => "serif",
                    FontCategory::Sans => "sans-serif",
                    FontCategory::Display => "sans-serif",
                    FontCategory::Handwriting => "cursive",
                    FontCategory::Monospace => "monospace",
                }
                .to_string();
                font_weight = if prof.is_bold() { "bold" } else { "normal" };
                font_style = if prof.is_italic() { "italic" } else { "normal" };
            }
        }
        let (fg_hex, cover_bg_hex) = sample_ocr_box_colors(
            src_rgba,
            width,
            height,
            line.bbox.x,
            line.bbox.y,
            line.bbox.width,
            line.bbox.height,
        );
        elements.push(OcrTextElement {
            x: line.bbox.x as f64,
            y: line.bbox.y as f64,
            width: line.bbox.width as f64,
            height: line.bbox.height as f64,
            text: line.text,
            fill_hex: fg_hex,
            cover_bg_hex,
            font_family,
            font_weight,
            font_style,
            font_size: (line.bbox.height as f64 * 0.82).max(8.0),
        });
    }

    if elements.is_empty() {
        return (
            svg,
            Some("OCR Teks: gaya tidak cukup yakin (fallback trace piksel)".to_string()),
        );
    }
    let count = elements.len();
    let updated = append_text_elements_to_svg(&svg, &elements);
    (updated, Some(format!("OCR Teks: {count} baris")))
}

#[cfg(not(feature = "enhance"))]
pub(super) fn apply_ocr_to_svg(
    svg: String,
    _flat_rgba: &[u8],
    _ink_rgba: Option<&[u8]>,
    _width: u32,
    _height: u32,
    _output_mode: crate::tracer_client::OcrOutputMode,
) -> (String, Option<String>) {
    (svg, Some("OCR belum diaktifkan pada build ini.".to_string()))
}

