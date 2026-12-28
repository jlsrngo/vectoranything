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
    } else if lower.contains("vectorclean") || lower.contains("1x") || lower.contains("restorer") {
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
            active_parts.push(format!("[{}]", plan.route_preset.label()));

            let has_restore1x = plan.ink_separator == Some(ModelKind::Restore1x);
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
                // Skip aggressive pre-Restore De-Halo when Restore 1x or LineArtContour is active.
                if !has_restore1x && plan.lineart_model.is_none() {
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
                ran_pixel_ai = false;
            }
            if let Some(lk) = plan.lineart_model {
                let res = enhancer
                    .extract_lineart(&rgba, w, h, lk)
                    .map_err(|e| e.to_string())?;
                active_parts.push(format!("LineArt: {} ({})", res.model_name, res.backend));
                rgba = res.rgba;
                w = res.width;
                h = res.height;
                ink_rgba = None;
            } else if let Some(sep_kind) = plan.ink_separator {
                let sep = enhancer
                    .separate_ink_flat(&rgba, w, h, plan.clone())
                    .map_err(|e| e.to_string())?;
                if sep_kind == ModelKind::Restore1x {
                    // Winning benchmark path (B): recompose crisp raster, apply adaptive De-Halo Struktural
                    // (saves ~13% SVG bytes / -9% shapes in ~266ms), then adaptive highlight-safe Vivid boost.
                    let mut recomp =
                        enhance::recompose_ink_flat_rgba(&sep.flat_rgba, &sep.ink_rgba, sep.width, sep.height);
                    active_parts.push(format!("Restore 1× ({})", sep.backend));
                    if plan.use_dehalo_structural {
                        let fixed = crate::tracer_client::dehalo_before_trace(
                            &mut recomp,
                            sep.width,
                            sep.height,
                            None,
                        );
                        if fixed > 0 {
                            active_parts.push(format!("De-Halo Struktural ({fixed} px)"));
                        }
                    }
                    if plan.saturation_factor > 1.01 {
                        enhance::boost_saturation_rgba(&mut recomp, plan.saturation_factor);
                        active_parts.push(format!("Vivid {:.2}×", plan.saturation_factor));
                    }
                    active_parts.push(format!("saran {}w", plan.recommended_colors));
                    rgba = recomp;
                    ink_rgba = None;
                } else {
                    active_parts.push(format!("InkFlat 2-layer ({})", sep.backend));
                    rgba = sep.flat_rgba;
                    ink_rgba = Some(sep.ink_rgba);
                }
                w = sep.width;
                h = sep.height;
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

    enhancer.release_heavy_sessions();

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
    match_mode: crate::tracer_client::OcrMatchMode,
) -> (String, Option<String>) {
    use crate::tracer_client::{
        OcrMatchMode, OcrOutputMode, OcrTextElement, append_text_elements_to_svg,
        nearest_svg_fill_hex, sample_ocr_box_colors,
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
        .filter(|l| {
            let crop = crop_rgba_bbox(src_rgba, width, height, l.bbox);
            enhance::check_ocr_replacement_gate(l, &crop, l.bbox.width, l.bbox.height).is_ok()
        })
        .collect();
    if good_lines.is_empty() {
        enhancer.release_heavy_sessions();
        return (
            svg,
            Some("OCR: dilewati gate (keyakinan/rotasi/script/3D-outline) → pakai trace piksel".to_string()),
        );
    }

    if output_mode == OcrOutputMode::Curve {
        let extra_fonts = enhancer.models_dir.join("fonts");
        let extra_dir = extra_fonts.is_dir().then_some(extra_fonts.as_path());
        let mut fonts = crate::tracer_client::discover_local_fonts(extra_dir, 240);
        let has_fontdna = enhancer.model_path(ModelKind::FontDna).is_file();
        let has_storia = enhancer.model_path(ModelKind::StoriaFont).is_file();
        if fonts.is_empty() && !has_storia {
            return (
                svg,
                Some("OCR Kurva: tidak ada font .ttf/.otf lokal (pakai trace piksel asli)".to_string()),
            );
        }
        let mut matched_paths = Vec::new();
        let mut cover_rects = Vec::new();
        let mut matched_names = Vec::new();
        let mut fallback_cnt = 0usize;

        for line in good_lines {
            let crop = crop_rgba_bbox(src_rgba, width, height, line.bbox);
            let mut hint = crate::tracer_client::FontStyleHint::default();
            if has_fontdna {
                if let Ok(prof) = enhance::font_match::analyze_word_font(
                    &enhancer,
                    &crop,
                    line.bbox.width,
                    line.bbox.height,
                ) {
                    if prof.confidence < 0.50 {
                        fallback_cnt += 1;
                        continue;
                    }
                    if prof.bold_prob >= 0.65 {
                        hint.is_bold = Some(true);
                    } else if prof.bold_prob <= 0.25 {
                        hint.is_bold = Some(false);
                    }
                    if prof.italic_prob >= 0.55 {
                        hint.is_italic = Some(true);
                    } else if prof.italic_prob <= 0.25 {
                        hint.is_italic = Some(false);
                    }
                    if prof.category_prob >= 0.70 {
                        match prof.category {
                            FontCategory::Serif => hint.is_serif = Some(true),
                            FontCategory::Sans | FontCategory::Display | FontCategory::Handwriting => {
                                hint.is_serif = Some(false);
                                hint.is_mono = Some(false);
                            }
                            FontCategory::Monospace => hint.is_mono = Some(true),
                        }
                    }
                }
            }

            // Rank Google Fonts candidates visually via Storia when installed.
            let mut preferred_families: Vec<String> = Vec::new();
            if has_storia {
                if let Ok(hits) =
                    enhance::classify_font_storia(&enhancer, &crop, line.bbox.width, line.bbox.height, 6)
                {
                    for hit in hits.iter().take(3) {
                        preferred_families.push(hit.family_key.clone());
                        if match_mode == OcrMatchMode::Closest && hit.prob >= 0.08 {
                            if let Some(p) = enhance::ensure_google_font_cached(&enhancer.models_dir, &hit.family_key) {
                                if !fonts.iter().any(|f| f.path == p) {
                                    #[cfg(feature = "engine")]
                                    if let Some(face) = tracer::inspect_font_face(&p) {
                                        fonts.push(face);
                                    }
                                }
                            }
                        }
                    }
                    for hit in hits.iter().skip(3) {
                        preferred_families.push(hit.family_key.clone());
                    }
                }
            }

            if let Some(m) = crate::tracer_client::match_and_outline_text_with_mode(
                src_rgba,
                width,
                height,
                line.bbox.x,
                line.bbox.y,
                line.bbox.width,
                line.bbox.height,
                &line.text,
                hint,
                &fonts,
                match_mode,
                &preferred_families,
            ) {
                // Only replace over uniform solid banners to avoid painting ugly boxes over photos.
                if let Some(bg_hex) = m.cover_bg_hex {
                    let snapped_bg = nearest_svg_fill_hex(&svg, &bg_hex);
                    cover_rects.push((line.bbox, snapped_bg));
                    matched_names.push(format!("{} IoU={:.2}", m.matched_family, m.pixel_iou));
                    matched_paths.push(m.path);
                } else {
                    fallback_cnt += 1;
                }
            } else {
                fallback_cnt += 1;
            }
        }

        if matched_paths.is_empty() {
            return (
                svg,
                Some(format!(
                    "OCR Kurva ({}): 0 cocok, {fallback_cnt} fallback trace piksel",
                    match_mode.label()
                )),
            );
        }
        let matched_cnt = matched_paths.len();
        let mut updated = svg;
        if !cover_rects.is_empty() {
            if let Some(pos) = updated.rfind("</svg>") {
                let mut rects = String::new();
                use std::fmt::Write as _;
                for (b, bg) in &cover_rects {
                    let _ = write!(
                        rects,
                        r#"<rect x="{}" y="{}" width="{}" height="{}" fill="{bg}"/>"#,
                        b.x, b.y, b.width, b.height
                    );
                }
                updated.insert_str(pos, &format!(r#"<g id="TeksKurvaLatar">{rects}</g>"#));
            }
        }
        updated = crate::tracer_client::append_text_curves_to_svg(&updated, &matched_paths);
        let detail = matched_names.first().map(|s| format!(" ({s})")).unwrap_or_default();
        return (
            updated,
            Some(format!(
                "OCR Kurva ({}): {matched_cnt} jadi <path>{detail}, {fallback_cnt} fallback",
                match_mode.label()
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
                    FontCategory::Handwriting if prof.is_italic() => "cursive",
                    FontCategory::Handwriting => "sans-serif",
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
    _match_mode: crate::tracer_client::OcrMatchMode,
) -> (String, Option<String>) {
    (svg, Some("OCR belum diaktifkan pada build ini.".to_string()))
}

#[cfg(feature = "enhance")]
pub(super) fn suggest_smart_settings(
    raw_bytes: &[u8],
    format: gpui_kit::ImageFormat,
    svg_rgba: &Option<(Vec<u8>, u32, u32)>,
) -> Option<(u32, crate::tracer_client::ColorMerge, u32, bool, bool)> {
    use crate::tracer_client::ColorMerge;
    let (rgba, w, h) = super::pixels::decode_source_rgba(raw_bytes, format, svg_rgba.clone()).ok()?;
    let plan = enhance::Enhancer::default().plan_smart(&rgba, w, h);
    let merge = match plan.recommended_color_merge {
        0 => ColorMerge::Ringan,
        2 => ColorMerge::Maksimal,
        _ => ColorMerge::Sedang,
    };
    Some((
        plan.recommended_colors,
        merge,
        plan.recommended_smoothing,
        plan.use_gradients,
        plan.profile.is_pure_bw,
    ))
}

#[cfg(not(feature = "enhance"))]
pub(super) fn suggest_smart_settings(
    _raw_bytes: &[u8],
    _format: gpui_kit::ImageFormat,
    _svg_rgba: &Option<(Vec<u8>, u32, u32)>,
) -> Option<(u32, crate::tracer_client::ColorMerge, u32, bool, bool)> {
    None
}

