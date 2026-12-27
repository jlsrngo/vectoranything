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

