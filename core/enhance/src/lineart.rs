//! Tiled ONNX line art extraction (`contour.onnx` and `opensketch.onnx`, MIT).
//!
//! Produces clean black-ink-on-white grayscale RGBA8 output usable both for:
//! - the **B&W Line Art** preset (`contour.onnx` -> hard threshold -> SVG), and
//! - an optional **edge-guide mask** in illustration cleanup / tracing flows.

use std::path::Path;

use crate::models::ModelKind;
use crate::{EnhanceError, EnhancedImage, Enhancer};

/// Extracts black-ink-on-white line art via `ModelKind::LineArtContour` or `ModelKind::LineArtSketch`.
pub fn extract_lineart_rgba(
    enhancer: &Enhancer,
    rgba: &[u8],
    width: u32,
    height: u32,
    kind: ModelKind,
) -> Result<EnhancedImage, EnhanceError> {
    if !matches!(kind, ModelKind::LineArtContour | ModelKind::LineArtSketch) {
        return Err(EnhanceError::Inference(format!(
            "Slot {:?} bukan ekstraktor line art.",
            kind
        )));
    }
    let model_path = enhancer.model_path(kind);
    if !model_path.is_file() {
        return Err(EnhanceError::ModelMissing(model_path));
    }
    extract_lineart_from_path(rgba, width, height, &model_path, &enhancer.models_dir)
}

/// Runs any `[1, 3, H, W] -> [1, 1, H, W]` line art extractor with overlap-feather tiling.
pub fn extract_lineart_from_path(
    rgba: &[u8],
    width: u32,
    height: u32,
    model_path: &Path,
    models_dir: &Path,
) -> Result<EnhancedImage, EnhanceError> {
    if !model_path.is_file() {
        return Err(EnhanceError::ModelMissing(model_path.to_path_buf()));
    }
    #[cfg(feature = "onnx")]
    {
        return run_lineart_tiled(rgba, width, height, model_path, models_dir);
    }
    #[cfg(not(feature = "onnx"))]
    {
        let _ = (rgba, width, height, models_dir);
        Err(EnhanceError::RuntimeUnavailable(
            "Fitur Line Art AI (ONNX) belum diaktifkan pada build ini.",
        ))
    }
}

/// Extracts a boolean edge-guide mask from `contour.onnx` (true = ink contour edge).
/// Returns `Ok(None)` cleanly if `contour.onnx` is not installed so callers can skip it.
pub fn extract_contour_edge_mask(
    enhancer: &Enhancer,
    rgba: &[u8],
    width: u32,
    height: u32,
    threshold: u8,
) -> Result<Option<Vec<bool>>, EnhanceError> {
    let model_path = enhancer.model_path(ModelKind::LineArtContour);
    if !model_path.is_file() {
        return Ok(None);
    }
    let line = extract_lineart_from_path(rgba, width, height, &model_path, &enhancer.models_dir)?;
    let mask = line
        .rgba
        .chunks_exact(4)
        .map(|px| px[0] < threshold)
        .collect();
    Ok(Some(mask))
}

#[cfg(feature = "onnx")]
fn run_lineart_tiled(
    rgba: &[u8],
    width: u32,
    height: u32,
    model_path: &Path,
    models_dir: &Path,
) -> Result<EnhancedImage, EnhanceError> {
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 || rgba.len() != w * h * 4 {
        return Err(EnhanceError::Inference("Ukuran RGBA tidak valid untuk LineArt.".into()));
    }
    let (rgb, _alpha) = crate::composite_rgba_over_white(rgba);
    let tile_sz = 512usize;
    let overlap = 32usize;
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
        .unwrap_or("contour.onnx")
        .to_string();

    let (acc, backend) = crate::with_session(model_path, models_dir, |entry| {
        let mut acc = vec![0.0f32; w * h];
        let mut w_acc = vec![0.0f32; w * h];
        for &y0 in &ys {
            for &x0 in &xs {
                let th = (h - y0).min(tile_sz);
                let tw = (w - x0).min(tile_sz);
                let ph = th.div_ceil(8) * 8;
                let pw = tw.div_ceil(8) * 8;
                let plane = ph * pw;
                let mut chw = vec![1.0f32; 3 * plane];
                for dy in 0..ph {
                    let sy = (y0 + dy.min(th - 1)).min(h - 1);
                    for dx in 0..pw {
                        let sx = (x0 + dx.min(tw - 1)).min(w - 1);
                        let sp = (sy * w + sx) * 3;
                        let di = dy * pw + dx;
                        chw[di] = rgb[sp] as f32 / 255.0;
                        chw[plane + di] = rgb[sp + 1] as f32 / 255.0;
                        chw[2 * plane + di] = rgb[sp + 2] as f32 / 255.0;
                    }
                }
                let (oh, ow, out) = crate::run_chw_tensor(entry, ph, pw, chw)
                    .map_err(EnhanceError::Inference)?;
                if out.len() < oh * ow {
                    return Err(EnhanceError::Inference(
                        "Output model LineArt tidak valid (kosong).".into(),
                    ));
                }
                for dy in 0..th {
                    let top = if y0 == 0 { 1.0 } else { ((dy + 1) as f32 / overlap as f32).min(1.0) };
                    let bot = if y0 + th >= h { 1.0 } else { ((th - dy) as f32 / overlap as f32).min(1.0) };
                    let wy = top.min(bot).max(0.05);
                    for dx in 0..tw {
                        let lft = if x0 == 0 { 1.0 } else { ((dx + 1) as f32 / overlap as f32).min(1.0) };
                        let rgt = if x0 + tw >= w { 1.0 } else { ((tw - dx) as f32 / overlap as f32).min(1.0) };
                        let wt = lft.min(rgt).max(0.05) * wy;
                        let idx = (y0 + dy) * w + (x0 + dx);
                        let sy = dy.min(oh.saturating_sub(1));
                        let sx = dx.min(ow.saturating_sub(1));
                        let v = out[sy * ow + sx].clamp(0.0, 1.0);
                        acc[idx] += v * wt;
                        w_acc[idx] += wt;
                    }
                }
            }
        }
        for i in 0..w * h {
            acc[i] /= w_acc[i].max(1e-6);
        }
        Ok((acc, entry.backend))
    })?;

    let mut out_rgba = vec![255u8; w * h * 4];
    for i in 0..w * h {
        let v = (acc[i].clamp(0.0, 1.0) * 255.0).round() as u8;
        let p = i * 4;
        out_rgba[p] = v;
        out_rgba[p + 1] = v;
        out_rgba[p + 2] = v;
        out_rgba[p + 3] = 255;
    }

    Ok(EnhancedImage {
        rgba: out_rgba,
        width,
        height,
        backend,
        scale: 1,
        model_name,
    })
}
