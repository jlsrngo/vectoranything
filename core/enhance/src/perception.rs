//! ONNX perception runners supplying perceptual maps/masks to the pure-Rust kernel.
//!
//! Models here **never emit SVG paths**. They only output:
//! - [`run_degrain_rgba`]: cleaned 1× raster without paper texture / JPEG noise
//! - [`run_dehalftone_rgba`]: flat base raster + soft halftone dot mask
//! - [`run_region_seg_rgba`]: per-pixel 6-class region map (`0=BgPaper..5=DetailText`)
//! - [`run_object_seg_rgba`]: deduplicated object instance masks for semantic `<g>` grouping

use std::path::{Path, PathBuf};

use crate::{EnhanceError, EnhancedImage, Enhancer, ModelKind};

/// Output from the 2-head `DeHalftone` perception model.
#[derive(Debug, Clone)]
pub struct DeHalftoneResult {
    pub clean_rgba: Vec<u8>,
    pub halftone_mask: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub backend: &'static str,
    pub model_name: String,
}

/// Output from the 6-class `RegionSeg` perception model.
#[derive(Debug, Clone)]
pub struct RegionSegResult {
    /// Per-pixel class ID (`0=BgPaper, 1=FlatFill, 2=InkOutline, 3=Halftone, 4=Hatching, 5=DetailText`).
    pub classes: Vec<u8>,
    /// Per-pixel softmax probability (`0..=255`).
    pub confidence: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub backend: &'static str,
    pub model_name: String,
}

/// A single instance segmentation mask predicted by `EdgeSAM` / `SAM 2.1 Tiny`.
#[derive(Debug, Clone)]
pub struct ObjectMaskPred {
    pub id: usize,
    /// Bounding box `[x0, y0, x1, y1]` in image pixels.
    pub bbox: [u32; 4],
    /// Row-major mask (`0..=255`, length `width * height`).
    pub mask: Vec<u8>,
    pub score: f32,
}

/// Output from the `ObjectSeg` perception model.
#[derive(Debug, Clone)]
pub struct ObjectSegResult {
    pub masks: Vec<ObjectMaskPred>,
    pub width: u32,
    pub height: u32,
    pub backend: &'static str,
    pub model_name: String,
}

/// Resolves the sibling decoder ONNX path for an encoder model (`_encoder` -> `_decoder`).
pub fn resolve_decoder_path(encoder_path: &Path) -> Option<PathBuf> {
    let fname = encoder_path.file_name()?.to_str()?;
    let dec_name = fname.replace("_encoder", "_decoder");
    if dec_name == fname {
        return None;
    }
    Some(encoder_path.with_file_name(dec_name))
}

/// Runs 1× de-grain / paper-texture restoration (`ModelKind::DeGrain`).
pub fn run_degrain_rgba(
    enhancer: &Enhancer,
    rgba: &[u8],
    width: u32,
    height: u32,
) -> Result<EnhancedImage, EnhanceError> {
    enhancer.enhance_rgba(rgba, width, height, ModelKind::DeGrain)
}

/// Runs tiled 2-head `DeHalftone` (`rgb -> clean_rgb + halftone_mask`).
pub fn run_dehalftone_rgba(
    enhancer: &Enhancer,
    rgba: &[u8],
    width: u32,
    height: u32,
) -> Result<DeHalftoneResult, EnhanceError> {
    let model_path = enhancer.model_path(ModelKind::DeHalftone);
    if !model_path.is_file() {
        return Err(EnhanceError::ModelMissing(model_path));
    }
    #[cfg(feature = "onnx")]
    {
        return run_dehalftone_tiled(rgba, width, height, &model_path, &enhancer.models_dir);
    }
    #[cfg(not(feature = "onnx"))]
    {
        let _ = (rgba, width, height);
        Err(EnhanceError::RuntimeUnavailable(
            "Fitur DeHalftone ONNX belum diaktifkan pada build ini. Aktifkan feature `onnx` pada crate `enhance`.",
        ))
    }
}

/// Runs tiled 6-class `RegionSeg` (`rgb -> classes[0..6] + confidence`).
pub fn run_region_seg_rgba(
    enhancer: &Enhancer,
    rgba: &[u8],
    width: u32,
    height: u32,
) -> Result<RegionSegResult, EnhanceError> {
    let model_path = enhancer.model_path(ModelKind::RegionSeg);
    if !model_path.is_file() {
        return Err(EnhanceError::ModelMissing(model_path));
    }
    #[cfg(feature = "onnx")]
    {
        return run_region_seg_tiled(rgba, width, height, &model_path, &enhancer.models_dir);
    }
    #[cfg(not(feature = "onnx"))]
    {
        let _ = (rgba, width, height);
        Err(EnhanceError::RuntimeUnavailable(
            "Fitur RegionSeg ONNX belum diaktifkan pada build ini. Aktifkan feature `onnx` pada crate `enhance`.",
        ))
    }
}

/// Runs automatic grid-prompted `ObjectSeg` (`EdgeSAM` / `SAM 2.1 Tiny` encoder + decoder).
pub fn run_object_seg_rgba(
    enhancer: &Enhancer,
    rgba: &[u8],
    width: u32,
    height: u32,
    grid_side: usize,
) -> Result<ObjectSegResult, EnhanceError> {
    let enc_path = enhancer.model_path(ModelKind::ObjectSeg);
    if !enc_path.is_file() {
        return Err(EnhanceError::ModelMissing(enc_path));
    }
    let dec_path = resolve_decoder_path(&enc_path).ok_or_else(|| {
        EnhanceError::ModelMissing(enc_path.with_file_name("edgesam_decoder_fp16.onnx"))
    })?;
    if !dec_path.is_file() {
        return Err(EnhanceError::ModelMissing(dec_path));
    }
    #[cfg(feature = "onnx")]
    {
        return run_object_seg_onnx(
            rgba,
            width,
            height,
            grid_side.clamp(2, 12),
            &enc_path,
            &dec_path,
            &enhancer.models_dir,
        );
    }
    #[cfg(not(feature = "onnx"))]
    {
        let _ = (rgba, width, height, grid_side);
        Err(EnhanceError::RuntimeUnavailable(
            "Fitur ObjectSeg ONNX belum diaktifkan pada build ini. Aktifkan feature `onnx` pada crate `enhance`.",
        ))
    }
}

/// Computes binary mask IoU for masks with values `>= 128`.
pub fn mask_iou(a: &[u8], b: &[u8]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }
    let mut inter = 0u64;
    let mut union = 0u64;
    for (&va, &vb) in a.iter().zip(b.iter()) {
        let fa = va >= 128;
        let fb = vb >= 128;
        if fa && fb {
            inter += 1;
        }
        if fa || fb {
            union += 1;
        }
    }
    if union == 0 {
        0.0
    } else {
        inter as f32 / union as f32
    }
}

/// Greedy score-ordered mask NMS deduplicating overlapping object masks above `iou_thresh`.
pub fn nms_object_masks(mut candidates: Vec<ObjectMaskPred>, iou_thresh: f32) -> Vec<ObjectMaskPred> {
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<ObjectMaskPred> = Vec::new();
    for cand in candidates {
        let duplicate = kept.iter().any(|k| mask_iou(&k.mask, &cand.mask) >= iou_thresh);
        if !duplicate {
            kept.push(cand);
        }
    }
    for (i, m) in kept.iter_mut().enumerate() {
        m.id = i + 1;
    }
    kept
}

/// Accumulates feathered 6-class softmax probabilities for a single tile into `prob_acc`.
pub fn blend_softmax_tile(
    logits_chw: &[f32],
    tile_h: usize,
    tile_w: usize,
    pad_w: usize,
    pad_h: usize,
    y0: usize,
    x0: usize,
    full_w: usize,
    full_h: usize,
    overlap: usize,
    num_classes: usize,
    prob_acc: &mut [f32],
    w_acc: &mut [f32],
) {
    let plane = pad_w * pad_h;
    for dy in 0..tile_h {
        let top = if y0 == 0 {
            1.0
        } else {
            ((dy + 1) as f32 / overlap.max(1) as f32).min(1.0)
        };
        let bot = if y0 + tile_h >= full_h {
            1.0
        } else {
            ((tile_h - dy) as f32 / overlap.max(1) as f32).min(1.0)
        };
        let wy = top.min(bot).max(0.05);
        for dx in 0..tile_w {
            let lft = if x0 == 0 {
                1.0
            } else {
                ((dx + 1) as f32 / overlap.max(1) as f32).min(1.0)
            };
            let rgt = if x0 + tile_w >= full_w {
                1.0
            } else {
                ((tile_w - dx) as f32 / overlap.max(1) as f32).min(1.0)
            };
            let wt = lft.min(rgt).max(0.05) * wy;
            let src_i = dy * pad_w + dx;

            let mut max_l = f32::NEG_INFINITY;
            for c in 0..num_classes {
                let v = logits_chw[c * plane + src_i];
                if v > max_l {
                    max_l = v;
                }
            }
            let mut sum_e = 0.0f32;
            let mut probs = [0.0f32; 8];
            for c in 0..num_classes.min(8) {
                let e = (logits_chw[c * plane + src_i] - max_l).exp();
                probs[c] = e;
                sum_e += e;
            }
            let inv_e = 1.0 / sum_e.max(1e-6);
            let idx = (y0 + dy) * full_w + (x0 + dx);
            for c in 0..num_classes.min(8) {
                prob_acc[idx * num_classes + c] += probs[c] * inv_e * wt;
            }
            w_acc[idx] += wt;
        }
    }
}

#[cfg(feature = "onnx")]
fn tile_starts(len: usize, tile: usize, overlap: usize) -> Vec<usize> {
    let step = tile.saturating_sub(overlap).max(1);
    let mut out = Vec::new();
    let mut pos = 0usize;
    loop {
        out.push(pos.min(len.saturating_sub(tile)));
        if pos + tile >= len {
            break;
        }
        pos += step;
    }
    out.dedup();
    out
}

#[cfg(feature = "onnx")]
fn extract_tensor_f32(val: &ort::value::DynValue) -> Result<(Vec<usize>, Vec<f32>), EnhanceError> {
    use ort::value::{TensorElementType, ValueType};
    let is_f16 = matches!(
        val.dtype(),
        ValueType::Tensor {
            ty: TensorElementType::Float16,
            ..
        }
    );
    if is_f16 {
        let (shape, data) = val
            .try_extract_tensor::<half::f16>()
            .map_err(|e| EnhanceError::Inference(e.to_string()))?;
        Ok((
            shape.iter().map(|&d| d as usize).collect(),
            data.iter().map(|v| v.to_f32()).collect(),
        ))
    } else {
        let (shape, data) = val
            .try_extract_tensor::<f32>()
            .map_err(|e| EnhanceError::Inference(e.to_string()))?;
        Ok((shape.iter().map(|&d| d as usize).collect(), data.to_vec()))
    }
}

#[cfg(feature = "onnx")]
fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v.clamp(-20.0, 20.0)).exp())
}

#[cfg(feature = "onnx")]
fn run_dehalftone_tiled(
    rgba: &[u8],
    width: u32,
    height: u32,
    model_path: &Path,
    models_dir: &Path,
) -> Result<DeHalftoneResult, EnhanceError> {
    use ort::value::Tensor;

    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 || rgba.len() != w * h * 4 {
        return Err(EnhanceError::Inference("Ukuran RGBA tidak valid untuk DeHalftone.".into()));
    }
    let tile_sz = 512usize;
    let overlap = 64usize;
    let ys = tile_starts(h, tile_sz, overlap);
    let xs = tile_starts(w, tile_sz, overlap);
    let model_name = model_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("dehalftone_2head_fp16.onnx")
        .to_string();

    let (clean_acc, mask_acc, backend) = {
        let res = crate::with_session(model_path, models_dir, |entry| {
            let mut clean_acc = vec![0.0f32; w * h * 3];
            let mut mask_acc = vec![0.0f32; w * h];
            let mut w_acc = vec![0.0f32; w * h];

            for &y0 in &ys {
                for &x0 in &xs {
                    let th = (h - y0).min(tile_sz);
                    let tw = (w - x0).min(tile_sz);
                    let ph = th.div_ceil(32) * 32;
                    let pw = tw.div_ceil(32) * 32;
                    let plane = ph * pw;

                    let mut chw = vec![0.0f32; 3 * plane];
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

                    let outs = if entry.input_fp16 {
                        let chw_f16: Vec<half::f16> = chw.into_iter().map(half::f16::from_f32).collect();
                        let inp = Tensor::from_array(([1usize, 3, ph, pw], chw_f16))
                            .map_err(|e| EnhanceError::Inference(e.to_string()))?;
                        entry
                            .session
                            .run(ort::inputs![inp])
                            .map_err(|e| EnhanceError::Inference(e.to_string()))?
                    } else {
                        let inp = Tensor::from_array(([1usize, 3, ph, pw], chw))
                            .map_err(|e| EnhanceError::Inference(e.to_string()))?;
                        entry
                            .session
                            .run(ort::inputs![inp])
                            .map_err(|e| EnhanceError::Inference(e.to_string()))?
                    };

                    let (clean_data, mask_data) = if outs.len() >= 2 {
                        let (_, c_data) = extract_tensor_f32(&outs[0])?;
                        let (_, m_data) = extract_tensor_f32(&outs[1])?;
                        (c_data, m_data)
                    } else {
                        let (_, all) = extract_tensor_f32(&outs[0])?;
                        if all.len() < plane * 4 {
                            return Err(EnhanceError::Inference(
                                "Output DeHalftone harus 2 tensor atau 1 tensor 4-kanal.".into(),
                            ));
                        }
                        (all[..plane * 3].to_vec(), all[plane * 3..plane * 4].to_vec())
                    };

                    let mut lo = f32::INFINITY;
                    let mut hi = f32::NEG_INFINITY;
                    for &v in mask_data.iter().take(plane) {
                        if v.is_finite() {
                            lo = lo.min(v);
                            hi = hi.max(v);
                        }
                    }
                    let mask_is_logits = lo < -0.15 || hi > 1.15;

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
                            clean_acc[idx * 3] += clean_data[src_i].clamp(0.0, 1.0) * wt;
                            clean_acc[idx * 3 + 1] += clean_data[plane + src_i].clamp(0.0, 1.0) * wt;
                            clean_acc[idx * 3 + 2] += clean_data[2 * plane + src_i].clamp(0.0, 1.0) * wt;
                            let mv = mask_data[src_i];
                            let mp = if mask_is_logits { sigmoid(mv) } else { mv.clamp(0.0, 1.0) };
                            mask_acc[idx] += mp * wt;
                            w_acc[idx] += wt;
                        }
                    }
                }
            }

            for i in 0..w * h {
                let inv = 1.0 / w_acc[i].max(1e-6);
                clean_acc[i * 3] *= inv;
                clean_acc[i * 3 + 1] *= inv;
                clean_acc[i * 3 + 2] *= inv;
                mask_acc[i] *= inv;
            }
            Ok((clean_acc, mask_acc, entry.backend))
        });
        crate::release_session(model_path);
        res?
    };

    let mut clean_rgba = vec![255u8; w * h * 4];
    let mut halftone_mask = vec![0u8; w * h];
    for i in 0..w * h {
        let p = i * 4;
        clean_rgba[p] = (clean_acc[i * 3] * 255.0).round().clamp(0.0, 255.0) as u8;
        clean_rgba[p + 1] = (clean_acc[i * 3 + 1] * 255.0).round().clamp(0.0, 255.0) as u8;
        clean_rgba[p + 2] = (clean_acc[i * 3 + 2] * 255.0).round().clamp(0.0, 255.0) as u8;
        clean_rgba[p + 3] = rgba[p + 3];
        halftone_mask[i] = (mask_acc[i] * 255.0).round().clamp(0.0, 255.0) as u8;
    }

    Ok(DeHalftoneResult {
        clean_rgba,
        halftone_mask,
        width,
        height,
        backend,
        model_name,
    })
}

#[cfg(feature = "onnx")]
fn run_region_seg_tiled(
    rgba: &[u8],
    width: u32,
    height: u32,
    model_path: &Path,
    models_dir: &Path,
) -> Result<RegionSegResult, EnhanceError> {
    use ort::value::Tensor;

    const NUM_CLASSES: usize = 6;
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];

    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 || rgba.len() != w * h * 4 {
        return Err(EnhanceError::Inference("Ukuran RGBA tidak valid untuk RegionSeg.".into()));
    }
    let tile_sz = 512usize;
    let overlap = 64usize;
    let ys = tile_starts(h, tile_sz, overlap);
    let xs = tile_starts(w, tile_sz, overlap);
    let model_name = model_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("region_seg_6cls_fp16.onnx")
        .to_string();

    let (prob_acc, w_acc, backend) = {
        let res = crate::with_session(model_path, models_dir, |entry| {
            let mut prob_acc = vec![0.0f32; w * h * NUM_CLASSES];
            let mut w_acc = vec![0.0f32; w * h];

            for &y0 in &ys {
                for &x0 in &xs {
                    let th = (h - y0).min(tile_sz);
                    let tw = (w - x0).min(tile_sz);
                    let ph = th.div_ceil(32) * 32;
                    let pw = tw.div_ceil(32) * 32;
                    let plane = ph * pw;

                    let mut chw = vec![0.0f32; 3 * plane];
                    for dy in 0..ph {
                        let sy = (y0 + dy.min(th - 1)).min(h - 1);
                        for dx in 0..pw {
                            let sx = (x0 + dx.min(tw - 1)).min(w - 1);
                            let p = (sy * w + sx) * 4;
                            let di = dy * pw + dx;
                            chw[di] = (rgba[p] as f32 / 255.0 - MEAN[0]) / STD[0];
                            chw[plane + di] = (rgba[p + 1] as f32 / 255.0 - MEAN[1]) / STD[1];
                            chw[2 * plane + di] = (rgba[p + 2] as f32 / 255.0 - MEAN[2]) / STD[2];
                        }
                    }

                    let outs = if entry.input_fp16 {
                        let chw_f16: Vec<half::f16> = chw.into_iter().map(half::f16::from_f32).collect();
                        let inp = Tensor::from_array(([1usize, 3, ph, pw], chw_f16))
                            .map_err(|e| EnhanceError::Inference(e.to_string()))?;
                        entry
                            .session
                            .run(ort::inputs![inp])
                            .map_err(|e| EnhanceError::Inference(e.to_string()))?
                    } else {
                        let inp = Tensor::from_array(([1usize, 3, ph, pw], chw))
                            .map_err(|e| EnhanceError::Inference(e.to_string()))?;
                        entry
                            .session
                            .run(ort::inputs![inp])
                            .map_err(|e| EnhanceError::Inference(e.to_string()))?
                    };

                    let (shape, logits) = extract_tensor_f32(&outs[0])?;
                    if shape.len() < 4 || shape[1] < NUM_CLASSES || logits.len() < NUM_CLASSES * plane {
                        return Err(EnhanceError::Inference(format!(
                            "Bentuk output RegionSeg tidak valid: {shape:?}"
                        )));
                    }

                    blend_softmax_tile(
                        &logits,
                        th,
                        tw,
                        pw,
                        ph,
                        y0,
                        x0,
                        w,
                        h,
                        overlap,
                        NUM_CLASSES,
                        &mut prob_acc,
                        &mut w_acc,
                    );
                }
            }
            Ok((prob_acc, w_acc, entry.backend))
        });
        crate::release_session(model_path);
        res?
    };

    let mut classes = vec![0u8; w * h];
    let mut confidence = vec![0u8; w * h];
    for i in 0..w * h {
        let inv = 1.0 / w_acc[i].max(1e-6);
        let mut best_c = 0usize;
        let mut best_p = -1.0f32;
        for c in 0..NUM_CLASSES {
            let p = prob_acc[i * NUM_CLASSES + c] * inv;
            if p > best_p {
                best_p = p;
                best_c = c;
            }
        }
        classes[i] = best_c as u8;
        confidence[i] = (best_p.clamp(0.0, 1.0) * 255.0).round() as u8;
    }

    Ok(RegionSegResult {
        classes,
        confidence,
        width,
        height,
        backend,
        model_name,
    })
}

#[cfg(feature = "onnx")]
fn run_object_seg_onnx(
    rgba: &[u8],
    width: u32,
    height: u32,
    grid_side: usize,
    enc_path: &Path,
    dec_path: &Path,
    models_dir: &Path,
) -> Result<ObjectSegResult, EnhanceError> {
    use ort::value::Tensor;

    const SAM_SZ: usize = 1024;
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];

    let img = image::RgbaImage::from_raw(width, height, rgba.to_vec())
        .ok_or_else(|| EnhanceError::Inference("Data RGBA tidak valid untuk ObjectSeg.".into()))?;
    let resized = image::imageops::resize(
        &img,
        SAM_SZ as u32,
        SAM_SZ as u32,
        image::imageops::FilterType::Triangle,
    );
    let plane = SAM_SZ * SAM_SZ;
    let mut chw = vec![0.0f32; 3 * plane];
    for (i, px) in resized.pixels().enumerate() {
        chw[i] = (px[0] as f32 / 255.0 - MEAN[0]) / STD[0];
        chw[plane + i] = (px[1] as f32 / 255.0 - MEAN[1]) / STD[1];
        chw[2 * plane + i] = (px[2] as f32 / 255.0 - MEAN[2]) / STD[2];
    }

    let model_name = enc_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("edgesam_encoder_fp16.onnx")
        .to_string();

    // 1. Run image encoder once to obtain `[1, 256, 64, 64]` embeddings.
    let (emb_shape, emb_data, backend) = {
        let res = crate::with_session(enc_path, models_dir, |entry| {
            let outs = if entry.input_fp16 {
                let chw_f16: Vec<half::f16> = chw.into_iter().map(half::f16::from_f32).collect();
                let inp = Tensor::from_array(([1usize, 3, SAM_SZ, SAM_SZ], chw_f16))
                    .map_err(|e| EnhanceError::Inference(e.to_string()))?;
                entry
                    .session
                    .run(ort::inputs![inp])
                    .map_err(|e| EnhanceError::Inference(e.to_string()))?
            } else {
                let inp = Tensor::from_array(([1usize, 3, SAM_SZ, SAM_SZ], chw))
                    .map_err(|e| EnhanceError::Inference(e.to_string()))?;
                entry
                    .session
                    .run(ort::inputs![inp])
                    .map_err(|e| EnhanceError::Inference(e.to_string()))?
            };
            let (shape, data) = extract_tensor_f32(&outs[0])?;
            Ok((shape, data, entry.backend))
        });
        crate::release_session(enc_path);
        res?
    };

    if emb_shape.len() != 4 {
        return Err(EnhanceError::Inference(format!(
            "Bentuk embedding ObjectSeg tidak didukung: {emb_shape:?}"
        )));
    }
    let emb_arr: [usize; 4] = [emb_shape[0], emb_shape[1], emb_shape[2], emb_shape[3]];

    // 2. Prompt decoder on a sparse grid over non-white foreground points.
    let (w, h) = (width as usize, height as usize);
    let total_px = w * h;
    let min_area = ((total_px as f32) * 0.005) as usize;
    let max_area = ((total_px as f32) * 0.75) as usize;

    let candidates = {
        let res = crate::with_session(dec_path, models_dir, |entry| {
            use ort::value::{TensorElementType, ValueType};

            // Inspect decoder input signature dynamically so both EdgeSAM and SAM2 work.
            let mut emb_name = "image_embeddings".to_string();
            let mut pts_name = "point_coords".to_string();
            let mut lbl_name = "point_labels".to_string();
            let mut lbl_is_i64 = false;
            let mut has_mask_input = false;
            let mut mask_inp_name = "mask_input".to_string();
            let mut has_has_mask = false;
            let mut has_mask_name = "has_mask_input".to_string();
            let mut has_orig_sz = false;
            let mut orig_sz_name = "orig_im_size".to_string();
            let mut orig_sz_is_i64 = false;

            for inp in entry.session.inputs() {
                let name = inp.name();
                let low = name.to_ascii_lowercase();
                let is_i64 = matches!(
                    inp.dtype(),
                    ValueType::Tensor { ty: TensorElementType::Int64, .. }
                );
                if low.contains("emb") {
                    emb_name = name.to_string();
                } else if low.contains("coord") || low.contains("point") && !low.contains("label") {
                    pts_name = name.to_string();
                } else if low.contains("label") {
                    lbl_name = name.to_string();
                    lbl_is_i64 = is_i64;
                } else if low == "mask_input" || (low.contains("mask") && low.contains("input") && !low.contains("has")) {
                    has_mask_input = true;
                    mask_inp_name = name.to_string();
                } else if low.contains("has_mask") {
                    has_has_mask = true;
                    has_mask_name = name.to_string();
                } else if low.contains("orig") && low.contains("size") {
                    has_orig_sz = true;
                    orig_sz_name = name.to_string();
                    orig_sz_is_i64 = is_i64;
                }
            }

            let mut found = Vec::new();
            for gy in 0..grid_side {
                for gx in 0..grid_side {
                    let fx = (gx as f32 + 0.5) / grid_side as f32;
                    let fy = (gy as f32 + 0.5) / grid_side as f32;
                    let px_x = ((fx * w as f32) as usize).min(w - 1);
                    let px_y = ((fy * h as f32) as usize).min(h - 1);
                    let p = (px_y * w + px_x) * 4;
                    let (r, g, b, a) = (rgba[p], rgba[p + 1], rgba[p + 2], rgba[p + 3]);
                    let lum = 0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32;
                    let chr = r.max(g).max(b) - r.min(g).min(b);
                    if a < 64 || (lum >= 242.0 && chr <= 10) {
                        continue;
                    }

                    let pt_coords = vec![fx * SAM_SZ as f32, fy * SAM_SZ as f32];
                    let mut named_inputs: Vec<(String, ort::value::DynValue)> = Vec::with_capacity(6);
                    named_inputs.push((
                        emb_name.clone(),
                        Tensor::from_array((emb_arr, emb_data.clone()))
                            .map_err(|e| EnhanceError::Inference(e.to_string()))?
                            .into_dyn(),
                    ));
                    named_inputs.push((
                        pts_name.clone(),
                        Tensor::from_array(([1usize, 1, 2], pt_coords))
                            .map_err(|e| EnhanceError::Inference(e.to_string()))?
                            .into_dyn(),
                    ));
                    if lbl_is_i64 {
                        named_inputs.push((
                            lbl_name.clone(),
                            Tensor::from_array(([1usize, 1], vec![1i64]))
                                .map_err(|e| EnhanceError::Inference(e.to_string()))?
                                .into_dyn(),
                        ));
                    } else {
                        named_inputs.push((
                            lbl_name.clone(),
                            Tensor::from_array(([1usize, 1], vec![1.0f32]))
                                .map_err(|e| EnhanceError::Inference(e.to_string()))?
                                .into_dyn(),
                        ));
                    }
                    if has_mask_input {
                        named_inputs.push((
                            mask_inp_name.clone(),
                            Tensor::from_array(([1usize, 1, 256, 256], vec![0.0f32; 256 * 256]))
                                .map_err(|e| EnhanceError::Inference(e.to_string()))?
                                .into_dyn(),
                        ));
                    }
                    if has_has_mask {
                        named_inputs.push((
                            has_mask_name.clone(),
                            Tensor::from_array(([1usize], vec![0.0f32]))
                                .map_err(|e| EnhanceError::Inference(e.to_string()))?
                                .into_dyn(),
                        ));
                    }
                    if has_orig_sz {
                        if orig_sz_is_i64 {
                            named_inputs.push((
                                orig_sz_name.clone(),
                                Tensor::from_array(([2usize], vec![height as i64, width as i64]))
                                    .map_err(|e| EnhanceError::Inference(e.to_string()))?
                                    .into_dyn(),
                            ));
                        } else {
                            named_inputs.push((
                                orig_sz_name.clone(),
                                Tensor::from_array(([2usize], vec![height as f32, width as f32]))
                                    .map_err(|e| EnhanceError::Inference(e.to_string()))?
                                    .into_dyn(),
                            ));
                        }
                    }

                    let outs = entry
                        .session
                        .run(named_inputs)
                        .map_err(|e| EnhanceError::Inference(e.to_string()))?;
                    if outs.len() < 2 {
                        continue;
                    }
                    // Identify score tensor (rank <= 3) and mask tensor (rank == 4) dynamically.
                    let (s0, d0) = extract_tensor_f32(&outs[0])?;
                    let (s1, d1) = extract_tensor_f32(&outs[1])?;
                    let (scores, mshape, mdata) = if s0.len() == 4 && s1.len() <= 3 {
                        (d1, s0, d0)
                    } else if s1.len() == 4 && s0.len() <= 3 {
                        (d0, s1, d1)
                    } else {
                        continue;
                    };
                    if scores.is_empty() || mshape.len() < 4 {
                        continue;
                    }
                    let num_m = scores.len().min(mshape[1]);
                    let (mh, mw) = (mshape[2], mshape[3]);
                    let (best_i, &best_score) = scores[..num_m]
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .unwrap();
                    if best_score < 0.72 {
                        continue;
                    }
                    let mplane = mh * mw;
                    let off = best_i * mplane;
                    if mdata.len() < off + mplane {
                        continue;
                    }
                    let raw_u8: Vec<u8> = mdata[off..off + mplane]
                        .iter()
                        .map(|&v| if v > 0.0 { 255u8 } else { 0u8 })
                        .collect();
                    let Some(mimg) = image::GrayImage::from_raw(mw as u32, mh as u32, raw_u8) else {
                        continue;
                    };
                    let full_mask = image::imageops::resize(
                        &mimg,
                        width,
                        height,
                        image::imageops::FilterType::Nearest,
                    )
                    .into_raw();

                    let mut area = 0usize;
                    let (mut x0, mut y0, mut x1, mut y1) = (width, height, 0u32, 0u32);
                    for (idx, &mv) in full_mask.iter().enumerate() {
                        if mv >= 128 {
                            area += 1;
                            let x = (idx % w) as u32;
                            let y = (idx / w) as u32;
                            x0 = x0.min(x);
                            y0 = y0.min(y);
                            x1 = x1.max(x);
                            y1 = y1.max(y);
                        }
                    }
                    if area >= min_area && area <= max_area {
                        found.push(ObjectMaskPred {
                            id: 0,
                            bbox: [x0, y0, x1, y1],
                            mask: full_mask,
                            score: best_score,
                        });
                    }
                }
            }
            Ok(found)
        });
        crate::release_session(dec_path);
        res?
    };

    let masks = nms_object_masks(candidates, 0.70);
    Ok(ObjectSegResult {
        masks,
        width,
        height,
        backend,
        model_name,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoder_path_resolution_replaces_encoder_suffix() {
        let enc = PathBuf::from("models/edgesam_encoder_fp16.onnx");
        assert_eq!(
            resolve_decoder_path(&enc),
            Some(PathBuf::from("models/edgesam_decoder_fp16.onnx"))
        );
        assert!(resolve_decoder_path(Path::new("models/other.onnx")).is_none());
    }

    #[test]
    fn missing_perception_models_report_clean_errors() {
        let enhancer = Enhancer::new(PathBuf::from("__nonexistent_models_dir__"));
        let rgba = vec![255u8; 16 * 16 * 4];
        assert!(matches!(
            run_degrain_rgba(&enhancer, &rgba, 16, 16),
            Err(EnhanceError::ModelMissing(_))
        ));
        assert!(matches!(
            run_dehalftone_rgba(&enhancer, &rgba, 16, 16),
            Err(EnhanceError::ModelMissing(_))
        ));
        assert!(matches!(
            run_region_seg_rgba(&enhancer, &rgba, 16, 16),
            Err(EnhanceError::ModelMissing(_))
        ));
        assert!(matches!(
            run_object_seg_rgba(&enhancer, &rgba, 16, 16, 4),
            Err(EnhanceError::ModelMissing(_))
        ));
    }

    #[test]
    fn nms_deduplicates_overlapping_masks_and_keeps_disjoint() {
        let mut m1 = vec![0u8; 100];
        let mut m2 = vec![0u8; 100];
        let mut m3 = vec![0u8; 100];
        for i in 0..20 {
            m1[i] = 255;
            m2[i] = 255;
        }
        m2[20] = 255; // IoU(m1, m2) = 20/21 ~= 0.95
        for i in 60..80 {
            m3[i] = 255;
        }
        let kept = nms_object_masks(
            vec![
                ObjectMaskPred { id: 0, bbox: [0, 0, 10, 2], mask: m2, score: 0.90 },
                ObjectMaskPred { id: 0, bbox: [0, 0, 10, 2], mask: m1, score: 0.95 },
                ObjectMaskPred { id: 0, bbox: [0, 6, 10, 8], mask: m3, score: 0.85 },
            ],
            0.70,
        );
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0].id, 1);
        assert!((kept[0].score - 0.95).abs() < 1e-6);
        assert_eq!(kept[1].id, 2);
        assert!((kept[1].score - 0.85).abs() < 1e-6);
    }

    #[test]
    fn softmax_tile_blending_selects_dominant_class() {
        let (th, tw, nc) = (4usize, 4usize, 6usize);
        let plane = th * tw;
        let mut logits = vec![0.0f32; nc * plane];
        // Make class 3 (Halftone) strongly dominant everywhere.
        for i in 0..plane {
            logits[3 * plane + i] = 8.0;
        }
        let mut prob_acc = vec![0.0f32; plane * nc];
        let mut w_acc = vec![0.0f32; plane];
        blend_softmax_tile(&logits, th, tw, tw, th, 0, 0, tw, th, 2, nc, &mut prob_acc, &mut w_acc);
        for i in 0..plane {
            let p3 = prob_acc[i * nc + 3] / w_acc[i];
            assert!(p3 > 0.99, "expected class 3 prob > 0.99, got {p3}");
        }
    }
}
