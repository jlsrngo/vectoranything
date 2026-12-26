//! Optional AI-assisted preprocessing crate for VectorAnything.
//!
//! Cleans JPEG noise, sharpens flat-art edges, or predicts foreground alpha masks
//! using small permissive ONNX models (`realesr-general-wdn-x4v3.onnx`,
//! `RealESRGAN_x4plus_anime_6B.onnx`, `u2netp.onnx`) before tracing.
//!
//! Without the `onnx` feature (or when model files are missing), callers get a
//! clean error and can transparently fall back to deterministic `core/tracer`.

pub mod models;
pub mod tile;

use std::path::PathBuf;

pub use models::{ModelKind, ModelStatus, default_models_dir, inspect_models, sha256_file};
pub use tile::{TileConfig, process_tiled_rgb};

#[derive(Debug, Clone)]
pub struct EnhancedImage {
    pub rgba: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub backend: &'static str,
}

#[derive(Debug)]
pub enum EnhanceError {
    ModelMissing(PathBuf),
    RuntimeUnavailable(&'static str),
    Inference(String),
}

impl std::fmt::Display for EnhanceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EnhanceError::ModelMissing(p) => {
                write!(f, "Model AI tidak ditemukan di: {}", p.display())
            }
            EnhanceError::RuntimeUnavailable(msg) => write!(f, "{msg}"),
            EnhanceError::Inference(msg) => write!(f, "Inferensi AI gagal: {msg}"),
        }
    }
}

impl std::error::Error for EnhanceError {}

/// Local AI enhancer pointing at a `models/` directory.
#[derive(Debug, Clone)]
pub struct Enhancer {
    pub models_dir: PathBuf,
}

impl Default for Enhancer {
    fn default() -> Self {
        Self {
            models_dir: default_models_dir(),
        }
    }
}

impl Enhancer {
    pub fn new(models_dir: PathBuf) -> Self {
        Self { models_dir }
    }

    pub fn statuses(&self) -> Vec<ModelStatus> {
        inspect_models(&self.models_dir)
    }

    pub fn is_runtime_enabled(&self) -> bool {
        cfg!(feature = "onnx")
    }

    pub fn model_path(&self, kind: ModelKind) -> PathBuf {
        self.models_dir.join(kind.filename())
    }

    /// Runs super-resolution / denoise enhancement (`ModelKind::Denoise` or `ModelKind::SharpenArt`).
    pub fn enhance_rgba(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        kind: ModelKind,
    ) -> Result<EnhancedImage, EnhanceError> {
        let model_path = self.model_path(kind);
        if !model_path.is_file() {
            return Err(EnhanceError::ModelMissing(model_path));
        }
        #[cfg(feature = "onnx")]
        {
            return run_onnx_sr(rgba, width, height, kind, &model_path);
        }
        #[cfg(not(feature = "onnx"))]
        {
            let _ = (rgba, width, height);
            Err(EnhanceError::RuntimeUnavailable(
                "Fitur AI (ONNX) belum diaktifkan pada build ini. Aktifkan feature `onnx` pada crate `enhance`.",
            ))
        }
    }

    /// Predicts foreground alpha mask via `u2netp.onnx` and merges it into `rgba`.
    pub fn remove_background_rgba(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
    ) -> Result<EnhancedImage, EnhanceError> {
        let model_path = self.model_path(ModelKind::RemoveBg);
        if !model_path.is_file() {
            return Err(EnhanceError::ModelMissing(model_path));
        }
        #[cfg(feature = "onnx")]
        {
            return run_onnx_u2netp(rgba, width, height, &model_path);
        }
        #[cfg(not(feature = "onnx"))]
        {
            let _ = (rgba, width, height);
            Err(EnhanceError::RuntimeUnavailable(
                "Fitur hapus latar AI (u2netp) belum diaktifkan pada build ini. Aktifkan feature `onnx` pada crate `enhance`.",
            ))
        }
    }
}

/// Splits RGBA8 into RGB8 + A8.
pub fn split_rgba(rgba: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let n = rgba.len() / 4;
    let mut rgb = Vec::with_capacity(n * 3);
    let mut alpha = Vec::with_capacity(n);
    for px in rgba.chunks_exact(4) {
        rgb.extend_from_slice(&px[..3]);
        alpha.push(px[3]);
    }
    (rgb, alpha)
}

/// Combines RGB8 + optional A8 back into RGBA8.
pub fn join_rgba(rgb: &[u8], alpha: Option<&[u8]>) -> Vec<u8> {
    let n = rgb.len() / 3;
    let mut out = Vec::with_capacity(n * 4);
    for (i, px) in rgb.chunks_exact(3).enumerate() {
        out.extend_from_slice(px);
        out.push(alpha.and_then(|a| a.get(i).copied()).unwrap_or(255));
    }
    out
}

#[cfg(feature = "onnx")]
fn ort_env() -> Result<&'static ort::environment::Environment, EnhanceError> {
    use std::sync::OnceLock;
    static ENV: OnceLock<ort::environment::Environment> = OnceLock::new();
    if let Some(env) = ENV.get() {
        return Ok(env);
    }
    let env = ort::init()
        .build()
        .map_err(|e| EnhanceError::Inference(e.to_string()))?;
    let _ = ENV.set(env);
    Ok(ENV.get().expect("ort env just initialized"))
}

#[cfg(feature = "onnx")]
fn build_session(model_path: &std::path::Path) -> Result<(ort::session::Session, &'static str), EnhanceError> {
    use ort::{ep, session::Session};

    let env = ort_env()?;
    if let Ok(builder) = Session::builder(env) {
        if let Ok(mut dml) = builder.with_execution_providers([ep::DirectML::default().build()]) {
            if let Ok(session) = dml.commit_from_file(model_path) {
                return Ok((session, "onnx-directml"));
            }
        }
    }
    let mut builder = Session::builder(env).map_err(|e| EnhanceError::Inference(e.to_string()))?;
    let session = builder
        .commit_from_file(model_path)
        .map_err(|e| EnhanceError::Inference(e.to_string()))?;
    Ok((session, "onnx-cpu"))
}

#[cfg(feature = "onnx")]
fn run_onnx_sr(
    rgba: &[u8],
    width: u32,
    height: u32,
    kind: ModelKind,
    model_path: &std::path::Path,
) -> Result<EnhancedImage, EnhanceError> {
    use ort::value::Tensor;

    let (mut session, backend) = build_session(model_path)?;
    let (rgb, alpha) = split_rgba(rgba);
    let scale = kind.scale();
    let cfg = TileConfig {
        tile_size: 192,
        overlap: 16,
        scale,
    };

    let (out_rgb, out_w, out_h) = process_tiled_rgb(&rgb, width, height, cfg, |tile, tw, th| {
        let (twu, thu) = (tw as usize, th as usize);
        let plane = twu * thu;
        let mut chw = vec![0.0f32; 3 * plane];
        for y in 0..thu {
            for x in 0..twu {
                let s = (y * twu + x) * 3;
                let idx = y * twu + x;
                chw[idx] = tile[s] as f32 / 255.0;
                chw[plane + idx] = tile[s + 1] as f32 / 255.0;
                chw[2 * plane + idx] = tile[s + 2] as f32 / 255.0;
            }
        }
        let input = Tensor::from_array(([1usize, 3, thu, twu], chw))
            .map_err(|e| e.to_string())?;
        let outputs = session
            .run(ort::inputs![input])
            .map_err(|e| e.to_string())?;
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        let (oh, ow) = (shape[2] as usize, shape[3] as usize);
        let out_plane = oh * ow;
        let mut out = vec![0u8; out_plane * 3];
        for i in 0..out_plane {
            out[i * 3] = (data[i].clamp(0.0, 1.0) * 255.0).round() as u8;
            out[i * 3 + 1] = (data[out_plane + i].clamp(0.0, 1.0) * 255.0).round() as u8;
            out[i * 3 + 2] = (data[2 * out_plane + i].clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        Ok(out)
    })
    .map_err(EnhanceError::Inference)?;

    let out_alpha = if alpha.iter().any(|&a| a < 255) {
        let a_img = image::GrayImage::from_raw(width, height, alpha)
            .ok_or_else(|| EnhanceError::Inference("Alpha mask tidak valid.".into()))?;
        Some(
            image::imageops::resize(&a_img, out_w, out_h, image::imageops::FilterType::Triangle)
                .into_raw(),
        )
    } else {
        None
    };

    Ok(EnhancedImage {
        rgba: join_rgba(&out_rgb, out_alpha.as_deref()),
        width: out_w,
        height: out_h,
        backend,
    })
}

#[cfg(feature = "onnx")]
fn run_onnx_u2netp(
    rgba: &[u8],
    width: u32,
    height: u32,
    model_path: &std::path::Path,
) -> Result<EnhancedImage, EnhanceError> {
    use ort::value::Tensor;

    const SIZE: usize = 320;
    let (mut session, backend) = build_session(model_path)?;
    let img = image::RgbaImage::from_raw(width, height, rgba.to_vec())
        .ok_or_else(|| EnhanceError::Inference("Data RGBA tidak valid.".into()))?;
    let small = image::imageops::resize(
        &img,
        SIZE as u32,
        SIZE as u32,
        image::imageops::FilterType::Triangle,
    );

    let plane = SIZE * SIZE;
    let mut chw = vec![0.0f32; 3 * plane];
    let mean = [0.485f32, 0.456, 0.406];
    let std = [0.229f32, 0.224, 0.225];
    for (i, px) in small.pixels().enumerate() {
        chw[i] = (px[0] as f32 / 255.0 - mean[0]) / std[0];
        chw[plane + i] = (px[1] as f32 / 255.0 - mean[1]) / std[1];
        chw[2 * plane + i] = (px[2] as f32 / 255.0 - mean[2]) / std[2];
    }

    let input = Tensor::from_array(([1usize, 3, SIZE, SIZE], chw))
        .map_err(|e| EnhanceError::Inference(e.to_string()))?;
    let outputs = session
        .run(ort::inputs![input])
        .map_err(|e| EnhanceError::Inference(e.to_string()))?;
    let (_, data) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| EnhanceError::Inference(e.to_string()))?;
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for &v in data.iter().take(plane) {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    let span = (hi - lo).max(1e-6);
    let mask_small: Vec<u8> = data
        .iter()
        .take(plane)
        .map(|&v| (((v - lo) / span).clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();
    let mask_img = image::GrayImage::from_raw(SIZE as u32, SIZE as u32, mask_small)
        .ok_or_else(|| EnhanceError::Inference("Mask output tidak valid.".into()))?;
    let mask = image::imageops::resize(&mask_img, width, height, image::imageops::FilterType::Triangle);

    let mut out = rgba.to_vec();
    for (i, px) in out.chunks_exact_mut(4).enumerate() {
        px[3] = ((px[3] as u16 * mask.as_raw()[i] as u16) / 255) as u8;
    }
    Ok(EnhancedImage {
        rgba: out,
        width,
        height,
        backend,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_missing_models_gracefully() {
        let dir = std::env::temp_dir().join("va-enhance-empty-test");
        let enhancer = Enhancer::new(dir);
        let statuses = enhancer.statuses();
        assert_eq!(statuses.len(), 3);
        assert!(statuses.iter().all(|s| !s.available));
        let err = enhancer.enhance_rgba(&[0; 16], 2, 2, ModelKind::Denoise).unwrap_err();
        assert!(matches!(err, EnhanceError::ModelMissing(_)));
    }

    #[test]
    fn split_and_join_rgba_roundtrip() {
        let rgba = vec![10, 20, 30, 255, 40, 50, 60, 128];
        let (rgb, a) = split_rgba(&rgba);
        assert_eq!(join_rgba(&rgb, Some(&a)), rgba);
    }
}
