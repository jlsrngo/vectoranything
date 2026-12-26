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
            return run_onnx_sr(rgba, width, height, kind, &model_path, &self.models_dir);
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
            return run_onnx_u2netp(rgba, width, height, &model_path, &self.models_dir);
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
fn find_ort_dylib(models_dir: &std::path::Path) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("ORT_DYLIB_PATH").map(PathBuf::from) {
        if p.is_file() {
            return Some(p);
        }
    }
    let dll = if cfg!(windows) {
        "onnxruntime.dll"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime.dylib"
    } else {
        "libonnxruntime.so"
    };
    let in_models = models_dir.join(dll);
    if in_models.is_file() {
        return Some(in_models);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            let beside = parent.join(dll);
            if beside.is_file() {
                return Some(beside);
            }
            let nested = parent.join("models").join(dll);
            if nested.is_file() {
                return Some(nested);
            }
        }
    }
    None
}

#[cfg(feature = "onnx")]
fn ort_env(models_dir: &std::path::Path) -> Result<&'static ort::environment::Environment, EnhanceError> {
    use std::sync::OnceLock;
    static ENV: OnceLock<ort::environment::Environment> = OnceLock::new();
    if let Some(env) = ENV.get() {
        return Ok(env);
    }
    let builder = if let Some(dll) = find_ort_dylib(models_dir) {
        ort::init_from(dll).map_err(|e| EnhanceError::Inference(e.to_string()))?
    } else {
        ort::init()
    };
    let env = builder
        .build()
        .map_err(|e| EnhanceError::Inference(e.to_string()))?;
    let _ = ENV.set(env);
    Ok(ENV.get().expect("ort env just initialized"))
}

#[cfg(feature = "onnx")]
fn build_session(
    model_path: &std::path::Path,
    models_dir: &std::path::Path,
) -> Result<(ort::session::Session, &'static str), EnhanceError> {
    use ort::{ep, session::Session};

    let env = ort_env(models_dir)?;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8))
        .unwrap_or(4);
    if let Ok(builder) = Session::builder(env) {
        if let Ok(builder) = builder.with_intra_threads(threads) {
            if let Ok(mut dml) = builder.with_execution_providers([ep::DirectML::default().build().error_on_failure()]) {
                if let Ok(session) = dml.commit_from_file(model_path) {
                    return Ok((session, "onnx-directml"));
                }
            }
        }
    }
    let mut builder = Session::builder(env)
        .map_err(|e| EnhanceError::Inference(e.to_string()))?
        .with_intra_threads(threads)
        .map_err(|e| EnhanceError::Inference(e.to_string()))?;
    let session = builder
        .commit_from_file(model_path)
        .map_err(|e| EnhanceError::Inference(e.to_string()))?;
    Ok((session, "onnx-cpu"))
}

#[cfg(feature = "onnx")]
fn with_session<T>(
    model_path: &std::path::Path,
    models_dir: &std::path::Path,
    f: impl FnOnce(&mut ort::session::Session, &'static str) -> Result<T, EnhanceError>,
) -> Result<T, EnhanceError> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    type Cache = HashMap<PathBuf, (ort::session::Session, &'static str)>;
    static SESSIONS: OnceLock<Mutex<Cache>> = OnceLock::new();
    let cache = SESSIONS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache
        .lock()
        .map_err(|_| EnhanceError::Inference("Session cache terkunci.".into()))?;
    if !guard.contains_key(model_path) {
        let built = build_session(model_path, models_dir)?;
        guard.insert(model_path.to_path_buf(), built);
    }
    let (session, backend) = guard.get_mut(model_path).expect("inserted above");
    f(session, *backend)
}

#[cfg(feature = "onnx")]
fn run_onnx_sr(
    rgba: &[u8],
    width: u32,
    height: u32,
    kind: ModelKind,
    model_path: &std::path::Path,
    models_dir: &std::path::Path,
) -> Result<EnhancedImage, EnhanceError> {
    use ort::value::Tensor;

    let (rgb, alpha) = split_rgba(rgba);
    let scale = kind.scale();
    let cfg = TileConfig {
        tile_size: 256,
        overlap: 16,
        scale,
    };

    let (out_rgb, out_w, out_h, backend) = with_session(model_path, models_dir, |session, backend| {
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
        Ok((out_rgb, out_w, out_h, backend))
    })?;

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
    models_dir: &std::path::Path,
) -> Result<EnhancedImage, EnhanceError> {
    use ort::value::Tensor;

    const SIZE: usize = 320;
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

    let (mask_small, backend) = with_session(model_path, models_dir, |session, backend| {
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
        Ok((mask_small, backend))
    })?;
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

/// Fast local heuristic (<1ms) to decide whether AI super-resolution will help.
/// Returns `Some(ModelKind::SharpenArt)` for low-res/blocky flat art or logos,
/// `Some(ModelKind::Denoise)` for low-res/blocky photos, or `None` for crisp large images.
///
/// ponytail: uses resolution + 8x8 JPEG blockiness ratio only; upgrade to Laplacian
/// blur variance if soft out-of-focus large PNGs need auto-enhancement too.
pub fn recommend_model(rgba: &[u8], width: u32, height: u32) -> Option<ModelKind> {
    let (w, h) = (width as usize, height as usize);
    if w < 16 || h < 16 || rgba.len() != w * h * 4 {
        return None;
    }
    let low_res = w.max(h) <= 420 || w.min(h) <= 300;
    let blocky = !low_res && jpeg_blockiness(rgba, w, h);
    if !low_res && !blocky {
        return None;
    }
    // Prefer RestoreLogo (1×, 76 MB, nearly lossless on clean input, best for logos/line-art)
    // over SharpenArt/Denoise (4× upscalers, degrade clean input to ~29 dB).
    Some(if looks_flat_or_mono(rgba, w, h) {
        ModelKind::RestoreLogo
    } else {
        ModelKind::Denoise
    })
}

fn luma_at(rgba: &[u8], w: usize, x: usize, y: usize) -> f32 {
    let i = (y * w + x) * 4;
    0.299 * rgba[i] as f32 + 0.587 * rgba[i + 1] as f32 + 0.114 * rgba[i + 2] as f32
}

fn jpeg_blockiness(rgba: &[u8], w: usize, h: usize) -> bool {
    // Keep stride a power of two starting at `step` so `x % 8 == 0` / `y % 8 == 0` are sampled.
    let step = if w.max(h) > 1024 { 2usize } else { 1usize };
    let (mut b_sum, mut b_cnt) = (0.0f64, 0u64);
    let (mut i_sum, mut i_cnt) = (0.0f64, 0u64);
    for y in (step..h).step_by(step) {
        let on_y = y % 8 == 0;
        for x in (step..w).step_by(step) {
            let on_x = x % 8 == 0;
            let c = luma_at(rgba, w, x, y);
            let dh = (c - luma_at(rgba, w, x - 1, y)).abs() as f64;
            if on_x {
                b_sum += dh;
                b_cnt += 1;
            } else {
                i_sum += dh;
                i_cnt += 1;
            }
            let dv = (c - luma_at(rgba, w, x, y - 1)).abs() as f64;
            if on_y {
                b_sum += dv;
                b_cnt += 1;
            } else {
                i_sum += dv;
                i_cnt += 1;
            }
        }
    }
    if b_cnt == 0 || i_cnt == 0 {
        return false;
    }
    let b_avg = b_sum / b_cnt as f64;
    let i_avg = i_sum / i_cnt as f64;
    b_avg > 2.5 && b_avg > i_avg * 1.35
}

fn looks_flat_or_mono(rgba: &[u8], w: usize, h: usize) -> bool {
    let total = w * h;
    let stride = (total / 4096).max(1);
    let mut buckets = std::collections::HashMap::<u16, u32>::new();
    let (mut sampled, mut low_sat) = (0u32, 0u32);
    for idx in (0..total).step_by(stride) {
        let i = idx * 4;
        if rgba[i + 3] < 32 {
            continue;
        }
        let (r, g, b) = (rgba[i], rgba[i + 1], rgba[i + 2]);
        let maxc = r.max(g).max(b);
        let minc = r.min(g).min(b);
        if maxc - minc <= 24 {
            low_sat += 1;
        }
        let key = (((r >> 4) as u16) << 8) | (((g >> 4) as u16) << 4) | ((b >> 4) as u16);
        *buckets.entry(key).or_insert(0) += 1;
        sampled += 1;
    }
    if sampled == 0 {
        return true;
    }
    if low_sat * 100 >= sampled * 80 {
        return true;
    }
    let mut counts: Vec<u32> = buckets.into_values().collect();
    counts.sort_unstable_by(|a, b| b.cmp(a));
    let top_sum: u32 = counts.into_iter().take(24).sum();
    top_sum * 100 >= sampled * 85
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

    #[test]
    fn recommend_model_detects_low_res_and_blocky() {
        // Small opaque B&W image -> RestoreLogo (inkvec restorer)
        let mut small = vec![0u8; 184 * 184 * 4];
        for px in small.chunks_exact_mut(4) {
            px[3] = 255;
        }
        assert_eq!(recommend_model(&small, 184, 184), Some(ModelKind::RestoreLogo));

        // Large clean image -> None (skip AI)
        let large_clean = vec![240u8; 736 * 735 * 4];
        assert_eq!(recommend_model(&large_clean, 736, 735), None);

        // Large colorful 8x8 blocky image -> Denoise (wdn-x4v3)
        let (w, h) = (512usize, 512usize);
        let mut blocky = vec![255u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let bx = x / 8;
                let by = y / 8;
                let i = (y * w + x) * 4;
                blocky[i] = ((bx * 53 + by * 97) % 256) as u8;
                blocky[i + 1] = ((bx * 127 + by * 31) % 256) as u8;
                blocky[i + 2] = ((bx * 19 + by * 163) % 256) as u8;
                blocky[i + 3] = 255;
            }
        }
        assert_eq!(recommend_model(&blocky, w as u32, h as u32), Some(ModelKind::Denoise));
    }
}
