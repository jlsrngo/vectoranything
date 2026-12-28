//! Optional AI-assisted preprocessing crate for VectorAnything.
//!
//! Cleans JPEG noise, sharpens flat-art edges, restores logos, or predicts foreground
//! alpha masks using lightweight local ONNX models (SPAN 2×, Logolabs `restorer.onnx`,
//! BiRefNet_lite / ISNet / MODNet / u2netp, or user-supplied custom `.onnx` models)
//! before vector tracing.
//!
//! Supports both FP16 and FP32 ONNX models, automatic scale detection (1×/2×/3×/4×),
//! alpha-over-white compositing, and replicate-edge mod-16 tile padding.
//!
//! Without the `onnx` feature (or when model files are missing), callers get a
//! clean error and can transparently fall back to deterministic `core/tracer`.

pub mod edge_palette;
pub mod font_match;
pub mod lineart;
pub mod models;
pub mod ocr_det;
pub mod perception;
pub mod preprocess;
pub mod smart;
pub mod storia_font;
pub mod tile;

use std::path::{Path, PathBuf};

pub use edge_palette::{
    EdgeMaskedPaletteConfig, EdgeMaskedQuantStats, compute_sobel_edge_mask,
    edge_masked_oklab_quantize_rgba,
};
pub use font_match::{
    FontCandidate, FontCategory, FontProfile, GateRejection, GateReport, MIN_PIXEL_IOU,
    pixel_iou, verify_three_gates,
};
pub use lineart::{extract_contour_edge_mask, extract_lineart_from_path, extract_lineart_rgba};
pub use models::{
    ModelKind, ModelStatus, default_models_dir, discover_custom_models, inspect_models, sha256_file,
};
pub use ocr_det::{
    OcrGateRejection, OcrLine, TextBbox, check_ocr_replacement_gate, crop_rgba_bbox, decode_ctc,
    detect_and_read_text, extract_text_boxes,
};
pub use perception::{
    DeHalftoneResult, ObjectMaskPred, ObjectSegResult, RegionSegResult, blend_softmax_tile,
    mask_iou, nms_object_masks, resolve_decoder_path, run_degrain_rgba, run_dehalftone_rgba,
    run_object_seg_rgba, run_region_seg_rgba,
};
pub use preprocess::{
    SmoothKind, SolidCleanup, ThresholdMethod, bilateral_filter_rgba, bleed_transparent_rgb_rgba,
    dilate_flat_under_ink_rgba, hard_edge_mono_rgba, harden_alpha_channel_rgba,
    harden_ink_mask_sdf_rgba, oklab_quantize_solid_rgba, oklab_to_srgb, otsu_u8, srgb_to_oklab,
};
pub use smart::{
    ImageProfile, OcrStackPlan, RoutePreset, SeparatedLayers, SmartPlan, boost_saturation_rgba,
    inspect_image_profile, plan_smart_pipeline, recompose_ink_flat_rgba, separate_ink_flat_hybrid,
};
pub use storia_font::{
    StoriaFontHit, build_storia_grid_tensor, cached_google_font_path, classify_font_storia,
    ensure_google_font_cached, google_font_raw_url, parse_storia_classnames,
};
pub use tile::{TileConfig, process_tiled_rgb};

#[derive(Debug, Clone)]
pub struct EnhancedImage {
    pub rgba: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub backend: &'static str,
    pub scale: u32,
    pub model_name: String,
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

    pub fn custom_models(&self) -> Vec<PathBuf> {
        discover_custom_models(&self.models_dir)
    }

    pub fn is_runtime_enabled(&self) -> bool {
        cfg!(feature = "onnx")
    }

    /// Resolves the best installed file path for `kind` inside `models_dir`.
    pub fn model_path(&self, kind: ModelKind) -> PathBuf {
        kind.resolve_in(&self.models_dir)
    }

    /// Picks the best *installed* preprocessing model for `Auto` mode based on
    /// image resolution, JPEG blockiness, and flat-art vs photo heuristics.
    pub fn pick_auto_model(&self, rgba: &[u8], width: u32, height: u32) -> Option<ModelKind> {
        let preferred = recommend_model_order(rgba, width, height)?;
        preferred
            .into_iter()
            .find(|&kind| self.model_path(kind).is_file())
    }

    /// Computes a smart, image-aware preprocessing & tracing plan using only installed models.
    pub fn plan_smart(&self, rgba: &[u8], width: u32, height: u32) -> SmartPlan {
        plan_smart_pipeline(self, rgba, width, height)
    }

    /// Separates RGBA8 artwork into clean `flat_rgba` + `ink_rgba` layers via `InkFlat` / `Restore1x`.
    pub fn separate_ink_flat(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        plan: SmartPlan,
    ) -> Result<SeparatedLayers, EnhanceError> {
        separate_ink_flat_hybrid(self, rgba, width, height, plan)
    }

    /// Extracts black-ink-on-white line art via `LineArtContour` or `LineArtSketch`.
    pub fn extract_lineart(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        kind: ModelKind,
    ) -> Result<EnhancedImage, EnhanceError> {
        let res = extract_lineart_rgba(self, rgba, width, height, kind);
        res
    }

    /// Runs 1× de-grain / paper-texture restoration (`ModelKind::DeGrain`).
    pub fn degrain_rgba(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
    ) -> Result<EnhancedImage, EnhanceError> {
        run_degrain_rgba(self, rgba, width, height)
    }

    /// Runs tiled 2-head `DeHalftone` (`clean_rgba` + `halftone_mask`).
    pub fn dehalftone_rgba(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
    ) -> Result<DeHalftoneResult, EnhanceError> {
        run_dehalftone_rgba(self, rgba, width, height)
    }

    /// Runs tiled 6-class `RegionSeg` (`BgPaper`, `FlatFill`, `InkOutline`, `Halftone`, `Hatching`, `DetailText`).
    pub fn segment_regions_rgba(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
    ) -> Result<RegionSegResult, EnhanceError> {
        run_region_seg_rgba(self, rgba, width, height)
    }

    /// Runs automatic grid-prompted `ObjectSeg` (`EdgeSAM` / `SAM 2.1 Tiny`) for semantic SVG grouping.
    pub fn segment_objects_rgba(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        grid_side: usize,
    ) -> Result<ObjectSegResult, EnhanceError> {
        run_object_seg_rgba(self, rgba, width, height, grid_side)
    }

    /// Explicitly drops a cached ONNX session for `kind` to reclaim RAM immediately.
    pub fn release_model(&self, kind: ModelKind) {
        let path = self.model_path(kind);
        release_session(&path);
    }

    /// Releases all heavy cached ONNX sessions (> 40 MB on disk) so peak RAM stays well below ~12 GB.
    pub fn release_heavy_sessions(&self) {
        release_heavy_cached_sessions(40 * 1024 * 1024);
    }

    /// Releases all cached ONNX sessions.
    pub fn clear_sessions(&self) {
        clear_session_cache();
    }

    /// Runs super-resolution / restoration enhancement for a built-in `ModelKind`.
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
        let snap_extremes = matches!(kind, ModelKind::RestoreLogo);
        let tile_override = if kind == ModelKind::Upscale4xExternal {
            Some((256u32, 16u32))
        } else {
            None
        };
        let res = self.enhance_rgba_from_path_with_tile(
            rgba,
            width,
            height,
            &model_path,
            snap_extremes,
            tile_override,
        );
        if kind.is_heavy() {
            release_session(&model_path);
        }
        res
    }

    /// Runs any local image-to-image ONNX model (1×, 2×, 3×, or 4×; FP16 or FP32).
    pub fn enhance_rgba_from_path(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        model_path: &Path,
        snap_extremes: bool,
    ) -> Result<EnhancedImage, EnhanceError> {
        self.enhance_rgba_from_path_with_tile(rgba, width, height, model_path, snap_extremes, None)
    }

    /// Runs a local image-to-image ONNX model with optional explicit `(tile_size, overlap)` override.
    pub fn enhance_rgba_from_path_with_tile(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        model_path: &Path,
        snap_extremes: bool,
        tile_override: Option<(u32, u32)>,
    ) -> Result<EnhancedImage, EnhanceError> {
        if !model_path.is_file() {
            return Err(EnhanceError::ModelMissing(model_path.to_path_buf()));
        }
        #[cfg(feature = "onnx")]
        {
            return run_onnx_sr(
                rgba,
                width,
                height,
                model_path,
                &self.models_dir,
                snap_extremes,
                tile_override,
            );
        }
        #[cfg(not(feature = "onnx"))]
        {
            let _ = (rgba, width, height, snap_extremes, tile_override);
            Err(EnhanceError::RuntimeUnavailable(
                "Fitur AI (ONNX) belum diaktifkan pada build ini. Aktifkan feature `onnx` pada crate `enhance`.",
            ))
        }
    }

    /// Predicts foreground alpha mask via BiRefNet_lite / ISNet / MODNet / u2netp
    /// and merges it into `rgba` with edge color decontamination.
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
            return run_onnx_bg(rgba, width, height, &model_path, &self.models_dir);
        }
        #[cfg(not(feature = "onnx"))]
        {
            let _ = (rgba, width, height);
            Err(EnhanceError::RuntimeUnavailable(
                "Fitur hapus latar AI belum diaktifkan pada build ini. Aktifkan feature `onnx` pada crate `enhance`.",
            ))
        }
    }
}

/// Splits RGBA8 into RGB8 + A8 (raw channels).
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

/// Composites RGBA8 over pure white `(255, 255, 255)` into RGB8 and preserves original A8.
///
/// RGB-only restoration and super-resolution networks (such as Logolabs `restorer.onnx`
/// and SPAN) are trained on opaque images. Compositing over white prevents transparent
/// `(0, 0, 0, 0)` margins from bleeding dark halos into foreground edges.
pub fn composite_rgba_over_white(rgba: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let n = rgba.len() / 4;
    let mut rgb = Vec::with_capacity(n * 3);
    let mut alpha = Vec::with_capacity(n);
    for px in rgba.chunks_exact(4) {
        let a = px[3] as u16;
        let inv = 255 - a;
        let r = ((px[0] as u16 * a + 255 * inv + 127) / 255) as u8;
        let g = ((px[1] as u16 * a + 255 * inv + 127) / 255) as u8;
        let b = ((px[2] as u16 * a + 255 * inv + 127) / 255) as u8;
        rgb.push(r);
        rgb.push(g);
        rgb.push(b);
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

/// Pads an RGB8 tile up to the next multiple of `align` by replicating the last
/// column and last row (matching ConvNeXt U-Net / `restorer.onnx` inference requirements).
pub fn pad_rgb_replicate_mod(rgb: &[u8], w: u32, h: u32, align: u32) -> (Vec<u8>, u32, u32) {
    let align = align.max(1);
    let pw = w.div_ceil(align) * align;
    let ph = h.div_ceil(align) * align;
    if pw == w && ph == h {
        return (rgb.to_vec(), w, h);
    }
    let (wu, hu, pwu, phu) = (w as usize, h as usize, pw as usize, ph as usize);
    let mut out = vec![0u8; pwu * phu * 3];
    for y in 0..phu {
        let sy = y.min(hu - 1);
        let src_row = sy * wu * 3;
        let dst_row = y * pwu * 3;
        out[dst_row..dst_row + wu * 3].copy_from_slice(&rgb[src_row..src_row + wu * 3]);
        if pwu > wu {
            let last = &rgb[src_row + (wu - 1) * 3..src_row + wu * 3];
            for x in wu..pwu {
                let d = dst_row + x * 3;
                out[d..d + 3].copy_from_slice(last);
            }
        }
    }
    (out, pw, ph)
}

/// Crops an RGB8 buffer from `(src_w, _)` down to top-left `(out_w, out_h)`.
pub fn crop_rgb(rgb: &[u8], src_w: u32, out_w: u32, out_h: u32) -> Vec<u8> {
    if src_w == out_w && rgb.len() == (out_w as usize) * (out_h as usize) * 3 {
        return rgb.to_vec();
    }
    let (sw, ow, oh) = (src_w as usize, out_w as usize, out_h as usize);
    let mut out = Vec::with_capacity(ow * oh * 3);
    for y in 0..oh {
        let start = y * sw * 3;
        out.extend_from_slice(&rgb[start..start + ow * 3]);
    }
    out
}

/// Snaps near-white (`>= 249`) and near-black (`<= 6`) RGB8 pixels to exact
/// `#ffffff` / `#000000`, matching Logolabs `restorer.onnx` post-processing so flat
/// backgrounds stay crisp for tracing.
pub fn snap_extremes_rgb(rgb: &mut [u8]) {
    for px in rgb.chunks_exact_mut(3) {
        if px[0] >= 249 && px[1] >= 249 && px[2] >= 249 {
            px[0] = 255;
            px[1] = 255;
            px[2] = 255;
        } else if px[0] <= 6 && px[1] <= 6 && px[2] <= 6 {
            px[0] = 0;
            px[1] = 0;
            px[2] = 0;
        }
    }
}

/// Lightweight color decontamination for soft alpha boundaries: replaces semi-transparent
/// edge pixel RGB values with the average RGB of nearby opaque foreground neighbors so
/// colored photo backgrounds do not bleed into traced vector outlines.
pub fn decontaminate_edges_rgba(rgba: &mut [u8], w: u32, h: u32) {
    let (wu, hu) = (w as usize, h as usize);
    if wu < 3 || hu < 3 || rgba.len() != wu * hu * 4 {
        return;
    }
    let src = rgba.to_vec();
    for y in 0..hu {
        for x in 0..wu {
            let idx = (y * wu + x) * 4;
            let a = src[idx + 3];
            if a == 0 || a >= 235 {
                continue;
            }
            let (mut sr, mut sg, mut sb, mut sw) = (0u64, 0u64, 0u64, 0u64);
            let y0 = y.saturating_sub(2);
            let y1 = (y + 2).min(hu - 1);
            let x0 = x.saturating_sub(2);
            let x1 = (x + 2).min(wu - 1);
            for yy in y0..=y1 {
                for xx in x0..=x1 {
                    let q = (yy * wu + xx) * 4;
                    let qa = src[q + 3];
                    if qa >= 235 {
                        let wq = qa as u64;
                        sr += src[q] as u64 * wq;
                        sg += src[q + 1] as u64 * wq;
                        sb += src[q + 2] as u64 * wq;
                        sw += wq;
                    }
                }
            }
            if sw > 0 {
                let blend = (235 - a) as u64;
                let keep = a as u64;
                let denom = blend + keep;
                let fr = sr / sw;
                let fg = sg / sw;
                let fb = sb / sw;
                rgba[idx] = ((src[idx] as u64 * keep + fr * blend) / denom) as u8;
                rgba[idx + 1] = ((src[idx + 1] as u64 * keep + fg * blend) / denom) as u8;
                rgba[idx + 2] = ((src[idx + 2] as u64 * keep + fb * blend) / denom) as u8;
            }
        }
    }
}

#[cfg(feature = "onnx")]
struct CachedSession {
    session: ort::session::Session,
    backend: &'static str,
    input_fp16: bool,
    sr_scale: Option<u32>,
    file_bytes: u64,
}

#[cfg(feature = "onnx")]
fn find_ort_dylib(models_dir: &Path) -> Option<PathBuf> {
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
fn ort_env(models_dir: &Path) -> Result<&'static ort::environment::Environment, EnhanceError> {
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
fn inspect_input_fp16(session: &ort::session::Session) -> bool {
    use ort::value::{TensorElementType, ValueType};
    session.inputs().first().is_some_and(|inp| {
        matches!(
            inp.dtype(),
            ValueType::Tensor {
                ty: TensorElementType::Float16,
                ..
            }
        )
    })
}

#[cfg(feature = "onnx")]
fn build_session(model_path: &Path, models_dir: &Path) -> Result<CachedSession, EnhanceError> {
    use ort::{ep, session::Session};

    let file_bytes = std::fs::metadata(model_path).map(|m| m.len()).unwrap_or(0);
    let env = ort_env(models_dir)?;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8))
        .unwrap_or(4);
    if let Ok(builder) = Session::builder(env) {
        if let Ok(builder) = builder.with_intra_threads(threads) {
            if let Ok(mut dml) =
                builder.with_execution_providers([ep::DirectML::default().build().error_on_failure()])
            {
                if let Ok(session) = dml.commit_from_file(model_path) {
                    let input_fp16 = inspect_input_fp16(&session);
                    return Ok(CachedSession {
                        session,
                        backend: "onnx-directml",
                        input_fp16,
                        sr_scale: None,
                        file_bytes,
                    });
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
    let input_fp16 = inspect_input_fp16(&session);
    Ok(CachedSession {
        session,
        backend: "onnx-cpu",
        input_fp16,
        sr_scale: None,
        file_bytes,
    })
}

#[cfg(feature = "onnx")]
fn session_cache() -> &'static std::sync::Mutex<std::collections::HashMap<PathBuf, CachedSession>> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static SESSIONS: OnceLock<Mutex<HashMap<PathBuf, CachedSession>>> = OnceLock::new();
    SESSIONS.get_or_init(|| Mutex::new(HashMap::new()))
}

#[cfg(feature = "onnx")]
pub(crate) fn release_session(model_path: &Path) {
    if let Ok(mut guard) = session_cache().lock() {
        guard.remove(model_path);
    }
}

#[cfg(not(feature = "onnx"))]
pub(crate) fn release_session(_model_path: &Path) {}

#[cfg(feature = "onnx")]
pub(crate) fn release_heavy_cached_sessions(min_file_bytes: u64) {
    if let Ok(mut guard) = session_cache().lock() {
        guard.retain(|_, s| s.file_bytes < min_file_bytes);
    }
}

#[cfg(not(feature = "onnx"))]
pub(crate) fn release_heavy_cached_sessions(_min_file_bytes: u64) {}

#[cfg(feature = "onnx")]
pub(crate) fn clear_session_cache() {
    if let Ok(mut guard) = session_cache().lock() {
        guard.clear();
    }
}

#[cfg(not(feature = "onnx"))]
pub(crate) fn clear_session_cache() {}

#[cfg(feature = "onnx")]
pub(crate) fn with_session<T>(
    model_path: &Path,
    models_dir: &Path,
    f: impl FnOnce(&mut CachedSession) -> Result<T, EnhanceError>,
) -> Result<T, EnhanceError> {
    const HEAVY_BYTES: u64 = 40 * 1024 * 1024;
    let incoming_bytes = std::fs::metadata(model_path).map(|m| m.len()).unwrap_or(0);
    let mut guard = session_cache()
        .lock()
        .map_err(|_| EnhanceError::Inference("Session cache terkunci.".into()))?;
    if !guard.contains_key(model_path) {
        // Evict other heavy sessions before loading another heavy model so RAM never stacks.
        if incoming_bytes >= HEAVY_BYTES {
            guard.retain(|p, s| p == model_path || s.file_bytes < HEAVY_BYTES);
        }
        let built = build_session(model_path, models_dir)?;
        guard.insert(model_path.to_path_buf(), built);
    }
    let entry = guard.get_mut(model_path).expect("inserted above");
    f(entry)
}

#[cfg(feature = "onnx")]
pub(crate) fn run_chw_tensor(
    entry: &mut CachedSession,
    h: usize,
    w: usize,
    chw_f32: Vec<f32>,
) -> Result<(usize, usize, Vec<f32>), String> {
    use ort::value::{Tensor, TensorElementType};

    let outputs = if entry.input_fp16 {
        let chw_f16: Vec<half::f16> = chw_f32.into_iter().map(half::f16::from_f32).collect();
        let input = Tensor::from_array(([1usize, 3, h, w], chw_f16))
            .map_err(|e| e.to_string())?;
        entry
            .session
            .run(ort::inputs![input])
            .map_err(|e| e.to_string())?
    } else {
        let input = Tensor::from_array(([1usize, 3, h, w], chw_f32))
            .map_err(|e| e.to_string())?;
        entry
            .session
            .run(ort::inputs![input])
            .map_err(|e| e.to_string())?
    };

    let out_val = &outputs[0];
    let is_out_f16 = matches!(
        out_val.dtype(),
        ort::value::ValueType::Tensor {
            ty: TensorElementType::Float16,
            ..
        }
    );
    if is_out_f16 {
        let (shape, data) = out_val
            .try_extract_tensor::<half::f16>()
            .map_err(|e| e.to_string())?;
        let (oh, ow) = (shape[2] as usize, shape[3] as usize);
        let vals: Vec<f32> = data.iter().map(|v| v.to_f32()).collect();
        Ok((oh, ow, vals))
    } else {
        let (shape, data) = out_val
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        let (oh, ow) = (shape[2] as usize, shape[3] as usize);
        Ok((oh, ow, data.to_vec()))
    }
}

#[cfg(feature = "onnx")]
fn detect_sr_scale(entry: &mut CachedSession, model_path: &Path) -> Result<u32, EnhanceError> {
    if let Some(s) = entry.sr_scale {
        return Ok(s);
    }
    let lower = model_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    // Known 1× restoration/de-grain architectures (especially Swin/SCUNet whose window stages
    // reject tiny 16×16 probe tensors).
    if lower.contains("scunet") || lower.contains("nafnet") || lower.contains("swinir_denoise") {
        entry.sr_scale = Some(1);
        return Ok(1);
    }
    // Check static output/input dimensions first; otherwise run a tiny 16×16 probe.
    let probe = 16usize;
    let zeros = vec![0.5f32; 3 * probe * probe];
    let (oh, ow, _) = run_chw_tensor(entry, probe, probe, zeros).map_err(|e| {
        EnhanceError::Inference(format!(
            "Gagal mendeteksi skala model {}: {e}",
            model_path.display()
        ))
    })?;
    let sx = (ow / probe).max(1) as u32;
    let sy = (oh / probe).max(1) as u32;
    if sx != sy || !(1..=8).contains(&sx) {
        return Err(EnhanceError::Inference(format!(
            "Skala output model tidak didukung ({ow}×{oh} dari {probe}×{probe})."
        )));
    }
    entry.sr_scale = Some(sx);
    Ok(sx)
}

#[cfg(feature = "onnx")]
fn run_onnx_sr(
    rgba: &[u8],
    width: u32,
    height: u32,
    model_path: &Path,
    models_dir: &Path,
    snap_extremes: bool,
    tile_override: Option<(u32, u32)>,
) -> Result<EnhancedImage, EnhanceError> {
    let has_alpha = rgba.chunks_exact(4).any(|px| px[3] < 255);
    let (rgb, alpha) = if has_alpha {
        // Color-bleed opaque RGB outward into transparent pixels BEFORE upscale
        // so convolution kernels never pull white/dark background fringes inward.
        let mut bled = rgba.to_vec();
        bleed_transparent_rgb_rgba(&mut bled, width, height, 16, 12);
        split_rgba(&bled)
    } else {
        composite_rgba_over_white(rgba)
    };
    let model_name = model_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("custom.onnx")
        .to_string();

    let (mut out_rgb, out_w, out_h, backend, scale) = with_session(model_path, models_dir, |entry| {
        let scale = detect_sr_scale(entry, model_path)?;
        let (tile_size, overlap) = tile_override.unwrap_or(match scale {
            1 => (512u32, 32u32),
            2 => (256u32, 24u32),
            _ => (256u32, 16u32),
        });
        let cfg = TileConfig {
            tile_size: tile_size.clamp(64, 512),
            overlap: overlap.clamp(8, 64),
            scale,
        };
        let backend = entry.backend;

        let lower_name = model_name.to_ascii_lowercase();
        let pad_mod = if lower_name.contains("scunet") || lower_name.contains("swin") {
            64u32
        } else {
            16u32
        };

        let (out_rgb, out_w, out_h) = process_tiled_rgb(&rgb, width, height, cfg, |tile, tw, th| {
            let (padded, pw, ph) = pad_rgb_replicate_mod(tile, tw, th, pad_mod);
            let (pwu, phu) = (pw as usize, ph as usize);
            let plane = pwu * phu;
            let mut chw = vec![0.0f32; 3 * plane];
            for idx in 0..plane {
                let s = idx * 3;
                chw[idx] = padded[s] as f32 / 255.0;
                chw[plane + idx] = padded[s + 1] as f32 / 255.0;
                chw[2 * plane + idx] = padded[s + 2] as f32 / 255.0;
            }
            let (oh, ow, data) = run_chw_tensor(entry, phu, pwu, chw)?;
            let out_plane = oh * ow;
            if data.len() < out_plane * 3 {
                return Err("Output tensor model tidak memiliki 3 kanal RGB.".to_string());
            }
            let mut padded_out = vec![0u8; out_plane * 3];
            for i in 0..out_plane {
                padded_out[i * 3] = (data[i].clamp(0.0, 1.0) * 255.0).round() as u8;
                padded_out[i * 3 + 1] =
                    (data[out_plane + i].clamp(0.0, 1.0) * 255.0).round() as u8;
                padded_out[i * 3 + 2] =
                    (data[2 * out_plane + i].clamp(0.0, 1.0) * 255.0).round() as u8;
            }
            Ok(crop_rgb(&padded_out, ow as u32, tw * scale, th * scale))
        })
        .map_err(EnhanceError::Inference)?;
        Ok((out_rgb, out_w, out_h, backend, scale))
    })?;

    if snap_extremes {
        snap_extremes_rgb(&mut out_rgb);
    }

    let out_alpha = if has_alpha {
        if out_w == width && out_h == height {
            Some(alpha)
        } else {
            let a_img = image::GrayImage::from_raw(width, height, alpha)
                .ok_or_else(|| EnhanceError::Inference("Alpha mask tidak valid.".into()))?;
            Some(
                image::imageops::resize(&a_img, out_w, out_h, image::imageops::FilterType::Triangle)
                    .into_raw(),
            )
        }
    } else {
        None
    };

    let mut out_rgba = join_rgba(&out_rgb, out_alpha.as_deref());
    if has_alpha && scale >= 2 {
        // Harden only the upscaled alpha channel after supersampling to remove semi-transparent blur.
        harden_alpha_channel_rgba(
            &mut out_rgba,
            out_w,
            out_h,
            SmoothKind::Gaussian(1.2),
            ThresholdMethod::Otsu,
        );
    }

    Ok(EnhancedImage {
        rgba: out_rgba,
        width: out_w,
        height: out_h,
        backend,
        scale,
        model_name,
    })
}

#[cfg(feature = "onnx")]
fn detect_bg_input_size(session: &ort::session::Session, model_path: &Path) -> (usize, usize) {
    use ort::value::ValueType;
    if let Some(inp) = session.inputs().first() {
        if let ValueType::Tensor { shape, .. } = inp.dtype() {
            if shape.len() >= 4 && shape[2] > 0 && shape[3] > 0 {
                return (shape[2] as usize, shape[3] as usize);
            }
        }
    }
    let lower = model_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if lower.contains("birefnet") || lower.contains("isnet") || lower.contains("rmbg") {
        (1024, 1024)
    } else if lower.contains("modnet") {
        (512, 512)
    } else {
        (320, 320)
    }
}

#[cfg(feature = "onnx")]
fn run_onnx_bg(
    rgba: &[u8],
    width: u32,
    height: u32,
    model_path: &Path,
    models_dir: &Path,
) -> Result<EnhancedImage, EnhanceError> {
    let model_name = model_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("remove_bg.onnx")
        .to_string();

    let (mask_small, mh, mw, backend) = with_session(model_path, models_dir, |entry| {
        let (in_h, in_w) = detect_bg_input_size(&entry.session, model_path);
        let img = image::RgbaImage::from_raw(width, height, rgba.to_vec())
            .ok_or_else(|| EnhanceError::Inference("Data RGBA tidak valid.".into()))?;
        let small = image::imageops::resize(
            &img,
            in_w as u32,
            in_h as u32,
            image::imageops::FilterType::Triangle,
        );

        let plane = in_w * in_h;
        let mut chw = vec![0.0f32; 3 * plane];
        let lower = model_name.to_ascii_lowercase();
        let (mean, std) = if lower.contains("isnet") || lower.contains("modnet") || lower.contains("rmbg") {
            ([0.5f32, 0.5, 0.5], [1.0f32, 1.0, 1.0])
        } else {
            ([0.485f32, 0.456, 0.406], [0.229f32, 0.224, 0.225])
        };
        for (i, px) in small.pixels().enumerate() {
            chw[i] = (px[0] as f32 / 255.0 - mean[0]) / std[0];
            chw[plane + i] = (px[1] as f32 / 255.0 - mean[1]) / std[1];
            chw[2 * plane + i] = (px[2] as f32 / 255.0 - mean[2]) / std[2];
        }

        let (oh, ow, raw) = run_chw_tensor(entry, in_h, in_w, chw)
            .map_err(EnhanceError::Inference)?;
        let out_plane = oh * ow;
        let slice = &raw[..out_plane.min(raw.len())];

        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &v in slice {
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        // BiRefNet outputs raw logits (e.g. -10..+10); apply sigmoid when outside [0, 1].
        let is_logits = lo < -0.15 || hi > 1.15;
        let mask_small: Vec<u8> = if is_logits {
            slice
                .iter()
                .map(|&v| {
                    let s = 1.0 / (1.0 + (-v.clamp(-20.0, 20.0)).exp());
                    (s.clamp(0.0, 1.0) * 255.0).round() as u8
                })
                .collect()
        } else {
            let span = (hi - lo).max(1e-6);
            slice
                .iter()
                .map(|&v| (((v - lo) / span).clamp(0.0, 1.0) * 255.0).round() as u8)
                .collect()
        };
        Ok((mask_small, oh as u32, ow as u32, entry.backend))
    })?;

    let mask_img = image::GrayImage::from_raw(mw, mh, mask_small)
        .ok_or_else(|| EnhanceError::Inference("Mask output tidak valid.".into()))?;
    let mask = image::imageops::resize(&mask_img, width, height, image::imageops::FilterType::Triangle);

    let mut out = rgba.to_vec();
    for (i, px) in out.chunks_exact_mut(4).enumerate() {
        px[3] = ((px[3] as u16 * mask.as_raw()[i] as u16) / 255) as u8;
    }
    decontaminate_edges_rgba(&mut out, width, height);

    Ok(EnhancedImage {
        rgba: out,
        width,
        height,
        backend,
        scale: 1,
        model_name,
    })
}

/// Fast local heuristic (<1ms) returning the primary recommended model for an image,
/// or `None` for crisp large images that trace best directly.
pub fn recommend_model(rgba: &[u8], width: u32, height: u32) -> Option<ModelKind> {
    recommend_model_order(rgba, width, height).map(|order| order[0])
}

/// Priority-ordered model recommendations for `Auto` mode so callers can pick the
/// best installed model without silently skipping AI when one slot is absent.
pub fn recommend_model_order(rgba: &[u8], width: u32, height: u32) -> Option<[ModelKind; 3]> {
    let (w, h) = (width as usize, height as usize);
    if w < 16 || h < 16 || rgba.len() != w * h * 4 {
        return None;
    }
    let low_res = w.max(h) <= 480 || w.min(h) <= 320;
    let blocky = !low_res && jpeg_blockiness(rgba, w, h);
    let soft = !low_res && !blocky && w.max(h) <= 1024 && has_soft_edges(rgba, w, h);
    if !low_res && !blocky && !soft {
        return None;
    }
    let flat = looks_flat_or_mono(rgba, w, h);
    Some(if flat && low_res {
        // Small logos/icons gain the most from 2× SPAN crisp edge sharpening first.
        [ModelKind::SpanArt, ModelKind::RestoreLogo, ModelKind::SpanPhoto]
    } else if flat {
        // Medium/large damaged flat art: prefer lossless 1× Logolabs restorer first, then SPAN 2×.
        [ModelKind::RestoreLogo, ModelKind::SpanArt, ModelKind::SpanPhoto]
    } else {
        // Photos & continuous illustrations: SPAN 2× de-JPEG / universal cleanup first.
        [ModelKind::SpanPhoto, ModelKind::SpanArt, ModelKind::RestoreLogo]
    })
}

fn luma_at(rgba: &[u8], w: usize, x: usize, y: usize) -> f32 {
    let i = (y * w + x) * 4;
    0.299 * rgba[i] as f32 + 0.587 * rgba[i + 1] as f32 + 0.114 * rgba[i + 2] as f32
}

fn jpeg_blockiness(rgba: &[u8], w: usize, h: usize) -> bool {
    let step = if w.max(h) > 1024 { 2usize } else { 1usize };
    let (mut b_sum, mut b_cnt, mut b_edges) = (0.0f64, 0u64, 0u64);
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
                if dh > 1.5 {
                    b_edges += 1;
                }
            } else {
                i_sum += dh;
                i_cnt += 1;
            }
            let dv = (c - luma_at(rgba, w, x, y - 1)).abs() as f64;
            if on_y {
                b_sum += dv;
                b_cnt += 1;
                if dv > 1.5 {
                    b_edges += 1;
                }
            } else {
                i_sum += dv;
                i_cnt += 1;
            }
        }
    }
    if b_cnt == 0 || i_cnt == 0 || b_edges * 20 < b_cnt {
        return false;
    }
    let b_avg = b_sum / b_cnt as f64;
    let i_avg = i_sum / i_cnt as f64;
    b_avg > 2.5 && b_avg > i_avg * 1.35
}

/// Detects blurred/soft-focus images where strong edges exist (2-px gradient)
/// yet crisp 1-px Laplacian energy is disproportionately low.
fn has_soft_edges(rgba: &[u8], w: usize, h: usize) -> bool {
    if w < 32 || h < 32 {
        return false;
    }
    let step = (w.max(h) / 160).max(1);
    let (mut edge_cnt, mut soft_cnt) = (0u64, 0u64);
    for y in (2..h - 2).step_by(step) {
        for x in (2..w - 2).step_by(step) {
            let c = luma_at(rgba, w, x, y);
            let wide_dx = (luma_at(rgba, w, x + 2, y) - luma_at(rgba, w, x - 2, y)).abs();
            let wide_dy = (luma_at(rgba, w, x, y + 2) - luma_at(rgba, w, x, y - 2)).abs();
            let wide = wide_dx.max(wide_dy);
            if wide < 28.0 {
                continue;
            }
            edge_cnt += 1;
            let sharp_dx = (luma_at(rgba, w, x + 1, y) - c).abs().max((c - luma_at(rgba, w, x - 1, y)).abs());
            let sharp_dy = (luma_at(rgba, w, x, y + 1) - c).abs().max((c - luma_at(rgba, w, x, y - 1)).abs());
            let sharp = sharp_dx.max(sharp_dy);
            // A blurred edge spreads the jump across 4px, so 1px step is < 38% of the 4px jump.
            if sharp < wide * 0.38 {
                soft_cnt += 1;
            }
        }
    }
    edge_cnt >= 24 && soft_cnt * 100 >= edge_cnt * 55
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
        assert_eq!(statuses.len(), ModelKind::ALL.len());
        assert!(statuses.iter().all(|s| !s.available));
        let err = enhancer.enhance_rgba(&[0; 16], 2, 2, ModelKind::SpanArt).unwrap_err();
        assert!(matches!(err, EnhanceError::ModelMissing(_)));
    }

    #[test]
    fn split_and_join_rgba_roundtrip() {
        let rgba = vec![10, 20, 30, 255, 40, 50, 60, 128];
        let (rgb, a) = split_rgba(&rgba);
        assert_eq!(join_rgba(&rgb, Some(&a)), rgba);
    }

    #[test]
    fn composite_over_white_eliminates_black_transparent_fringes() {
        let rgba = vec![
            0, 0, 0, 0,       // fully transparent black -> white (255,255,255)
            0, 0, 0, 255,     // opaque black -> stays black
            0, 100, 200, 128, // ~50% alpha -> blended toward white
        ];
        let (rgb, alpha) = composite_rgba_over_white(&rgba);
        assert_eq!(&rgb[0..3], &[255, 255, 255]);
        assert_eq!(&rgb[3..6], &[0, 0, 0]);
        assert!(rgb[6] >= 120 && rgb[7] >= 170 && rgb[8] >= 220);
        assert_eq!(alpha, vec![0, 255, 128]);
    }

    #[test]
    fn pad_mod16_replicate_and_crop_roundtrip() {
        let (w, h) = (19u32, 13u32);
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                rgb.push((x * 10) as u8);
                rgb.push((y * 15) as u8);
                rgb.push(((x + y) * 5) as u8);
            }
        }
        let (padded, pw, ph) = pad_rgb_replicate_mod(&rgb, w, h, 16);
        assert_eq!((pw, ph), (32, 16));
        // Replicated right edge matches last original pixel of row 0.
        let orig_end = ((w - 1) * 3) as usize;
        let pad_end = ((pw - 1) * 3) as usize;
        assert_eq!(&padded[pad_end..pad_end + 3], &rgb[orig_end..orig_end + 3]);
        // Cropping back recovers exact original pixels.
        assert_eq!(crop_rgb(&padded, pw, w, h), rgb);
    }

    #[test]
    fn snap_extremes_cleans_restorer_residue() {
        let mut rgb = vec![252, 250, 254, 4, 2, 6, 120, 125, 130];
        snap_extremes_rgb(&mut rgb);
        assert_eq!(rgb, vec![255, 255, 255, 0, 0, 0, 120, 125, 130]);
    }

    #[test]
    fn recommend_model_detects_low_res_and_blocky() {
        // Small opaque B&W image -> SpanArt (2×) first
        let mut small = vec![0u8; 184 * 184 * 4];
        for px in small.chunks_exact_mut(4) {
            px[3] = 255;
        }
        assert_eq!(recommend_model(&small, 184, 184), Some(ModelKind::SpanArt));

        // Large clean flat image -> None (skip AI)
        let large_clean = vec![240u8; 736 * 735 * 4];
        assert_eq!(recommend_model(&large_clean, 736, 735), None);

        // Large colorful 8x8 blocky image -> SpanPhoto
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
        assert_eq!(recommend_model(&blocky, w as u32, h as u32), Some(ModelKind::SpanPhoto));
    }
}
