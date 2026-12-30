use crate::tracer_client::{ClipenBrainProvider, ClipenProviderStatus, TraceOutput};
use gpui_kit::ImageFormat;
use gpui_kit::RenderImage;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum VectorEngine {
    /// Engine v1 (Legacy pixel tracer: core/trace + AI upscaler/restorer + OCR).
    ClassicTrace,
    /// Engine v2 (AI Geometry Compiler: Local CLI / VLM -> Clipen-Pipe -> clipen --strict).
    AiClipen,
}

impl VectorEngine {
    pub(super) fn label(self) -> &'static str {
        match self {
            VectorEngine::ClassicTrace => "Klasik (v1)",
            VectorEngine::AiClipen => "AI Clipen (v2)",
        }
    }
}

pub(super) struct ClipenEngineState {
    pub(super) provider: ClipenBrainProvider,
    pub(super) model: String,
    pub(super) providers: Vec<ClipenProviderStatus>,
    pub(super) endpoint_url: String,
    pub(super) isolate_foreground: bool,
    pub(super) inject_blueprint: bool,
    pub(super) autofit_geometry: bool,
    pub(super) enforce_gbnf: bool,
    pub(super) clipen_bin_ready: bool,
    pub(super) vlm_server_ready: bool,
    pub(super) last_dsl: Option<String>,
    pub(super) last_lint: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ViewMode {
    Vector,
    Original,
    Compare,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Backdrop {
    Checker,
    Light,
    Dark,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AiEnhanceMode {
    Auto,
    Off,
    SpanArt,
    SpanPhoto,
    RestoreLogo,
    Custom,
}

impl AiEnhanceMode {
    pub(super) fn label(self) -> &'static str {
        match self {
            AiEnhanceMode::Auto => "Auto",
            AiEnhanceMode::Off => "Mati",
            AiEnhanceMode::SpanArt => "SPAN Art",
            AiEnhanceMode::SpanPhoto => "SPAN Foto",
            AiEnhanceMode::RestoreLogo => "Logo 1×",
            AiEnhanceMode::Custom => "Kustom",
        }
    }
}

pub(super) struct AiCache {
    pub(super) source_seq: u64,
    pub(super) mode: AiEnhanceMode,
    pub(super) custom_model: Option<PathBuf>,
    pub(super) remove_bg: bool,
    pub(super) rgba: Vec<u8>,
    pub(super) ink_rgba: Option<Vec<u8>>,
    pub(super) ink_threshold: u8,
    pub(super) use_gradients: Option<bool>,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) info: Option<String>,
}

pub(super) struct AiEnhanceResult {
    pub(super) rgba: Vec<u8>,
    pub(super) ink_rgba: Option<Vec<u8>>,
    pub(super) ink_threshold: u8,
    pub(super) use_gradients: Option<bool>,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) info: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ToastKind {
    Ok,
    Error,
}

pub(super) struct ToastMsg {
    pub(super) id: u64,
    pub(super) text: String,
    pub(super) kind: ToastKind,
}

pub(super) struct LoadedSource {
    pub(super) name: String,
    pub(super) export_base: String,
    pub(super) file_size: u64,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) raw_bytes: Vec<u8>,
    pub(super) format: ImageFormat,
    pub(super) preview: Arc<RenderImage>,
    /// RGBA pixels kept for SVG sources (or pre-decoded raster sources).
    pub(super) svg_rgba: Option<(Vec<u8>, u32, u32)>,
}

pub(super) struct TraceResultState {
    pub(super) output: TraceOutput,
    pub(super) image: Arc<RenderImage>,
    pub(super) elapsed_ms: u64,
    pub(super) filename: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CanvasTool {
    None,
    Eyedropper,
    PaintWeld,
}

pub(super) struct EditableLayers {
    pub(super) flat_rgba: Vec<u8>,
    pub(super) ink_rgba: Option<Vec<u8>>,
    pub(super) ink_threshold: u8,
    pub(super) use_gradients: Option<bool>,
    pub(super) width: u32,
    pub(super) height: u32,
}

#[derive(Clone, Copy)]
pub(super) enum SliderField {
    Colors,
    Threshold,
    Detail,
    Smoothing,
    Rapikan,
    Tol,
}

