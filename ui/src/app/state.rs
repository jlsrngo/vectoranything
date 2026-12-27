use crate::tracer_client::TraceOutput;
use gpui_kit::ImageFormat;
use gpui_kit::RenderImage;
use std::path::PathBuf;
use std::sync::Arc;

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
    Tol,
}

