use crate::samples::SampleKind;
use crate::theme;
use crate::tracer_client::{
    ColorMerge, Preset, TraceOutput, TraceSettings, TracerClient, UiMode, format_hex,
    paint_and_weld_at, parse_hex, pick_color_at, target_dimensions,
};
use gpui_kit::assets::IconName as AssetIcon;
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::slider::{Slider, SliderEvent, SliderState, SliderValue};
use gpui_kit::component::spinner::Spinner;
use gpui_kit::component::switch::Switch;
use gpui_kit::component::{Icon, IconName, Sizable as _, Size};
use gpui_kit::{
    App, AppContext as _, ClipboardEntry, ClipboardItem, Context, ElementId, Entity,
    ExternalPaths, FocusHandle, Focusable, Image, ImageFormat, InteractiveElement as _,
    IntoElement, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, ObjectFit,
    ParentElement as _, PathPromptOptions, Render, RenderImage, SharedString,
    StatefulInteractiveElement as _, Styled as _, StyledImage as _, Subscription, SvgRenderer,
    Window, WindowControlArea, actions, div, img, prelude::FluentBuilder as _, px, rgba,
};
use image::imageops::FilterType;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

actions!(vectoranything, [PasteImage, SaveSvg, CopySvg]);

const SIDEBAR_WIDTH: f32 = 344.0;
const TITLEBAR_HEIGHT: f32 = 34.0;
const TOPBAR_HEIGHT: f32 = 64.0;
const TOOLBAR_HEIGHT: f32 = 56.0;
const RESULTBAR_HEIGHT: f32 = 78.0;
const STAGE_PADDING: f32 = 28.0;
const MAX_FILE_BYTES: u64 = 25 * 1024 * 1024;
const ZOOM_STEPS: &[f32] = &[0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ViewMode {
    Vector,
    Original,
    Compare,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Backdrop {
    Checker,
    Light,
    Dark,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AiEnhanceMode {
    Auto,
    Off,
    SpanArt,
    SpanPhoto,
    RestoreLogo,
    Custom,
}

impl AiEnhanceMode {
    fn label(self) -> &'static str {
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

struct AiCache {
    source_seq: u64,
    mode: AiEnhanceMode,
    custom_model: Option<PathBuf>,
    remove_bg: bool,
    rgba: Vec<u8>,
    ink_rgba: Option<Vec<u8>>,
    ink_threshold: u8,
    use_gradients: Option<bool>,
    width: u32,
    height: u32,
    info: Option<String>,
}

struct AiEnhanceResult {
    rgba: Vec<u8>,
    ink_rgba: Option<Vec<u8>>,
    ink_threshold: u8,
    use_gradients: Option<bool>,
    width: u32,
    height: u32,
    info: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToastKind {
    Ok,
    Error,
}

struct ToastMsg {
    id: u64,
    text: String,
    kind: ToastKind,
}

struct LoadedSource {
    name: String,
    export_base: String,
    file_size: u64,
    width: u32,
    height: u32,
    raw_bytes: Vec<u8>,
    format: ImageFormat,
    preview: Arc<RenderImage>,
    /// RGBA pixels kept for SVG sources (or pre-decoded raster sources).
    svg_rgba: Option<(Vec<u8>, u32, u32)>,
}

struct TraceResultState {
    output: TraceOutput,
    image: Arc<RenderImage>,
    elapsed_ms: u64,
    filename: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CanvasTool {
    None,
    Eyedropper,
    PaintWeld,
}

struct EditableLayers {
    flat_rgba: Vec<u8>,
    ink_rgba: Option<Vec<u8>>,
    ink_threshold: u8,
    use_gradients: Option<bool>,
    width: u32,
    height: u32,
}

pub struct VectorAnythingApp {
    tracer: Arc<dyn TracerClient>,
    focus_handle: FocusHandle,
    source: Option<LoadedSource>,
    preset: Option<Preset>,
    settings: TraceSettings,
    ai_mode: AiEnhanceMode,
    ai_remove_bg: bool,
    ai_models_ready: usize,
    ai_models_total: usize,
    ai_custom_model: Option<PathBuf>,
    ai_last_info: Option<String>,
    view: ViewMode,
    backdrop: Backdrop,
    compare_pos: f32,
    compare_dragging: bool,
    zoom: f32,
    canvas_tool: CanvasTool,
    picked_color: Option<String>,
    editable_layers: Option<EditableLayers>,
    edit_undo_stack: Vec<Vec<u8>>,
    result: Option<TraceResultState>,
    tracing: bool,
    tracing_ai: bool,
    trace_error: Option<String>,
    trace_seq: u64,
    source_seq: u64,
    ai_cache: Option<AiCache>,
    copied_svg: bool,
    copy_seq: u64,
    sample_previews: Vec<(SampleKind, Arc<RenderImage>)>,
    toasts: Vec<ToastMsg>,
    toast_seq: u64,
    last_artboard_origin_x: f32,
    last_artboard_origin_y: f32,
    last_artboard_width: f32,
    last_artboard_height: f32,

    color_slider: Entity<SliderState>,
    threshold_slider: Entity<SliderState>,
    detail_slider: Entity<SliderState>,
    smooth_slider: Entity<SliderState>,
    tol_slider: Entity<SliderState>,
    _subscriptions: Vec<Subscription>,
}

impl Focusable for VectorAnythingApp {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl VectorAnythingApp {
    pub fn new(tracer: Arc<dyn TracerClient>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let initial = Preset::Ilustrasi.settings();
        let color_slider = cx.new(|_| {
            SliderState::new()
                .min(2.0)
                .max(64.0)
                .step(1.0)
                .default_value(initial.colors as f32)
        });
        let threshold_slider = cx.new(|_| {
            SliderState::new()
                .min(15.0)
                .max(85.0)
                .step(1.0)
                .default_value(initial.threshold as f32)
        });
        let detail_slider = cx.new(|_| {
            SliderState::new()
                .min(10.0)
                .max(100.0)
                .step(1.0)
                .default_value(initial.detail as f32)
        });
        let smooth_slider = cx.new(|_| {
            SliderState::new()
                .min(0.0)
                .max(100.0)
                .step(1.0)
                .default_value(initial.smoothing as f32)
        });
        let tol_slider = cx.new(|_| {
            SliderState::new()
                .min(0.0)
                .max(100.0)
                .step(1.0)
                .default_value(initial.tol as f32)
        });

        let mut subs = Vec::new();
        subs.push(bind_slider(&color_slider, window, cx, SliderField::Colors));
        subs.push(bind_slider(
            &threshold_slider,
            window,
            cx,
            SliderField::Threshold,
        ));
        subs.push(bind_slider(&detail_slider, window, cx, SliderField::Detail));
        subs.push(bind_slider(
            &smooth_slider,
            window,
            cx,
            SliderField::Smoothing,
        ));
        subs.push(bind_slider(&tol_slider, window, cx, SliderField::Tol));

        let renderer = cx.svg_renderer();
        let mut sample_previews = Vec::new();
        for &kind in SampleKind::ALL {
            let fmt = if kind.is_svg() {
                ImageFormat::Svg
            } else {
                ImageFormat::Jpeg
            };
            if let Ok(img_data) = Image::from_bytes(fmt, kind.bytes()).to_image_data(renderer.clone()) {
                sample_previews.push((kind, img_data));
            }
        }

        let focus_handle = cx.focus_handle();
        focus_handle.focus(window, cx);
        let (ai_models_ready, ai_models_total) = count_ai_models();
        let ai_custom_model = first_custom_ai_model();

        Self {
            tracer,
            focus_handle,
            source: None,
            preset: Some(Preset::Ilustrasi),
            settings: initial,
            ai_mode: AiEnhanceMode::Auto,
            ai_remove_bg: false,
            ai_models_ready,
            ai_models_total,
            ai_custom_model,
            ai_last_info: None,
            view: ViewMode::Vector,
            backdrop: Backdrop::Checker,
            compare_pos: 0.5,
            compare_dragging: false,
            zoom: 1.0,
            canvas_tool: CanvasTool::None,
            picked_color: None,
            editable_layers: None,
            edit_undo_stack: Vec::new(),
            result: None,
            tracing: false,
            tracing_ai: false,
            trace_error: None,
            trace_seq: 0,
            source_seq: 0,
            ai_cache: None,
            copied_svg: false,
            copy_seq: 0,
            sample_previews,
            toasts: Vec::new(),
            toast_seq: 0,
            last_artboard_origin_x: 0.0,
            last_artboard_origin_y: 0.0,
            last_artboard_width: 1.0,
            last_artboard_height: 1.0,
            color_slider,
            threshold_slider,
            detail_slider,
            smooth_slider,
            tol_slider,
            _subscriptions: subs,
        }
    }

    fn push_toast(&mut self, text: impl Into<String>, kind: ToastKind, ms: u64, cx: &mut Context<Self>) {
        self.toast_seq += 1;
        let id = self.toast_seq;
        self.toasts.push(ToastMsg {
            id,
            text: text.into(),
            kind,
        });
        while self.toasts.len() > 3 {
            self.toasts.remove(0);
        }
        cx.notify();
        cx.spawn(async move |this, cx| {
            cx.background_executor()
                .timer(Duration::from_millis(ms))
                .await;
            let _ = this.update(cx, |app, cx| {
                app.toasts.retain(|t| t.id != id);
                cx.notify();
            });
        })
        .detach();
    }

    fn sync_sliders(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let s = self.settings;
        self.color_slider.update(cx, |st, cx| {
            st.set_value(SliderValue::Single(s.colors as f32), window, cx);
        });
        self.threshold_slider.update(cx, |st, cx| {
            st.set_value(SliderValue::Single(s.threshold as f32), window, cx);
        });
        self.detail_slider.update(cx, |st, cx| {
            st.set_value(SliderValue::Single(s.detail as f32), window, cx);
        });
        self.smooth_slider.update(cx, |st, cx| {
            st.set_value(SliderValue::Single(s.smoothing as f32), window, cx);
        });
        self.tol_slider.update(cx, |st, cx| {
            st.set_value(SliderValue::Single(s.tol as f32), window, cx);
        });
    }

    fn select_preset(&mut self, preset: Preset, window: &mut Window, cx: &mut Context<Self>) {
        self.preset = Some(preset);
        self.settings = preset.settings();
        self.sync_sliders(window, cx);
        if self.source.is_some() {
            self.schedule_trace(0, cx);
        }
        cx.notify();
    }

    fn reset_preset(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let p = self.preset.unwrap_or(Preset::Ilustrasi);
        self.select_preset(p, window, cx);
    }

    fn set_mode(&mut self, mode: UiMode, cx: &mut Context<Self>) {
        if self.settings.mode == mode {
            return;
        }
        self.settings.mode = mode;
        self.preset = None;
        if self.source.is_some() {
            self.schedule_trace(20, cx);
        }
        cx.notify();
    }

    fn toggle_remove_bg(&mut self, checked: bool, cx: &mut Context<Self>) {
        self.settings.remove_bg = checked;
        self.preset = None;
        if self.source.is_some() {
            self.schedule_trace(30, cx);
        }
        cx.notify();
    }

    fn toggle_gradients(&mut self, checked: bool, cx: &mut Context<Self>) {
        self.settings.gradients = checked;
        self.preset = None;
        if self.source.is_some() {
            self.schedule_trace(30, cx);
        }
        cx.notify();
    }

    fn toggle_centerline(&mut self, checked: bool, cx: &mut Context<Self>) {
        self.settings.centerline = checked;
        self.preset = None;
        if self.source.is_some() {
            self.schedule_trace(30, cx);
        }
        cx.notify();
    }

    fn set_color_merge(&mut self, merge: ColorMerge, cx: &mut Context<Self>) {
        if self.settings.color_merge == merge {
            return;
        }
        self.settings.color_merge = merge;
        self.preset = None;
        if self.source.is_some() {
            self.schedule_trace(20, cx);
        }
        cx.notify();
    }

    fn set_ai_mode(&mut self, mode: AiEnhanceMode, cx: &mut Context<Self>) {
        if mode == AiEnhanceMode::Custom && self.ai_custom_model.is_none() {
            self.open_custom_model_dialog(cx);
            return;
        }
        if self.ai_mode == mode {
            return;
        }
        self.ai_mode = mode;
        if self.source.is_some() {
            self.schedule_trace(20, cx);
        }
        cx.notify();
    }

    fn open_custom_model_dialog(&mut self, cx: &mut Context<Self>) {
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Pilih file model ONNX kustom (.onnx)".into()),
        });
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = rx.await {
                if let Some(first) = paths.into_iter().next() {
                    let _ = this.update(cx, |app, cx| {
                        let is_onnx = first
                            .extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("onnx"));
                        if !is_onnx {
                            app.push_toast(
                                "Pilih file berformat .onnx (mis. SPAN 2× / Real-ESRGAN / custom).",
                                ToastKind::Error,
                                3800,
                                cx,
                            );
                            return;
                        }
                        let name = first
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("model.onnx")
                            .to_string();
                        app.ai_custom_model = Some(first);
                        app.ai_mode = AiEnhanceMode::Custom;
                        app.ai_cache = None;
                        app.push_toast(format!("Model kustom dimuat: {name}"), ToastKind::Ok, 2600, cx);
                        if app.source.is_some() {
                            app.schedule_trace(20, cx);
                        }
                        cx.notify();
                    });
                }
            }
        })
        .detach();
    }

    fn toggle_ai_remove_bg(&mut self, checked: bool, cx: &mut Context<Self>) {
        self.ai_remove_bg = checked;
        if self.source.is_some() {
            self.schedule_trace(20, cx);
        }
        cx.notify();
    }

    fn apply_slider(&mut self, field: SliderField, value: f32, release: bool, cx: &mut Context<Self>) {
        let v = value.round() as u32;
        match field {
            SliderField::Colors => self.settings.colors = v.clamp(2, 64),
            SliderField::Threshold => self.settings.threshold = v.clamp(15, 85),
            SliderField::Detail => self.settings.detail = v.clamp(10, 100),
            SliderField::Smoothing => self.settings.smoothing = v.clamp(0, 100),
            SliderField::Tol => self.settings.tol = v.clamp(0, 100),
        }
        self.preset = None;
        if self.source.is_some() {
            let delay = if release {
                0
            } else if matches!(field, SliderField::Detail) {
                280
            } else {
                240
            };
            self.schedule_trace(delay, cx);
        }
        cx.notify();
    }

    fn load_sample(&mut self, kind: SampleKind, window: &mut Window, cx: &mut Context<Self>) {
        let raw_bytes = kind.bytes();
        let format = if kind.is_svg() {
            ImageFormat::Svg
        } else {
            ImageFormat::Jpeg
        };
        let renderer = cx.svg_renderer();
        let preview = match Image::from_bytes(format, raw_bytes.clone()).to_image_data(renderer) {
            Ok(img) => img,
            Err(_) => {
                self.push_toast(
                    "Contoh gagal dimuat. Coba ulangi.",
                    ToastKind::Error,
                    3200,
                    cx,
                );
                return;
            }
        };
        let sz = preview.size(0);
        let width = u32::try_from(sz.width.0).unwrap_or(900).max(1);
        let height = u32::try_from(sz.height.0).unwrap_or(675).max(1);
        let svg_rgba = if kind.is_svg() {
            extract_rgba_from_render_image(&preview)
        } else {
            None
        };
        let file_size = raw_bytes.len() as u64;
        self.preset = Some(kind.preset());
        self.settings = kind.preset().settings();
        self.sync_sliders(window, cx);
        self.activate_source(
            LoadedSource {
                name: kind.filename().to_string(),
                export_base: kind.export_base().to_string(),
                file_size,
                width,
                height,
                raw_bytes,
                format,
                preview,
                svg_rgba,
            },
            cx,
        );
    }

    fn load_path(&mut self, path: &Path, cx: &mut Context<Self>) {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("gambar")
            .to_string();
        let Some(format) = detect_format(&name) else {
            self.push_toast(
                "Format tidak didukung. Gunakan PNG, JPG, WEBP, GIF, BMP, atau SVG.",
                ToastKind::Error,
                4200,
                cx,
            );
            return;
        };
        let meta = match std::fs::metadata(path) {
            Ok(m) => m,
            Err(_) => {
                self.push_toast("File gambar tidak bisa dibaca.", ToastKind::Error, 3800, cx);
                return;
            }
        };
        if meta.len() > MAX_FILE_BYTES {
            self.push_toast(
                "Ukuran file terlalu besar (maksimal 25 MB).",
                ToastKind::Error,
                3800,
                cx,
            );
            return;
        }
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(_) => {
                self.push_toast("File gambar tidak bisa dibaca.", ToastKind::Error, 3800, cx);
                return;
            }
        };
        self.load_image_bytes(name, bytes, format, cx);
    }

    fn load_image_bytes(
        &mut self,
        name: String,
        raw_bytes: Vec<u8>,
        format: ImageFormat,
        cx: &mut Context<Self>,
    ) {
        if raw_bytes.len() as u64 > MAX_FILE_BYTES {
            self.push_toast(
                "Ukuran file terlalu besar (maksimal 25 MB).",
                ToastKind::Error,
                3800,
                cx,
            );
            return;
        }
        let renderer = cx.svg_renderer();
        let preview = match Image::from_bytes(format, raw_bytes.clone()).to_image_data(renderer) {
            Ok(p) => p,
            Err(_) => {
                self.push_toast(
                    "Gambar tidak bisa dibaca. Coba file PNG, JPG, atau WEBP lain.",
                    ToastKind::Error,
                    4000,
                    cx,
                );
                return;
            }
        };
        let sz = preview.size(0);
        let width = u32::try_from(sz.width.0).unwrap_or(0);
        let height = u32::try_from(sz.height.0).unwrap_or(0);
        if width == 0 || height == 0 {
            self.push_toast("Dimensi gambar tidak valid.", ToastKind::Error, 3800, cx);
            return;
        }
        let svg_rgba = if matches!(format, ImageFormat::Svg) {
            extract_rgba_from_render_image(&preview)
        } else {
            None
        };
        let file_size = raw_bytes.len() as u64;
        let export_base = slugify(&name);
        self.activate_source(
            LoadedSource {
                name,
                export_base,
                file_size,
                width,
                height,
                raw_bytes,
                format,
                preview,
                svg_rgba,
            },
            cx,
        );
    }

    fn activate_source(&mut self, src: LoadedSource, cx: &mut Context<Self>) {
        self.source_seq += 1;
        self.ai_cache = None;
        self.ai_last_info = None;
        self.source = Some(src);
        self.result = None;
        self.trace_error = None;
        self.tracing = false;
        self.tracing_ai = false;
        self.view = ViewMode::Vector;
        self.compare_pos = 0.5;
        self.compare_dragging = false;
        self.zoom = 1.0;
        self.canvas_tool = CanvasTool::None;
        self.editable_layers = None;
        self.edit_undo_stack.clear();
        self.copied_svg = false;
        self.schedule_trace(0, cx);
        cx.notify();
    }

    fn remove_source(&mut self, cx: &mut Context<Self>) {
        self.trace_seq += 1;
        self.source_seq += 1;
        self.ai_cache = None;
        self.ai_last_info = None;
        self.editable_layers = None;
        self.edit_undo_stack.clear();
        self.canvas_tool = CanvasTool::None;
        self.source = None;
        self.result = None;
        self.trace_error = None;
        self.tracing = false;
        self.tracing_ai = false;
        self.copied_svg = false;
        cx.notify();
    }

    fn open_file_dialog(&mut self, cx: &mut Context<Self>) {
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Pilih gambar untuk diubah menjadi vektor".into()),
        });
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = rx.await {
                if let Some(first) = paths.into_iter().next() {
                    let _ = this.update(cx, |app, cx| {
                        app.load_path(&first, cx);
                    });
                }
            }
        })
        .detach();
    }

    fn handle_paste(&mut self, cx: &mut Context<Self>) {
        let Some(item) = cx.read_from_clipboard() else {
            return;
        };
        for entry in item.entries() {
            match entry {
                ClipboardEntry::ExternalPaths(paths) => {
                    if let Some(first) = paths.0.first() {
                        let p = first.clone();
                        self.load_path(&p, cx);
                        return;
                    }
                }
                ClipboardEntry::Image(clip_img) => {
                    let fmt = clip_img.format();
                    let ext = match fmt {
                        ImageFormat::Jpeg => "jpg",
                        ImageFormat::Webp => "webp",
                        ImageFormat::Gif => "gif",
                        ImageFormat::Bmp => "bmp",
                        ImageFormat::Svg => "svg",
                        _ => "png",
                    };
                    self.load_image_bytes(
                        format!("tempelan.{ext}"),
                        clip_img.bytes().to_vec(),
                        fmt,
                        cx,
                    );
                    return;
                }
                ClipboardEntry::String(_) => {}
            }
        }
    }

    fn schedule_trace(&mut self, delay_ms: u64, cx: &mut Context<Self>) {
        let Some(src) = &self.source else {
            return;
        };
        self.trace_seq += 1;
        let seq = self.trace_seq;
        let source_seq = self.source_seq;
        self.tracing = true;
        self.trace_error = None;
        let settings = self.settings;
        let ai_mode = self.ai_mode;
        let ai_remove_bg = self.ai_remove_bg;
        let custom_model = self.ai_custom_model.clone();
        let wants_ai = ai_mode != AiEnhanceMode::Off || ai_remove_bg;
        let cached_ai = if wants_ai {
            self.ai_cache
                .as_ref()
                .filter(|c| {
                    c.source_seq == source_seq
                        && c.mode == ai_mode
                        && c.remove_bg == ai_remove_bg
                        && (ai_mode != AiEnhanceMode::Custom || c.custom_model == custom_model)
                })
                .map(|c| {
                    (
                        c.rgba.clone(),
                        c.ink_rgba.clone(),
                        c.ink_threshold,
                        c.use_gradients,
                        c.width,
                        c.height,
                        c.info.clone(),
                    )
                })
        } else {
            None
        };
        self.tracing_ai = cached_ai.is_none() && wants_ai;
        let tracer = self.tracer.clone();
        let export_base = src.export_base.clone();
        let raw_bytes = src.raw_bytes.clone();
        let src_w = src.width;
        let src_h = src.height;
        let src_fmt = src.format;
        let svg_rgba = src.svg_rgba.clone();
        let renderer: SvgRenderer = cx.svg_renderer();
        cx.notify();

        cx.spawn(async move |this, cx| {
            if delay_ms > 0 {
                cx.background_executor()
                    .timer(Duration::from_millis(delay_ms))
                    .await;
            }
            let custom_model_bg = custom_model.clone();
            let bg_result = cx
                .background_executor()
                .spawn(async move {
                    let started = Instant::now();
                    let (rgba, ink_rgba, ink_threshold, use_gradients, w, h, new_cache, ai_info) =
                        if let Some((r, ink, thr, grads, cw, ch, info)) = cached_ai {
                            let (fr, fw, fh) = fit_rgba_to_detail(r, cw, ch, settings.detail, info.is_none())?;
                            let fink = match ink {
                                Some(ir) => Some(fit_rgba_to_detail(ir, cw, ch, settings.detail, info.is_none())?.0),
                                None => None,
                            };
                            (fr, fink, thr, grads, fw, fh, None, info)
                        } else if wants_ai {
                            // Decode native full-resolution pixels first so AI sees real edges/JPEG blocks
                            // without prior CatmullRom blur or premature downscaling.
                            let (raw_rgba, nw, nh) = decode_source_rgba(&raw_bytes, src_fmt, svg_rgba)?;
                            let res = apply_ai_enhance(
                                raw_rgba,
                                nw,
                                nh,
                                ai_mode,
                                custom_model_bg.as_deref(),
                                ai_remove_bg,
                            )?;
                            let cw = res.width;
                            let ch = res.height;
                            let info = res.info.clone();
                            let ink_thr = res.ink_threshold;
                            let grads = res.use_gradients;
                            let cache = Some(AiEnhanceResult {
                                rgba: res.rgba.clone(),
                                ink_rgba: res.ink_rgba.clone(),
                                ink_threshold: ink_thr,
                                use_gradients: grads,
                                width: cw,
                                height: ch,
                                info: info.clone(),
                            });
                            let (fr, fw, fh) = fit_rgba_to_detail(res.rgba, cw, ch, settings.detail, info.is_none())?;
                            let fink = match res.ink_rgba {
                                Some(ir) => Some(fit_rgba_to_detail(ir, cw, ch, settings.detail, info.is_none())?.0),
                                None => None,
                            };
                            (fr, fink, ink_thr, grads, fw, fh, cache, info)
                        } else {
                            let (rgba, w, h) =
                                prepare_pixels(&raw_bytes, src_w, src_h, src_fmt, svg_rgba, settings.detail)?;
                            (rgba, None, 45, None, w, h, None, None)
                        };
                    let mut eff_settings = settings;
                    if let Some(g) = use_gradients {
                        eff_settings.gradients = g;
                    }
                    let output = match ink_rgba {
                        Some(ref ink) => tracer.trace_separated(&rgba, ink, w, h, eff_settings, ink_threshold)?,
                        None => tracer.trace(&rgba, w, h, eff_settings)?,
                    };
                    let editable = EditableLayers {
                        flat_rgba: rgba,
                        ink_rgba,
                        ink_threshold,
                        use_gradients,
                        width: w,
                        height: h,
                    };
                    let rendered =
                        Image::from_bytes(ImageFormat::Svg, output.svg.as_bytes().to_vec())
                            .to_image_data(renderer)
                            .map_err(|_| "Hasil SVG tidak bisa dirender.".to_string())?;
                    let elapsed_ms = started.elapsed().as_millis().max(1) as u64;
                    Ok::<
                        (
                            TraceOutput,
                            Arc<RenderImage>,
                            u64,
                            Option<AiEnhanceResult>,
                            Option<String>,
                            EditableLayers,
                        ),
                        String,
                    >((output, rendered, elapsed_ms, new_cache, ai_info, editable))
                })
                .await;

            let _ = this.update(cx, |app, cx| {
                if seq != app.trace_seq || app.source.is_none() {
                    return;
                }
                app.tracing = false;
                app.tracing_ai = false;
                match bg_result {
                    Ok((output, image, elapsed_ms, new_cache, ai_info, editable)) => {
                        if let Some(res) = new_cache {
                            app.ai_cache = Some(AiCache {
                                source_seq,
                                mode: ai_mode,
                                custom_model: custom_model.clone(),
                                remove_bg: ai_remove_bg,
                                rgba: res.rgba,
                                ink_rgba: res.ink_rgba,
                                ink_threshold: res.ink_threshold,
                                use_gradients: res.use_gradients,
                                width: res.width,
                                height: res.height,
                                info: res.info,
                            });
                        }
                        app.editable_layers = Some(editable);
                        app.edit_undo_stack.clear();
                        app.ai_last_info = ai_info;
                        app.trace_error = None;
                        app.result = Some(TraceResultState {
                            output,
                            image,
                            elapsed_ms,
                            filename: format!("vectoranything-{export_base}.svg"),
                        });
                    }
                    Err(msg) => {
                        app.result = None;
                        app.trace_error = Some(msg);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn handle_artboard_paint_click(&mut self, x: f32, y: f32, cx: &mut Context<Self>) {
        if self.tracing {
            return;
        }
        let Some(layers) = self.editable_layers.as_mut() else {
            return;
        };
        if self.last_artboard_width <= 1.0 || self.last_artboard_height <= 1.0 {
            return;
        }
        let u = ((x - self.last_artboard_origin_x) / self.last_artboard_width).clamp(0.0, 0.9999);
        let v = ((y - self.last_artboard_origin_y) / self.last_artboard_height).clamp(0.0, 0.9999);
        let px = (u * layers.width as f32) as u32;
        let py = (v * layers.height as f32) as u32;

        match self.canvas_tool {
            CanvasTool::None => {}
            CanvasTool::Eyedropper => {
                if let Some(rgb) = pick_color_at(
                    &layers.flat_rgba,
                    layers.ink_rgba.as_deref(),
                    layers.width,
                    layers.height,
                    px,
                    py,
                ) {
                    let hex = format_hex(rgb);
                    self.picked_color = Some(hex.clone());
                    self.canvas_tool = CanvasTool::PaintWeld;
                    self.push_toast(
                        format!("Warna {hex} diambil — klik objek lain untuk cat & auto-weld"),
                        ToastKind::Ok,
                        2200,
                        cx,
                    );
                    cx.notify();
                }
            }
            CanvasTool::PaintWeld => {
                let Some(hex) = self.picked_color.clone() else {
                    self.canvas_tool = CanvasTool::Eyedropper;
                    self.push_toast("Ambil warna dulu pakai Pipet atau klik palet di bawah", ToastKind::Error, 2200, cx);
                    cx.notify();
                    return;
                };
                let Some(target_rgb) = parse_hex(&hex) else {
                    return;
                };
                let prev_flat = layers.flat_rgba.clone();
                let painted = paint_and_weld_at(
                    &mut layers.flat_rgba,
                    layers.ink_rgba.as_deref(),
                    layers.width,
                    layers.height,
                    px,
                    py,
                    target_rgb,
                    34.0,
                );
                if painted == 0 {
                    self.push_toast("Tidak ada area yang berubah (garis tinta atau warna sudah sama)", ToastKind::Ok, 1800, cx);
                    return;
                }
                if self.edit_undo_stack.len() >= 10 {
                    self.edit_undo_stack.remove(0);
                }
                self.edit_undo_stack.push(prev_flat);
                let prev_shapes = self.result.as_ref().map(|r| r.output.shapes).unwrap_or(0);
                self.retrace_edited_layers(Some((hex, prev_shapes)), cx);
            }
        }
    }

    fn undo_paint(&mut self, cx: &mut Context<Self>) {
        if self.tracing {
            return;
        }
        let Some(prev_flat) = self.edit_undo_stack.pop() else {
            return;
        };
        if let Some(layers) = self.editable_layers.as_mut() {
            layers.flat_rgba = prev_flat;
        }
        self.retrace_edited_layers(None, cx);
    }

    fn retrace_edited_layers(
        &mut self,
        paint_toast: Option<(String, usize)>,
        cx: &mut Context<Self>,
    ) {
        let Some(src) = &self.source else {
            return;
        };
        let Some(layers) = &self.editable_layers else {
            return;
        };
        self.trace_seq += 1;
        let seq = self.trace_seq;
        self.tracing = true;
        self.tracing_ai = false;
        self.trace_error = None;
        let flat = layers.flat_rgba.clone();
        let ink = layers.ink_rgba.clone();
        let ink_thr = layers.ink_threshold;
        let mut eff_settings = self.settings;
        if let Some(g) = layers.use_gradients {
            eff_settings.gradients = g;
        }
        let (w, h) = (layers.width, layers.height);
        let export_base = src.export_base.clone();
        let tracer = self.tracer.clone();
        let renderer: SvgRenderer = cx.svg_renderer();
        cx.notify();

        cx.spawn(async move |this, cx| {
            let bg_result = cx
                .background_executor()
                .spawn(async move {
                    let started = Instant::now();
                    let output = tracer.trace_raw(&flat, ink.as_deref(), w, h, eff_settings, ink_thr)?;
                    let rendered =
                        Image::from_bytes(ImageFormat::Svg, output.svg.as_bytes().to_vec())
                            .to_image_data(renderer)
                            .map_err(|_| "Hasil SVG tidak bisa dirender.".to_string())?;
                    let elapsed_ms = started.elapsed().as_millis().max(1) as u64;
                    Ok::<(TraceOutput, Arc<RenderImage>, u64), String>((output, rendered, elapsed_ms))
                })
                .await;

            let _ = this.update(cx, |app, cx| {
                if seq != app.trace_seq || app.source.is_none() {
                    return;
                }
                app.tracing = false;
                match bg_result {
                    Ok((output, image, elapsed_ms)) => {
                        let new_shapes = output.shapes;
                        app.result = Some(TraceResultState {
                            output,
                            image,
                            elapsed_ms,
                            filename: format!("vectoranything-{export_base}.svg"),
                        });
                        match paint_toast {
                            Some((hex, old_shapes)) if old_shapes > 0 => {
                                app.push_toast(
                                    format!("Dicat {hex} & auto-weld: {old_shapes} → {new_shapes} objek"),
                                    ToastKind::Ok,
                                    2400,
                                    cx,
                                );
                            }
                            Some((hex, _)) => {
                                app.push_toast(format!("Dicat {hex} & di-weld"), ToastKind::Ok, 2000, cx);
                            }
                            None => {
                                app.push_toast("Perubahan cat dibatalkan", ToastKind::Ok, 1600, cx);
                            }
                        }
                    }
                    Err(msg) => {
                        app.push_toast(msg, ToastKind::Error, 2600, cx);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn copy_svg(&mut self, cx: &mut Context<Self>) {
        let Some(res) = &self.result else {
            return;
        };
        if self.tracing {
            return;
        }
        cx.write_to_clipboard(ClipboardItem::new_string(res.output.svg.clone()));
        self.copied_svg = true;
        self.copy_seq += 1;
        let cseq = self.copy_seq;
        self.push_toast("SVG disalin ke papan klip", ToastKind::Ok, 2000, cx);
        cx.spawn(async move |this, cx| {
            cx.background_executor()
                .timer(Duration::from_millis(1800))
                .await;
            let _ = this.update(cx, |app, cx| {
                if app.copy_seq == cseq {
                    app.copied_svg = false;
                    cx.notify();
                }
            });
        })
        .detach();
    }

    fn save_svg(&mut self, cx: &mut Context<Self>) {
        let Some(res) = &self.result else {
            return;
        };
        if self.tracing {
            return;
        }
        let suggested = res.filename.clone();
        let svg_bytes = res.output.svg.as_bytes().to_vec();
        let default_dir = default_save_dir();
        let rx = cx.prompt_for_new_path(&default_dir, Some(&suggested));
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(path))) = rx.await {
                let mut target = path;
                if target.extension().is_none() {
                    target.set_extension("svg");
                }
                let filename = target
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(&suggested)
                    .to_string();
                let res = std::fs::write(&target, &svg_bytes);
                let _ = this.update(cx, |app, cx| match res {
                    Ok(()) => app.push_toast(
                        format!("Tersimpan: {filename}"),
                        ToastKind::Ok,
                        2400,
                        cx,
                    ),
                    Err(err) => app.push_toast(
                        format!("Gagal menyimpan file: {err}"),
                        ToastKind::Error,
                        3800,
                        cx,
                    ),
                });
            }
        })
        .detach();
    }

    fn step_zoom(&mut self, dir: i32, cx: &mut Context<Self>) {
        if dir > 0 {
            if let Some(&next) = ZOOM_STEPS.iter().find(|&&z| z > self.zoom + 1e-3) {
                self.zoom = next;
            }
        } else if let Some(&prev) = ZOOM_STEPS.iter().rev().find(|&&z| z < self.zoom - 1e-3) {
            self.zoom = prev;
        }
        cx.notify();
    }

    fn update_compare_from_x(&mut self, x: f32, cx: &mut Context<Self>) {
        if self.last_artboard_width > 1.0 {
            let pct = (x - self.last_artboard_origin_x) / self.last_artboard_width;
            self.compare_pos = pct.clamp(0.04, 0.96);
            cx.notify();
        }
    }

    fn render_title_bar(&self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let is_max = window.is_maximized() || window.is_fullscreen();
        let max_icon = if is_max {
            IconName::WindowRestore
        } else {
            IconName::WindowMaximize
        };

        div()
            .flex_none()
            .h(px(TITLEBAR_HEIGHT))
            .w_full()
            .bg(theme::paper())
            .border_b_1()
            .border_color(theme::line())
            .flex()
            .items_center()
            .justify_between()
            .child(
                div()
                    .flex_1()
                    .h_full()
                    .pl(px(14.))
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .window_control_area(WindowControlArea::Drag)
                    .child(
                        div()
                            .size(px(16.))
                            .rounded(px(4.))
                            .bg(theme::orange())
                            .flex()
                            .items_center()
                            .justify_center()
                            .child(Icon::new(AssetIcon::Spline).size(px(10.)).text_color(theme::ink())),
                    )
                    .child(
                        div()
                            .text_size(px(11.5))
                            .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                            .text_color(theme::muted())
                            .child("VectorAnything"),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .h_full()
                    .child(
                        div()
                            .id("win-min")
                            .w(px(44.))
                            .h_full()
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_color(theme::ink())
                            .hover(|s| s.bg(theme::paper_2()))
                            .window_control_area(WindowControlArea::Min)
                            .on_click(|_, window, _| window.minimize_window())
                            .child(Icon::new(IconName::WindowMinimize).small()),
                    )
                    .child(
                        div()
                            .id("win-max")
                            .w(px(44.))
                            .h_full()
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_color(theme::ink())
                            .hover(|s| s.bg(theme::paper_2()))
                            .window_control_area(WindowControlArea::Max)
                            .on_click(|_, window, _| window.zoom_window())
                            .child(Icon::new(max_icon).small()),
                    )
                    .child(
                        div()
                            .id("win-close")
                            .w(px(44.))
                            .h_full()
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_color(theme::ink())
                            .hover(|s| s.bg(theme::orange()).text_color(theme::orange_ink()))
                            .window_control_area(WindowControlArea::Close)
                            .on_click(cx.listener(|_, _, window, _| window.remove_window()))
                            .child(Icon::new(IconName::WindowClose).small()),
                    ),
            )
    }

    fn render_topbar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex_none()
            .h(px(TOPBAR_HEIGHT))
            .px(px(28.))
            .bg(theme::paper())
            .border_b_1()
            .border_color(theme::line())
            .flex()
            .items_center()
            .justify_between()
            .child(
                div()
                    .id("brand-home")
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .gap(px(11.))
                    .on_click(cx.listener(|this, _, _, cx| this.remove_source(cx)))
                    .child(
                        div()
                            .size(px(38.))
                            .rounded(px(11.))
                            .bg(theme::orange())
                            .flex()
                            .items_center()
                            .justify_center()
                            .child(
                                Icon::new(AssetIcon::Spline)
                                    .size(px(22.))
                                    .text_color(theme::ink()),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_baseline()
                            .text_size(px(21.))
                            .text_color(theme::ink())
                            .child(
                                div()
                                    .font_weight(gpui_kit::FontWeight::EXTRA_BOLD)
                                    .child("Vector"),
                            )
                            .child(
                                div()
                                    .italic()
                                    .font_weight(gpui_kit::FontWeight::NORMAL)
                                    .text_size(px(24.))
                                    .text_color(theme::ink())
                                    .child("Anything"),
                            ),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .px(px(13.))
                    .py(px(6.))
                    .rounded_full()
                    .border_1()
                    .border_color(theme::line())
                    .bg(theme::surface())
                    .child(
                        div()
                            .size(px(7.))
                            .rounded_full()
                            .bg(theme::status_green()),
                    )
                    .child(
                        div()
                            .text_size(px(10.5))
                            .font_weight(gpui_kit::FontWeight::MEDIUM)
                            .text_color(theme::muted())
                            .child(if cfg!(feature = "engine") {
                                "MESIN RUST · DIPROSES LOKAL"
                            } else {
                                "MODE STUB UI · TANPA MESIN"
                            }),
                    ),
            )
            .child(
                div()
                    .id("github-btn")
                    .cursor_pointer()
                    .h(px(36.))
                    .px(px(13.))
                    .rounded(px(10.))
                    .border_1()
                    .border_color(theme::line())
                    .bg(theme::surface())
                    .hover(|s| s.border_color(theme::line_strong()).bg(theme::paper_2()))
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .on_click(|_, _, cx| cx.open_url("https://github.com/jlsrngo/vectoranything"))
                    .child(Icon::new(IconName::Github).size(px(15.)).text_color(theme::ink()))
                    .child(
                        div()
                            .text_size(px(12.))
                            .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                            .text_color(theme::ink())
                            .child("GitHub"),
                    ),
            )
    }

    fn render_hero(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let samples_main = self.sample_previews.iter().find(|(k, _)| *k == SampleKind::Senja);
        let samples_logo = self.sample_previews.iter().find(|(k, _)| *k == SampleKind::Logo);
        let samples_photo = self.sample_previews.iter().find(|(k, _)| *k == SampleKind::Photo);

        div()
            .flex_1()
            .w_full()
            .bg(theme::paper())
            .overflow_y_scrollbar()
            .child(
                div()
                    .w_full()
                    .max_w(px(1320.))
                    .mx_auto()
                    .px(px(48.))
                    .py(px(46.))
                    .flex()
                    .items_center()
                    .gap(px(52.))
                    // Left column
                    .child(
                        div()
                            .flex_1()
                            .min_w(px(380.))
                            .flex()
                            .flex_col()
                            // Eyebrow
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(9.))
                                    .child(
                                        div()
                                            .w(px(18.))
                                            .h(px(2.))
                                            .rounded(px(2.))
                                            .bg(theme::orange()),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(10.5))
                                            .font_weight(gpui_kit::FontWeight::MEDIUM)
                                            .text_color(theme::muted())
                                            .child("RASTER KE VEKTOR · APLIKASI DESKTOP LOKAL"),
                                    ),
                            )
                            // Headline
                            .child(
                                div()
                                    .mt(px(18.))
                                    .flex()
                                    .flex_col()
                                    .child(
                                        div()
                                            .text_size(px(58.))
                                            .line_height(px(60.))
                                            .font_weight(gpui_kit::FontWeight::EXTRA_BOLD)
                                            .text_color(theme::ink())
                                            .child("Gambar apa pun,"),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .items_baseline()
                                            .gap(px(12.))
                                            .child(
                                                div()
                                                    .text_size(px(58.))
                                                    .line_height(px(62.))
                                                    .font_weight(gpui_kit::FontWeight::EXTRA_BOLD)
                                                    .text_color(theme::ink())
                                                    .child("jadi"),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(64.))
                                                    .line_height(px(62.))
                                                    .italic()
                                                    .font_weight(gpui_kit::FontWeight::NORMAL)
                                                    .text_color(theme::orange())
                                                    .child("vektor."),
                                            ),
                                    ),
                            )
                            // Lead
                            .child(
                                div()
                                    .mt(px(18.))
                                    .max_w(px(540.))
                                    .text_size(px(16.))
                                    .line_height(px(26.))
                                    .text_color(theme::muted_lead())
                                    .child("Ubah foto, logo, sketsa, atau ilustrasi menjadi SVG tajam yang bisa diedit. Mesin penjiplak Rust berjalan lokal di perangkatmu — tanpa unggah, tanpa akun."),
                            )
                            // Dropzone button
                            .child(
                                div()
                                    .id("hero-drop")
                                    .cursor_pointer()
                                    .mt(px(28.))
                                    .w_full()
                                    .p(px(18.))
                                    .rounded(px(18.))
                                    .bg(theme::surface())
                                    .border_2()
                                    .border_dashed()
                                    .border_color(theme::line_dashed())
                                    .hover(|s| s.border_color(theme::ink()).bg(rgba(0xfffdf8ff)))
                                    .flex()
                                    .items_center()
                                    .gap(px(15.))
                                    .on_click(cx.listener(|this, _, _, cx| this.open_file_dialog(cx)))
                                    .child(
                                        div()
                                            .flex_none()
                                            .size(px(48.))
                                            .rounded(px(14.))
                                            .bg(theme::orange())
                                            .flex()
                                            .items_center()
                                            .justify_center()
                                            .child(
                                                Icon::new(AssetIcon::Upload)
                                                    .size(px(22.))
                                                    .text_color(theme::ink()),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .flex_1()
                                            .flex()
                                            .flex_col()
                                            .gap(px(2.))
                                            .child(
                                                div()
                                                    .text_size(px(15.5))
                                                    .font_weight(gpui_kit::FontWeight::BOLD)
                                                    .text_color(theme::ink())
                                                    .child("Tarik gambar ke sini"),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(12.5))
                                                    .text_color(theme::muted())
                                                    .child("atau klik untuk memilih file dari perangkat"),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .flex_none()
                                            .size(px(34.))
                                            .rounded_full()
                                            .border_1()
                                            .border_color(theme::line())
                                            .flex()
                                            .items_center()
                                            .justify_center()
                                            .child(
                                                Icon::new(IconName::ArrowRight)
                                                    .size(px(15.))
                                                    .text_color(theme::ink()),
                                            ),
                                    ),
                            )
                            // Format row
                            .child(
                                div()
                                    .mt(px(16.))
                                    .flex()
                                    .flex_wrap()
                                    .items_center()
                                    .gap(px(6.))
                                    .child(
                                        div()
                                            .mr(px(4.))
                                            .text_size(px(10.5))
                                            .font_weight(gpui_kit::FontWeight::MEDIUM)
                                            .text_color(theme::muted())
                                            .child("FORMAT"),
                                    )
                                    .children(["PNG", "JPG", "WEBP", "GIF", "BMP", "SVG"].into_iter().map(|ext| {
                                        div()
                                            .px(px(8.))
                                            .py(px(3.))
                                            .rounded(px(6.))
                                            .border_1()
                                            .border_color(theme::line())
                                            .bg(theme::paper_2())
                                            .text_size(px(10.))
                                            .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                            .text_color(theme::ink())
                                            .child(ext)
                                    }))
                                    .child(
                                        div()
                                            .ml(px(6.))
                                            .text_size(px(11.5))
                                            .text_color(theme::muted())
                                            .child("juga bisa tempel dengan Ctrl+V"),
                                    ),
                            )
                            // Bullet points
                            .child(
                                div()
                                    .mt(px(22.))
                                    .flex()
                                    .flex_col()
                                    .gap(px(9.))
                                    .children([
                                        "SVG murni, bukan gambar tersemat",
                                        "Hingga 24 warna & kurva Bézier halus",
                                        "Privat: semua proses di perangkatmu",
                                    ].into_iter().map(|txt| {
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(9.))
                                            .child(
                                                Icon::new(IconName::Check)
                                                    .size(px(14.))
                                                    .text_color(theme::orange()),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(13.))
                                                    .text_color(theme::ink())
                                                    .child(txt),
                                            )
                                    })),
                            ),
                    )
                    // Right column: sample gallery
                    .child(
                        div()
                            .flex_1()
                            .min_w(px(360.))
                            .flex()
                            .flex_col()
                            .gap(px(14.))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_size(px(10.5))
                                            .font_weight(gpui_kit::FontWeight::BOLD)
                                            .text_color(theme::muted())
                                            .child("COBA CONTOH"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .text_color(theme::muted())
                                            .child("Klik untuk langsung menjelajah"),
                                    ),
                            )
                            .child(self.render_sample_card(
                                SampleKind::Senja,
                                samples_main.map(|(_, i)| i.clone()),
                                true,
                                cx,
                            ))
                            .child(
                                div()
                                    .flex()
                                    .gap(px(14.))
                                    .child(
                                        div().flex_1().child(self.render_sample_card(
                                            SampleKind::Logo,
                                            samples_logo.map(|(_, i)| i.clone()),
                                            false,
                                            cx,
                                        )),
                                    )
                                    .child(
                                        div().flex_1().child(self.render_sample_card(
                                            SampleKind::Photo,
                                            samples_photo.map(|(_, i)| i.clone()),
                                            false,
                                            cx,
                                        )),
                                    ),
                            )
                            .child(
                                div()
                                    .mt(px(4.))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .gap(px(7.))
                                    .text_size(px(11.5))
                                    .text_color(theme::muted())
                                    .child("Dibangun dengan")
                                    .child(
                                        div()
                                            .px(px(7.))
                                            .py(px(2.))
                                            .rounded(px(5.))
                                            .bg(theme::ink())
                                            .text_size(px(10.))
                                            .font_weight(gpui_kit::FontWeight::BOLD)
                                            .text_color(theme::paper())
                                            .child("Rust · GPUI"),
                                    )
                                    .child("· kode terbuka di GitHub"),
                            ),
                    ),
            )
    }

    fn render_sample_card(
        &self,
        kind: SampleKind,
        preview: Option<Arc<RenderImage>>,
        wide: bool,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let h = if wide { 246. } else { 188. };
        div()
            .id(ElementId::Name(format!("sample-{}", kind.export_base()).into()))
            .cursor_pointer()
            .relative()
            .w_full()
            .h(px(h))
            .rounded(px(18.))
            .overflow_hidden()
            .border_1()
            .border_color(theme::line())
            .bg(theme::ink_dark_board())
            .hover(|s| s.border_color(theme::orange()))
            .on_click(cx.listener(move |this, _, window, cx| this.load_sample(kind, window, cx)))
            .when_some(preview, |this, image| {
                this.child(img(image).size_full().object_fit(ObjectFit::Cover))
            })
            // Subtle bottom gradient scrim so caption stays readable
            .child(
                div()
                    .absolute()
                    .left_0()
                    .right_0()
                    .bottom_0()
                    .h(px(78.))
                    .bg(rgba(0x141510b8)),
            )
            // Tag badge
            .child(
                div()
                    .absolute()
                    .top(px(12.))
                    .left(px(12.))
                    .px(px(9.))
                    .py(px(4.))
                    .rounded_full()
                    .bg(rgba(0x171812cc))
                    .text_size(px(9.5))
                    .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                    .text_color(theme::paper())
                    .child(kind.tag().to_uppercase()),
            )
            // Arrow badge
            .child(
                div()
                    .absolute()
                    .top(px(12.))
                    .right(px(12.))
                    .size(px(28.))
                    .rounded_full()
                    .bg(rgba(0xf4f0e6e6))
                    .flex()
                    .items_center()
                    .justify_center()
                    .child(
                        Icon::new(AssetIcon::ArrowUpRight)
                            .size(px(14.))
                            .text_color(theme::ink()),
                    ),
            )
            // Caption
            .child(
                div()
                    .absolute()
                    .left(px(14.))
                    .right(px(14.))
                    .bottom(px(12.))
                    .flex()
                    .flex_col()
                    .gap(px(2.))
                    .child(
                        div()
                            .text_size(px(14.5))
                            .font_weight(gpui_kit::FontWeight::BOLD)
                            .text_color(theme::paper())
                            .child(kind.title()),
                    )
                    .child(
                        div()
                            .text_size(px(11.5))
                            .text_color(rgba(0xf4f0e6cc))
                            .child(kind.subtitle()),
                    ),
            )
    }

    fn render_sidebar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let Some(src) = &self.source else {
            return div().into_any_element();
        };
        let s = self.settings;
        let is_bw = s.mode == UiMode::Bw;
        let color_label = if s.mode == UiMode::Gray {
            "Jumlah abu-abu"
        } else {
            "Jumlah warna"
        };
        let color_value = format!(
            "{} {}",
            s.colors,
            if s.mode == UiMode::Gray {
                "tingkat"
            } else {
                "warna"
            }
        );
        let bg_desc = if is_bw {
            if s.remove_bg {
                "Hanya goresan gelap yang disimpan; latar menjadi transparan."
            } else {
                "Hasil dua warna: goresan tinta di atas latar putih penuh."
            }
        } else if s.remove_bg {
            "Warna latar dari tepi dibuang; area sewarna di dalam tetap ada."
        } else {
            "Buang warna latar yang menyatu dari tepi gambar."
        };
        let show_tol = s.remove_bg && !is_bw;
        let info_text = format!(
            "{} × {} px · {}",
            src.width,
            src.height,
            format_bytes(src.file_size as usize)
        );

        div()
            .flex_none()
            .w(px(SIDEBAR_WIDTH))
            .h_full()
            .bg(theme::paper())
            .border_r_1()
            .border_color(theme::line())
            .overflow_y_scrollbar()
            .child(
                div()
                    .p(px(18.))
                    .flex()
                    .flex_col()
                    .gap(px(18.))
                    // Source section
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(10.))
                            .child(section_head(
                                "SUMBER GAMBAR",
                                "Ganti gambar",
                                "replace-btn",
                                cx.listener(|this, _, _, cx| this.open_file_dialog(cx)),
                            ))
                            .child(
                                div()
                                    .p(px(10.))
                                    .rounded(px(14.))
                                    .bg(theme::surface())
                                    .border_1()
                                    .border_color(theme::line())
                                    .flex()
                                    .items_center()
                                    .gap(px(11.))
                                    .child(
                                        div()
                                            .flex_none()
                                            .size(px(46.))
                                            .rounded(px(9.))
                                            .overflow_hidden()
                                            .bg(theme::paper_2())
                                            .border_1()
                                            .border_color(theme::line())
                                            .child(
                                                img(src.preview.clone())
                                                    .size_full()
                                                    .object_fit(ObjectFit::Cover),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .flex_1()
                                            .min_w_0()
                                            .flex()
                                            .flex_col()
                                            .gap(px(2.))
                                            .child(
                                                div()
                                                    .truncate()
                                                    .text_size(px(12.5))
                                                    .font_weight(gpui_kit::FontWeight::BOLD)
                                                    .text_color(theme::ink())
                                                    .child(src.name.clone()),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(10.5))
                                                    .text_color(theme::muted())
                                                    .child(info_text),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .id("remove-btn")
                                            .cursor_pointer()
                                            .flex_none()
                                            .size(px(32.))
                                            .rounded(px(9.))
                                            .flex()
                                            .items_center()
                                            .justify_center()
                                            .hover(|st| st.bg(theme::paper_2()))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.remove_source(cx)
                                            }))
                                            .child(
                                                Icon::new(AssetIcon::Trash)
                                                    .size(px(15.))
                                                    .text_color(theme::muted()),
                                            ),
                                    ),
                            ),
                    )
                    // Separator
                    .child(div().h(px(1.)).bg(theme::line()))
                    // Presets section
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(10.))
                            .child(section_head(
                                "GAYA CEPAT",
                                "Atur ulang",
                                "reset-btn",
                                cx.listener(|this, _, window, cx| this.reset_preset(window, cx)),
                            ))
                            .child(
                                div()
                                    .flex()
                                    .gap(px(6.))
                                    .children(Preset::ALL.iter().copied().map(|p| {
                                        let active = self.preset == Some(p);
                                        let icon = match p {
                                            Preset::Logo => AssetIcon::Star,
                                            Preset::Ilustrasi => AssetIcon::Image,
                                            Preset::Photo => AssetIcon::Camera,
                                            Preset::Lineart => AssetIcon::PenTool,
                                            Preset::Stiker => AssetIcon::Sticker,
                                        };
                                        div()
                                            .id(ElementId::Name(format!("preset-{}", p.label()).into()))
                                            .cursor_pointer()
                                            .flex_1()
                                            .h(px(64.))
                                            .rounded(px(12.))
                                            .bg(if active { theme::ink() } else { theme::paper_2() })
                                            .when(!active, |d| d.hover(|st| st.bg(theme::paper_3())))
                                            .flex()
                                            .flex_col()
                                            .items_center()
                                            .justify_center()
                                            .gap(px(5.))
                                            .on_click(cx.listener(move |this, _, window, cx| {
                                                this.select_preset(p, window, cx)
                                            }))
                                            .child(
                                                Icon::new(icon).size(px(18.)).text_color(if active {
                                                    theme::orange()
                                                } else {
                                                    theme::ink()
                                                }),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(9.5))
                                                    .font_weight(gpui_kit::FontWeight::BOLD)
                                                    .text_color(if active {
                                                        theme::paper()
                                                    } else {
                                                        theme::ink()
                                                    })
                                                    .child(p.label()),
                                            )
                                    })),
                            ),
                    )
                    // Separator
                    .child(div().h(px(1.)).bg(theme::line()))
                    // Settings section
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(12.))
                            .child(
                                div()
                                    .text_size(px(10.))
                                    .font_weight(gpui_kit::FontWeight::BOLD)
                                    .text_color(theme::muted())
                                    .child("PENGATURAN"),
                            )
                            // Mode segmented control
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .gap(px(7.))
                                    .child(
                                        div()
                                            .text_size(px(12.))
                                            .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                            .text_color(theme::ink())
                                            .child("Mode warna"),
                                    )
                                    .child(
                                        div()
                                            .p(px(3.))
                                            .rounded(px(11.))
                                            .bg(theme::paper_2())
                                            .border_1()
                                            .border_color(theme::line())
                                            .flex()
                                            .gap(px(3.))
                                            .children([UiMode::Color, UiMode::Gray, UiMode::Bw].into_iter().map(|m| {
                                                let active = s.mode == m;
                                                div()
                                                    .id(ElementId::Name(format!("mode-{}", m.label()).into()))
                                                    .cursor_pointer()
                                                    .flex_1()
                                                    .py(px(7.))
                                                    .rounded(px(8.))
                                                    .bg(if active { theme::ink() } else { rgba(0x00000000) })
                                                    .flex()
                                                    .items_center()
                                                    .justify_center()
                                                    .text_size(px(10.5))
                                                    .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                                    .text_color(if active { theme::paper() } else { theme::muted() })
                                                    .on_click(cx.listener(move |this, _, _, cx| this.set_mode(m, cx)))
                                                    .child(m.label())
                                            })),
                                    ),
                            )
                            // Colors or Threshold slider
                            .when(!is_bw, |d| {
                                d.child(slider_field(color_label, color_value, &self.color_slider))
                            })
                            .when(is_bw, |d| {
                                d.child(slider_field(
                                    "Ambang tinta",
                                    format!("{}%", s.threshold),
                                    &self.threshold_slider,
                                ))
                            })
                            // Detail slider
                            .child(slider_field(
                                "Detail bentuk",
                                s.detail.to_string(),
                                &self.detail_slider,
                            ))
                            // Smoothing slider
                            .child(slider_field(
                                "Kehalusan kurva",
                                s.smoothing.to_string(),
                                &self.smooth_slider,
                            ))
                            // Gradient detection toggle (Color & Grayscale)
                            .when(!is_bw, |d| {
                                d.child(
                                    div()
                                        .pt(px(2.))
                                        .flex()
                                        .items_start()
                                        .justify_between()
                                        .gap(px(12.))
                                        .child(
                                            div()
                                                .flex_1()
                                                .flex()
                                                .flex_col()
                                                .gap(px(2.))
                                                .child(
                                                    div()
                                                        .text_size(px(12.))
                                                        .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                                        .text_color(theme::ink())
                                                        .child("Deteksi gradasi"),
                                                )
                                                .child(
                                                    div()
                                                        .text_size(px(10.5))
                                                        .line_height(px(15.))
                                                        .text_color(theme::muted())
                                                        .child("Jaga transisi warna halus sebagai gradasi SVG."),
                                                ),
                                        )
                                        .child(
                                            Switch::new("grad-toggle")
                                                .checked(s.gradients)
                                                .accessibility_label("Deteksi gradasi")
                                                .on_change(cx.listener(|this, checked: &bool, _, cx| {
                                                    this.toggle_gradients(*checked, cx)
                                                })),
                                        ),
                                )
                                .child(
                                    div()
                                        .pt(px(6.))
                                        .flex()
                                        .flex_col()
                                        .gap(px(5.))
                                        .child(
                                            div()
                                                .text_size(px(12.))
                                                .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                                .text_color(theme::ink())
                                                .child("Gabung warna mirip"),
                                        )
                                        .child(
                                            div()
                                                .flex()
                                                .gap(px(3.))
                                                .p(px(3.))
                                                .rounded(px(10.))
                                                .bg(theme::paper_2())
                                                .children(ColorMerge::ALL.iter().copied().map(|cm| {
                                                    let active = s.color_merge == cm;
                                                    div()
                                                        .id(ElementId::Name(format!("cm-{}", cm.label()).into()))
                                                        .cursor_pointer()
                                                        .flex_1()
                                                        .py(px(5.))
                                                        .rounded(px(7.))
                                                        .bg(if active { theme::ink() } else { rgba(0x00000000) })
                                                        .flex()
                                                        .items_center()
                                                        .justify_center()
                                                        .text_size(px(10.5))
                                                        .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                                        .text_color(if active { theme::paper() } else { theme::muted() })
                                                        .on_click(cx.listener(move |this, _, _, cx| this.set_color_merge(cm, cx)))
                                                        .child(cm.label())
                                                })),
                                        )
                                        .child(
                                            div()
                                                .text_size(px(10.))
                                                .line_height(px(14.))
                                                .text_color(theme::muted())
                                                .child(match s.color_merge {
                                                    ColorMerge::Ringan => "Jaga bayangan lembut & detail gradasi.",
                                                    ColorMerge::Sedang => "Seimbang: hapus belang & seam tipis di 1 wilayah tinta.",
                                                    ColorMerge::Maksimal => "Flat bersih ala stiker/sablon (serap bayangan senada hingga ~44%).",
                                                }),
                                        ),
                                )
                            })
                            // Centerline stroke toggle (B&W / Line art)
                            .when(is_bw, |d| {
                                d.child(
                                    div()
                                        .pt(px(2.))
                                        .flex()
                                        .items_start()
                                        .justify_between()
                                        .gap(px(12.))
                                        .child(
                                            div()
                                                .flex_1()
                                                .flex()
                                                .flex_col()
                                                .gap(px(2.))
                                                .child(
                                                    div()
                                                        .text_size(px(12.))
                                                        .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                                        .text_color(theme::ink())
                                                        .child("Garis tengah (Stroke)"),
                                                )
                                                .child(
                                                    div()
                                                        .text_size(px(10.5))
                                                        .line_height(px(15.))
                                                        .text_color(theme::muted())
                                                        .child("Ubah garis tipis menjadi path stroke tunggal siap edit."),
                                                ),
                                        )
                                        .child(
                                            Switch::new("centerline-toggle")
                                                .checked(s.centerline)
                                                .accessibility_label("Garis tengah")
                                                .on_change(cx.listener(|this, checked: &bool, _, cx| {
                                                    this.toggle_centerline(*checked, cx)
                                                })),
                                        ),
                                )
                            })
                            // Remove background toggle
                            .child(
                                div()
                                    .pt(px(4.))
                                    .flex()
                                    .items_start()
                                    .justify_between()
                                    .gap(px(12.))
                                    .child(
                                        div()
                                            .flex_1()
                                            .flex()
                                            .flex_col()
                                            .gap(px(3.))
                                            .child(
                                                div()
                                                    .text_size(px(12.))
                                                    .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                                    .text_color(theme::ink())
                                                    .child("Hapus latar belakang"),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(10.5))
                                                    .line_height(px(15.5))
                                                    .text_color(theme::muted())
                                                    .child(bg_desc),
                                            ),
                                    )
                                    .child(
                                        Switch::new("bg-toggle")
                                            .checked(s.remove_bg)
                                            .accessibility_label("Hapus latar belakang")
                                            .on_change(cx.listener(|this, checked: &bool, _, cx| {
                                                this.toggle_remove_bg(*checked, cx)
                                            })),
                                    ),
                            )
                            // Tolerance slider
                            .when(show_tol, |d| {
                                d.child(slider_field(
                                    "Toleransi latar",
                                    s.tol.to_string(),
                                    &self.tol_slider,
                                ))
                            })
                            // Separator
                            .child(div().h(px(1.)).bg(theme::line()))
                            // AI preprocessing (ONNX local)
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .gap(px(8.))
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .justify_between()
                                            .child(
                                                div()
                                                    .text_size(px(12.))
                                                    .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                                    .text_color(theme::ink())
                                                    .child("Peningkat AI (lokal)"),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(10.))
                                                    .font_features(theme::tabular_nums())
                                                    .text_color(if self.ai_models_ready > 0 || self.ai_custom_model.is_some() {
                                                        theme::status_green()
                                                    } else {
                                                        theme::orange()
                                                    })
                                                    .child(format!("{}/{} model", self.ai_models_ready, self.ai_models_total)),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .p(px(3.))
                                            .rounded(px(11.))
                                            .bg(theme::paper_2())
                                            .border_1()
                                            .border_color(theme::line())
                                            .flex()
                                            .flex_col()
                                            .gap(px(3.))
                                            .child(
                                                div()
                                                    .flex()
                                                    .gap(px(3.))
                                                    .children(
                                                        [
                                                            AiEnhanceMode::Auto,
                                                            AiEnhanceMode::Off,
                                                            AiEnhanceMode::SpanArt,
                                                        ]
                                                        .into_iter()
                                                        .map(|m| {
                                                            let active = self.ai_mode == m;
                                                            div()
                                                                .id(ElementId::Name(format!("ai-{}", m.label()).into()))
                                                                .cursor_pointer()
                                                                .flex_1()
                                                                .py(px(6.))
                                                                .rounded(px(8.))
                                                                .bg(if active { theme::ink() } else { rgba(0x00000000) })
                                                                .flex()
                                                                .items_center()
                                                                .justify_center()
                                                                .text_size(px(10.5))
                                                                .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                                                .text_color(if active { theme::paper() } else { theme::muted() })
                                                                .on_click(cx.listener(move |this, _, _, cx| this.set_ai_mode(m, cx)))
                                                                .child(m.label())
                                                        }),
                                                    ),
                                            )
                                            .child(
                                                div()
                                                    .flex()
                                                    .gap(px(3.))
                                                    .children(
                                                        [
                                                            AiEnhanceMode::SpanPhoto,
                                                            AiEnhanceMode::RestoreLogo,
                                                            AiEnhanceMode::Custom,
                                                        ]
                                                        .into_iter()
                                                        .map(|m| {
                                                            let active = self.ai_mode == m;
                                                            div()
                                                                .id(ElementId::Name(format!("ai-{}", m.label()).into()))
                                                                .cursor_pointer()
                                                                .flex_1()
                                                                .py(px(6.))
                                                                .rounded(px(8.))
                                                                .bg(if active { theme::ink() } else { rgba(0x00000000) })
                                                                .flex()
                                                                .items_center()
                                                                .justify_center()
                                                                .text_size(px(10.5))
                                                                .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                                                .text_color(if active { theme::paper() } else { theme::muted() })
                                                                .on_click(cx.listener(move |this, _, _, cx| this.set_ai_mode(m, cx)))
                                                                .child(m.label())
                                                        }),
                                                    ),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(10.))
                                            .line_height(px(14.5))
                                            .text_color(theme::muted())
                                            .child(match self.ai_mode {
                                                AiEnhanceMode::Auto => "Smart Engine: profil gambar otomatis (penajaman 2× selektif, pisah Tinta + Warna via InkFlat, gradasi otomatis).".to_string(),
                                                AiEnhanceMode::Off => "Lewati AI untuk gambar yang sudah tajam.".to_string(),
                                                AiEnhanceMode::SpanArt => "SPAN 2× (2x_ModernSpanimationV1, ~2–4 MB): tajamkan tepi logo & ilustrasi flat tanpa halo.".to_string(),
                                                AiEnhanceMode::SpanPhoto => "SPAN 2× (2x_NomosUni_span_multijpg, ~2–4 MB): bersihkan artefak JPEG & noise umum.".to_string(),
                                                AiEnhanceMode::RestoreLogo => "Logolabs restorer 1× (restorer.onnx, FP16/FP32): pulihkan logo/flat-art pada resolusi asli.".to_string(),
                                                AiEnhanceMode::Custom => match &self.ai_custom_model {
                                                    Some(p) => format!(
                                                        "Model kustom: {} (FP16/FP32, skala otomatis).",
                                                        p.file_name().and_then(|n| n.to_str()).unwrap_or("custom.onnx")
                                                    ),
                                                    None => "Pilih file .onnx kustom (SPAN / Compact / Real-ESRGAN / custom).".to_string(),
                                                },
                                            }),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .justify_between()
                                            .gap(px(8.))
                                            .child(
                                                div()
                                                    .id("ai-pick-custom")
                                                    .cursor_pointer()
                                                    .px(px(9.))
                                                    .py(px(5.))
                                                    .rounded(px(8.))
                                                    .bg(theme::paper_2())
                                                    .border_1()
                                                    .border_color(theme::line())
                                                    .hover(|st| st.bg(theme::paper_3()))
                                                    .text_size(px(10.))
                                                    .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                                    .text_color(theme::ink())
                                                    .on_click(cx.listener(|this, _, _, cx| this.open_custom_model_dialog(cx)))
                                                    .child("Pilih model .onnx…"),
                                            )
                                            .when_some(self.ai_last_info.clone(), |d, info| {
                                                d.child(
                                                    div()
                                                        .flex_1()
                                                        .truncate()
                                                        .text_right()
                                                        .text_size(px(9.5))
                                                        .text_color(theme::status_green())
                                                        .child(info),
                                                )
                                            }),
                                    )
                                    .child(
                                        div()
                                            .pt(px(2.))
                                            .flex()
                                            .items_start()
                                            .justify_between()
                                            .gap(px(12.))
                                            .child(
                                                div()
                                                    .flex_1()
                                                    .flex()
                                                    .flex_col()
                                                    .gap(px(2.))
                                                    .child(
                                                        div()
                                                            .text_size(px(11.5))
                                                            .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                                            .text_color(theme::ink())
                                                            .child("Hapus latar AI (BiRefNet / ISNet / u2netp)"),
                                                    )
                                                    .child(
                                                        div()
                                                            .text_size(px(10.))
                                                            .line_height(px(14.))
                                                            .text_color(theme::muted())
                                                            .child("Pisahkan objek utama dari latar foto kompleks dengan dekontaminasi tepi."),
                                                    ),
                                            )
                                            .child(
                                                Switch::new("ai-bg-toggle")
                                                    .checked(self.ai_remove_bg)
                                                    .accessibility_label("Hapus latar AI")
                                                    .on_change(cx.listener(|this, checked: &bool, _, cx| {
                                                        this.toggle_ai_remove_bg(*checked, cx)
                                                    })),
                                            ),
                                    ),
                            ),
                    )
                    // Privacy note
                    .child(
                        div()
                            .p(px(11.))
                            .rounded(px(12.))
                            .bg(rgba(0x1718120d))
                            .flex()
                            .items_start()
                            .gap(px(9.))
                            .child(
                                Icon::new(AssetIcon::Lock)
                                    .size(px(14.))
                                    .text_color(theme::ink()),
                            )
                            .child(
                                div()
                                    .flex_1()
                                    .text_size(px(10.5))
                                    .line_height(px(16.))
                                    .text_color(theme::muted())
                                    .child("Mesin penjiplak Rust berjalan langsung di komputermu. Gambar tidak pernah diunggah ke server."),
                            ),
                    ),
            )
            .into_any_element()
    }

    fn render_workspace(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex_1()
            .h_full()
            .min_w_0()
            .bg(theme::ink())
            .flex()
            .flex_col()
            .child(self.render_toolbar(cx))
            .child(self.render_stage(window, cx))
            .child(self.render_resultbar(cx))
    }

    fn render_toolbar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let zoom_pct = format!("{}%", (self.zoom * 100.0).round() as u32);
        let can_zoom_out = self.zoom > ZOOM_STEPS[0] + 1e-4;
        let can_zoom_in = self.zoom < ZOOM_STEPS[ZOOM_STEPS.len() - 1] - 1e-4;

        div()
            .flex_none()
            .h(px(TOOLBAR_HEIGHT))
            .px(px(22.))
            .bg(theme::ink_toolbar())
            .border_b_1()
            .border_color(theme::dark_line())
            .flex()
            .items_center()
            .justify_between()
            .child(
                div()
                    .p(px(3.))
                    .rounded(px(11.))
                    .bg(theme::dark_surface())
                    .border_1()
                    .border_color(theme::dark_line())
                    .flex()
                    .gap(px(2.))
                    .children([
                        (ViewMode::Vector, "Vektor", AssetIcon::Spline),
                        (ViewMode::Original, "Asli", AssetIcon::Image),
                        (ViewMode::Compare, "Banding", AssetIcon::ArrowLeftRight),
                    ].into_iter().map(|(mode, label, icon)| {
                        let active = self.view == mode;
                        div()
                            .id(ElementId::Name(format!("view-{label}").into()))
                            .cursor_pointer()
                            .px(px(13.))
                            .py(px(6.))
                            .rounded(px(8.))
                            .bg(if active { theme::paper() } else { rgba(0x00000000) })
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.view = mode;
                                cx.notify();
                            }))
                            .child(Icon::new(icon).size(px(13.)).text_color(if active {
                                theme::ink()
                            } else {
                                theme::dark_muted()
                            }))
                            .child(
                                div()
                                    .text_size(px(11.5))
                                    .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                    .text_color(if active {
                                        theme::ink()
                                    } else {
                                        theme::dark_muted()
                                    })
                                    .child(label),
                            )
                    })),
            )
            .child(
                div()
                    .p(px(3.))
                    .rounded(px(11.))
                    .bg(theme::dark_surface())
                    .border_1()
                    .border_color(theme::dark_line())
                    .flex()
                    .items_center()
                    .gap(px(2.))
                    .child({
                        let active = self.canvas_tool == CanvasTool::Eyedropper;
                        div()
                            .id("tool-pipet")
                            .cursor_pointer()
                            .px(px(10.))
                            .py(px(6.))
                            .rounded(px(8.))
                            .bg(if active { theme::orange() } else { rgba(0x00000000) })
                            .text_size(px(11.))
                            .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                            .text_color(if active { theme::orange_ink() } else { theme::dark_muted() })
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.view = ViewMode::Vector;
                                this.canvas_tool = if this.canvas_tool == CanvasTool::Eyedropper {
                                    CanvasTool::None
                                } else {
                                    CanvasTool::Eyedropper
                                };
                                cx.notify();
                            }))
                            .child("Pipet")
                    })
                    .child({
                        let active = self.canvas_tool == CanvasTool::PaintWeld;
                        let dot_color = self
                            .picked_color
                            .as_deref()
                            .map(parse_hex_color)
                            .unwrap_or_else(theme::dark_muted);
                        div()
                            .id("tool-paint-weld")
                            .cursor_pointer()
                            .px(px(10.))
                            .py(px(6.))
                            .rounded(px(8.))
                            .bg(if active { theme::orange() } else { rgba(0x00000000) })
                            .flex()
                            .items_center()
                            .gap(px(5.))
                            .text_size(px(11.))
                            .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                            .text_color(if active { theme::orange_ink() } else { theme::dark_muted() })
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.view = ViewMode::Vector;
                                if this.canvas_tool == CanvasTool::PaintWeld {
                                    this.canvas_tool = CanvasTool::None;
                                } else if this.picked_color.is_some() {
                                    this.canvas_tool = CanvasTool::PaintWeld;
                                } else {
                                    this.canvas_tool = CanvasTool::Eyedropper;
                                    this.push_toast(
                                        "Pilih warna dulu (klik objek di kanvas atau palet di bawah)",
                                        ToastKind::Ok,
                                        2000,
                                        cx,
                                    );
                                }
                                cx.notify();
                            }))
                            .child(
                                div()
                                    .size(px(10.))
                                    .rounded_full()
                                    .border_1()
                                    .border_color(if active { theme::ink() } else { rgba(0xf4f0e655) })
                                    .bg(dot_color),
                            )
                            .child("Cat & Weld")
                    })
                    .when(!self.edit_undo_stack.is_empty(), |d| {
                        d.child(
                            div()
                                .id("tool-undo-paint")
                                .cursor_pointer()
                                .px(px(9.))
                                .py(px(6.))
                                .rounded(px(8.))
                                .hover(|s| s.bg(rgba(0xf4f0e61a)))
                                .text_size(px(11.))
                                .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                .text_color(theme::paper())
                                .on_click(cx.listener(|this, _, _, cx| this.undo_paint(cx)))
                                .child("Undo"),
                        )
                    }),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(9.))
                    // Backdrop dots
                    .child(
                        div()
                            .p(px(4.))
                            .rounded(px(10.))
                            .bg(theme::dark_surface())
                            .border_1()
                            .border_color(theme::dark_line())
                            .flex()
                            .items_center()
                            .gap(px(5.))
                            .child(
                                div()
                                    .pl(px(5.))
                                    .pr(px(2.))
                                    .text_size(px(9.))
                                    .font_weight(gpui_kit::FontWeight::MEDIUM)
                                    .text_color(theme::dark_muted())
                                    .child("LATAR"),
                            )
                            .children([
                                (Backdrop::Checker, "checker"),
                                (Backdrop::Light, "light"),
                                (Backdrop::Dark, "dark"),
                            ].into_iter().map(|(bd, name)| {
                                let active = self.backdrop == bd;
                                div()
                                    .id(ElementId::Name(format!("bg-{name}").into()))
                                    .cursor_pointer()
                                    .size(px(20.))
                                    .rounded_full()
                                    .border_2()
                                    .border_color(if active {
                                        theme::orange()
                                    } else {
                                        rgba(0xf4f0e638)
                                    })
                                    .overflow_hidden()
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.backdrop = bd;
                                        cx.notify();
                                    }))
                                    .child(match bd {
                                        Backdrop::Checker => div()
                                            .size_full()
                                            .flex()
                                            .flex_wrap()
                                            .child(div().w_1_2().h_1_2().bg(rgba(0xd8d1c2ff)))
                                            .child(div().w_1_2().h_1_2().bg(rgba(0xf5f0e5ff)))
                                            .child(div().w_1_2().h_1_2().bg(rgba(0xf5f0e5ff)))
                                            .child(div().w_1_2().h_1_2().bg(rgba(0xd8d1c2ff))),
                                        Backdrop::Light => div().size_full().bg(theme::paper()),
                                        Backdrop::Dark => div().size_full().bg(theme::ink_dark_dot()),
                                    })
                            })),
                    )
                    // Zoom controls
                    .child(
                        div()
                            .p(px(3.))
                            .rounded(px(10.))
                            .bg(theme::dark_surface())
                            .border_1()
                            .border_color(theme::dark_line())
                            .flex()
                            .items_center()
                            .gap(px(2.))
                            .child(
                                div()
                                    .id("zoom-out")
                                    .cursor_pointer()
                                    .size(px(28.))
                                    .rounded(px(7.))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .text_size(px(16.))
                                    .text_color(if can_zoom_out {
                                        theme::paper()
                                    } else {
                                        theme::dark_muted()
                                    })
                                    .when(can_zoom_out, |d| {
                                        d.hover(|s| s.bg(rgba(0xf4f0e61f))).on_click(
                                            cx.listener(|this, _, _, cx| this.step_zoom(-1, cx)),
                                        )
                                    })
                                    .child("−"),
                            )
                            .child(
                                div()
                                    .id("zoom-reset")
                                    .cursor_pointer()
                                    .min_w(px(44.))
                                    .h(px(28.))
                                    .px(px(4.))
                                    .rounded(px(7.))
                                    .hover(|s| s.bg(rgba(0xf4f0e61f)))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .text_size(px(10.))
                                    .font_features(theme::tabular_nums())
                                    .text_color(theme::paper())
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.zoom = 1.0;
                                        cx.notify();
                                    }))
                                    .child(zoom_pct),
                            )
                            .child(
                                div()
                                    .id("zoom-in")
                                    .cursor_pointer()
                                    .size(px(28.))
                                    .rounded(px(7.))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .text_size(px(16.))
                                    .text_color(if can_zoom_in {
                                        theme::paper()
                                    } else {
                                        theme::dark_muted()
                                    })
                                    .when(can_zoom_in, |d| {
                                        d.hover(|s| s.bg(rgba(0xf4f0e61f))).on_click(
                                            cx.listener(|this, _, _, cx| this.step_zoom(1, cx)),
                                        )
                                    })
                                    .child("+"),
                            ),
                    ),
            )
    }

    fn render_stage(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let Some(src) = &self.source else {
            return div().flex_1().into_any_element();
        };
        let vp = window.viewport_size();
        let stage_w = (f32::from(vp.width) - SIDEBAR_WIDTH).max(200.0);
        let stage_h = (f32::from(vp.height) - TITLEBAR_HEIGHT - TOPBAR_HEIGHT - TOOLBAR_HEIGHT - RESULTBAR_HEIGHT).max(160.0);
        let avail_w = (stage_w - STAGE_PADDING * 2.0).max(60.0);
        let avail_h = (stage_h - STAGE_PADDING * 2.0).max(60.0);
        let aspect = (src.width as f32) / (src.height.max(1) as f32);
        let (fit_w, fit_h) = if avail_w / aspect <= avail_h {
            (avail_w, avail_w / aspect)
        } else {
            (avail_h * aspect, avail_h)
        };
        let board_w = (fit_w * self.zoom).floor().max(20.0);
        let board_h = (fit_h * self.zoom).floor().max(20.0);
        // Track artboard bounds inside viewport so compare-drag and paint/pick map accurately.
        self.last_artboard_origin_x = SIDEBAR_WIDTH + ((stage_w - board_w) / 2.0).max(STAGE_PADDING);
        self.last_artboard_origin_y = TITLEBAR_HEIGHT
            + TOPBAR_HEIGHT
            + TOOLBAR_HEIGHT
            + ((stage_h - board_h) / 2.0).max(STAGE_PADDING);
        self.last_artboard_width = board_w;
        self.last_artboard_height = board_h;

        let orig_img = src.preview.clone();
        let vec_img = self.result.as_ref().map(|r| r.image.clone());
        let show_veil = self.tracing && self.result.is_none() && self.trace_error.is_none();
        let compare_mode = self.view == ViewMode::Compare && vec_img.is_some();
        let paint_mode = self.view == ViewMode::Vector
            && vec_img.is_some()
            && self.canvas_tool != CanvasTool::None;
        let split_x = (board_w * self.compare_pos).round();

        let backdrop_bg = match self.backdrop {
            Backdrop::Checker => rgba(0xf8f5eeff),
            Backdrop::Light => theme::paper(),
            Backdrop::Dark => theme::ink_dark_board(),
        };

        let mut artboard = div()
            .id("artboard")
            .relative()
            .flex_none()
            .w(px(board_w))
            .h(px(board_h))
            .rounded(px(4.))
            .overflow_hidden()
            .border_1()
            .border_color(if paint_mode { theme::orange() } else { theme::dark_line() })
            .bg(backdrop_bg);

        if compare_mode {
            artboard = artboard.on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, ev: &MouseDownEvent, _, cx| {
                    this.compare_dragging = true;
                    this.update_compare_from_x(f32::from(ev.position.x), cx);
                }),
            );
        } else if paint_mode {
            artboard = artboard.cursor_pointer().on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, ev: &MouseDownEvent, _, cx| {
                    this.handle_artboard_paint_click(
                        f32::from(ev.position.x),
                        f32::from(ev.position.y),
                        cx,
                    );
                }),
            );
        }

        // Checkerboard background when selected
        if self.backdrop == Backdrop::Checker {
            artboard = artboard.child(render_checkerboard(board_w, board_h));
        }

        // Layer stack
        match self.view {
            ViewMode::Vector => {
                if let Some(v) = vec_img {
                    artboard = artboard.child(
                        div()
                            .absolute()
                            .inset_0()
                            .child(img(v).size_full().object_fit(ObjectFit::Fill)),
                    );
                }
            }
            ViewMode::Original => {
                artboard = artboard.child(
                    div()
                        .absolute()
                        .inset_0()
                        .child(img(orig_img).size_full().object_fit(ObjectFit::Fill)),
                );
            }
            ViewMode::Compare => {
                if let Some(v) = vec_img {
                    artboard = artboard
                        .child(
                            div()
                                .absolute()
                                .inset_0()
                                .child(img(v).size_full().object_fit(ObjectFit::Fill)),
                        )
                        .child(
                            div()
                                .absolute()
                                .top_0()
                                .left_0()
                                .w(px(split_x))
                                .h(px(board_h))
                                .overflow_hidden()
                                .child(
                                    img(orig_img)
                                        .flex_none()
                                        .w(px(board_w))
                                        .h(px(board_h))
                                        .object_fit(ObjectFit::Fill),
                                ),
                        )
                        // Divider line + grip
                        .child(
                            div()
                                .absolute()
                                .top_0()
                                .bottom_0()
                                .left(px(split_x - 1.0))
                                .w(px(2.))
                                .bg(theme::paper()),
                        )
                        .child(
                            div()
                                .absolute()
                                .top(px((board_h / 2.0) - 19.0))
                                .left(px(split_x - 19.0))
                                .size(px(38.))
                                .rounded_full()
                                .bg(theme::paper())
                                .border_1()
                                .border_color(theme::line())
                                .flex()
                                .items_center()
                                .justify_center()
                                .child(
                                    Icon::new(AssetIcon::ArrowLeftRight)
                                        .size(px(15.))
                                        .text_color(theme::ink()),
                                ),
                        )
                        .child(compare_tag("ASLI", true))
                        .child(compare_tag("VEKTOR", false));
                } else {
                    artboard = artboard.child(
                        div()
                            .absolute()
                            .inset_0()
                            .child(img(orig_img).size_full().object_fit(ObjectFit::Fill)),
                    );
                }
            }
        }

        div()
            .relative()
            .flex_1()
            .min_h_0()
            .min_w_0()
            .bg(theme::ink_stage())
            .overflow_hidden()
            .child(
                div()
                    .size_full()
                    .p(px(STAGE_PADDING))
                    .flex()
                    .items_center()
                    .justify_center()
                    .child(artboard),
            )
            // Floating tracing pill
            .when(self.tracing, |d| {
                d.child(
                    div()
                        .absolute()
                        .top(px(16.))
                        .left_0()
                        .right_0()
                        .flex()
                        .justify_center()
                        .child(
                            div()
                                .px(px(14.))
                                .py(px(7.))
                                .rounded_full()
                                .bg(rgba(0x141510de))
                                .border_1()
                                .border_color(theme::dark_line())
                                .flex()
                                .items_center()
                                .gap(px(8.))
                                .child(Spinner::new().with_size(Size::XSmall).color(theme::orange().into()))
                                .child(
                                    div()
                                        .text_size(px(11.))
                                        .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                        .text_color(theme::paper())
                                        .child(if self.tracing_ai {
                                            "Memproses AI…"
                                        } else {
                                            "Menjiplak bentuk…"
                                        }),
                                ),
                        ),
                )
            })
            // Initial trace veil
            .when(show_veil, |d| {
                d.child(
                    div()
                        .absolute()
                        .inset_0()
                        .bg(rgba(0x15160fa8))
                        .flex()
                        .flex_col()
                        .items_center()
                        .justify_center()
                        .gap(px(10.))
                        .child(Spinner::new().with_size(Size::Large).color(theme::orange().into()))
                        .child(
                            div()
                                .text_size(px(24.))
                                .italic()
                                .text_color(theme::paper())
                                .child(if self.tracing_ai {
                                    "Memproses AI…"
                                } else {
                                    "Menjiplak bentuk…"
                                }),
                        )
                        .child(
                            div()
                                .text_size(px(9.5))
                                .text_color(theme::dark_muted())
                                .child("KUANTISASI WARNA · KONTUR · KURVA BÉZIER"),
                        ),
                )
            })
            // Error overlay
            .when_some(self.trace_error.clone(), |d, err| {
                d.child(
                    div()
                        .absolute()
                        .inset_0()
                        .bg(rgba(0x15160fc4))
                        .flex()
                        .items_center()
                        .justify_center()
                        .p(px(24.))
                        .child(
                            div()
                                .max_w(px(380.))
                                .p(px(24.))
                                .rounded(px(18.))
                                .bg(theme::ink_card())
                                .border_1()
                                .border_color(theme::dark_line())
                                .flex()
                                .flex_col()
                                .items_center()
                                .gap(px(10.))
                                .child(
                                    div()
                                        .size(px(42.))
                                        .rounded_full()
                                        .bg(rgba(0xff5b2e29))
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .child(
                                            Icon::new(IconName::TriangleAlert)
                                                .size(px(19.))
                                                .text_color(theme::orange()),
                                        ),
                                )
                                .child(
                                    div()
                                        .text_size(px(15.5))
                                        .font_weight(gpui_kit::FontWeight::BOLD)
                                        .text_color(theme::paper())
                                        .child("Belum bisa dijiplak"),
                                )
                                .child(
                                    div()
                                        .text_size(px(12.))
                                        .line_height(px(19.))
                                        .text_color(theme::dark_muted())
                                        .child(err),
                                ),
                        ),
                )
            })
            .into_any_element()
    }

    fn render_resultbar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let ready = self.result.is_some() && !self.tracing;
        let (colors_txt, shapes_txt, time_txt, size_txt) = if let Some(res) = &self.result {
            let m = &res.output;
            let shapes = if m.shapes >= 1000 {
                format!("{:.1}k", m.shapes as f32 / 1000.0)
            } else {
                m.shapes.to_string()
            };
            (
                m.colors.to_string(),
                shapes,
                res.elapsed_ms.to_string(),
                format_bytes(m.bytes),
            )
        } else {
            ("–".into(), "–".into(), "–".into(), "–".into())
        };

        let swatches: Vec<_> = if let Some(res) = &self.result {
            let mut items = Vec::new();
            if res.output.transparent {
                items.push(
                    div()
                        .id("swatch-transparent")
                        .size(px(22.))
                        .rounded(px(7.))
                        .border_2()
                        .border_color(rgba(0xf4f0e633))
                        .overflow_hidden()
                        .flex()
                        .flex_wrap()
                        .child(div().w_1_2().h_1_2().bg(rgba(0xd8d1c2ff)))
                        .child(div().w_1_2().h_1_2().bg(rgba(0xf5f0e5ff)))
                        .child(div().w_1_2().h_1_2().bg(rgba(0xf5f0e5ff)))
                        .child(div().w_1_2().h_1_2().bg(rgba(0xd8d1c2ff)))
                        .into_any_element(),
                );
            }
            for (idx, sw) in res.output.palette.iter().take(18).enumerate() {
                let hex = sw.hex.clone();
                let is_picked = self
                    .picked_color
                    .as_deref()
                    .map(|p| p.eq_ignore_ascii_case(&hex))
                    .unwrap_or(false);
                let color = parse_hex_color(&hex);
                items.push(
                    div()
                        .id(ElementId::Name(format!("sw-{idx}").into()))
                        .cursor_pointer()
                        .size(px(22.))
                        .rounded_full()
                        .border_2()
                        .border_color(if is_picked {
                            theme::orange()
                        } else {
                            rgba(0xf4f0e633)
                        })
                        .hover(|s| s.border_color(theme::paper()))
                        .bg(color)
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.picked_color = Some(hex.clone());
                            if this.canvas_tool == CanvasTool::Eyedropper {
                                this.canvas_tool = CanvasTool::PaintWeld;
                            }
                            cx.write_to_clipboard(ClipboardItem::new_string(hex.clone()));
                            this.push_toast(
                                format!("Warna {hex} dipilih & disalin (klik 'Cat & Weld' untuk tuang)"),
                                ToastKind::Ok,
                                2000,
                                cx,
                            );
                            cx.notify();
                        }))
                        .into_any_element(),
                );
            }
            items
        } else {
            vec![
                div()
                    .size(px(22.))
                    .rounded_full()
                    .border_2()
                    .border_dashed()
                    .border_color(rgba(0xf4f0e633))
                    .into_any_element(),
            ]
        };

        div()
            .flex_none()
            .h(px(RESULTBAR_HEIGHT))
            .px(px(22.))
            .bg(theme::ink_resultbar())
            .border_t_1()
            .border_color(theme::dark_line())
            .flex()
            .items_center()
            .justify_between()
            .gap(px(18.))
            // Palette
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(10.))
                    .min_w_0()
                    .flex_1()
                    .child(
                        div()
                            .flex_none()
                            .text_size(px(9.5))
                            .font_weight(gpui_kit::FontWeight::MEDIUM)
                            .text_color(theme::dark_muted())
                            .child("PALET"),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .overflow_hidden()
                            .children(swatches),
                    ),
            )
            // Stats
            .child(
                div()
                    .flex_none()
                    .flex()
                    .items_center()
                    .child(stat_cell(colors_txt, "warna", true))
                    .child(stat_cell(shapes_txt, "bentuk", false))
                    .child(stat_cell(time_txt, "ms", false))
                    .child(stat_cell(size_txt, "SVG", false)),
            )
            // Export buttons
            .child(
                div()
                    .flex_none()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .child(
                        div()
                            .id("copy-svg-btn")
                            .h(px(40.))
                            .px(px(14.))
                            .rounded(px(11.))
                            .border_1()
                            .border_color(rgba(0xf4f0e633))
                            .flex()
                            .items_center()
                            .gap(px(7.))
                            .opacity(if ready { 1.0 } else { 0.4 })
                            .when(ready, |d| {
                                d.cursor_pointer()
                                    .hover(|s| s.bg(rgba(0xf4f0e614)).border_color(rgba(0xf4f0e65c)))
                                    .on_click(cx.listener(|this, _, _, cx| this.copy_svg(cx)))
                            })
                            .child(
                                Icon::new(if self.copied_svg {
                                    IconName::Check
                                } else {
                                    IconName::Copy
                                })
                                .size(px(15.))
                                .text_color(if self.copied_svg {
                                    theme::lime()
                                } else {
                                    theme::paper()
                                }),
                            )
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .font_weight(gpui_kit::FontWeight::BOLD)
                                    .text_color(theme::paper())
                                    .child(if self.copied_svg {
                                        "Tersalin!"
                                    } else {
                                        "Salin SVG"
                                    }),
                            ),
                    )
                    .child(
                        div()
                            .id("save-svg-btn")
                            .h(px(40.))
                            .px(px(16.))
                            .rounded(px(11.))
                            .bg(theme::orange())
                            .flex()
                            .items_center()
                            .gap(px(7.))
                            .opacity(if ready { 1.0 } else { 0.4 })
                            .when(ready, |d| {
                                d.cursor_pointer()
                                    .hover(|s| s.bg(theme::orange_hover()))
                                    .on_click(cx.listener(|this, _, _, cx| this.save_svg(cx)))
                            })
                            .child(
                                Icon::new(AssetIcon::Download)
                                    .size(px(15.))
                                    .text_color(theme::orange_ink()),
                            )
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .font_weight(gpui_kit::FontWeight::BOLD)
                                    .text_color(theme::orange_ink())
                                    .child("Simpan SVG"),
                            ),
                    ),
            )
    }

    fn render_toasts(&self) -> impl IntoElement {
        div()
            .absolute()
            .left_0()
            .right_0()
            .bottom(px(24.))
            .flex()
            .flex_col()
            .items_center()
            .gap(px(8.))
            .children(self.toasts.iter().map(|t| {
                let (icon, color) = match t.kind {
                    ToastKind::Ok => (IconName::Check, theme::lime()),
                    ToastKind::Error => (IconName::CircleAlert, theme::orange()),
                };
                div()
                    .px(px(15.))
                    .py(px(10.))
                    .rounded(px(12.))
                    .bg(theme::ink())
                    .border_1()
                    .border_color(theme::dark_line())
                    .flex()
                    .items_center()
                    .gap(px(9.))
                    .child(Icon::new(icon).size(px(15.)).text_color(color))
                    .child(
                        div()
                            .text_size(px(12.))
                            .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                            .text_color(theme::paper())
                            .child(t.text.clone()),
                    )
            }))
    }
}

impl Render for VectorAnythingApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let has_source = self.source.is_some();
        let main_content = if has_source {
            div()
                .flex_1()
                .min_h_0()
                .w_full()
                .flex()
                .child(self.render_sidebar(cx))
                .child(self.render_workspace(window, cx))
                .into_any_element()
        } else {
            self.render_hero(cx).into_any_element()
        };

        div()
            .key_context("VectorAnythingApp")
            .track_focus(&self.focus_handle)
            .on_action(cx.listener(|this, _: &PasteImage, _, cx| this.handle_paste(cx)))
            .on_action(cx.listener(|this, _: &SaveSvg, _, cx| this.save_svg(cx)))
            .on_action(cx.listener(|this, _: &CopySvg, _, cx| this.copy_svg(cx)))
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _, cx| {
                if let Some(first) = paths.0.first() {
                    let p = first.clone();
                    this.load_path(&p, cx);
                }
            }))
            .on_mouse_move(cx.listener(|this, ev: &MouseMoveEvent, _, cx| {
                if this.compare_dragging {
                    this.update_compare_from_x(f32::from(ev.position.x), cx);
                }
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, _: &MouseUpEvent, _, _| {
                    this.compare_dragging = false;
                }),
            )
            .relative()
            .size_full()
            .bg(theme::paper())
            .flex()
            .flex_col()
            .overflow_hidden()
            .child(self.render_title_bar(window, cx))
            .child(self.render_topbar(cx))
            .child(main_content)
            .when(!self.toasts.is_empty(), |d| d.child(self.render_toasts()))
    }
}

#[derive(Clone, Copy)]
enum SliderField {
    Colors,
    Threshold,
    Detail,
    Smoothing,
    Tol,
}

fn bind_slider(
    entity: &Entity<SliderState>,
    window: &mut Window,
    cx: &mut Context<VectorAnythingApp>,
    field: SliderField,
) -> Subscription {
    cx.subscribe_in(entity, window, move |this, _, event: &SliderEvent, _, cx| match event {
        SliderEvent::Change(val) => this.apply_slider(field, val.start(), false, cx),
        SliderEvent::Release(val) => this.apply_slider(field, val.start(), true, cx),
    })
}

fn section_head(
    eyebrow: &'static str,
    action_label: &'static str,
    action_id: &'static str,
    on_click: impl Fn(&gpui_kit::ClickEvent, &mut Window, &mut App) + 'static,
) -> impl IntoElement {
    div()
        .flex()
        .items_center()
        .justify_between()
        .child(
            div()
                .text_size(px(10.))
                .font_weight(gpui_kit::FontWeight::BOLD)
                .text_color(theme::muted())
                .child(eyebrow),
        )
        .child(
            div()
                .id(action_id)
                .cursor_pointer()
                .text_size(px(11.5))
                .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                .text_color(theme::ink())
                .hover(|s| s.text_color(theme::orange()))
                .on_click(on_click)
                .child(action_label),
        )
}

fn slider_field(label: &'static str, value: String, state: &Entity<SliderState>) -> impl IntoElement {
    div()
        .flex()
        .flex_col()
        .gap(px(5.))
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_size(px(12.))
                        .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                        .text_color(theme::ink())
                        .child(label),
                )
                .child(
                    div()
                        .px(px(7.))
                        .py(px(2.))
                        .rounded(px(6.))
                        .bg(theme::surface())
                        .border_1()
                        .border_color(theme::line())
                        .text_size(px(10.))
                        .font_features(theme::tabular_nums())
                        .text_color(theme::ink())
                        .child(value),
                ),
        )
        .child(Slider::new(state))
}

fn stat_cell(value: String, label: &'static str, first: bool) -> impl IntoElement {
    div()
        .px(px(11.))
        .when(!first, |d| d.border_l_1().border_color(theme::dark_line()))
        .flex()
        .items_baseline()
        .gap(px(4.))
        .child(
            div()
                .text_size(px(11.5))
                .font_weight(gpui_kit::FontWeight::MEDIUM)
                .font_features(theme::tabular_nums())
                .text_color(theme::paper())
                .child(value),
        )
        .child(
            div()
                .text_size(px(10.))
                .text_color(theme::dark_muted())
                .child(label),
        )
}

fn compare_tag(label: &'static str, left: bool) -> impl IntoElement {
    div()
        .absolute()
        .top(px(12.))
        .when(left, |d| d.left(px(12.)))
        .when(!left, |d| d.right(px(12.)))
        .px(px(9.))
        .py(px(4.))
        .rounded_full()
        .bg(rgba(0x171812cc))
        .text_size(px(9.))
        .font_weight(gpui_kit::FontWeight::MEDIUM)
        .text_color(theme::paper())
        .child(label)
}

/// Generates a lightweight tiled checkerboard under transparent previews.
fn render_checkerboard(width: f32, height: f32) -> impl IntoElement {
    // ponytail: capped to 36x28 grid cells so large zoomed boards stay instant; upgrade to a repeating shader/image if ultra-dense checker is needed.
    let tile = 20.0f32.max(width / 36.0).max(height / 28.0);
    let cols = (width / tile).ceil() as usize;
    let rows = (height / tile).ceil() as usize;
    div()
        .absolute()
        .inset_0()
        .flex()
        .flex_col()
        .children((0..rows).map(move |r| {
            div()
                .flex_none()
                .h(px(tile))
                .w(px(width))
                .flex()
                .children((0..cols).map(move |c| {
                    let dark = (r + c) % 2 == 0;
                    div().flex_none().w(px(tile)).h(px(tile)).bg(if dark {
                        rgba(0xdfd8c9ff)
                    } else {
                        rgba(0xf8f5eeff)
                    })
                }))
        }))
}

fn detect_format(name: &str) -> Option<ImageFormat> {
    let ext = Path::new(name)
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())?;
    match ext.as_str() {
        "png" => Some(ImageFormat::Png),
        "jpg" | "jpeg" => Some(ImageFormat::Jpeg),
        "webp" => Some(ImageFormat::Webp),
        "gif" => Some(ImageFormat::Gif),
        "bmp" => Some(ImageFormat::Bmp),
        "svg" => Some(ImageFormat::Svg),
        _ => None,
    }
}

fn extract_rgba_from_render_image(img: &Arc<RenderImage>) -> Option<(Vec<u8>, u32, u32)> {
    let bgra = img.as_bytes(0)?;
    let sz = img.size(0);
    let w = u32::try_from(sz.width.0).ok()?;
    let h = u32::try_from(sz.height.0).ok()?;
    if w == 0 || h == 0 {
        return None;
    }
    let mut rgba = bgra.to_vec();
    for px in rgba.chunks_exact_mut(4) {
        px.swap(0, 2);
    }
    Some((rgba, w, h))
}

fn decode_source_rgba(
    raw_bytes: &[u8],
    format: ImageFormat,
    svg_rgba: Option<(Vec<u8>, u32, u32)>,
) -> Result<(Vec<u8>, u32, u32), String> {
    if matches!(format, ImageFormat::Svg) {
        return svg_rgba.ok_or_else(|| "Gambar SVG gagal dibaca.".to_string());
    }
    let decoded = image::load_from_memory(raw_bytes)
        .map_err(|_| "Gambar tidak bisa diproses. Coba file lain.".to_string())?;
    let w = decoded.width();
    let h = decoded.height();
    if w == 0 || h == 0 {
        return Err("Dimensi gambar tidak valid.".into());
    }
    Ok((decoded.into_rgba8().into_raw(), w, h))
}

fn fit_rgba_to_detail(
    rgba: Vec<u8>,
    w: u32,
    h: u32,
    detail: u32,
    upscale_small: bool,
) -> Result<(Vec<u8>, u32, u32), String> {
    let (mut tw, mut th) = target_dimensions(w, h, detail);
    if tw == 0 || th == 0 {
        return Err("Dimensi gambar tidak valid.".into());
    }
    // When AI already enhanced the image cleanly, avoid blurring it back with CatmullRom upscaling;
    // only downscale if the AI output exceeds the target budget for the chosen detail level.
    if !upscale_small && tw > w && th > h {
        tw = w;
        th = h;
    }
    if w == tw && h == th {
        return Ok((rgba, w, h));
    }
    let buf = image::RgbaImage::from_raw(w, h, rgba)
        .ok_or_else(|| "Data piksel tidak valid.".to_string())?;
    let resized = image::imageops::resize(&buf, tw, th, FilterType::CatmullRom);
    Ok((resized.into_raw(), tw, th))
}

fn prepare_pixels(
    raw_bytes: &[u8],
    _src_w: u32,
    _src_h: u32,
    format: ImageFormat,
    svg_rgba: Option<(Vec<u8>, u32, u32)>,
    detail: u32,
) -> Result<(Vec<u8>, u32, u32), String> {
    let (rgba, w, h) = decode_source_rgba(raw_bytes, format, svg_rgba)?;
    fit_rgba_to_detail(rgba, w, h, detail, true)
}

#[cfg(feature = "enhance")]
fn count_ai_models() -> (usize, usize) {
    let statuses = enhance::Enhancer::default().statuses();
    let total = statuses.len();
    let ready = statuses.into_iter().filter(|s| s.available).count();
    (ready, total)
}

#[cfg(not(feature = "enhance"))]
fn count_ai_models() -> (usize, usize) {
    (0, 4)
}

#[cfg(feature = "enhance")]
fn first_custom_ai_model() -> Option<PathBuf> {
    enhance::Enhancer::default().custom_models().into_iter().next()
}

#[cfg(not(feature = "enhance"))]
fn first_custom_ai_model() -> Option<PathBuf> {
    None
}

#[cfg(feature = "enhance")]
fn max_input_side_for_path(model_path: &Path, default_scale: u32) -> u32 {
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
fn cap_rgba_max_side(rgba: Vec<u8>, w: u32, h: u32, max_side: u32) -> Result<(Vec<u8>, u32, u32), String> {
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
fn apply_ai_enhance(
    mut rgba: Vec<u8>,
    mut w: u32,
    mut h: u32,
    mode: AiEnhanceMode,
    custom_model: Option<&Path>,
    remove_bg: bool,
) -> Result<AiEnhanceResult, String> {
    use enhance::{Enhancer, ModelKind};

    let enhancer = Enhancer::default();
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
            }
            if plan.separate_ink_flat {
                let sep = enhancer
                    .separate_ink_flat(&rgba, w, h, plan.clone())
                    .map_err(|e| e.to_string())?;
                active_parts.push(format!("InkFlat 2-layer ({})", sep.backend));
                rgba = sep.flat_rgba;
                ink_rgba = Some(sep.ink_rgba);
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
fn apply_ai_enhance(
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

fn format_bytes(bytes: usize) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        let kb = bytes as f64 / 1024.0;
        if kb >= 100.0 {
            format!("{} KB", kb.round() as u64)
        } else if kb >= 10.0 {
            format!("{kb:.1} KB")
        } else {
            format!("{kb:.2} KB")
        }
    } else {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    }
}

fn slugify(name: &str) -> String {
    let base = Path::new(name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("gambar");
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in base.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "gambar".to_string()
    } else {
        trimmed.to_string()
    }
}

fn parse_hex_color(hex: &str) -> gpui_kit::Rgba {
    let raw = hex.trim().trim_start_matches('#');
    if raw.len() == 6 {
        if let Ok(v) = u32::from_str_radix(raw, 16) {
            return gpui_kit::rgb(v);
        }
    }
    theme::muted()
}

fn default_save_dir() -> PathBuf {
    std::env::var_os("USERPROFILE")
        .map(PathBuf::from)
        .map(|p| {
            let dl = p.join("Downloads");
            if dl.is_dir() { dl } else { p }
        })
        .unwrap_or_else(|| PathBuf::from("."))
}

// Keep unused SharedString import warning-free if refactored later
#[allow(dead_code)]
fn _shared(_s: &str) -> SharedString {
    "".into()
}
