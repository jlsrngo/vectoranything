mod ai;
mod clipen_engine;
mod export;
mod format;
mod paint_tools;
mod pixels;
mod settings;
mod source;
mod state;
mod tracing;
mod views_chrome;
mod views_clipen;
mod views_hero;
mod views_sidebar;
mod views_workspace;
mod widgets;

use crate::samples::SampleKind;
use crate::theme;
use crate::tracer_client::{
    Preset, TraceSettings, TracerClient,
};
use gpui_kit::component::slider::SliderState;
use gpui_kit::{
    App, AppContext as _, Context, Entity,
    ExternalPaths, FocusHandle, Focusable, Image, ImageFormat, InteractiveElement as _,
    IntoElement, MouseButton, MouseMoveEvent, MouseUpEvent,
    ParentElement as _, Render, RenderImage, Styled as _, Subscription,
    Window, actions, div, prelude::FluentBuilder as _,
};
use std::path::PathBuf;
use std::sync::Arc;

actions!(vectoranything, [PasteImage, SaveSvg, CopySvg]);

const SIDEBAR_WIDTH: f32 = 344.0;
const TITLEBAR_HEIGHT: f32 = 34.0;
const TOPBAR_HEIGHT: f32 = 64.0;
const TOOLBAR_HEIGHT: f32 = 56.0;
const RESULTBAR_HEIGHT: f32 = 78.0;
const STAGE_PADDING: f32 = 28.0;
const MAX_FILE_BYTES: u64 = 25 * 1024 * 1024;
const ZOOM_STEPS: &[f32] = &[0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0];


use self::ai::{count_ai_models, first_custom_ai_model};
use self::clipen_engine::initial_clipen_state;
use self::state::*;
use self::widgets::bind_slider;

pub struct VectorAnythingApp {
    tracer: Arc<dyn TracerClient>,
    focus_handle: FocusHandle,
    engine: VectorEngine,
    clipen: ClipenEngineState,
    source: Option<LoadedSource>,
    preset: Option<Preset>,
    settings: TraceSettings,
    ai_mode: AiEnhanceMode,
    ai_remove_bg: bool,
    ai_ocr_enabled: bool,
    ai_ocr_output: crate::tracer_client::OcrOutputMode,
    ai_ocr_match_mode: crate::tracer_client::OcrMatchMode,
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
    rapikan_slider: Entity<SliderState>,
    tol_slider: Entity<SliderState>,
    pending_slider_sync: bool,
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
        let rapikan_slider = cx.new(|_| {
            SliderState::new()
                .min(0.0)
                .max(100.0)
                .step(1.0)
                .default_value(initial.rapikan as f32)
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
        subs.push(bind_slider(
            &rapikan_slider,
            window,
            cx,
            SliderField::Rapikan,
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
        let clipen = initial_clipen_state();

        Self {
            tracer,
            focus_handle,
            engine: VectorEngine::ClassicTrace,
            clipen,
            source: None,
            preset: Some(Preset::Ilustrasi),
            settings: initial,
            ai_mode: AiEnhanceMode::Auto,
            ai_remove_bg: false,
            ai_ocr_enabled: false,
            ai_ocr_output: crate::tracer_client::OcrOutputMode::Curve,
            ai_ocr_match_mode: crate::tracer_client::OcrMatchMode::Strict,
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
            rapikan_slider,
            tol_slider,
            pending_slider_sync: false,
            _subscriptions: subs,
        }
    }

}

impl Render for VectorAnythingApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if self.pending_slider_sync {
            self.pending_slider_sync = false;
            self.sync_sliders(window, cx);
        }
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
