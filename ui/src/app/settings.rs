use super::VectorAnythingApp;
use crate::tracer_client::{
    ColorMerge, Preset, UiMode,
};
use gpui_kit::component::slider::SliderValue;
use gpui_kit::{
    Context, PathPromptOptions,
    Window,
};


use super::state::*;

impl VectorAnythingApp {
    pub(super) fn sync_sliders(&mut self, window: &mut Window, cx: &mut Context<Self>) {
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
        self.rapikan_slider.update(cx, |st, cx| {
            st.set_value(SliderValue::Single(s.rapikan as f32), window, cx);
        });
        self.tol_slider.update(cx, |st, cx| {
            st.set_value(SliderValue::Single(s.tol as f32), window, cx);
        });
    }

    pub(super) fn select_preset(&mut self, preset: Preset, window: &mut Window, cx: &mut Context<Self>) {
        self.preset = Some(preset);
        self.settings = preset.settings();
        self.sync_sliders(window, cx);
        if self.source.is_some() {
            self.schedule_trace(0, cx);
        }
        cx.notify();
    }

    pub(super) fn reset_preset(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let p = self.preset.unwrap_or(Preset::Ilustrasi);
        self.select_preset(p, window, cx);
    }

    pub(super) fn set_mode(&mut self, mode: UiMode, cx: &mut Context<Self>) {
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

    pub(super) fn toggle_remove_bg(&mut self, checked: bool, cx: &mut Context<Self>) {
        self.settings.remove_bg = checked;
        self.preset = None;
        if self.source.is_some() {
            self.schedule_trace(30, cx);
        }
        cx.notify();
    }

    pub(super) fn toggle_gradients(&mut self, checked: bool, cx: &mut Context<Self>) {
        self.settings.gradients = checked;
        self.preset = None;
        if self.source.is_some() {
            self.schedule_trace(30, cx);
        }
        cx.notify();
    }

    pub(super) fn toggle_centerline(&mut self, checked: bool, cx: &mut Context<Self>) {
        self.settings.centerline = checked;
        self.preset = None;
        if self.source.is_some() {
            self.schedule_trace(30, cx);
        }
        cx.notify();
    }

    pub(super) fn set_color_merge(&mut self, merge: ColorMerge, cx: &mut Context<Self>) {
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

    pub(super) fn set_ai_mode(&mut self, mode: AiEnhanceMode, cx: &mut Context<Self>) {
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

    pub(super) fn open_custom_model_dialog(&mut self, cx: &mut Context<Self>) {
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

    pub(super) fn toggle_ai_remove_bg(&mut self, checked: bool, cx: &mut Context<Self>) {
        self.ai_remove_bg = checked;
        if self.source.is_some() {
            self.schedule_trace(20, cx);
        }
        cx.notify();
    }

    pub(super) fn toggle_ai_ocr(&mut self, checked: bool, cx: &mut Context<Self>) {
        self.ai_ocr_enabled = checked;
        if self.source.is_some() {
            self.schedule_trace(20, cx);
        }
        cx.notify();
    }

    pub(super) fn set_ai_ocr_output(
        &mut self,
        mode: crate::tracer_client::OcrOutputMode,
        cx: &mut Context<Self>,
    ) {
        if self.ai_ocr_output == mode {
            return;
        }
        self.ai_ocr_output = mode;
        if self.ai_ocr_enabled && self.source.is_some() {
            self.schedule_trace(20, cx);
        }
        cx.notify();
    }

    pub(super) fn set_ai_ocr_match_mode(
        &mut self,
        mode: crate::tracer_client::OcrMatchMode,
        cx: &mut Context<Self>,
    ) {
        if self.ai_ocr_match_mode == mode {
            return;
        }
        self.ai_ocr_match_mode = mode;
        if self.ai_ocr_enabled && self.source.is_some() {
            self.schedule_trace(20, cx);
        }
        cx.notify();
    }

    pub(super) fn apply_slider(&mut self, field: SliderField, value: f32, release: bool, cx: &mut Context<Self>) {
        let v = value.round() as u32;
        match field {
            SliderField::Colors => self.settings.colors = v.clamp(2, 64),
            SliderField::Threshold => self.settings.threshold = v.clamp(15, 85),
            SliderField::Detail => self.settings.detail = v.clamp(10, 100),
            SliderField::Smoothing => self.settings.smoothing = v.clamp(0, 100),
            SliderField::Rapikan => self.settings.rapikan = v.clamp(0, 100),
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

    pub(super) fn set_engine(&mut self, engine: VectorEngine, cx: &mut Context<Self>) {
        if self.engine == engine {
            return;
        }
        self.engine = engine;
        if engine == VectorEngine::AiClipen {
            self.canvas_tool = CanvasTool::None;
            self.refresh_clipen_status(false, cx);
        }
        if self.source.is_some() {
            self.schedule_trace(0, cx);
        }
        cx.notify();
    }

    pub(super) fn toggle_clipen_isolate(&mut self, checked: bool, cx: &mut Context<Self>) {
        self.clipen.isolate_foreground = checked;
        self.persist_clipen_prefs();
        if self.engine == VectorEngine::AiClipen && self.source.is_some() {
            self.schedule_trace(0, cx);
        }
        cx.notify();
    }

    pub(super) fn toggle_clipen_gbnf(&mut self, checked: bool, cx: &mut Context<Self>) {
        self.clipen.enforce_gbnf = checked;
        self.persist_clipen_prefs();
        if self.engine == VectorEngine::AiClipen && self.source.is_some() {
            self.schedule_trace(0, cx);
        }
        cx.notify();
    }
}
