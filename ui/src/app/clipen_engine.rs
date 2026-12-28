//! Engine v2 (`AI Clipen`) UI controller: runs `Qwen3-VL -> Clipen-Pipe -> clipen --strict`
//! completely decoupled from legacy Engine v1 (`core/trace`, `ai.rs`, OCR).

use super::pixels::decode_source_rgba;
use super::state::*;
use super::VectorAnythingApp;
use crate::tracer_client::{
    ClipenPipelineOutput, ClipenVlmConfig, DEFAULT_CLIPEN_VLM_URL, find_clipen_binary,
    probe_vlm_endpoint, run_clipen_vlm_pipeline,
};
use gpui_kit::{ClipboardItem, Context, Image, ImageFormat, RenderImage, SvgRenderer};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub(super) fn models_bin_dir() -> Option<PathBuf> {
    let cwd = std::env::current_dir().ok()?;
    let direct = cwd.join("models");
    if direct.is_dir() {
        return Some(direct);
    }
    let exe_dir = std::env::current_exe().ok()?.parent()?.to_path_buf();
    let beside_exe = exe_dir.join("models");
    if beside_exe.is_dir() {
        return Some(beside_exe);
    }
    Some(cwd)
}

pub(super) fn initial_clipen_state() -> ClipenEngineState {
    let cfg = ClipenVlmConfig::default();
    let extra_dir = models_bin_dir();
    let clipen_bin_ready = find_clipen_binary(extra_dir.as_deref()).is_some();
    let vlm_server_ready = probe_vlm_endpoint(&cfg.endpoint_url, 120);
    ClipenEngineState {
        endpoint_url: if cfg.endpoint_url.is_empty() {
            DEFAULT_CLIPEN_VLM_URL.to_string()
        } else {
            cfg.endpoint_url
        },
        isolate_foreground: cfg.isolate_foreground,
        enforce_gbnf: cfg.enforce_gbnf_grammar,
        clipen_bin_ready,
        vlm_server_ready,
        last_dsl: None,
        last_lint: None,
    }
}

impl VectorAnythingApp {
    pub(super) fn refresh_clipen_status(&mut self, notify_toast: bool, cx: &mut Context<Self>) {
        let extra_dir = models_bin_dir();
        let endpoint = self.clipen.endpoint_url.clone();
        self.clipen.clipen_bin_ready = find_clipen_binary(extra_dir.as_deref()).is_some();
        self.clipen.vlm_server_ready = probe_vlm_endpoint(&endpoint, 180);
        if notify_toast {
            let msg = match (self.clipen.clipen_bin_ready, self.clipen.vlm_server_ready) {
                (true, true) => "AI Clipen v2 siap: binary `clipen` & VLM server aktif.".to_string(),
                (false, true) => "VLM server aktif, tapi binary `clipen` belum ditemukan di PATH/models.".to_string(),
                (true, false) => format!("Binary `clipen` siap, tapi VLM server belum aktif di {endpoint}."),
                (false, false) => "Binary `clipen` & VLM server lokal belum aktif.".to_string(),
            };
            let kind = if self.clipen.clipen_bin_ready && self.clipen.vlm_server_ready {
                ToastKind::Ok
            } else {
                ToastKind::Error
            };
            self.push_toast(msg, kind, 2600, cx);
        }
        cx.notify();
    }

    pub(super) fn copy_clipen_dsl(&mut self, cx: &mut Context<Self>) {
        let Some(dsl) = &self.clipen.last_dsl else {
            self.push_toast("Belum ada skrip Clipen-Pipe untuk disalin.", ToastKind::Error, 1800, cx);
            return;
        };
        cx.write_to_clipboard(ClipboardItem::new_string(dsl.clone()));
        self.push_toast("Kode Clipen-Pipe disalin ke clipboard.", ToastKind::Ok, 1800, cx);
    }

    pub(super) fn schedule_clipen_trace(&mut self, delay_ms: u64, cx: &mut Context<Self>) {
        let Some(src) = &self.source else {
            return;
        };
        self.trace_seq += 1;
        let seq = self.trace_seq;
        self.tracing = true;
        self.tracing_ai = true;
        self.trace_error = None;

        let mut cfg = ClipenVlmConfig::default();
        cfg.endpoint_url = self.clipen.endpoint_url.clone();
        cfg.isolate_foreground = self.clipen.isolate_foreground;
        cfg.enforce_gbnf_grammar = self.clipen.enforce_gbnf;

        let extra_dir = models_bin_dir();
        let export_base = src.export_base.clone();
        let raw_bytes = src.raw_bytes.clone();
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
            let bg_result = cx
                .background_executor()
                .spawn(async move {
                    let started = Instant::now();
                    let (rgba, w, h) = decode_source_rgba(&raw_bytes, src_fmt, svg_rgba)?;
                    let out: ClipenPipelineOutput =
                        run_clipen_vlm_pipeline(&rgba, w, h, &cfg, extra_dir.as_deref())?;
                    let rendered =
                        Image::from_bytes(ImageFormat::Svg, out.trace.svg.as_bytes().to_vec())
                            .to_image_data(renderer)
                            .map_err(|_| "SVG hasil Clipen tidak bisa dirender.".to_string())?;
                    let elapsed_ms = started.elapsed().as_millis().max(1) as u64;
                    Ok::<(ClipenPipelineOutput, Arc<RenderImage>, u64), String>((
                        out, rendered, elapsed_ms,
                    ))
                })
                .await;

            let _ = this.update(cx, |app, cx| {
                if seq != app.trace_seq || app.source.is_none() {
                    return;
                }
                app.tracing = false;
                app.tracing_ai = false;
                match bg_result {
                    Ok((out, image, elapsed_ms)) => {
                        app.clipen.clipen_bin_ready = true;
                        app.clipen.vlm_server_ready = true;
                        app.clipen.last_dsl = Some(out.dsl_code);
                        app.clipen.last_lint = Some(out.lint_summary.clone());
                        app.editable_layers = None;
                        app.edit_undo_stack.clear();
                        app.ai_last_info = Some(format!(
                            "AI Clipen v2 ({} objek · strict OK)",
                            out.trace.shapes
                        ));
                        app.trace_error = None;
                        app.result = Some(TraceResultState {
                            output: out.trace,
                            image,
                            elapsed_ms,
                            filename: format!("vectoranything-clipen-{export_base}.svg"),
                        });
                    }
                    Err(msg) => {
                        let extra = models_bin_dir();
                        app.clipen.clipen_bin_ready = find_clipen_binary(extra.as_deref()).is_some();
                        app.clipen.vlm_server_ready =
                            probe_vlm_endpoint(&app.clipen.endpoint_url, 150);
                        app.result = None;
                        app.trace_error = Some(msg);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }
}
