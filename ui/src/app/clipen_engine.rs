//! Engine v2 (`AI Clipen`) UI controller: runs single-purpose Local CLI Brains
//! (`claude`, `codex`, `gemini`, `opencode`) or Local HTTP VLM -> `Clipen-Pipe` -> `clipen --strict`
//! completely decoupled from legacy Engine v1 (`core/trace`, `ai.rs`, OCR).

use super::pixels::decode_source_rgba;
use super::state::*;
use super::VectorAnythingApp;
use crate::tracer_client::{
    ClipenBrainConfig, ClipenBrainPrefs, ClipenBrainProvider, ClipenPipelineOutput,
    ClipenProviderStatus, DEFAULT_CLIPEN_VLM_URL, find_clipen_binary, launch_cli_login,
    load_clipen_brain_prefs, pick_initial_brain_provider, probe_all_cli_providers,
    probe_vlm_endpoint, run_clipen_brain_pipeline, save_clipen_brain_prefs,
};
use gpui_kit::{ClipboardItem, Context, Image, ImageFormat, RenderImage, SvgRenderer};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

const ALT_LOCAL_BRIDGE_URL: &str = "http://127.0.0.1:20288/v1/chat/completions";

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
    let saved = load_clipen_brain_prefs();
    let cfg = ClipenBrainConfig::default();
    let mut endpoint_url = saved
        .as_ref()
        .map(|p| p.endpoint_url.clone())
        .filter(|u| !u.trim().is_empty())
        .unwrap_or_else(|| {
            if cfg.endpoint_url.is_empty() {
                DEFAULT_CLIPEN_VLM_URL.to_string()
            } else {
                cfg.endpoint_url
            }
        });

    // If default 8080 is offline and a local OpenAI-compatible bridge on 20288 is active,
    // adopt it seamlessly without requiring manual env configuration.
    if saved.is_none()
        && endpoint_url == DEFAULT_CLIPEN_VLM_URL
        && !probe_vlm_endpoint(&endpoint_url, 80)
        && probe_vlm_endpoint(ALT_LOCAL_BRIDGE_URL, 80)
    {
        endpoint_url = ALT_LOCAL_BRIDGE_URL.to_string();
    }

    let extra_dir = models_bin_dir();
    let clipen_bin_ready = find_clipen_binary(extra_dir.as_deref()).is_some();
    let providers = probe_all_cli_providers(&endpoint_url);
    let provider = saved
        .as_ref()
        .map(|p| p.provider)
        .unwrap_or_else(|| pick_initial_brain_provider(&providers));
    let model = saved
        .as_ref()
        .map(|p| p.model.clone())
        .filter(|m| !m.trim().is_empty())
        .unwrap_or_else(|| provider.default_model().to_string());
    let vlm_server_ready = providers
        .iter()
        .find(|p| p.provider == provider)
        .map(|p| p.ready())
        .unwrap_or(false);

    ClipenEngineState {
        provider,
        model,
        providers,
        endpoint_url,
        isolate_foreground: saved
            .as_ref()
            .map(|p| p.isolate_foreground)
            .unwrap_or(cfg.isolate_foreground),
        inject_blueprint: saved
            .as_ref()
            .map(|p| p.inject_blueprint)
            .unwrap_or(cfg.inject_blueprint),
        autofit_geometry: saved
            .as_ref()
            .map(|p| p.autofit_geometry)
            .unwrap_or(cfg.autofit_geometry),
        enforce_gbnf: saved
            .as_ref()
            .map(|p| p.enforce_gbnf_grammar)
            .unwrap_or(cfg.enforce_gbnf_grammar),
        clipen_bin_ready,
        vlm_server_ready,
        last_dsl: None,
        last_lint: None,
    }
}

impl VectorAnythingApp {
    pub(super) fn persist_clipen_prefs(&self) {
        let prefs = ClipenBrainPrefs {
            provider: self.clipen.provider,
            model: self.clipen.model.clone(),
            endpoint_url: self.clipen.endpoint_url.clone(),
            isolate_foreground: self.clipen.isolate_foreground,
            inject_blueprint: self.clipen.inject_blueprint,
            autofit_geometry: self.clipen.autofit_geometry,
            enforce_gbnf_grammar: self.clipen.enforce_gbnf,
        };
        let _ = save_clipen_brain_prefs(&prefs);
    }

    pub(super) fn active_clipen_provider_status(&self) -> Option<&ClipenProviderStatus> {
        self.clipen
            .providers
            .iter()
            .find(|p| p.provider == self.clipen.provider)
    }

    pub(super) fn refresh_clipen_status(&mut self, notify_toast: bool, cx: &mut Context<Self>) {
        let extra_dir = models_bin_dir();
        if self.clipen.endpoint_url == DEFAULT_CLIPEN_VLM_URL
            && !probe_vlm_endpoint(&self.clipen.endpoint_url, 80)
            && probe_vlm_endpoint(ALT_LOCAL_BRIDGE_URL, 80)
        {
            self.clipen.endpoint_url = ALT_LOCAL_BRIDGE_URL.to_string();
        }
        let endpoint = self.clipen.endpoint_url.clone();
        self.clipen.clipen_bin_ready = find_clipen_binary(extra_dir.as_deref()).is_some();
        self.clipen.providers = probe_all_cli_providers(&endpoint);
        let active_status = self.active_clipen_provider_status().cloned();
        self.clipen.vlm_server_ready = active_status.as_ref().map(|s| s.ready()).unwrap_or(false);

        if notify_toast {
            let prov_name = self.clipen.provider.label();
            let msg = match (self.clipen.clipen_bin_ready, active_status) {
                (true, Some(s)) if s.ready() => {
                    format!("AI Clipen siap: `clipen` & {prov_name} aktif (mode 1-tugas tanpa chat).")
                }
                (false, Some(s)) if s.ready() => {
                    format!("{prov_name} siap, tapi binary `clipen` belum ditemukan di PATH/models.")
                }
                (true, Some(s)) => {
                    format!("`clipen` siap, tapi {prov_name}: {}.", s.status_label)
                }
                _ => format!("Binary `clipen` & {prov_name} belum siap."),
            };
            let kind = if self.clipen.clipen_bin_ready && self.clipen.vlm_server_ready {
                ToastKind::Ok
            } else {
                ToastKind::Error
            };
            self.push_toast(msg, kind, 2800, cx);
        }
        cx.notify();
    }

    pub(super) fn select_clipen_provider(
        &mut self,
        provider: ClipenBrainProvider,
        cx: &mut Context<Self>,
    ) {
        if self.clipen.provider == provider {
            return;
        }
        self.clipen.provider = provider;
        self.clipen.model = provider.default_model().to_string();
        self.clipen.vlm_server_ready = self
            .clipen
            .providers
            .iter()
            .find(|p| p.provider == provider)
            .map(|p| p.ready())
            .unwrap_or(false);
        self.persist_clipen_prefs();
        cx.notify();
    }

    pub(super) fn select_clipen_model(&mut self, model: String, cx: &mut Context<Self>) {
        if self.clipen.model == model {
            return;
        }
        self.clipen.model = model;
        self.persist_clipen_prefs();
        cx.notify();
    }

    pub(super) fn login_clipen_provider(
        &mut self,
        provider: ClipenBrainProvider,
        cx: &mut Context<Self>,
    ) {
        self.clipen.provider = provider;
        if !provider
            .model_presets()
            .iter()
            .any(|m| *m == self.clipen.model)
        {
            self.clipen.model = provider.default_model().to_string();
        }
        self.persist_clipen_prefs();
        match launch_cli_login(provider) {
            Ok(msg) => self.push_toast(msg, ToastKind::Ok, 3600, cx),
            Err(err) => self.push_toast(err, ToastKind::Error, 3800, cx),
        }
        cx.notify();
    }

    pub(super) fn toggle_clipen_blueprint(&mut self, checked: bool, cx: &mut Context<Self>) {
        self.clipen.inject_blueprint = checked;
        self.persist_clipen_prefs();
        cx.notify();
    }

    pub(super) fn toggle_clipen_autofit(&mut self, checked: bool, cx: &mut Context<Self>) {
        self.clipen.autofit_geometry = checked;
        self.persist_clipen_prefs();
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

        let mut cfg = ClipenBrainConfig::default();
        cfg.provider = self.clipen.provider;
        cfg.model = self.clipen.model.clone();
        cfg.endpoint_url = self.clipen.endpoint_url.clone();
        cfg.isolate_foreground = self.clipen.isolate_foreground;
        cfg.inject_blueprint = self.clipen.inject_blueprint;
        cfg.autofit_geometry = self.clipen.autofit_geometry;
        cfg.enforce_gbnf_grammar = self.clipen.enforce_gbnf;

        let provider_label = cfg.provider.label();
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
                        run_clipen_brain_pipeline(&rgba, w, h, &cfg, extra_dir.as_deref())?;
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
                            "AI Clipen · {provider_label} ({} objek · strict OK)",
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
                        app.clipen.providers = probe_all_cli_providers(&app.clipen.endpoint_url);
                        app.clipen.vlm_server_ready = app
                            .active_clipen_provider_status()
                            .map(|s| s.ready())
                            .unwrap_or(false);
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
