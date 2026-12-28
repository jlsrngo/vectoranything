use super::VectorAnythingApp;
use crate::samples::SampleKind;
use gpui_kit::{
    ClipboardEntry, Context, Image, ImageFormat, PathPromptOptions, 
    Window,
};
use std::path::Path;


use super::state::*;
use super::MAX_FILE_BYTES;
use super::format::*;
use super::pixels::*;

impl VectorAnythingApp {
    pub(super) fn load_sample(&mut self, kind: SampleKind, window: &mut Window, cx: &mut Context<Self>) {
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

    pub(super) fn load_path(&mut self, path: &Path, cx: &mut Context<Self>) {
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

    pub(super) fn load_image_bytes(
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

    pub(super) fn activate_source(&mut self, src: LoadedSource, cx: &mut Context<Self>) {
        self.source_seq += 1;
        self.ai_cache = None;
        self.ai_last_info = None;
        if self.ai_mode == AiEnhanceMode::Auto {
            if let Some((colors, merge, smoothing, gradients, is_bw)) =
                super::ai::suggest_smart_settings(&src.raw_bytes, src.format, &src.svg_rgba)
            {
                self.settings.colors = colors;
                self.settings.color_merge = merge;
                self.settings.smoothing = smoothing;
                self.settings.gradients = gradients;
                self.settings.mode = if is_bw {
                    crate::tracer_client::UiMode::Bw
                } else {
                    crate::tracer_client::UiMode::Color
                };
                self.preset = None;
                self.pending_slider_sync = true;
            }
        }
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

    pub(super) fn remove_source(&mut self, cx: &mut Context<Self>) {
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

    pub(super) fn open_file_dialog(&mut self, cx: &mut Context<Self>) {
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

    pub(super) fn handle_paste(&mut self, cx: &mut Context<Self>) {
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

}
