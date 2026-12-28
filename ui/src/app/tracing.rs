use super::VectorAnythingApp;
use crate::tracer_client::{
    TraceOutput, 
};
use gpui_kit::{
    Context, Image, ImageFormat, RenderImage, SvgRenderer, 
};
use std::sync::Arc;
use std::time::{Duration, Instant};


use super::state::*;
use super::ai::*;
use super::pixels::*;

impl VectorAnythingApp {
    pub(super) fn schedule_trace(&mut self, delay_ms: u64, cx: &mut Context<Self>) {
        if self.engine == VectorEngine::AiClipen {
            self.schedule_clipen_trace(delay_ms, cx);
            return;
        }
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
        let ai_ocr_enabled = self.ai_ocr_enabled;
        let ai_ocr_output = self.ai_ocr_output;
        let ai_ocr_match_mode = self.ai_ocr_match_mode;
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
                    let (rgba, ink_rgba, ink_threshold, use_gradients, w, h, new_cache, mut ai_info) =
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
                    let mut output = match ink_rgba {
                        Some(ref ink) => tracer.trace_separated(&rgba, ink, w, h, eff_settings, ink_threshold)?,
                        None => tracer.trace(&rgba, w, h, eff_settings)?,
                    };
                    if ai_ocr_enabled {
                        let (ocr_svg, ocr_note) = apply_ocr_to_svg(
                            output.svg,
                            &rgba,
                            ink_rgba.as_deref(),
                            w,
                            h,
                            ai_ocr_output,
                            ai_ocr_match_mode,
                        );
                        output.bytes = ocr_svg.len();
                        output.svg = ocr_svg;
                        if let Some(note) = ocr_note {
                            ai_info = Some(match ai_info {
                                Some(prev) => format!("{prev} + {note}"),
                                None => note,
                            });
                        }
                    }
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


    pub(super) fn retrace_edited_layers(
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

}
