use super::VectorAnythingApp;
use crate::tracer_client::{
    format_hex,
    paint_and_weld_at, parse_hex, pick_color_at,
};
use gpui_kit::{
    Context,
};


use super::state::*;

impl VectorAnythingApp {
    pub(super) fn handle_artboard_paint_click(&mut self, x: f32, y: f32, cx: &mut Context<Self>) {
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

    pub(super) fn undo_paint(&mut self, cx: &mut Context<Self>) {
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

}
