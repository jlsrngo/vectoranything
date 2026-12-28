use super::VectorAnythingApp;
use gpui_kit::{
    ClipboardItem, Context, 
};
use std::time::Duration;


use super::state::*;
use super::ZOOM_STEPS;
use super::format::*;

impl VectorAnythingApp {
    pub(super) fn push_toast(&mut self, text: impl Into<String>, kind: ToastKind, ms: u64, cx: &mut Context<Self>) {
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


    pub(super) fn copy_svg(&mut self, cx: &mut Context<Self>) {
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

    pub(super) fn save_svg(&mut self, cx: &mut Context<Self>) {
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

    pub(super) fn step_zoom(&mut self, dir: i32, cx: &mut Context<Self>) {
        if dir > 0 {
            if let Some(&next) = ZOOM_STEPS.iter().find(|&&z| z > self.zoom + 1e-3) {
                self.zoom = next;
            }
        } else if let Some(&prev) = ZOOM_STEPS.iter().rev().find(|&&z| z < self.zoom - 1e-3) {
            self.zoom = prev;
        }
        cx.notify();
    }

    pub(super) fn update_compare_from_x(&mut self, x: f32, cx: &mut Context<Self>) {
        if self.last_artboard_width > 1.0 {
            let pct = (x - self.last_artboard_origin_x) / self.last_artboard_width;
            self.compare_pos = pct.clamp(0.04, 0.96);
            cx.notify();
        }
    }

}
