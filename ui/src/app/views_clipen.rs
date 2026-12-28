//! Dedicated sidebar UI for Engine v2 (`AI Clipen`) and the v1/v2 engine switcher.
//!
//! Keeping all Engine v2 controls in this standalone module ensures legacy Engine v1
//! sidebar widgets can be cleanly removed once v2 replaces them.

use super::state::*;
use super::widgets::section_head;
use super::VectorAnythingApp;
use crate::theme;
use gpui_kit::component::switch::Switch;
use gpui_kit::{
    Context, ElementId, InteractiveElement as _, IntoElement, ParentElement as _,
    StatefulInteractiveElement as _, Styled as _, div, prelude::FluentBuilder as _, px, rgba,
};

fn status_badge(label: &'static str, ready: bool) -> impl IntoElement {
    let (bg, fg, state_text) = if ready {
        (rgba(0x1e8e4e1f), rgba(0x166d3aff), "Siap")
    } else {
        (rgba(0xc83e2b1a), rgba(0xa12a1aff), "Belum aktif")
    };
    div()
        .flex_1()
        .px(px(9.))
        .py(px(7.))
        .rounded(px(9.))
        .bg(bg)
        .flex()
        .flex_col()
        .gap(px(2.))
        .child(
            div()
                .text_size(px(9.5))
                .font_weight(gpui_kit::FontWeight::BOLD)
                .text_color(theme::ink())
                .child(label),
        )
        .child(
            div()
                .text_size(px(10.))
                .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                .text_color(fg)
                .child(state_text),
        )
}

impl VectorAnythingApp {
    /// Segmented switcher between Engine v1 (`Klasik`) and Engine v2 (`AI Clipen`).
    pub(super) fn render_engine_switch(&self, cx: &mut Context<Self>) -> impl IntoElement {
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
                            .text_size(px(10.))
                            .font_weight(gpui_kit::FontWeight::BOLD)
                            .text_color(theme::muted())
                            .child("MESIN VEKTOR"),
                    )
                    .child(
                        div()
                            .px(px(6.))
                            .py(px(2.))
                            .rounded(px(6.))
                            .bg(if self.engine == VectorEngine::AiClipen {
                                rgba(0xff5b2e22)
                            } else {
                                theme::paper_2()
                            })
                            .text_size(px(9.))
                            .font_weight(gpui_kit::FontWeight::BOLD)
                            .text_color(if self.engine == VectorEngine::AiClipen {
                                theme::orange()
                            } else {
                                theme::muted()
                            })
                            .child(if self.engine == VectorEngine::AiClipen {
                                "VLM + Clipen"
                            } else {
                                "Tracer Piksel"
                            }),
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
                    .gap(px(3.))
                    .children(
                        [VectorEngine::ClassicTrace, VectorEngine::AiClipen]
                            .into_iter()
                            .map(|eng| {
                                let active = self.engine == eng;
                                div()
                                    .id(ElementId::Name(format!("engine-{}", eng.label()).into()))
                                    .cursor_pointer()
                                    .flex_1()
                                    .py(px(7.))
                                    .rounded(px(8.))
                                    .bg(if active { theme::ink() } else { rgba(0x00000000) })
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .text_size(px(10.5))
                                    .font_weight(gpui_kit::FontWeight::BOLD)
                                    .text_color(if active {
                                        theme::paper()
                                    } else {
                                        theme::muted()
                                    })
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.set_engine(eng, cx)
                                    }))
                                    .child(eng.label())
                            }),
                    ),
            )
    }

    /// Standalone controls displayed when Engine v2 (`AI Clipen`) is active.
    pub(super) fn render_clipen_sidebar_panel(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let c = &self.clipen;
        let has_dsl = c.last_dsl.is_some();
        let lint_line = c.last_lint.clone();
        let endpoint_short = c.endpoint_url.clone();

        div()
            .flex()
            .flex_col()
            .gap(px(14.))
            .child(section_head(
                "AI CLIPEN (ENGINE V2)",
                "Cek status",
                "clipen-probe-btn",
                cx.listener(|this, _, _, cx| this.refresh_clipen_status(true, cx)),
            ))
            // Readiness indicators
            .child(
                div()
                    .flex()
                    .gap(px(8.))
                    .child(status_badge("clipen CLI", c.clipen_bin_ready))
                    .child(status_badge("VLM Server", c.vlm_server_ready)),
            )
            // Endpoint info
            .child(
                div()
                    .p(px(10.))
                    .rounded(px(11.))
                    .bg(theme::surface())
                    .border_1()
                    .border_color(theme::line())
                    .flex()
                    .flex_col()
                    .gap(px(4.))
                    .child(
                        div()
                            .text_size(px(10.))
                            .font_weight(gpui_kit::FontWeight::BOLD)
                            .text_color(theme::muted())
                            .child("ENDPOINT VLM LOKAL (env: CLIPEN_VLM_URL)"),
                    )
                    .child(
                        div()
                            .truncate()
                            .text_size(px(10.5))
                            .text_color(theme::ink())
                            .child(endpoint_short),
                    ),
            )
            // Toggle: foreground isolation
            .child(
                div()
                    .p(px(11.))
                    .rounded(px(12.))
                    .bg(theme::surface())
                    .border_1()
                    .border_color(theme::line())
                    .flex()
                    .flex_col()
                    .gap(px(10.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(8.))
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
                                            .child("Isolasi objek utama"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(9.5))
                                            .line_height(px(13.))
                                            .text_color(theme::muted())
                                            .child("Bersihkan serpihan tepi ke putih sebelum dikirim ke VLM agar sudut & bentuk akurat."),
                                    ),
                            )
                            .child(
                                Switch::new("clipen-isolate-toggle")
                                    .checked(c.isolate_foreground)
                                    .accessibility_label("Isolasi objek utama")
                                    .on_change(cx.listener(|this, checked: &bool, _, cx| {
                                        this.toggle_clipen_isolate(*checked, cx)
                                    })),
                            ),
                    )
                    .child(div().h(px(1.)).bg(theme::line()))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(8.))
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
                                            .child("Kunci grammar GBNF"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(9.5))
                                            .line_height(px(13.))
                                            .text_color(theme::muted())
                                            .child("Kirim clipen_pipe.gbnf ke llama-server agar sintaks selalu 100% valid."),
                                    ),
                            )
                            .child(
                                Switch::new("clipen-gbnf-toggle")
                                    .checked(c.enforce_gbnf)
                                    .accessibility_label("Kunci grammar GBNF")
                                    .on_change(cx.listener(|this, checked: &bool, _, cx| {
                                        this.toggle_clipen_gbnf(*checked, cx)
                                    })),
                            ),
                    ),
            )
            // Action buttons
            .child(
                div()
                    .flex()
                    .gap(px(8.))
                    .child(
                        div()
                            .id("clipen-rerun-btn")
                            .cursor_pointer()
                            .flex_1()
                            .py(px(9.))
                            .rounded(px(10.))
                            .bg(theme::ink())
                            .hover(|st| st.bg(theme::orange()))
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_size(px(11.))
                            .font_weight(gpui_kit::FontWeight::BOLD)
                            .text_color(theme::paper())
                            .on_click(cx.listener(|this, _, _, cx| this.schedule_trace(0, cx)))
                            .child("Bangun Ulang"),
                    )
                    .child(
                        div()
                            .id("clipen-copy-dsl-btn")
                            .cursor_pointer()
                            .flex_1()
                            .py(px(9.))
                            .rounded(px(10.))
                            .bg(theme::paper_2())
                            .border_1()
                            .border_color(theme::line())
                            .when(has_dsl, |d| d.hover(|st| st.bg(theme::paper_3())))
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_size(px(11.))
                            .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                            .text_color(if has_dsl { theme::ink() } else { theme::muted() })
                            .on_click(cx.listener(|this, _, _, cx| this.copy_clipen_dsl(cx)))
                            .child("Salin DSL"),
                    ),
            )
            // Lint summary badge if available
            .when_some(lint_line, |d, summary| {
                d.child(
                    div()
                        .p(px(9.))
                        .rounded(px(10.))
                        .bg(rgba(0x1e8e4e18))
                        .text_size(px(9.5))
                        .line_height(px(13.5))
                        .text_color(rgba(0x166d3aff))
                        .child(summary),
                )
            })
            // Quick usage hint
            .child(
                div()
                    .p(px(10.))
                    .rounded(px(11.))
                    .bg(rgba(0x1718120d))
                    .text_size(px(9.5))
                    .line_height(px(14.))
                    .text_color(theme::muted())
                    .child("Cara pakai lokal: export LoRA v2 ke GGUF lalu jalankan `llama-server -m qwen3vl_clipen.gguf --mmproj mmproj.gguf --port 8080`, dan pastikan binary `clipen` ada di PATH atau folder `models/`."),
            )
    }
}
