//! Dedicated sidebar UI for Engine v2 (`AI Clipen`) and the v1/v2 engine switcher.
//!
//! Single-purpose Local CLI login & selection UI (no chat interface): users log in once
//! via their official local CLI (`claude`, `codex`, `gemini`, `opencode`) or local HTTP VLM,
//! and the selected model acts strictly as the headless `Clipen-Pipe` geometry brain.

use super::state::*;
use super::widgets::section_head;
use super::VectorAnythingApp;
use crate::theme;
use crate::tracer_client::{ClipenBrainProvider, ClipenProviderStatus};
use gpui_kit::component::switch::Switch;
use gpui_kit::{
    Context, ElementId, InteractiveElement as _, IntoElement, ParentElement as _,
    StatefulInteractiveElement as _, Styled as _, div, prelude::FluentBuilder as _, px, rgba,
};

fn status_badge(label: String, state_text: String, ready: bool, warn: bool) -> impl IntoElement {
    let (bg, fg) = if ready {
        (rgba(0x1e8e4e1f), rgba(0x166d3aff))
    } else if warn {
        (rgba(0xd977061f), rgba(0x9a5304ff))
    } else {
        (rgba(0xc83e2b1a), rgba(0xa12a1aff))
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
                .truncate()
                .text_size(px(9.5))
                .font_weight(gpui_kit::FontWeight::BOLD)
                .text_color(theme::ink())
                .child(label),
        )
        .child(
            div()
                .truncate()
                .text_size(px(10.))
                .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                .text_color(fg)
                .child(state_text),
        )
}

fn provider_pill_colors(status: &ClipenProviderStatus) -> (gpui_kit::Rgba, gpui_kit::Rgba) {
    if status.ready() {
        (rgba(0x1e8e4e1f), rgba(0x166d3aff))
    } else if status.installed && status.provider.is_local_cli() {
        (rgba(0xd977061f), rgba(0x9a5304ff))
    } else {
        (rgba(0xc83e2b1a), rgba(0xa12a1aff))
    }
}

fn short_model_label(model: &str) -> String {
    if model == "auto" {
        return "Auto".to_string();
    }
    model
        .strip_prefix("claude-")
        .or_else(|| model.strip_prefix("opencode/"))
        .unwrap_or(model)
        .to_string()
}

fn toggle_row(
    id: &'static str,
    title: &'static str,
    subtitle: &'static str,
    checked: bool,
    on_change: impl Fn(&bool, &mut gpui_kit::Window, &mut gpui_kit::App) + 'static,
) -> impl IntoElement {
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
                        .child(title),
                )
                .child(
                    div()
                        .text_size(px(9.5))
                        .line_height(px(13.))
                        .text_color(theme::muted())
                        .child(subtitle),
                ),
        )
        .child(
            Switch::new(id)
                .checked(checked)
                .accessibility_label(title)
                .on_change(on_change),
        )
}

impl VectorAnythingApp {
    /// Segmented switcher between Engine v1 (`Klasik`) and Engine v2 (`AI Clipen`).
    pub(super) fn render_engine_switch(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let engine_badge = if self.engine == VectorEngine::AiClipen {
            if self.clipen.provider.is_local_cli() {
                "CLI + Clipen"
            } else {
                "VLM + Clipen"
            }
        } else {
            "Tracer Piksel"
        };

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
                            .child(engine_badge),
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
        let active_provider = c.provider;
        let active_model = c.model.clone();
        let providers = c.providers.clone();
        let active_status = self.active_clipen_provider_status().cloned();
        let brain_ready = active_status.as_ref().map(|s| s.ready()).unwrap_or(false);
        let brain_warn = active_status
            .as_ref()
            .map(|s| !s.ready() && s.installed && s.provider.is_local_cli())
            .unwrap_or(false);
        let brain_state_text = active_status
            .as_ref()
            .map(|s| s.status_label.clone())
            .unwrap_or_else(|| "Belum aktif".to_string());
        let active_detail = active_status
            .as_ref()
            .map(|s| s.detail.clone())
            .unwrap_or_else(|| c.endpoint_url.clone());

        div()
            .flex()
            .flex_col()
            .gap(px(13.))
            .child(section_head(
                "AI CLIPEN (ENGINE V2)",
                "Cek status",
                "clipen-probe-btn",
                cx.listener(|this, _, _, cx| this.refresh_clipen_status(true, cx)),
            ))
            // Readiness indicators: geometry engine + active brain
            .child(
                div()
                    .flex()
                    .gap(px(8.))
                    .child(status_badge(
                        "clipen CLI".to_string(),
                        if c.clipen_bin_ready {
                            "Siap".to_string()
                        } else {
                            "Belum aktif".to_string()
                        },
                        c.clipen_bin_ready,
                        false,
                    ))
                    .child(status_badge(
                        format!("Otak: {}", active_provider.short_label()),
                        brain_state_text,
                        brain_ready,
                        brain_warn,
                    )),
            )
            // Single-purpose Local CLI Login & Brain Picker (No Chat UI)
            .child(
                div()
                    .p(px(10.))
                    .rounded(px(12.))
                    .bg(theme::surface())
                    .border_1()
                    .border_color(theme::line())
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
                                    .text_size(px(9.5))
                                    .font_weight(gpui_kit::FontWeight::BOLD)
                                    .text_color(theme::muted())
                                    .child("OTAK CLIPEN (LOCAL CLI · TANPA CHAT)"),
                            ),
                    )
                    .children(providers.into_iter().map(|st| {
                        let prov = st.provider;
                        let selected = prov == active_provider;
                        let is_ready = st.ready();
                        let (pill_bg, pill_fg) = provider_pill_colors(&st);
                        let is_cli = prov.is_local_cli();
                        let login_label = if is_ready { "Re-login" } else { "Login" };

                        div()
                            .id(ElementId::Name(format!("clipen-prov-{}", prov.id()).into()))
                            .cursor_pointer()
                            .px(px(8.))
                            .py(px(7.))
                            .rounded(px(9.))
                            .bg(if selected {
                                theme::paper_2()
                            } else {
                                rgba(0x00000000)
                            })
                            .border_1()
                            .border_color(if selected {
                                theme::ink()
                            } else {
                                theme::line()
                            })
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(6.))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.select_clipen_provider(prov, cx)
                            }))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w(px(0.))
                                    .flex()
                                    .items_center()
                                    .gap(px(6.))
                                    .child(
                                        div()
                                            .w(px(7.))
                                            .h(px(7.))
                                            .rounded(px(99.))
                                            .bg(if selected {
                                                theme::orange()
                                            } else {
                                                theme::line()
                                            }),
                                    )
                                    .child(
                                        div()
                                            .truncate()
                                            .text_size(px(11.))
                                            .font_weight(if selected {
                                                gpui_kit::FontWeight::BOLD
                                            } else {
                                                gpui_kit::FontWeight::SEMIBOLD
                                            })
                                            .text_color(theme::ink())
                                            .child(prov.label()),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(5.))
                                    .child(
                                        div()
                                            .px(px(6.))
                                            .py(px(2.))
                                            .rounded(px(6.))
                                            .bg(pill_bg)
                                            .text_size(px(9.))
                                            .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                            .text_color(pill_fg)
                                            .child(st.status_label),
                                    )
                                    .when(is_cli, |d| {
                                        d.child(
                                            div()
                                                .id(ElementId::Name(
                                                    format!("clipen-login-{}", prov.id()).into(),
                                                ))
                                                .cursor_pointer()
                                                .px(px(7.))
                                                .py(px(3.))
                                                .rounded(px(6.))
                                                .bg(if is_ready {
                                                    theme::paper()
                                                } else {
                                                    theme::ink()
                                                })
                                                .border_1()
                                                .border_color(if is_ready {
                                                    theme::line()
                                                } else {
                                                    theme::ink()
                                                })
                                                .hover(|s| s.bg(theme::orange()).border_color(theme::orange()))
                                                .text_size(px(9.))
                                                .font_weight(gpui_kit::FontWeight::BOLD)
                                                .text_color(if is_ready {
                                                    theme::ink()
                                                } else {
                                                    theme::paper()
                                                })
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    cx.stop_propagation();
                                                    this.login_clipen_provider(prov, cx);
                                                }))
                                                .child(login_label),
                                        )
                                    }),
                            )
                    }))
                    // Active provider model presets + status detail
                    .child(div().h(px(1.)).bg(theme::line()))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(5.))
                            .child(
                                div()
                                    .text_size(px(9.5))
                                    .font_weight(gpui_kit::FontWeight::BOLD)
                                    .text_color(theme::muted())
                                    .child(format!("MODEL ({})", active_provider.short_label())),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_wrap()
                                    .gap(px(4.))
                                    .children(active_provider.model_presets().iter().map(|&m| {
                                        let m_str = m.to_string();
                                        let is_active = active_model == m;
                                        div()
                                            .id(ElementId::Name(
                                                format!("clipen-model-{}-{}", active_provider.id(), m)
                                                    .into(),
                                            ))
                                            .cursor_pointer()
                                            .px(px(7.))
                                            .py(px(4.))
                                            .rounded(px(7.))
                                            .bg(if is_active {
                                                theme::ink()
                                            } else {
                                                theme::paper_2()
                                            })
                                            .text_size(px(9.5))
                                            .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                            .text_color(if is_active {
                                                theme::paper()
                                            } else {
                                                theme::ink()
                                            })
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                this.select_clipen_model(m_str.clone(), cx)
                                            }))
                                            .child(short_model_label(m))
                                    })),
                            )
                            .child(
                                div()
                                    .truncate()
                                    .text_size(px(9.5))
                                    .text_color(theme::muted())
                                    .child(active_detail),
                            ),
                    ),
            )
            // Reconstruction options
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
                    .child(toggle_row(
                        "clipen-blueprint-toggle",
                        "Blueprint koordinat",
                        "Ukur warna hex & bentuk utama dari gambar agar posisi 1:1 akurat.",
                        c.inject_blueprint,
                        cx.listener(|this, checked: &bool, _, cx| {
                            this.toggle_clipen_blueprint(*checked, cx)
                        }),
                    ))
                    .child(div().h(px(1.)).bg(theme::line()))
                    .child(toggle_row(
                        "clipen-autofit-toggle",
                        "Auto-fit geometri",
                        "Haluskan posisi primitif & warna terhadap piksel setelah render.",
                        c.autofit_geometry,
                        cx.listener(|this, checked: &bool, _, cx| {
                            this.toggle_clipen_autofit(*checked, cx)
                        }),
                    ))
                    .child(div().h(px(1.)).bg(theme::line()))
                    .child(toggle_row(
                        "clipen-isolate-toggle",
                        "Isolasi objek utama",
                        "Cocok untuk ikon/stiker berlatar putih agar serpihan tepi dibersihkan.",
                        c.isolate_foreground,
                        cx.listener(|this, checked: &bool, _, cx| {
                            this.toggle_clipen_isolate(*checked, cx)
                        }),
                    ))
                    .when(active_provider == ClipenBrainProvider::LocalHttp, |d| {
                        d.child(div().h(px(1.)).bg(theme::line())).child(toggle_row(
                            "clipen-gbnf-toggle",
                            "Kunci grammar GBNF",
                            "Kirim clipen_pipe.gbnf ke llama-server agar sintaks 100% valid.",
                            c.enforce_gbnf,
                            cx.listener(|this, checked: &bool, _, cx| {
                                this.toggle_clipen_gbnf(*checked, cx)
                            }),
                        ))
                    }),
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
            // Concise single-purpose note
            .child(
                div()
                    .p(px(10.))
                    .rounded(px(11.))
                    .bg(rgba(0x1718120d))
                    .text_size(px(9.5))
                    .line_height(px(14.))
                    .text_color(theme::muted())
                    .child("Mode 1-tugas (tanpa chat): login sekali lewat tombol Login di CLI lokal Anda, lalu AI otomatis menyusun Clipen-Pipe dan merendernya lewat `clipen --strict`."),
            )
    }
}
