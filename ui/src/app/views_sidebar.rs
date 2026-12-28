use super::VectorAnythingApp;
use crate::theme;
use crate::tracer_client::{
    ColorMerge, Preset, UiMode,
};
use gpui_kit::assets::IconName as AssetIcon;
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::switch::Switch;
use gpui_kit::component::Icon;
use gpui_kit::{
    Context, ElementId, InteractiveElement as _,
    IntoElement, ObjectFit,
    ParentElement as _,
    StatefulInteractiveElement as _, Styled as _, StyledImage as _, div, img, prelude::FluentBuilder as _, px, rgba,
};


use super::state::*;
use super::SIDEBAR_WIDTH;
use super::format::*;
use super::widgets::*;

impl VectorAnythingApp {
    pub(super) fn render_sidebar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let Some(src) = &self.source else {
            return div().into_any_element();
        };
        let s = self.settings;
        let is_bw = s.mode == UiMode::Bw;
        let color_label = if s.mode == UiMode::Gray {
            "Jumlah abu-abu"
        } else {
            "Jumlah warna"
        };
        let color_value = format!(
            "{} {}",
            s.colors,
            if s.mode == UiMode::Gray {
                "tingkat"
            } else {
                "warna"
            }
        );
        let bg_desc = if is_bw {
            if s.remove_bg {
                "Hanya goresan gelap yang disimpan; latar menjadi transparan."
            } else {
                "Hasil dua warna: goresan tinta di atas latar putih penuh."
            }
        } else if s.remove_bg {
            "Warna latar dari tepi dibuang; area sewarna di dalam tetap ada."
        } else {
            "Buang warna latar yang menyatu dari tepi gambar."
        };
        let show_tol = s.remove_bg && !is_bw;
        let info_text = format!(
            "{} × {} px · {}",
            src.width,
            src.height,
            format_bytes(src.file_size as usize)
        );

        div()
            .flex_none()
            .w(px(SIDEBAR_WIDTH))
            .h_full()
            .bg(theme::paper())
            .border_r_1()
            .border_color(theme::line())
            .overflow_y_scrollbar()
            .child(
                div()
                    .p(px(18.))
                    .flex()
                    .flex_col()
                    .gap(px(18.))
                    // Source section
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(10.))
                            .child(section_head(
                                "SUMBER GAMBAR",
                                "Ganti gambar",
                                "replace-btn",
                                cx.listener(|this, _, _, cx| this.open_file_dialog(cx)),
                            ))
                            .child(
                                div()
                                    .p(px(10.))
                                    .rounded(px(14.))
                                    .bg(theme::surface())
                                    .border_1()
                                    .border_color(theme::line())
                                    .flex()
                                    .items_center()
                                    .gap(px(11.))
                                    .child(
                                        div()
                                            .flex_none()
                                            .size(px(46.))
                                            .rounded(px(9.))
                                            .overflow_hidden()
                                            .bg(theme::paper_2())
                                            .border_1()
                                            .border_color(theme::line())
                                            .child(
                                                img(src.preview.clone())
                                                    .size_full()
                                                    .object_fit(ObjectFit::Cover),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .flex_1()
                                            .min_w_0()
                                            .flex()
                                            .flex_col()
                                            .gap(px(2.))
                                            .child(
                                                div()
                                                    .truncate()
                                                    .text_size(px(12.5))
                                                    .font_weight(gpui_kit::FontWeight::BOLD)
                                                    .text_color(theme::ink())
                                                    .child(src.name.clone()),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(10.5))
                                                    .text_color(theme::muted())
                                                    .child(info_text),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .id("remove-btn")
                                            .cursor_pointer()
                                            .flex_none()
                                            .size(px(32.))
                                            .rounded(px(9.))
                                            .flex()
                                            .items_center()
                                            .justify_center()
                                            .hover(|st| st.bg(theme::paper_2()))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.remove_source(cx)
                                            }))
                                            .child(
                                                Icon::new(AssetIcon::Trash)
                                                    .size(px(15.))
                                                    .text_color(theme::muted()),
                                            ),
                                    ),
                            ),
                    )
                    // Separator
                    .child(div().h(px(1.)).bg(theme::line()))
                    // Engine v1 / v2 switcher
                    .child(self.render_engine_switch(cx))
                    // Separator
                    .child(div().h(px(1.)).bg(theme::line()))
                    // Engine v2 standalone panel (when AI Clipen is active)
                    .when(self.engine == VectorEngine::AiClipen, |d| {
                        d.child(self.render_clipen_sidebar_panel(cx))
                    })
                    // Legacy Engine v1 controls (isolated cleanly for future removal)
                    .when(self.engine == VectorEngine::ClassicTrace, |d| {
                        d.child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(px(18.))
                                // Presets section
                                .child(
                                    div()
                                        .flex()
                                        .flex_col()
                            .gap(px(10.))
                            .child(section_head(
                                "GAYA CEPAT",
                                "Atur ulang",
                                "reset-btn",
                                cx.listener(|this, _, window, cx| this.reset_preset(window, cx)),
                            ))
                            .child(
                                div()
                                    .flex()
                                    .gap(px(6.))
                                    .children(Preset::ALL.iter().copied().map(|p| {
                                        let active = self.preset == Some(p);
                                        let icon = match p {
                                            Preset::Logo => AssetIcon::Star,
                                            Preset::Ilustrasi => AssetIcon::Image,
                                            Preset::Photo => AssetIcon::Camera,
                                            Preset::Lineart => AssetIcon::PenTool,
                                            Preset::Stiker => AssetIcon::Sticker,
                                            Preset::SablonGrunge => AssetIcon::Sparkles,
                                        };
                                        div()
                                            .id(ElementId::Name(format!("preset-{}", p.label()).into()))
                                            .cursor_pointer()
                                            .flex_1()
                                            .h(px(64.))
                                            .rounded(px(12.))
                                            .bg(if active { theme::ink() } else { theme::paper_2() })
                                            .when(!active, |d| d.hover(|st| st.bg(theme::paper_3())))
                                            .flex()
                                            .flex_col()
                                            .items_center()
                                            .justify_center()
                                            .gap(px(5.))
                                            .on_click(cx.listener(move |this, _, window, cx| {
                                                this.select_preset(p, window, cx)
                                            }))
                                            .child(
                                                Icon::new(icon).size(px(18.)).text_color(if active {
                                                    theme::orange()
                                                } else {
                                                    theme::ink()
                                                }),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(9.5))
                                                    .font_weight(gpui_kit::FontWeight::BOLD)
                                                    .text_color(if active {
                                                        theme::paper()
                                                    } else {
                                                        theme::ink()
                                                    })
                                                    .child(p.label()),
                                            )
                                    })),
                            ),
                    )
                    // Separator
                    .child(div().h(px(1.)).bg(theme::line()))
                    // Settings section
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(12.))
                            .child(
                                div()
                                    .text_size(px(10.))
                                    .font_weight(gpui_kit::FontWeight::BOLD)
                                    .text_color(theme::muted())
                                    .child("PENGATURAN"),
                            )
                            // Mode segmented control
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .gap(px(7.))
                                    .child(
                                        div()
                                            .text_size(px(12.))
                                            .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                            .text_color(theme::ink())
                                            .child("Mode warna"),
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
                                            .children([UiMode::Color, UiMode::Gray, UiMode::Bw].into_iter().map(|m| {
                                                let active = s.mode == m;
                                                div()
                                                    .id(ElementId::Name(format!("mode-{}", m.label()).into()))
                                                    .cursor_pointer()
                                                    .flex_1()
                                                    .py(px(7.))
                                                    .rounded(px(8.))
                                                    .bg(if active { theme::ink() } else { rgba(0x00000000) })
                                                    .flex()
                                                    .items_center()
                                                    .justify_center()
                                                    .text_size(px(10.5))
                                                    .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                                    .text_color(if active { theme::paper() } else { theme::muted() })
                                                    .on_click(cx.listener(move |this, _, _, cx| this.set_mode(m, cx)))
                                                    .child(m.label())
                                            })),
                                    ),
                            )
                            // Colors or Threshold slider
                            .when(!is_bw, |d| {
                                d.child(slider_field(color_label, color_value, &self.color_slider))
                            })
                            .when(is_bw, |d| {
                                d.child(slider_field(
                                    "Ambang tinta",
                                    format!("{}%", s.threshold),
                                    &self.threshold_slider,
                                ))
                            })
                            // Detail slider
                            .child(slider_field(
                                "Detail bentuk",
                                s.detail.to_string(),
                                &self.detail_slider,
                            ))
                            // Smoothing slider
                            .child(slider_field(
                                "Kehalusan kurva",
                                s.smoothing.to_string(),
                                &self.smooth_slider,
                            ))
                            // Rapikan slider (0-100: whole-shape recognition & contour cleanup)
                            .child(slider_field(
                                "Rapikan bentuk",
                                s.rapikan.to_string(),
                                &self.rapikan_slider,
                            ))
                            // Gradient detection toggle (Color & Grayscale)
                            .when(!is_bw, |d| {
                                d.child(
                                    div()
                                        .pt(px(2.))
                                        .flex()
                                        .items_start()
                                        .justify_between()
                                        .gap(px(12.))
                                        .child(
                                            div()
                                                .flex_1()
                                                .flex()
                                                .flex_col()
                                                .gap(px(2.))
                                                .child(
                                                    div()
                                                        .text_size(px(12.))
                                                        .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                                        .text_color(theme::ink())
                                                        .child("Deteksi gradasi"),
                                                )
                                                .child(
                                                    div()
                                                        .text_size(px(10.5))
                                                        .line_height(px(15.))
                                                        .text_color(theme::muted())
                                                        .child("Jaga transisi warna halus sebagai gradasi SVG."),
                                                ),
                                        )
                                        .child(
                                            Switch::new("grad-toggle")
                                                .checked(s.gradients)
                                                .accessibility_label("Deteksi gradasi")
                                                .on_change(cx.listener(|this, checked: &bool, _, cx| {
                                                    this.toggle_gradients(*checked, cx)
                                                })),
                                        ),
                                )
                                .child(
                                    div()
                                        .pt(px(6.))
                                        .flex()
                                        .flex_col()
                                        .gap(px(5.))
                                        .child(
                                            div()
                                                .text_size(px(12.))
                                                .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                                .text_color(theme::ink())
                                                .child("Gabung warna mirip"),
                                        )
                                        .child(
                                            div()
                                                .flex()
                                                .gap(px(3.))
                                                .p(px(3.))
                                                .rounded(px(10.))
                                                .bg(theme::paper_2())
                                                .children(ColorMerge::ALL.iter().copied().map(|cm| {
                                                    let active = s.color_merge == cm;
                                                    div()
                                                        .id(ElementId::Name(format!("cm-{}", cm.label()).into()))
                                                        .cursor_pointer()
                                                        .flex_1()
                                                        .py(px(5.))
                                                        .rounded(px(7.))
                                                        .bg(if active { theme::ink() } else { rgba(0x00000000) })
                                                        .flex()
                                                        .items_center()
                                                        .justify_center()
                                                        .text_size(px(10.5))
                                                        .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                                        .text_color(if active { theme::paper() } else { theme::muted() })
                                                        .on_click(cx.listener(move |this, _, _, cx| this.set_color_merge(cm, cx)))
                                                        .child(cm.label())
                                                })),
                                        )
                                        .child(
                                            div()
                                                .text_size(px(10.))
                                                .line_height(px(14.))
                                                .text_color(theme::muted())
                                                .child(match s.color_merge {
                                                    ColorMerge::Ringan => "Jaga bayangan lembut & detail gradasi.",
                                                    ColorMerge::Sedang => "Seimbang: hapus belang & seam tipis di 1 wilayah tinta.",
                                                    ColorMerge::Maksimal => "Flat bersih ala stiker/sablon (serap bayangan senada hingga ~44%).",
                                                }),
                                        ),
                                )
                            })
                            // Centerline stroke toggle (B&W / Line art)
                            .when(is_bw, |d| {
                                d.child(
                                    div()
                                        .pt(px(2.))
                                        .flex()
                                        .items_start()
                                        .justify_between()
                                        .gap(px(12.))
                                        .child(
                                            div()
                                                .flex_1()
                                                .flex()
                                                .flex_col()
                                                .gap(px(2.))
                                                .child(
                                                    div()
                                                        .text_size(px(12.))
                                                        .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                                        .text_color(theme::ink())
                                                        .child("Garis tengah (Stroke)"),
                                                )
                                                .child(
                                                    div()
                                                        .text_size(px(10.5))
                                                        .line_height(px(15.))
                                                        .text_color(theme::muted())
                                                        .child("Ubah garis tipis menjadi path stroke tunggal siap edit."),
                                                ),
                                        )
                                        .child(
                                            Switch::new("centerline-toggle")
                                                .checked(s.centerline)
                                                .accessibility_label("Garis tengah")
                                                .on_change(cx.listener(|this, checked: &bool, _, cx| {
                                                    this.toggle_centerline(*checked, cx)
                                                })),
                                        ),
                                )
                            })
                            // Remove background toggle
                            .child(
                                div()
                                    .pt(px(4.))
                                    .flex()
                                    .items_start()
                                    .justify_between()
                                    .gap(px(12.))
                                    .child(
                                        div()
                                            .flex_1()
                                            .flex()
                                            .flex_col()
                                            .gap(px(3.))
                                            .child(
                                                div()
                                                    .text_size(px(12.))
                                                    .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                                    .text_color(theme::ink())
                                                    .child("Hapus latar belakang"),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(10.5))
                                                    .line_height(px(15.5))
                                                    .text_color(theme::muted())
                                                    .child(bg_desc),
                                            ),
                                    )
                                    .child(
                                        Switch::new("bg-toggle")
                                            .checked(s.remove_bg)
                                            .accessibility_label("Hapus latar belakang")
                                            .on_change(cx.listener(|this, checked: &bool, _, cx| {
                                                this.toggle_remove_bg(*checked, cx)
                                            })),
                                    ),
                            )
                            // Tolerance slider
                            .when(show_tol, |d| {
                                d.child(slider_field(
                                    "Toleransi latar",
                                    s.tol.to_string(),
                                    &self.tol_slider,
                                ))
                            })
                            // Separator
                            .child(div().h(px(1.)).bg(theme::line()))
                            // AI preprocessing (ONNX local)
                            .child(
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
                                                    .text_size(px(12.))
                                                    .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                                    .text_color(theme::ink())
                                                    .child("Peningkat AI (lokal)"),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(10.))
                                                    .font_features(theme::tabular_nums())
                                                    .text_color(if self.ai_models_ready > 0 || self.ai_custom_model.is_some() {
                                                        theme::status_green()
                                                    } else {
                                                        theme::orange()
                                                    })
                                                    .child(format!("{}/{} model", self.ai_models_ready, self.ai_models_total)),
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
                                            .flex_col()
                                            .gap(px(3.))
                                            .child(
                                                div()
                                                    .flex()
                                                    .gap(px(3.))
                                                    .children(
                                                        [
                                                            AiEnhanceMode::Auto,
                                                            AiEnhanceMode::Off,
                                                            AiEnhanceMode::SpanArt,
                                                        ]
                                                        .into_iter()
                                                        .map(|m| {
                                                            let active = self.ai_mode == m;
                                                            div()
                                                                .id(ElementId::Name(format!("ai-{}", m.label()).into()))
                                                                .cursor_pointer()
                                                                .flex_1()
                                                                .py(px(6.))
                                                                .rounded(px(8.))
                                                                .bg(if active { theme::ink() } else { rgba(0x00000000) })
                                                                .flex()
                                                                .items_center()
                                                                .justify_center()
                                                                .text_size(px(10.5))
                                                                .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                                                .text_color(if active { theme::paper() } else { theme::muted() })
                                                                .on_click(cx.listener(move |this, _, _, cx| this.set_ai_mode(m, cx)))
                                                                .child(m.label())
                                                        }),
                                                    ),
                                            )
                                            .child(
                                                div()
                                                    .flex()
                                                    .gap(px(3.))
                                                    .children(
                                                        [
                                                            AiEnhanceMode::SpanPhoto,
                                                            AiEnhanceMode::RestoreLogo,
                                                            AiEnhanceMode::Custom,
                                                        ]
                                                        .into_iter()
                                                        .map(|m| {
                                                            let active = self.ai_mode == m;
                                                            div()
                                                                .id(ElementId::Name(format!("ai-{}", m.label()).into()))
                                                                .cursor_pointer()
                                                                .flex_1()
                                                                .py(px(6.))
                                                                .rounded(px(8.))
                                                                .bg(if active { theme::ink() } else { rgba(0x00000000) })
                                                                .flex()
                                                                .items_center()
                                                                .justify_center()
                                                                .text_size(px(10.5))
                                                                .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                                                .text_color(if active { theme::paper() } else { theme::muted() })
                                                                .on_click(cx.listener(move |this, _, _, cx| this.set_ai_mode(m, cx)))
                                                                .child(m.label())
                                                        }),
                                                    ),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(10.))
                                            .line_height(px(14.5))
                                            .text_color(theme::muted())
                                            .child(match self.ai_mode {
                                                AiEnhanceMode::Auto => "Smart Router: pilih otomatis Line Art B&W (contour.onnx), Logo (SpanArt/4×), Kartun 2-Layer (Restore 1×/InkFlat + PathRefiner), Foto (SpanPhoto + Gradasi), atau Trace Langsung.".to_string(),
                                                AiEnhanceMode::Off => "Lewati AI untuk gambar yang sudah tajam.".to_string(),
                                                AiEnhanceMode::SpanArt => "SPAN 2× (2x_ModernSpanimationV1, ~2–4 MB): tajamkan tepi logo & ilustrasi flat tanpa halo.".to_string(),
                                                AiEnhanceMode::SpanPhoto => "SPAN 2× (2x_NomosUni_span_multijpg, ~2–4 MB): bersihkan artefak JPEG & noise umum.".to_string(),
                                                AiEnhanceMode::RestoreLogo => "Logolabs restorer 1× (restorer.onnx, FP16/FP32): pulihkan logo/flat-art pada resolusi asli.".to_string(),
                                                AiEnhanceMode::Custom => match &self.ai_custom_model {
                                                    Some(p) => format!(
                                                        "Model kustom: {} (FP16/FP32, skala otomatis).",
                                                        p.file_name().and_then(|n| n.to_str()).unwrap_or("custom.onnx")
                                                    ),
                                                    None => "Pilih file .onnx kustom (SPAN / Compact / Real-ESRGAN / custom).".to_string(),
                                                },
                                            }),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .justify_between()
                                            .gap(px(8.))
                                            .child(
                                                div()
                                                    .id("ai-pick-custom")
                                                    .cursor_pointer()
                                                    .px(px(9.))
                                                    .py(px(5.))
                                                    .rounded(px(8.))
                                                    .bg(theme::paper_2())
                                                    .border_1()
                                                    .border_color(theme::line())
                                                    .hover(|st| st.bg(theme::paper_3()))
                                                    .text_size(px(10.))
                                                    .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                                    .text_color(theme::ink())
                                                    .on_click(cx.listener(|this, _, _, cx| this.open_custom_model_dialog(cx)))
                                                    .child("Pilih model .onnx…"),
                                            )
                                            .when_some(self.ai_last_info.clone(), |d, info| {
                                                d.child(
                                                    div()
                                                        .flex_1()
                                                        .truncate()
                                                        .text_right()
                                                        .text_size(px(9.5))
                                                        .text_color(theme::status_green())
                                                        .child(info),
                                                )
                                            }),
                                    )
                                    .child(
                                        div()
                                            .pt(px(2.))
                                            .flex()
                                            .items_start()
                                            .justify_between()
                                            .gap(px(12.))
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
                                                            .child("Hapus latar AI (BiRefNet / ISNet / u2netp)"),
                                                    )
                                                    .child(
                                                        div()
                                                            .text_size(px(10.))
                                                            .line_height(px(14.))
                                                            .text_color(theme::muted())
                                                            .child("Pisahkan objek utama dari latar foto kompleks dengan dekontaminasi tepi."),
                                                    ),
                                            )
                                            .child(
                                                Switch::new("ai-bg-toggle")
                                                    .checked(self.ai_remove_bg)
                                                    .accessibility_label("Hapus latar AI")
                                                    .on_change(cx.listener(|this, checked: &bool, _, cx| {
                                                        this.toggle_ai_remove_bg(*checked, cx)
                                                    })),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .pt(px(8.))
                                            .border_t_1()
                                            .border_color(theme::line())
                                            .flex()
                                            .flex_col()
                                            .gap(px(7.))
                                            .child(
                                                div()
                                                    .flex()
                                                    .items_start()
                                                    .justify_between()
                                                    .gap(px(12.))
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
                                                                    .child("OCR teks (PP-OCRv5 + FontDNA)"),
                                                            )
                                                            .child(
                                                                div()
                                                                    .text_size(px(10.))
                                                                    .line_height(px(14.))
                                                                    .text_color(theme::muted())
                                                                    .child("Deteksi teks Latin & jaga bold/italic; otomatis fallback ke trace piksel bila ragu."),
                                                            ),
                                                    )
                                                    .child(
                                                        Switch::new("ai-ocr-toggle")
                                                            .checked(self.ai_ocr_enabled)
                                                            .accessibility_label("OCR teks")
                                                            .on_change(cx.listener(|this, checked: &bool, _, cx| {
                                                                this.toggle_ai_ocr(*checked, cx)
                                                            })),
                                                    ),
                                            )
                                            .when(self.ai_ocr_enabled, |this| {
                                                this.child(
                                                    div()
                                                        .flex()
                                                        .flex_col()
                                                        .gap(px(5.))
                                                        .child(
                                                            div()
                                                                .flex()
                                                                .items_center()
                                                                .justify_between()
                                                                .gap(px(8.))
                                                                .child(
                                                                    div()
                                                                        .text_size(px(10.5))
                                                                        .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                                                        .text_color(theme::ink())
                                                                        .child("Hasil OCR"),
                                                                )
                                                                .child(
                                                                    div()
                                                                        .flex()
                                                                        .gap(px(4.))
                                                                        .children(
                                                                            crate::tracer_client::OcrOutputMode::ALL
                                                                                .iter()
                                                                                .copied()
                                                                                .map(|mode| {
                                                                                    let active = self.ai_ocr_output == mode;
                                                                                    let id = match mode {
                                                                                        crate::tracer_client::OcrOutputMode::Curve => "ocr-out-curve",
                                                                                        crate::tracer_client::OcrOutputMode::Text => "ocr-out-text",
                                                                                    };
                                                                                    div()
                                                                                        .id(id)
                                                                                        .cursor_pointer()
                                                                                        .px(px(10.))
                                                                                        .py(px(4.))
                                                                                        .rounded(px(7.))
                                                                                        .border_1()
                                                                                        .border_color(if active { theme::ink() } else { theme::line() })
                                                                                        .bg(if active { theme::ink() } else { theme::paper_2() })
                                                                                        .text_size(px(10.))
                                                                                        .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                                                                        .text_color(if active { theme::paper() } else { theme::ink() })
                                                                                        .on_click(cx.listener(move |this, _, _, cx| {
                                                                                            this.set_ai_ocr_output(mode, cx)
                                                                                        }))
                                                                                        .child(mode.label())
                                                                                }),
                                                                        ),
                                                                ),
                                                        )
                                                        .when(self.ai_ocr_output == crate::tracer_client::OcrOutputMode::Curve, |col| {
                                                            col.child(
                                                                div()
                                                                    .pt(px(2.))
                                                                    .flex()
                                                                    .items_center()
                                                                    .justify_between()
                                                                    .gap(px(8.))
                                                                    .child(
                                                                        div()
                                                                            .text_size(px(10.5))
                                                                            .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                                                            .text_color(theme::ink())
                                                                            .child("Cocokkan font"),
                                                                    )
                                                                    .child(
                                                                        div()
                                                                            .flex()
                                                                            .gap(px(4.))
                                                                            .children(
                                                                                crate::tracer_client::OcrMatchMode::ALL
                                                                                    .iter()
                                                                                    .copied()
                                                                                    .map(|mode| {
                                                                                        let active = self.ai_ocr_match_mode == mode;
                                                                                        let id = match mode {
                                                                                            crate::tracer_client::OcrMatchMode::Strict => "ocr-match-strict",
                                                                                            crate::tracer_client::OcrMatchMode::Closest => "ocr-match-closest",
                                                                                        };
                                                                                        div()
                                                                                            .id(id)
                                                                                            .cursor_pointer()
                                                                                            .px(px(9.))
                                                                                            .py(px(4.))
                                                                                            .rounded(px(7.))
                                                                                            .border_1()
                                                                                            .border_color(if active { theme::ink() } else { theme::line() })
                                                                                            .bg(if active { theme::ink() } else { theme::paper_2() })
                                                                                            .text_size(px(10.))
                                                                                            .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                                                                            .text_color(if active { theme::paper() } else { theme::ink() })
                                                                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                                                                this.set_ai_ocr_match_mode(mode, cx)
                                                                                            }))
                                                                                            .child(mode.label())
                                                                                    }),
                                                                            ),
                                                                    ),
                                                            )
                                                        })
                                                        .child(
                                                            div()
                                                                .text_size(px(9.5))
                                                                .line_height(px(13.5))
                                                                .text_color(theme::muted())
                                                                .child(match (self.ai_ocr_output, self.ai_ocr_match_mode) {
                                                                    (crate::tracer_client::OcrOutputMode::Curve, crate::tracer_client::OcrMatchMode::Strict) => {
                                                                        "Kurva Ketat (<path>): wajib lolos 3-Gate (gaya, rasio, IoU ≥ 0.85) tanpa tag <text>; gagal otomatis fallback trace piksel."
                                                                    }
                                                                    (crate::tracer_client::OcrOutputMode::Curve, crate::tracer_client::OcrMatchMode::Closest) => {
                                                                        "Kurva Paling Mirip (<path>): Storia + FontDNA + Google Fonts OFL (on-demand cache) + tracking fit, tetap blokir salah bold/italic/serif/mono."
                                                                    }
                                                                    (crate::tracer_client::OcrOutputMode::Text, _) => {
                                                                        "Teks (<text>): teks SVG dapat diedit, dengan gaya bold/italic terverifikasi FontDNA (hanya pada teks keyakinan tinggi)."
                                                                    }
                                                                }),
                                                        ),
                                                )
                                            }),
                                    ),
                            ),
                    ),
                        )
                    })
                    // Privacy note
                    .child(
                        div()
                            .p(px(11.))
                            .rounded(px(12.))
                            .bg(rgba(0x1718120d))
                            .flex()
                            .items_start()
                            .gap(px(9.))
                            .child(
                                Icon::new(AssetIcon::Lock)
                                    .size(px(14.))
                                    .text_color(theme::ink()),
                            )
                            .child(
                                div()
                                    .flex_1()
                                    .text_size(px(10.5))
                                    .line_height(px(16.))
                                    .text_color(theme::muted())
                                    .child("Mesin penjiplak Rust berjalan langsung di komputermu. Gambar tidak pernah diunggah ke server."),
                            ),
                    ),
            )
            .into_any_element()
    }

}
