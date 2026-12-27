use super::VectorAnythingApp;
use crate::samples::SampleKind;
use crate::theme;
use gpui_kit::assets::IconName as AssetIcon;
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::{Icon, IconName};
use gpui_kit::{
    Context, ElementId, InteractiveElement as _,
    IntoElement, ObjectFit,
    ParentElement as _, RenderImage,
    StatefulInteractiveElement as _, Styled as _, StyledImage as _, div, img, prelude::FluentBuilder as _, px, rgba,
};
use std::sync::Arc;



impl VectorAnythingApp {
    pub(super) fn render_hero(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let samples_main = self.sample_previews.iter().find(|(k, _)| *k == SampleKind::Senja);
        let samples_logo = self.sample_previews.iter().find(|(k, _)| *k == SampleKind::Logo);
        let samples_photo = self.sample_previews.iter().find(|(k, _)| *k == SampleKind::Photo);

        div()
            .flex_1()
            .w_full()
            .bg(theme::paper())
            .overflow_y_scrollbar()
            .child(
                div()
                    .w_full()
                    .max_w(px(1320.))
                    .mx_auto()
                    .px(px(48.))
                    .py(px(46.))
                    .flex()
                    .items_center()
                    .gap(px(52.))
                    // Left column
                    .child(
                        div()
                            .flex_1()
                            .min_w(px(380.))
                            .flex()
                            .flex_col()
                            // Eyebrow
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(9.))
                                    .child(
                                        div()
                                            .w(px(18.))
                                            .h(px(2.))
                                            .rounded(px(2.))
                                            .bg(theme::orange()),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(10.5))
                                            .font_weight(gpui_kit::FontWeight::MEDIUM)
                                            .text_color(theme::muted())
                                            .child("RASTER KE VEKTOR · APLIKASI DESKTOP LOKAL"),
                                    ),
                            )
                            // Headline
                            .child(
                                div()
                                    .mt(px(18.))
                                    .flex()
                                    .flex_col()
                                    .child(
                                        div()
                                            .text_size(px(58.))
                                            .line_height(px(60.))
                                            .font_weight(gpui_kit::FontWeight::EXTRA_BOLD)
                                            .text_color(theme::ink())
                                            .child("Gambar apa pun,"),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .items_baseline()
                                            .gap(px(12.))
                                            .child(
                                                div()
                                                    .text_size(px(58.))
                                                    .line_height(px(62.))
                                                    .font_weight(gpui_kit::FontWeight::EXTRA_BOLD)
                                                    .text_color(theme::ink())
                                                    .child("jadi"),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(64.))
                                                    .line_height(px(62.))
                                                    .italic()
                                                    .font_weight(gpui_kit::FontWeight::NORMAL)
                                                    .text_color(theme::orange())
                                                    .child("vektor."),
                                            ),
                                    ),
                            )
                            // Lead
                            .child(
                                div()
                                    .mt(px(18.))
                                    .max_w(px(540.))
                                    .text_size(px(16.))
                                    .line_height(px(26.))
                                    .text_color(theme::muted_lead())
                                    .child("Ubah foto, logo, sketsa, atau ilustrasi menjadi SVG tajam yang bisa diedit. Mesin penjiplak Rust berjalan lokal di perangkatmu — tanpa unggah, tanpa akun."),
                            )
                            // Dropzone button
                            .child(
                                div()
                                    .id("hero-drop")
                                    .cursor_pointer()
                                    .mt(px(28.))
                                    .w_full()
                                    .p(px(18.))
                                    .rounded(px(18.))
                                    .bg(theme::surface())
                                    .border_2()
                                    .border_dashed()
                                    .border_color(theme::line_dashed())
                                    .hover(|s| s.border_color(theme::ink()).bg(rgba(0xfffdf8ff)))
                                    .flex()
                                    .items_center()
                                    .gap(px(15.))
                                    .on_click(cx.listener(|this, _, _, cx| this.open_file_dialog(cx)))
                                    .child(
                                        div()
                                            .flex_none()
                                            .size(px(48.))
                                            .rounded(px(14.))
                                            .bg(theme::orange())
                                            .flex()
                                            .items_center()
                                            .justify_center()
                                            .child(
                                                Icon::new(AssetIcon::Upload)
                                                    .size(px(22.))
                                                    .text_color(theme::ink()),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .flex_1()
                                            .flex()
                                            .flex_col()
                                            .gap(px(2.))
                                            .child(
                                                div()
                                                    .text_size(px(15.5))
                                                    .font_weight(gpui_kit::FontWeight::BOLD)
                                                    .text_color(theme::ink())
                                                    .child("Tarik gambar ke sini"),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(12.5))
                                                    .text_color(theme::muted())
                                                    .child("atau klik untuk memilih file dari perangkat"),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .flex_none()
                                            .size(px(34.))
                                            .rounded_full()
                                            .border_1()
                                            .border_color(theme::line())
                                            .flex()
                                            .items_center()
                                            .justify_center()
                                            .child(
                                                Icon::new(IconName::ArrowRight)
                                                    .size(px(15.))
                                                    .text_color(theme::ink()),
                                            ),
                                    ),
                            )
                            // Format row
                            .child(
                                div()
                                    .mt(px(16.))
                                    .flex()
                                    .flex_wrap()
                                    .items_center()
                                    .gap(px(6.))
                                    .child(
                                        div()
                                            .mr(px(4.))
                                            .text_size(px(10.5))
                                            .font_weight(gpui_kit::FontWeight::MEDIUM)
                                            .text_color(theme::muted())
                                            .child("FORMAT"),
                                    )
                                    .children(["PNG", "JPG", "WEBP", "GIF", "BMP", "SVG"].into_iter().map(|ext| {
                                        div()
                                            .px(px(8.))
                                            .py(px(3.))
                                            .rounded(px(6.))
                                            .border_1()
                                            .border_color(theme::line())
                                            .bg(theme::paper_2())
                                            .text_size(px(10.))
                                            .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                            .text_color(theme::ink())
                                            .child(ext)
                                    }))
                                    .child(
                                        div()
                                            .ml(px(6.))
                                            .text_size(px(11.5))
                                            .text_color(theme::muted())
                                            .child("juga bisa tempel dengan Ctrl+V"),
                                    ),
                            )
                            // Bullet points
                            .child(
                                div()
                                    .mt(px(22.))
                                    .flex()
                                    .flex_col()
                                    .gap(px(9.))
                                    .children([
                                        "SVG murni, bukan gambar tersemat",
                                        "Hingga 24 warna & kurva Bézier halus",
                                        "Privat: semua proses di perangkatmu",
                                    ].into_iter().map(|txt| {
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(9.))
                                            .child(
                                                Icon::new(IconName::Check)
                                                    .size(px(14.))
                                                    .text_color(theme::orange()),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(13.))
                                                    .text_color(theme::ink())
                                                    .child(txt),
                                            )
                                    })),
                            ),
                    )
                    // Right column: sample gallery
                    .child(
                        div()
                            .flex_1()
                            .min_w(px(360.))
                            .flex()
                            .flex_col()
                            .gap(px(14.))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_size(px(10.5))
                                            .font_weight(gpui_kit::FontWeight::BOLD)
                                            .text_color(theme::muted())
                                            .child("COBA CONTOH"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .text_color(theme::muted())
                                            .child("Klik untuk langsung menjelajah"),
                                    ),
                            )
                            .child(self.render_sample_card(
                                SampleKind::Senja,
                                samples_main.map(|(_, i)| i.clone()),
                                true,
                                cx,
                            ))
                            .child(
                                div()
                                    .flex()
                                    .gap(px(14.))
                                    .child(
                                        div().flex_1().child(self.render_sample_card(
                                            SampleKind::Logo,
                                            samples_logo.map(|(_, i)| i.clone()),
                                            false,
                                            cx,
                                        )),
                                    )
                                    .child(
                                        div().flex_1().child(self.render_sample_card(
                                            SampleKind::Photo,
                                            samples_photo.map(|(_, i)| i.clone()),
                                            false,
                                            cx,
                                        )),
                                    ),
                            )
                            .child(
                                div()
                                    .mt(px(4.))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .gap(px(7.))
                                    .text_size(px(11.5))
                                    .text_color(theme::muted())
                                    .child("Dibangun dengan")
                                    .child(
                                        div()
                                            .px(px(7.))
                                            .py(px(2.))
                                            .rounded(px(5.))
                                            .bg(theme::ink())
                                            .text_size(px(10.))
                                            .font_weight(gpui_kit::FontWeight::BOLD)
                                            .text_color(theme::paper())
                                            .child("Rust · GPUI"),
                                    )
                                    .child("· kode terbuka di GitHub"),
                            ),
                    ),
            )
    }

    pub(super) fn render_sample_card(
        &self,
        kind: SampleKind,
        preview: Option<Arc<RenderImage>>,
        wide: bool,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let h = if wide { 246. } else { 188. };
        div()
            .id(ElementId::Name(format!("sample-{}", kind.export_base()).into()))
            .cursor_pointer()
            .relative()
            .w_full()
            .h(px(h))
            .rounded(px(18.))
            .overflow_hidden()
            .border_1()
            .border_color(theme::line())
            .bg(theme::ink_dark_board())
            .hover(|s| s.border_color(theme::orange()))
            .on_click(cx.listener(move |this, _, window, cx| this.load_sample(kind, window, cx)))
            .when_some(preview, |this, image| {
                this.child(img(image).size_full().object_fit(ObjectFit::Cover))
            })
            // Subtle bottom gradient scrim so caption stays readable
            .child(
                div()
                    .absolute()
                    .left_0()
                    .right_0()
                    .bottom_0()
                    .h(px(78.))
                    .bg(rgba(0x141510b8)),
            )
            // Tag badge
            .child(
                div()
                    .absolute()
                    .top(px(12.))
                    .left(px(12.))
                    .px(px(9.))
                    .py(px(4.))
                    .rounded_full()
                    .bg(rgba(0x171812cc))
                    .text_size(px(9.5))
                    .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                    .text_color(theme::paper())
                    .child(kind.tag().to_uppercase()),
            )
            // Arrow badge
            .child(
                div()
                    .absolute()
                    .top(px(12.))
                    .right(px(12.))
                    .size(px(28.))
                    .rounded_full()
                    .bg(rgba(0xf4f0e6e6))
                    .flex()
                    .items_center()
                    .justify_center()
                    .child(
                        Icon::new(AssetIcon::ArrowUpRight)
                            .size(px(14.))
                            .text_color(theme::ink()),
                    ),
            )
            // Caption
            .child(
                div()
                    .absolute()
                    .left(px(14.))
                    .right(px(14.))
                    .bottom(px(12.))
                    .flex()
                    .flex_col()
                    .gap(px(2.))
                    .child(
                        div()
                            .text_size(px(14.5))
                            .font_weight(gpui_kit::FontWeight::BOLD)
                            .text_color(theme::paper())
                            .child(kind.title()),
                    )
                    .child(
                        div()
                            .text_size(px(11.5))
                            .text_color(rgba(0xf4f0e6cc))
                            .child(kind.subtitle()),
                    ),
            )
    }

}
