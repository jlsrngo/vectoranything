use super::VectorAnythingApp;
use crate::theme;
use gpui_kit::assets::IconName as AssetIcon;
use gpui_kit::component::{Icon, IconName, Sizable as _};
use gpui_kit::{
    Context, InteractiveElement as _,
    IntoElement,
    ParentElement as _,
    StatefulInteractiveElement as _, Styled as _,
    Window, WindowControlArea, div, px,
};


use super::state::*;
use super::{TITLEBAR_HEIGHT, TOPBAR_HEIGHT};

impl VectorAnythingApp {
    pub(super) fn render_title_bar(&self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let is_max = window.is_maximized() || window.is_fullscreen();
        let max_icon = if is_max {
            IconName::WindowRestore
        } else {
            IconName::WindowMaximize
        };

        div()
            .flex_none()
            .h(px(TITLEBAR_HEIGHT))
            .w_full()
            .bg(theme::paper())
            .border_b_1()
            .border_color(theme::line())
            .flex()
            .items_center()
            .justify_between()
            .child(
                div()
                    .flex_1()
                    .h_full()
                    .pl(px(14.))
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .window_control_area(WindowControlArea::Drag)
                    .child(
                        div()
                            .size(px(16.))
                            .rounded(px(4.))
                            .bg(theme::orange())
                            .flex()
                            .items_center()
                            .justify_center()
                            .child(Icon::new(AssetIcon::Spline).size(px(10.)).text_color(theme::ink())),
                    )
                    .child(
                        div()
                            .text_size(px(11.5))
                            .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                            .text_color(theme::muted())
                            .child("VectorAnything"),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .h_full()
                    .child(
                        div()
                            .id("win-min")
                            .w(px(44.))
                            .h_full()
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_color(theme::ink())
                            .hover(|s| s.bg(theme::paper_2()))
                            .window_control_area(WindowControlArea::Min)
                            .on_click(|_, window, _| window.minimize_window())
                            .child(Icon::new(IconName::WindowMinimize).small()),
                    )
                    .child(
                        div()
                            .id("win-max")
                            .w(px(44.))
                            .h_full()
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_color(theme::ink())
                            .hover(|s| s.bg(theme::paper_2()))
                            .window_control_area(WindowControlArea::Max)
                            .on_click(|_, window, _| window.zoom_window())
                            .child(Icon::new(max_icon).small()),
                    )
                    .child(
                        div()
                            .id("win-close")
                            .w(px(44.))
                            .h_full()
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_color(theme::ink())
                            .hover(|s| s.bg(theme::orange()).text_color(theme::orange_ink()))
                            .window_control_area(WindowControlArea::Close)
                            .on_click(cx.listener(|_, _, window, _| window.remove_window()))
                            .child(Icon::new(IconName::WindowClose).small()),
                    ),
            )
    }

    pub(super) fn render_topbar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex_none()
            .h(px(TOPBAR_HEIGHT))
            .px(px(28.))
            .bg(theme::paper())
            .border_b_1()
            .border_color(theme::line())
            .flex()
            .items_center()
            .justify_between()
            .child(
                div()
                    .id("brand-home")
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .gap(px(11.))
                    .on_click(cx.listener(|this, _, _, cx| this.remove_source(cx)))
                    .child(
                        div()
                            .size(px(38.))
                            .rounded(px(11.))
                            .bg(theme::orange())
                            .flex()
                            .items_center()
                            .justify_center()
                            .child(
                                Icon::new(AssetIcon::Spline)
                                    .size(px(22.))
                                    .text_color(theme::ink()),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_baseline()
                            .text_size(px(21.))
                            .text_color(theme::ink())
                            .child(
                                div()
                                    .font_weight(gpui_kit::FontWeight::EXTRA_BOLD)
                                    .child("Vector"),
                            )
                            .child(
                                div()
                                    .italic()
                                    .font_weight(gpui_kit::FontWeight::NORMAL)
                                    .text_size(px(24.))
                                    .text_color(theme::ink())
                                    .child("Anything"),
                            ),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .px(px(13.))
                    .py(px(6.))
                    .rounded_full()
                    .border_1()
                    .border_color(theme::line())
                    .bg(theme::surface())
                    .child(
                        div()
                            .size(px(7.))
                            .rounded_full()
                            .bg(theme::status_green()),
                    )
                    .child(
                        div()
                            .text_size(px(10.5))
                            .font_weight(gpui_kit::FontWeight::MEDIUM)
                            .text_color(theme::muted())
                            .child(if cfg!(feature = "engine") {
                                "MESIN RUST · DIPROSES LOKAL"
                            } else {
                                "MODE STUB UI · TANPA MESIN"
                            }),
                    ),
            )
            .child(
                div()
                    .id("github-btn")
                    .cursor_pointer()
                    .h(px(36.))
                    .px(px(13.))
                    .rounded(px(10.))
                    .border_1()
                    .border_color(theme::line())
                    .bg(theme::surface())
                    .hover(|s| s.border_color(theme::line_strong()).bg(theme::paper_2()))
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .on_click(|_, _, cx| cx.open_url("https://github.com/jlsrngo/vectoranything"))
                    .child(Icon::new(IconName::Github).size(px(15.)).text_color(theme::ink()))
                    .child(
                        div()
                            .text_size(px(12.))
                            .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                            .text_color(theme::ink())
                            .child("GitHub"),
                    ),
            )
    }


    pub(super) fn render_toasts(&self) -> impl IntoElement {
        div()
            .absolute()
            .left_0()
            .right_0()
            .bottom(px(24.))
            .flex()
            .flex_col()
            .items_center()
            .gap(px(8.))
            .children(self.toasts.iter().map(|t| {
                let (icon, color) = match t.kind {
                    ToastKind::Ok => (IconName::Check, theme::lime()),
                    ToastKind::Error => (IconName::CircleAlert, theme::orange()),
                };
                div()
                    .px(px(15.))
                    .py(px(10.))
                    .rounded(px(12.))
                    .bg(theme::ink())
                    .border_1()
                    .border_color(theme::dark_line())
                    .flex()
                    .items_center()
                    .gap(px(9.))
                    .child(Icon::new(icon).size(px(15.)).text_color(color))
                    .child(
                        div()
                            .text_size(px(12.))
                            .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                            .text_color(theme::paper())
                            .child(t.text.clone()),
                    )
            }))
    }
}
