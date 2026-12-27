use super::VectorAnythingApp;
use super::state::SliderField;
use crate::theme;
use gpui_kit::component::slider::{Slider, SliderEvent, SliderState};
use gpui_kit::{
    App, Context, Entity, InteractiveElement as _, IntoElement, ParentElement as _,
    StatefulInteractiveElement as _, Styled as _, Subscription, Window, div, prelude::FluentBuilder as _, px, rgba,
};

pub(super) fn bind_slider(
    entity: &Entity<SliderState>,
    window: &mut Window,
    cx: &mut Context<VectorAnythingApp>,
    field: SliderField,
) -> Subscription {
    cx.subscribe_in(entity, window, move |this, _, event: &SliderEvent, _, cx| match event {
        SliderEvent::Change(val) => this.apply_slider(field, val.start(), false, cx),
        SliderEvent::Release(val) => this.apply_slider(field, val.start(), true, cx),
    })
}

pub(super) fn section_head(
    eyebrow: &'static str,
    action_label: &'static str,
    action_id: &'static str,
    on_click: impl Fn(&gpui_kit::ClickEvent, &mut Window, &mut App) + 'static,
) -> impl IntoElement {
    div()
        .flex()
        .items_center()
        .justify_between()
        .child(
            div()
                .text_size(px(10.))
                .font_weight(gpui_kit::FontWeight::BOLD)
                .text_color(theme::muted())
                .child(eyebrow),
        )
        .child(
            div()
                .id(action_id)
                .cursor_pointer()
                .text_size(px(11.5))
                .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                .text_color(theme::ink())
                .hover(|s| s.text_color(theme::orange()))
                .on_click(on_click)
                .child(action_label),
        )
}

pub(super) fn slider_field(label: &'static str, value: String, state: &Entity<SliderState>) -> impl IntoElement {
    div()
        .flex()
        .flex_col()
        .gap(px(5.))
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
                        .child(label),
                )
                .child(
                    div()
                        .px(px(7.))
                        .py(px(2.))
                        .rounded(px(6.))
                        .bg(theme::surface())
                        .border_1()
                        .border_color(theme::line())
                        .text_size(px(10.))
                        .font_features(theme::tabular_nums())
                        .text_color(theme::ink())
                        .child(value),
                ),
        )
        .child(Slider::new(state))
}

pub(super) fn stat_cell(value: String, label: &'static str, first: bool) -> impl IntoElement {
    div()
        .px(px(11.))
        .when(!first, |d| d.border_l_1().border_color(theme::dark_line()))
        .flex()
        .items_baseline()
        .gap(px(4.))
        .child(
            div()
                .text_size(px(11.5))
                .font_weight(gpui_kit::FontWeight::MEDIUM)
                .font_features(theme::tabular_nums())
                .text_color(theme::paper())
                .child(value),
        )
        .child(
            div()
                .text_size(px(10.))
                .text_color(theme::dark_muted())
                .child(label),
        )
}

pub(super) fn compare_tag(label: &'static str, left: bool) -> impl IntoElement {
    div()
        .absolute()
        .top(px(12.))
        .when(left, |d| d.left(px(12.)))
        .when(!left, |d| d.right(px(12.)))
        .px(px(9.))
        .py(px(4.))
        .rounded_full()
        .bg(rgba(0x171812cc))
        .text_size(px(9.))
        .font_weight(gpui_kit::FontWeight::MEDIUM)
        .text_color(theme::paper())
        .child(label)
}

/// Generates a lightweight tiled checkerboard under transparent previews.
pub(super) fn render_checkerboard(width: f32, height: f32) -> impl IntoElement {
    // ponytail: capped to 36x28 grid cells so large zoomed boards stay instant; upgrade to a repeating shader/image if ultra-dense checker is needed.
    let tile = 20.0f32.max(width / 36.0).max(height / 28.0);
    let cols = (width / tile).ceil() as usize;
    let rows = (height / tile).ceil() as usize;
    div()
        .absolute()
        .inset_0()
        .flex()
        .flex_col()
        .children((0..rows).map(move |r| {
            div()
                .flex_none()
                .h(px(tile))
                .w(px(width))
                .flex()
                .children((0..cols).map(move |c| {
                    let dark = (r + c) % 2 == 0;
                    div().flex_none().w(px(tile)).h(px(tile)).bg(if dark {
                        rgba(0xdfd8c9ff)
                    } else {
                        rgba(0xf8f5eeff)
                    })
                }))
        }))
}

