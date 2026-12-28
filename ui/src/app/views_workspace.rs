use super::VectorAnythingApp;
use crate::theme;
use gpui_kit::assets::IconName as AssetIcon;
use gpui_kit::component::spinner::Spinner;
use gpui_kit::component::{Icon, IconName, Sizable as _, Size};
use gpui_kit::{
    ClipboardItem, Context, ElementId, InteractiveElement as _,
    IntoElement, MouseButton, MouseDownEvent, ObjectFit,
    ParentElement as _,
    StatefulInteractiveElement as _, Styled as _, StyledImage as _,
    Window, div, img, prelude::FluentBuilder as _, px, rgba,
};


use super::state::*;
use super::{RESULTBAR_HEIGHT, SIDEBAR_WIDTH, STAGE_PADDING, TITLEBAR_HEIGHT, TOOLBAR_HEIGHT, TOPBAR_HEIGHT, ZOOM_STEPS};
use super::format::*;
use super::widgets::*;

impl VectorAnythingApp {
    pub(super) fn render_workspace(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex_1()
            .h_full()
            .min_w_0()
            .bg(theme::ink())
            .flex()
            .flex_col()
            .child(self.render_toolbar(cx))
            .child(self.render_stage(window, cx))
            .child(self.render_resultbar(cx))
    }

    pub(super) fn render_toolbar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let zoom_pct = format!("{}%", (self.zoom * 100.0).round() as u32);
        let can_zoom_out = self.zoom > ZOOM_STEPS[0] + 1e-4;
        let can_zoom_in = self.zoom < ZOOM_STEPS[ZOOM_STEPS.len() - 1] - 1e-4;

        div()
            .flex_none()
            .h(px(TOOLBAR_HEIGHT))
            .px(px(22.))
            .bg(theme::ink_toolbar())
            .border_b_1()
            .border_color(theme::dark_line())
            .flex()
            .items_center()
            .justify_between()
            .child(
                div()
                    .p(px(3.))
                    .rounded(px(11.))
                    .bg(theme::dark_surface())
                    .border_1()
                    .border_color(theme::dark_line())
                    .flex()
                    .gap(px(2.))
                    .children([
                        (ViewMode::Vector, "Vektor", AssetIcon::Spline),
                        (ViewMode::Original, "Asli", AssetIcon::Image),
                        (ViewMode::Compare, "Banding", AssetIcon::ArrowLeftRight),
                    ].into_iter().map(|(mode, label, icon)| {
                        let active = self.view == mode;
                        div()
                            .id(ElementId::Name(format!("view-{label}").into()))
                            .cursor_pointer()
                            .px(px(13.))
                            .py(px(6.))
                            .rounded(px(8.))
                            .bg(if active { theme::paper() } else { rgba(0x00000000) })
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.view = mode;
                                cx.notify();
                            }))
                            .child(Icon::new(icon).size(px(13.)).text_color(if active {
                                theme::ink()
                            } else {
                                theme::dark_muted()
                            }))
                            .child(
                                div()
                                    .text_size(px(11.5))
                                    .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                    .text_color(if active {
                                        theme::ink()
                                    } else {
                                        theme::dark_muted()
                                    })
                                    .child(label),
                            )
                    })),
            )
            .child(
                div()
                    .p(px(3.))
                    .rounded(px(11.))
                    .bg(theme::dark_surface())
                    .border_1()
                    .border_color(theme::dark_line())
                    .flex()
                    .items_center()
                    .gap(px(2.))
                    .child({
                        let active = self.canvas_tool == CanvasTool::Eyedropper;
                        div()
                            .id("tool-pipet")
                            .cursor_pointer()
                            .px(px(10.))
                            .py(px(6.))
                            .rounded(px(8.))
                            .bg(if active { theme::orange() } else { rgba(0x00000000) })
                            .text_size(px(11.))
                            .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                            .text_color(if active { theme::orange_ink() } else { theme::dark_muted() })
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.view = ViewMode::Vector;
                                this.canvas_tool = if this.canvas_tool == CanvasTool::Eyedropper {
                                    CanvasTool::None
                                } else {
                                    CanvasTool::Eyedropper
                                };
                                cx.notify();
                            }))
                            .child("Pipet")
                    })
                    .child({
                        let active = self.canvas_tool == CanvasTool::PaintWeld;
                        let dot_color = self
                            .picked_color
                            .as_deref()
                            .map(parse_hex_color)
                            .unwrap_or_else(theme::dark_muted);
                        div()
                            .id("tool-paint-weld")
                            .cursor_pointer()
                            .px(px(10.))
                            .py(px(6.))
                            .rounded(px(8.))
                            .bg(if active { theme::orange() } else { rgba(0x00000000) })
                            .flex()
                            .items_center()
                            .gap(px(5.))
                            .text_size(px(11.))
                            .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                            .text_color(if active { theme::orange_ink() } else { theme::dark_muted() })
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.view = ViewMode::Vector;
                                if this.canvas_tool == CanvasTool::PaintWeld {
                                    this.canvas_tool = CanvasTool::None;
                                } else if this.picked_color.is_some() {
                                    this.canvas_tool = CanvasTool::PaintWeld;
                                } else {
                                    this.canvas_tool = CanvasTool::Eyedropper;
                                    this.push_toast(
                                        "Pilih warna dulu (klik objek di kanvas atau palet di bawah)",
                                        ToastKind::Ok,
                                        2000,
                                        cx,
                                    );
                                }
                                cx.notify();
                            }))
                            .child(
                                div()
                                    .size(px(10.))
                                    .rounded_full()
                                    .border_1()
                                    .border_color(if active { theme::ink() } else { rgba(0xf4f0e655) })
                                    .bg(dot_color),
                            )
                            .child("Cat & Weld")
                    })
                    .when(!self.edit_undo_stack.is_empty(), |d| {
                        d.child(
                            div()
                                .id("tool-undo-paint")
                                .cursor_pointer()
                                .px(px(9.))
                                .py(px(6.))
                                .rounded(px(8.))
                                .hover(|s| s.bg(rgba(0xf4f0e61a)))
                                .text_size(px(11.))
                                .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                .text_color(theme::paper())
                                .on_click(cx.listener(|this, _, _, cx| this.undo_paint(cx)))
                                .child("Undo"),
                        )
                    }),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(9.))
                    // Backdrop dots
                    .child(
                        div()
                            .p(px(4.))
                            .rounded(px(10.))
                            .bg(theme::dark_surface())
                            .border_1()
                            .border_color(theme::dark_line())
                            .flex()
                            .items_center()
                            .gap(px(5.))
                            .child(
                                div()
                                    .pl(px(5.))
                                    .pr(px(2.))
                                    .text_size(px(9.))
                                    .font_weight(gpui_kit::FontWeight::MEDIUM)
                                    .text_color(theme::dark_muted())
                                    .child("LATAR"),
                            )
                            .children([
                                (Backdrop::Checker, "checker"),
                                (Backdrop::Light, "light"),
                                (Backdrop::Dark, "dark"),
                            ].into_iter().map(|(bd, name)| {
                                let active = self.backdrop == bd;
                                div()
                                    .id(ElementId::Name(format!("bg-{name}").into()))
                                    .cursor_pointer()
                                    .size(px(20.))
                                    .rounded_full()
                                    .border_2()
                                    .border_color(if active {
                                        theme::orange()
                                    } else {
                                        rgba(0xf4f0e638)
                                    })
                                    .overflow_hidden()
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.backdrop = bd;
                                        cx.notify();
                                    }))
                                    .child(match bd {
                                        Backdrop::Checker => div()
                                            .size_full()
                                            .flex()
                                            .flex_wrap()
                                            .child(div().w_1_2().h_1_2().bg(rgba(0xd8d1c2ff)))
                                            .child(div().w_1_2().h_1_2().bg(rgba(0xf5f0e5ff)))
                                            .child(div().w_1_2().h_1_2().bg(rgba(0xf5f0e5ff)))
                                            .child(div().w_1_2().h_1_2().bg(rgba(0xd8d1c2ff))),
                                        Backdrop::Light => div().size_full().bg(theme::paper()),
                                        Backdrop::Dark => div().size_full().bg(theme::ink_dark_dot()),
                                    })
                            })),
                    )
                    // Zoom controls
                    .child(
                        div()
                            .p(px(3.))
                            .rounded(px(10.))
                            .bg(theme::dark_surface())
                            .border_1()
                            .border_color(theme::dark_line())
                            .flex()
                            .items_center()
                            .gap(px(2.))
                            .child(
                                div()
                                    .id("zoom-out")
                                    .cursor_pointer()
                                    .size(px(28.))
                                    .rounded(px(7.))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .text_size(px(16.))
                                    .text_color(if can_zoom_out {
                                        theme::paper()
                                    } else {
                                        theme::dark_muted()
                                    })
                                    .when(can_zoom_out, |d| {
                                        d.hover(|s| s.bg(rgba(0xf4f0e61f))).on_click(
                                            cx.listener(|this, _, _, cx| this.step_zoom(-1, cx)),
                                        )
                                    })
                                    .child("−"),
                            )
                            .child(
                                div()
                                    .id("zoom-reset")
                                    .cursor_pointer()
                                    .min_w(px(44.))
                                    .h(px(28.))
                                    .px(px(4.))
                                    .rounded(px(7.))
                                    .hover(|s| s.bg(rgba(0xf4f0e61f)))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .text_size(px(10.))
                                    .font_features(theme::tabular_nums())
                                    .text_color(theme::paper())
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.zoom = 1.0;
                                        cx.notify();
                                    }))
                                    .child(zoom_pct),
                            )
                            .child(
                                div()
                                    .id("zoom-in")
                                    .cursor_pointer()
                                    .size(px(28.))
                                    .rounded(px(7.))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .text_size(px(16.))
                                    .text_color(if can_zoom_in {
                                        theme::paper()
                                    } else {
                                        theme::dark_muted()
                                    })
                                    .when(can_zoom_in, |d| {
                                        d.hover(|s| s.bg(rgba(0xf4f0e61f))).on_click(
                                            cx.listener(|this, _, _, cx| this.step_zoom(1, cx)),
                                        )
                                    })
                                    .child("+"),
                            ),
                    ),
            )
    }

    pub(super) fn render_stage(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let Some(src) = &self.source else {
            return div().flex_1().into_any_element();
        };
        let vp = window.viewport_size();
        let stage_w = (f32::from(vp.width) - SIDEBAR_WIDTH).max(200.0);
        let stage_h = (f32::from(vp.height) - TITLEBAR_HEIGHT - TOPBAR_HEIGHT - TOOLBAR_HEIGHT - RESULTBAR_HEIGHT).max(160.0);
        let avail_w = (stage_w - STAGE_PADDING * 2.0).max(60.0);
        let avail_h = (stage_h - STAGE_PADDING * 2.0).max(60.0);
        let aspect = (src.width as f32) / (src.height.max(1) as f32);
        let (fit_w, fit_h) = if avail_w / aspect <= avail_h {
            (avail_w, avail_w / aspect)
        } else {
            (avail_h * aspect, avail_h)
        };
        let board_w = (fit_w * self.zoom).floor().max(20.0);
        let board_h = (fit_h * self.zoom).floor().max(20.0);
        // Track artboard bounds inside viewport so compare-drag and paint/pick map accurately.
        self.last_artboard_origin_x = SIDEBAR_WIDTH + ((stage_w - board_w) / 2.0).max(STAGE_PADDING);
        self.last_artboard_origin_y = TITLEBAR_HEIGHT
            + TOPBAR_HEIGHT
            + TOOLBAR_HEIGHT
            + ((stage_h - board_h) / 2.0).max(STAGE_PADDING);
        self.last_artboard_width = board_w;
        self.last_artboard_height = board_h;

        let orig_img = src.preview.clone();
        let vec_img = self.result.as_ref().map(|r| r.image.clone());
        let show_veil = self.tracing && self.result.is_none() && self.trace_error.is_none();
        let compare_mode = self.view == ViewMode::Compare && vec_img.is_some();
        let paint_mode = self.view == ViewMode::Vector
            && vec_img.is_some()
            && self.canvas_tool != CanvasTool::None;
        let split_x = (board_w * self.compare_pos).round();

        let backdrop_bg = match self.backdrop {
            Backdrop::Checker => rgba(0xf8f5eeff),
            Backdrop::Light => theme::paper(),
            Backdrop::Dark => theme::ink_dark_board(),
        };

        let mut artboard = div()
            .id("artboard")
            .relative()
            .flex_none()
            .w(px(board_w))
            .h(px(board_h))
            .rounded(px(4.))
            .overflow_hidden()
            .border_1()
            .border_color(if paint_mode { theme::orange() } else { theme::dark_line() })
            .bg(backdrop_bg);

        if compare_mode {
            artboard = artboard.on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, ev: &MouseDownEvent, _, cx| {
                    this.compare_dragging = true;
                    this.update_compare_from_x(f32::from(ev.position.x), cx);
                }),
            );
        } else if paint_mode {
            artboard = artboard.cursor_pointer().on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, ev: &MouseDownEvent, _, cx| {
                    this.handle_artboard_paint_click(
                        f32::from(ev.position.x),
                        f32::from(ev.position.y),
                        cx,
                    );
                }),
            );
        }

        // Checkerboard background when selected
        if self.backdrop == Backdrop::Checker {
            artboard = artboard.child(render_checkerboard(board_w, board_h));
        }

        // Layer stack
        match self.view {
            ViewMode::Vector => {
                if let Some(v) = vec_img {
                    artboard = artboard.child(
                        div()
                            .absolute()
                            .inset_0()
                            .child(img(v).size_full().object_fit(ObjectFit::Fill)),
                    );
                }
            }
            ViewMode::Original => {
                artboard = artboard.child(
                    div()
                        .absolute()
                        .inset_0()
                        .child(img(orig_img).size_full().object_fit(ObjectFit::Fill)),
                );
            }
            ViewMode::Compare => {
                if let Some(v) = vec_img {
                    artboard = artboard
                        .child(
                            div()
                                .absolute()
                                .inset_0()
                                .child(img(v).size_full().object_fit(ObjectFit::Fill)),
                        )
                        .child(
                            div()
                                .absolute()
                                .top_0()
                                .left_0()
                                .w(px(split_x))
                                .h(px(board_h))
                                .overflow_hidden()
                                .child(
                                    img(orig_img)
                                        .flex_none()
                                        .w(px(board_w))
                                        .h(px(board_h))
                                        .object_fit(ObjectFit::Fill),
                                ),
                        )
                        // Divider line + grip
                        .child(
                            div()
                                .absolute()
                                .top_0()
                                .bottom_0()
                                .left(px(split_x - 1.0))
                                .w(px(2.))
                                .bg(theme::paper()),
                        )
                        .child(
                            div()
                                .absolute()
                                .top(px((board_h / 2.0) - 19.0))
                                .left(px(split_x - 19.0))
                                .size(px(38.))
                                .rounded_full()
                                .bg(theme::paper())
                                .border_1()
                                .border_color(theme::line())
                                .flex()
                                .items_center()
                                .justify_center()
                                .child(
                                    Icon::new(AssetIcon::ArrowLeftRight)
                                        .size(px(15.))
                                        .text_color(theme::ink()),
                                ),
                        )
                        .child(compare_tag("ASLI", true))
                        .child(compare_tag("VEKTOR", false));
                } else {
                    artboard = artboard.child(
                        div()
                            .absolute()
                            .inset_0()
                            .child(img(orig_img).size_full().object_fit(ObjectFit::Fill)),
                    );
                }
            }
        }

        div()
            .relative()
            .flex_1()
            .min_h_0()
            .min_w_0()
            .bg(theme::ink_stage())
            .overflow_hidden()
            .child(
                div()
                    .size_full()
                    .p(px(STAGE_PADDING))
                    .flex()
                    .items_center()
                    .justify_center()
                    .child(artboard),
            )
            // Floating tracing pill
            .when(self.tracing, |d| {
                d.child(
                    div()
                        .absolute()
                        .top(px(16.))
                        .left_0()
                        .right_0()
                        .flex()
                        .justify_center()
                        .child(
                            div()
                                .px(px(14.))
                                .py(px(7.))
                                .rounded_full()
                                .bg(rgba(0x141510de))
                                .border_1()
                                .border_color(theme::dark_line())
                                .flex()
                                .items_center()
                                .gap(px(8.))
                                .child(Spinner::new().with_size(Size::XSmall).color(theme::orange().into()))
                                .child(
                                    div()
                                        .text_size(px(11.))
                                        .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                        .text_color(theme::paper())
                                        .child(if self.tracing_ai {
                                            "Memproses AI…"
                                        } else {
                                            "Menjiplak bentuk…"
                                        }),
                                ),
                        ),
                )
            })
            // Initial trace veil
            .when(show_veil, |d| {
                d.child(
                    div()
                        .absolute()
                        .inset_0()
                        .bg(rgba(0x15160fa8))
                        .flex()
                        .flex_col()
                        .items_center()
                        .justify_center()
                        .gap(px(10.))
                        .child(Spinner::new().with_size(Size::Large).color(theme::orange().into()))
                        .child(
                            div()
                                .text_size(px(24.))
                                .italic()
                                .text_color(theme::paper())
                                .child(if self.tracing_ai {
                                    "Memproses AI…"
                                } else {
                                    "Menjiplak bentuk…"
                                }),
                        )
                        .child(
                            div()
                                .text_size(px(9.5))
                                .text_color(theme::dark_muted())
                                .child("KUANTISASI WARNA · KONTUR · KURVA BÉZIER"),
                        ),
                )
            })
            // Error overlay
            .when_some(self.trace_error.clone(), |d, err| {
                d.child(
                    div()
                        .absolute()
                        .inset_0()
                        .bg(rgba(0x15160fc4))
                        .flex()
                        .items_center()
                        .justify_center()
                        .p(px(24.))
                        .child(
                            div()
                                .max_w(px(380.))
                                .p(px(24.))
                                .rounded(px(18.))
                                .bg(theme::ink_card())
                                .border_1()
                                .border_color(theme::dark_line())
                                .flex()
                                .flex_col()
                                .items_center()
                                .gap(px(10.))
                                .child(
                                    div()
                                        .size(px(42.))
                                        .rounded_full()
                                        .bg(rgba(0xff5b2e29))
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .child(
                                            Icon::new(IconName::TriangleAlert)
                                                .size(px(19.))
                                                .text_color(theme::orange()),
                                        ),
                                )
                                .child(
                                    div()
                                        .text_size(px(15.5))
                                        .font_weight(gpui_kit::FontWeight::BOLD)
                                        .text_color(theme::paper())
                                        .child("Belum bisa dijiplak"),
                                )
                                .child(
                                    div()
                                        .text_size(px(12.))
                                        .line_height(px(19.))
                                        .text_color(theme::dark_muted())
                                        .child(err),
                                ),
                        ),
                )
            })
            .into_any_element()
    }

    pub(super) fn render_resultbar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let ready = self.result.is_some() && !self.tracing;
        let (colors_txt, shapes_txt, time_txt, size_txt) = if let Some(res) = &self.result {
            let m = &res.output;
            let shapes = if m.shapes >= 1000 {
                format!("{:.1}k", m.shapes as f32 / 1000.0)
            } else {
                m.shapes.to_string()
            };
            (
                m.colors.to_string(),
                shapes,
                res.elapsed_ms.to_string(),
                format_bytes(m.bytes),
            )
        } else {
            ("–".into(), "–".into(), "–".into(), "–".into())
        };

        let swatches: Vec<_> = if let Some(res) = &self.result {
            let mut items = Vec::new();
            if res.output.transparent {
                items.push(
                    div()
                        .id("swatch-transparent")
                        .size(px(22.))
                        .rounded(px(7.))
                        .border_2()
                        .border_color(rgba(0xf4f0e633))
                        .overflow_hidden()
                        .flex()
                        .flex_wrap()
                        .child(div().w_1_2().h_1_2().bg(rgba(0xd8d1c2ff)))
                        .child(div().w_1_2().h_1_2().bg(rgba(0xf5f0e5ff)))
                        .child(div().w_1_2().h_1_2().bg(rgba(0xf5f0e5ff)))
                        .child(div().w_1_2().h_1_2().bg(rgba(0xd8d1c2ff)))
                        .into_any_element(),
                );
            }
            for (idx, sw) in res.output.palette.iter().take(18).enumerate() {
                let hex = sw.hex.clone();
                let is_picked = self
                    .picked_color
                    .as_deref()
                    .map(|p| p.eq_ignore_ascii_case(&hex))
                    .unwrap_or(false);
                let color = parse_hex_color(&hex);
                items.push(
                    div()
                        .id(ElementId::Name(format!("sw-{idx}").into()))
                        .cursor_pointer()
                        .size(px(22.))
                        .rounded_full()
                        .border_2()
                        .border_color(if is_picked {
                            theme::orange()
                        } else {
                            rgba(0xf4f0e633)
                        })
                        .hover(|s| s.border_color(theme::paper()))
                        .bg(color)
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.picked_color = Some(hex.clone());
                            if this.canvas_tool == CanvasTool::Eyedropper {
                                this.canvas_tool = CanvasTool::PaintWeld;
                            }
                            cx.write_to_clipboard(ClipboardItem::new_string(hex.clone()));
                            this.push_toast(
                                format!("Warna {hex} dipilih & disalin (klik 'Cat & Weld' untuk tuang)"),
                                ToastKind::Ok,
                                2000,
                                cx,
                            );
                            cx.notify();
                        }))
                        .into_any_element(),
                );
            }
            items
        } else {
            vec![
                div()
                    .size(px(22.))
                    .rounded_full()
                    .border_2()
                    .border_dashed()
                    .border_color(rgba(0xf4f0e633))
                    .into_any_element(),
            ]
        };

        div()
            .flex_none()
            .h(px(RESULTBAR_HEIGHT))
            .px(px(22.))
            .bg(theme::ink_resultbar())
            .border_t_1()
            .border_color(theme::dark_line())
            .flex()
            .items_center()
            .justify_between()
            .gap(px(18.))
            // Palette
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(10.))
                    .min_w_0()
                    .flex_1()
                    .child(
                        div()
                            .flex_none()
                            .text_size(px(9.5))
                            .font_weight(gpui_kit::FontWeight::MEDIUM)
                            .text_color(theme::dark_muted())
                            .child("PALET"),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .overflow_hidden()
                            .children(swatches),
                    ),
            )
            // Stats
            .child(
                div()
                    .flex_none()
                    .flex()
                    .items_center()
                    .child(stat_cell(colors_txt, "warna", true))
                    .child(stat_cell(shapes_txt, "bentuk", false))
                    .child(stat_cell(time_txt, "ms", false))
                    .child(stat_cell(size_txt, "SVG", false)),
            )
            // Export buttons
            .child(
                div()
                    .flex_none()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .child(
                        div()
                            .id("copy-svg-btn")
                            .h(px(40.))
                            .px(px(14.))
                            .rounded(px(11.))
                            .border_1()
                            .border_color(rgba(0xf4f0e633))
                            .flex()
                            .items_center()
                            .gap(px(7.))
                            .opacity(if ready { 1.0 } else { 0.4 })
                            .when(ready, |d| {
                                d.cursor_pointer()
                                    .hover(|s| s.bg(rgba(0xf4f0e614)).border_color(rgba(0xf4f0e65c)))
                                    .on_click(cx.listener(|this, _, _, cx| this.copy_svg(cx)))
                            })
                            .child(
                                Icon::new(if self.copied_svg {
                                    IconName::Check
                                } else {
                                    IconName::Copy
                                })
                                .size(px(15.))
                                .text_color(if self.copied_svg {
                                    theme::lime()
                                } else {
                                    theme::paper()
                                }),
                            )
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .font_weight(gpui_kit::FontWeight::BOLD)
                                    .text_color(theme::paper())
                                    .child(if self.copied_svg {
                                        "Tersalin!"
                                    } else {
                                        "Salin SVG"
                                    }),
                            ),
                    )
                    .child(
                        div()
                            .id("save-svg-btn")
                            .h(px(40.))
                            .px(px(16.))
                            .rounded(px(11.))
                            .bg(theme::orange())
                            .flex()
                            .items_center()
                            .gap(px(7.))
                            .opacity(if ready { 1.0 } else { 0.4 })
                            .when(ready, |d| {
                                d.cursor_pointer()
                                    .hover(|s| s.bg(theme::orange_hover()))
                                    .on_click(cx.listener(|this, _, _, cx| this.save_svg(cx)))
                            })
                            .child(
                                Icon::new(AssetIcon::Download)
                                    .size(px(15.))
                                    .text_color(theme::orange_ink()),
                            )
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .font_weight(gpui_kit::FontWeight::BOLD)
                                    .text_color(theme::orange_ink())
                                    .child("Simpan SVG"),
                            ),
                    ),
            )
    }

}
