#![cfg_attr(not(test), windows_subsystem = "windows")]

use gpui_kit::component::TitleBar;
use gpui_kit::{
    AppContext as _, Bounds, KeyBinding, TaskExt as _, WindowBounds, WindowOptions, px, size,
};
use std::sync::Arc;
use vectoranything_ui::app::{
    CopySvg, PasteImage, SaveSvg, VectorAnythingApp,
};
use vectoranything_ui::theme::apply_theme;
#[cfg(feature = "engine")]
use vectoranything_ui::tracer_client::RealTracer;
use vectoranything_ui::tracer_client::{TracerClient, TracerStub};

fn build_tracer() -> Arc<dyn TracerClient> {
    #[cfg(feature = "engine")]
    {
        if std::env::args().any(|a| a == "--stub") {
            return Arc::new(TracerStub);
        }
        Arc::new(RealTracer)
    }
    #[cfg(not(feature = "engine"))]
    {
        Arc::new(TracerStub)
    }
}

fn main() {
    let tracer = build_tracer();
    gpui_kit::application()
        .with_assets(gpui_kit::assets::AllAssets)
        .run(move |cx| {
            gpui_kit::init(cx);
            gpui_kit::base::set_popups_beyond_window(false, cx);
            apply_theme(cx);
            cx.bind_keys([
                KeyBinding::new("ctrl-v", PasteImage, Some("VectorAnythingApp")),
                KeyBinding::new("ctrl-s", SaveSvg, Some("VectorAnythingApp")),
                KeyBinding::new("ctrl-shift-c", CopySvg, Some("VectorAnythingApp")),
            ]);
            let bounds = Bounds::centered(None, size(px(1360.), px(860.)), cx);
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                ..TitleBar::window_options()
            };
            let tr = tracer.clone();
            gpui_kit::open_window(options, cx, move |window, cx| {
                cx.new(|cx| VectorAnythingApp::new(tr.clone(), window, cx))
            })
            .detach_and_log_err(cx);
            cx.activate(true);
        });
}
