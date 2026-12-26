use gpui_kit::component::{Theme, ThemeMode as KitThemeMode, ThemeRegistry};
use gpui_kit::{App, FontFeatures, Rgba, rgb, rgba};
use std::sync::Arc;

pub const THEME_JSON: &str = include_str!("../themes/vectoranything.json");
pub const THEME_NAME: &str = "VectorAnything Light";

// Brand palette mirrored from the existing web front end (`styles.css`).
pub fn paper() -> Rgba {
    rgb(0xf4f0e6)
}
pub fn paper_2() -> Rgba {
    rgb(0xece6d8)
}
pub fn paper_3() -> Rgba {
    rgb(0xe2dbca)
}
pub fn surface() -> Rgba {
    rgb(0xfbf8f1)
}
pub fn ink() -> Rgba {
    rgb(0x171812)
}
pub fn ink_toolbar() -> Rgba {
    rgb(0x141510)
}
pub fn ink_stage() -> Rgba {
    rgb(0x15160f)
}
pub fn ink_resultbar() -> Rgba {
    rgb(0x191a14)
}
pub fn ink_card() -> Rgba {
    rgb(0x20211b)
}
pub fn ink_dark_board() -> Rgba {
    rgb(0x2a2c24)
}
pub fn ink_dark_dot() -> Rgba {
    rgb(0x30322a)
}
pub fn muted() -> Rgba {
    rgb(0x6f6c5f)
}
pub fn muted_lead() -> Rgba {
    rgb(0x5f5c50)
}
pub fn orange() -> Rgba {
    rgb(0xff5b2e)
}
pub fn orange_hover() -> Rgba {
    rgb(0xff6d42)
}
pub fn orange_ink() -> Rgba {
    rgb(0x1b130c)
}
pub fn lime() -> Rgba {
    rgb(0xd8f06a)
}
pub fn status_green() -> Rgba {
    rgb(0x4f9b47)
}
pub fn line() -> Rgba {
    rgba(0x17181221)
}
pub fn line_strong() -> Rgba {
    rgba(0x17181240)
}
pub fn line_dashed() -> Rgba {
    rgba(0x1718124d)
}
pub fn dark_line() -> Rgba {
    rgba(0xf4f0e61c)
}
pub fn dark_surface() -> Rgba {
    rgba(0xf4f0e612)
}
pub fn dark_muted() -> Rgba {
    rgba(0xf4f0e68f)
}

pub fn apply_theme(cx: &mut App) {
    let registry = ThemeRegistry::global_mut(cx);
    let _ = registry.load_themes_from_str(THEME_JSON);
    let cfg = registry.themes().get(THEME_NAME).cloned();
    Theme::update(cx, |theme| {
        if let Some(c) = cfg {
            theme.light_theme = c.clone();
            theme.apply_config(&c);
        }
    });
    Theme::change(KitThemeMode::Light, None, cx);
}

pub fn tabular_nums() -> FontFeatures {
    FontFeatures(Arc::new(vec![("tnum".into(), 1)]))
}
