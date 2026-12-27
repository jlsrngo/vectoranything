use gpui_kit::SharedString;
use crate::theme;
use std::path::{Path, PathBuf};

pub(super) fn format_bytes(bytes: usize) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        let kb = bytes as f64 / 1024.0;
        if kb >= 100.0 {
            format!("{} KB", kb.round() as u64)
        } else if kb >= 10.0 {
            format!("{kb:.1} KB")
        } else {
            format!("{kb:.2} KB")
        }
    } else {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    }
}

pub(super) fn slugify(name: &str) -> String {
    let base = Path::new(name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("gambar");
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in base.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "gambar".to_string()
    } else {
        trimmed.to_string()
    }
}

pub(super) fn parse_hex_color(hex: &str) -> gpui_kit::Rgba {
    let raw = hex.trim().trim_start_matches('#');
    if raw.len() == 6 {
        if let Ok(v) = u32::from_str_radix(raw, 16) {
            return gpui_kit::rgb(v);
        }
    }
    theme::muted()
}

pub(super) fn default_save_dir() -> PathBuf {
    std::env::var_os("USERPROFILE")
        .map(PathBuf::from)
        .map(|p| {
            let dl = p.join("Downloads");
            if dl.is_dir() { dl } else { p }
        })
        .unwrap_or_else(|| PathBuf::from("."))
}

// Keep unused SharedString import warning-free if refactored later
#[allow(dead_code)]
pub(super) fn _shared(_s: &str) -> SharedString {
    "".into()
}
