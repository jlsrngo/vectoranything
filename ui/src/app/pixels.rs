use std::path::Path;
use crate::tracer_client::target_dimensions;
use gpui_kit::{ImageFormat, RenderImage};
use image::imageops::FilterType;
use std::sync::Arc;

pub(super) fn detect_format(name: &str) -> Option<ImageFormat> {
    let ext = Path::new(name)
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())?;
    match ext.as_str() {
        "png" => Some(ImageFormat::Png),
        "jpg" | "jpeg" => Some(ImageFormat::Jpeg),
        "webp" => Some(ImageFormat::Webp),
        "gif" => Some(ImageFormat::Gif),
        "bmp" => Some(ImageFormat::Bmp),
        "svg" => Some(ImageFormat::Svg),
        _ => None,
    }
}

pub(super) fn extract_rgba_from_render_image(img: &Arc<RenderImage>) -> Option<(Vec<u8>, u32, u32)> {
    let bgra = img.as_bytes(0)?;
    let sz = img.size(0);
    let w = u32::try_from(sz.width.0).ok()?;
    let h = u32::try_from(sz.height.0).ok()?;
    if w == 0 || h == 0 {
        return None;
    }
    let mut rgba = bgra.to_vec();
    for px in rgba.chunks_exact_mut(4) {
        px.swap(0, 2);
    }
    Some((rgba, w, h))
}

pub(super) fn decode_source_rgba(
    raw_bytes: &[u8],
    format: ImageFormat,
    svg_rgba: Option<(Vec<u8>, u32, u32)>,
) -> Result<(Vec<u8>, u32, u32), String> {
    if matches!(format, ImageFormat::Svg) {
        return svg_rgba.ok_or_else(|| "Gambar SVG gagal dibaca.".to_string());
    }
    let decoded = image::load_from_memory(raw_bytes)
        .map_err(|_| "Gambar tidak bisa diproses. Coba file lain.".to_string())?;
    let w = decoded.width();
    let h = decoded.height();
    if w == 0 || h == 0 {
        return Err("Dimensi gambar tidak valid.".into());
    }
    Ok((decoded.into_rgba8().into_raw(), w, h))
}

pub(super) fn fit_rgba_to_detail(
    rgba: Vec<u8>,
    w: u32,
    h: u32,
    detail: u32,
    upscale_small: bool,
) -> Result<(Vec<u8>, u32, u32), String> {
    let (mut tw, mut th) = target_dimensions(w, h, detail);
    if tw == 0 || th == 0 {
        return Err("Dimensi gambar tidak valid.".into());
    }
    // When AI already enhanced the image cleanly, avoid blurring it back with CatmullRom upscaling;
    // keep higher resolution up to 2400px (4.8 MP) so crisp 2× edges stay sharp before tracing.
    if !upscale_small {
        let cur_max = w.max(h) as f64;
        let max_side = 2400.0;
        let mut scale = if cur_max > max_side {
            max_side / cur_max
        } else {
            1.0
        };
        let area = (w as f64 * scale) * (h as f64 * scale);
        if area > 4_800_000.0 {
            scale *= (4_800_000.0 / area).sqrt();
        }
        tw = (w as f64 * scale).round().max(1.0) as u32;
        th = (h as f64 * scale).round().max(1.0) as u32;
    }
    if w == tw && h == th {
        return Ok((rgba, w, h));
    }
    let buf = image::RgbaImage::from_raw(w, h, rgba)
        .ok_or_else(|| "Data piksel tidak valid.".to_string())?;
    let resized = image::imageops::resize(&buf, tw, th, FilterType::CatmullRom);
    Ok((resized.into_raw(), tw, th))
}

pub(super) fn prepare_pixels(
    raw_bytes: &[u8],
    _src_w: u32,
    _src_h: u32,
    format: ImageFormat,
    svg_rgba: Option<(Vec<u8>, u32, u32)>,
    detail: u32,
) -> Result<(Vec<u8>, u32, u32), String> {
    let (rgba, w, h) = decode_source_rgba(raw_bytes, format, svg_rgba)?;
    fit_rgba_to_detail(rgba, w, h, detail, true)
}

