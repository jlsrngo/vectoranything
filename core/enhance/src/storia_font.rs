//! Storia Google Fonts visual classifier (`storia_font_classify.onnx`, 3,473 classes)
//! plus optional on-demand Google Fonts OFL `.ttf` caching.
//!
//! Preprocesses an OCR line crop by automatically segmenting up to 4 words,
//! converting them to high-contrast black-on-white grayscale, and arranging them
//! in a `2×2` grid on a `320×320` white canvas with ImageNet normalization.

use std::path::{Path, PathBuf};

#[cfg(feature = "onnx")]
use crate::models::ModelKind;
#[cfg(feature = "onnx")]
use crate::{EnhanceError, Enhancer};

pub const STORIA_INPUT_SIZE: usize = 320;
const STORIA_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STORIA_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Single predicted Google Font candidate from `storia_font_classify.onnx`.
#[derive(Debug, Clone, PartialEq)]
pub struct StoriaFontHit {
    pub family_key: String,
    pub prob: f32,
}

/// Parses the `classnames:` list from `storia_model_config.yaml` without external YAML deps.
pub fn parse_storia_classnames(yaml: &str) -> Vec<String> {
    let mut in_list = false;
    let mut out = Vec::new();
    for raw in yaml.lines() {
        let line = raw.trim();
        if line == "classnames:" {
            in_list = true;
            continue;
        }
        if in_list {
            if let Some(rest) = line.strip_prefix("- ") {
                let name = rest.trim().trim_matches('"').trim_matches('\'');
                if !name.is_empty() {
                    out.push(name.to_string());
                }
            } else if !line.is_empty() && !line.starts_with('#') {
                break;
            }
        }
    }
    out
}

/// Returns the local cache path `<models_dir>/fonts/<family_key>.ttf`.
pub fn cached_google_font_path(models_dir: &Path, family_key: &str) -> PathBuf {
    let safe: String = family_key
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '[' | ']' | ','))
        .collect();
    models_dir.join("fonts").join(format!("{safe}.ttf"))
}

/// Derives the official `google/fonts` GitHub raw OFL `.ttf` URL for a Storia font key
/// (e.g. `"Mali-Bold"` -> `https://raw.githubusercontent.com/google/fonts/main/ofl/mali/Mali-Bold.ttf`).
pub fn google_font_raw_url(family_key: &str) -> Option<String> {
    let key = family_key.trim();
    if key.is_empty() || key.contains("..") || key.contains('/') || key.contains('\\') {
        return None;
    }
    let family_part = key.split('-').next().unwrap_or(key);
    let slug: String = family_part
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if slug.is_empty() {
        return None;
    }
    let file_part = key.replace('[', "%5B").replace(']', "%5D").replace(',', "%2C");
    Some(format!(
        "https://raw.githubusercontent.com/google/fonts/main/ofl/{slug}/{file_part}.ttf"
    ))
}

fn is_valid_sfnt(bytes: &[u8]) -> bool {
    bytes.len() > 256
        && matches!(
            &bytes[..4],
            [0x00, 0x01, 0x00, 0x00] | b"OTTO" | b"true"
        )
}

/// Ensures `family_key` exists under `<models_dir>/fonts/<family_key>.ttf`.
/// Checks local cache first; if missing, attempts a best-effort download from `google/fonts`
/// (OFL, Apache fallback) via system `curl` with a short timeout. Returns `None` if offline.
pub fn ensure_google_font_cached(models_dir: &Path, family_key: &str) -> Option<PathBuf> {
    let dst = cached_google_font_path(models_dir, family_key);
    if dst.is_file() {
        return Some(dst);
    }
    let parent = dst.parent()?;
    let _ = std::fs::create_dir_all(parent);
    let tmp = dst.with_extension("ttf.tmp");
    let primary_url = google_font_raw_url(family_key)?;
    let apache_url = primary_url.replace("/ofl/", "/apache/");

    for url in [primary_url, apache_url] {
        let status = std::process::Command::new("curl")
            .args([
                "-fsSL",
                "--max-time",
                "8",
                "-o",
                tmp.to_str()?,
                &url,
            ])
            .status();
        if status.is_ok_and(|s| s.success()) {
            if let Ok(bytes) = std::fs::read(&tmp) {
                if is_valid_sfnt(&bytes) {
                    if std::fs::rename(&tmp, &dst).is_ok() {
                        return Some(dst);
                    }
                }
            }
        }
        let _ = std::fs::remove_file(&tmp);
    }
    None
}

/// Segments up to 4 words inside an RGBA line crop and builds a normalized
/// `(1, 3, 320, 320)` NCHW float tensor arranged in a `2×2` B/W grid on white.
pub fn build_storia_grid_tensor(crop_rgba: &[u8], cw: u32, ch: u32) -> Option<Vec<f32>> {
    let (w, h) = (cw as usize, ch as usize);
    if w < 8 || h < 6 || crop_rgba.len() != w * h * 4 {
        return None;
    }

    // Estimate background color from top and bottom border strips.
    let mut rs = Vec::new();
    let mut gs = Vec::new();
    let mut bs = Vec::new();
    for y in (0..h.min(3)).chain(h.saturating_sub(3)..h) {
        for x in 0..w {
            let p = (y * w + x) * 4;
            rs.push(crop_rgba[p]);
            gs.push(crop_rgba[p + 1]);
            bs.push(crop_rgba[p + 2]);
        }
    }
    rs.sort_unstable();
    gs.sort_unstable();
    bs.sort_unstable();
    let mid = rs.len() / 2;
    let (br, bg, bb) = (rs[mid] as f32, gs[mid] as f32, bs[mid] as f32);

    let mut dists = vec![0.0_f32; w * h];
    let mut max_d = 1.0_f32;
    for i in 0..w * h {
        let p = i * 4;
        let dr = crop_rgba[p] as f32 - br;
        let dg = crop_rgba[p + 1] as f32 - bg;
        let db = crop_rgba[p + 2] as f32 - bb;
        let d = (dr * dr + dg * dg + db * db).sqrt();
        dists[i] = d;
        if d > max_d {
            max_d = d;
        }
    }
    if max_d < 30.0 {
        return None;
    }
    let gray: Vec<u8> = dists
        .iter()
        .map(|&d| (255.0 - (d / max_d) * 255.0).clamp(0.0, 255.0) as u8)
        .collect();

    // Split horizontal word chunks where vertical dark projection drops near zero.
    let min_gap = (h / 3).max(8);
    let mut words: Vec<(usize, usize)> = Vec::new();
    let mut in_word = false;
    let mut start = 0usize;
    let mut last_on = 0usize;
    for x in 0..w {
        let mut dark_rows = 0usize;
        for y in 0..h {
            if dists[y * w + x] > max_d * 0.32 {
                dark_rows += 1;
            }
        }
        if dark_rows >= 2 {
            if !in_word {
                start = x;
                in_word = true;
            }
            last_on = x;
        } else if in_word && x - last_on > min_gap {
            words.push((start.saturating_sub(4), (last_on + 5).min(w)));
            in_word = false;
        }
    }
    if in_word {
        words.push((start.saturating_sub(4), (last_on + 5).min(w)));
    }
    if words.is_empty() {
        words.push((0, w));
    }

    // Paste up to 4 word crops into a 2×2 white grid matching Storia training distribution.
    let s = STORIA_INPUT_SIZE;
    let mut canvas = vec![255u8; s * s];
    let slots: Vec<(usize, usize, usize, usize)> = if words.len() == 1 {
        vec![(16, 60, s - 32, s - 120)]
    } else {
        vec![
            (10, 40, 145, 115),
            (165, 40, 145, 115),
            (10, 170, 145, 115),
            (165, 170, 145, 115),
        ]
    };
    for ((x0, x1), (gx, gy, max_w, max_h)) in words.into_iter().take(4).zip(slots) {
        let sw = x1.saturating_sub(x0).max(1);
        let scale = (max_w as f32 / sw as f32).min(max_h as f32 / h as f32);
        let nw = ((sw as f32 * scale).round() as usize).clamp(1, max_w);
        let nh = ((h as f32 * scale).round() as usize).clamp(1, max_h);
        let ox = gx + (max_w - nw) / 2;
        let oy = gy + (max_h - nh) / 2;
        for dy in 0..nh {
            let fy = (dy as f32 + 0.5) * (h as f32 / nh as f32) - 0.5;
            let y0 = fy.floor().clamp(0.0, (h - 1) as f32) as usize;
            let y1 = (y0 + 1).min(h - 1);
            let wy = (fy - y0 as f32).clamp(0.0, 1.0);
            for dx in 0..nw {
                let fx = (dx as f32 + 0.5) * (sw as f32 / nw as f32) - 0.5;
                let lx0 = fx.floor().clamp(0.0, (sw - 1) as f32) as usize;
                let lx1 = (lx0 + 1).min(sw - 1);
                let wx = (fx - lx0 as f32).clamp(0.0, 1.0);
                let a = gray[y0 * w + x0 + lx0] as f32 * (1.0 - wx)
                    + gray[y0 * w + x0 + lx1] as f32 * wx;
                let b = gray[y1 * w + x0 + lx0] as f32 * (1.0 - wx)
                    + gray[y1 * w + x0 + lx1] as f32 * wx;
                let val = (a * (1.0 - wy) + b * wy).round().clamp(0.0, 255.0) as u8;
                canvas[(oy + dy) * s + (ox + dx)] = val;
            }
        }
    }

    // Build NCHW float tensor normalized with ImageNet mean/std.
    let plane = s * s;
    let mut tensor = vec![0.0_f32; 3 * plane];
    for c in 0..3 {
        let m = STORIA_MEAN[c];
        let sd = STORIA_STD[c];
        let off = c * plane;
        for i in 0..plane {
            tensor[off + i] = (canvas[i] as f32 / 255.0 - m) / sd;
        }
    }
    Some(tensor)
}

/// Runs `storia_font_classify.onnx` (3,473 Google Fonts) on an OCR line RGBA crop.
#[cfg(feature = "onnx")]
pub fn classify_font_storia(
    enhancer: &Enhancer,
    crop_rgba: &[u8],
    cw: u32,
    ch: u32,
    top_k: usize,
) -> Result<Vec<StoriaFontHit>, EnhanceError> {
    use ort::value::Tensor;

    let model_path = enhancer.model_path(ModelKind::StoriaFont);
    if !model_path.is_file() {
        return Err(EnhanceError::ModelMissing(model_path));
    }
    let cfg_path = enhancer.models_dir.join("storia_model_config.yaml");
    let cfg_text = std::fs::read_to_string(&cfg_path)
        .map_err(|e| EnhanceError::Inference(format!("Gagal baca storia_model_config.yaml: {e}")))?;
    let classnames = parse_storia_classnames(&cfg_text);
    if classnames.is_empty() {
        return Err(EnhanceError::Inference("Daftar classnames Storia kosong.".into()));
    }
    let Some(tensor) = build_storia_grid_tensor(crop_rgba, cw, ch) else {
        return Ok(Vec::new());
    };
    let s = STORIA_INPUT_SIZE;
    let logits = {
        let res = crate::with_session(&model_path, &enhancer.models_dir, |entry| {
            let t_in = Tensor::from_array(([1usize, 3, s, s], tensor))
                .map_err(|e| EnhanceError::Inference(e.to_string()))?;
            let outs = entry
                .session
                .run(ort::inputs!["input" => t_in])
                .map_err(|e| EnhanceError::Inference(e.to_string()))?;
            let (_, raw) = outs["output"]
                .try_extract_tensor::<f32>()
                .map_err(|e| EnhanceError::Inference(e.to_string()))?;
            Ok(raw.to_vec())
        });
        crate::release_session(&model_path);
        res?
    };

    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&v| (v - mx).exp()).collect();
    let sum: f32 = exps.iter().sum::<f32>().max(1e-8);
    let mut pairs: Vec<(usize, f32)> = exps
        .into_iter()
        .enumerate()
        .map(|(i, e)| (i, e / sum))
        .collect();
    pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    Ok(pairs
        .into_iter()
        .take(top_k.min(classnames.len()))
        .filter_map(|(idx, prob)| {
            classnames.get(idx).map(|name| StoriaFontHit {
                family_key: name.clone(),
                prob,
            })
        })
        .collect())
}

#[cfg(not(feature = "onnx"))]
pub fn classify_font_storia(
    _enhancer: &crate::Enhancer,
    _crop_rgba: &[u8],
    _cw: u32,
    _ch: u32,
    _top_k: usize,
) -> Result<Vec<StoriaFontHit>, crate::EnhanceError> {
    Err(crate::EnhanceError::RuntimeUnavailable("Fitur ONNX belum diaktifkan."))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_storia_yaml_classnames_and_urls() {
        let sample = "arch: efficientnet_b3\nclasses: 3\nclassnames:\n- Mali-Bold\n- Dongle-Bold\n- Fredoka[wdth,wght]\nsize: 320\n";
        let names = parse_storia_classnames(sample);
        assert_eq!(names, vec!["Mali-Bold", "Dongle-Bold", "Fredoka[wdth,wght]"]);
        assert_eq!(
            google_font_raw_url("Mali-Bold").as_deref(),
            Some("https://raw.githubusercontent.com/google/fonts/main/ofl/mali/Mali-Bold.ttf")
        );
        assert_eq!(
            google_font_raw_url("Fredoka[wdth,wght]").as_deref(),
            Some("https://raw.githubusercontent.com/google/fonts/main/ofl/fredokawdthwght/Fredoka%5Bwdth%2Cwght%5D.ttf")
        );
        assert!(google_font_raw_url("../etc/passwd").is_none());
    }

    #[test]
    fn builds_valid_normalized_grid_tensor() {
        let (w, h) = (160u32, 32u32);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let p = ((y * w + x) * 4) as usize;
                let ink = (y >= 8 && y <= 24) && ((x / 10) % 2 == 0) && (x % 10 < 6);
                let c = if ink { [10, 10, 10, 255] } else { [254, 163, 91, 255] };
                rgba[p..p + 4].copy_from_slice(&c);
            }
        }
        let t = build_storia_grid_tensor(&rgba, w, h).expect("grid tensor should build");
        assert_eq!(t.len(), 3 * 320 * 320);
        assert!(t.iter().all(|v| v.is_finite()));
    }
}
