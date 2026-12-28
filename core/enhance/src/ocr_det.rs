//! Local PP-OCRv5 Mobile text detection + Latin CTC recognition runner.
//!
//! Works without network access using local `ppocrv5_mobile_det.onnx` (4.7 MB),
//! `ppocrv5_latin_rec.onnx` (7.5 MB), and `ppocrv5_latin_dict.txt`.
//! Without the `onnx` feature (or missing files), returns a clean `EnhanceError`
//! so the tracer automatically falls back to tracing raw glyph pixels.

use std::path::Path;

#[cfg(feature = "onnx")]
use crate::models::ModelKind;
use crate::{EnhanceError, Enhancer};

/// Axis-aligned bounding box of a detected text line in source image coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextBbox {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl TextBbox {
    pub fn aspect(self) -> f32 {
        self.width.max(1) as f32 / self.height.max(1) as f32
    }
}

/// One detected and recognized text line.
#[derive(Debug, Clone)]
pub struct OcrLine {
    pub bbox: TextBbox,
    pub det_score: f32,
    pub text: String,
    pub rec_confidence: f32,
}

/// Greedy CTC decoder for PP-OCRv5 recognition logits `(T, C)`.
pub fn decode_ctc(logits: &[f32], steps: usize, classes: usize, dict: &[&str]) -> (String, f32) {
    if steps == 0 || classes == 0 || logits.len() < steps * classes {
        return (String::new(), 0.0);
    }
    let mut text = String::new();
    let mut conf_sum = 0.0_f32;
    let mut conf_cnt = 0u32;
    let mut prev_idx = 0usize;

    for t in 0..steps {
        let row = &logits[t * classes..(t + 1) * classes];
        let mut best_i = 0usize;
        let mut best_v = row[0];
        for (i, &v) in row.iter().enumerate().skip(1) {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        if best_i != 0 && best_i != prev_idx {
            if let Some(&ch) = dict.get(best_i) {
                text.push_str(ch);
                conf_sum += best_v;
                conf_cnt += 1;
            }
        }
        prev_idx = best_i;
    }

    let avg_conf = if conf_cnt == 0 {
        0.0
    } else {
        conf_sum / conf_cnt as f32
    };
    (text.trim().to_string(), avg_conf)
}

/// Extracts connected-component text boxes from a DB probability map `(pw, ph)`
/// and rescales them into `(src_w, src_h)` coordinates with slight padding.
pub fn extract_text_boxes(
    prob: &[f32],
    pw: usize,
    ph: usize,
    src_w: u32,
    src_h: u32,
    thresh: f32,
    min_score: f32,
) -> Vec<(TextBbox, f32)> {
    if pw == 0 || ph == 0 || prob.len() < pw * ph {
        return Vec::new();
    }
    let mut visited = vec![false; pw * ph];
    let mut stack = Vec::with_capacity(256);
    let mut out = Vec::new();

    let sx = src_w as f32 / pw as f32;
    let sy = src_h as f32 / ph as f32;

    for y0 in 0..ph {
        for x0 in 0..pw {
            let si = y0 * pw + x0;
            if visited[si] || prob[si] <= thresh {
                continue;
            }
            visited[si] = true;
            stack.clear();
            stack.push((x0, y0));

            let (mut min_x, mut max_x, mut min_y, mut max_y) = (x0, x0, y0, y0);
            let mut sum_p = 0.0_f32;
            let mut area = 0usize;

            while let Some((x, y)) = stack.pop() {
                let idx = y * pw + x;
                sum_p += prob[idx];
                area += 1;
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);

                for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx < 0 || ny < 0 || nx >= pw as isize || ny >= ph as isize {
                        continue;
                    }
                    let (ux, uy) = (nx as usize, ny as usize);
                    let ni = uy * pw + ux;
                    if !visited[ni] && prob[ni] > thresh {
                        visited[ni] = true;
                        stack.push((ux, uy));
                    }
                }
            }

            let rw = max_x - min_x + 1;
            let rh = max_y - min_y + 1;
            if area < 20 || rw.min(rh) < 4 {
                continue;
            }
            let score = sum_p / area as f32;
            if score < min_score {
                continue;
            }

            // Slight unclip padding so outlines/descenders remain inside the crop.
            let pad = ((rw * rh) as f32 * 0.45 / ((rw + rh) as f32).max(1.0)).max(2.0);
            let x1 = ((min_x as f32 - pad) * sx).floor().max(0.0) as u32;
            let y1 = ((min_y as f32 - pad) * sy).floor().max(0.0) as u32;
            let x2 = (((max_x + 1) as f32 + pad) * sx).ceil().min(src_w as f32) as u32;
            let y2 = (((max_y + 1) as f32 + pad) * sy).ceil().min(src_h as f32) as u32;
            if x2 > x1 + 4 && y2 > y1 + 4 {
                out.push((
                    TextBbox {
                        x: x1,
                        y: y1,
                        width: x2 - x1,
                        height: y2 - y1,
                    },
                    score,
                ));
            }
        }
    }

    out.sort_by_key(|(b, _)| (b.y / 20, b.x));
    out
}

/// Crops an axis-aligned RGBA region and returns `(crop_rgba, w, h)`.
pub fn crop_rgba_bbox(rgba: &[u8], src_w: u32, src_h: u32, bbox: TextBbox) -> Vec<u8> {
    let (sw, sh) = (src_w as usize, src_h as usize);
    let x0 = (bbox.x as usize).min(sw.saturating_sub(1));
    let y0 = (bbox.y as usize).min(sh.saturating_sub(1));
    let cw = (bbox.width as usize).min(sw - x0);
    let ch = (bbox.height as usize).min(sh - y0);
    let mut out = vec![0u8; cw * ch * 4];
    for dy in 0..ch {
        let src_off = ((y0 + dy) * sw + x0) * 4;
        let dst_off = dy * cw * 4;
        out[dst_off..dst_off + cw * 4].copy_from_slice(&rgba[src_off..src_off + cw * 4]);
    }
    out
}

/// Reason why an OCR line should be traced as raw SVG path instead of replaced by `<text>`/font.
#[derive(Debug, Clone, PartialEq)]
pub enum OcrGateRejection {
    LowDetectionScore(f32),
    LowRecognitionConfidence(f32),
    TooShort,
    HighRotationOrSkew(f32),
    ConnectedScriptOrMergedGlyphs,
    MultiRingOutlineOr3dEffect,
}

/// Strict confidence & geometry gate applied before replacing raster text with `<text>` or font curves.
///
/// Rejects low-confidence detections, rotated/skewed decals, connected/cursive script,
/// and double-outline / 3D extruded lettering so those regions fall back cleanly to
/// `upscale -> hard-edge -> SVG path`.
pub fn check_ocr_replacement_gate(
    line: &OcrLine,
    crop_rgba: &[u8],
    cw: u32,
    ch: u32,
) -> Result<(), OcrGateRejection> {
    if line.det_score < 0.72 {
        return Err(OcrGateRejection::LowDetectionScore(line.det_score));
    }
    if line.rec_confidence < 0.85 {
        return Err(OcrGateRejection::LowRecognitionConfidence(line.rec_confidence));
    }
    let char_count = line.text.chars().filter(|c| !c.is_whitespace()).count();
    if char_count < 2 {
        return Err(OcrGateRejection::TooShort);
    }
    let (w, h) = (cw as usize, ch as usize);
    if w < 10 || h < 8 || crop_rgba.len() != w * h * 4 {
        return Ok(());
    }

    // Estimate dominant border background RGB from top & bottom edges.
    let mut br = 0u64;
    let mut bg = 0u64;
    let mut bb = 0u64;
    let mut bn = 0u64;
    for y in [0usize, h - 1] {
        for x in 0..w {
            let p = (y * w + x) * 4;
            br += crop_rgba[p] as u64;
            bg += crop_rgba[p + 1] as u64;
            bb += crop_rgba[p + 2] as u64;
            bn += 1;
        }
    }
    let (br, bg, bb) = ((br / bn) as f32, (bg / bn) as f32, (bb / bn) as f32);

    let mut fg = vec![false; w * h];
    let mut color_buckets = [0u32; 512]; // coarse 3-bit per channel
    let mut fg_cnt = 0usize;
    let (mut sx, mut sy) = (0.0f64, 0.0f64);
    for y in 0..h {
        for x in 0..w {
            let p = (y * w + x) * 4;
            let dr = crop_rgba[p] as f32 - br;
            let dg = crop_rgba[p + 1] as f32 - bg;
            let db = crop_rgba[p + 2] as f32 - bb;
            let dist = (dr * dr + dg * dg + db * db).sqrt();
            if dist >= 48.0 {
                fg[y * w + x] = true;
                fg_cnt += 1;
                sx += x as f64;
                sy += y as f64;
                let key = (((crop_rgba[p] >> 5) as usize) << 6)
                    | (((crop_rgba[p + 1] >> 5) as usize) << 3)
                    | ((crop_rgba[p + 2] >> 5) as usize);
                color_buckets[key] = color_buckets[key].saturating_add(1);
            }
        }
    }
    if fg_cnt < 12 {
        return Ok(());
    }

    // 1) Principal-axis skew/rotation check via covariance (only when box isn't overly narrow).
    let mx = sx / fg_cnt as f64;
    let my = sy / fg_cnt as f64;
    let (mut cxx, mut cyy, mut cxy) = (0.0f64, 0.0f64, 0.0f64);
    for y in 0..h {
        for x in 0..w {
            if fg[y * w + x] {
                let dx = x as f64 - mx;
                let dy = y as f64 - my;
                cxx += dx * dx;
                cyy += dy * dy;
                cxy += dx * dy;
            }
        }
    }
    let aspect = w as f32 / h.max(1) as f32;
    if aspect >= 1.6 && (cxx - cyy).abs() > 1e-3 {
        let angle_deg = 0.5 * (2.0 * cxy).atan2(cxx - cyy).to_degrees().abs() as f32;
        let tilt = angle_deg.min((90.0 - angle_deg).abs());
        if tilt > 8.5 {
            return Err(OcrGateRejection::HighRotationOrSkew(tilt));
        }
    }

    // 2) Connected-component check: cursive script or merged 3D/thick-outlined words collapse
    // many characters into 1–2 giant blobs.
    let mut visited = vec![false; w * h];
    let mut stack = Vec::new();
    let mut components = 0usize;
    for y0 in 0..h {
        for x0 in 0..w {
            let si = y0 * w + x0;
            if !fg[si] || visited[si] {
                continue;
            }
            visited[si] = true;
            stack.push((x0, y0));
            let mut area = 0usize;
            while let Some((x, y)) = stack.pop() {
                area += 1;
                for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx >= 0 && ny >= 0 && nx < w as isize && ny < h as isize {
                        let ni = ny as usize * w + nx as usize;
                        if fg[ni] && !visited[ni] {
                            visited[ni] = true;
                            stack.push((nx as usize, ny as usize));
                        }
                    }
                }
            }
            if area >= 6 {
                components += 1;
            }
        }
    }
    if char_count >= 4 && components * 2 < char_count {
        return Err(OcrGateRejection::ConnectedScriptOrMergedGlyphs);
    }

    // 3) Multi-ring outline / 3D extrusion check: solid single-color text rarely holds
    // >= 4 strongly populated distinct foreground color buckets inside one tight crop.
    let min_bucket = (fg_cnt / 12).max(4) as u32;
    let strong_buckets = color_buckets.iter().filter(|&&c| c >= min_bucket).count();
    if strong_buckets >= 4 {
        return Err(OcrGateRejection::MultiRingOutlineOr3dEffect);
    }

    Ok(())
}

/// Runs PP-OCRv5 Mobile detection + Latin recognition on an RGBA8 buffer.
pub fn detect_and_read_text(
    enhancer: &Enhancer,
    rgba: &[u8],
    width: u32,
    height: u32,
    dict_path: Option<&Path>,
) -> Result<Vec<OcrLine>, EnhanceError> {
    #[cfg(not(feature = "onnx"))]
    {
        let _ = (enhancer, rgba, width, height, dict_path);
        Err(EnhanceError::RuntimeUnavailable(
            "Fitur OCR (ONNX) belum diaktifkan pada build ini.",
        ))
    }

    #[cfg(feature = "onnx")]
    {
        use ort::value::Tensor;

        let det_path = enhancer.model_path(ModelKind::OcrDet);
        let rec_path = enhancer.model_path(ModelKind::OcrRec);
        if !det_path.is_file() {
            return Err(EnhanceError::ModelMissing(det_path));
        }
        if !rec_path.is_file() {
            return Err(EnhanceError::ModelMissing(rec_path));
        }
        let dict_file = dict_path
            .map(Path::to_path_buf)
            .unwrap_or_else(|| enhancer.models_dir.join("ppocrv5_latin_dict.txt"));
        let dict_raw = std::fs::read_to_string(&dict_file)
            .map_err(|_| EnhanceError::ModelMissing(dict_file.clone()))?;
        let mut dict_chars: Vec<&str> = Vec::with_capacity(512);
        dict_chars.push("<blank>");
        for line in dict_raw.lines() {
            dict_chars.push(line);
        }
        dict_chars.push(" ");

        // Resize max side <= 960, aligned to 32.
        let limit = 960.0_f32;
        let ratio = (limit / width.max(height).max(1) as f32).min(1.0);
        let nw = (((width as f32 * ratio) / 32.0).round() as usize * 32).max(32);
        let nh = (((height as f32 * ratio) / 32.0).round() as usize * 32).max(32);
        let plane = nw * nh;
        let mut det_in = vec![0.0_f32; 3 * plane];
        let mean = [0.485_f32, 0.456, 0.406];
        let std = [0.229_f32, 0.224, 0.225];
        for y in 0..nh {
            let sy = ((y as f32 + 0.5) * height as f32 / nh as f32)
                .floor()
                .clamp(0.0, (height - 1) as f32) as usize;
            for x in 0..nw {
                let sx = ((x as f32 + 0.5) * width as f32 / nw as f32)
                    .floor()
                    .clamp(0.0, (width - 1) as f32) as usize;
                let p = (sy * width as usize + sx) * 4;
                let di = y * nw + x;
                det_in[di] = (rgba[p] as f32 / 255.0 - mean[0]) / std[0];
                det_in[plane + di] = (rgba[p + 1] as f32 / 255.0 - mean[1]) / std[1];
                det_in[2 * plane + di] = (rgba[p + 2] as f32 / 255.0 - mean[2]) / std[2];
            }
        }

        let boxes = {
            let res = crate::with_session(&det_path, &enhancer.models_dir, |entry| {
                let inp = Tensor::from_array(([1usize, 3, nh, nw], det_in))
                    .map_err(|e| EnhanceError::Inference(e.to_string()))?;
                let outs = entry
                    .session
                    .run(ort::inputs!["x" => inp])
                    .map_err(|e| EnhanceError::Inference(e.to_string()))?;
                let (shape, prob) = outs[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| EnhanceError::Inference(e.to_string()))?;
                let ph = shape.get(2).copied().unwrap_or(nh as i64) as usize;
                let pw = shape.get(3).copied().unwrap_or(nw as i64) as usize;
                Ok((extract_text_boxes(prob, pw, ph, width, height, 0.30, 0.55),))
            });
            if std::fs::metadata(&det_path).map(|m| m.len()).unwrap_or(0) >= 40 * 1024 * 1024 {
                crate::release_session(&det_path);
            }
            res?.0
        };

        if boxes.is_empty() {
            return Ok(Vec::new());
        }

        let lines = crate::with_session(&rec_path, &enhancer.models_dir, |entry| {
            let mut results = Vec::with_capacity(boxes.len());
            for (bbox, det_score) in &boxes {
                let crop = crop_rgba_bbox(rgba, width, height, *bbox);
                let (cw, ch) = (bbox.width as usize, bbox.height as usize);
                let rw = ((cw as f32 * 48.0 / ch.max(1) as f32).round() as usize).clamp(16, 640);
                let r_plane = 48 * rw;
                let mut rec_in = vec![0.0_f32; 3 * r_plane];
                for y in 0..48 {
                    let sy = ((y as f32 + 0.5) * ch as f32 / 48.0)
                        .floor()
                        .clamp(0.0, ch.saturating_sub(1) as f32) as usize;
                    for x in 0..rw {
                        let sx = ((x as f32 + 0.5) * cw as f32 / rw as f32)
                            .floor()
                            .clamp(0.0, cw.saturating_sub(1) as f32) as usize;
                        let p = (sy * cw + sx) * 4;
                        let di = y * rw + x;
                        rec_in[di] = (crop[p] as f32 / 255.0 - 0.5) / 0.5;
                        rec_in[r_plane + di] = (crop[p + 1] as f32 / 255.0 - 0.5) / 0.5;
                        rec_in[2 * r_plane + di] = (crop[p + 2] as f32 / 255.0 - 0.5) / 0.5;
                    }
                }
                let inp = Tensor::from_array(([1usize, 3, 48, rw], rec_in))
                    .map_err(|e| EnhanceError::Inference(e.to_string()))?;
                let outs = entry
                    .session
                    .run(ort::inputs!["x" => inp])
                    .map_err(|e| EnhanceError::Inference(e.to_string()))?;
                let (shape, logits) = outs[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| EnhanceError::Inference(e.to_string()))?;
                let steps = shape.get(1).copied().unwrap_or(0) as usize;
                let classes = shape.get(2).copied().unwrap_or(0) as usize;
                let (text, rec_confidence) = decode_ctc(logits, steps, classes, &dict_chars);
                if !text.is_empty() && rec_confidence >= 0.45 {
                    results.push(OcrLine {
                        bbox: *bbox,
                        det_score: *det_score,
                        text,
                        rec_confidence,
                    });
                }
            }
            Ok(results)
        })?;

        Ok(lines)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctc_decodes_collapsing_repeats_and_blanks() {
        let dict = ["<blank>", "H", "I", " "];
        // T=5, C=4 -> H, H, blank, I, I => "HI"
        let logits = [
            0.1, 0.9, 0.0, 0.0, // H
            0.1, 0.8, 0.1, 0.0, // H (repeat)
            0.9, 0.0, 0.1, 0.0, // blank
            0.0, 0.0, 0.95, 0.0, // I
            0.0, 0.0, 0.85, 0.0, // I (repeat)
        ];
        let (text, conf) = decode_ctc(&logits, 5, 4, &dict);
        assert_eq!(text, "HI");
        assert!((conf - 0.925).abs() < 1e-4);
    }

    #[test]
    fn extracts_box_above_threshold_and_ignores_noise() {
        let (pw, ph) = (40, 20);
        let mut prob = vec![0.0_f32; pw * ph];
        for y in 6..12 {
            for x in 10..26 {
                prob[y * pw + x] = 0.92;
            }
        }
        // Tiny 2x2 speck ignored
        prob[2 * pw + 2] = 0.95;
        prob[2 * pw + 3] = 0.95;
        let boxes = extract_text_boxes(&prob, pw, ph, 400, 200, 0.3, 0.55);
        assert_eq!(boxes.len(), 1);
        assert!(boxes[0].0.width > 120 && boxes[0].0.height > 40);
    }
}
