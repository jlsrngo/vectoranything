//! FontDNA-V2 typography analyzer + strict 3-Gate Font Match Guard.
//!
//! Prevents substituting a wrong font (e.g. bold -> italic, sans -> serif) by
//! requiring every candidate font to pass all three independent gates:
//! 1. **Style/Weight Gate:** `bold`, `italic`, and `category` match FontDNA-V2 predictions.
//! 2. **Geometry Gate:** rendered width/height aspect ratio and slant match the source crop.
//! 3. **Pixel-IoU Gate:** binary glyph mask overlap against the real image crop is `>= 0.85`.
//!
//! If any gate fails, callers MUST fall back to tracing the real glyph pixels from the image.

#[cfg(feature = "onnx")]
use crate::models::ModelKind;
#[cfg(feature = "onnx")]
use crate::{EnhanceError, Enhancer};

pub const MIN_PIXEL_IOU: f32 = 0.85;
pub const MAX_ASPECT_REL_ERR: f32 = 0.14;
pub const MAX_SLANT_DEG_DIFF: f32 = 5.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FontCategory {
    Serif,
    Sans,
    Display,
    Handwriting,
    Monospace,
}

impl FontCategory {
    pub fn from_index(idx: usize) -> Self {
        match idx {
            0 => FontCategory::Serif,
            1 => FontCategory::Sans,
            2 => FontCategory::Display,
            3 => FontCategory::Handwriting,
            _ => FontCategory::Monospace,
        }
    }
}

/// Predicted typography profile from `ClosedBrain/FontDNA-V2` (`glyphdna_int8.onnx`).
#[derive(Debug, Clone)]
pub struct FontProfile {
    pub embedding: Vec<f32>,
    pub bold_prob: f32,
    pub italic_prob: f32,
    pub underline_prob: f32,
    pub strike_prob: f32,
    pub category: FontCategory,
    pub category_prob: f32,
    pub confidence: f32,
}

impl FontProfile {
    pub fn is_bold(&self) -> bool {
        self.bold_prob >= 0.55
    }

    pub fn is_italic(&self) -> bool {
        self.italic_prob >= 0.55
    }
}

/// Metadata & rendered binary mask of a candidate local font for 3-gate verification.
#[derive(Debug, Clone)]
pub struct FontCandidate<'a> {
    pub family: String,
    pub is_bold: bool,
    pub is_italic: bool,
    pub category: FontCategory,
    pub aspect_ratio: f32,
    pub slant_deg: f32,
    pub rendered_mask: &'a [bool],
    pub mask_w: usize,
    pub mask_h: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub enum GateRejection {
    LowFontConfidence(f32),
    StyleMismatch(&'static str),
    CategoryMismatch { expected: FontCategory, got: FontCategory },
    AspectMismatch { expected: f32, got: f32 },
    SlantMismatch { expected: f32, got: f32 },
    LowPixelIoU(f32),
    MaskDimensionMismatch,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GateReport {
    pub passed: bool,
    pub pixel_iou: f32,
    pub reason: Option<GateRejection>,
}

/// Computes binary Intersection-over-Union between two equal-sized glyph masks.
pub fn pixel_iou(source_mask: &[bool], candidate_mask: &[bool]) -> f32 {
    if source_mask.is_empty() || source_mask.len() != candidate_mask.len() {
        return 0.0;
    }
    let mut inter = 0usize;
    let mut union = 0usize;
    for (&a, &b) in source_mask.iter().zip(candidate_mask.iter()) {
        if a && b {
            inter += 1;
        }
        if a || b {
            union += 1;
        }
    }
    if union == 0 {
        0.0
    } else {
        inter as f32 / union as f32
    }
}

/// Enforces the strict 3-Gate Font Match Guard before allowing font-outline replacement.
pub fn verify_three_gates(
    profile: &FontProfile,
    src_aspect: f32,
    src_slant_deg: f32,
    src_mask: &[bool],
    src_w: usize,
    src_h: usize,
    candidate: &FontCandidate<'_>,
) -> GateReport {
    // Gate 1: Style / Weight / Category guard (never swap bold <-> italic or sans <-> serif).
    if profile.confidence < 0.55 {
        return GateReport {
            passed: false,
            pixel_iou: 0.0,
            reason: Some(GateRejection::LowFontConfidence(profile.confidence)),
        };
    }
    if profile.bold_prob >= 0.65 && !candidate.is_bold {
        return GateReport {
            passed: false,
            pixel_iou: 0.0,
            reason: Some(GateRejection::StyleMismatch("bold")),
        };
    }
    if profile.bold_prob <= 0.25 && candidate.is_bold {
        return GateReport {
            passed: false,
            pixel_iou: 0.0,
            reason: Some(GateRejection::StyleMismatch("regular_vs_bold")),
        };
    }
    if profile.italic_prob >= 0.55 && !candidate.is_italic {
        return GateReport {
            passed: false,
            pixel_iou: 0.0,
            reason: Some(GateRejection::StyleMismatch("italic")),
        };
    }
    if profile.italic_prob <= 0.25 && candidate.is_italic {
        return GateReport {
            passed: false,
            pixel_iou: 0.0,
            reason: Some(GateRejection::StyleMismatch("upright_vs_italic")),
        };
    }
    if profile.category_prob >= 0.72 && profile.category != candidate.category {
        return GateReport {
            passed: false,
            pixel_iou: 0.0,
            reason: Some(GateRejection::CategoryMismatch {
                expected: profile.category,
                got: candidate.category,
            }),
        };
    }

    // Gate 2: Geometry guard (width/height aspect ratio and slant).
    let aspect_rel = ((candidate.aspect_ratio - src_aspect).abs()) / src_aspect.max(0.01);
    if aspect_rel > MAX_ASPECT_REL_ERR {
        return GateReport {
            passed: false,
            pixel_iou: 0.0,
            reason: Some(GateRejection::AspectMismatch {
                expected: src_aspect,
                got: candidate.aspect_ratio,
            }),
        };
    }
    if (candidate.slant_deg - src_slant_deg).abs() > MAX_SLANT_DEG_DIFF {
        return GateReport {
            passed: false,
            pixel_iou: 0.0,
            reason: Some(GateRejection::SlantMismatch {
                expected: src_slant_deg,
                got: candidate.slant_deg,
            }),
        };
    }

    // Gate 3: Pixel-IoU guard (>= 0.85 overlap against the actual glyph pixels).
    if candidate.mask_w != src_w
        || candidate.mask_h != src_h
        || src_mask.len() != src_w * src_h
        || candidate.rendered_mask.len() != candidate.mask_w * candidate.mask_h
    {
        return GateReport {
            passed: false,
            pixel_iou: 0.0,
            reason: Some(GateRejection::MaskDimensionMismatch),
        };
    }
    let iou = pixel_iou(src_mask, candidate.rendered_mask);
    if iou < MIN_PIXEL_IOU {
        return GateReport {
            passed: false,
            pixel_iou: iou,
            reason: Some(GateRejection::LowPixelIoU(iou)),
        };
    }

    GateReport {
        passed: true,
        pixel_iou: iou,
        reason: None,
    }
}

#[inline]
#[cfg(feature = "onnx")]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-60.0, 60.0)).exp())
}

#[cfg(feature = "onnx")]
fn softmax(xs: &[f32]) -> Vec<f32> {
    let mx = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = xs.iter().map(|&v| (v - mx).exp()).collect();
    let sum: f32 = exps.iter().sum::<f32>().max(1e-8);
    exps.into_iter().map(|v| v / sum).collect()
}

/// Runs `ClosedBrain/FontDNA-V2` (`glyphdna_int8.onnx`) on a single RGBA word crop.
#[cfg(feature = "onnx")]
pub fn analyze_word_font(
    enhancer: &Enhancer,
    crop_rgba: &[u8],
    cw: u32,
    ch: u32,
) -> Result<FontProfile, EnhanceError> {
    use ort::value::Tensor;

    let model_path = enhancer.model_path(ModelKind::FontDna);
    if !model_path.is_file() {
        return Err(EnhanceError::ModelMissing(model_path));
    }
    if cw == 0 || ch == 0 || crop_rgba.len() != (cw as usize) * (ch as usize) * 4 {
        return Err(EnhanceError::Inference("Crop RGBA tidak valid untuk FontDNA.".into()));
    }

    let dw_raw = ((cw as f32 * 40.0 / ch as f32).round() as usize).clamp(8, 320);
    let dw = dw_raw.div_ceil(8) * 8;
    let mut gray = vec![0.0_f32; 40 * dw];
    for y in 0..40 {
        let sy = ((y as f32 + 0.5) * ch as f32 / 40.0)
            .floor()
            .clamp(0.0, (ch - 1) as f32) as usize;
        for x in 0..dw {
            let sx = ((x as f32 + 0.5) * cw as f32 / dw as f32)
                .floor()
                .clamp(0.0, (cw - 1) as f32) as usize;
            let p = (sy * cw as usize + sx) * 4;
            let l = 0.299 * crop_rgba[p] as f32
                + 0.587 * crop_rgba[p + 1] as f32
                + 0.114 * crop_rgba[p + 2] as f32;
            gray[y * dw + x] = l / 255.0;
        }
    }
    let mean = gray.iter().sum::<f32>() / gray.len() as f32;
    let var = gray.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / gray.len() as f32;
    let std = var.sqrt() + 1e-4;
    for v in &mut gray {
        *v = (*v - mean) / std;
    }
    let cols = vec![(dw / 8) as i64];

    crate::with_session(&model_path, &enhancer.models_dir, |entry| {
        let t_img = Tensor::from_array(([1usize, 1, 40, dw], gray))
            .map_err(|e| EnhanceError::Inference(e.to_string()))?;
        let t_cols = Tensor::from_array(([1usize], cols))
            .map_err(|e| EnhanceError::Inference(e.to_string()))?;
        let outs = entry
            .session
            .run(ort::inputs!["img" => t_img, "cols" => t_cols])
            .map_err(|e| EnhanceError::Inference(e.to_string()))?;
        let (_, emb_raw) = outs["emb"]
            .try_extract_tensor::<f32>()
            .map_err(|e| EnhanceError::Inference(e.to_string()))?;
        let norm = emb_raw.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-8);
        let embedding: Vec<f32> = emb_raw.iter().map(|&v| v / norm).collect();

        let (_, style_log) = outs["style"]
            .try_extract_tensor::<f32>()
            .map_err(|e| EnhanceError::Inference(e.to_string()))?;
        let (_, cat_log) = outs["cat"]
            .try_extract_tensor::<f32>()
            .map_err(|e| EnhanceError::Inference(e.to_string()))?;
        let (_, conf_log) = outs["conf"]
            .try_extract_tensor::<f32>()
            .map_err(|e| EnhanceError::Inference(e.to_string()))?;

        let cats = softmax(cat_log);
        let (cat_idx, cat_prob) = cats
            .iter()
            .copied()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap_or((1, 0.0));

        Ok(FontProfile {
            embedding,
            bold_prob: sigmoid(style_log.first().copied().unwrap_or(0.0)),
            italic_prob: sigmoid(style_log.get(1).copied().unwrap_or(0.0)),
            underline_prob: sigmoid(style_log.get(2).copied().unwrap_or(0.0)),
            strike_prob: sigmoid(style_log.get(3).copied().unwrap_or(0.0)),
            category: FontCategory::from_index(cat_idx),
            category_prob: cat_prob,
            confidence: sigmoid(conf_log.first().copied().unwrap_or(0.0)),
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(bold: f32, italic: f32, cat: FontCategory) -> FontProfile {
        FontProfile {
            embedding: vec![1.0, 0.0],
            bold_prob: bold,
            italic_prob: italic,
            underline_prob: 0.0,
            strike_prob: 0.0,
            category: cat,
            category_prob: 0.90,
            confidence: 0.92,
        }
    }

    #[test]
    fn rejects_bold_to_italic_mismatch_and_low_iou() {
        let src_mask = vec![true; 100];
        let cand_italic = FontCandidate {
            family: "SomeItalic".into(),
            is_bold: false,
            is_italic: true,
            category: FontCategory::Sans,
            aspect_ratio: 4.0,
            slant_deg: 10.0,
            rendered_mask: &src_mask,
            mask_w: 20,
            mask_h: 5,
        };
        let p_bold = profile(0.88, 0.04, FontCategory::Sans);
        let r1 = verify_three_gates(&p_bold, 4.0, 0.0, &src_mask, 20, 5, &cand_italic);
        assert!(!r1.passed);
        assert_eq!(r1.reason, Some(GateRejection::StyleMismatch("bold")));

        // Matching style & geometry but only 80% pixel IoU -> rejected (< 0.85).
        let mut partial_mask = vec![true; 80];
        partial_mask.extend(vec![false; 20]);
        let cand_low_iou = FontCandidate {
            family: "AlmostSans-Bold".into(),
            is_bold: true,
            is_italic: false,
            category: FontCategory::Sans,
            aspect_ratio: 4.0,
            slant_deg: 0.0,
            rendered_mask: &partial_mask,
            mask_w: 20,
            mask_h: 5,
        };
        let r2 = verify_three_gates(&p_bold, 4.0, 0.0, &src_mask, 20, 5, &cand_low_iou);
        assert!(!r2.passed);
        assert!(matches!(r2.reason, Some(GateRejection::LowPixelIoU(_))));
    }

    #[test]
    fn passes_when_all_three_gates_match() {
        let src_mask = vec![true; 100];
        let mut good_mask = vec![true; 90];
        good_mask.extend(vec![false; 10]);
        let p = profile(0.90, 0.02, FontCategory::Sans);
        let cand = FontCandidate {
            family: "ExactSans-Bold".into(),
            is_bold: true,
            is_italic: false,
            category: FontCategory::Sans,
            aspect_ratio: 4.1,
            slant_deg: 1.0,
            rendered_mask: &good_mask,
            mask_w: 20,
            mask_h: 5,
        };
        let r = verify_three_gates(&p, 4.0, 0.0, &src_mask, 20, 5, &cand);
        assert!(r.passed);
        assert!(r.pixel_iou >= 0.85);
    }
}
