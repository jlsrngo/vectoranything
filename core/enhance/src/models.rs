//! Local ONNX model manifest and discovery (no network I/O).

use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

/// Available AI preprocessing model slots (permissive open licenses).
///
/// Each slot checks preferred modern lightweight models first (e.g. SPAN 2× FP16,
/// BiRefNet_lite / ISNet) and seamlessly falls back to legacy filenames if already
/// installed in the user's `models/` directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelKind {
    /// Vector-clean 2× sharpening for flat art, logos & illustrations
    /// (`2x_ModernSpanimationV1_fp16.onnx` / `vectorclean_2x_v2_fp16.onnx`, ~0.8–4 MB).
    SpanArt,
    /// Universal 2× de-JPEG & denoise for photos and compressed images
    /// (`2x_NomosUni_span_multijpg_fp16.onnx` / `2x_NomosUni_span_multijpg.onnx`, ~1.5–4 MB).
    SpanPhoto,
    /// Logo/flat-art 1× restoration & JPEG cleanup
    /// (`restorer_fp16.onnx` / `restorer.onnx`, ~38–76 MB, Apache-2.0, Logolabs/inkvec-denoiser-001).
    RestoreLogo,
    /// 2-Head Ink + Flat-Color separator (`inkflat_convnext_tiny_v1_fp16.onnx`, ~56 MB FP16).
    /// Outputs pure black `ink_alpha` and borderless `flat_rgb` layers for clean 2-layer SVG tracing.
    InkFlat,
    /// Scale 1× 2-Head Anti-Halo Restoration (`restore_1x_convnext_base_2head_v1_fp16.onnx`, ~180–190 MB FP16).
    /// Same `rgb -> (ink_alpha, flat_rgb)` contract as `InkFlat` with higher capacity.
    Restore1x,
    /// Lightweight 1× artifact/speck refiner (`vectorrefine_1x_fp16.onnx`, ~0.8 MB FP16).
    VectorRefine,
    /// Contour node & sharp-corner Transformer refiner (`pathrefiner_128_fp16.onnx`, ~15 MB FP16).
    PathRefiner,
    /// PP-OCRv5 Mobile text detector (`ppocrv5_mobile_det.onnx`, 4.7 MB, Apache-2.0).
    OcrDet,
    /// PP-OCRv5 Latin CTC text recognizer (`ppocrv5_latin_rec.onnx`, 7.5 MB, Apache-2.0).
    OcrRec,
    /// ClosedBrain/FontDNA-V2 INT8 typography & style analyzer (`glyphdna_int8.onnx`, 8.5 MB, MIT).
    FontDna,
    /// Storia Google Fonts visual classifier (`storia_font_classify.onnx`, ~62 MB, 3,473 classes).
    StoriaFont,
    /// Salient foreground segmentation (`birefnet_lite_fp16.onnx` / `isnet-general-use.onnx` / `u2netp.onnx`).
    RemoveBg,
}

impl ModelKind {
    pub const ALL: &'static [ModelKind] = &[
        ModelKind::SpanArt,
        ModelKind::SpanPhoto,
        ModelKind::RestoreLogo,
        ModelKind::InkFlat,
        ModelKind::Restore1x,
        ModelKind::VectorRefine,
        ModelKind::PathRefiner,
        ModelKind::OcrDet,
        ModelKind::OcrRec,
        ModelKind::FontDna,
        ModelKind::StoriaFont,
        ModelKind::RemoveBg,
    ];

    /// Primary recommended filename for this model slot.
    pub fn filename(self) -> &'static str {
        self.candidate_filenames()[0]
    }

    /// Priority-ordered candidate filenames searched inside `models/`.
    /// Preferred FP16 / modern models come first; legacy filenames remain supported as fallbacks.
    pub fn candidate_filenames(self) -> &'static [&'static str] {
        match self {
            ModelKind::SpanArt => &[
                "vectorclean_2x_v2_fp16.onnx",
                "2x_ModernSpanimationV1_fp16.onnx",
                "vectorclean_2x_fp16.onnx",
                "2x_ModernSpanimationV1.onnx",
                "2x_HFA2k_LUDVAE_SPAN_fp16.onnx",
                "2x_HFA2k_LUDVAE_SPAN.onnx",
                "span_art_2x_fp16.onnx",
                "span_art_2x.onnx",
                "RealESRGAN_x4plus_anime_6B_fp16.onnx",
                "RealESRGAN_x4plus_anime_6B.onnx",
            ],
            ModelKind::SpanPhoto => &[
                "2x_NomosUni_span_multijpg_fp16.onnx",
                "2x_NomosUni_span_multijpg.onnx",
                "2x_NomosUni_compact_otf_fp16.onnx",
                "2x_NomosUni_compact_otf.onnx",
                "span_photo_2x_fp16.onnx",
                "span_photo_2x.onnx",
                "realesr-general-wdn-x4v3_fp16.onnx",
                "realesr-general-wdn-x4v3.onnx",
            ],
            ModelKind::RestoreLogo => &[
                "restorer_fp16.onnx",
                "restorer.onnx",
            ],
            ModelKind::InkFlat => &[
                "inkflat_convnext_tiny_v1_fp16.onnx",
                "inkflat_convnext_tiny_v1_fp32.onnx",
                "inkflat_2head_fp16.onnx",
            ],
            ModelKind::Restore1x => &[
                "restore_1x_convnext_base_2head_v1_fp16.onnx",
                "restore_1x_convnext_base_2head_v1_fp32.onnx",
            ],
            ModelKind::VectorRefine => &[
                "vectorrefine_1x_fp16.onnx",
                "vectorrefine_1x_fp32.onnx",
            ],
            ModelKind::PathRefiner => &[
                "pathrefiner_128_fp16.onnx",
                "pathrefiner_128_fp32.onnx",
            ],
            ModelKind::OcrDet => &[
                "ppocrv5_mobile_det.onnx",
                "ppocrv5_det.onnx",
                "ppocrv3_det.onnx",
            ],
            ModelKind::OcrRec => &[
                "ppocrv5_latin_rec.onnx",
            ],
            ModelKind::FontDna => &[
                "glyphdna_int8.onnx",
                "glyphdna.onnx",
            ],
            ModelKind::StoriaFont => &[
                "storia_font_classify.onnx",
            ],
            ModelKind::RemoveBg => &[
                "birefnet_lite_fp16.onnx",
                "birefnet_lite.onnx",
                "isnet-general-use_fp16.onnx",
                "isnet-general-use.onnx",
                "isnet-anime.onnx",
                "modnet_fp16.onnx",
                "modnet.onnx",
                "u2netp.onnx",
            ],
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ModelKind::SpanArt => "SPAN 2× Ilustrasi & Logo",
            ModelKind::SpanPhoto => "SPAN 2× Bersihkan JPEG / Foto",
            ModelKind::RestoreLogo => "Pulihkan logo/flat-art (inkvec 1×)",
            ModelKind::InkFlat => "Pemisah 2-Layer Tinta + Warna (ConvNeXt-Tiny)",
            ModelKind::Restore1x => "Restorasi Anti-Halo 1× (ConvNeXt-Base 2-Head)",
            ModelKind::VectorRefine => "Perapi Warna 1× (VectorRefine)",
            ModelKind::PathRefiner => "Perapi Sudut & Kurva SVG (PathRefiner 128)",
            ModelKind::OcrDet => "Deteksi Teks OCR (PP-OCRv5 Mobile)",
            ModelKind::OcrRec => "Baca Teks Latin OCR (PP-OCRv5)",
            ModelKind::FontDna => "Analisis Gaya Font 3-Gate (FontDNA-V2)",
            ModelKind::StoriaFont => "Pencari Google Fonts Visual (Storia 3.473 kelas)",
            ModelKind::RemoveBg => "Hapus latar pintar (BiRefNet / ISNet / u2netp)",
        }
    }

    pub fn license(self) -> &'static str {
        match self {
            ModelKind::SpanArt | ModelKind::SpanPhoto => "MIT / CC-BY",
            ModelKind::RestoreLogo
            | ModelKind::InkFlat
            | ModelKind::Restore1x
            | ModelKind::OcrDet
            | ModelKind::OcrRec
            | ModelKind::StoriaFont => "Apache-2.0",
            ModelKind::VectorRefine | ModelKind::PathRefiner | ModelKind::FontDna => "MIT",
            ModelKind::RemoveBg => "MIT / Apache-2.0",
        }
    }

    /// Default expected scale factor (actual scale is also auto-detected at runtime from ONNX output).
    pub fn scale(self) -> u32 {
        match self {
            ModelKind::SpanArt | ModelKind::SpanPhoto => 2,
            ModelKind::RestoreLogo
            | ModelKind::InkFlat
            | ModelKind::Restore1x
            | ModelKind::VectorRefine
            | ModelKind::PathRefiner
            | ModelKind::OcrDet
            | ModelKind::OcrRec
            | ModelKind::FontDna
            | ModelKind::StoriaFont
            | ModelKind::RemoveBg => 1,
        }
    }

    pub fn expected_bytes_approx(self) -> &'static str {
        match self {
            ModelKind::SpanArt => "~0.8–4 MB",
            ModelKind::SpanPhoto => "~2–4 MB",
            ModelKind::RestoreLogo => "~38–76 MB",
            ModelKind::InkFlat => "~56 MB",
            ModelKind::Restore1x => "~180–190 MB",
            ModelKind::VectorRefine => "~0.8 MB",
            ModelKind::PathRefiner => "~15 MB",
            ModelKind::OcrDet => "~4.7 MB",
            ModelKind::OcrRec => "~7.5 MB",
            ModelKind::FontDna => "~8.5 MB",
            ModelKind::StoriaFont => "~62 MB",
            ModelKind::RemoveBg => "~4.7–88 MB",
        }
    }

    /// Resolves the first existing model file in `dir`, or returns the primary expected path.
    pub fn resolve_in(self, dir: &Path) -> PathBuf {
        for name in self.candidate_filenames() {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return candidate;
            }
        }
        dir.join(self.filename())
    }
}

#[derive(Debug, Clone)]
pub struct ModelStatus {
    pub kind: ModelKind,
    pub path: PathBuf,
    pub available: bool,
    pub file_bytes: Option<u64>,
}

/// Default local model directory: checks `./models`, `<exe_dir>/models`,
/// up to 3 parent dirs of the executable (for `target/debug` or `target/release`),
/// and `%LOCALAPPDATA%\VectorAnything\models` (or `$XDG_DATA_HOME/vectoranything/models`).
pub fn default_models_dir() -> PathBuf {
    let local = PathBuf::from("models");
    if local.is_dir() {
        return local;
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut dir = exe.parent();
        for _ in 0..4 {
            let Some(d) = dir else { break };
            let candidate = d.join("models");
            if candidate.is_dir() {
                return candidate;
            }
            dir = d.parent();
        }
    }
    if let Some(base) = std::env::var_os("LOCALAPPDATA") {
        let p = PathBuf::from(base).join("VectorAnything").join("models");
        if p.is_dir() {
            return p;
        }
    }
    if let Some(base) = std::env::var_os("XDG_DATA_HOME") {
        let p = PathBuf::from(base).join("vectoranything").join("models");
        if p.is_dir() {
            return p;
        }
    }
    local
}

/// Checks presence and file size of all known model slots inside `dir`.
pub fn inspect_models(dir: &Path) -> Vec<ModelStatus> {
    ModelKind::ALL
        .iter()
        .copied()
        .map(|kind| {
            let path = kind.resolve_in(dir);
            let meta = std::fs::metadata(&path).ok().filter(|m| m.is_file());
            ModelStatus {
                kind,
                path,
                available: meta.is_some(),
                file_bytes: meta.map(|m| m.len()),
            }
        })
        .collect()
}

/// Discovers any extra custom `.onnx` files in `dir` that do not match the built-in slots.
pub fn discover_custom_models(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let is_onnx = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("onnx"));
        if !is_onnx {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let is_builtin = ModelKind::ALL
            .iter()
            .any(|k| k.candidate_filenames().iter().any(|&c| c.eq_ignore_ascii_case(name)));
        if !is_builtin {
            out.push(path);
        }
    }
    out.sort();
    out
}

/// Computes lowercase hex SHA-256 of a local file.
pub fn sha256_file(path: &Path) -> Result<String, std::io::Error> {
    let bytes = std::fs::read(path)?;
    let digest = Sha256::digest(&bytes);
    let mut hex = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(hex, "{b:02x}");
    }
    Ok(hex)
}
