//! Local ONNX model manifest and discovery (no network I/O).

use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

/// Available AI preprocessing models (all permissive BSD-3 / Apache-2.0 licenses).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelKind {
    /// Logo/flat-art cleanup & JPEG restoration (`restorer.onnx`, ~76 MB, Apache-2.0, Logolabs/inkvec-denoiser-001).
    RestoreLogo,
    /// Denoise & de-JPEG artifact cleanup (`realesr-general-wdn-x4v3.onnx`, ~4.9 MB, BSD-3-Clause).
    Denoise,
    /// Edge-sharpening for flat art, logos & anime (`RealESRGAN_x4plus_anime_6B.onnx`, ~8.6 MB, BSD-3-Clause).
    SharpenArt,
    /// Salient subject foreground mask (`u2netp.onnx`, ~4.7 MB, Apache-2.0).
    RemoveBg,
}

impl ModelKind {
    pub const ALL: &'static [ModelKind] = &[
        ModelKind::RestoreLogo,
        ModelKind::Denoise,
        ModelKind::SharpenArt,
        ModelKind::RemoveBg,
    ];

    pub fn filename(self) -> &'static str {
        match self {
            ModelKind::RestoreLogo => "restorer.onnx",
            ModelKind::Denoise => "realesr-general-wdn-x4v3.onnx",
            ModelKind::SharpenArt => "RealESRGAN_x4plus_anime_6B.onnx",
            ModelKind::RemoveBg => "u2netp.onnx",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ModelKind::RestoreLogo => "Pulihkan logo/flat-art (inkvec)",
            ModelKind::Denoise => "Bersihkan JPEG / noise",
            ModelKind::SharpenArt => "Tajamkan ilustrasi & logo",
            ModelKind::RemoveBg => "Hapus latar pintar (AI)",
        }
    }

    pub fn license(self) -> &'static str {
        match self {
            ModelKind::RestoreLogo | ModelKind::RemoveBg => "Apache-2.0",
            ModelKind::Denoise | ModelKind::SharpenArt => "BSD-3-Clause",
        }
    }

    pub fn scale(self) -> u32 {
        match self {
            ModelKind::RestoreLogo | ModelKind::RemoveBg => 1,
            ModelKind::Denoise | ModelKind::SharpenArt => 4,
        }
    }

    pub fn expected_bytes_approx(self) -> &'static str {
        match self {
            ModelKind::RestoreLogo => "~76 MB",
            ModelKind::Denoise => "~4.9 MB",
            ModelKind::SharpenArt => "~8.6 MB",
            ModelKind::RemoveBg => "~4.7 MB",
        }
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
/// and `%LOCALAPPDATA%\VectorAnything\models`.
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
    local
}

/// Checks presence and file size of all known models inside `dir`.
pub fn inspect_models(dir: &Path) -> Vec<ModelStatus> {
    ModelKind::ALL
        .iter()
        .copied()
        .map(|kind| {
            let path = dir.join(kind.filename());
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
