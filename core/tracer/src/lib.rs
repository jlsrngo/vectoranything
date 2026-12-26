//! VectorAnything tracing crate.
//!
//! Wraps the pure-Rust raster-to-SVG engine behind a stable API so `ui` stays
//! decoupled from the underlying tracing implementation (`vectorcraft-trace` can
//! replace `engine.rs` later without touching UI code).

#[allow(dead_code, clippy::all)]
mod engine;

use serde::Deserialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiMode {
    Color,
    Gray,
    Bw,
}

impl UiMode {
    pub fn code(self) -> u32 {
        match self {
            UiMode::Color => 0,
            UiMode::Gray => 1,
            UiMode::Bw => 2,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            UiMode::Color => "Warna",
            UiMode::Gray => "Abu-abu",
            UiMode::Bw => "Hitam putih",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preset {
    Logo,
    Ilustrasi,
    Photo,
    Lineart,
    Stiker,
}

impl Preset {
    pub const ALL: &'static [Preset] = &[
        Preset::Logo,
        Preset::Ilustrasi,
        Preset::Photo,
        Preset::Lineart,
        Preset::Stiker,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Preset::Logo => "Logo",
            Preset::Ilustrasi => "Ilustrasi",
            Preset::Photo => "Foto",
            Preset::Lineart => "Line art",
            Preset::Stiker => "Stiker",
        }
    }

    pub fn settings(self) -> TraceSettings {
        match self {
            Preset::Logo => TraceSettings {
                mode: UiMode::Color,
                colors: 7,
                detail: 76,
                smoothing: 40,
                threshold: 55,
                remove_bg: true,
                tol: 38,
            },
            Preset::Ilustrasi => TraceSettings {
                mode: UiMode::Color,
                colors: 12,
                detail: 68,
                smoothing: 52,
                threshold: 55,
                remove_bg: false,
                tol: 34,
            },
            Preset::Photo => TraceSettings {
                mode: UiMode::Color,
                colors: 18,
                detail: 74,
                smoothing: 46,
                threshold: 55,
                remove_bg: false,
                tol: 34,
            },
            Preset::Lineart => TraceSettings {
                mode: UiMode::Bw,
                colors: 2,
                detail: 82,
                smoothing: 22,
                threshold: 58,
                remove_bg: true,
                tol: 40,
            },
            Preset::Stiker => TraceSettings {
                mode: UiMode::Color,
                colors: 8,
                detail: 72,
                smoothing: 64,
                threshold: 55,
                remove_bg: true,
                tol: 38,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TraceSettings {
    pub mode: UiMode,
    pub colors: u32,
    pub detail: u32,
    pub smoothing: u32,
    pub threshold: u32,
    pub remove_bg: bool,
    pub tol: u32,
}

impl Default for TraceSettings {
    fn default() -> Self {
        Preset::Ilustrasi.settings()
    }
}

impl TraceSettings {
    pub fn clamped(mut self) -> Self {
        self.colors = self.colors.clamp(2, 24);
        self.detail = self.detail.clamp(10, 100);
        self.smoothing = self.smoothing.clamp(0, 100);
        self.threshold = self.threshold.clamp(15, 85);
        self.tol = self.tol.clamp(0, 100);
        self
    }
}

#[derive(Debug, Clone)]
pub struct PaletteSwatch {
    pub hex: String,
    pub pct: f64,
}

#[derive(Debug, Clone)]
pub struct TraceOutput {
    pub svg: String,
    pub width: u32,
    pub height: u32,
    pub colors: usize,
    pub paths: usize,
    pub shapes: usize,
    pub bytes: usize,
    pub transparent: bool,
    pub palette: Vec<PaletteSwatch>,
}

#[derive(Deserialize)]
struct RawMeta {
    ok: bool,
    error: Option<String>,
    #[serde(default)]
    width: u32,
    #[serde(default)]
    height: u32,
    #[serde(default)]
    colors: usize,
    #[serde(default)]
    paths: usize,
    #[serde(default)]
    shapes: usize,
    #[serde(default)]
    bytes: usize,
    #[serde(default)]
    transparent: bool,
    #[serde(default)]
    palette: Vec<(String, f64)>,
}

/// Computes target working dimensions matching the web front end's `preparePixels`.
pub fn target_dimensions(nw: u32, nh: u32, detail: u32) -> (u32, u32) {
    if nw == 0 || nh == 0 {
        return (0, 0);
    }
    let detail_f = detail.clamp(10, 100) as f64;
    let max_side = (560.0 + (detail_f / 100.0) * 880.0).round();
    let n_max = nw.max(nh) as f64;
    let scale = if n_max > max_side {
        max_side / n_max
    } else if n_max < 420.0 {
        420.0 / n_max
    } else {
        1.0
    };
    let mut w = (nw as f64 * scale).round().max(1.0) as u32;
    let mut h = (nh as f64 * scale).round().max(1.0) as u32;
    let area = (w as u64).saturating_mul(h as u64);
    if area > 4_000_000 {
        let k = (4_000_000.0 / area as f64).sqrt();
        w = (w as f64 * k).floor().max(1.0) as u32;
        h = (h as f64 * k).floor().max(1.0) as u32;
    }
    (w, h)
}

/// Traces RGBA8 pixels into pure SVG + metadata.
pub fn trace_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    settings: TraceSettings,
) -> Result<TraceOutput, String> {
    let s = settings.clamped();
    let raw = engine::run_trace(
        rgba,
        width as usize,
        height as usize,
        s.mode.code(),
        s.colors,
        s.detail,
        s.smoothing,
        s.threshold,
        s.remove_bg,
        s.tol,
    );
    let text = String::from_utf8(raw).map_err(|_| "Keluaran mesin tidak valid (UTF-8).".to_string())?;
    let (meta_line, svg) = text
        .split_once('\n')
        .ok_or_else(|| "Keluaran mesin tidak dikenali.".to_string())?;
    let meta: RawMeta = serde_json::from_str(meta_line)
        .map_err(|_| "Metadata mesin tidak bisa dibaca.".to_string())?;
    if !meta.ok {
        return Err(meta
            .error
            .unwrap_or_else(|| "Tidak ada bentuk yang bisa dijiplak.".to_string()));
    }
    Ok(TraceOutput {
        svg: svg.to_string(),
        width: meta.width,
        height: meta.height,
        colors: meta.colors,
        paths: meta.paths,
        shapes: meta.shapes,
        bytes: if meta.bytes > 0 { meta.bytes } else { svg.len() },
        transparent: meta.transparent,
        palette: meta
            .palette
            .into_iter()
            .map(|(hex, pct)| PaletteSwatch { hex, pct })
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect_sample(w: u32, h: u32) -> Vec<u8> {
        let mut buf = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let inside = x >= w / 4 && x < (w * 3) / 4 && y >= h / 4 && y < (h * 3) / 4;
                if inside {
                    buf.extend_from_slice(&[255, 91, 46, 255]);
                } else {
                    buf.extend_from_slice(&[244, 240, 230, 255]);
                }
            }
        }
        buf
    }

    #[test]
    fn traces_all_presets_to_pure_svg() {
        let rgba = rect_sample(96, 96);
        for preset in Preset::ALL {
            let out = trace_rgba(&rgba, 96, 96, preset.settings())
                .unwrap_or_else(|e| panic!("preset {:?} failed: {e}", preset));
            assert!(out.svg.contains("<svg"), "{preset:?} missing <svg");
            assert!(!out.svg.contains("<image"), "{preset:?} must not embed <image>");
            assert!(out.shapes > 0 && out.paths > 0);
            assert!(out.colors >= 1);
        }
    }

    #[test]
    fn rejects_empty_transparent() {
        let rgba = vec![0u8; 64 * 64 * 4];
        let err = trace_rgba(&rgba, 64, 64, Preset::Ilustrasi.settings()).unwrap_err();
        assert!(err.contains("transparan"));
    }

    #[test]
    fn target_dimensions_respect_bounds() {
        let (w, h) = target_dimensions(4000, 2000, 68);
        assert!(w <= 1200 && h < w);
        let (w2, h2) = target_dimensions(100, 50, 68);
        assert_eq!(w2, 420);
        assert_eq!(h2, 210);
    }
}
