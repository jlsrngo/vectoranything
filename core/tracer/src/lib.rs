//! VectorAnything tracing crate.
//!
//! Raster-to-SVG tracing backend with edge flood-fill background removal and pure SVG serialization.

mod bg;
mod cleanup;
mod cli_provider;
mod clipen_autofit;
mod clipen_blueprint;
mod clipen_bridge;
mod clipen_compiler;
mod font_curves;
pub mod halftone_kernel;
pub mod kernel;
pub mod object_group;
mod paint;
pub mod region_map;
mod svg;
mod text_curves;
mod vlm_client;

pub use halftone_kernel::{
    HalftoneConfig, HalftoneDot, extract_halftone_dots, inject_svg_layer, render_halftone_svg_group,
};
pub use kernel::{KernelConfig, KernelOutput, PerceptionBundle, trace_with_kernel};
pub use object_group::{ObjectMask, group_svg_by_object_masks};
pub use region_map::{RegionKind, RegionMap, RegionSummary, TileStats, analyze_regions};

pub use cleanup::{
    HatchRestoreReport, HatchStroke, RefinerWindow, SvgPostConfig, SvgPostStats,
    clean_ink_white_gray_halos_rgba, inspect_svg_stats, is_gray_halo_color,
    optimize_svg_geometry_and_colors, rdp_simplify, restore_comic_hatching_rgba,
    select_jaggy_refiner_windows, select_jaggy_refiner_windows_unlocked,
    should_drop_gray_halo_path,
};
pub use cli_provider::{
    CliInvocationSpec, ClipenBrainConfig, ClipenBrainPrefs, ClipenBrainProvider,
    ClipenProviderStatus, DEFAULT_CLI_TIMEOUT_SECS, build_cli_command_args, build_cli_invocation,
    build_clipen_repair_prompt, build_clipen_single_shot_prompt, clipen_prefs_path,
    extract_clipen_dsl_from_response, find_executable_in_path, launch_cli_login,
    load_clipen_brain_prefs, pick_initial_brain_provider, probe_all_cli_providers,
    probe_cli_provider, run_clipen_brain_pipeline, save_clipen_brain_prefs,
};
pub use clipen_autofit::{
    autofit_clipen_colors, autofit_clipen_colors_rect, autofit_clipen_geometry,
    autofit_clipen_script, eval_clipen_with_autofit,
};
pub use clipen_blueprint::{
    BlueprintRegion, BlueprintShape, ClipenBlueprint, extract_clipen_blueprint,
};
pub use clipen_bridge::{
    CLIPEN_PIPE_GBNF, ClipenEvalResult, eval_clipen_dsl, find_clipen_binary,
    shift_clipen_at_coords, validate_clipen_gbnf,
};
pub use clipen_compiler::{ClipenCompileConfig, ClipenCompileOutput, compile_rgba_to_clipen};
pub use vlm_client::{
    CLIPEN_VLM_SYSTEM_PROMPT, CLIPEN_VLM_USER_PROMPT, ClipenPipelineOutput, ClipenVlmConfig,
    DEFAULT_CLIPEN_VLM_URL, isolate_primary_object_rgba, prepare_clipen_artboard_256,
    probe_vlm_endpoint, run_clipen_vlm_pipeline, strip_markdown_fences,
};
pub use font_curves::{
    CLOSEST_MIN_PIXEL_IOU, CURVE_MIN_PIXEL_IOU, FontStyleHint, LocalFontFace, MatchedCurveText,
    OcrMatchMode, discover_local_fonts, extract_source_text_mask, extract_text_outline_commands,
    extract_text_outline_with_tracking, inspect_font_face, match_and_outline_text,
    match_and_outline_text_with_mode, rasterize_outline_mask,
};
pub use paint::{format_hex, paint_and_weld_at, parse_hex, pick_color_at};
pub use text_curves::{
    CurveCmd, OcrOutputMode, OcrTextElement, TextCurvePath, append_text_curves_to_svg,
    append_text_elements_to_svg, nearest_svg_fill_hex, render_text_curves_group,
    render_text_elements_group, sample_ocr_box_colors,
};

/// Cleans upscale-introduced bright overshoots, dark fringes, and `A <-> B` edge
/// bleeds before tracing or OCR without hardcoded color lists.
///
/// When `orig` (the pre-AI source RGBA buffer) is provided, only novel artifact
/// colors absent from the local source patch are snapped back. Without `orig`,
/// a conservative structural edge/blob pass is used instead.
pub fn dehalo_before_trace(
    ai_rgba: &mut [u8],
    width: u32,
    height: u32,
    orig: Option<(&[u8], u32, u32)>,
) -> usize {
    let (w, h) = (width as usize, height as usize);
    let dh = match orig {
        Some((orig_rgba, ow, oh)) => {
            cleanup::dehalo_against_original(ai_rgba, w, h, orig_rgba, ow as usize, oh as usize)
        }
        None => cleanup::dehalo_structural(ai_rgba, w, h),
    };
    dh + cleanup::guard_neutral_ink_white_aa(ai_rgba, w, h)
}

use trace::{Method, Mode, Palette, Raster, TraceError, TraceParams, trace_within};

/// Cap anchor points so huge noisy photos fail cleanly instead of freezing the UI,
/// while leaving ample headroom for 2× AI-upscaled detailed illustrations.
const MAX_ANCHORS: usize = 500_000;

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
    SablonGrunge,
}

impl Preset {
    pub const ALL: &'static [Preset] = &[
        Preset::Logo,
        Preset::Ilustrasi,
        Preset::Photo,
        Preset::Lineart,
        Preset::Stiker,
        Preset::SablonGrunge,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Preset::Logo => "Logo",
            Preset::Ilustrasi => "Ilustrasi",
            Preset::Photo => "Foto",
            Preset::Lineart => "Line art",
            Preset::Stiker => "Stiker",
            Preset::SablonGrunge => "Sablon / Grunge",
        }
    }

    pub fn settings(self) -> TraceSettings {
        match self {
            Preset::Logo => TraceSettings {
                mode: UiMode::Color,
                colors: 8,
                detail: 78,
                smoothing: 36,
                rapikan: 50,
                threshold: 55,
                remove_bg: true,
                tol: 38,
                gradients: false,
                centerline: false,
                color_merge: ColorMerge::Maksimal,
            },
            Preset::Ilustrasi => TraceSettings {
                mode: UiMode::Color,
                colors: 14,
                detail: 72,
                smoothing: 48,
                rapikan: 25,
                threshold: 55,
                remove_bg: false,
                tol: 34,
                gradients: true,
                centerline: false,
                color_merge: ColorMerge::Sedang,
            },
            Preset::Photo => TraceSettings {
                mode: UiMode::Color,
                colors: 28,
                detail: 76,
                smoothing: 44,
                rapikan: 0,
                threshold: 55,
                remove_bg: false,
                tol: 34,
                gradients: true,
                centerline: false,
                color_merge: ColorMerge::Ringan,
            },
            Preset::Lineart => TraceSettings {
                mode: UiMode::Bw,
                colors: 2,
                detail: 84,
                smoothing: 22,
                rapikan: 25,
                threshold: 55,
                remove_bg: true,
                tol: 40,
                gradients: false,
                centerline: false,
                color_merge: ColorMerge::Sedang,
            },
            Preset::Stiker => TraceSettings {
                mode: UiMode::Color,
                colors: 10,
                detail: 74,
                smoothing: 58,
                rapikan: 50,
                threshold: 55,
                remove_bg: true,
                tol: 38,
                gradients: true,
                centerline: false,
                color_merge: ColorMerge::Maksimal,
            },
            Preset::SablonGrunge => TraceSettings {
                mode: UiMode::Color,
                colors: 6,
                detail: 70,
                smoothing: 52,
                rapikan: 50,
                threshold: 55,
                remove_bg: true,
                tol: 40,
                gradients: false,
                centerline: false,
                color_merge: ColorMerge::Maksimal,
            },
        }
    }

    /// Returns the recommended advanced pipeline options matching this preset.
    pub fn options(self) -> TraceOptions {
        match self {
            Preset::Lineart => TraceOptions {
                hierarchy: HierarchyMode::Stacked,
                curve_mode: CurveMode::Lineart,
                clustering: ClusteringMode::ColorCluster,
                watershed_detail: 50,
                filter_speckle: 8,
                simplify: 1.2,
                optimize: 2,
                palette: None,
            },
            Preset::Logo => TraceOptions {
                hierarchy: HierarchyMode::Stacked,
                curve_mode: CurveMode::Spline,
                clustering: ClusteringMode::ColorCluster,
                watershed_detail: 40,
                filter_speckle: 12,
                simplify: 1.4,
                optimize: 2,
                palette: None,
            },
            Preset::Ilustrasi => TraceOptions {
                hierarchy: HierarchyMode::Cutout,
                curve_mode: CurveMode::Spline,
                clustering: ClusteringMode::Watershed,
                watershed_detail: 60,
                filter_speckle: 14,
                simplify: 2.2,
                optimize: 2,
                palette: None,
            },
            Preset::SablonGrunge => TraceOptions {
                hierarchy: HierarchyMode::Stacked,
                curve_mode: CurveMode::Polygon,
                clustering: ClusteringMode::ColorCluster,
                watershed_detail: 35,
                filter_speckle: 28,
                simplify: 1.9,
                optimize: 2,
                palette: None,
            },
            Preset::Photo | Preset::Stiker => TraceOptions::default(),
        }
    }
}

/// Layer stacking strategy (`stacked` is default; `cutout` is for vinyl/plotter cutting).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HierarchyMode {
    #[default]
    Stacked,
    Cutout,
}

/// Curve fitting style aligned across presets (`spline`, `polygon`, `lineart`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CurveMode {
    #[default]
    Spline,
    Polygon,
    Lineart,
}

/// Region segmentation strategy (`color-cluster` or `watershed`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ClusteringMode {
    #[default]
    ColorCluster,
    Watershed,
}

/// Extended tracing options mapped cleanly onto `core/trace::TraceParams`.
#[derive(Debug, Clone, PartialEq)]
pub struct TraceOptions {
    pub hierarchy: HierarchyMode,
    pub curve_mode: CurveMode,
    pub clustering: ClusteringMode,
    pub watershed_detail: u8,
    pub filter_speckle: u32,
    pub simplify: f32,
    pub optimize: u8,
    pub palette: Option<Vec<[u8; 3]>>,
}

impl Default for TraceOptions {
    fn default() -> Self {
        Self {
            hierarchy: HierarchyMode::Stacked,
            curve_mode: CurveMode::Spline,
            clustering: ClusteringMode::ColorCluster,
            watershed_detail: 50,
            filter_speckle: 12,
            simplify: 1.4,
            optimize: 2,
            palette: None,
        }
    }
}

/// Controls how aggressively similar minority shades inside each ink-bounded
/// region are unified into the region's dominant swatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorMerge {
    /// Conservative: keeps subtle cel-shading shadows intact.
    Ringan,
    /// Balanced default: eliminates cheek/nose seams while keeping clear shadows.
    #[default]
    Sedang,
    /// Flat poster/sticker style: absorbs wider same-hue shadow bands (up to ~42%).
    Maksimal,
}

impl ColorMerge {
    pub const ALL: &'static [ColorMerge] = &[
        ColorMerge::Ringan,
        ColorMerge::Sedang,
        ColorMerge::Maksimal,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ColorMerge::Ringan => "Ringan",
            ColorMerge::Sedang => "Sedang",
            ColorMerge::Maksimal => "Maksimal",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TraceSettings {
    pub mode: UiMode,
    pub colors: u32,
    pub detail: u32,
    pub smoothing: u32,
    /// Contour cleanup and whole-shape recognition strength (`0..=100`).
    pub rapikan: u32,
    pub threshold: u32,
    pub remove_bg: bool,
    pub tol: u32,
    /// Detect smooth linear gradients instead of banded color strips.
    pub gradients: bool,
    /// Trace thin B&W line art as editable stroked centerlines.
    pub centerline: bool,
    /// Per-ink-region similar-color merging strength.
    pub color_merge: ColorMerge,
}

impl Default for TraceSettings {
    fn default() -> Self {
        Preset::Ilustrasi.settings()
    }
}

impl TraceSettings {
    pub fn clamped(mut self) -> Self {
        self.colors = self.colors.clamp(2, 64);
        self.detail = self.detail.clamp(10, 100);
        self.smoothing = self.smoothing.clamp(0, 100);
        self.rapikan = self.rapikan.clamp(0, 100);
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

/// Computes target working dimensions for tracing.
pub fn target_dimensions(nw: u32, nh: u32, detail: u32) -> (u32, u32) {
    if nw == 0 || nh == 0 {
        return (0, 0);
    }
    let detail_f = detail.clamp(10, 100) as f64;
    let max_side = (600.0 + (detail_f / 100.0) * 1000.0).round();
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

/// Maps UI settings to `trace::TraceParams` using default stacked options.
pub fn to_trace_params(settings: TraceSettings, try_logo_mode: bool) -> TraceParams {
    to_trace_params_with_options(settings, try_logo_mode, &TraceOptions::default())
}

/// Maps UI settings + explicit [`TraceOptions`] (`stacked`/`cutout`, `spline`/`polygon`/`lineart`,
/// `color-cluster`/`watershed`, `filter_speckle`, `simplify`, `optimize`, fixed `palette`)
/// onto `core/trace::TraceParams`.
pub fn to_trace_params_with_options(
    settings: TraceSettings,
    try_logo_mode: bool,
    opts: &TraceOptions,
) -> TraceParams {
    let s = settings.clamped();
    let detail = s.detail as f64;
    let smoothing = s.smoothing as f64;
    let simplify = opts.simplify.clamp(0.5, 4.0) as f64;

    // B&W / line art needs tighter path fidelity, lower noise cutoff, and sharper corners
    // so fine details (pine needles, holly tips, tiny floral cutouts) don't merge or vanish.
    let (mut paths, mut corners, base_noise) = if s.mode == UiMode::Bw || opts.curve_mode == CurveMode::Lineart {
        let p = (58.0 + detail * 0.34 - smoothing * 0.14 - (simplify - 1.2) * 8.0).clamp(35.0, 94.0);
        let c = (92.0 - smoothing * 0.45).clamp(35.0, 96.0);
        let n = (8.0 - (detail - 10.0) * 0.08).round().clamp(1.0, 10.0) as u32;
        (p, c, n)
    } else {
        let p = (34.0 + detail * 0.50 - smoothing * 0.14 - (simplify - 1.4) * 10.0).clamp(15.0, 92.0);
        let c = (88.0 - smoothing * 0.52).clamp(25.0, 92.0);
        let n = (22.0 - (detail - 10.0) * 0.20).round().clamp(2.0, 26.0) as u32;
        (p, c, n)
    };
    if opts.curve_mode == CurveMode::Polygon {
        corners = corners.max(82.0);
        paths = paths.min(72.0);
    }
    let noise = opts.filter_speckle.max(base_noise);
    let threshold = ((s.threshold as f64 / 100.0) * 255.0).round().clamp(1.0, 254.0) as u8;

    let mode = match s.mode {
        UiMode::Color if try_logo_mode => Mode::Logo,
        UiMode::Color => Mode::Color,
        UiMode::Gray => Mode::Grayscale,
        UiMode::Bw => Mode::BlackAndWhite,
    };

    // For B&W and Logo modes, `ignore_white: true` with `ignore_background: false` drops
    // both outer white AND inner white cutouts (letters, stars) as true transparent holes.
    let drop_white = s.remove_bg && (s.mode == UiMode::Bw || try_logo_mode);
    let use_strokes = s.centerline && s.mode == UiMode::Bw;
    let color_detail = match opts.clustering {
        ClusteringMode::Watershed => (opts.watershed_detail as f64 * 0.7 + detail * 0.3).clamp(20.0, 95.0),
        ClusteringMode::ColorCluster => (detail * 0.9 + 10.0).clamp(20.0, 95.0),
    };

    let (palette, colors, swatches) = if let Some(ref fixed) = opts.palette {
        if fixed.len() >= 2 && s.mode == UiMode::Color {
            (Palette::DocumentLibrary, fixed.len().min(64) as u32, fixed.clone())
        } else if s.mode == UiMode::Color && s.colors >= 49 {
            (Palette::FullTone, s.colors, Vec::new())
        } else {
            (Palette::Limited, s.colors, Vec::new())
        }
    } else if s.mode == UiMode::Color && s.colors >= 49 {
        (Palette::FullTone, s.colors, Vec::new())
    } else {
        (Palette::Limited, s.colors, Vec::new())
    };

    let method = match opts.hierarchy {
        HierarchyMode::Stacked if s.mode == UiMode::Color && !try_logo_mode => Method::Overlapping,
        HierarchyMode::Cutout => Method::Abutting,
        _ => Method::Abutting,
    };

    TraceParams {
        mode,
        threshold,
        palette,
        colors,
        swatches,
        color_detail,
        paths,
        corners,
        noise,
        method,
        ignore_white: drop_white,
        ignore_background: false,
        snap_curves_to_lines: opts.curve_mode == CurveMode::Polygon
            || try_logo_mode
            || (s.mode == UiMode::Bw && s.smoothing < 45)
            || (s.mode == UiMode::Color && s.smoothing >= 20),
        shapes: !use_strokes && opts.optimize >= 1,
        smart_shapes: !use_strokes && opts.optimize >= 1 && s.rapikan >= 20,
        auto_grouping: true,
        gradients: s.gradients && s.mode != UiMode::Bw && !try_logo_mode,
        fills: true,
        strokes: use_strokes,
        stroke_width: if use_strokes { 14.0 } else { 10.0 },
        variable_width: false,
        rapikan: s.rapikan as f64,
        ..TraceParams::default()
    }
}

/// Traces RGBA8 pixels into pure SVG + metadata using default stacked options.
pub fn trace_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    settings: TraceSettings,
) -> Result<TraceOutput, String> {
    trace_rgba_inner(rgba, width, height, settings, &TraceOptions::default(), false)
}

/// Traces RGBA8 pixels using explicit [`TraceOptions`] (stacked/cutout, spline/polygon/lineart,
/// watershed/color-cluster, filter_speckle, simplify, optimize, and optional fixed OKLab palette).
pub fn trace_rgba_with_options(
    rgba: &[u8],
    width: u32,
    height: u32,
    settings: TraceSettings,
    opts: &TraceOptions,
) -> Result<TraceOutput, String> {
    trace_rgba_inner(rgba, width, height, settings, opts, false)
}

fn trace_rgba_inner(
    rgba: &[u8],
    width: u32,
    height: u32,
    settings: TraceSettings,
    opts: &TraceOptions,
    skip_dark_wall_merge: bool,
) -> Result<TraceOutput, String> {
    if width == 0 || height == 0 || width > 4096 || height > 4096 {
        return Err("Ukuran gambar terlalu besar untuk diproses.".to_string());
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| "Dimensi gambar tidak valid.".to_string())?;
    if rgba.len() != expected {
        return Err("Data piksel tidak lengkap.".to_string());
    }

    let s = settings.clamped();
    let mut data = rgba.to_vec();
    let (has_opaque, mut transparent) = bg::alpha_summary(&data);
    if !has_opaque {
        return Err("Gambar seluruhnya transparan sehingga tidak ada bentuk yang bisa dijiplak.".to_string());
    }

    // Snap near-white/near-black JPEG & AI-denoiser residue on logo/B&W artwork so
    // backgrounds don't turn into off-white `#fdfefe` layers or extra dark palette bins.
    if s.mode == UiMode::Bw || (s.mode == UiMode::Color && s.colors <= 8 && !s.gradients) {
        bg::snap_extremes(&mut data);
    }

    // Pure B&W artwork (line art / silhouettes with anti-aliased gray edges) traced in
    // Color mode creates dozens of ugly gray blotches. Auto-switch to clean B&W so output
    // stays crisp, minimal, and hand-traced (while keeping grayscale photos untouched).
    let near_white_border = bg::border_is_near_white(&data, width, height);
    let is_pure_bw = bg::looks_pure_bw(&data, width, height);
    if is_pure_bw && s.mode == UiMode::Color && s.colors > 8 {
        bg::snap_extremes(&mut data);
    }
    let auto_bw = s.mode == UiMode::Color && is_pure_bw;
    let auto_bw_threshold = || {
        let otsu = bg::otsu_threshold(&data);
        // On crisp black-on-white art, cap at 48% so AA gray gaps stay open instead of
        // merging under a white-skewed Otsu split; faded scans keep full Otsu range.
        if near_white_border {
            otsu.min(48)
        } else {
            otsu
        }
    };
    let eff = if auto_bw {
        TraceSettings {
            mode: UiMode::Bw,
            threshold: auto_bw_threshold(),
            remove_bg: s.remove_bg && near_white_border,
            ..s
        }
    } else if s.mode == UiMode::Bw && is_pure_bw && s.threshold == 55 {
        TraceSettings {
            threshold: auto_bw_threshold(),
            ..s
        }
    } else {
        s
    };

    // Try crisp Flat Logo pipeline first on low-color non-gradient art BEFORE edge flood-fill,
    // so anti-aliased edge pixels remain intact for sub-pixel curve fitting.
    let try_logo = eff.mode == UiMode::Color
        && !eff.gradients
        && eff.colors <= 8
        && (!eff.remove_bg || near_white_border);

    let bg_removed_by_logo = eff.remove_bg && try_logo && near_white_border;
    // On white-border color artwork (illustrations/stickers), let `core/trace` drop only the
    // outer white background via `ignore_white + ignore_background` so AA edges stay intact
    // and interior white fills (gloves, eyes, badges) remain solid white.
    let bg_removed_by_trace =
        eff.remove_bg && eff.mode == UiMode::Color && !try_logo && near_white_border;
    if eff.remove_bg && eff.mode != UiMode::Bw && !bg_removed_by_logo && !bg_removed_by_trace {
        if bg::remove_edge_background(&mut data, width, height, eff.tol) {
            transparent = true;
        }
        let (still_opaque, _) = bg::alpha_summary(&data);
        if !still_opaque {
            return Err("Semua piksel terhapus sebagai latar. Turunkan nilai toleransi latar.".to_string());
        }
    }

    if eff.mode == UiMode::Color && eff.colors <= 24 && eff.rapikan >= 15 {
        cleanup::guard_ink_white_seams_only(&mut data, width as usize, height as usize);
    }

    let raster = Raster::new(width, height, data).map_err(format_trace_error)?;
    let mut params = to_trace_params_with_options(eff, try_logo, opts);
    // On high-resolution (2x/4x upscaled, >= 2000px) color art, loosen curve fitting gently so
    // shared Bézier edges stay silky smooth with minimal anchor points instead of chasing sub-pixel steps.
    if width.max(height) >= 2000 && eff.mode == UiMode::Color && opts.optimize >= 1 && eff.rapikan >= 25 {
        params.paths = (params.paths - 12.0).max(28.0);
    }
    if bg_removed_by_trace {
        params.ignore_white = true;
        params.ignore_background = true;
    }
    let cleaned_raster = clean_for_trace(&raster, &mut params, eff.color_merge, skip_dark_wall_merge);
    let active_raster = cleaned_raster.as_ref().unwrap_or(&raster);
    let result = match trace_within(active_raster, &params, MAX_ANCHORS) {
        Ok(res) => {
            if bg_removed_by_logo || bg_removed_by_trace {
                transparent = true;
            }
            res
        }
        Err(TraceError::NotFlat { .. }) if try_logo => {
            // Fall back to Color mode with outer white background removal if near-white border.
            let mut fallback = to_trace_params_with_options(eff, false, opts);
            if bg_removed_by_logo {
                fallback.ignore_white = true;
                fallback.ignore_background = true;
                transparent = true;
            }
            let cleaned_fb = clean_for_trace(&raster, &mut fallback, eff.color_merge, skip_dark_wall_merge);
            let fb_raster = cleaned_fb.as_ref().unwrap_or(&raster);
            trace_within(fb_raster, &fallback, MAX_ANCHORS).map_err(format_trace_error)?
        }
        Err(err) => return Err(format_trace_error(err)),
    };

    if result.paths.is_empty() {
        return Err("Tidak ada bentuk yang bisa dijiplak. Coba naikkan detail atau ubah ambang.".to_string());
    }

    let seams = trace::seam_fills(&result.paths, &params, (width, height));
    let mut out = svg::serialize_with_seams(
        &result,
        seams.as_ref(),
        width,
        height,
        transparent || (eff.mode == UiMode::Bw && eff.remove_bg),
    );
    // For Stacked/Overlapping traces, run SVG geometry straightening, thorn shaving, and
    // color consolidation. For Abutting shared-seam traces, `core/trace` already fitted
    // shared boundary segments jointly (paired with `SeamFills` under-strokes), so avoid
    // per-path independent curve rewriting that could reopen hairline gaps.
    if seams.is_none() && eff.rapikan >= 15 && eff.mode != UiMode::Gray {
        let scale = (width.max(height) as f64 / 1200.0).clamp(0.75, 2.5);
        let post_cfg = cleanup::SvgPostConfig {
            corner_angle_deg: 36.0,
            line_fit_tolerance: 0.75 * scale,
            min_line_len: 4.0 * scale,
            merge_color_delta_e: 0.025,
            min_path_area: 4.0 * scale * scale,
            simplify_tol_px: 0.9 * scale,
        };
        let (opt_svg, post_stats) = cleanup::optimize_svg_geometry_and_colors(&out.svg, &post_cfg);
        out.svg = opt_svg;
        out.paths = out.paths.saturating_sub(post_stats.dropped_micro_paths);
        out.bytes = out.svg.len();
    }
    Ok(out)
}

/// Traces a pre-separated pair of RGBA8 layers (`flat_rgba` from `InkFlat`'s color head +
/// `ink_rgba` from the boosted ink head) into a single clean 2-layer SVG:
/// - `<g id="Warna">`: borderless fills with smoother curves and optional `<linearGradient>` shading
///   (prevents soft coin/shadow ramps from cracking into jagged flat islands).
/// - `<g id="Tinta">`: pure black ink outlines, cross-hatching, and small text traced with
///   `snap_curves_to_lines` active for crisp straight strokes.
pub fn trace_separated_layers(
    flat_rgba: &[u8],
    ink_rgba: &[u8],
    width: u32,
    height: u32,
    settings: TraceSettings,
    ink_threshold: u8,
) -> Result<TraceOutput, String> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| "Dimensi gambar tidak valid.".to_string())?;
    if flat_rgba.len() != expected || ink_rgba.len() != expected {
        return Err("Data layer Warna/Tinta tidak lengkap.".to_string());
    }

    let s = settings.clamped();
    let flat_settings = TraceSettings {
        mode: UiMode::Color,
        colors: if s.colors >= 14 {
            s.colors.saturating_add(2).min(32)
        } else {
            s.colors
        },
        smoothing: s.smoothing.saturating_add(14).min(82),
        detail: s.detail.min(90),
        centerline: false,
        ..s
    };
    let ink_settings = TraceSettings {
        mode: UiMode::Bw,
        threshold: ink_threshold.clamp(20, 80) as u32,
        detail: s.detail.max(88),
        smoothing: s.smoothing.clamp(12, 28), // keeps snap_curves_to_lines active for sharp text/stars
        remove_bg: true,
        gradients: false,
        centerline: false,
        ..s
    };

    let (w, h) = (width as usize, height as usize);
    let mut ink_clean = ink_rgba.to_vec();
    cleanup::close_small_ink_breaks_rgba(&mut ink_clean, w, h);

    let mut flat_clean = flat_rgba.to_vec();
    cleanup::consolidate_region_palettes(
        &mut flat_clean,
        &ink_clean,
        w,
        h,
        flat_settings.colors,
        s.color_merge,
    );
    cleanup::absorb_stray_islands_in_ink_regions(
        &mut flat_clean,
        &ink_clean,
        w,
        h,
        flat_settings.colors,
    );
    cleanup::absorb_stray_islands_in_ink_regions(
        &mut flat_clean,
        &ink_clean,
        w,
        h,
        flat_settings.colors,
    );
    cleanup::smooth_region_labels_inside_walls(
        &mut flat_clean,
        &ink_clean,
        w,
        h,
        flat_settings.colors,
    );

    let flat_out = trace_rgba_inner(&flat_clean, width, height, flat_settings, &TraceOptions::default(), true)?;
    let ink_out = trace_rgba(&ink_clean, width, height, ink_settings)?;
    Ok(combine_separated_svg(flat_out, ink_out, width, height))
}

/// Re-traces edited layer buffers directly without re-running automatic region merging,
/// preserving exact manual color-picker / paint-bucket welds performed by the user.
pub fn trace_raw_layers(
    flat_rgba: &[u8],
    ink_rgba: Option<&[u8]>,
    width: u32,
    height: u32,
    settings: TraceSettings,
    ink_threshold: u8,
) -> Result<TraceOutput, String> {
    let s = settings.clamped();
    let Some(ink) = ink_rgba else {
        return trace_rgba_inner(flat_rgba, width, height, s, &TraceOptions::default(), true);
    };
    let flat_settings = TraceSettings {
        mode: UiMode::Color,
        colors: if s.colors >= 14 {
            s.colors.saturating_add(2).min(32)
        } else {
            s.colors
        },
        smoothing: s.smoothing.saturating_add(14).min(82),
        detail: s.detail.min(90),
        centerline: false,
        ..s
    };
    let ink_settings = TraceSettings {
        mode: UiMode::Bw,
        threshold: ink_threshold.clamp(20, 80) as u32,
        detail: s.detail.max(88),
        smoothing: s.smoothing.clamp(12, 28),
        remove_bg: true,
        gradients: false,
        centerline: false,
        ..s
    };
    let flat_out = trace_rgba_inner(flat_rgba, width, height, flat_settings, &TraceOptions::default(), true)?;
    let ink_out = trace_rgba(ink, width, height, ink_settings)?;
    Ok(combine_separated_svg(flat_out, ink_out, width, height))
}

fn combine_separated_svg(
    flat_out: TraceOutput,
    ink_out: TraceOutput,
    width: u32,
    height: u32,
) -> TraceOutput {
    let (flat_defs, flat_body) = split_svg_defs_and_body(&flat_out.svg);
    let (_ink_defs, ink_body) = split_svg_defs_and_body(&ink_out.svg);

    let mut combined = String::with_capacity(flat_defs.len() + flat_body.len() + ink_body.len() + 256);
    use std::fmt::Write as _;
    let _ = write!(
        combined,
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">"#
    );
    if !flat_defs.is_empty() {
        let _ = write!(combined, "<defs>{flat_defs}</defs>");
    }
    let _ = write!(combined, r#"<g id="Warna">{flat_body}</g><g id="Tinta">{ink_body}</g></svg>"#);

    let mut palette = flat_out.palette;
    palette.push(PaletteSwatch {
        hex: "#000000".to_string(),
        pct: 0.0,
    });
    let bytes = combined.len();
    TraceOutput {
        svg: combined,
        width,
        height,
        colors: flat_out.colors.saturating_add(1),
        paths: flat_out.paths + ink_out.paths,
        shapes: flat_out.shapes + ink_out.shapes,
        bytes,
        transparent: flat_out.transparent,
        palette,
    }
}

fn split_svg_defs_and_body(svg: &str) -> (String, String) {
    let Some(open_end) = svg.find('>') else {
        return (String::new(), svg.to_string());
    };
    let Some(close_start) = svg.rfind("</svg>") else {
        return (String::new(), svg[open_end + 1..].to_string());
    };
    let inner = &svg[open_end + 1..close_start];
    if let Some(d_start) = inner.find("<defs>") {
        if let Some(d_rel_end) = inner[d_start + 6..].find("</defs>") {
            let d_end = d_start + 6 + d_rel_end;
            let defs = inner[d_start + 6..d_end].to_string();
            let body = format!("{}{}", &inner[..d_start], &inner[d_end + 7..]);
            return (defs, body);
        }
    }
    (String::new(), inner.to_string())
}

/// Runs dirty-ink charcoal absorption, twin-swatch merging, and two passes of
/// original-pixel-guided AA sliver & false-hue cleanup for limited-color tracing.
/// When swatches are merged, locks the surviving clean palette into `params` via
/// `Palette::DocumentLibrary` so `trace_within` cannot regenerate discarded transition colors.
fn clean_for_trace(
    raster: &Raster,
    params: &mut TraceParams,
    color_merge: ColorMerge,
    skip_dark_wall_merge: bool,
) -> Option<Raster> {
    if params.mode != Mode::Color || params.palette != Palette::Limited || params.colors < 3 {
        return None;
    }
    let (w, h) = (raster.width as usize, raster.height as usize);
    let mut q = trace::quantize(raster, params);
    let initial_labels = q.labels.clone();
    let merged = cleanup::merge_dirty_ink_and_twin_swatches(&mut q)
        + cleanup::merge_split_dark_ink_outlines(&mut q, w, h);
    let reg_merged = if skip_dark_wall_merge {
        0
    } else {
        cleanup::consolidate_quantized_by_dark_walls(&mut q, w, h, color_merge)
    };
    let base_noise = params.noise as usize;
    let res_noise_scale = ((w * h) as f64 / (900.0 * 900.0)).clamp(1.0, 10.5);
    let denoise_px = (params.noise as f64 * res_noise_scale).round() as usize;
    let a1 = cleanup::absorb_slivers_and_false_hues(&mut q, &raster.rgba, w, h);
    let c1 = cleanup::absorb_enclosed_counter_false_hues(&mut q, &raster.rgba, w, h);
    cleanup::denoise_contrast_aware(&mut q, &raster.rgba, w, h, base_noise, denoise_px);
    let a2 = cleanup::absorb_slivers_and_false_hues(&mut q, &raster.rgba, w, h);
    let c2 = cleanup::absorb_enclosed_counter_false_hues(&mut q, &raster.rgba, w, h);
    cleanup::denoise_contrast_aware(&mut q, &raster.rgba, w, h, base_noise, denoise_px);
    let mut tiny_merged = if color_merge != ColorMerge::Ringan {
        cleanup::merge_tiny_fringe_swatches(&mut q, &raster.rgba, w, h)
    } else {
        0
    };
    if tiny_merged > 0 {
        tiny_merged += cleanup::merge_split_dark_ink_outlines(&mut q, w, h);
    }
    let s1 = cleanup::snap_washed_distorted_regions(&mut q, &raster.rgba, w, h);
    cleanup::denoise_contrast_aware(&mut q, &raster.rgba, w, h, base_noise, denoise_px);
    let gaps_closed = if params.rapikan >= 20.0 {
        cleanup::close_ink_outline_breaks(&mut q, w, h)
    } else {
        0
    };
    let s2 = cleanup::snap_washed_distorted_regions(&mut q, &raster.rgba, w, h);
    let thin_slivers = if params.rapikan >= 20.0 {
        cleanup::absorb_thin_enclosed_slivers(&mut q, w, h)
    } else {
        0
    };
    cleanup::denoise_contrast_aware(&mut q, &raster.rgba, w, h, base_noise, denoise_px);
    let despiked = if params.rapikan >= 20.0 {
        cleanup::despike_labels_topology_safe(&mut q.labels, w, h, 3)
    } else if params.rapikan >= 15.0 || color_merge != ColorMerge::Ringan {
        cleanup::despike_labels_topology_safe(&mut q.labels, w, h, 2)
    } else {
        0
    };

    let flat_interiors = !params.gradients;
    if flat_interiors {
        cleanup::recenter_palette_to_rich_interiors(&mut q, &raster.rgba, w, h);
    }

    if merged + tiny_merged > 0 {
        let swatches = cleanup::surviving_swatches(&q);
        if swatches.len() >= 2 {
            params.palette = Palette::DocumentLibrary;
            params.colors = swatches.len() as u32;
            params.swatches = swatches;
        }
    }

    if !flat_interiors
        && merged + tiny_merged + reg_merged + a1 + a2 + c1 + c2 + gaps_closed + s1 + s2 + thin_slivers + despiked
            == 0
    {
        return None;
    }
    let cleaned_rgba =
        cleanup::apply_cleaned_labels(&raster.rgba, &initial_labels, &q, w, h, flat_interiors);
    Raster::new(raster.width, raster.height, cleaned_rgba).ok()
}

fn format_trace_error(err: TraceError) -> String {
    match err {
        TraceError::Decode(_) => "Data gambar tidak valid.".to_string(),
        TraceError::Empty => "Gambar kosong.".to_string(),
        TraceError::TooLarge { .. } => "Ukuran gambar terlalu besar untuk diproses.".to_string(),
        TraceError::NotFlat { .. } => "Gambar memiliki gradasi; gunakan mode Warna.".to_string(),
        TraceError::BadPalette(c) => format!("Warna palet tidak valid: {c}"),
        TraceError::TooComplex { .. } => {
            "Hasil vektor terlalu kompleks. Turunkan detail atau jumlah warna.".to_string()
        }
        TraceError::Cancelled => "Proses penjiplakan dibatalkan.".to_string(),
    }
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

    fn circle_sample(w: u32, h: u32) -> Vec<u8> {
        let (cx, cy, r2) = (w as f32 / 2.0, h as f32 / 2.0, (w.min(h) as f32 * 0.3) .powi(2));
        let mut buf = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                if dx * dx + dy * dy <= r2 {
                    buf.extend_from_slice(&[23, 24, 18, 255]);
                } else {
                    buf.extend_from_slice(&[255, 255, 255, 255]);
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
            assert!(!out.palette.is_empty());
        }
    }

    #[test]
    fn recognizes_clean_circle_shape() {
        let rgba = circle_sample(120, 120);
        let out = trace_rgba(&rgba, 120, 120, Preset::Logo.settings()).unwrap();
        assert!(out.svg.contains("<circle") || out.svg.contains("<ellipse") || out.svg.contains("<path"));
        assert!(out.transparent);
        assert!(out.colors >= 1);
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
        assert!(w <= 1400 && h < w);
        let (w2, h2) = target_dimensions(100, 50, 68);
        assert_eq!(w2, 420);
        assert_eq!(h2, 210);
        let (w3, _) = target_dimensions(4000, 2000, 100);
        assert_eq!(w3, 1600);
    }

    #[test]
    fn centerline_mode_traces_thin_lines_as_strokes() {
        let (w, h) = (128u32, 128u32);
        let mut rgba = vec![255u8; (w * h * 4) as usize];
        // Draw a 4px wide diagonal stroke across white canvas.
        for y in 20..108 {
            for dx in 0..4u32 {
                let x = (y + dx).min(w - 1);
                let i = ((y * w + x) * 4) as usize;
                rgba[i] = 0;
                rgba[i + 1] = 0;
                rgba[i + 2] = 0;
            }
        }
        let s = TraceSettings {
            centerline: true,
            ..Preset::Lineart.settings()
        };
        let out = trace_rgba(&rgba, w, h, s).unwrap();
        assert!(out.svg.contains("stroke="), "expected centerline stroke path: {}", out.svg);
    }

    #[test]
    fn gradient_mode_emits_linear_gradient_instead_of_bands() {
        let (w, h) = (160u32, 160u32);
        let mut rgba = vec![255u8; (w * h * 4) as usize];
        for y in 20..140 {
            for x in 20..140 {
                let t = (x - 20) as f32 / 119.0;
                let i = ((y * w + x) * 4) as usize;
                rgba[i] = (30.0 + 210.0 * t).round() as u8;
                rgba[i + 1] = (90.0 + 90.0 * (1.0 - t)).round() as u8;
                rgba[i + 2] = (230.0 - 180.0 * t).round() as u8;
            }
        }
        let s = TraceSettings {
            gradients: true,
            colors: 8,
            remove_bg: true,
            ..Preset::Logo.settings()
        };
        let out = trace_rgba(&rgba, w, h, s).unwrap();
        assert!(
            out.svg.contains("<linearGradient"),
            "expected <linearGradient> when gradients=true: {}",
            &out.svg[..out.svg.len().min(300)]
        );
    }

    #[test]
    fn all_modes_produce_valid_svg() {
        let rgba = rect_sample(80, 80);
        for mode in [UiMode::Color, UiMode::Gray, UiMode::Bw] {
            let s = TraceSettings { mode, remove_bg: false, ..Preset::Ilustrasi.settings() };
            let out = trace_rgba(&rgba, 80, 80, s).unwrap();
            assert!(out.svg.starts_with("<svg"));
            assert!(out.svg.ends_with("</svg>"));
        }
    }

    #[test]
    fn bw_cutout_keeps_inner_holes_transparent() {
        // Black square with a white inner hole on a white background (anti-aliased edge).
        let (w, h) = (128u32, 128u32);
        let mut rgba = vec![255u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let in_outer = (20..108).contains(&x) && (20..108).contains(&y);
                let in_inner = (48..80).contains(&x) && (48..80).contains(&y);
                let v = if in_outer && !in_inner { 0u8 } else { 255u8 };
                let i = ((y * w + x) * 4) as usize;
                rgba[i] = v;
                rgba[i + 1] = v;
                rgba[i + 2] = v;
                rgba[i + 3] = 255;
            }
        }
        for preset in [Preset::Lineart, Preset::Logo] {
            let out = trace_rgba(&rgba, w, h, preset.settings()).unwrap();
            assert_eq!(out.colors, 1, "{preset:?} should have 1 color, got {}", out.colors);
            assert!(out.transparent, "{preset:?} should mark output transparent");
            assert!(!out.svg.contains("#ffffff"), "{preset:?} must not emit opaque white cutout");
        }
    }

    #[test]
    fn color_preset_auto_cleans_pure_bw_with_aa_grays() {
        // Pure B&W circle with a thick anti-aliased gray halo (simulates JPEG/AA edges).
        let (w, h) = (128u32, 128u32);
        let mut rgba = vec![255u8; (w * h * 4) as usize];
        let (cx, cy) = (64.0f32, 64.0f32);
        for y in 0..h {
            for x in 0..w {
                let d = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt();
                let v = if d < 36.0 {
                    0u8
                } else if d < 38.0 {
                    ((d - 36.0) / 2.0 * 255.0).round() as u8
                } else {
                    255u8
                };
                let i = ((y * w + x) * 4) as usize;
                rgba[i] = v;
                rgba[i + 1] = v;
                rgba[i + 2] = v;
                rgba[i + 3] = 255;
            }
        }
        let out = trace_rgba(&rgba, w, h, Preset::Ilustrasi.settings()).unwrap();
        assert!(out.colors <= 2, "expected clean B&W without gray blotches, got {} colors: {:?}", out.colors, out.palette);
        for swatch in &out.palette {
            assert!(
                swatch.hex == "#000000" || swatch.hex == "#ffffff",
                "unexpected gray color in B&W output: {}",
                swatch.hex
            );
        }

        // Continuous-tone grayscale ramp must NOT be treated as pure B&W.
        let mut ramp = vec![255u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let v = ((x * 255) / (w - 1)) as u8;
                let i = ((y * w + x) * 4) as usize;
                ramp[i] = v;
                ramp[i + 1] = v;
                ramp[i + 2] = v;
                ramp[i + 3] = 255;
            }
        }
        assert!(!bg::looks_pure_bw(&ramp, w, h));
    }

    #[test]
    fn bw_preserves_thin_aa_white_gaps() {
        // 5 vertical black bars separated by 2px light-gray AA white gaps (simulates pine needles).
        let (w, h) = (96u32, 64u32);
        let mut rgba = vec![255u8; (w * h * 4) as usize];
        for y in 12..52 {
            for b in 0..5u32 {
                let x0 = 20 + b * 6;
                for x in x0..x0 + 4 {
                    let i = ((y * w + x) * 4) as usize;
                    rgba[i] = 0;
                    rgba[i + 1] = 0;
                    rgba[i + 2] = 0;
                }
                // Narrow AA gray gap (luma 135) between bars: must stay white/open, not merge to black.
                if b < 4 {
                    for x in x0 + 4..x0 + 6 {
                        let i = ((y * w + x) * 4) as usize;
                        rgba[i] = 135;
                        rgba[i + 1] = 135;
                        rgba[i + 2] = 135;
                    }
                }
            }
        }
        for preset in [Preset::Ilustrasi, Preset::Lineart] {
            let out = trace_rgba(&rgba, w, h, preset.settings()).unwrap();
            assert!(
                out.shapes >= 5,
                "{preset:?} merged thin bars together: got {} shapes",
                out.shapes
            );
        }
    }

    #[test]
    fn snap_extremes_and_otsu_work_cleanly() {
        let mut rgba = vec![
            252, 250, 255, 255, // near-white -> #ffffff
            3, 5, 2, 255,       // near-black -> #000000
            120, 125, 130, 255, // midtone untouched
            250, 250, 250, 0,   // transparent untouched
        ];
        bg::snap_extremes(&mut rgba);
        assert_eq!(&rgba[0..4], &[255, 255, 255, 255]);
        assert_eq!(&rgba[4..8], &[0, 0, 0, 255]);
        assert_eq!(&rgba[8..12], &[120, 125, 130, 255]);
        assert_eq!(&rgba[12..16], &[250, 250, 250, 0]);

        // Crisp 0/255 bimodal image -> Otsu midpoint near 50%.
        let mut bw = Vec::with_capacity(200 * 4);
        for _ in 0..100 {
            bw.extend_from_slice(&[0, 0, 0, 255]);
        }
        for _ in 0..100 {
            bw.extend_from_slice(&[255, 255, 255, 255]);
        }
        let t_bw = bg::otsu_threshold(&bw);
        assert!((48..=52).contains(&t_bw), "expected ~50, got {t_bw}");

        // Faded dark-gray ink (90) on off-white paper (240) -> midpoint ~65%.
        let mut faded = Vec::with_capacity(200 * 4);
        for _ in 0..100 {
            faded.extend_from_slice(&[90, 90, 90, 255]);
        }
        for _ in 0..100 {
            faded.extend_from_slice(&[240, 240, 240, 255]);
        }
        let t_faded = bg::otsu_threshold(&faded);
        assert!((60..=68).contains(&t_faded), "expected ~65, got {t_faded}");
    }

    #[test]
    fn traces_sample_photo() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../ui/assets/ladang-poppies.jpg");
        let bytes = std::fs::read(path).expect("sample photo missing");
        let raw = trace::Raster::decode(&bytes).expect("decode sample photo");
        let s = Preset::Ilustrasi.settings();
        let (tw, th) = target_dimensions(raw.width, raw.height, s.detail);
        let scaled = trace::Raster::fitted(&raw, (tw as u64) * (th as u64));
        let t0 = std::time::Instant::now();
        let out = trace_rgba(&scaled.rgba, scaled.width, scaled.height, s).expect("trace sample photo");
        eprintln!(
            "ladang-poppies: {}x{} -> {} colors, {} shapes, {} paths, {} bytes, {:.0}ms",
            scaled.width,
            scaled.height,
            out.colors,
            out.shapes,
            out.paths,
            out.bytes,
            t0.elapsed().as_secs_f64() * 1000.0
        );
        assert!(out.svg.starts_with("<svg") && !out.svg.contains("<image"));
        assert!(out.shapes > 0 && out.colors >= 2);
    }

    #[test]
    fn trace_separated_layers_emits_two_groups_and_hoists_defs() {
        let (defs, body) = split_svg_defs_and_body(
            r#"<svg width="10" height="10"><defs><linearGradient id="g1"/></defs><path d="M0 0h10v10H0z"/></svg>"#,
        );
        assert_eq!(defs, r#"<linearGradient id="g1"/>"#);
        assert_eq!(body, r#"<path d="M0 0h10v10H0z"/>"#);

        let (w, h) = (64u32, 64u32);
        let mut flat = vec![255u8; (w * h * 4) as usize];
        let mut ink = vec![255u8; (w * h * 4) as usize];
        for y in 12..52 {
            for x in 12..52 {
                let p = ((y * w + x) * 4) as usize;
                flat[p] = 240;
                flat[p + 1] = 170;
                flat[p + 2] = 60;
                if y < 15 || y >= 49 || x < 15 || x >= 49 {
                    ink[p] = 0;
                    ink[p + 1] = 0;
                    ink[p + 2] = 0;
                }
            }
        }
        let s = TraceSettings {
            mode: UiMode::Color,
            colors: 8,
            detail: 85,
            smoothing: 20,
            remove_bg: false,
            gradients: false,
            ..TraceSettings::default()
        };
        let out = trace_separated_layers(&flat, &ink, w, h, s, 45).expect("2-layer trace");
        assert!(out.svg.contains(r#"<g id="Warna">"#));
        assert!(out.svg.contains(r#"<g id="Tinta">"#));
        assert!(out.shapes >= 2 && out.bytes == out.svg.len());
    }

    #[test]
    fn wobbly_circle_with_logo_preset_emits_circle_element() {
        let (w, h) = (320u32, 320u32);
        let (cx, cy, r, wobble) = (160.0f64, 160.0f64, 118.0f64, 1.3f64);
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let dx = x as f64 + 0.5 - cx;
                let dy = y as f64 + 0.5 - cy;
                let ang = dy.atan2(dx);
                let eff_r = r + wobble * (9.0 * ang).sin();
                let cov = (eff_r + 0.5 - dx.hypot(dy)).clamp(0.0, 1.0);
                let lerp = |a: f64, b: f64| (a * (1.0 - cov) + b * cov).round() as u8;
                rgba.extend_from_slice(&[
                    lerp(255.0, 250.0),
                    lerp(255.0, 212.0),
                    lerp(255.0, 48.0),
                    255,
                ]);
            }
        }

        let logo = Preset::Logo.settings();
        assert_eq!(logo.rapikan, 50);
        assert_eq!(Preset::Stiker.settings().rapikan, 50);
        assert_eq!(Preset::Photo.settings().rapikan, 0);
        assert_eq!(to_trace_params(logo, true).rapikan, 50.0);

        let out = trace_rgba(&rgba, w, h, logo).expect("logo trace");
        assert!(
            out.svg.contains("<circle"),
            "expected <circle> for wobbly circle with Preset::Logo (rapikan=50), got: {}",
            &out.svg[..out.svg.len().min(400)]
        );
    }
}
