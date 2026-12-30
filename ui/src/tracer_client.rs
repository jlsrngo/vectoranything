#[cfg(feature = "engine")]
pub use tracer::{
    ClipenBrainConfig, ClipenBrainPrefs, ClipenBrainProvider, ClipenPipelineOutput,
    ClipenProviderStatus, ClipenVlmConfig, ColorMerge, DEFAULT_CLIPEN_VLM_URL, FontStyleHint,
    LocalFontFace, MatchedCurveText, OcrMatchMode, OcrOutputMode, OcrTextElement, PaletteSwatch,
    Preset, TextCurvePath, TraceOutput, TraceSettings, UiMode, append_text_curves_to_svg,
    append_text_elements_to_svg, dehalo_before_trace, discover_local_fonts, find_clipen_binary,
    format_hex, launch_cli_login, load_clipen_brain_prefs, match_and_outline_text,
    match_and_outline_text_with_mode, nearest_svg_fill_hex, paint_and_weld_at, parse_hex,
    pick_color_at, pick_initial_brain_provider, probe_all_cli_providers, probe_cli_provider,
    probe_vlm_endpoint, run_clipen_brain_pipeline, run_clipen_vlm_pipeline, sample_ocr_box_colors,
    save_clipen_brain_prefs, target_dimensions,
};

#[cfg(not(feature = "engine"))]
pub use stub_types::{
    ClipenBrainConfig, ClipenBrainPrefs, ClipenBrainProvider, ClipenPipelineOutput,
    ClipenProviderStatus, ClipenVlmConfig, ColorMerge, DEFAULT_CLIPEN_VLM_URL, FontStyleHint,
    LocalFontFace, MatchedCurveText, OcrMatchMode, OcrOutputMode, OcrTextElement, PaletteSwatch,
    Preset, TextCurvePath, TraceOutput, TraceSettings, UiMode, append_text_curves_to_svg,
    append_text_elements_to_svg, dehalo_before_trace, discover_local_fonts, find_clipen_binary,
    format_hex, launch_cli_login, load_clipen_brain_prefs, match_and_outline_text,
    match_and_outline_text_with_mode, nearest_svg_fill_hex, paint_and_weld_at, parse_hex,
    pick_color_at, pick_initial_brain_provider, probe_all_cli_providers, probe_cli_provider,
    probe_vlm_endpoint, run_clipen_brain_pipeline, run_clipen_vlm_pipeline, sample_ocr_box_colors,
    save_clipen_brain_prefs, target_dimensions,
};

#[cfg(not(feature = "engine"))]
mod stub_types {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum UiMode {
        Color,
        Gray,
        Bw,
    }

    impl UiMode {
        pub fn label(self) -> &'static str {
            match self {
                UiMode::Color => "Warna",
                UiMode::Gray => "Abu-abu",
                UiMode::Bw => "Hitam putih",
            }
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub enum ColorMerge {
        Ringan,
        #[default]
        Sedang,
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
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct TraceSettings {
        pub mode: UiMode,
        pub colors: u32,
        pub detail: u32,
        pub smoothing: u32,
        pub rapikan: u32,
        pub threshold: u32,
        pub remove_bg: bool,
        pub tol: u32,
        pub gradients: bool,
        pub centerline: bool,
        pub color_merge: ColorMerge,
    }

    impl Default for TraceSettings {
        fn default() -> Self {
            Preset::Ilustrasi.settings()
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

    pub fn target_dimensions(nw: u32, nh: u32, _detail: u32) -> (u32, u32) {
        (nw.min(800), nh.min(800))
    }

    pub fn parse_hex(hex: &str) -> Option<[u8; 3]> {
        let h = hex.trim().trim_start_matches('#');
        if h.len() != 6 {
            return None;
        }
        Some([
            u8::from_str_radix(&h[0..2], 16).ok()?,
            u8::from_str_radix(&h[2..4], 16).ok()?,
            u8::from_str_radix(&h[4..6], 16).ok()?,
        ])
    }

    pub fn format_hex(rgb: [u8; 3]) -> String {
        format!("#{:02x}{:02x}{:02x}", rgb[0], rgb[1], rgb[2])
    }

    pub fn pick_color_at(
        _flat_rgba: &[u8],
        _ink_rgba: Option<&[u8]>,
        _width: u32,
        _height: u32,
        _x: u32,
        _y: u32,
    ) -> Option<[u8; 3]> {
        None
    }

    pub fn paint_and_weld_at(
        _flat_rgba: &mut [u8],
        _ink_rgba: Option<&[u8]>,
        _width: u32,
        _height: u32,
        _x: u32,
        _y: u32,
        _target_rgb: [u8; 3],
        _tolerance: f32,
    ) -> usize {
        0
    }

    pub fn dehalo_before_trace(
        _ai_rgba: &mut [u8],
        _width: u32,
        _height: u32,
        _orig: Option<(&[u8], u32, u32)>,
    ) -> usize {
        0
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub enum OcrOutputMode {
        #[default]
        Curve,
        Text,
    }

    impl OcrOutputMode {
        pub const ALL: &'static [OcrOutputMode] = &[OcrOutputMode::Curve, OcrOutputMode::Text];

        pub fn label(self) -> &'static str {
            match self {
                OcrOutputMode::Curve => "Kurva",
                OcrOutputMode::Text => "Teks",
            }
        }
    }

    #[derive(Debug, Clone)]
    pub struct OcrTextElement {
        pub x: f64,
        pub y: f64,
        pub width: f64,
        pub height: f64,
        pub text: String,
        pub fill_hex: String,
        pub cover_bg_hex: Option<String>,
        pub font_family: String,
        pub font_weight: &'static str,
        pub font_style: &'static str,
        pub font_size: f64,
    }

    pub fn append_text_elements_to_svg(svg: &str, _elements: &[OcrTextElement]) -> String {
        svg.to_string()
    }

    pub fn sample_ocr_box_colors(
        _rgba: &[u8],
        _src_w: u32,
        _src_h: u32,
        _bx: u32,
        _by: u32,
        _bw: u32,
        _bh: u32,
    ) -> (String, Option<String>) {
        ("#111111".to_string(), None)
    }

    #[derive(Debug, Clone, Copy, Default)]
    pub struct FontStyleHint {
        pub is_bold: Option<bool>,
        pub is_italic: Option<bool>,
        pub is_serif: Option<bool>,
        pub is_mono: Option<bool>,
    }

    #[derive(Debug, Clone)]
    pub struct LocalFontFace;

    #[derive(Debug, Clone)]
    pub struct TextCurvePath;

    #[derive(Debug, Clone)]
    pub struct MatchedCurveText {
        pub path: TextCurvePath,
        pub cover_bg_hex: Option<String>,
        pub matched_family: String,
        pub pixel_iou: f32,
    }

    pub fn append_text_curves_to_svg(svg: &str, _paths: &[TextCurvePath]) -> String {
        svg.to_string()
    }

    pub fn discover_local_fonts(_extra_dir: Option<&std::path::Path>, _max_fonts: usize) -> Vec<LocalFontFace> {
        Vec::new()
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub enum OcrMatchMode {
        #[default]
        Strict,
        Closest,
    }

    impl OcrMatchMode {
        pub const ALL: &'static [OcrMatchMode] = &[OcrMatchMode::Strict, OcrMatchMode::Closest];

        pub fn label(self) -> &'static str {
            match self {
                OcrMatchMode::Strict => "Ketat",
                OcrMatchMode::Closest => "Paling mirip",
            }
        }
    }

    pub fn nearest_svg_fill_hex(_svg: &str, target_hex: &str) -> String {
        target_hex.to_string()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn match_and_outline_text(
        _rgba: &[u8],
        _src_w: u32,
        _src_h: u32,
        _bx: u32,
        _by: u32,
        _bw: u32,
        _bh: u32,
        _text: &str,
        _hint: FontStyleHint,
        _fonts: &[LocalFontFace],
    ) -> Option<MatchedCurveText> {
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub fn match_and_outline_text_with_mode(
        _rgba: &[u8],
        _src_w: u32,
        _src_h: u32,
        _bx: u32,
        _by: u32,
        _bw: u32,
        _bh: u32,
        _text: &str,
        _hint: FontStyleHint,
        _fonts: &[LocalFontFace],
        _mode: OcrMatchMode,
        _preferred_families: &[String],
    ) -> Option<MatchedCurveText> {
        None
    }

    pub const DEFAULT_CLIPEN_VLM_URL: &str = "http://127.0.0.1:8080/v1/chat/completions";

    #[derive(Debug, Clone)]
    pub struct ClipenVlmConfig {
        pub endpoint_url: String,
        pub model_name: String,
        pub clipen_bin: Option<std::path::PathBuf>,
        pub isolate_foreground: bool,
        pub enforce_gbnf_grammar: bool,
        pub max_tokens: u32,
        pub timeout_secs: u64,
    }

    impl Default for ClipenVlmConfig {
        fn default() -> Self {
            Self {
                endpoint_url: DEFAULT_CLIPEN_VLM_URL.to_string(),
                model_name: "qwen3-vl-2b-clipen".to_string(),
                clipen_bin: None,
                isolate_foreground: true,
                enforce_gbnf_grammar: true,
                max_tokens: 640,
                timeout_secs: 120,
            }
        }
    }

    #[derive(Debug, Clone)]
    pub struct ClipenPipelineOutput {
        pub trace: TraceOutput,
        pub dsl_code: String,
        pub lint_summary: String,
    }

    pub fn find_clipen_binary(_extra_dir: Option<&std::path::Path>) -> Option<std::path::PathBuf> {
        None
    }

    pub fn probe_vlm_endpoint(_endpoint_url: &str, _timeout_ms: u64) -> bool {
        false
    }

    pub fn run_clipen_vlm_pipeline(
        _rgba: &[u8],
        _width: u32,
        _height: u32,
        _cfg: &ClipenVlmConfig,
        _extra_bin_dir: Option<&std::path::Path>,
    ) -> Result<ClipenPipelineOutput, String> {
        Err("Engine Clipen tidak aktif pada build `--no-default-features`.".to_string())
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum ClipenBrainProvider {
        Claude,
        Codex,
        Gemini,
        OpenCode,
        LocalHttp,
    }

    impl ClipenBrainProvider {
        pub const ALL: &'static [ClipenBrainProvider] = &[
            ClipenBrainProvider::Claude,
            ClipenBrainProvider::Codex,
            ClipenBrainProvider::Gemini,
            ClipenBrainProvider::OpenCode,
            ClipenBrainProvider::LocalHttp,
        ];

        pub fn id(self) -> &'static str {
            match self {
                Self::Claude => "claude",
                Self::Codex => "codex",
                Self::Gemini => "gemini",
                Self::OpenCode => "opencode",
                Self::LocalHttp => "local_http",
            }
        }

        pub fn label(self) -> &'static str {
            match self {
                Self::Claude => "Claude CLI",
                Self::Codex => "Codex CLI",
                Self::Gemini => "Gemini CLI",
                Self::OpenCode => "OpenCode",
                Self::LocalHttp => "HTTP Lokal",
            }
        }

        pub fn short_label(self) -> &'static str {
            match self {
                Self::Claude => "Claude",
                Self::Codex => "Codex",
                Self::Gemini => "Gemini",
                Self::OpenCode => "OpenCode",
                Self::LocalHttp => "HTTP",
            }
        }

        pub fn login_command(self) -> Option<&'static str> {
            match self {
                Self::Claude => Some("claude auth login"),
                Self::Codex => Some("codex login"),
                Self::Gemini => Some("gemini"),
                Self::OpenCode => Some("opencode auth login"),
                Self::LocalHttp => None,
            }
        }

        pub fn model_presets(self) -> &'static [&'static str] {
            match self {
                Self::Claude => &["auto", "claude-sonnet-4-6", "claude-opus-4-6", "claude-haiku-4-5"],
                Self::Codex => &["auto", "gpt-5.4", "gpt-5.4-mini", "gpt-5.3-codex"],
                Self::Gemini => &["auto", "gemini-2.5-pro", "gemini-2.5-flash"],
                Self::OpenCode => &["auto", "opencode/big-pickle", "opencode/gpt-5-nano"],
                Self::LocalHttp => &["qwen3-vl-2b-clipen"],
            }
        }

        pub fn default_model(self) -> &'static str {
            self.model_presets()[0]
        }

        pub fn is_local_cli(self) -> bool {
            !matches!(self, Self::LocalHttp)
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct ClipenProviderStatus {
        pub provider: ClipenBrainProvider,
        pub installed: bool,
        pub logged_in: bool,
        pub binary_path: Option<std::path::PathBuf>,
        pub status_label: String,
        pub detail: String,
    }

    impl ClipenProviderStatus {
        pub fn ready(&self) -> bool {
            self.installed && self.logged_in
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct ClipenBrainPrefs {
        pub provider: ClipenBrainProvider,
        pub model: String,
        pub endpoint_url: String,
        pub isolate_foreground: bool,
        pub inject_blueprint: bool,
        pub autofit_geometry: bool,
        pub enforce_gbnf_grammar: bool,
    }

    impl Default for ClipenBrainPrefs {
        fn default() -> Self {
            Self {
                provider: ClipenBrainProvider::Claude,
                model: "auto".to_string(),
                endpoint_url: DEFAULT_CLIPEN_VLM_URL.to_string(),
                isolate_foreground: false,
                inject_blueprint: true,
                autofit_geometry: true,
                enforce_gbnf_grammar: true,
            }
        }
    }

    #[derive(Debug, Clone)]
    pub struct ClipenBrainConfig {
        pub provider: ClipenBrainProvider,
        pub model: String,
        pub endpoint_url: String,
        pub clipen_bin: Option<std::path::PathBuf>,
        pub cli_bin_override: Option<std::path::PathBuf>,
        pub isolate_foreground: bool,
        pub inject_blueprint: bool,
        pub autofit_geometry: bool,
        pub enforce_gbnf_grammar: bool,
        pub max_artboard_dim: u32,
        pub max_repair_attempts: u8,
        pub timeout_secs: u64,
    }

    impl Default for ClipenBrainConfig {
        fn default() -> Self {
            Self {
                provider: ClipenBrainProvider::Claude,
                model: "auto".to_string(),
                endpoint_url: DEFAULT_CLIPEN_VLM_URL.to_string(),
                clipen_bin: None,
                cli_bin_override: None,
                isolate_foreground: false,
                inject_blueprint: true,
                autofit_geometry: true,
                enforce_gbnf_grammar: true,
                max_artboard_dim: 512,
                max_repair_attempts: 1,
                timeout_secs: 180,
            }
        }
    }

    pub fn load_clipen_brain_prefs() -> Option<ClipenBrainPrefs> {
        None
    }

    pub fn save_clipen_brain_prefs(_prefs: &ClipenBrainPrefs) -> Result<(), String> {
        Ok(())
    }

    pub fn probe_cli_provider(
        provider: ClipenBrainProvider,
        _endpoint_url: &str,
    ) -> ClipenProviderStatus {
        ClipenProviderStatus {
            provider,
            installed: false,
            logged_in: false,
            binary_path: None,
            status_label: "Nonaktif".to_string(),
            detail: "Build no-engine".to_string(),
        }
    }

    pub fn probe_all_cli_providers(endpoint_url: &str) -> Vec<ClipenProviderStatus> {
        ClipenBrainProvider::ALL
            .iter()
            .map(|&p| probe_cli_provider(p, endpoint_url))
            .collect()
    }

    pub fn pick_initial_brain_provider(_statuses: &[ClipenProviderStatus]) -> ClipenBrainProvider {
        ClipenBrainProvider::Claude
    }

    pub fn launch_cli_login(_provider: ClipenBrainProvider) -> Result<String, String> {
        Err("Engine Clipen tidak aktif pada build `--no-default-features`.".to_string())
    }

    pub fn run_clipen_brain_pipeline(
        _rgba: &[u8],
        _width: u32,
        _height: u32,
        _cfg: &ClipenBrainConfig,
        _extra_bin_dir: Option<&std::path::Path>,
    ) -> Result<ClipenPipelineOutput, String> {
        Err("Engine Clipen tidak aktif pada build `--no-default-features`.".to_string())
    }
}

pub trait TracerClient: Send + Sync {
    fn trace(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        settings: TraceSettings,
    ) -> Result<TraceOutput, String>;

    fn trace_separated(
        &self,
        flat_rgba: &[u8],
        _ink_rgba: &[u8],
        width: u32,
        height: u32,
        settings: TraceSettings,
        _ink_threshold: u8,
    ) -> Result<TraceOutput, String> {
        self.trace(flat_rgba, width, height, settings)
    }

    fn trace_raw(
        &self,
        flat_rgba: &[u8],
        _ink_rgba: Option<&[u8]>,
        width: u32,
        height: u32,
        settings: TraceSettings,
        _ink_threshold: u8,
    ) -> Result<TraceOutput, String> {
        self.trace(flat_rgba, width, height, settings)
    }
}

#[cfg(feature = "engine")]
pub struct RealTracer;

#[cfg(feature = "engine")]
impl TracerClient for RealTracer {
    fn trace(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        settings: TraceSettings,
    ) -> Result<TraceOutput, String> {
        tracer::trace_rgba(rgba, width, height, settings)
    }

    fn trace_separated(
        &self,
        flat_rgba: &[u8],
        ink_rgba: &[u8],
        width: u32,
        height: u32,
        settings: TraceSettings,
        ink_threshold: u8,
    ) -> Result<TraceOutput, String> {
        tracer::trace_separated_layers(flat_rgba, ink_rgba, width, height, settings, ink_threshold)
    }

    fn trace_raw(
        &self,
        flat_rgba: &[u8],
        ink_rgba: Option<&[u8]>,
        width: u32,
        height: u32,
        settings: TraceSettings,
        ink_threshold: u8,
    ) -> Result<TraceOutput, String> {
        tracer::trace_raw_layers(flat_rgba, ink_rgba, width, height, settings, ink_threshold)
    }
}

pub struct TracerStub;

impl TracerClient for TracerStub {
    fn trace(
        &self,
        _rgba: &[u8],
        width: u32,
        height: u32,
        settings: TraceSettings,
    ) -> Result<TraceOutput, String> {
        let w = width.max(1);
        let h = height.max(1);
        let bg = if settings.remove_bg {
            String::new()
        } else {
            format!(r##"<rect width="{w}" height="{h}" fill="#f4f0e6"/>"##)
        };
        let accent = match settings.mode {
            UiMode::Bw => "#171812",
            UiMode::Gray => "#52524c",
            UiMode::Color => "#ff5b2e",
        };
        let svg = format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">{bg}<circle cx="{cx}" cy="{cy}" r="{r}" fill="{accent}"/><rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="18" fill="#171812" opacity="0.88"/></svg>"##,
            cx = w / 2,
            cy = h / 2,
            r = (w.min(h) / 3).max(12),
            rx = w / 5,
            ry = (h * 3) / 5,
            rw = (w * 3) / 5,
            rh = h / 6,
        );
        let bytes = svg.len();
        Ok(TraceOutput {
            svg,
            width: w,
            height: h,
            colors: 2,
            paths: 2,
            shapes: 2,
            bytes,
            transparent: settings.remove_bg,
            palette: vec![
                PaletteSwatch {
                    hex: accent.to_string(),
                    pct: 62.0,
                },
                PaletteSwatch {
                    hex: "#171812".to_string(),
                    pct: 38.0,
                },
            ],
        })
    }
}
