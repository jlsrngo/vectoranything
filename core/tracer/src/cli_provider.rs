//! Single-purpose Local CLI Brain runner, login launcher, and config store for Engine v2 (`AI Clipen`).
//!
//! Lets users authenticate once via their officially installed local AI CLI
//! (`claude`, `codex`, `gemini`, `opencode`) — with **no chat UI** — so the CLI
//! performs exactly one headless job: turning a raster image + measured
//! structural blueprint into strict-GBNF `Clipen-Pipe` DSL evaluated locally by
//! `clipen eval --strict --compact`.
//!
//! Cross-platform hardening (Windows / macOS / Linux):
//! - Avoids Windows `cmd.exe` 8191-char and newline argv corruption by writing
//!   `blueprint.txt` into the temp workdir and piping prompts via stdin (or short
//!   single-line file-reference prompts where required).
//! - Applies `CREATE_NO_WINDOW` on Windows so background CLI calls never flash a console.
//! - Uses threaded pipe readers + a hard watchdog timeout so a stalled CLI never hangs the UI.
//! - Searches standard PATH plus common npm/user CLI directories (`%APPDATA%\npm`, `~/.local/bin`, etc.).
//! - Persists provider/model preferences to `~/.vectoranything/clipen_cli.json` (zero extra deps).
//! - Never reads, parses, copies, or logs any CLI credential/token file.

use crate::clipen_autofit::autofit_clipen_script;
use crate::clipen_blueprint::extract_clipen_blueprint;
use crate::clipen_bridge::{eval_clipen_dsl, find_clipen_binary, validate_clipen_gbnf};
use crate::vlm_client::{
    ClipenPipelineOutput, ClipenVlmConfig, DEFAULT_CLIPEN_VLM_URL, encode_rgb_png,
    extract_svg_palette, isolate_primary_object_rgba, probe_vlm_endpoint, run_clipen_vlm_pipeline,
    strip_markdown_fences,
};
use crate::TraceOutput;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Default timeout for a single headless CLI generation call (seconds).
pub const DEFAULT_CLI_TIMEOUT_SECS: u64 = 180;

/// Supported single-purpose "Brain" backends for Engine v2 (`AI Clipen`).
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

    pub fn from_id(id: &str) -> Option<Self> {
        match id.trim().to_ascii_lowercase().as_str() {
            "claude" => Some(Self::Claude),
            "codex" => Some(Self::Codex),
            "gemini" => Some(Self::Gemini),
            "opencode" => Some(Self::OpenCode),
            "local_http" | "http" => Some(Self::LocalHttp),
            _ => None,
        }
    }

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

    pub fn binary_name(self) -> Option<&'static str> {
        match self {
            Self::Claude => Some("claude"),
            Self::Codex => Some("codex"),
            Self::Gemini => Some("gemini"),
            Self::OpenCode => Some("opencode"),
            Self::LocalHttp => None,
        }
    }

    /// Official interactive login command launched in a user terminal window.
    pub fn login_command(self) -> Option<&'static str> {
        match self {
            Self::Claude => Some("claude auth login"),
            Self::Codex => Some("codex login"),
            Self::Gemini => Some("gemini"),
            Self::OpenCode => Some("opencode auth login"),
            Self::LocalHttp => None,
        }
    }

    /// Recommended selectable model identifiers (`"auto"` defers to the CLI's default model).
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

/// Readiness snapshot for one `AI Clipen` brain provider (no secret content is ever read).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClipenProviderStatus {
    pub provider: ClipenBrainProvider,
    pub installed: bool,
    pub logged_in: bool,
    pub binary_path: Option<PathBuf>,
    pub status_label: String,
    pub detail: String,
}

impl ClipenProviderStatus {
    pub fn ready(&self) -> bool {
        self.installed && self.logged_in
    }
}

/// User-persisted preferences for Engine v2 (`~/.vectoranything/clipen_cli.json`).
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
        let http_defaults = ClipenVlmConfig::default();
        Self {
            provider: ClipenBrainProvider::Claude,
            model: "auto".to_string(),
            endpoint_url: if http_defaults.endpoint_url.is_empty() {
                DEFAULT_CLIPEN_VLM_URL.to_string()
            } else {
                http_defaults.endpoint_url
            },
            isolate_foreground: false,
            inject_blueprint: true,
            autofit_geometry: true,
            enforce_gbnf_grammar: true,
        }
    }
}

/// Configuration for running `AI Clipen` with either a Local CLI Brain or Local HTTP VLM.
#[derive(Debug, Clone)]
pub struct ClipenBrainConfig {
    pub provider: ClipenBrainProvider,
    /// `"auto"` or empty delegates to the CLI's own configured default model.
    pub model: String,
    /// Used when `provider == ClipenBrainProvider::LocalHttp`.
    pub endpoint_url: String,
    /// Optional explicit path override for the `clipen` geometry engine binary.
    pub clipen_bin: Option<PathBuf>,
    /// Optional explicit path override for the local AI CLI executable (useful for tests/custom installs).
    pub cli_bin_override: Option<PathBuf>,
    pub isolate_foreground: bool,
    pub inject_blueprint: bool,
    pub autofit_geometry: bool,
    pub enforce_gbnf_grammar: bool,
    /// Max longest-side artboard dimension (px) sent to the CLI brain (default `512`).
    pub max_artboard_dim: u32,
    /// Automatic silent self-repair retries if `clipen --strict` rejects the first output.
    pub max_repair_attempts: u8,
    /// Watchdog timeout in seconds for each headless CLI call (default `180`).
    pub timeout_secs: u64,
}

impl Default for ClipenBrainConfig {
    fn default() -> Self {
        let prefs = ClipenBrainPrefs::default();
        Self {
            provider: prefs.provider,
            model: prefs.model,
            endpoint_url: prefs.endpoint_url,
            clipen_bin: None,
            cli_bin_override: None,
            isolate_foreground: prefs.isolate_foreground,
            inject_blueprint: prefs.inject_blueprint,
            autofit_geometry: prefs.autofit_geometry,
            enforce_gbnf_grammar: prefs.enforce_gbnf_grammar,
            max_artboard_dim: 512,
            max_repair_attempts: 1,
            timeout_secs: DEFAULT_CLI_TIMEOUT_SECS,
        }
    }
}

/// Default location for persisted Engine v2 preferences (`~/.vectoranything/clipen_cli.json`).
pub fn clipen_prefs_path() -> Option<PathBuf> {
    user_home_dir().map(|h| h.join(".vectoranything").join("clipen_cli.json"))
}

/// Loads saved `AI Clipen` brain preferences from disk if present.
pub fn load_clipen_brain_prefs() -> Option<ClipenBrainPrefs> {
    let path = clipen_prefs_path()?;
    load_clipen_brain_prefs_from(&path)
}

/// Saves `AI Clipen` brain preferences to disk (best-effort, zero external dependencies).
pub fn save_clipen_brain_prefs(prefs: &ClipenBrainPrefs) -> Result<(), String> {
    let Some(path) = clipen_prefs_path() else {
        return Err("Direktori home user tidak ditemukan.".to_string());
    };
    save_clipen_brain_prefs_to(&path, prefs)
}

fn load_clipen_brain_prefs_from(path: &Path) -> Option<ClipenBrainPrefs> {
    let raw = std::fs::read_to_string(path).ok()?;
    let mut prefs = ClipenBrainPrefs::default();
    if let Some(id) = json_get_string(&raw, "provider") {
        if let Some(p) = ClipenBrainProvider::from_id(&id) {
            prefs.provider = p;
        }
    }
    if let Some(m) = json_get_string(&raw, "model") {
        if !m.trim().is_empty() {
            prefs.model = m;
        }
    }
    if let Some(url) = json_get_string(&raw, "endpoint_url") {
        if !url.trim().is_empty() {
            prefs.endpoint_url = url;
        }
    }
    if let Some(v) = json_get_bool(&raw, "isolate_foreground") {
        prefs.isolate_foreground = v;
    }
    if let Some(v) = json_get_bool(&raw, "inject_blueprint") {
        prefs.inject_blueprint = v;
    }
    if let Some(v) = json_get_bool(&raw, "autofit_geometry") {
        prefs.autofit_geometry = v;
    }
    if let Some(v) = json_get_bool(&raw, "enforce_gbnf_grammar") {
        prefs.enforce_gbnf_grammar = v;
    }
    Some(prefs)
}

fn save_clipen_brain_prefs_to(path: &Path, prefs: &ClipenBrainPrefs) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Gagal membuat folder config: {e}"))?;
    }
    let json = format!(
        "{{\n  \"provider\": \"{}\",\n  \"model\": \"{}\",\n  \"endpoint_url\": \"{}\",\n  \"isolate_foreground\": {},\n  \"inject_blueprint\": {},\n  \"autofit_geometry\": {},\n  \"enforce_gbnf_grammar\": {}\n}}\n",
        json_escape(prefs.provider.id()),
        json_escape(&prefs.model),
        json_escape(&prefs.endpoint_url),
        prefs.isolate_foreground,
        prefs.inject_blueprint,
        prefs.autofit_geometry,
        prefs.enforce_gbnf_grammar,
    );
    std::fs::write(path, json).map_err(|e| format!("Gagal menyimpan config Clipen: {e}"))
}

/// Probes all configured `AI Clipen` brain providers (4 official Local CLIs + Local HTTP VLM).
pub fn probe_all_cli_providers(endpoint_url: &str) -> Vec<ClipenProviderStatus> {
    ClipenBrainProvider::ALL
        .iter()
        .map(|&p| probe_cli_provider(p, endpoint_url))
        .collect()
}

/// Probes whether a single provider's official CLI binary is installed on `PATH` (or common
/// user/npm CLI directories) and whether standard login state exists (metadata-only check;
/// never reads token contents).
pub fn probe_cli_provider(
    provider: ClipenBrainProvider,
    endpoint_url: &str,
) -> ClipenProviderStatus {
    if provider == ClipenBrainProvider::LocalHttp {
        let ok = probe_vlm_endpoint(endpoint_url, 140);
        return ClipenProviderStatus {
            provider,
            installed: true,
            logged_in: ok,
            binary_path: None,
            status_label: if ok {
                "Siap".to_string()
            } else {
                "Offline".to_string()
            },
            detail: if ok {
                endpoint_url.to_string()
            } else {
                format!("Belum aktif di {endpoint_url}")
            },
        };
    }

    let bin_name = provider.binary_name().unwrap_or_default();
    let binary_path = find_executable_in_path(bin_name);
    let installed = binary_path.is_some();
    if !installed {
        return ClipenProviderStatus {
            provider,
            installed: false,
            logged_in: false,
            binary_path: None,
            status_label: "Belum terpasang".to_string(),
            detail: format!("Binary `{bin_name}` tidak ditemukan di PATH"),
        };
    }

    let (logged_in, auth_hint) = check_cli_auth_presence(provider);
    ClipenProviderStatus {
        provider,
        installed: true,
        logged_in,
        binary_path,
        status_label: if logged_in {
            "Siap".to_string()
        } else {
            "Belum login".to_string()
        },
        detail: auth_hint,
    }
}

/// Picks the best default provider at startup: first ready Local CLI, then Local HTTP if
/// reachable, then first installed Local CLI, else `Claude`.
pub fn pick_initial_brain_provider(statuses: &[ClipenProviderStatus]) -> ClipenBrainProvider {
    if let Some(s) = statuses
        .iter()
        .find(|s| s.provider.is_local_cli() && s.ready())
    {
        return s.provider;
    }
    if let Some(s) = statuses
        .iter()
        .find(|s| s.provider == ClipenBrainProvider::LocalHttp && s.ready())
    {
        return s.provider;
    }
    if let Some(s) = statuses
        .iter()
        .find(|s| s.provider.is_local_cli() && s.installed)
    {
        return s.provider;
    }
    ClipenBrainProvider::Claude
}

/// Opens a native OS terminal window running the official login command for `provider`.
/// Once the user finishes logging in, clicking "Cek Status" refreshes readiness.
pub fn launch_cli_login(provider: ClipenBrainProvider) -> Result<String, String> {
    let Some(login_cmd) = provider.login_command() else {
        return Err("Mode HTTP Lokal tidak memerlukan login CLI.".to_string());
    };
    let bin = provider.binary_name().unwrap_or_default();
    if find_executable_in_path(bin).is_none() {
        return Err(format!(
            "CLI `{bin}` belum terpasang di PATH. Install dulu lalu jalankan `{login_cmd}`."
        ));
    }

    spawn_login_terminal(login_cmd)?;
    Ok(format!(
        "Terminal login dibuka (`{login_cmd}`). Selesaikan login lalu klik Cek Status."
    ))
}

/// Executes Engine v2 (`AI Clipen`) using the chosen Local CLI Brain or Local HTTP VLM.
///
/// Strictly single-purpose (no chat session):
/// `Image RGBA -> Structural Blueprint -> Headless CLI (Clipen-Pipe only) -> GBNF + clipen --strict`
/// with optional 1× silent self-repair if `--strict` flags geometry errors.
pub fn run_clipen_brain_pipeline(
    rgba: &[u8],
    width: u32,
    height: u32,
    cfg: &ClipenBrainConfig,
    extra_bin_dir: Option<&Path>,
) -> Result<ClipenPipelineOutput, String> {
    if width == 0 || height == 0 || rgba.len() < (width as usize * height as usize * 4) {
        return Err("Buffer gambar kosong atau tidak valid.".to_string());
    }

    if cfg.provider == ClipenBrainProvider::LocalHttp {
        let vlm_cfg = ClipenVlmConfig {
            endpoint_url: cfg.endpoint_url.clone(),
            model_name: if cfg.model.trim().is_empty() || cfg.model == "auto" {
                "qwen3-vl-2b-clipen".to_string()
            } else {
                cfg.model.clone()
            },
            clipen_bin: cfg.clipen_bin.clone(),
            isolate_foreground: cfg.isolate_foreground,
            enforce_gbnf_grammar: cfg.enforce_gbnf_grammar,
            inject_blueprint: cfg.inject_blueprint,
            autofit_geometry: cfg.autofit_geometry,
            timeout_secs: cfg.timeout_secs.max(15),
            ..ClipenVlmConfig::default()
        };
        return run_clipen_vlm_pipeline(rgba, width, height, &vlm_cfg, extra_bin_dir);
    }

    let clipen_bin = match &cfg.clipen_bin {
        Some(p) if p.is_file() => p.clone(),
        _ => find_clipen_binary(extra_bin_dir).ok_or_else(|| {
            "Binary `clipen` tidak ditemukan. Letakkan `clipen` di PATH atau folder `models/`."
                .to_string()
        })?,
    };

    let cli_bin_name = cfg.provider.binary_name().unwrap_or("claude");
    let cli_bin = match &cfg.cli_bin_override {
        Some(p) if p.is_file() => p.clone(),
        _ => find_executable_in_path(cli_bin_name).ok_or_else(|| {
            format!(
                "{} (`{cli_bin_name}`) belum terpasang di PATH. Install CLI atau pilih provider lain.",
                cfg.provider.label()
            )
        })?,
    };

    // 1. Prepare clean aspect-preserving artboard (default longest side <= 512 px).
    let cleaned = if cfg.isolate_foreground {
        isolate_primary_object_rgba(rgba, width, height)
    } else {
        rgba.to_vec()
    };
    let (art_rgba, art_rgb, art_w, art_h) =
        prepare_aspect_artboard(&cleaned, width, height, cfg.max_artboard_dim.clamp(128, 768));

    // 2. Materialize temp work directory (automatically removed on drop).
    let workdir = TempWorkDir::new("va_clipen_cli")?;
    let target_png_path = workdir.path().join("target.png");
    let png_bytes = encode_rgb_png(&art_rgb, art_w, art_h);
    std::fs::write(&target_png_path, &png_bytes)
        .map_err(|e| format!("Gagal tulis target PNG sementara: {e}"))?;

    // 3. Extract measured structural blueprint and persist to `blueprint.txt` in workdir.
    let blueprint_text = if cfg.inject_blueprint {
        let bp = extract_clipen_blueprint(
            &art_rgba,
            art_w,
            art_h,
            art_w as f64,
            art_h as f64,
            10,
            24,
        );
        if bp.regions.is_empty() {
            None
        } else {
            let text = bp.to_prompt_text();
            let _ = std::fs::write(workdir.path().join("blueprint.txt"), &text);
            Some(text)
        }
    } else {
        None
    };

    let timeout = Duration::from_secs(cfg.timeout_secs.max(5));

    // 4. Single-purpose headless prompt (strictly Clipen-Pipe DSL, zero chat).
    let base_prompt = build_clipen_single_shot_prompt(
        cfg.provider,
        art_w,
        art_h,
        blueprint_text.as_deref(),
    );
    let raw_response = invoke_local_cli(
        cfg.provider,
        &cli_bin,
        workdir.path(),
        &target_png_path,
        &cfg.model,
        &base_prompt,
        timeout,
    )?;

    let mut dsl_code = extract_clipen_dsl_from_response(&raw_response);
    let mut eval_res = validate_and_eval(&clipen_bin, &dsl_code, width, height);

    // 5. Silent self-repair pass if GBNF validation or `clipen --strict` reported an issue.
    let mut attempts = 0u8;
    while eval_res.is_err() && attempts < cfg.max_repair_attempts {
        attempts += 1;
        let err_msg = eval_res.as_ref().err().cloned().unwrap_or_default();
        let repair_prompt = build_clipen_repair_prompt(
            cfg.provider,
            art_w,
            art_h,
            &dsl_code,
            &err_msg,
        );
        if let Ok(repaired_raw) = invoke_local_cli(
            cfg.provider,
            &cli_bin,
            workdir.path(),
            &target_png_path,
            &cfg.model,
            &repair_prompt,
            timeout,
        ) {
            let candidate = extract_clipen_dsl_from_response(&repaired_raw);
            let candidate_eval = validate_and_eval(&clipen_bin, &candidate, width, height);
            if candidate_eval.is_ok() {
                dsl_code = candidate;
                eval_res = candidate_eval;
                break;
            }
            eval_res = candidate_eval;
        }
    }

    let mut eval = eval_res?;

    // 6. Optional pure-Rust geometric + color auto-fit (only accepted if still strict-clean).
    if cfg.autofit_geometry {
        let fitted = autofit_clipen_script(
            &dsl_code,
            &art_rgba,
            art_w,
            art_h,
            art_w as f64,
            art_h as f64,
        );
        if fitted != dsl_code {
            if let Ok(fitted_eval) = validate_and_eval(&clipen_bin, &fitted, width, height) {
                dsl_code = fitted;
                eval = fitted_eval;
            }
        }
    }

    let palette = extract_svg_palette(&eval.svg);
    let paths = eval.svg.matches("<path").count()
        + eval.svg.matches("<circle").count()
        + eval.svg.matches("<ellipse").count()
        + eval.svg.matches("<rect").count()
        + eval.svg.matches("<polygon").count();
    let bytes = eval.svg.len();
    let trace = TraceOutput {
        svg: eval.svg,
        width,
        height,
        colors: palette.len().max(1),
        paths: paths.max(eval.shapes),
        shapes: eval.shapes.max(paths),
        bytes,
        transparent: false,
        palette,
    };

    let model_tag = if cfg.model.trim().is_empty() || cfg.model == "auto" {
        cfg.provider.short_label().to_string()
    } else {
        format!("{}: {}", cfg.provider.short_label(), cfg.model.trim())
    };
    let lint_summary = if eval.lint_summary.is_empty() {
        format!("{model_tag} · strict OK")
    } else {
        format!("{model_tag} · {}", eval.lint_summary)
    };

    Ok(ClipenPipelineOutput {
        trace,
        dsl_code,
        lint_summary,
    })
}

fn validate_and_eval(
    clipen_bin: &Path,
    dsl_code: &str,
    out_w: u32,
    out_h: u32,
) -> Result<crate::clipen_bridge::ClipenEvalResult, String> {
    validate_clipen_gbnf(dsl_code)?;
    eval_clipen_dsl(clipen_bin, dsl_code, out_w, out_h)
}

/// Builds the strict, single-purpose, no-chat prompt instructing the CLI to emit ONLY
/// clean designer-grade `Clipen-Pipe v0.6` DSL.
pub fn build_clipen_single_shot_prompt(
    provider: ClipenBrainProvider,
    art_w: u32,
    art_h: u32,
    blueprint_text: Option<&str>,
) -> String {
    let image_ref = match provider {
        ClipenBrainProvider::Gemini => "Inspect @target.png in the current directory.",
        ClipenBrainProvider::Claude => {
            "Read and visually inspect `target.png` in the current directory using your Read tool."
        }
        ClipenBrainProvider::Codex | ClipenBrainProvider::OpenCode => {
            "Visually inspect the attached image `target.png`."
        }
        ClipenBrainProvider::LocalHttp => "Visually inspect the provided image.",
    };

    let mut prompt = format!(
        "ROLE: Non-interactive single-purpose 2D vector geometry compiler (NO chat, NO explanation, NO markdown fences).\n\
         TASK: {image_ref} Reconstruct it as clean, designer-grade Clipen-Pipe v0.6 DSL on `artboard(\"vector\", w={art_w}, h={art_h}, bg=\"#ffffff\")`.\n\
         STRICT RULES:\n\
         1. Output ONLY valid Clipen-Pipe statements starting with `artboard(...)`. Do NOT write prose or ``` fences.\n\
         2. Conform strictly to clipen_pipe.gbnf: bind every helper/cutter shape to a variable BEFORE passing it to `union(x)`, `diff(x)`, `intersect(x)`, or `clip(x)` (never nest stage calls inside arguments).\n\
         3. Prefer clean parametric primitives over noisy polygons: `circle`, `ellipse`, `rect_center`, `slot`, `star`, `poly`, `zig_zag(...) | array_dir(...)`, `repeat_grid(...)`, `fillet`, `curve_through`, and `sketch([...], tol=0.5, closed=true)`.\n\
         4. Use `hide()` on boolean masks/cutters and `show()` when rendering a visible copy of a hidden mask. Use `stroke(..., align=\"outside\", join=\"round\")` on measured fill contours so strokes do not shrink shapes.\n\
         5. Organize with `swatch(...)` and `layer(...)` from back to front. Zero `trace()` calls, zero self-intersections (`SI=0`), zero open filled paths (`OPEN_FILL=0`).\n"
    );

    if let Some(bp) = blueprint_text {
        prompt.push('\n');
        prompt.push_str(bp);
        prompt.push_str(
            "\nReuse the measured hex colors and coordinates above to keep shapes aligned 1:1 while preserving crisp uniform strokes and smooth mathematical curves.\n",
        );
    }
    prompt
}

/// Builds a concise single-shot self-repair prompt when `clipen --strict` rejects the first draft.
pub fn build_clipen_repair_prompt(
    provider: ClipenBrainProvider,
    art_w: u32,
    art_h: u32,
    broken_dsl: &str,
    error_msg: &str,
) -> String {
    let image_hint = if provider == ClipenBrainProvider::Gemini {
        " (@target.png)"
    } else {
        ""
    };
    format!(
        "ROLE: Non-interactive Clipen-Pipe v0.6 geometry fixer (NO prose, NO markdown fences).\n\
         The previous Clipen-Pipe script{image_hint} on artboard {art_w}x{art_h} failed strict validation with:\n\
         ERROR: {error_msg}\n\n\
         Fix ONLY the broken geometry/syntax (eliminate every self-intersection SI, OPEN_FILL, or nested stage call) and return the COMPLETE corrected Clipen-Pipe script starting with `artboard(...)`:\n\n\
         {broken_dsl}\n"
    )
}

/// Specification of a Windows-safe headless CLI invocation (short single-line argv + optional stdin payload).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliInvocationSpec {
    pub args: Vec<String>,
    pub stdin_payload: Option<String>,
}

/// Builds a Windows-safe headless CLI invocation:
/// - Never puts multi-line or >8KB prompts into `argv` (prevents Windows `.cmd` shim truncation).
/// - Uses stdin piping for `claude`, `codex`, and `gemini`, and attaches `prompt.txt` for `opencode`.
pub fn build_cli_invocation(
    provider: ClipenBrainProvider,
    target_png: &Path,
    prompt_file: &Path,
    output_file: &Path,
    model: &str,
    prompt: &str,
) -> CliInvocationSpec {
    let trimmed_model = model.trim();
    let explicit_model = (!trimmed_model.is_empty() && trimmed_model != "auto")
        .then_some(trimmed_model.to_string());
    let img_arg = target_png.to_string_lossy().to_string();
    let prompt_file_arg = prompt_file.to_string_lossy().to_string();
    let out_arg = output_file.to_string_lossy().to_string();

    match provider {
        ClipenBrainProvider::Claude => {
            let mut args = vec![
                "-p".to_string(),
                "--output-format".to_string(),
                "text".to_string(),
                "--tools".to_string(),
                "Read".to_string(),
                "--allowedTools".to_string(),
                "Read".to_string(),
            ];
            if let Some(m) = explicit_model {
                args.push("--model".to_string());
                args.push(m);
            }
            CliInvocationSpec {
                args,
                stdin_payload: Some(prompt.to_string()),
            }
        }
        ClipenBrainProvider::Codex => {
            let mut args = vec![
                "exec".to_string(),
                "-i".to_string(),
                img_arg,
                "--sandbox".to_string(),
                "read-only".to_string(),
                "--skip-git-repo-check".to_string(),
                "-o".to_string(),
                out_arg,
            ];
            if let Some(m) = explicit_model {
                args.push("--model".to_string());
                args.push(m);
            }
            // `-` reads the full multi-line prompt cleanly from stdin (Windows-safe!).
            args.push("-".to_string());
            CliInvocationSpec {
                args,
                stdin_payload: Some(prompt.to_string()),
            }
        }
        ClipenBrainProvider::Gemini => {
            // Pipe full multi-line prompt on stdin with a tiny single-line `-p` trigger so
            // Windows `gemini.cmd` never sees newlines or long strings in argv.
            let mut args = vec![
                "-p".to_string(),
                "Follow stdin instructions strictly and output only Clipen-Pipe DSL.".to_string(),
                "--output-format".to_string(),
                "text".to_string(),
            ];
            if let Some(m) = explicit_model {
                args.push("-m".to_string());
                args.push(m);
            }
            CliInvocationSpec {
                args,
                stdin_payload: Some(prompt.to_string()),
            }
        }
        ClipenBrainProvider::OpenCode => {
            // Attach both image and `prompt.txt` via `-f` and pass a short 1-line trigger.
            let mut args = vec![
                "run".to_string(),
                "-f".to_string(),
                img_arg,
                "-f".to_string(),
                prompt_file_arg,
            ];
            if let Some(m) = explicit_model {
                args.push("-m".to_string());
                args.push(m);
            }
            args.push(
                "Follow every rule in prompt.txt for target.png and output ONLY raw Clipen-Pipe DSL."
                    .to_string(),
            );
            CliInvocationSpec {
                args,
                stdin_payload: None,
            }
        }
        ClipenBrainProvider::LocalHttp => CliInvocationSpec {
            args: Vec::new(),
            stdin_payload: None,
        },
    }
}

/// Backwards-compatible helper returning only the argument vector for `provider`.
pub fn build_cli_command_args(
    provider: ClipenBrainProvider,
    target_png: &Path,
    output_file: &Path,
    model: &str,
    prompt: &str,
) -> Vec<String> {
    let prompt_file = target_png.with_file_name("prompt.txt");
    build_cli_invocation(provider, target_png, &prompt_file, output_file, model, prompt).args
}

fn invoke_local_cli(
    provider: ClipenBrainProvider,
    cli_bin: &Path,
    workdir: &Path,
    target_png: &Path,
    model: &str,
    prompt: &str,
    timeout: Duration,
) -> Result<String, String> {
    let output_file = workdir.join("out.clipen");
    let prompt_file = workdir.join("prompt.txt");
    let _ = std::fs::remove_file(&output_file);
    std::fs::write(&prompt_file, prompt)
        .map_err(|e| format!("Gagal tulis prompt sementara: {e}"))?;

    let spec = build_cli_invocation(
        provider,
        target_png,
        &prompt_file,
        &output_file,
        model,
        prompt,
    );

    let (status_ok, stdout, stderr) = run_command_with_timeout(
        cli_bin,
        &spec.args,
        workdir,
        spec.stdin_payload.as_deref(),
        timeout,
        provider.label(),
    )?;

    let stderr_trim = stderr.trim();
    if !status_ok {
        let lower = stderr_trim.to_ascii_lowercase();
        let hint = if lower.contains("login")
            || lower.contains("auth")
            || lower.contains("unauthorized")
            || lower.contains("api key")
            || lower.contains("not authenticated")
        {
            format!(
                "{} belum login atau sesi kedaluwarsa. Klik tombol Login lalu coba lagi. Detail: {}",
                provider.label(),
                truncate_chars(stderr_trim, 220)
            )
        } else {
            let detail = if !stderr_trim.is_empty() {
                truncate_chars(stderr_trim, 240)
            } else {
                truncate_chars(stdout.trim(), 240)
            };
            format!("{} gagal dijalankan: {detail}", provider.label())
        };
        return Err(hint);
    }

    if provider == ClipenBrainProvider::Codex {
        if let Ok(file_text) = std::fs::read_to_string(&output_file) {
            if !file_text.trim().is_empty() {
                return Ok(file_text);
            }
        }
    }

    if stdout.trim().is_empty() {
        return Err(format!(
            "{} mengembalikan respons kosong. Pastikan akun sudah login & memiliki akses vision.",
            provider.label()
        ));
    }
    Ok(stdout)
}

/// Spawns `bin` with `CREATE_NO_WINDOW` (on Windows), feeds `stdin_payload` safely,
/// drains stdout/stderr on dedicated reader threads, and enforces a hard watchdog timeout.
pub(crate) fn run_command_with_timeout(
    bin: &Path,
    args: &[String],
    workdir: &Path,
    stdin_payload: Option<&str>,
    timeout: Duration,
    label: &str,
) -> Result<(bool, String, String), String> {
    let mut cmd = Command::new(bin);
    cmd.args(args)
        .current_dir(workdir)
        .stdin(if stdin_payload.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Gagal menjalankan {label} ({}): {e}", bin.display()))?;

    // Drain stdout & stderr concurrently so large outputs can never deadlock pipe buffers.
    let stdout_handle = child.stdout.take().map(|mut pipe| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = pipe.read_to_end(&mut buf);
            buf
        })
    });
    let stderr_handle = child.stderr.take().map(|mut pipe| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = pipe.read_to_end(&mut buf);
            buf
        })
    });

    if let (Some(payload), Some(mut stdin_pipe)) = (stdin_payload, child.stdin.take()) {
        let bytes = payload.as_bytes().to_vec();
        std::thread::spawn(move || {
            let _ = stdin_pipe.write_all(&bytes);
            let _ = stdin_pipe.flush();
            // Dropping `stdin_pipe` sends EOF cleanly.
        });
    }

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!(
                        "{label} melebihi batas waktu ({} detik). Pastikan CLI sudah login (tidak menunggu konfirmasi interaktif) lalu coba lagi.",
                        timeout.as_secs().max(1)
                    ));
                }
                std::thread::sleep(Duration::from_millis(40));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("Gagal memantau proses {label}: {e}"));
            }
        }
    };

    let stdout_bytes = stdout_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let stderr_bytes = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    Ok((
        status.success(),
        String::from_utf8_lossy(&stdout_bytes).to_string(),
        String::from_utf8_lossy(&stderr_bytes).to_string(),
    ))
}

/// Extracts clean `Clipen-Pipe` DSL from a raw CLI response, removing markdown fences
/// and any accidental prose before `artboard(...)` or after the final valid statement.
pub fn extract_clipen_dsl_from_response(raw: &str) -> String {
    let unfenced = strip_markdown_fences(raw);
    let mut lines: Vec<&str> = unfenced.lines().collect();

    if let Some(start_idx) = lines
        .iter()
        .position(|l| l.trim_start().starts_with("artboard("))
    {
        lines.drain(..start_idx);
    }

    while let Some(&last) = lines.last() {
        let t = last.trim();
        if t.is_empty() {
            lines.pop();
            continue;
        }
        if is_likely_dsl_line(t) {
            break;
        }
        lines.pop();
    }

    lines.join("\n").trim().to_string()
}

fn is_likely_dsl_line(trimmed: &str) -> bool {
    if trimmed.starts_with("//") || trimmed.starts_with('#') {
        return true;
    }
    if trimmed.starts_with("artboard(")
        || trimmed.starts_with("coords(")
        || trimmed.starts_with("origin(")
        || trimmed.starts_with("units(")
        || trimmed.starts_with("seed(")
        || trimmed.starts_with("layer(")
        || trimmed.starts_with("swatch(")
    {
        return trimmed.ends_with(')');
    }
    if let Some(eq) = trimmed.find('=') {
        let lhs = trimmed[..eq].trim();
        let rhs = trimmed[eq + 1..].trim();
        let valid_ident = !lhs.is_empty()
            && lhs.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
        return valid_ident && rhs.ends_with(')');
    }
    trimmed.contains('(') && trimmed.ends_with(')')
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        s.to_string()
    } else {
        let prefix: String = s.chars().take(max_chars).collect();
        format!("{prefix}...")
    }
}

/// Resizes `rgba` cleanly while preserving aspect ratio (longest side <= `max_dim`),
/// compositing transparent pixels over white for clean PNG vision input.
fn prepare_aspect_artboard(
    rgba: &[u8],
    width: u32,
    height: u32,
    max_dim: u32,
) -> (Vec<u8>, Vec<u8>, u32, u32) {
    let (sw, sh) = (width.max(1), height.max(1));
    let longest = sw.max(sh);
    let (dw, dh) = if longest <= max_dim {
        (sw, sh)
    } else {
        let scale = max_dim as f64 / longest as f64;
        (
            ((sw as f64 * scale).round() as u32).max(16),
            ((sh as f64 * scale).round() as u32).max(16),
        )
    };

    let mut out_rgba = vec![255u8; (dw as usize) * (dh as usize) * 4];
    let mut out_rgb = vec![255u8; (dw as usize) * (dh as usize) * 3];

    for y in 0..dh as usize {
        let sy = ((y as f64 + 0.5) * (sh as f64) / (dh as f64) - 0.5)
            .clamp(0.0, (sh - 1) as f64);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh as usize - 1);
        let fy = sy - y0 as f64;

        for x in 0..dw as usize {
            let sx = ((x as f64 + 0.5) * (sw as f64) / (dw as f64) - 0.5)
                .clamp(0.0, (sw - 1) as f64);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw as usize - 1);
            let fx = sx - x0 as f64;

            let sample_rgb = |px: usize, py: usize| -> [f64; 3] {
                let idx = (py * sw as usize + px) * 4;
                let a = rgba[idx + 3] as f64 / 255.0;
                [
                    rgba[idx] as f64 * a + 255.0 * (1.0 - a),
                    rgba[idx + 1] as f64 * a + 255.0 * (1.0 - a),
                    rgba[idx + 2] as f64 * a + 255.0 * (1.0 - a),
                ]
            };

            let c00 = sample_rgb(x0, y0);
            let c10 = sample_rgb(x1, y0);
            let c01 = sample_rgb(x0, y1);
            let c11 = sample_rgb(x1, y1);

            let mut rgb = [0u8; 3];
            for ch in 0..3 {
                let top = c00[ch] * (1.0 - fx) + c10[ch] * fx;
                let bot = c01[ch] * (1.0 - fx) + c11[ch] * fx;
                rgb[ch] = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
            }

            let di = y * dw as usize + x;
            out_rgba[di * 4] = rgb[0];
            out_rgba[di * 4 + 1] = rgb[1];
            out_rgba[di * 4 + 2] = rgb[2];
            out_rgba[di * 4 + 3] = 255;

            out_rgb[di * 3] = rgb[0];
            out_rgb[di * 3 + 1] = rgb[1];
            out_rgb[di * 3 + 2] = rgb[2];
        }
    }

    (out_rgba, out_rgb, dw, dh)
}

/// Checks non-secret metadata presence of standard official CLI auth state.
/// Never reads, parses, or logs any credential file contents.
fn check_cli_auth_presence(provider: ClipenBrainProvider) -> (bool, String) {
    let home = user_home_dir();
    match provider {
        ClipenBrainProvider::Claude => {
            if env_non_empty("ANTHROPIC_API_KEY") {
                return (true, "Terdeteksi ANTHROPIC_API_KEY".to_string());
            }
            if let Some(h) = &home {
                let candidates = [
                    h.join(".claude").join(".credentials.json"),
                    h.join(".claude.json"),
                ];
                if candidates.iter().any(|p| non_empty_file(p)) {
                    return (true, "Login Claude CLI terdeteksi".to_string());
                }
            }
            (false, "Klik Login untuk `claude auth login`".to_string())
        }
        ClipenBrainProvider::Codex => {
            if env_non_empty("OPENAI_API_KEY") {
                return (true, "Terdeteksi OPENAI_API_KEY".to_string());
            }
            if let Some(h) = &home {
                if non_empty_file(&h.join(".codex").join("auth.json")) {
                    return (true, "Login Codex CLI terdeteksi".to_string());
                }
            }
            (false, "Klik Login untuk `codex login`".to_string())
        }
        ClipenBrainProvider::Gemini => {
            if env_non_empty("GEMINI_API_KEY") || env_non_empty("GOOGLE_API_KEY") {
                return (true, "Terdeteksi GEMINI_API_KEY".to_string());
            }
            if let Some(h) = &home {
                let candidates = [
                    h.join(".gemini").join("oauth_creds.json"),
                    h.join(".gemini").join("google_accounts.json"),
                ];
                if candidates.iter().any(|p| non_empty_file(p)) {
                    return (true, "Login Gemini CLI terdeteksi".to_string());
                }
            }
            (false, "Klik Login untuk `gemini`".to_string())
        }
        ClipenBrainProvider::OpenCode => {
            if let Some(h) = &home {
                let mut candidates = vec![
                    h.join(".local")
                        .join("share")
                        .join("opencode")
                        .join("auth.json"),
                ];
                if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
                    if !local_app.is_empty() {
                        candidates.push(PathBuf::from(local_app).join("opencode").join("auth.json"));
                    }
                }
                if candidates.iter().any(|p| non_empty_file(p)) {
                    return (true, "Login OpenCode terdeteksi".to_string());
                }
            }
            (false, "Klik Login untuk `opencode auth login`".to_string())
        }
        ClipenBrainProvider::LocalHttp => (false, String::new()),
    }
}

fn env_non_empty(key: &str) -> bool {
    std::env::var(key)
        .map(|v| !v.trim().is_empty())
        .unwrap_or(false)
}

fn user_home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
}

fn non_empty_file(path: &Path) -> bool {
    std::fs::metadata(path)
        .map(|m| m.is_file() && m.len() > 2)
        .unwrap_or(false)
}

/// Cross-platform lookup of an executable on `PATH` plus standard user/npm CLI directories
/// (critical for GUI-launched desktop apps on Windows/macOS where PATH can omit npm/local bins).
pub fn find_executable_in_path(name: &str) -> Option<PathBuf> {
    if name.trim().is_empty() {
        return None;
    }

    let mut search_dirs: Vec<PathBuf> = std::env::var_os("PATH")
        .map(|p| std::env::split_paths(&p).collect())
        .unwrap_or_default();

    // Append common CLI install locations so GUI launches still find npm / user-local CLIs.
    if let Some(home) = user_home_dir() {
        search_dirs.push(home.join(".local").join("bin"));
        search_dirs.push(home.join(".claude").join("local"));
        search_dirs.push(home.join(".npm-global").join("bin"));
        search_dirs.push(home.join(".cargo").join("bin"));
    }
    #[cfg(windows)]
    {
        if let Ok(appdata) = std::env::var("APPDATA") {
            if !appdata.is_empty() {
                search_dirs.push(PathBuf::from(&appdata).join("npm"));
            }
        }
        if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
            if !local_app.is_empty() {
                search_dirs.push(PathBuf::from(&local_app).join("Programs"));
                search_dirs.push(PathBuf::from(&local_app).join("Microsoft").join("WinGet").join("Links"));
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        search_dirs.push(PathBuf::from("/opt/homebrew/bin"));
        search_dirs.push(PathBuf::from("/usr/local/bin"));
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        search_dirs.push(PathBuf::from("/usr/local/bin"));
    }

    #[cfg(windows)]
    let exts: Vec<String> = std::env::var("PATHEXT")
        .unwrap_or_else(|_| ".EXE;.CMD;.BAT;.COM".to_string())
        .split(';')
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase())
        .collect();

    for dir in search_dirs {
        let direct = dir.join(name);
        if is_executable_file(&direct) {
            return Some(direct);
        }
        #[cfg(windows)]
        {
            for ext in &exts {
                let with_ext = dir.join(format!("{name}{ext}"));
                if with_ext.is_file() {
                    return Some(with_ext);
                }
            }
        }
    }
    None
}

fn is_executable_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::metadata(path)
            .map(|m| m.permissions().mode() & 0o111 != 0)
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn spawn_login_terminal(login_cmd: &str) -> Result<(), String> {
    #[cfg(windows)]
    {
        Command::new("cmd")
            .args(["/c", "start", "", "cmd", "/k", login_cmd])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("Gagal membuka terminal Windows: {e}"))?;
        return Ok(());
    }

    #[cfg(target_os = "macos")]
    {
        let escaped = login_cmd.replace('"', "\\\"");
        let script = format!(
            "tell application \"Terminal\" to do script \"{escaped}\"\ntell application \"Terminal\" to activate"
        );
        Command::new("osascript")
            .args(["-e", &script])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("Gagal membuka Terminal macOS: {e}"))?;
        return Ok(());
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let shell_cmd = format!(
            "{login_cmd}; echo ''; echo 'Login selesai. Anda bisa menutup jendela ini lalu klik Cek Status di VectorAnything.'; exec bash"
        );
        let terminals: &[(&str, &[&str])] = &[
            ("x-terminal-emulator", &["-e", "bash", "-lc"]),
            ("gnome-terminal", &["--", "bash", "-lc"]),
            ("konsole", &["-e", "bash", "-lc"]),
            ("xfce4-terminal", &["-e", "bash", "-lc"]),
            ("alacritty", &["-e", "bash", "-lc"]),
            ("kitty", &["bash", "-lc"]),
            ("xterm", &["-e", "bash", "-lc"]),
        ];
        for (term, prefix) in terminals {
            if find_executable_in_path(term).is_some() {
                let mut cmd = Command::new(term);
                cmd.args(*prefix).arg(&shell_cmd);
                if cmd
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
                    .is_ok()
                {
                    return Ok(());
                }
            }
        }
        Err(format!(
            "Terminal GUI tidak ditemukan. Jalankan manual di terminal Anda: `{login_cmd}`"
        ))
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}

fn json_get_string(json: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let pos = json.find(&pat)?;
    let rest = &json[pos + pat.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if !after.starts_with('"') {
        return None;
    }
    let mut chars = after[1..].chars();
    let mut out = String::new();
    while let Some(c) = chars.next() {
        if c == '"' {
            return Some(out);
        }
        if c == '\\' {
            match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                other => out.push(other),
            }
        } else {
            out.push(c);
        }
    }
    None
}

fn json_get_bool(json: &str, key: &str) -> Option<bool> {
    let pat = format!("\"{key}\"");
    let pos = json.find(&pat)?;
    let rest = &json[pos + pat.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if after.starts_with("true") {
        Some(true)
    } else if after.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

struct TempWorkDir {
    path: PathBuf,
}

impl TempWorkDir {
    fn new(prefix: &str) -> Result<Self, String> {
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!("{prefix}_{pid}_{nanos}"));
        std::fs::create_dir_all(&path)
            .map_err(|e| format!("Gagal membuat folder sementara Clipen: {e}"))?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempWorkDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_windows_safe_headless_args_without_multiline_argv() {
        let png = Path::new("/tmp/va/target.png");
        let pf = Path::new("/tmp/va/prompt.txt");
        let out = Path::new("/tmp/va/out.clipen");
        let multiline_prompt = "LINE1\nLINE2\n\"QUOTED\"";

        for prov in [
            ClipenBrainProvider::Claude,
            ClipenBrainProvider::Codex,
            ClipenBrainProvider::Gemini,
            ClipenBrainProvider::OpenCode,
        ] {
            let spec = build_cli_invocation(prov, png, pf, out, "auto", multiline_prompt);
            for arg in &spec.args {
                assert!(
                    !arg.contains('\n'),
                    "argv for {:?} must never contain newlines (Windows .cmd shim safety): {arg:?}",
                    prov
                );
            }
        }

        let claude = build_cli_invocation(
            ClipenBrainProvider::Claude,
            png,
            pf,
            out,
            "claude-sonnet-4-6",
            multiline_prompt,
        );
        assert!(claude.args.contains(&"-p".to_string()));
        assert!(claude.args.contains(&"--model".to_string()));
        assert_eq!(claude.stdin_payload.as_deref(), Some(multiline_prompt));

        let codex = build_cli_invocation(
            ClipenBrainProvider::Codex,
            png,
            pf,
            out,
            "auto",
            multiline_prompt,
        );
        assert_eq!(codex.args[0], "exec");
        assert_eq!(codex.args.last().map(String::as_str), Some("-"));
        assert_eq!(codex.stdin_payload.as_deref(), Some(multiline_prompt));

        let gemini = build_cli_invocation(
            ClipenBrainProvider::Gemini,
            png,
            pf,
            out,
            "gemini-2.5-pro",
            multiline_prompt,
        );
        assert!(gemini.args.contains(&"-m".to_string()));
        assert_eq!(gemini.stdin_payload.as_deref(), Some(multiline_prompt));

        let opencode = build_cli_invocation(
            ClipenBrainProvider::OpenCode,
            png,
            pf,
            out,
            "auto",
            multiline_prompt,
        );
        assert_eq!(opencode.args[0], "run");
        assert!(opencode.args.contains(&pf.to_string_lossy().to_string()));
    }

    #[test]
    fn extracts_clipen_dsl_stripping_fences_and_accidental_chatter() {
        let raw = "Sure! Here is your Clipen-Pipe script:\n\n```clipen\nartboard(\"demo\", w=256, h=256, bg=\"#ffffff\")\nc = circle(r=60, at=(128, 128)) | fill(\"#ff5b2e\") | no_stroke()\n```\n\nHope that helps!";
        let dsl = extract_clipen_dsl_from_response(raw);
        assert!(dsl.starts_with("artboard(\"demo\""));
        assert!(dsl.contains("circle(r=60"));
        assert!(!dsl.contains("Hope that helps"));
        assert!(!dsl.contains("```"));
        validate_clipen_gbnf(&dsl).expect("extracted DSL must pass strict GBNF");
    }

    #[test]
    fn preserves_aspect_ratio_when_preparing_artboard() {
        let rgba = vec![200u8; 1000 * 600 * 4];
        let (out_rgba, out_rgb, w, h) = prepare_aspect_artboard(&rgba, 1000, 600, 500);
        assert_eq!((w, h), (500, 300));
        assert_eq!(out_rgba.len(), 500 * 300 * 4);
        assert_eq!(out_rgb.len(), 500 * 300 * 3);
    }

    #[test]
    fn single_shot_prompt_enforces_no_chat_and_includes_blueprint() {
        let prompt = build_clipen_single_shot_prompt(
            ClipenBrainProvider::Gemini,
            500,
            300,
            Some("MEASURED BLUEPRINT (artboard 500x300):\nR01 #ff0000 circle(r=20.0, at=(50.0, 50.0))"),
        );
        assert!(prompt.contains("@target.png"));
        assert!(prompt.contains("NO chat"));
        assert!(prompt.contains("w=500, h=300"));
        assert!(prompt.contains("R01 #ff0000"));
    }

    #[test]
    fn picks_best_initial_provider_from_status_list() {
        let statuses = vec![
            ClipenProviderStatus {
                provider: ClipenBrainProvider::Claude,
                installed: true,
                logged_in: false,
                binary_path: Some(PathBuf::from("/usr/bin/claude")),
                status_label: "Belum login".into(),
                detail: String::new(),
            },
            ClipenProviderStatus {
                provider: ClipenBrainProvider::Codex,
                installed: true,
                logged_in: true,
                binary_path: Some(PathBuf::from("/usr/bin/codex")),
                status_label: "Siap".into(),
                detail: String::new(),
            },
        ];
        assert_eq!(pick_initial_brain_provider(&statuses), ClipenBrainProvider::Codex);
    }

    #[test]
    fn persists_and_reloads_brain_preferences_roundtrip() {
        let dir = TempWorkDir::new("va_prefs_test").expect("temp dir");
        let path = dir.path().join("clipen_cli.json");
        let prefs = ClipenBrainPrefs {
            provider: ClipenBrainProvider::Gemini,
            model: "gemini-2.5-pro".to_string(),
            endpoint_url: "http://127.0.0.1:20288/v1/chat/completions".to_string(),
            isolate_foreground: true,
            inject_blueprint: false,
            autofit_geometry: true,
            enforce_gbnf_grammar: false,
        };
        save_clipen_brain_prefs_to(&path, &prefs).expect("save prefs");
        let loaded = load_clipen_brain_prefs_from(&path).expect("load prefs");
        assert_eq!(loaded, prefs);
    }

    #[cfg(unix)]
    #[test]
    fn timeout_watchdog_kills_hanging_process() {
        let dir = TempWorkDir::new("va_timeout_test").expect("temp dir");
        let started = Instant::now();
        let res = run_command_with_timeout(
            Path::new("sleep"),
            &["5".to_string()],
            dir.path(),
            None,
            Duration::from_millis(180),
            "MockHangCLI",
        );
        assert!(res.is_err(), "hanging process must error on timeout");
        let err = res.unwrap_err();
        assert!(err.contains("melebihi batas waktu"), "unexpected err: {err}");
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "watchdog took too long: {:?}",
            started.elapsed()
        );
    }

    #[cfg(unix)]
    #[test]
    fn e2e_mock_cli_runs_stdin_and_auto_repairs_broken_dsl() {
        use std::os::unix::fs::PermissionsExt;

        // Locate real `./models/clipen` binary if present in workspace; skip gracefully if absent.
        let repo_models = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("models");
        let Some(clipen_bin) = find_clipen_binary(Some(&repo_models)) else {
            return;
        };

        let dir = TempWorkDir::new("va_mock_cli_e2e").expect("temp dir");
        let mock_cli = dir.path().join("mock_claude.sh");
        let counter_file = dir.path().join("calls.txt");
        let script = format!(
            "#!/usr/bin/env bash\n\
             set -euo pipefail\n\
             STDIN_DATA=$(cat)\n\
             test -f target.png\n\
             echo x >> \"{}\"\n\
             CALLS=$(wc -l < \"{}\")\n\
             if [ \"$CALLS\" -eq 1 ]; then\n\
               # Attempt 1 intentionally violates GBNF (nested stage call) to exercise silent auto-repair!\n\
               echo 'artboard(\"mock\", w=64, h=64, bg=\"#ffffff\")'\n\
               echo 'bad = circle(r=20, at=(32, 32)) | diff(circle(r=5, at=(32, 32))) | fill(\"#ff5b2e\")'\n\
             else\n\
               # Verify repair prompt received the exact error message\n\
               echo \"$STDIN_DATA\" | grep -q \"ERROR:\"\n\
               echo '```clipen'\n\
               echo 'artboard(\"mock\", w=64, h=64, bg=\"#ffffff\")'\n\
               echo 'cut = circle(r=6, at=(28, 28)) | hide()'\n\
               echo 'obj = circle(r=20, at=(32, 32)) | diff(cut) | fill(\"#ff5b2e\") | stroke(\"#171812\", width=1.5)'\n\
               echo '```'\n\
             fi\n",
            counter_file.display(),
            counter_file.display()
        );
        std::fs::write(&mock_cli, script).expect("write mock cli");
        std::fs::set_permissions(&mock_cli, std::fs::Permissions::from_mode(0o755))
            .expect("chmod mock cli");

        // Create a 64x64 test image with an orange circle in the center.
        let (w, h) = (64u32, 64u32);
        let mut rgba = vec![255u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let dx = x as f64 - 32.0;
                let dy = y as f64 - 32.0;
                if dx * dx + dy * dy <= 20.0 * 20.0 {
                    let i = (y * w + x) as usize * 4;
                    rgba[i] = 255;
                    rgba[i + 1] = 91;
                    rgba[i + 2] = 46;
                }
            }
        }

        let cfg = ClipenBrainConfig {
            provider: ClipenBrainProvider::Claude,
            model: "auto".to_string(),
            clipen_bin: Some(clipen_bin),
            cli_bin_override: Some(mock_cli),
            isolate_foreground: false,
            inject_blueprint: true,
            autofit_geometry: false,
            max_repair_attempts: 1,
            timeout_secs: 30,
            ..ClipenBrainConfig::default()
        };

        let out = run_clipen_brain_pipeline(&rgba, w, h, &cfg, None)
            .expect("mock CLI pipeline with silent 1x auto-repair must succeed");
        assert!(out.trace.svg.contains("<svg"), "must emit valid SVG");
        assert!(out.dsl_code.contains("diff(cut)"), "must use repaired DSL");
        let calls = std::fs::read_to_string(&counter_file)
            .expect("counter")
            .lines()
            .count();
        assert_eq!(calls, 2, "must have executed initial call + 1 silent repair");
    }
}
