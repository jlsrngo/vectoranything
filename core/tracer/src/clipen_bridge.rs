//! Strict-GBNF Clipen-Pipe DSL validator, CLI bridge, and coordinate-alignment helpers.
//!
//! Pairs a vision-language "brain" (e.g. `Qwen3-VL-2B` LoRA producing concise
//! `Clipen-Pipe` scripts constrained by `grammar/clipen_pipe.gbnf`) with the
//! headless pure-Rust `clipen` geometry engine (`MIT OR Apache-2.0`).

use std::path::{Path, PathBuf};
use std::process::Command;

/// Embedded official `clipen_pipe.gbnf` grammar text for llama.cpp / constrained decoding.
pub const CLIPEN_PIPE_GBNF: &str = include_str!("../../../grammar/clipen_pipe.gbnf");

const GBNF_MATH_FUNCS: &[&str] = &[
    "sqrt", "sin", "cos", "tan", "abs", "min", "max", "deg", "rad",
];

/// Output returned by evaluating a `Clipen-Pipe` script with `clipen eval --strict`.
#[derive(Debug, Clone)]
pub struct ClipenEvalResult {
    pub svg: String,
    pub lint_summary: String,
    pub shapes: usize,
    pub strict_clean: bool,
}

fn is_valid_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Validates that `code` conforms strictly to `grammar/clipen_pipe.gbnf`:
/// - Each non-empty, non-comment line is a valid directive, binding (`ident = pipeline`), or pipeline.
/// - No non-math function calls nested inside stage arguments (enforces bound identifiers
///   such as `intersect(face)`, `diff(cut)`, `union(tail)` so GBNF decoding never diverges).
pub fn validate_clipen_gbnf(code: &str) -> Result<(), String> {
    let mut stmt_count = 0usize;
    for (line_no, raw) in code.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with("//") || line.starts_with('#') {
            continue;
        }
        stmt_count += 1;
        let rhs = if !line.starts_with("artboard(")
            && !line.starts_with("coords(")
            && !line.starts_with("origin(")
            && !line.starts_with("units(")
            && !line.starts_with("seed(")
            && !line.starts_with("layer(")
            && !line.starts_with("swatch(")
        {
            if let Some(eq_pos) = find_top_level_char(line, '=') {
                let lhs = line[..eq_pos].trim();
                if !is_valid_ident(lhs) {
                    return Err(format!("Baris {}: identifier binding tidak valid: `{lhs}`", line_no + 1));
                }
                line[eq_pos + 1..].trim()
            } else {
                line
            }
        } else {
            line
        };

        let stages = split_top_level_pipes(rhs);
        for (stage_idx, stage) in stages.iter().enumerate() {
            let st = stage.trim();
            if stage_idx == 0 && stages.len() > 1 && is_valid_ident(st) {
                continue;
            }
            let Some(open) = st.find('(') else {
                return Err(format!("Baris {}: stage tanpa `(`: `{st}`", line_no + 1));
            };
            if !st.ends_with(')') {
                return Err(format!("Baris {}: stage tidak ditutup `)`: `{st}`", line_no + 1));
            }
            let name = st[..open].trim();
            if !is_valid_ident(name) {
                return Err(format!("Baris {}: nama stage tidak valid: `{name}`", line_no + 1));
            }
            let inner = &st[open + 1..st.len() - 1];
            check_no_nested_stage_calls(inner, line_no + 1)?;
        }
    }
    if stmt_count == 0 {
        return Err("Skrip Clipen-Pipe kosong.".to_string());
    }
    Ok(())
}

fn find_top_level_char(s: &str, needle: char) -> Option<usize> {
    let mut depth = 0i32;
    let mut in_str = false;
    for (i, ch) in s.char_indices() {
        match ch {
            '"' => in_str = !in_str,
            '(' | '[' if !in_str => depth += 1,
            ')' | ']' if !in_str => depth -= 1,
            c if c == needle && !in_str && depth == 0 => return Some(i),
            _ => {}
        }
    }
    None
}

fn split_top_level_pipes(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0i32;
    let mut in_str = false;
    let mut start = 0usize;
    for (i, ch) in s.char_indices() {
        match ch {
            '"' => in_str = !in_str,
            '(' | '[' if !in_str => depth += 1,
            ')' | ']' if !in_str => depth -= 1,
            '|' if !in_str && depth == 0 => {
                parts.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    parts.push(&s[start..]);
    parts
}

fn check_no_nested_stage_calls(args: &str, line_no: usize) -> Result<(), String> {
    let bytes = args.as_bytes();
    let mut i = 0usize;
    let mut in_str = false;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            in_str = !in_str;
            i += 1;
            continue;
        }
        if !in_str && (bytes[i].is_ascii_alphabetic() || bytes[i] == b'_') {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &args[start..i];
            let mut j = i;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'(' && !GBNF_MATH_FUNCS.contains(&ident) {
                return Err(format!(
                    "Baris {line_no}: nested call `{ident}(...)` melanggar clipen_pipe.gbnf — bind ke variabel dulu!"
                ));
            }
            continue;
        }
        i += 1;
    }
    Ok(())
}

/// Locates an installed `clipen` CLI binary (checks `CLIPEN_BIN`, `models/clipen`, and `PATH`).
pub fn find_clipen_binary(extra_dir: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("CLIPEN_BIN").map(PathBuf::from) {
        if p.is_file() {
            return Some(p);
        }
    }
    if let Some(dir) = extra_dir {
        for name in ["clipen", "clipen.exe"] {
            let cand = dir.join(name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        for name in ["clipen", "clipen.exe"] {
            let cand = dir.join(name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

/// Evaluates a strict-GBNF `Clipen-Pipe` script via `clipen eval --strict --compact --svg`.
pub fn eval_clipen_dsl(
    clipen_bin: &Path,
    code: &str,
    out_w: u32,
    out_h: u32,
) -> Result<ClipenEvalResult, String> {
    validate_clipen_gbnf(code)?;

    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_dir = std::env::temp_dir();
    let dsl_path = tmp_dir.join(format!("va_clipen_{pid}_{nanos}.clipen"));
    let svg_path = tmp_dir.join(format!("va_clipen_{pid}_{nanos}.svg"));

    std::fs::write(&dsl_path, code).map_err(|e| format!("Gagal tulis skrip Clipen: {e}"))?;
    let output = Command::new(clipen_bin)
        .args([
            "eval",
            "--strict",
            "--compact",
            dsl_path.to_str().unwrap_or_default(),
            "--svg",
            svg_path.to_str().unwrap_or_default(),
            "--size",
            &format!("{out_w}x{out_h}"),
        ])
        .output();

    let _ = std::fs::remove_file(&dsl_path);
    let output = match output {
        Ok(o) => o,
        Err(e) => {
            let _ = std::fs::remove_file(&svg_path);
            return Err(format!("Gagal jalankan clipen CLI: {e}"));
        }
    };

    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
    if !output.status.success() {
        let _ = std::fs::remove_file(&svg_path);
        return Err(format!("clipen eval --strict gagal: {stderr} {stdout}"));
    }

    let svg = std::fs::read_to_string(&svg_path)
        .map_err(|e| format!("Gagal baca SVG hasil clipen: {e}"))?;
    let _ = std::fs::remove_file(&svg_path);

    let first_line = stdout.lines().next().unwrap_or_default().to_string();
    let shapes = first_line
        .split_whitespace()
        .find_map(|tok| tok.strip_prefix("shapes=")?.parse::<usize>().ok())
        .unwrap_or(0);
    let strict_clean = first_line.contains("SI=0")
        && first_line.contains("OPEN_FILL=0")
        && first_line.contains("OOB=0");

    Ok(ClipenEvalResult {
        svg,
        lint_summary: first_line,
        shapes,
        strict_clean,
    })
}

/// Applies a uniform `(dx, dy)` translation to all `at=(x, y)` coordinates in a
/// `Clipen-Pipe` script — used by Auto-Fit registration when aligning an LLM-emitted
/// object cleanly onto its target crop bounding box.
pub fn shift_clipen_at_coords(code: &str, dx: f64, dy: f64) -> String {
    if dx.abs() < 1e-6 && dy.abs() < 1e-6 {
        return code.to_string();
    }
    let mut out = String::with_capacity(code.len() + 32);
    let mut rest = code;
    while let Some(pos) = rest.find("at=(") {
        out.push_str(&rest[..pos + 4]);
        let after = &rest[pos + 4..];
        if let Some(close) = after.find(')') {
            let inside = &after[..close];
            if let Some((xs, ys)) = inside.split_once(',') {
                if let (Ok(x), Ok(y)) = (xs.trim().parse::<f64>(), ys.trim().parse::<f64>()) {
                    use std::fmt::Write as _;
                    let _ = write!(out, "{:.1}, {:.1})", x + dx, y + dy);
                    rest = &after[close + 1..];
                    continue;
                }
            }
        }
        rest = after;
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_strict_gbnf_and_rejects_nested_stage_calls() {
        assert!(CLIPEN_PIPE_GBNF.contains("stage-call"));
        let good = r##"
artboard("obj", w=256, h=256, bg="#ffffff")
face = ellipse(55.5, 28.5, rot=119.4, at=(124.0, 128.0)) | fill("#fed676") | no_stroke()
s1 = rect_center(11.0, 180.0, at=(124.0, 128.0)) | rot(-12.0) | intersect(face) | fill("#e0a354") | no_stroke()
"##;
        assert!(validate_clipen_gbnf(good).is_ok());

        let bad = r##"
artboard("obj", w=256, h=256, bg="#ffffff")
s1 = rect_center(11.0, 180.0, at=(124.0, 128.0)) | intersect(ellipse(55.5, 28.5, at=(124.0, 128.0))) | fill("#e0a354")
"##;
        let err = validate_clipen_gbnf(bad).unwrap_err();
        assert!(err.contains("clipen_pipe.gbnf"), "got: {err}");
    }

    #[test]
    fn shifts_at_coordinates_cleanly_for_autofit() {
        let src = r##"face = ellipse(50.0, 28.0, at=(100.0, 120.0)) | fill("#fed676")"##;
        let shifted = shift_clipen_at_coords(src, -2.5, 3.0);
        assert!(shifted.contains("at=(97.5, 123.0)"), "got: {shifted}");
    }
}
