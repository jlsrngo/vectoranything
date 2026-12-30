//! Pure-Rust local VLM client (`llama-server` / OpenAI-compatible HTTP) +
//! foreground object isolation for Engine v2 (`Qwen3-VL -> Clipen-Pipe -> clipen --strict`).
//!
//! Zero external HTTP/JSON/image crate dependencies so Engine v2 stays lightweight and
//! can eventually operate completely independently after Engine v1 (`core/trace`) is retired.

use crate::clipen_bridge::{CLIPEN_PIPE_GBNF, eval_clipen_dsl, find_clipen_binary};
use crate::{PaletteSwatch, TraceOutput};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::time::Duration;

/// Default local OpenAI-compatible VLM server endpoint (`llama-server`).
pub const DEFAULT_CLIPEN_VLM_URL: &str = "http://127.0.0.1:8080/v1/chat/completions";

/// Exact system prompt paired with `Qwen3-VL-2B` Clipen-Pipe LoRA v1/v2.
pub const CLIPEN_VLM_SYSTEM_PROMPT: &str = "You are a precision 2D vector geometry compiler. \
Given a raster object and its measured structural blueprint on an artboard, output ONLY valid Clipen-Pipe v0.6 DSL \
strictly conforming to clipen_pipe.gbnf: reuse exact coordinates and hex colors from the blueprint, use sketch([...], tol=0.6, closed=true) \
with stroke(..., align=\"outside\") for organic measured contours, star()|fillet(\"all\", r, shape=\"g2\") for rounded stars, \
bind helper shapes before union/diff/intersect, use hide() for boolean cutters and show() when deriving visible shapes from hidden masks, \
and emit no markdown fences or prose.";

/// Exact user prompt paired with `Qwen3-VL-2B` Clipen-Pipe LoRA v1/v2.
pub const CLIPEN_VLM_USER_PROMPT: &str =
    "Reconstruct this object cleanly in Clipen-Pipe DSL (artboard 256x256).";

/// Configuration for running Engine v2 (`AI Clipen`).
#[derive(Debug, Clone)]
pub struct ClipenVlmConfig {
    pub endpoint_url: String,
    pub model_name: String,
    pub clipen_bin: Option<PathBuf>,
    pub isolate_foreground: bool,
    pub enforce_gbnf_grammar: bool,
    pub inject_blueprint: bool,
    pub autofit_geometry: bool,
    pub max_tokens: u32,
    pub timeout_secs: u64,
}

impl Default for ClipenVlmConfig {
    fn default() -> Self {
        let endpoint_url = std::env::var("CLIPEN_VLM_URL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_CLIPEN_VLM_URL.to_string());
        let model_name = std::env::var("CLIPEN_VLM_MODEL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "qwen3-vl-2b-clipen".to_string());
        Self {
            endpoint_url,
            model_name,
            clipen_bin: None,
            isolate_foreground: true,
            enforce_gbnf_grammar: true,
            inject_blueprint: true,
            autofit_geometry: true,
            max_tokens: 640,
            timeout_secs: 120,
        }
    }
}

/// Full output returned by Engine v2 (`AI Clipen`).
#[derive(Debug, Clone)]
pub struct ClipenPipelineOutput {
    pub trace: TraceOutput,
    pub dsl_code: String,
    pub lint_summary: String,
}

/// Quick TCP reachability check for a local VLM HTTP endpoint (`http://host:port/...`).
pub fn probe_vlm_endpoint(endpoint_url: &str, timeout_ms: u64) -> bool {
    let Ok((host, port, _)) = parse_http_url(endpoint_url) else {
        return false;
    };
    let Ok(addrs) = format!("{host}:{port}").to_socket_addrs() else {
        return false;
    };
    let timeout = Duration::from_millis(timeout_ms.max(50));
    for addr in addrs {
        if TcpStream::connect_timeout(&addr, timeout).is_ok() {
            return true;
        }
    }
    false
}

/// Keeps only the primary connected foreground object near the artboard center,
/// painting disconnected corner/border specks pure white (`#ffffff`).
///
/// Uses a 4-edge **border flood-fill** so white interiors enclosed by an outline
/// (like Boo's face, eyes, eyebrows, fangs, and tongue) remain completely intact.
pub fn isolate_primary_object_rgba(rgba: &[u8], w: u32, h: u32) -> Vec<u8> {
    let (wu, hu) = (w as usize, h as usize);
    if wu == 0 || hu == 0 || rgba.len() < wu * hu * 4 {
        return rgba.to_vec();
    }
    let total = wu * hu;
    let is_bg_pixel = |idx: usize| -> bool {
        let base = idx * 4;
        rgba[base + 3] < 16
            || (rgba[base] >= 242 && rgba[base + 1] >= 242 && rgba[base + 2] >= 242)
    };

    // 1. Flood-fill background strictly from the 4 artboard borders.
    let mut outside_bg = vec![false; total];
    let mut bg_stack = Vec::with_capacity((wu + hu) * 2);
    for x in 0..wu {
        for y in [0, hu - 1] {
            let idx = y * wu + x;
            if !outside_bg[idx] && is_bg_pixel(idx) {
                outside_bg[idx] = true;
                bg_stack.push(idx);
            }
        }
    }
    for y in 0..hu {
        for x in [0, wu - 1] {
            let idx = y * wu + x;
            if !outside_bg[idx] && is_bg_pixel(idx) {
                outside_bg[idx] = true;
                bg_stack.push(idx);
            }
        }
    }
    while let Some(idx) = bg_stack.pop() {
        let x = idx % wu;
        let y = idx / wu;
        for (nx, ny) in [
            (x.wrapping_sub(1), y),
            (x + 1, y),
            (x, y.wrapping_sub(1)),
            (x, y + 1),
        ] {
            if nx < wu && ny < hu {
                let nidx = ny * wu + nx;
                if !outside_bg[nidx] && is_bg_pixel(nidx) {
                    outside_bg[nidx] = true;
                    bg_stack.push(nidx);
                }
            }
        }
    }

    // 2. Everything not reachable from the border is solid foreground (includes white interiors).
    let mut fg_count = 0usize;
    let mut fg = vec![false; total];
    for i in 0..total {
        if !outside_bg[i] {
            fg[i] = true;
            fg_count += 1;
        }
    }
    if fg_count < 16 || fg_count > (total * 92) / 100 {
        return rgba.to_vec();
    }

    // 3. Keep the largest center-weighted solid component.
    let mut visited = vec![false; total];
    let mut best_comp: Vec<usize> = Vec::new();
    let mut best_score = -1.0f64;
    let cx_ref = wu as f64 * 0.5;
    let cy_ref = hu as f64 * 0.5;
    let norm_d2 = ((wu.max(hu) as f64) * 0.22).powi(2).max(1.0);
    let mut stack = Vec::with_capacity(256);

    for start in 0..total {
        if !fg[start] || visited[start] {
            continue;
        }
        visited[start] = true;
        stack.push(start);
        let mut comp = Vec::new();
        let mut sum_x = 0.0f64;
        let mut sum_y = 0.0f64;
        while let Some(idx) = stack.pop() {
            comp.push(idx);
            let x = idx % wu;
            let y = idx / wu;
            sum_x += x as f64;
            sum_y += y as f64;
            for dy in -1isize..=1 {
                let ny = y as isize + dy;
                if ny < 0 || ny >= hu as isize {
                    continue;
                }
                for dx in -1isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = x as isize + dx;
                    if nx < 0 || nx >= wu as isize {
                        continue;
                    }
                    let nidx = ny as usize * wu + nx as usize;
                    if fg[nidx] && !visited[nidx] {
                        visited[nidx] = true;
                        stack.push(nidx);
                    }
                }
            }
        }
        let n = comp.len() as f64;
        let mx = sum_x / n;
        let my = sum_y / n;
        let dist2 = (mx - cx_ref).powi(2) + (my - cy_ref).powi(2);
        let score = n / (1.0 + dist2 / norm_d2);
        if score > best_score {
            best_score = score;
            best_comp = comp;
        }
    }

    if best_comp.is_empty() {
        return rgba.to_vec();
    }

    let mut out = vec![255u8; total * 4];
    for idx in best_comp {
        let base = idx * 4;
        out[base..base + 4].copy_from_slice(&rgba[base..base + 4]);
    }
    out
}

/// Resizes and letterboxes `rgba` onto a clean white `256x256` RGB canvas (matching VLM training).
pub fn prepare_clipen_artboard_256(rgba: &[u8], w: u32, h: u32) -> Vec<u8> {
    const DST: usize = 256;
    let mut rgb = vec![255u8; DST * DST * 3];
    if w == 0 || h == 0 || rgba.len() < (w as usize) * (h as usize) * 4 {
        return rgb;
    }
    let scale = (DST as f64 / w.max(h) as f64).min(100.0);
    let dw = ((w as f64 * scale).round() as usize).clamp(1, DST);
    let dh = ((h as f64 * scale).round() as usize).clamp(1, DST);
    let ox = (DST - dw) / 2;
    let oy = (DST - dh) / 2;

    for dy in 0..dh {
        let sy = ((dy as f64 + 0.5) * h as f64 / dh as f64 - 0.5).clamp(0.0, (h - 1) as f64);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(h as usize - 1);
        let fy = sy - y0 as f64;
        for dx in 0..dw {
            let sx = ((dx as f64 + 0.5) * w as f64 / dw as f64 - 0.5).clamp(0.0, (w - 1) as f64);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(w as usize - 1);
            let fx = sx - x0 as f64;

            let sample = |x: usize, y: usize| -> [f64; 3] {
                let p = (y * w as usize + x) * 4;
                let a = rgba[p + 3] as f64 / 255.0;
                [
                    rgba[p] as f64 * a + 255.0 * (1.0 - a),
                    rgba[p + 1] as f64 * a + 255.0 * (1.0 - a),
                    rgba[p + 2] as f64 * a + 255.0 * (1.0 - a),
                ]
            };
            let c00 = sample(x0, y0);
            let c10 = sample(x1, y0);
            let c01 = sample(x0, y1);
            let c11 = sample(x1, y1);

            let dst_idx = ((oy + dy) * DST + (ox + dx)) * 3;
            for ch in 0..3 {
                let top = c00[ch] * (1.0 - fx) + c10[ch] * fx;
                let bot = c01[ch] * (1.0 - fx) + c11[ch] * fx;
                rgb[dst_idx + ch] = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    rgb
}

/// Runs the full Engine v2 (`AI Clipen`) pipeline end-to-end:
/// `RGBA -> (optional foreground isolation) -> 256x256 PNG -> Local VLM (GBNF) -> clipen eval --strict -> TraceOutput`.
pub fn run_clipen_vlm_pipeline(
    rgba: &[u8],
    width: u32,
    height: u32,
    cfg: &ClipenVlmConfig,
    extra_bin_dir: Option<&std::path::Path>,
) -> Result<ClipenPipelineOutput, String> {
    let clipen_bin = cfg
        .clipen_bin
        .clone()
        .or_else(|| find_clipen_binary(extra_bin_dir))
        .ok_or_else(|| {
            "Binary `clipen` belum ditemukan. Pasang `clipen` di PATH, folder `models/`, atau set `CLIPEN_BIN`.".to_string()
        })?;

    let working_rgba = if cfg.isolate_foreground {
        isolate_primary_object_rgba(rgba, width, height)
    } else {
        rgba.to_vec()
    };
    let rgb256 = prepare_clipen_artboard_256(&working_rgba, width, height);
    let working_rgba_256 = rgb_to_rgba_opaque(&rgb256);
    let png_bytes = encode_rgb_png(&rgb256, 256, 256);
    let data_uri = format!("data:image/png;base64,{}", base64_encode(&png_bytes));

    let user_prompt = if cfg.inject_blueprint {
        let bp = crate::clipen_blueprint::extract_clipen_blueprint(
            &working_rgba_256,
            256,
            256,
            256.0,
            256.0,
            10,
            32,
        );
        format!("{CLIPEN_VLM_USER_PROMPT}\n\n{}", bp.to_prompt_text())
    } else {
        CLIPEN_VLM_USER_PROMPT.to_string()
    };

    let raw_reply = post_local_vlm_chat(cfg, &data_uri, &user_prompt)?;
    let raw_dsl = strip_markdown_fences(&raw_reply);
    let dsl_code = if cfg.autofit_geometry {
        crate::clipen_autofit::autofit_clipen_script(
            &raw_dsl,
            &working_rgba_256,
            256,
            256,
            256.0,
            256.0,
        )
    } else {
        crate::clipen_autofit::autofit_clipen_colors(&raw_dsl, &working_rgba_256, 256, 256, 256.0)
    };

    let out_w = width.max(256);
    let out_h = height.max(256);
    let eval = eval_clipen_dsl(&clipen_bin, &dsl_code, out_w, out_h)?;

    let palette = extract_svg_palette(&eval.svg);
    let paths = eval.svg.matches("<path ").count()
        + eval.svg.matches("<circle ").count()
        + eval.svg.matches("<ellipse ").count()
        + eval.svg.matches("<rect ").count()
        + eval.svg.matches("<polygon ").count();

    let trace = TraceOutput {
        bytes: eval.svg.len(),
        colors: palette.len().max(1),
        paths: paths.max(eval.shapes),
        shapes: eval.shapes.max(paths),
        width: out_w,
        height: out_h,
        transparent: false,
        palette,
        svg: eval.svg,
    };

    Ok(ClipenPipelineOutput {
        trace,
        dsl_code,
        lint_summary: eval.lint_summary,
    })
}

/// Removes accidental ``` or ```clipen markdown code fences from VLM output.
pub fn strip_markdown_fences(raw: &str) -> String {
    let trimmed = raw.trim();
    if !trimmed.starts_with("```") {
        return trimmed.to_string();
    }
    let mut lines: Vec<&str> = trimmed.lines().collect();
    if !lines.is_empty() && lines[0].trim().starts_with("```") {
        lines.remove(0);
    }
    if let Some(last) = lines.last() {
        if last.trim() == "```" {
            lines.pop();
        }
    }
    lines.join("\n").trim().to_string()
}

fn post_local_vlm_chat(
    cfg: &ClipenVlmConfig,
    data_uri: &str,
    user_prompt: &str,
) -> Result<String, String> {
    let (host, port, path) = parse_http_url(&cfg.endpoint_url)?;
    let addr: SocketAddr = format!("{host}:{port}")
        .to_socket_addrs()
        .map_err(|e| format!("Alamat VLM server tidak valid (`{host}:{port}`): {e}"))?
        .next()
        .ok_or_else(|| format!("Tidak dapat resolve host VLM `{host}`."))?;

    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(5)).map_err(|_| {
        format!(
            "VLM server lokal tidak aktif di {}. Jalankan `llama-server` dengan model Qwen3-VL Clipen GGUF.",
            cfg.endpoint_url
        )
    })?;
    let io_timeout = Duration::from_secs(cfg.timeout_secs.max(10));
    let _ = stream.set_read_timeout(Some(io_timeout));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));

    let body = build_chat_request_json(cfg, data_uri, user_prompt);
    let req = format!(
        "POST {path} HTTP/1.1\r\n\
         Host: {host}:{port}\r\n\
         Content-Type: application/json\r\n\
         Accept: application/json\r\n\
         Connection: close\r\n\
         Content-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );

    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("Gagal kirim request ke VLM server: {e}"))?;

    let mut resp = Vec::new();
    stream
        .read_to_end(&mut resp)
        .map_err(|e| format!("Gagal baca respons VLM server: {e}"))?;

    let resp_str = String::from_utf8_lossy(&resp);
    let (headers, raw_body) = resp_str
        .split_once("\r\n\r\n")
        .ok_or_else(|| "Respons HTTP VLM server tidak valid.".to_string())?;
    let status_line = headers.lines().next().unwrap_or_default();
    if !status_line.contains(" 200 ") {
        return Err(format!(
            "VLM server mengembalikan error ({status_line}): {}",
            raw_body.chars().take(240).collect::<String>()
        ));
    }
    let json_body = if headers.to_ascii_lowercase().contains("transfer-encoding: chunked") {
        decode_chunked_body(raw_body)
    } else {
        raw_body.to_string()
    };

    extract_openai_content(&json_body)
        .ok_or_else(|| "Respons VLM tidak mengandung `choices[0].message.content`.".to_string())
}

fn parse_http_url(url: &str) -> Result<(String, u16, String), String> {
    let rest = url
        .trim()
        .strip_prefix("http://")
        .ok_or_else(|| "Endpoint VLM lokal harus diawali `http://` (mis. http://127.0.0.1:8080/v1/chat/completions).".to_string())?;
    let (host_port, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/v1/chat/completions"),
    };
    let (host, port) = match host_port.rsplit_once(':') {
        Some((h, p)) => {
            let port_num = p
                .parse::<u16>()
                .map_err(|_| format!("Port tidak valid pada `{url}`."))?;
            (h.to_string(), port_num)
        }
        None => (host_port.to_string(), 80),
    };
    Ok((host, port, path.to_string()))
}

fn build_chat_request_json(cfg: &ClipenVlmConfig, data_uri: &str, user_prompt: &str) -> String {
    let grammar_field = if cfg.enforce_gbnf_grammar {
        format!(",\"grammar\":\"{}\"", json_escape(CLIPEN_PIPE_GBNF))
    } else {
        String::new()
    };
    format!(
        "{{\"model\":\"{}\",\"temperature\":0.0,\"max_tokens\":{}{},\"messages\":[\
        {{\"role\":\"system\",\"content\":\"{}\"}},\
        {{\"role\":\"user\",\"content\":[\
            {{\"type\":\"image_url\",\"image_url\":{{\"url\":\"{}\"}}}},\
            {{\"type\":\"text\",\"text\":\"{}\"}}\
        ]}}]}}",
        json_escape(&cfg.model_name),
        cfg.max_tokens,
        grammar_field,
        json_escape(CLIPEN_VLM_SYSTEM_PROMPT),
        json_escape(data_uri),
        json_escape(user_prompt),
    )
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn decode_chunked_body(raw: &str) -> String {
    let mut out = String::new();
    let mut rest = raw;
    while let Some((size_hex, after_size)) = rest.split_once("\r\n") {
        let Ok(len) = usize::from_str_radix(size_hex.trim(), 16) else {
            break;
        };
        if len == 0 || after_size.len() < len {
            break;
        }
        out.push_str(&after_size[..len]);
        rest = after_size[len..].strip_prefix("\r\n").unwrap_or(&after_size[len..]);
    }
    out
}

/// Extracts the JSON string value of `"content": "..."` inside OpenAI-compatible responses.
pub fn extract_openai_content(json: &str) -> Option<String> {
    let needle = "\"content\"";
    let start_search = json.find("\"message\"").unwrap_or(0);
    let pos = json[start_search..].find(needle)? + start_search + needle.len();
    let mut chars = json[pos..].chars().peekable();
    while let Some(&c) = chars.peek() {
        chars.next();
        if c == ':' {
            break;
        }
    }
    while let Some(&c) = chars.peek() {
        if c.is_ascii_whitespace() {
            chars.next();
        } else {
            break;
        }
    }
    if chars.next()? != '"' {
        return None;
    }
    let mut out = String::new();
    while let Some(c) = chars.next() {
        if c == '"' {
            return Some(out);
        }
        if c == '\\' {
            match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'u' => {
                    let hex: String = (0..4).filter_map(|_| chars.next()).collect();
                    if let Ok(code) = u32::from_str_radix(&hex, 16) {
                        if let Some(uc) = char::from_u32(code) {
                            out.push(uc);
                        }
                    }
                }
                other => out.push(other),
            }
        } else {
            out.push(c);
        }
    }
    None
}

pub(crate) fn extract_svg_palette(svg: &str) -> Vec<PaletteSwatch> {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let bytes = svg.as_bytes();
    let mut i = 0usize;
    while i + 7 <= bytes.len() {
        if bytes[i] == b'#'
            && bytes[i + 1..i + 7].iter().all(|b| b.is_ascii_hexdigit())
            && (i + 7 == bytes.len() || !bytes[i + 7].is_ascii_hexdigit())
        {
            let hex = svg[i..i + 7].to_ascii_lowercase();
            *counts.entry(hex).or_insert(0) += 1;
            i += 7;
        } else {
            i += 1;
        }
    }
    let total: usize = counts.values().sum();
    if total == 0 {
        return Vec::new();
    }
    let mut pairs: Vec<(String, usize)> = counts.into_iter().collect();
    pairs.sort_by(|a, b| b.1.cmp(&a.1));
    pairs
        .into_iter()
        .take(16)
        .map(|(hex, cnt)| PaletteSwatch {
            hex,
            pct: (cnt as f64 * 100.0) / total as f64,
        })
        .collect()
}

fn base64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((data.len() + 2) / 3 * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        out.push(if chunk.len() > 1 { TABLE[((triple >> 6) & 0x3f) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { TABLE[(triple & 0x3f) as usize] as char } else { '=' });
    }
    out
}

/// Minimal pure-Rust RGB PNG encoder using standard uncompressed zlib blocks (0 dependencies).
pub(crate) fn encode_rgb_png(rgb: &[u8], w: u32, h: u32) -> Vec<u8> {
    let row_len = w as usize * 3;
    let mut raw = Vec::with_capacity((row_len + 1) * h as usize);
    for y in 0..h as usize {
        raw.push(0u8); // filter type 0 (None)
        raw.extend_from_slice(&rgb[y * row_len..(y + 1) * row_len]);
    }

    // Zlib stream: CMF=0x78, FLG=0x01, stored blocks (max 65535 bytes each), Adler-32
    let mut zlib = Vec::with_capacity(raw.len() + 64);
    zlib.push(0x78);
    zlib.push(0x01);
    let mut offset = 0usize;
    while offset < raw.len() {
        let chunk_len = (raw.len() - offset).min(65535);
        let is_last = offset + chunk_len >= raw.len();
        zlib.push(if is_last { 0x01 } else { 0x00 });
        let len16 = chunk_len as u16;
        zlib.extend_from_slice(&len16.to_le_bytes());
        zlib.extend_from_slice(&(!len16).to_le_bytes());
        zlib.extend_from_slice(&raw[offset..offset + chunk_len]);
        offset += chunk_len;
    }
    let adler = adler32(&raw);
    zlib.extend_from_slice(&adler.to_be_bytes());

    let mut png = Vec::with_capacity(zlib.len() + 128);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB
    write_png_chunk(&mut png, b"IHDR", &ihdr);
    write_png_chunk(&mut png, b"IDAT", &zlib);
    write_png_chunk(&mut png, b"IEND", &[]);
    png
}

fn write_png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let crc = crc32(kind, data);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn adler32(data: &[u8]) -> u32 {
    let (mut s1, mut s2) = (1u32, 0u32);
    for &b in data {
        s1 = (s1 + b as u32) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    (s2 << 16) | s1
}

fn crc32(kind: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in kind.iter().chain(data.iter()) {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn rgb_to_rgba_opaque(rgb: &[u8]) -> Vec<u8> {
    let px = rgb.len() / 3;
    let mut out = Vec::with_capacity(px * 4);
    for c in rgb.chunks_exact(3) {
        out.extend_from_slice(&[c[0], c[1], c[2], 255]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isolates_center_object_and_erases_corner_speck() {
        let (w, h) = (32u32, 32u32);
        let mut rgba = vec![255u8; (w * h * 4) as usize];
        // Center 10x10 orange block
        for y in 11..21 {
            for x in 11..21 {
                let i = (y * w + x) as usize * 4;
                rgba[i] = 240;
                rgba[i + 1] = 140;
                rgba[i + 2] = 40;
            }
        }
        // Corner 3x3 black clutter speck
        for y in 0..3 {
            for x in 0..3 {
                let i = (y * w + x) as usize * 4;
                rgba[i] = 10;
                rgba[i + 1] = 10;
                rgba[i + 2] = 10;
            }
        }
        let clean = isolate_primary_object_rgba(&rgba, w, h);
        // Corner speck erased to white
        assert_eq!(&clean[0..3], &[255, 255, 255]);
        // Center object preserved
        let ci = (15 * w + 15) as usize * 4;
        assert_eq!(&clean[ci..ci + 3], &[240, 140, 40]);
    }

    #[test]
    fn preserves_white_interior_and_inner_eyes() {
        let (w, h) = (40u32, 40u32);
        let mut rgba = vec![255u8; (w * h * 4) as usize];
        // Closed black outline box (simulates Boo silhouette around a white face)
        for y in 8..32 {
            for x in 8..32 {
                if y == 8 || y == 31 || x == 8 || x == 31 {
                    let i = (y * w + x) as usize * 4;
                    rgba[i] = 10;
                    rgba[i + 1] = 10;
                    rgba[i + 2] = 10;
                }
            }
        }
        // Disconnected black eye inside the white face
        for y in 16..20 {
            for x in 16..20 {
                let i = (y * w + x) as usize * 4;
                rgba[i] = 12;
                rgba[i + 1] = 12;
                rgba[i + 2] = 12;
            }
        }
        // Corner speck outside outline
        rgba[0] = 0;
        rgba[1] = 0;
        rgba[2] = 0;

        let clean = isolate_primary_object_rgba(&rgba, w, h);
        assert_eq!(&clean[0..3], &[255, 255, 255], "corner speck must be removed");
        let eye_idx = (18 * w + 18) as usize * 4;
        assert_eq!(&clean[eye_idx..eye_idx + 3], &[12, 12, 12], "inner eye must survive border flood-fill");
    }

    #[test]
    fn extracts_openai_content_and_strips_fences() {
        let json = r#"{"choices":[{"message":{"role":"assistant","content":"```clipen\nartboard(\"obj\", w=256, h=256)\ns1 = circle(50, at=(128, 128))\n```"}}]}"#;
        let raw = extract_openai_content(json).expect("extract content");
        let clean = strip_markdown_fences(&raw);
        assert!(clean.starts_with("artboard(\"obj\""));
        assert!(!clean.contains("```"));
    }

    #[test]
    fn encodes_valid_png_signature_and_base64() {
        let rgb = vec![128u8; 4 * 4 * 3];
        let png = encode_rgb_png(&rgb, 4, 4);
        assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        let b64 = base64_encode(&png);
        assert!(b64.starts_with("iVBORw0KGgo"));
    }
}
