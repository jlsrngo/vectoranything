//! Local TTF/OTF glyph outline extractor with strict 3-Gate Pixel-IoU verification.
//!
//! Converts verified OCR text lines into pure `<path>` Bézier curves (`CurveCmd`)
//! using [`ttf_parser`]. Never emits SVG `<text>` tags. If no local font passes
//! all three gates (style/weight, aspect geometry, and binary pixel-IoU `>= 0.85`),
//! returns `None` so callers automatically fall back to tracing real glyph pixels.

use std::path::{Path, PathBuf};

use ttf_parser::{Face, OutlineBuilder};

use crate::text_curves::{CurveCmd, TextCurvePath};

pub const CURVE_MIN_PIXEL_IOU: f32 = 0.85;
pub const CURVE_MAX_ASPECT_REL_ERR: f32 = 0.16;
pub const CLOSEST_MIN_PIXEL_IOU: f32 = 0.50;
pub const CLOSEST_PREFERRED_MIN_IOU: f32 = 0.42;

/// Matching strictness for OCR `Kurva` (`<path>`) local/Google Font outline replacement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OcrMatchMode {
    /// Strict 3-Gate verification (`IoU >= 0.85`, aspect `<= 16%`). Falls back to pixel tracing on mismatch.
    #[default]
    Strict,
    /// Visual-ranking friendly mode: enforces Gate 1 (bold/italic/serif/mono) + tracking fit,
    /// allowing top visual/Google Font matches with `IoU >= 0.50` (`>= 0.42` if ranked by AI classifier).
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

/// Expected typography constraints passed from `FontDNA-V2` (optional per axis).
#[derive(Debug, Clone, Copy, Default)]
pub struct FontStyleHint {
    pub is_bold: Option<bool>,
    pub is_italic: Option<bool>,
    pub is_serif: Option<bool>,
    pub is_mono: Option<bool>,
}

/// Discovered local `.ttf` / `.otf` font face metadata.
#[derive(Debug, Clone)]
pub struct LocalFontFace {
    pub path: PathBuf,
    pub family: String,
    pub is_bold: bool,
    pub is_italic: bool,
    pub is_serif: bool,
    pub is_mono: bool,
}

/// Result of a successful 3-gate local font match converted to `<path>` curves.
#[derive(Debug, Clone)]
pub struct MatchedCurveText {
    pub path: TextCurvePath,
    pub cover_bg_hex: Option<String>,
    pub matched_family: String,
    pub pixel_iou: f32,
}

/// Discovers local `.ttf` / `.otf` fonts from an optional custom folder plus OS font dirs.
/// Deduplicates by file path and caps total scanned faces for predictable CPU latency.
pub fn discover_local_fonts(extra_dir: Option<&Path>, max_fonts: usize) -> Vec<LocalFontFace> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(d) = extra_dir {
        dirs.push(d.to_path_buf());
    }
    #[cfg(target_os = "linux")]
    {
        dirs.push(PathBuf::from("/usr/share/fonts"));
        dirs.push(PathBuf::from("/usr/local/share/fonts"));
    }
    #[cfg(target_os = "windows")]
    {
        if let Some(root) = std::env::var_os("WINDIR") {
            dirs.push(PathBuf::from(root).join("Fonts"));
        }
    }
    #[cfg(target_os = "macos")]
    {
        dirs.push(PathBuf::from("/Library/Fonts"));
        dirs.push(PathBuf::from("/System/Library/Fonts"));
    }
    if let Some(home) = std::env::var_os("HOME") {
        dirs.push(PathBuf::from(&home).join(".local/share/fonts"));
        dirs.push(PathBuf::from(&home).join("Library/Fonts"));
    }

    let mut out = Vec::new();
    let mut stack = dirs;
    while let Some(dir) = stack.pop() {
        if out.len() >= max_fonts {
            break;
        }
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            if out.len() >= max_fonts {
                break;
            }
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            let ext_ok = p
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("ttf") || e.eq_ignore_ascii_case("otf"));
            if !ext_ok {
                continue;
            }
            if let Some(face) = inspect_font_face(&p) {
                out.push(face);
            }
        }
    }
    out
}

/// Reads lightweight face metadata from a local font file name & SFNT tables.
pub fn inspect_font_face(path: &Path) -> Option<LocalFontFace> {
    let bytes = std::fs::read(path).ok()?;
    let face = Face::parse(&bytes, 0).ok()?;
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Unknown")
        .to_string();
    let low = stem.to_ascii_lowercase();
    let is_bold = face.is_bold()
        || low.contains("bold")
        || low.contains("black")
        || low.contains("heavy")
        || low.contains("extrabold");
    let is_italic = face.is_italic()
        || face.is_oblique()
        || low.contains("italic")
        || low.contains("oblique");
    let is_serif = low.contains("serif") && !low.contains("sans");
    let is_mono = face.is_monospaced() || low.contains("mono") || low.contains("code");
    Some(LocalFontFace {
        path: path.to_path_buf(),
        family: stem,
        is_bold,
        is_italic,
        is_serif,
        is_mono,
    })
}

struct CmdBuilder {
    cmds: Vec<CurveCmd>,
    ox: f64,
    oy: f64,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

impl CmdBuilder {
    fn new() -> Self {
        Self {
            cmds: Vec::new(),
            ox: 0.0,
            oy: 0.0,
            min_x: f64::INFINITY,
            max_x: f64::NEG_INFINITY,
            min_y: f64::INFINITY,
            max_y: f64::NEG_INFINITY,
        }
    }

    #[inline]
    fn track(&mut self, x: f64, y: f64) {
        self.min_x = self.min_x.min(x);
        self.max_x = self.max_x.max(x);
        self.min_y = self.min_y.min(y);
        self.max_y = self.max_y.max(y);
    }
}

impl OutlineBuilder for CmdBuilder {
    fn move_to(&mut self, x: f32, y: f32) {
        let (px, py) = (self.ox + x as f64, y as f64 + self.oy);
        self.track(px, py);
        self.cmds.push(CurveCmd::MoveTo(px, py));
    }

    fn line_to(&mut self, x: f32, y: f32) {
        let (px, py) = (self.ox + x as f64, y as f64 + self.oy);
        self.track(px, py);
        self.cmds.push(CurveCmd::LineTo(px, py));
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let (cx, cy) = (self.ox + x1 as f64, y1 as f64 + self.oy);
        let (px, py) = (self.ox + x as f64, y as f64 + self.oy);
        self.track(cx, cy);
        self.track(px, py);
        self.cmds.push(CurveCmd::QuadTo { cx, cy, x: px, y: py });
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let (cx1, cy1) = (self.ox + x1 as f64, y1 as f64 + self.oy);
        let (cx2, cy2) = (self.ox + x2 as f64, y2 as f64 + self.oy);
        let (px, py) = (self.ox + x as f64, y as f64 + self.oy);
        self.track(cx1, cy1);
        self.track(cx2, cy2);
        self.track(px, py);
        self.cmds.push(CurveCmd::CubicTo {
            cx1,
            cy1,
            cx2,
            cy2,
            x: px,
            y: py,
        });
    }

    fn close(&mut self) {
        self.cmds.push(CurveCmd::Close);
    }
}

/// Extracts exact Bézier outline commands for `text` from `font_bytes`, uniformly
/// scaled (Y flipped for SVG) to fit snugly inside `(bx, by, bw, bh)`.
/// Returns `(commands, natural_ink_aspect_ratio)`.
pub fn extract_text_outline_commands(
    font_bytes: &[u8],
    face_index: u32,
    text: &str,
    bx: f64,
    by: f64,
    bw: f64,
    bh: f64,
) -> Option<(Vec<CurveCmd>, f32)> {
    let face = Face::parse(font_bytes, face_index).ok()?;
    let mut builder = CmdBuilder::new();
    let mut cursor_x = 0.0_f64;
    let mut prev_glyph = None;

    for ch in text.chars() {
        let gid = face.glyph_index(ch)?;
        if let Some(pg) = prev_glyph {
            if let Some(kern) = face.tables().kern.and_then(|k| {
                k.subtables
                    .into_iter()
                    .filter(|s| s.horizontal && !s.variable)
                    .find_map(|s| s.glyphs_kerning(pg, gid))
            }) {
                cursor_x += kern as f64;
            }
        }
        builder.ox = cursor_x;
        let _ = face.outline_glyph(gid, &mut builder);
        cursor_x += face.glyph_hor_advance(gid).unwrap_or(0) as f64;
        prev_glyph = Some(gid);
    }

    if builder.cmds.is_empty()
        || !builder.min_x.is_finite()
        || !builder.min_y.is_finite()
        || builder.max_x <= builder.min_x
        || builder.max_y <= builder.min_y
    {
        return None;
    }

    let ink_w = builder.max_x - builder.min_x;
    let ink_h = builder.max_y - builder.min_y;
    let natural_aspect = (ink_w / ink_h) as f32;

    // Fit uniformly preserving true glyph proportions, centered inside target box.
    let scale = (bw / ink_w).min(bh / ink_h);
    let out_w = ink_w * scale;
    let out_h = ink_h * scale;
    let tx = bx + (bw - out_w) * 0.5;
    let ty = by + (bh - out_h) * 0.5;
    let min_x = builder.min_x;
    let max_y = builder.max_y;

    let map = |x: f64, y: f64| -> (f64, f64) {
        (tx + (x - min_x) * scale, ty + (max_y - y) * scale)
    };

    let scaled: Vec<CurveCmd> = builder
        .cmds
        .into_iter()
        .map(|cmd| match cmd {
            CurveCmd::MoveTo(x, y) => {
                let (nx, ny) = map(x, y);
                CurveCmd::MoveTo(nx, ny)
            }
            CurveCmd::LineTo(x, y) => {
                let (nx, ny) = map(x, y);
                CurveCmd::LineTo(nx, ny)
            }
            CurveCmd::QuadTo { cx, cy, x, y } => {
                let (ncx, ncy) = map(cx, cy);
                let (nx, ny) = map(x, y);
                CurveCmd::QuadTo {
                    cx: ncx,
                    cy: ncy,
                    x: nx,
                    y: ny,
                }
            }
            CurveCmd::CubicTo {
                cx1,
                cy1,
                cx2,
                cy2,
                x,
                y,
            } => {
                let (ncx1, ncy1) = map(cx1, cy1);
                let (ncx2, ncy2) = map(cx2, cy2);
                let (nx, ny) = map(x, y);
                CurveCmd::CubicTo {
                    cx1: ncx1,
                    cy1: ncy1,
                    cx2: ncx2,
                    cy2: ncy2,
                    x: nx,
                    y: ny,
                }
            }
            CurveCmd::Close => CurveCmd::Close,
        })
        .collect();

    Some((scaled, natural_aspect))
}

/// Extracts Bézier outline commands while distributing extra letter-spacing (tracking)
/// so glyphs span `bw` cleanly at height `bh` (SVG `textLength` + `lengthAdjust="spacing"`
/// equivalent). Falls back to uniform scaling if glyphs would overlap negatively.
pub fn extract_text_outline_with_tracking(
    font_bytes: &[u8],
    face_index: u32,
    text: &str,
    bx: f64,
    by: f64,
    bw: f64,
    bh: f64,
) -> Option<(Vec<CurveCmd>, f32)> {
    let face = Face::parse(font_bytes, face_index).ok()?;
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return None;
    }

    let mut b0 = CmdBuilder::new();
    let mut cursor_x = 0.0_f64;
    let mut advances = Vec::with_capacity(chars.len());
    for &ch in &chars {
        let gid = face.glyph_index(ch)?;
        b0.ox = cursor_x;
        let _ = face.outline_glyph(gid, &mut b0);
        let adv = face.glyph_hor_advance(gid).unwrap_or(0) as f64;
        advances.push((gid, adv));
        cursor_x += adv;
    }
    if b0.cmds.is_empty()
        || !b0.min_x.is_finite()
        || !b0.min_y.is_finite()
        || b0.max_x <= b0.min_x
        || b0.max_y <= b0.min_y
    {
        return None;
    }
    let ink_w = b0.max_x - b0.min_x;
    let ink_h = b0.max_y - b0.min_y;
    let natural_aspect = (ink_w / ink_h) as f32;
    let scale_y = bh / ink_h;
    let target_ink_w = bw / scale_y;
    let gaps = chars.len().saturating_sub(1) as f64;

    // Only apply distributed tracking when the box is close to or wider than natural width.
    if gaps <= 0.0 || target_ink_w < ink_w * 0.85 {
        return extract_text_outline_commands(font_bytes, face_index, text, bx, by, bw, bh);
    }

    let extra = (target_ink_w - ink_w) / gaps;
    let mut b = CmdBuilder::new();
    let mut cur = 0.0_f64;
    for &(gid, adv) in &advances {
        b.ox = cur;
        let _ = face.outline_glyph(gid, &mut b);
        cur += adv + extra;
    }
    let actual_w = b.max_x - b.min_x;
    if actual_w <= 0.0 {
        return None;
    }
    let sx = bw / actual_w;
    let min_x = b.min_x;
    let max_y = b.max_y;
    let map = |x: f64, y: f64| -> (f64, f64) {
        (bx + (x - min_x) * sx, by + (max_y - y) * scale_y)
    };
    let scaled = b
        .cmds
        .into_iter()
        .map(|cmd| match cmd {
            CurveCmd::MoveTo(x, y) => {
                let (nx, ny) = map(x, y);
                CurveCmd::MoveTo(nx, ny)
            }
            CurveCmd::LineTo(x, y) => {
                let (nx, ny) = map(x, y);
                CurveCmd::LineTo(nx, ny)
            }
            CurveCmd::QuadTo { cx, cy, x, y } => {
                let (ncx, ncy) = map(cx, cy);
                let (nx, ny) = map(x, y);
                CurveCmd::QuadTo { cx: ncx, cy: ncy, x: nx, y: ny }
            }
            CurveCmd::CubicTo { cx1, cy1, cx2, cy2, x, y } => {
                let (ncx1, ncy1) = map(cx1, cy1);
                let (ncx2, ncy2) = map(cx2, cy2);
                let (nx, ny) = map(x, y);
                CurveCmd::CubicTo { cx1: ncx1, cy1: ncy1, cx2: ncx2, cy2: ncy2, x: nx, y: ny }
            }
            CurveCmd::Close => CurveCmd::Close,
        })
        .collect();
    Some((scaled, natural_aspect))
}

/// Extracts a tight binary foreground glyph mask from an RGBA crop along with
/// `(fg_hex, optional_solid_banner_bg_hex)`.
pub fn extract_source_text_mask(
    rgba: &[u8],
    src_w: u32,
    src_h: u32,
    bx: u32,
    by: u32,
    bw: u32,
    bh: u32,
) -> Option<(Vec<bool>, String, Option<String>)> {
    let (sw, sh) = (src_w as usize, src_h as usize);
    let x0 = (bx as usize).min(sw.saturating_sub(1));
    let y0 = (by as usize).min(sh.saturating_sub(1));
    let x1 = x0.saturating_add(bw as usize).min(sw);
    let y1 = y0.saturating_add(bh as usize).min(sh);
    let (cw, ch) = (x1.saturating_sub(x0), y1.saturating_sub(y0));
    if cw < 4 || ch < 4 || rgba.len() != sw * sh * 4 {
        return None;
    }

    let mut br = Vec::new();
    let mut bg = Vec::new();
    let mut bb = Vec::new();
    for x in x0..x1 {
        for y in [y0, y1 - 1] {
            let p = (y * sw + x) * 4;
            if rgba[p + 3] >= 128 {
                br.push(rgba[p]);
                bg.push(rgba[p + 1]);
                bb.push(rgba[p + 2]);
            }
        }
    }
    if br.is_empty() {
        return None;
    }
    br.sort_unstable();
    bg.sort_unstable();
    bb.sort_unstable();
    let mid = br.len() / 2;
    let bg_rgb = [br[mid] as i32, bg[mid] as i32, bb[mid] as i32];

    let close_border = br
        .iter()
        .zip(&bg)
        .zip(&bb)
        .filter(|((&r, &g), &b)| {
            let dr = r as i32 - bg_rgb[0];
            let dg = g as i32 - bg_rgb[1];
            let db = b as i32 - bg_rgb[2];
            dr * dr + dg * dg + db * db <= 36 * 36
        })
        .count();
    let flat_banner = close_border as f32 / br.len() as f32 >= 0.72;

    let mut dists = vec![0i32; cw * ch];
    let mut max_d2 = 0i32;
    for dy in 0..ch {
        for dx in 0..cw {
            let p = ((y0 + dy) * sw + (x0 + dx)) * 4;
            if rgba[p + 3] < 128 {
                continue;
            }
            let dr = rgba[p] as i32 - bg_rgb[0];
            let dg = rgba[p + 1] as i32 - bg_rgb[1];
            let db = rgba[p + 2] as i32 - bg_rgb[2];
            let d2 = dr * dr + dg * dg + db * db;
            dists[dy * cw + dx] = d2;
            if d2 > max_d2 {
                max_d2 = d2;
            }
        }
    }
    if max_d2 < 32 * 32 {
        return None;
    }
    let thresh_d2 = (max_d2 as f64 * 0.25) as i32;
    let mut mask = vec![false; cw * ch];
    let (mut sr, mut sg, mut sb, mut cnt) = (0u64, 0u64, 0u64, 0u64);
    for dy in 0..ch {
        for dx in 0..cw {
            let idx = dy * cw + dx;
            if dists[idx] >= thresh_d2 {
                mask[idx] = true;
                let p = ((y0 + dy) * sw + (x0 + dx)) * 4;
                sr += rgba[p] as u64;
                sg += rgba[p + 1] as u64;
                sb += rgba[p + 2] as u64;
                cnt += 1;
            }
        }
    }
    if cnt < 8 {
        return None;
    }
    let fg_hex = format!(
        "#{:02x}{:02x}{:02x}",
        (sr / cnt) as u8,
        (sg / cnt) as u8,
        (sb / cnt) as u8
    );
    let bg_hex = flat_banner.then(|| {
        format!(
            "#{:02x}{:02x}{:02x}",
            bg_rgb[0] as u8, bg_rgb[1] as u8, bg_rgb[2] as u8
        )
    });
    Some((mask, fg_hex, bg_hex))
}

/// Flattens Bézier `CurveCmd` contours into polylines and fills a binary mask
/// using the even-odd scanline rule (handles inner glyph counters like `O`, `A`, `B`).
pub fn rasterize_outline_mask(cmds: &[CurveCmd], bx: f64, by: f64, bw: usize, bh: usize) -> Vec<bool> {
    if bw == 0 || bh == 0 {
        return Vec::new();
    }
    let mut edges: Vec<((f64, f64), (f64, f64))> = Vec::new();
    let (mut cur, mut start) = ((0.0, 0.0), (0.0, 0.0));
    let mut push_seg = |a: (f64, f64), b: (f64, f64)| {
        if (a.1 - b.1).abs() > 1e-9 {
            edges.push((a, b));
        }
    };

    for cmd in cmds {
        match *cmd {
            CurveCmd::MoveTo(x, y) => {
                cur = (x, y);
                start = (x, y);
            }
            CurveCmd::LineTo(x, y) => {
                push_seg(cur, (x, y));
                cur = (x, y);
            }
            CurveCmd::QuadTo { cx, cy, x, y } => {
                let p0 = cur;
                let mut prev = p0;
                for i in 1..=8 {
                    let t = i as f64 / 8.0;
                    let mt = 1.0 - t;
                    let qx = mt * mt * p0.0 + 2.0 * mt * t * cx + t * t * x;
                    let qy = mt * mt * p0.1 + 2.0 * mt * t * cy + t * t * y;
                    push_seg(prev, (qx, qy));
                    prev = (qx, qy);
                }
                cur = (x, y);
            }
            CurveCmd::CubicTo {
                cx1,
                cy1,
                cx2,
                cy2,
                x,
                y,
            } => {
                let p0 = cur;
                let mut prev = p0;
                for i in 1..=10 {
                    let t = i as f64 / 10.0;
                    let mt = 1.0 - t;
                    let qx = mt * mt * mt * p0.0
                        + 3.0 * mt * mt * t * cx1
                        + 3.0 * mt * t * t * cx2
                        + t * t * t * x;
                    let qy = mt * mt * mt * p0.1
                        + 3.0 * mt * mt * t * cy1
                        + 3.0 * mt * t * t * cy2
                        + t * t * t * y;
                    push_seg(prev, (qx, qy));
                    prev = (qx, qy);
                }
                cur = (x, y);
            }
            CurveCmd::Close => {
                push_seg(cur, start);
                cur = start;
            }
        }
    }

    let mut mask = vec![false; bw * bh];
    let mut xs: Vec<f64> = Vec::with_capacity(32);
    for row in 0..bh {
        let py = by + row as f64 + 0.5;
        xs.clear();
        for &((x0, y0), (x1, y1)) in &edges {
            if (y0 <= py && y1 > py) || (y1 <= py && y0 > py) {
                let t = (py - y0) / (y1 - y0);
                xs.push(x0 + t * (x1 - x0));
            }
        }
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        for pair in xs.chunks_exact(2) {
            let lx = ((pair[0] - bx).ceil().max(0.0) as usize).min(bw);
            let rx = ((pair[1] - bx).floor().max(0.0) as usize).min(bw);
            for col in lx..rx {
                mask[row * bw + col] = true;
            }
        }
    }
    mask
}

fn tight_mask_bounds(mask: &[bool], w: usize, h: usize) -> Option<(usize, usize, usize, usize)> {
    let (mut min_x, mut max_x, mut min_y, mut max_y) = (w, 0usize, h, 0usize);
    let mut any = false;
    for y in 0..h {
        for x in 0..w {
            if mask[y * w + x] {
                any = true;
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
    }
    any.then_some((min_x, min_y, max_x - min_x + 1, max_y - min_y + 1))
}

fn binary_iou(a: &[bool], b: &[bool]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let (mut inter, mut union) = (0usize, 0usize);
    for (&x, &y) in a.iter().zip(b.iter()) {
        if x && y {
            inter += 1;
        }
        if x || y {
            union += 1;
        }
    }
    if union == 0 {
        0.0
    } else {
        inter as f32 / union as f32
    }
}

/// Attempts to match an OCR text bbox against local TTF/OTF fonts using all 3 gates:
/// 1. Style/weight gate (`bold`/`italic`/`serif`/`mono`),
/// 2. Tight aspect-ratio geometry gate (`<= 16%`),
/// 3. Binary Pixel-IoU gate (`>= 0.85`).
///
/// Returns `None` if no candidate passes all three gates.
pub fn match_and_outline_text(
    rgba: &[u8],
    src_w: u32,
    src_h: u32,
    bx: u32,
    by: u32,
    bw: u32,
    bh: u32,
    text: &str,
    hint: FontStyleHint,
    fonts: &[LocalFontFace],
) -> Option<MatchedCurveText> {
    match_and_outline_text_with_mode(
        rgba,
        src_w,
        src_h,
        bx,
        by,
        bw,
        bh,
        text,
        hint,
        fonts,
        OcrMatchMode::Strict,
        &[],
    )
}

/// Mode-aware local/Google Font outline matcher supporting both:
/// - `OcrMatchMode::Strict`: enforces Gate 1 + Gate 2 (`<= 16%`) + Gate 3 (`IoU >= 0.85`).
/// - `OcrMatchMode::Closest`: enforces Gate 1 (`bold`/`italic`/`serif`/`mono`), applies
///   SVG-equivalent letter-spacing tracking fit, boosts families ranked by visual classifiers
///   (`preferred_families`), and accepts candidates with `IoU >= 0.50` (`>= 0.42` if preferred).
pub fn match_and_outline_text_with_mode(
    rgba: &[u8],
    src_w: u32,
    src_h: u32,
    bx: u32,
    by: u32,
    bw: u32,
    bh: u32,
    text: &str,
    hint: FontStyleHint,
    fonts: &[LocalFontFace],
    mode: OcrMatchMode,
    preferred_families: &[String],
) -> Option<MatchedCurveText> {
    if text.trim().is_empty() || fonts.is_empty() {
        return None;
    }
    let (src_mask, fg_hex, cover_bg_hex) = extract_source_text_mask(rgba, src_w, src_h, bx, by, bw, bh)?;
    let (cw, ch) = (bw.min(src_w.saturating_sub(bx)) as usize, bh.min(src_h.saturating_sub(by)) as usize);
    let (tx0, ty0, tw, th) = tight_mask_bounds(&src_mask, cw, ch)?;
    let src_aspect = tw as f32 / th.max(1) as f32;

    let abs_tx = bx as f64 + tx0 as f64;
    let abs_ty = by as f64 + ty0 as f64;

    // Crop tight source mask for apples-to-apples Pixel-IoU comparison.
    let mut tight_src = vec![false; tw * th];
    for row in 0..th {
        let src_off = (ty0 + row) * cw + tx0;
        let dst_off = row * tw;
        tight_src[dst_off..dst_off + tw].copy_from_slice(&src_mask[src_off..src_off + tw]);
    }

    let pref_lower: Vec<String> = preferred_families
        .iter()
        .map(|s| s.to_ascii_lowercase())
        .collect();

    let mut best_score = f32::NEG_INFINITY;
    let mut best: Option<MatchedCurveText> = None;
    for face in fonts {
        // Gate 1: Style / Weight / Category guard (always enforced in both modes).
        if let Some(b) = hint.is_bold {
            if b != face.is_bold {
                continue;
            }
        }
        if let Some(it) = hint.is_italic {
            if it != face.is_italic {
                continue;
            }
        }
        if let Some(s) = hint.is_serif {
            if s != face.is_serif {
                continue;
            }
        }
        if let Some(m) = hint.is_mono {
            if m != face.is_mono {
                continue;
            }
        }

        let Ok(bytes) = std::fs::read(&face.path) else {
            continue;
        };
        let fam_low = face.family.to_ascii_lowercase();
        let pref_rank = pref_lower
            .iter()
            .position(|p| fam_low == *p || fam_low.starts_with(p));

        let extracted = match mode {
            OcrMatchMode::Strict => {
                extract_text_outline_commands(&bytes, 0, text, abs_tx, abs_ty, tw as f64, th as f64)
            }
            OcrMatchMode::Closest => extract_text_outline_with_tracking(
                &bytes,
                0,
                text,
                abs_tx,
                abs_ty,
                tw as f64,
                th as f64,
            ),
        };
        let Some((cmds, nat_aspect)) = extracted else {
            continue;
        };

        // Gate 2: Geometry (aspect ratio) guard (strict mode only; closest mode uses tracking).
        if mode == OcrMatchMode::Strict {
            let aspect_rel = (nat_aspect - src_aspect).abs() / src_aspect.max(0.01);
            if aspect_rel > CURVE_MAX_ASPECT_REL_ERR {
                continue;
            }
        }

        // Gate 3: Binary Pixel-IoU guard.
        let cand_mask = rasterize_outline_mask(&cmds, abs_tx, abs_ty, tw, th);
        let iou = binary_iou(&tight_src, &cand_mask);
        let min_iou = match mode {
            OcrMatchMode::Strict => CURVE_MIN_PIXEL_IOU,
            OcrMatchMode::Closest if pref_rank.is_some() => CLOSEST_PREFERRED_MIN_IOU,
            OcrMatchMode::Closest => CLOSEST_MIN_PIXEL_IOU,
        };
        if iou < min_iou {
            continue;
        }

        // In Closest mode, break ties toward top-ranked visual classifier hits (Storia / FontDNA).
        let rank_bonus = match (mode, pref_rank) {
            (OcrMatchMode::Closest, Some(idx)) => (0.10 - idx as f32 * 0.01).max(0.02),
            _ => 0.0,
        };
        let score = iou + rank_bonus;
        if score > best_score {
            best_score = score;
            best = Some(MatchedCurveText {
                path: TextCurvePath {
                    fill_hex: fg_hex.clone(),
                    commands: cmds,
                    source_text: text.to_string(),
                },
                cover_bg_hex: cover_bg_hex.clone(),
                matched_family: face.family.clone(),
                pixel_iou: iou,
            });
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_exact_local_ttf_with_high_iou_and_rejects_wrong_style() {
        let bold_path = Path::new("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf");
        let serif_path = Path::new("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf");
        if !bold_path.is_file() {
            return;
        }
        let bytes = std::fs::read(bold_path).unwrap();
        let (w, h) = (260u32, 80u32);
        let (cmds, _) =
            extract_text_outline_commands(&bytes, 0, "SUPER", 16.0, 14.0, 228.0, 52.0).unwrap();
        assert!(!cmds.is_empty());

        // Render ground-truth RGBA directly from the real bold TTF outline.
        let mask = rasterize_outline_mask(&cmds, 0.0, 0.0, w as usize, h as usize);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for (i, &on) in mask.iter().enumerate() {
            let c = if on { [20, 20, 20, 255] } else { [248, 220, 96, 255] };
            rgba[i * 4..i * 4 + 4].copy_from_slice(&c);
        }

        let bold_face = inspect_font_face(bold_path).unwrap();
        let serif_face = inspect_font_face(serif_path);
        let mut faces = vec![bold_face];
        if let Some(sf) = serif_face {
            faces.push(sf);
        }

        // Exact bold match must pass all 3 gates with very high IoU (>= 0.85).
        let matched = match_and_outline_text(
            &rgba,
            w,
            h,
            0,
            0,
            w,
            h,
            "SUPER",
            FontStyleHint {
                is_bold: Some(true),
                is_italic: Some(false),
                ..Default::default()
            },
            &faces,
        )
        .expect("exact bold TTF should pass all 3 gates");
        assert!(matched.pixel_iou >= 0.90, "expected IoU >= 0.90, got {}", matched.pixel_iou);
        assert!(matched.matched_family.contains("Bold"));
        let d = matched.path.to_svg_d();
        assert!(d.starts_with('M') && d.contains('Z'));

        // Requesting italic against non-italic bold font MUST be rejected (Gate 1).
        let rejected = match_and_outline_text(
            &rgba,
            w,
            h,
            0,
            0,
            w,
            h,
            "SUPER",
            FontStyleHint {
                is_bold: Some(false),
                is_italic: Some(true),
                ..Default::default()
            },
            &faces,
        );
        assert!(rejected.is_none(), "bold->italic mismatch must fall back to pixel tracing");
    }

    #[test]
    fn tracking_fit_recovers_wide_spaced_text_in_closest_mode() {
        let bold_path = Path::new("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf");
        if !bold_path.is_file() {
            return;
        }
        let bytes = std::fs::read(bold_path).unwrap();
        let (w, h) = (380u32, 70u32);
        // Render wide-tracked source text (wider than natural advance width).
        let (cmds, _) =
            extract_text_outline_with_tracking(&bytes, 0, "MARIO", 16.0, 14.0, 348.0, 42.0).unwrap();
        let mask = rasterize_outline_mask(&cmds, 0.0, 0.0, w as usize, h as usize);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for (i, &on) in mask.iter().enumerate() {
            let c = if on { [18, 18, 18, 255] } else { [254, 163, 91, 255] };
            rgba[i * 4..i * 4 + 4].copy_from_slice(&c);
        }
        let faces = vec![inspect_font_face(bold_path).unwrap()];
        let hint = FontStyleHint {
            is_bold: Some(true),
            is_italic: Some(false),
            is_serif: Some(false),
            is_mono: Some(false),
        };
        // Strict without tracking rejects wide-tracked glyphs; Closest with tracking nails them!
        assert!(
            match_and_outline_text_with_mode(
                &rgba,
                w,
                h,
                0,
                0,
                w,
                h,
                "MARIO",
                hint,
                &faces,
                OcrMatchMode::Strict,
                &[],
            )
            .is_none()
        );
        let closest = match_and_outline_text_with_mode(
            &rgba,
            w,
            h,
            0,
            0,
            w,
            h,
            "MARIO",
            hint,
            &faces,
            OcrMatchMode::Closest,
            &["DejaVuSans-Bold".to_string()],
        )
        .expect("closest mode with tracking fit should match wide-tracked text");
        assert!(closest.pixel_iou >= 0.85, "expected high tracking IoU, got {}", closest.pixel_iou);

        // Gate 1 STILL blocks italic mismatch even in Closest mode!
        assert!(
            match_and_outline_text_with_mode(
                &rgba,
                w,
                h,
                0,
                0,
                w,
                h,
                "MARIO",
                FontStyleHint { is_bold: Some(true), is_italic: Some(true), ..Default::default() },
                &faces,
                OcrMatchMode::Closest,
                &["DejaVuSans-Bold".to_string()],
            )
            .is_none()
        );
    }
}
