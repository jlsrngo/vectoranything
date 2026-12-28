//! Diagnostic CLI for real target streetwear/comic illustrations in `samples/target/`.
//!
//! Runs the pure-math Region Map analyzer (saving color-coded overlays) and traces each
//! image across `Ilustrasi`, `Ilustrasi (remove_bg)`, and `SablonGrunge` presets, reporting
//! SVG size, path/node explosion, micro/halftone path count, paper-leak count, and timing.
//!
//! Usage:
//!   cargo run --release -p tracer --example target_diag

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use image::{RgbaImage};
use tracer::{
    KernelConfig, PerceptionBundle, Preset, RegionKind, TraceSettings, analyze_regions,
    inspect_svg_stats, parse_hex, trace_rgba_with_options, trace_with_kernel,
};

fn is_paper_color(hex: &str) -> bool {
    let Some([r, g, b]) = parse_hex(hex) else {
        return false;
    };
    let luma = 0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32;
    let chroma = r.max(g).max(b) - r.min(g).min(b);
    luma >= 215.0 && chroma <= 20
}

fn extract_attr<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let pat = format!("{name}=\"");
    let idx = tag.find(&pat)? + pat.len();
    let rest = &tag[idx..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

/// Computes an approximate bounding box `(width, height)` from SVG path `d` commands
/// (`M`/`L`/`C`/`Q`/`H`/`V` absolute, plus relative tracking for safety).
fn approx_path_bbox(d: &str) -> Option<(f64, f64)> {
    let bytes = d.as_bytes();
    let mut i = 0usize;
    let mut cmd = b'M';
    let (mut cx, mut cy) = (0.0f64, 0.0f64);
    let (mut sx, mut sy) = (0.0f64, 0.0f64);
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut any = false;

    let mut include = |x: f64, y: f64| {
        if x.is_finite() && y.is_finite() {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
            any = true;
        }
    };

    let skip_ws_comma = |idx: &mut usize| {
        while *idx < bytes.len()
            && (bytes[*idx].is_ascii_whitespace() || bytes[*idx] == b',')
        {
            *idx += 1;
        }
    };

    let read_num = |idx: &mut usize| -> Option<f64> {
        skip_ws_comma(idx);
        let start = *idx;
        if *idx < bytes.len() && (bytes[*idx] == b'-' || bytes[*idx] == b'+') {
            *idx += 1;
        }
        let mut saw_digit = false;
        while *idx < bytes.len() && bytes[*idx].is_ascii_digit() {
            *idx += 1;
            saw_digit = true;
        }
        if *idx < bytes.len() && bytes[*idx] == b'.' {
            *idx += 1;
            while *idx < bytes.len() && bytes[*idx].is_ascii_digit() {
                *idx += 1;
                saw_digit = true;
            }
        }
        if !saw_digit {
            *idx = start;
            return None;
        }
        if *idx < bytes.len() && (bytes[*idx] == b'e' || bytes[*idx] == b'E') {
            let exp_start = *idx;
            *idx += 1;
            if *idx < bytes.len() && (bytes[*idx] == b'-' || bytes[*idx] == b'+') {
                *idx += 1;
            }
            let mut exp_digit = false;
            while *idx < bytes.len() && bytes[*idx].is_ascii_digit() {
                *idx += 1;
                exp_digit = true;
            }
            if !exp_digit {
                *idx = exp_start;
            }
        }
        std::str::from_utf8(&bytes[start..*idx]).ok()?.parse::<f64>().ok()
    };

    while i < bytes.len() {
        skip_ws_comma(&mut i);
        if i >= bytes.len() {
            break;
        }
        if bytes[i].is_ascii_alphabetic() {
            cmd = bytes[i];
            i += 1;
        }
        match cmd {
            b'M' => {
                let (Some(x), Some(y)) = (read_num(&mut i), read_num(&mut i)) else { break };
                cx = x;
                cy = y;
                sx = x;
                sy = y;
                include(cx, cy);
                cmd = b'L';
            }
            b'm' => {
                let (Some(dx), Some(dy)) = (read_num(&mut i), read_num(&mut i)) else { break };
                cx += dx;
                cy += dy;
                sx = cx;
                sy = cy;
                include(cx, cy);
                cmd = b'l';
            }
            b'L' => {
                let (Some(x), Some(y)) = (read_num(&mut i), read_num(&mut i)) else { break };
                cx = x;
                cy = y;
                include(cx, cy);
            }
            b'l' => {
                let (Some(dx), Some(dy)) = (read_num(&mut i), read_num(&mut i)) else { break };
                cx += dx;
                cy += dy;
                include(cx, cy);
            }
            b'H' => {
                let Some(x) = read_num(&mut i) else { break };
                cx = x;
                include(cx, cy);
            }
            b'h' => {
                let Some(dx) = read_num(&mut i) else { break };
                cx += dx;
                include(cx, cy);
            }
            b'V' => {
                let Some(y) = read_num(&mut i) else { break };
                cy = y;
                include(cx, cy);
            }
            b'v' => {
                let Some(dy) = read_num(&mut i) else { break };
                cy += dy;
                include(cx, cy);
            }
            b'C' => {
                let (Some(x1), Some(y1), Some(x2), Some(y2), Some(x), Some(y)) = (
                    read_num(&mut i),
                    read_num(&mut i),
                    read_num(&mut i),
                    read_num(&mut i),
                    read_num(&mut i),
                    read_num(&mut i),
                ) else {
                    break;
                };
                include(x1, y1);
                include(x2, y2);
                include(x, y);
                cx = x;
                cy = y;
            }
            b'c' => {
                let (Some(dx1), Some(dy1), Some(dx2), Some(dy2), Some(dx), Some(dy)) = (
                    read_num(&mut i),
                    read_num(&mut i),
                    read_num(&mut i),
                    read_num(&mut i),
                    read_num(&mut i),
                    read_num(&mut i),
                ) else {
                    break;
                };
                include(cx + dx1, cy + dy1);
                include(cx + dx2, cy + dy2);
                cx += dx;
                cy += dy;
                include(cx, cy);
            }
            b'Q' => {
                let (Some(x1), Some(y1), Some(x), Some(y)) = (
                    read_num(&mut i),
                    read_num(&mut i),
                    read_num(&mut i),
                    read_num(&mut i),
                ) else {
                    break;
                };
                include(x1, y1);
                include(x, y);
                cx = x;
                cy = y;
            }
            b'q' => {
                let (Some(dx1), Some(dy1), Some(dx), Some(dy)) = (
                    read_num(&mut i),
                    read_num(&mut i),
                    read_num(&mut i),
                    read_num(&mut i),
                ) else {
                    break;
                };
                include(cx + dx1, cy + dy1);
                cx += dx;
                cy += dy;
                include(cx, cy);
            }
            b'S' | b'T' => {
                let (Some(_), Some(_)) = (read_num(&mut i), read_num(&mut i)) else { break };
                if cmd == b'S' {
                    let (Some(x), Some(y)) = (read_num(&mut i), read_num(&mut i)) else { break };
                    cx = x;
                    cy = y;
                    include(cx, cy);
                }
            }
            b'Z' | b'z' => {
                cx = sx;
                cy = sy;
            }
            _ => {
                // Skip unknown command arguments until next alpha.
                while i < bytes.len() && !bytes[i].is_ascii_alphabetic() {
                    i += 1;
                }
            }
        }
    }

    any.then_some(((max_x - min_x).max(0.0), (max_y - min_y).max(0.0)))
}

struct SvgAudit {
    paper_leak_paths: usize,
    micro_dot_paths: usize,
    subpath_count: usize,
}

fn audit_svg_paths(svg: &str) -> SvgAudit {
    let mut paper_leak_paths = 0usize;
    let mut micro_dot_paths = 0usize;
    let mut subpath_count = 0usize;
    let mut rest = svg;
    while let Some(pos) = rest.find("<path ") {
        let after = &rest[pos..];
        let Some(end) = after.find('>') else { break };
        let tag = &after[..=end];
        if let Some(fill) = extract_attr(tag, "fill") {
            if fill.starts_with('#') && is_paper_color(fill) {
                paper_leak_paths += 1;
            }
        }
        if let Some(d) = extract_attr(tag, "d") {
            subpath_count += d.bytes().filter(|&b| b == b'M' || b == b'm').count();
            if let Some((bw, bh)) = approx_path_bbox(d) {
                if bw.max(bh) <= 12.0 {
                    micro_dot_paths += 1;
                }
            }
        }
        rest = &after[end + 1..];
    }
    SvgAudit {
        paper_leak_paths,
        micro_dot_paths,
        subpath_count,
    }
}

fn collect_targets(dir: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let Ok(entries) = fs::read_dir(dir) else {
        return files;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let ext = p
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if matches!(ext.as_str(), "jpg" | "jpeg" | "png") {
            files.push(p);
        }
    }
    files.sort();
    files
}

fn main() {
    let target_dir = Path::new("samples/target");
    let out_dir = Path::new("samples/out");
    fs::create_dir_all(out_dir).expect("create samples/out");

    let files = collect_targets(target_dir);
    assert!(!files.is_empty(), "no images found in samples/target");

    let mut md = String::new();
    md.push_str("# Target Streetwear / Comic Illustration Diagnostic Report\n\n");
    md.push_str("Color legend for `*_regions.png` overlays:\n");
    md.push_str("- `BgPaper` (abu tipis), `FlatFill` (hijau-cyan), `InkOutline` (biru tua), ");
    md.push_str("`Halftone` (magenta terang), `Hatching` (oranye), `DetailText` (kuning).\n\n");

    for path in &files {
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("img");
        let decoded = image::open(path).expect("decode target image").to_rgba8();
        let (w, h) = (decoded.width(), decoded.height());
        let rgba = decoded.into_raw();

        let t_reg = Instant::now();
        let rmap = analyze_regions(&rgba, w, h);
        let reg_ms = t_reg.elapsed().as_secs_f64() * 1000.0;
        let sum = rmap.summary();

        let overlay = rmap.render_overlay_rgba(&rgba, 0.45);
        let overlay_path = out_dir.join(format!("{stem}_regions.png"));
        let overlay_img = RgbaImage::from_raw(w, h, overlay).expect("overlay rgba");
        overlay_img.save(&overlay_path).expect("save overlay png");

        md.push_str(&format!("## `{stem}` ({w}×{h} px)\n\n"));
        md.push_str(&format!(
            "- Region Map: `{}×{}` tile ({} total), analisis `{reg_ms:.1} ms`\n",
            rmap.cols, rmap.rows, sum.total_tiles
        ));
        md.push_str(&format!(
            "- Flags: `paper_texture={}`, `halftone={}`, `hatching={}`\n",
            sum.has_paper_texture, sum.has_halftone, sum.has_hatching
        ));
        md.push_str("- Distribusi region: ");
        let dist: Vec<String> = RegionKind::ALL
            .iter()
            .map(|k| format!("{} `{:.1}%` ({})", k.label(), sum.pct[*k as usize], sum.counts[*k as usize]))
            .collect();
        md.push_str(&dist.join(", "));
        md.push_str("\n\n");

        md.push_str("| Preset | Waktu | Ukuran SVG | Paths | Subpaths | Nodes | Garis / Kurva | Warna | Paper Leak | Micro ≤12px |\n");
        md.push_str("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");

        let configs: [(&str, TraceSettings, tracer::TraceOptions); 3] = [
            ("ilustrasi", Preset::Ilustrasi.settings(), Preset::Ilustrasi.options()),
            (
                "ilustrasi_nobg",
                TraceSettings {
                    remove_bg: true,
                    ..Preset::Ilustrasi.settings()
                },
                Preset::Ilustrasi.options(),
            ),
            ("sablon", Preset::SablonGrunge.settings(), Preset::SablonGrunge.options()),
        ];

        for (tag, settings, opts) in configs {
            let t0 = Instant::now();
            match trace_rgba_with_options(&rgba, w, h, settings, &opts) {
                Ok(out) => {
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let svg_path = out_dir.join(format!("{stem}_{tag}.svg"));
                    fs::write(&svg_path, &out.svg).expect("write svg");
                    let st = inspect_svg_stats(&out.svg);
                    let aud = audit_svg_paths(&out.svg);
                    let kb = out.svg.len() as f64 / 1024.0;
                    md.push_str(&format!(
                        "| `{tag}` | {ms:.0} ms | {kb:.1} KB | {} | {} | {} | {} / {} | {} | {} | {} |\n",
                        st.paths_before,
                        aud.subpath_count,
                        st.nodes,
                        st.line_segments,
                        st.curve_segments,
                        st.unique_colors_before,
                        aud.paper_leak_paths,
                        aud.micro_dot_paths
                    ));
                }
                Err(err) => {
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    md.push_str(&format!("| `{tag}` | {ms:.0} ms | ERROR: {err} | - | - | - | - | - | - | - |\n"));
                }
            }
        }

        // Benchmark pure-math Region-Aware Kernel (border-connected BgPaper normalization + gated hatching).
        let kcfg = KernelConfig {
            base_settings: TraceSettings {
                remove_bg: true,
                ..Preset::Ilustrasi.settings()
            },
            base_options: Preset::Ilustrasi.options(),
            ..KernelConfig::default()
        };
        let tk0 = Instant::now();
        match trace_with_kernel(&rgba, w, h, &PerceptionBundle::default(), &kcfg) {
            Ok(kout) => {
                let ms = tk0.elapsed().as_secs_f64() * 1000.0;
                let svg_path = out_dir.join(format!("{stem}_kernel.svg"));
                fs::write(&svg_path, &kout.trace.svg).expect("write kernel svg");
                let st = inspect_svg_stats(&kout.trace.svg);
                let aud = audit_svg_paths(&kout.trace.svg);
                let kb = kout.trace.svg.len() as f64 / 1024.0;
                md.push_str(&format!(
                    "| `kernel_pure_math` | {ms:.0} ms | {kb:.1} KB | {} | {} | {} | {} / {} | {} | {} | {} |\n",
                    st.paths_before,
                    aud.subpath_count,
                    st.nodes,
                    st.line_segments,
                    st.curve_segments,
                    st.unique_colors_before,
                    aud.paper_leak_paths,
                    aud.micro_dot_paths
                ));
                md.push_str(&format!(
                    "\n_Kernel meta:_ paper_cleaned=`{}` px, hatching_strokes=`{}`, halftone_dots=`{}`, object_groups=`{}`\n",
                    kout.paper_pixels_cleaned,
                    kout.hatching_strokes,
                    kout.halftone_dots,
                    kout.object_groups
                ));
            }
            Err(err) => {
                let ms = tk0.elapsed().as_secs_f64() * 1000.0;
                md.push_str(&format!("| `kernel_pure_math` | {ms:.0} ms | ERROR: {err} | - | - | - | - | - | - | - |\n"));
            }
        }
        md.push('\n');
    }

    let report_path = out_dir.join("diag_report.md");
    fs::write(&report_path, &md).expect("write diag_report.md");
    print!("{md}");
    eprintln!("Saved diagnostic report to {}", report_path.display());
}
