//! Real ONNX Perception -> Rust Kernel benchmark on `samples/target/` illustrations.
//!
//! Tests the locally installed ONNX perception models (`BiRefNet_lite`, `SCUNet`, `EdgeSAM`)
//! chained into `tracer::trace_with_kernel`, comparing against Baseline and Pure-Math Kernel.
//!
//! Usage:
//!   cargo run --release -p enhance --features onnx --example perception_bench

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use enhance::{Enhancer, ModelKind};
use image::{GrayImage, RgbaImage};
use tracer::{
    KernelConfig, ObjectMask, PerceptionBundle, Preset, TraceSettings, inspect_svg_stats,
    parse_hex, trace_rgba_with_options, trace_with_kernel,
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

fn approx_path_bbox(d: &str) -> Option<(f64, f64)> {
    let bytes = d.as_bytes();
    let mut i = 0usize;
    let mut nums = Vec::new();
    while i < bytes.len() {
        while i < bytes.len()
            && !(bytes[i].is_ascii_digit() || bytes[i] == b'-' || bytes[i] == b'+')
        {
            i += 1;
        }
        let s = i;
        if i < bytes.len() && (bytes[i] == b'-' || bytes[i] == b'+') {
            i += 1;
        }
        let mut saw = false;
        while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
            if bytes[i].is_ascii_digit() {
                saw = true;
            }
            i += 1;
        }
        if saw {
            if let Ok(tok) = std::str::from_utf8(&bytes[s..i]) {
                if let Ok(v) = tok.parse::<f64>() {
                    if v.is_finite() {
                        nums.push(v);
                    }
                }
            }
        } else if i == s {
            i += 1;
        }
    }
    if nums.len() < 2 {
        return None;
    }
    let (mut mx0, mut mx1, mut my0, mut my1) =
        (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for pair in nums.chunks_exact(2) {
        mx0 = mx0.min(pair[0]);
        mx1 = mx1.max(pair[0]);
        my0 = my0.min(pair[1]);
        my1 = my1.max(pair[1]);
    }
    Some(((mx1 - mx0).max(0.0), (my1 - my0).max(0.0)))
}

fn audit_svg(svg: &str) -> (usize, usize) {
    let mut paper_leaks = 0usize;
    let mut micro_paths = 0usize;
    let mut rest = svg;
    while let Some(pos) = rest.find("<path ") {
        let after = &rest[pos..];
        let Some(end) = after.find('>') else { break };
        let tag = &after[..=end];
        if let Some(fill) = extract_attr(tag, "fill") {
            if fill.starts_with('#') && is_paper_color(fill) {
                paper_leaks += 1;
            }
        }
        if let Some(d) = extract_attr(tag, "d") {
            if let Some((bw, bh)) = approx_path_bbox(d) {
                if bw.max(bh) <= 12.0 {
                    micro_paths += 1;
                }
            }
        }
        rest = &after[end + 1..];
    }
    (paper_leaks, micro_paths)
}

fn collect_targets(dir: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let Ok(entries) = fs::read_dir(dir) else {
        return files;
    };
    for e in entries.flatten() {
        let p = e.path();
        if !p.is_file() {
            continue;
        }
        let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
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

    let enhancer = Enhancer::default();
    let mut md = String::new();
    md.push_str("# Real ONNX Perception → Rust Kernel Benchmark\n\n");
    md.push_str(&format!("- Models dir: `{}`\n", enhancer.models_dir.display()));
    for k in [
        ModelKind::RemoveBg,
        ModelKind::DeGrain,
        ModelKind::ObjectSeg,
        ModelKind::DeHalftone,
        ModelKind::RegionSeg,
    ] {
        let p = enhancer.model_path(k);
        md.push_str(&format!("- `{:?}`: `{}` (exists={})\n", k, p.display(), p.is_file()));
    }
    md.push('\n');

    let files = collect_targets(target_dir);
    assert!(!files.is_empty(), "no target images in samples/target");

    let base_settings = TraceSettings {
        remove_bg: true,
        ..Preset::Ilustrasi.settings()
    };
    let base_opts = Preset::Ilustrasi.options();

    for path in &files {
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("img");
        let img = image::open(path).expect("open target").to_rgba8();
        let (w, h) = (img.width(), img.height());
        let rgba = img.into_raw();

        eprintln!("\n=== Benchmarking {stem} ({w}x{h}) ===");
        md.push_str(&format!("## `{stem}` ({w}×{h} px)\n\n"));
        md.push_str("| Pipeline | AI ms | Trace ms | SVG KB | Paths | Nodes | Warna | Paper Leak | Micro ≤12px | Obj Grp |\n");
        md.push_str("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");

        // 1. Baseline
        let t0 = Instant::now();
        let base_out = trace_rgba_with_options(&rgba, w, h, base_settings, &base_opts).expect("baseline");
        let base_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let st = inspect_svg_stats(&base_out.svg);
        let (pl, mp) = audit_svg(&base_out.svg);
        md.push_str(&format!(
            "| `ilustrasi_nobg` | 0 | {base_ms:.0} | {:.1} | {} | {} | {} | {pl} | {mp} | 0 |\n",
            base_out.svg.len() as f64 / 1024.0,
            st.paths_before,
            st.nodes,
            st.unique_colors_before
        ));

        // 2. Pure-math kernel
        let kcfg = KernelConfig {
            base_settings,
            base_options: base_opts.clone(),
            ..KernelConfig::default()
        };
        let t1 = Instant::now();
        let km_out = trace_with_kernel(&rgba, w, h, &PerceptionBundle::default(), &kcfg).expect("pure kernel");
        let km_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let st_k = inspect_svg_stats(&km_out.trace.svg);
        let (pl_k, mp_k) = audit_svg(&km_out.trace.svg);
        md.push_str(&format!(
            "| `kernel_pure_math` | 0 | {km_ms:.0} | {:.1} | {} | {} | {} | {pl_k} | {mp_k} | 0 |\n",
            km_out.trace.svg.len() as f64 / 1024.0,
            st_k.paths_before,
            st_k.nodes,
            st_k.unique_colors_before
        ));

        // 3. Real ONNX Perception -> Rust Kernel
        let mut logs = Vec::new();
        let mut ai_ms_total = 0.0f64;

        let fg_mask: Option<Vec<u8>> = {
            let ta = Instant::now();
            match enhancer.remove_background_rgba(&rgba, w, h) {
                Ok(res) => {
                    let ms = ta.elapsed().as_secs_f64() * 1000.0;
                    ai_ms_total += ms;
                    let mask: Vec<u8> = res.rgba.chunks_exact(4).map(|p| p[3]).collect();
                    let mimg = GrayImage::from_raw(w, h, mask.clone()).expect("mask gray");
                    mimg.save(out_dir.join(format!("{stem}_birefnet_mask.png"))).ok();
                    let fg_pct = mask.iter().filter(|&&v| v >= 96).count() as f64 * 100.0 / mask.len().max(1) as f64;
                    logs.push(format!("BiRefNet ({}, {ms:.0} ms, fg={fg_pct:.1}%)", res.backend));
                    eprintln!("  BiRefNet OK ({}, {ms:.0} ms, fg={fg_pct:.1}%)", res.backend);
                    enhancer.release_heavy_sessions();
                    Some(mask)
                }
                Err(e) => {
                    logs.push(format!("BiRefNet ERR: {e}"));
                    eprintln!("  BiRefNet ERR: {e}");
                    None
                }
            }
        };

        let degrained: Option<Vec<u8>> = {
            let ta = Instant::now();
            match enhancer.degrain_rgba(&rgba, w, h) {
                Ok(res) => {
                    let ms = ta.elapsed().as_secs_f64() * 1000.0;
                    ai_ms_total += ms;
                    if res.width == w && res.height == h {
                        let simg = RgbaImage::from_raw(w, h, res.rgba.clone()).expect("scunet rgba");
                        simg.save(out_dir.join(format!("{stem}_scunet.png"))).ok();
                        logs.push(format!("SCUNet ({}, {ms:.0} ms)", res.backend));
                        eprintln!("  SCUNet OK ({}, {ms:.0} ms)", res.backend);
                        Some(res.rgba)
                    } else {
                        logs.push(format!("SCUNet skipped scale mismatch {}x{}", res.width, res.height));
                        None
                    }
                }
                Err(e) => {
                    logs.push(format!("SCUNet ERR: {e}"));
                    eprintln!("  SCUNet ERR: {e}");
                    None
                }
            }
        };

        let obj_masks: Vec<ObjectMask> = {
            let ta = Instant::now();
            match enhancer.segment_objects_rgba(&rgba, w, h, 5) {
                Ok(res) => {
                    let ms = ta.elapsed().as_secs_f64() * 1000.0;
                    ai_ms_total += ms;
                    logs.push(format!("EdgeSAM ({}, {ms:.0} ms, masks={})", res.backend, res.masks.len()));
                    eprintln!("  EdgeSAM OK ({}, {ms:.0} ms, masks={})", res.backend, res.masks.len());
                    res.masks
                        .into_iter()
                        .map(|m| ObjectMask {
                            id: m.id,
                            label: format!("obj-{}", m.id),
                            bbox: m.bbox,
                            mask: m.mask,
                        })
                        .collect()
                }
                Err(e) => {
                    logs.push(format!("EdgeSAM ERR: {e}"));
                    eprintln!("  EdgeSAM ERR: {e}");
                    Vec::new()
                }
            }
        };

        let bundle = PerceptionBundle {
            fg_mask: fg_mask.as_deref(),
            degrained_rgba: degrained.as_deref(),
            object_masks: if obj_masks.is_empty() { None } else { Some(&obj_masks) },
            ..PerceptionBundle::default()
        };

        let t2 = Instant::now();
        match trace_with_kernel(&rgba, w, h, &bundle, &kcfg) {
            Ok(ok_out) => {
                let tr_ms = t2.elapsed().as_secs_f64() * 1000.0;
                fs::write(out_dir.join(format!("{stem}_onnx_kernel.svg")), &ok_out.trace.svg).ok();
                let st_o = inspect_svg_stats(&ok_out.trace.svg);
                let (pl_o, mp_o) = audit_svg(&ok_out.trace.svg);
                md.push_str(&format!(
                    "| `onnx_kernel` | {ai_ms_total:.0} | {tr_ms:.0} | {:.1} | {} | {} | {} | {pl_o} | {mp_o} | {} |\n",
                    ok_out.trace.svg.len() as f64 / 1024.0,
                    st_o.paths_before,
                    st_o.nodes,
                    st_o.unique_colors_before,
                    ok_out.object_groups
                ));
                md.push_str(&format!(
                    "\n_Perception log:_ {}\n_Kernel meta:_ paper_cleaned=`{}` px, hatching=`{}`, halftone_dots=`{}`, object_groups=`{}`\n\n",
                    logs.join(" · "),
                    ok_out.paper_pixels_cleaned,
                    ok_out.hatching_strokes,
                    ok_out.halftone_dots,
                    ok_out.object_groups
                ));
            }
            Err(e) => {
                md.push_str(&format!("| `onnx_kernel` | {ai_ms_total:.0} | ERR: {e} | - | - | - | - | - | - | - |\n\n"));
            }
        }
    }

    let report_path = out_dir.join("perception_bench_report.md");
    fs::write(&report_path, &md).expect("write report");
    print!("\n{md}");
    eprintln!("Saved report to {}", report_path.display());
}
