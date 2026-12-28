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

use enhance::{
    Enhancer, FontCategory, ModelKind, check_ocr_replacement_gate, crop_rgba_bbox,
    detect_and_read_text,
};
use image::{GrayImage, RgbaImage, imageops::FilterType};
use tracer::{
    FontStyleHint, KernelConfig, ObjectMask, OcrMatchMode, PerceptionBundle, Preset, TraceSettings,
    append_text_curves_to_svg, dehalo_before_trace, discover_local_fonts, inspect_svg_stats,
    match_and_outline_text_with_mode, nearest_svg_fill_hex, parse_hex, trace_rgba_with_options,
    trace_with_kernel,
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

fn cap_rgba_max_side(rgba: &[u8], w: u32, h: u32, max_side: u32) -> (Vec<u8>, u32, u32) {
    if w.max(h) <= max_side {
        return (rgba.to_vec(), w, h);
    }
    let scale = max_side as f64 / w.max(h) as f64;
    let nw = (w as f64 * scale).round().max(1.0) as u32;
    let nh = (h as f64 * scale).round().max(1.0) as u32;
    let buf = RgbaImage::from_raw(w, h, rgba.to_vec()).expect("rgba buf");
    let resized = image::imageops::resize(&buf, nw, nh, FilterType::CatmullRom);
    (resized.into_raw(), nw, nh)
}

fn upscale_mask_nn(mask: &[u8], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<u8> {
    if sw == dw && sh == dh {
        return mask.to_vec();
    }
    let mut out = vec![0u8; (dw as usize) * (dh as usize)];
    for y in 0..dh as usize {
        let sy = ((y as f64 * sh as f64) / dh as f64).floor() as usize;
        let sy = sy.min(sh.saturating_sub(1) as usize);
        for x in 0..dw as usize {
            let sx = ((x as f64 * sw as f64) / dw as f64).floor() as usize;
            let sx = sx.min(sw.saturating_sub(1) as usize);
            out[y * dw as usize + x] = mask[sy * sw as usize + sx];
        }
    }
    out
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
        ModelKind::SpanArt,
        ModelKind::VectorRefine,
        ModelKind::OcrDet,
        ModelKind::OcrRec,
        ModelKind::FontDna,
        ModelKind::DeHalftone,
        ModelKind::RegionSeg,
    ] {
        let p = enhancer.model_path(k);
        md.push_str(&format!("- `{:?}`: `{}` (exists={})\n", k, p.display(), p.is_file()));
    }
    md.push('\n');

    let extra_fonts = enhancer.models_dir.join("fonts");
    let extra_dir = extra_fonts.is_dir().then_some(extra_fonts.as_path());
    let local_fonts = discover_local_fonts(extra_dir, 240);
    let has_ocr = enhancer.model_path(ModelKind::OcrDet).is_file()
        && enhancer.model_path(ModelKind::OcrRec).is_file();
    let has_fontdna = enhancer.model_path(ModelKind::FontDna).is_file();
    eprintln!(
        "Loaded {} local fonts (OCR={}, FontDNA={})",
        local_fonts.len(),
        has_ocr,
        has_fontdna
    );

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
        fs::write(out_dir.join(format!("{stem}_baseline.svg")), &base_out.svg).ok();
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

        // 4. SpanArt 2x + DeHalo + Kernel (with counter-hole fix + geometry opt) + PP-OCRv5 font curves
        if enhancer.model_path(ModelKind::SpanArt).is_file() {
            let mut ai2_ms = 0.0f64;
            let mut logs2 = Vec::new();
            let mut ocr_lines_md = Vec::new();
            let max_in = if (w as u64) * (h as u64) <= 2_000_000 { 1600 } else { 1200 };
            let (in_rgba, iw, ih) = cap_rgba_max_side(&rgba, w, h, max_in);

            let ta = Instant::now();
            let span_res = enhancer.enhance_rgba(&in_rgba, iw, ih, ModelKind::SpanArt);
            match span_res {
                Ok(mut res) => {
                    let s_ms = ta.elapsed().as_secs_f64() * 1000.0;
                    ai2_ms += s_ms;
                    let (w2, h2) = (res.width, res.height);
                    let dehalo_px = dehalo_before_trace(&mut res.rgba, w2, h2, Some((&rgba, w, h)));
                    logs2.push(format!(
                        "SpanArt 2× ({iw}×{ih}→{w2}×{h2}, {}, {s_ms:.0} ms, dehalo={dehalo_px}px)",
                        res.backend
                    ));
                    eprintln!("  SpanArt 2× OK ({iw}×{ih}→{w2}×{h2}, {s_ms:.0} ms, dehalo={dehalo_px}px)");

                    let fg2 = fg_mask.as_deref().map(|m| upscale_mask_nn(m, w, h, w2, h2));
                    let sx = w2 as f64 / w as f64;
                    let sy = h2 as f64 / h as f64;
                    let obj2: Vec<ObjectMask> = obj_masks
                        .iter()
                        .map(|m| ObjectMask {
                            id: m.id,
                            label: m.label.clone(),
                            bbox: [
                                (m.bbox[0] as f64 * sx).round() as u32,
                                (m.bbox[1] as f64 * sy).round() as u32,
                                (m.bbox[2] as f64 * sx).round().max(1.0) as u32,
                                (m.bbox[3] as f64 * sy).round().max(1.0) as u32,
                            ],
                            mask: upscale_mask_nn(&m.mask, w, h, w2, h2),
                        })
                        .collect();

                    let bundle2 = PerceptionBundle {
                        fg_mask: fg2.as_deref(),
                        object_masks: if obj2.is_empty() { None } else { Some(&obj2) },
                        ..PerceptionBundle::default()
                    };

                    let t3 = Instant::now();
                    let mut trace_res = trace_with_kernel(&res.rgba, w2, h2, &bundle2, &kcfg);
                    if trace_res.is_err() && max_in > 1200 {
                        eprintln!("  2× trace failed, retrying with max_in=1200...");
                        let (in2, iw2, ih2) = cap_rgba_max_side(&rgba, w, h, 1200);
                        if let Ok(r_fb) = enhancer.enhance_rgba(&in2, iw2, ih2, ModelKind::SpanArt) {
                            let mut rgba_fb = r_fb.rgba;
                            let (fw2, fh2) = (r_fb.width, r_fb.height);
                            dehalo_before_trace(&mut rgba_fb, fw2, fh2, Some((&rgba, w, h)));
                            let fg_fb = fg_mask.as_deref().map(|m| upscale_mask_nn(m, w, h, fw2, fh2));
                            let bundle_fb = PerceptionBundle {
                                fg_mask: fg_fb.as_deref(),
                                ..PerceptionBundle::default()
                            };
                            trace_res = trace_with_kernel(&rgba_fb, fw2, fh2, &bundle_fb, &kcfg);
                            res.rgba = rgba_fb;
                            res.width = fw2;
                            res.height = fh2;
                            logs2.push(format!("fallback {iw2}×{ih2}→{fw2}×{fh2}"));
                        }
                    }

                    match trace_res {
                        Ok(mut ok2) => {
                            let tr2_ms = t3.elapsed().as_secs_f64() * 1000.0;
                            let (tw, th) = (res.width, res.height);

                            // Run PP-OCRv5 + FontDNA + local font curve matching
                            let mut ocr_matched = 0usize;
                            if has_ocr {
                                let to = Instant::now();
                                match detect_and_read_text(&enhancer, &res.rgba, tw, th, None) {
                                    Ok(lines) => {
                                        let o_ms = to.elapsed().as_secs_f64() * 1000.0;
                                        ai2_ms += o_ms;
                                        let mut matched_paths = Vec::new();
                                        let mut cover_rects = Vec::new();
                                        for line in &lines {
                                            let crop = crop_rgba_bbox(&res.rgba, tw, th, line.bbox);
                                            let gate = check_ocr_replacement_gate(
                                                line,
                                                &crop,
                                                line.bbox.width,
                                                line.bbox.height,
                                            );
                                            let gate_str = match &gate {
                                                Ok(()) => "PASS".to_string(),
                                                Err(reason) => format!("SKIP({reason:?})"),
                                            };
                                            let mut match_str = "-".to_string();
                                            if gate.is_ok() && !local_fonts.is_empty() {
                                                let mut hint = FontStyleHint::default();
                                                if has_fontdna {
                                                    if let Ok(prof) =
                                                        enhance::font_match::analyze_word_font(
                                                            &enhancer,
                                                            &crop,
                                                            line.bbox.width,
                                                            line.bbox.height,
                                                        )
                                                    {
                                                        if prof.bold_prob >= 0.65 {
                                                            hint.is_bold = Some(true);
                                                        } else if prof.bold_prob <= 0.25 {
                                                            hint.is_bold = Some(false);
                                                        }
                                                        if prof.italic_prob >= 0.55 {
                                                            hint.is_italic = Some(true);
                                                        } else if prof.italic_prob <= 0.25 {
                                                            hint.is_italic = Some(false);
                                                        }
                                                        if prof.category_prob >= 0.70 {
                                                            match prof.category {
                                                                FontCategory::Serif => {
                                                                    hint.is_serif = Some(true)
                                                                }
                                                                FontCategory::Monospace => {
                                                                    hint.is_mono = Some(true)
                                                                }
                                                                _ => {
                                                                    hint.is_serif = Some(false);
                                                                    hint.is_mono = Some(false);
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                                match match_and_outline_text_with_mode(
                                                    &res.rgba,
                                                    tw,
                                                    th,
                                                    line.bbox.x,
                                                    line.bbox.y,
                                                    line.bbox.width,
                                                    line.bbox.height,
                                                    &line.text,
                                                    hint,
                                                    &local_fonts,
                                                    OcrMatchMode::Closest,
                                                    &[],
                                                ) {
                                                    Some(m) => {
                                                        if let Some(bg_hex) = m.cover_bg_hex {
                                                            let snapped = nearest_svg_fill_hex(
                                                                &ok2.trace.svg,
                                                                &bg_hex,
                                                            );
                                                            cover_rects.push((line.bbox, snapped));
                                                            matched_paths.push(m.path);
                                                            ocr_matched += 1;
                                                            match_str = format!(
                                                                "MATCH {} IoU={:.2}",
                                                                m.matched_family, m.pixel_iou
                                                            );
                                                        } else {
                                                            match_str = format!(
                                                                "NO_BG({} IoU={:.2})",
                                                                m.matched_family, m.pixel_iou
                                                            );
                                                        }
                                                    }
                                                    None => {
                                                        match_str = "NO_FONT_MATCH".to_string();
                                                    }
                                                }
                                            }
                                            let note = format!(
                                                "`{}` det={:.2} rec={:.2} bbox=({},{},{}×{}) {} → {}",
                                                line.text,
                                                line.det_score,
                                                line.rec_confidence,
                                                line.bbox.x,
                                                line.bbox.y,
                                                line.bbox.width,
                                                line.bbox.height,
                                                gate_str,
                                                match_str
                                            );
                                            eprintln!("    OCR: {note}");
                                            ocr_lines_md.push(note);
                                        }
                                        if !matched_paths.is_empty() {
                                            if let Some(pos) = ok2.trace.svg.rfind("</svg>") {
                                                let mut rects = String::new();
                                                use std::fmt::Write as _;
                                                for (b, bg) in &cover_rects {
                                                    let _ = write!(
                                                        rects,
                                                        r#"<rect x="{}" y="{}" width="{}" height="{}" fill="{bg}"/>"#,
                                                        b.x, b.y, b.width, b.height
                                                    );
                                                }
                                                ok2.trace.svg.insert_str(
                                                    pos,
                                                    &format!(r#"<g id="TeksKurvaLatar">{rects}</g>"#),
                                                );
                                            }
                                            ok2.trace.svg = append_text_curves_to_svg(
                                                &ok2.trace.svg,
                                                &matched_paths,
                                            );
                                        }
                                        logs2.push(format!(
                                            "OCR ({o_ms:.0} ms, det={}, matched={ocr_matched})",
                                            lines.len()
                                        ));
                                    }
                                    Err(e) => {
                                        logs2.push(format!("OCR ERR: {e}"));
                                        eprintln!("    OCR ERR: {e}");
                                    }
                                }
                            }

                            fs::write(
                                out_dir.join(format!("{stem}_onnx_kernel_2x_ocr.svg")),
                                &ok2.trace.svg,
                            )
                            .ok();
                            let st2 = inspect_svg_stats(&ok2.trace.svg);
                            let (pl2, mp2) = audit_svg(&ok2.trace.svg);
                            md.push_str(&format!(
                                "| `onnx_kernel_2x_ocr` | {ai2_ms:.0} | {tr2_ms:.0} | {:.1} | {} | {} | {} | {pl2} | {mp2} | {} |\n",
                                ok2.trace.svg.len() as f64 / 1024.0,
                                st2.paths_before,
                                st2.nodes,
                                st2.unique_colors_before,
                                ok2.object_groups
                            ));
                            md.push_str(&format!(
                                "\n_2×+OCR log:_ {}\n",
                                logs2.join(" · ")
                            ));
                            if !ocr_lines_md.is_empty() {
                                md.push_str("\n_OCR lines:_\n");
                                for ol in ocr_lines_md {
                                    md.push_str(&format!("- {ol}\n"));
                                }
                            }
                            md.push('\n');
                        }
                        Err(e) => {
                            md.push_str(&format!(
                                "\n`onnx_kernel_2x_ocr` TRACE ERR: {e}\n\n"
                            ));
                        }
                    }
                }
                Err(e) => {
                    md.push_str(&format!("\n`onnx_kernel_2x_ocr` SPAN ERR: {e}\n\n"));
                }
            }
            enhancer.release_heavy_sessions();
        }
    }

    let report_path = out_dir.join("perception_bench_report.md");
    fs::write(&report_path, &md).expect("write report");
    print!("\n{md}");
    eprintln!("Saved report to {}", report_path.display());
}
