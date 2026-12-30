//! CLI helper to run Engine v2's pure-Rust Structural Blueprint Extractor,
//! Geometric + Color Auto-Fit, and Max-Fidelity `Clipen-Pipe` Compiler.
//!
//! Usage:
//!   cargo run -p tracer --release --example clipen_blueprint_fit -- extract <image> <ab_w> <ab_h> [max_colors] [max_regions]
//!   cargo run -p tracer --release --example clipen_blueprint_fit -- autofit <image> <in.clipen> <out.clipen> <ab_w> <ab_h>
//!   cargo run -p tracer --release --example clipen_blueprint_fit -- compile <image> <out.clipen> <ab_w> <ab_h> [max_colors] [min_area]

use std::env;
use std::fs;
use tracer::{
    ClipenCompileConfig, autofit_clipen_script, compile_rgba_to_clipen, extract_clipen_blueprint,
    validate_clipen_gbnf,
};

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!(
            "Usage:\n  extract <image> <ab_w> <ab_h> [max_colors] [max_regions]\n  \
             autofit <image> <in.clipen> <out.clipen> <ab_w> <ab_h>\n  \
             compile <image> <out.clipen> <ab_w> <ab_h> [max_colors] [min_area]"
        );
        std::process::exit(1);
    }
    match args[1].as_str() {
        "extract" => {
            let img_path = &args[2];
            let ab_w: f64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(500.0);
            let ab_h: f64 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(300.0);
            let max_colors: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(9);
            let max_regions: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(48);
            let img = image::open(img_path).expect("open image").to_rgba8();
            let (w, h) = img.dimensions();
            let bp = extract_clipen_blueprint(
                img.as_raw(),
                w,
                h,
                ab_w,
                ab_h,
                max_colors,
                max_regions,
            );
            print!("{}", bp.to_prompt_text());
        }
        "autofit" => {
            let img_path = &args[2];
            let in_dsl = &args[3];
            let out_dsl = &args[4];
            let ab_w: f64 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(500.0);
            let ab_h: f64 = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(300.0);
            let img = image::open(img_path).expect("open image").to_rgba8();
            let (w, h) = img.dimensions();
            let code = fs::read_to_string(in_dsl).expect("read input clipen");
            validate_clipen_gbnf(&code).expect("input GBNF valid");
            let fitted = autofit_clipen_script(&code, img.as_raw(), w, h, ab_w, ab_h);
            validate_clipen_gbnf(&fitted).expect("fitted GBNF valid");
            fs::write(out_dsl, &fitted).expect("write fitted clipen");
            let changed = code
                .lines()
                .zip(fitted.lines())
                .filter(|(a, b)| a != b)
                .count();
            println!("Autofit OK: {changed} lines geometrically/color-snapped -> {out_dsl}");
        }
        "compile" => {
            let img_path = &args[2];
            let out_dsl = &args[3];
            let ab_w: f64 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(500.0);
            let ab_h: f64 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(300.0);
            let max_colors: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(8);
            let min_area: f64 = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(1.5);
            let clean_stroke: Option<f64> = args.get(8).and_then(|s| s.parse::<f64>().ok()).filter(|&v| v > 0.0);
            let img = image::open(img_path).expect("open image").to_rgba8();
            let (w, h) = img.dimensions();
            let t0 = std::time::Instant::now();
            let cfg = ClipenCompileConfig {
                artboard_w: ab_w,
                artboard_h: ab_h,
                max_colors,
                min_area_artboard: min_area,
                clean_stroke_width: clean_stroke,
                ..Default::default()
            };
            let out = compile_rgba_to_clipen(img.as_raw(), w, h, &cfg);
            validate_clipen_gbnf(&out.dsl).expect("compiled DSL GBNF valid");
            fs::write(out_dsl, &out.dsl).expect("write compiled clipen");
            println!(
                "Compile OK in {:.2}s: {} shapes (circles={}, ellipses={}, rects={}, sketches={}), {} colors -> {out_dsl}",
                t0.elapsed().as_secs_f64(),
                out.total_shapes,
                out.circles,
                out.ellipses,
                out.rects,
                out.sketches,
                out.palette.len()
            );
        }
        other => {
            eprintln!("Unknown subcommand: {other}");
            std::process::exit(1);
        }
    }
}
