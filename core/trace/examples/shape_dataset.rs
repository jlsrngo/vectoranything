//! Generates a synthetic shape classification CSV dataset from traced outlines.
//!
//! Usage:
//!   cargo run --release -p trace --example shape_dataset -- --seed 1 --count 40000 --out training/data/shape_train.csv

#[path = "common/shape_gen.rs"]
mod shape_gen;

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use shape_gen::{generate_sample, shape_class, shape_sides};
use trace::parallel_map;
use trace::shape_ai_dev::{N_FEAT, outline_features, recognise_strict};

struct Row {
    line: String,
    label: u8,
}

fn parse_args() -> (u64, u64, String) {
    let mut seed = 1u64;
    let mut count = 1000u64;
    let mut out = "training/data/shape_dataset.csv".to_string();
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--seed" => {
                seed = args[i + 1].parse().expect("valid --seed");
                i += 2;
            }
            "--count" => {
                count = args[i + 1].parse().expect("valid --count");
                i += 2;
            }
            "--out" => {
                out = args[i + 1].clone();
                i += 2;
            }
            other => panic!("unknown arg: {other}"),
        }
    }
    (seed, count, out)
}

fn main() {
    let (seed, count, out_path) = parse_args();
    if let Some(parent) = Path::new(&out_path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).expect("create output dir");
        }
    }

    eprintln!("Generating {count} samples (seed={seed}) -> {out_path}");
    let chunk_size = 2000u64;
    let mut file = BufWriter::new(File::create(&out_path).expect("create csv"));

    write!(file, "id,label,subtype,deg_flags,img_w,img_h,size,gt_sides,strict_class,strict_sides").unwrap();
    for k in 0..N_FEAT {
        write!(file, ",f{k}").unwrap();
    }
    writeln!(file).unwrap();

    let mut written = 0u64;
    let mut skipped = 0u64;
    let mut class_counts = [0u64; 5];

    let mut start = 0u64;
    while start < count {
        let end = (start + chunk_size).min(count);
        let ids: Vec<u64> = (start..end).collect();
        let rows: Vec<Option<Row>> = parallel_map(&ids, |&id| {
            let s = generate_sample(seed, id)?;
            let feat = outline_features(&s.traced_sp)?;
            let strict = recognise_strict(&s.traced_sp, s.hard, 0.0);
            let strict_cls = strict.as_ref().map_or(0, shape_class);
            let strict_sides = strict.as_ref().map_or(0, shape_sides);

            let mut line = format!(
                "{},{},{},{},{},{},{:.2},{},{},{}",
                s.id,
                s.label,
                s.gt_subtype(),
                s.deg_flags,
                s.img_w,
                s.img_h,
                s.size,
                s.gt_sides(),
                strict_cls,
                strict_sides
            );
            for v in feat {
                line.push(',');
                line.push_str(&format!("{v:.6}"));
            }
            Some(Row { line, label: s.label })
        });
        for r in rows {
            if let Some(row) = r {
                writeln!(file, "{}", row.line).unwrap();
                class_counts[row.label as usize] += 1;
                written += 1;
            } else {
                skipped += 1;
            }
        }
        start = end;
        eprintln!("  progress {start}/{count} (written={written}, skipped={skipped})");
    }
    file.flush().unwrap();
    eprintln!("Done: written={written}, skipped={skipped}, counts={class_counts:?}");
}
