//! Benchmarks pure-logic shape recognition (A) vs logic + tiny MLP proposer (B).
//!
//! Usage:
//!   cargo run --release -p trace --example shape_bench -- --seed 3 --count 6000

#[path = "common/shape_gen.rs"]
mod shape_gen;

use std::fs;

use geom::{ParamCurve, Point};
use shape_gen::{generate_sample, shape_class, shape_sides};
use trace::shape_ai_dev::{CLASS_FREE, recognise_smart, recognise_strict};
use trace::{TraceParams, TracedShape, parallel_map};

#[derive(Default, Clone)]
struct Bucket {
    total: usize,
    true_shapes: usize,
    correct: usize,
    fp_free: usize,
    fp_wrong: usize,
    accepted: usize,
    geom_ok: usize,
    geom_bad_examples: Vec<String>,
}

impl Bucket {
    fn recall(&self) -> f64 {
        if self.true_shapes == 0 {
            0.0
        } else {
            self.correct as f64 / self.true_shapes as f64
        }
    }

    fn fp_rate(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            (self.fp_free + self.fp_wrong) as f64 / self.total as f64
        }
    }

    fn geom_ok_rate(&self) -> f64 {
        if self.accepted == 0 {
            1.0
        } else {
            self.geom_ok as f64 / self.accepted as f64
        }
    }
}

struct SampleEval {
    is_clean: bool,
    true_label: u8,
    true_sides: u32,
    subtype: &'static str,
    deg_flags: u8,
    a_cls: u8,
    a_sides: u32,
    a_geom_ok: bool,
    a_err: f64,
    b_cls: u8,
    b_sides: u32,
    b_geom_ok: bool,
    b_err: f64,
}

fn max_dist_to_gt(shape: &TracedShape, gt_pts: &[Point]) -> f64 {
    let path = shape.path();
    let mut worst = 0.0f64;
    for sp in &path.subpaths {
        let segs = sp.segment_count();
        for i in 0..segs {
            let seg = sp.segment(i);
            for k in 0..24 {
                let p = seg.eval(k as f64 / 24.0);
                let mut best_d2 = f64::INFINITY;
                for q in gt_pts {
                    let dx = p.x - q.x;
                    let dy = p.y - q.y;
                    let d2 = dx * dx + dy * dy;
                    if d2 < best_d2 {
                        best_d2 = d2;
                    }
                }
                worst = worst.max(best_d2.sqrt());
            }
        }
    }
    worst
}

fn fold_bucket(b: &mut Bucket, true_label: u8, true_sides: u32, pred_cls: u8, pred_sides: u32, geom_ok: bool, err: f64, tag: &str) {
    b.total += 1;
    let is_true_shape = true_label != CLASS_FREE;
    if is_true_shape {
        b.true_shapes += 1;
    }
    if pred_cls != CLASS_FREE {
        b.accepted += 1;
        if geom_ok {
            b.geom_ok += 1;
        } else if b.geom_bad_examples.len() < 5 {
            b.geom_bad_examples.push(format!("{tag} err={err:.2}px"));
        }
        if !is_true_shape {
            b.fp_free += 1;
        } else if pred_cls == true_label && (true_label != 4 || pred_sides == true_sides) {
            b.correct += 1;
        } else {
            b.fp_wrong += 1;
        }
    }
}

fn fmt_row(name: &str, a: &Bucket, b: &Bucket) -> String {
    format!(
        "| {name:<8} | {:>5} | {:>6.2}% | {:>6.2}% | {:>+6.2} pp | {:>5.2}% | {:>5.2}% | {:>+5.2} pp | {:>6.2}% | {:>6.2}% |",
        a.total,
        a.recall() * 100.0,
        b.recall() * 100.0,
        (b.recall() - a.recall()) * 100.0,
        a.fp_rate() * 100.0,
        b.fp_rate() * 100.0,
        (b.fp_rate() - a.fp_rate()) * 100.0,
        a.geom_ok_rate() * 100.0,
        b.geom_ok_rate() * 100.0,
    )
}

fn main() {
    let mut seed = 3u64;
    let mut count = 6000u64;
    let mut report_path = Some("training/shape_bench_report.md".to_string());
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
            "--no-report" => {
                report_path = None;
                i += 1;
            }
            other => panic!("unknown arg: {other}"),
        }
    }

    let params_b = TraceParams {
        shapes: true,
        smart_shapes: true,
        ..TraceParams::default()
    };

    let ids: Vec<u64> = (0..count).collect();
    let evals: Vec<Option<SampleEval>> = parallel_map(&ids, |&id| {
        let s = generate_sample(seed, id)?;
        let gt_pts = s.gt_points(1024);
        let geom_tol = (1.5f64).max(0.015 * s.size);

        let a = recognise_strict(&s.traced_sp, s.hard, 0.0);
        let b = recognise_smart(&s.traced_sp, s.hard, &params_b);

        let eval_shape = |opt: &Option<TracedShape>| -> (u8, u32, bool, f64) {
            if let Some(sh) = opt {
                let err = max_dist_to_gt(sh, &gt_pts);
                (shape_class(sh), shape_sides(sh), err <= geom_tol, err)
            } else {
                (CLASS_FREE, 0, true, 0.0)
            }
        };

        let (a_cls, a_sides, a_geom_ok, a_err) = eval_shape(&a);
        let (b_cls, b_sides, b_geom_ok, b_err) = eval_shape(&b);

        Some(SampleEval {
            is_clean: s.deg_flags == 0,
            true_label: s.label,
            true_sides: s.gt_sides(),
            subtype: s.gt_subtype(),
            deg_flags: s.deg_flags,
            a_cls,
            a_sides,
            a_geom_ok,
            a_err,
            b_cls,
            b_sides,
            b_geom_ok,
            b_err,
        })
    });

    let (mut a_all, mut b_all) = (Bucket::default(), Bucket::default());
    let (mut a_clean, mut b_clean) = (Bucket::default(), Bucket::default());
    let (mut a_deg, mut b_deg) = (Bucket::default(), Bucket::default());
    let mut skipped = 0usize;
    let mut fp_by_subtype: std::collections::BTreeMap<&'static str, (usize, usize)> = Default::default();

    for ev in evals {
        let Some(ev) = ev else {
            skipped += 1;
            continue;
        };
        let tag = format!("{} deg={} true={} pred_b={}", ev.subtype, ev.deg_flags, ev.true_label, ev.b_cls);
        fold_bucket(&mut a_all, ev.true_label, ev.true_sides, ev.a_cls, ev.a_sides, ev.a_geom_ok, ev.a_err, &tag);
        fold_bucket(&mut b_all, ev.true_label, ev.true_sides, ev.b_cls, ev.b_sides, ev.b_geom_ok, ev.b_err, &tag);
        if ev.is_clean {
            fold_bucket(&mut a_clean, ev.true_label, ev.true_sides, ev.a_cls, ev.a_sides, ev.a_geom_ok, ev.a_err, &tag);
            fold_bucket(&mut b_clean, ev.true_label, ev.true_sides, ev.b_cls, ev.b_sides, ev.b_geom_ok, ev.b_err, &tag);
        } else {
            fold_bucket(&mut a_deg, ev.true_label, ev.true_sides, ev.a_cls, ev.a_sides, ev.a_geom_ok, ev.a_err, &tag);
            fold_bucket(&mut b_deg, ev.true_label, ev.true_sides, ev.b_cls, ev.b_sides, ev.b_geom_ok, ev.b_err, &tag);
        }
        let is_fp_a = ev.a_cls != CLASS_FREE && (ev.true_label == CLASS_FREE || ev.a_cls != ev.true_label || (ev.true_label == 4 && ev.a_sides != ev.true_sides));
        let is_fp_b = ev.b_cls != CLASS_FREE && (ev.true_label == CLASS_FREE || ev.b_cls != ev.true_label || (ev.true_label == 4 && ev.b_sides != ev.true_sides));
        if is_fp_a || is_fp_b {
            let entry = fp_by_subtype.entry(ev.subtype).or_default();
            if is_fp_a { entry.0 += 1; }
            if is_fp_b { entry.1 += 1; }
        }
    }

    let d_rec = (b_deg.recall() - a_deg.recall()) * 100.0;
    let d_fp = (b_deg.fp_rate() - a_deg.fp_rate()) * 100.0;
    let d_fp_all = (b_all.fp_rate() - a_all.fp_rate()) * 100.0;
    let geom_ok_b = b_all.geom_ok_rate() * 100.0;
    let accepted = d_rec >= 10.0 && d_fp_all <= 0.5 && geom_ok_b >= 98.0;

    let mut md = String::new();
    md.push_str("# Shape AI Benchmark Report\n\n");
    md.push_str(&format!("- Seed: `{seed}`, requested: `{count}`, evaluated: `{}`, skipped: `{skipped}`\n", a_all.total));
    md.push_str(&format!("- A = logic only (`rapikan = 0.0`, `smart_shapes = false`)\n"));
    md.push_str(&format!("- B = logic + MLP proposer (`smart_shapes = true`, `SMART_MIN_PROB = {}`, `relax = ({:.3}, {:.2}px)`)\n\n",
        trace::shape_ai_dev::SMART_MIN_PROB,
        trace::shape_ai_dev::SMART_RELAX_FRAC,
        trace::shape_ai_dev::SMART_RELAX_MIN_PX,
    ));
    md.push_str("| Slice    |     N | Rec (A) | Rec (B) |  Δ Recall | FP (A) | FP (B) |     Δ FP | Geom(A) | Geom(B) |\n");
    md.push_str("|----------|------:|--------:|--------:|----------:|-------:|-------:|---------:|--------:|--------:|\n");
    md.push_str(&fmt_row("Overall", &a_all, &b_all));
    md.push('\n');
    md.push_str(&fmt_row("Clean", &a_clean, &b_clean));
    md.push('\n');
    md.push_str(&fmt_row("Degraded", &a_deg, &b_deg));
    md.push_str("\n\n");
    md.push_str(&format!("## FP details (Overall)\n"));
    md.push_str(&format!("- A: free_fp={}, wrong_cls={}, accepted={}\n", a_all.fp_free, a_all.fp_wrong, a_all.accepted));
    md.push_str(&format!("- B: free_fp={}, wrong_cls={}, accepted={}\n\n", b_all.fp_free, b_all.fp_wrong, b_all.accepted));
    md.push_str("FP by subtype (A / B):\n");
    for (sub, (fa, fb)) in &fp_by_subtype {
        md.push_str(&format!("- `{sub}`: {fa} / {fb}\n"));
    }
    if !b_all.geom_bad_examples.is_empty() {
        md.push_str("\nSample geom_bad (B):\n");
        for ex in &b_all.geom_bad_examples {
            md.push_str(&format!("- {ex}\n"));
        }
    }
    md.push_str(&format!(
        "\n## Gate check\n- Δ Recall (degraded) = `{d_rec:+.2} pp` (need `>= +10.0 pp`)\n- Δ FP (overall) = `{d_fp_all:+.2} pp` (need `<= +0.5 pp`) | degraded Δ FP = `{d_fp:+.2} pp`\n- Geom OK (B, overall) = `{geom_ok_b:.2}%` (need `>= 98.0%`)\n- Verdict: **{}**\n",
        if accepted { "ACCEPTED" } else { "REJECTED" }
    ));

    print!("{md}");
    if let Some(path) = report_path {
        fs::write(&path, &md).expect("write benchmark report");
        eprintln!("Wrote {path}");
    }
}
