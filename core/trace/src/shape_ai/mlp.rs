//! Pure-Rust inference for the tiny 40->32->32->5 shape classifier MLP.
//!
//! When `src/shape_ai/shape_mlp.bin` is absent, `build.rs` emits an empty placeholder and
//! [`model_available`] returns `false` so the tracer falls back identically to pure logic.

use std::sync::OnceLock;

use super::features::N_FEAT;
use super::N_CLASSES;

const MAGIC: &[u8; 4] = b"SMLP";
const VERSION: u32 = 1;
const EXPECTED_LAYERS: usize = 3;

static MODEL_BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shape_mlp.bin"));
static MODEL: OnceLock<Option<Mlp>> = OnceLock::new();

struct Layer {
    in_dim: usize,
    out_dim: usize,
    weights: Vec<f32>,
    bias: Vec<f32>,
}

struct Mlp {
    layers: Vec<Layer>,
    mean: [f32; N_FEAT],
    std: [f32; N_FEAT],
    temperature: f32,
}

fn read_u32(bytes: &[u8], off: &mut usize) -> Option<u32> {
    let end = off.checked_add(4)?;
    let slice = bytes.get(*off..end)?;
    let arr: [u8; 4] = slice.try_into().ok()?;
    *off = end;
    Some(u32::from_le_bytes(arr))
}

fn read_f32(bytes: &[u8], off: &mut usize) -> Option<f32> {
    let end = off.checked_add(4)?;
    let slice = bytes.get(*off..end)?;
    let arr: [u8; 4] = slice.try_into().ok()?;
    *off = end;
    let v = f32::from_le_bytes(arr);
    v.is_finite().then_some(v)
}

fn parse_model(bytes: &[u8]) -> Option<Mlp> {
    if bytes.len() < 12 || bytes.get(0..4)? != MAGIC {
        return None;
    }
    let mut off = 4usize;
    let version = read_u32(bytes, &mut off)?;
    let n_layers = read_u32(bytes, &mut off)? as usize;
    if version != VERSION || n_layers != EXPECTED_LAYERS {
        return None;
    }

    let mut layers = Vec::with_capacity(n_layers);
    let mut prev_dim = N_FEAT;
    for _ in 0..n_layers {
        let in_dim = read_u32(bytes, &mut off)? as usize;
        let out_dim = read_u32(bytes, &mut off)? as usize;
        if in_dim == 0 || out_dim == 0 || in_dim != prev_dim || in_dim > 4096 || out_dim > 4096 {
            return None;
        }
        let w_len = in_dim.checked_mul(out_dim)?;
        let mut weights = Vec::with_capacity(w_len);
        for _ in 0..w_len {
            weights.push(read_f32(bytes, &mut off)?);
        }
        let mut bias = Vec::with_capacity(out_dim);
        for _ in 0..out_dim {
            bias.push(read_f32(bytes, &mut off)?);
        }
        prev_dim = out_dim;
        layers.push(Layer { in_dim, out_dim, weights, bias });
    }

    if prev_dim != N_CLASSES {
        return None;
    }

    let mut mean = [0.0f32; N_FEAT];
    for m in &mut mean {
        *m = read_f32(bytes, &mut off)?;
    }
    let mut std = [1.0f32; N_FEAT];
    for s in &mut std {
        let v = read_f32(bytes, &mut off)?;
        if v <= 0.0 {
            return None;
        }
        *s = v;
    }
    let temperature = read_f32(bytes, &mut off)?;
    if temperature <= 0.0 {
        return None;
    }

    // Must consume the exact file with no trailing garbage.
    if off != bytes.len() {
        return None;
    }

    Some(Mlp { layers, mean, std, temperature })
}

impl Mlp {
    fn probs(&self, feat: &[f32; N_FEAT]) -> Option<[f32; N_CLASSES]> {
        let mut cur = Vec::with_capacity(N_FEAT);
        for i in 0..N_FEAT {
            let v = (feat[i] - self.mean[i]) / self.std[i];
            if !v.is_finite() {
                return None;
            }
            cur.push(v);
        }

        let last = self.layers.len() - 1;
        for (li, layer) in self.layers.iter().enumerate() {
            let mut next = Vec::with_capacity(layer.out_dim);
            for o in 0..layer.out_dim {
                let row = &layer.weights[o * layer.in_dim..(o + 1) * layer.in_dim];
                let mut sum = layer.bias[o];
                for (w, x) in row.iter().zip(cur.iter()) {
                    sum += w * x;
                }
                if li < last && sum < 0.0 {
                    sum = 0.0;
                }
                next.push(sum);
            }
            cur = next;
        }

        let mut logits = [0.0f32; N_CLASSES];
        let mut max_l = f32::NEG_INFINITY;
        for i in 0..N_CLASSES {
            let v = cur[i] / self.temperature;
            if !v.is_finite() {
                return None;
            }
            logits[i] = v;
            max_l = max_l.max(v);
        }

        let mut probs = [0.0f32; N_CLASSES];
        let mut denom = 0.0f32;
        for i in 0..N_CLASSES {
            let e = (logits[i] - max_l).exp();
            probs[i] = e;
            denom += e;
        }
        if denom <= 0.0 || !denom.is_finite() {
            return None;
        }
        for p in &mut probs {
            *p /= denom;
        }
        Some(probs)
    }
}

fn model() -> Option<&'static Mlp> {
    MODEL.get_or_init(|| parse_model(MODEL_BYTES)).as_ref()
}

/// Returns `true` when a valid `shape_mlp.bin` was compiled into the crate.
pub fn model_available() -> bool {
    model().is_some()
}

/// Returns full class probabilities if a valid model is embedded.
#[cfg(test)]
pub fn classify_probs(feat: &[f32; N_FEAT]) -> Option<[f32; N_CLASSES]> {
    model()?.probs(feat)
}

/// Classifies a 40-element outline feature vector, returning `(class_id, confidence)`.
pub fn classify(feat: &[f32; N_FEAT]) -> Option<(u8, f32)> {
    let probs = model()?.probs(feat)?;
    let (mut best_c, mut best_p) = (0usize, probs[0]);
    for (i, &p) in probs.iter().enumerate().skip(1) {
        if p > best_p {
            best_c = i;
            best_p = p;
        }
    }
    Some((best_c as u8, best_p))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_f32(buf: &mut Vec<u8>, v: f32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn push_u32(buf: &mut Vec<u8>, v: u32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn build_tiny_bin(temp: f32) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(MAGIC);
        push_u32(&mut buf, VERSION);
        push_u32(&mut buf, 3);

        // Layer 1: 40 -> 2 (pass feat[0] and feat[1])
        push_u32(&mut buf, N_FEAT as u32);
        push_u32(&mut buf, 2);
        for o in 0..2 {
            for i in 0..N_FEAT {
                push_f32(&mut buf, if i == o { 1.0 } else { 0.0 });
            }
        }
        push_f32(&mut buf, 0.0);
        push_f32(&mut buf, 0.0);

        // Layer 2: 2 -> 2 identity
        push_u32(&mut buf, 2);
        push_u32(&mut buf, 2);
        push_f32(&mut buf, 1.0);
        push_f32(&mut buf, 0.0);
        push_f32(&mut buf, 0.0);
        push_f32(&mut buf, 1.0);
        push_f32(&mut buf, 0.0);
        push_f32(&mut buf, 0.0);

        // Layer 3: 2 -> 5
        push_u32(&mut buf, 2);
        push_u32(&mut buf, N_CLASSES as u32);
        let w3 = [
            [0.0, 0.0],
            [2.0, 0.0], // class 1 tracks feat[0]
            [0.0, 2.0], // class 2 tracks feat[1]
            [0.0, 0.0],
            [0.0, 0.0],
        ];
        for row in w3 {
            for v in row {
                push_f32(&mut buf, v);
            }
        }
        for _ in 0..N_CLASSES {
            push_f32(&mut buf, 0.0);
        }

        for _ in 0..N_FEAT {
            push_f32(&mut buf, 0.0);
        }
        for _ in 0..N_FEAT {
            push_f32(&mut buf, 1.0);
        }
        push_f32(&mut buf, temp);
        buf
    }

    fn parse_json_f32_array(json: &str, key: &str) -> Option<Vec<f32>> {
        let needle = format!("\"{key}\"");
        let start = json.find(&needle)? + needle.len();
        let rest = &json[start..];
        let lb = rest.find('[')? + 1;
        let rb = rest[lb..].find(']')?;
        let inner = &rest[lb..lb + rb];
        inner.split(',').map(|s| s.trim().parse::<f32>().ok()).collect()
    }

    #[test]
    fn garbage_and_empty_parse_to_none() {
        assert!(parse_model(&[]).is_none());
        assert!(parse_model(b"NOPE12345678").is_none());
        let mut bad = build_tiny_bin(1.0);
        bad.push(0); // trailing byte
        assert!(parse_model(&bad).is_none());
    }

    #[test]
    fn handcrafted_model_computes_expected_probs() {
        let bin = build_tiny_bin(2.0);
        let mlp = parse_model(&bin).expect("valid tiny bin");
        let mut feat = [0.0f32; N_FEAT];
        feat[0] = 2.0; // logit[1] = 4.0 / 2.0 = 2.0
        feat[1] = -1.0; // clipped by ReLU -> 0.0
        let probs = mlp.probs(&feat).expect("probs");
        let e2 = 2.0f32.exp();
        let denom = e2 + 4.0;
        let expected = [1.0 / denom, e2 / denom, 1.0 / denom, 1.0 / denom, 1.0 / denom];
        for i in 0..N_CLASSES {
            assert!((probs[i] - expected[i]).abs() < 1e-5, "class {i}: {} vs {}", probs[i], expected[i]);
        }
    }

    #[test]
    fn embedded_model_matches_report_reference_when_present() {
        if !model_available() {
            eprintln!("skipping embedded model reference check: shape_mlp.bin not present");
            return;
        }
        let report_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../training/shape_mlp_report.json");
        if !report_path.is_file() {
            eprintln!("skipping embedded model reference check: {:?} not present", report_path);
            return;
        }
        let text = std::fs::read_to_string(&report_path).expect("read report");
        let ref_feat = parse_json_f32_array(&text, "ref_feat").expect("ref_feat");
        let ref_probs = parse_json_f32_array(&text, "ref_probs").expect("ref_probs");
        assert_eq!(ref_feat.len(), N_FEAT);
        assert_eq!(ref_probs.len(), N_CLASSES);
        let feat: [f32; N_FEAT] = ref_feat.try_into().unwrap();
        let got = classify_probs(&feat).expect("classify_probs");
        for i in 0..N_CLASSES {
            assert!(
                (got[i] - ref_probs[i]).abs() < 1e-4,
                "class {i}: rust={} vs python={}",
                got[i],
                ref_probs[i]
            );
        }
    }
}
