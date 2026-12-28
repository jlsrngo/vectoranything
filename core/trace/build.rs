use std::env;
use std::fs;
use std::path::Path;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/shape_ai/shape_mlp.bin");

    let out_dir = env::var_os("OUT_DIR").expect("OUT_DIR not set");
    let dst = Path::new(&out_dir).join("shape_mlp.bin");
    let src = Path::new("src/shape_ai/shape_mlp.bin");

    if src.is_file() {
        fs::copy(src, &dst).expect("copy shape_mlp.bin to OUT_DIR");
    } else {
        fs::write(&dst, []).expect("write empty shape_mlp.bin placeholder");
    }
}
