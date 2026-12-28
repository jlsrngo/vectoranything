#!/usr/bin/env python3
"""Merge a trained Qwen3-VL-2B Clipen-Pipe LoRA adapter into the base model and
export standalone GGUF weights + multimodal projector (`mmproj`) for local
`llama-server` inference with VectorAnything Engine v2 (`AI Clipen`).

Usage (Colab or local machine with GPU/RAM):
    python training/export_clipen_gguf.py \
        --lora /content/drive/MyDrive/VectorAnything_Training/qwen3vl_clipen_lora_v2/lora_epoch_2 \
        --out  /content/drive/MyDrive/VectorAnything_Training/clipen_gguf_v2 \
        --quant Q8_0
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def merge_lora(base_model_id: str, lora_dir: Path, merged_dir: Path) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    print(f"Merging {lora_dir} into {base_model_id} -> {merged_dir}")
    merged_dir.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(base_model_id)
    base = AutoModelForImageTextToText.from_pretrained(
        base_model_id,
        dtype=torch.bfloat16,
        device_map="cpu",
    )
    model = PeftModel.from_pretrained(base, str(lora_dir))
    merged = model.merge_and_unload()
    merged.save_pretrained(merged_dir, safe_serialization=True)
    processor.save_pretrained(merged_dir)
    print("Merged standalone HuggingFace model saved:", merged_dir)


def convert_to_gguf(merged_dir: Path, out_dir: Path, llama_cpp_dir: Path, quant: str) -> tuple[Path, Path]:
    if not llama_cpp_dir.exists():
        run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_cpp_dir)])

    conv_script = llama_cpp_dir / "convert_hf_to_gguf.py"
    if not conv_script.exists():
        raise FileNotFoundError(f"convert_hf_to_gguf.py not found in {llama_cpp_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_type = quant.lower()
    if out_type not in ("f16", "bf16", "q8_0"):
        # Convert to f16 first, then quantize if llama-quantize is built
        base_gguf = out_dir / "qwen3vl_clipen_f16.gguf"
        run([sys.executable, str(conv_script), str(merged_dir), "--outfile", str(base_gguf), "--outtype", "f16"])
        qbin = shutil.which("llama-quantize")
        if qbin:
            final_gguf = out_dir / f"qwen3vl_clipen_{quant}.gguf"
            run([qbin, str(base_gguf), str(final_gguf), quant])
            base_gguf.unlink(missing_ok=True)
        else:
            print("WARNING: llama-quantize not found in PATH; keeping f16 GGUF.")
            final_gguf = base_gguf
    else:
        final_gguf = out_dir / f"qwen3vl_clipen_{out_type}.gguf"
        run([sys.executable, str(conv_script), str(merged_dir), "--outfile", str(final_gguf), "--outtype", out_type])

    mmproj_gguf = out_dir / "qwen3vl_clipen_mmproj_f16.gguf"
    run([
        sys.executable,
        str(conv_script),
        str(merged_dir),
        "--mmproj",
        "--outfile",
        str(mmproj_gguf),
        "--outtype",
        "f16",
    ])
    return final_gguf, mmproj_gguf


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Qwen3-VL Clipen LoRA and export GGUF + mmproj.")
    parser.add_argument("--base", default="Qwen/Qwen3-VL-2B-Instruct", help="HuggingFace base model ID")
    parser.add_argument("--lora", required=True, type=Path, help="Path to trained LoRA directory (e.g. lora_epoch_2)")
    parser.add_argument("--out", required=True, type=Path, help="Output directory for GGUF files")
    parser.add_argument("--quant", default="Q8_0", help="GGUF quantization: Q8_0 (recommended), F16, BF16, Q4_K_M")
    parser.add_argument("--llama-cpp", default=Path("/tmp/llama.cpp"), type=Path, help="Path to llama.cpp checkout")
    parser.add_argument("--skip-merge", action="store_true", help="Reuse existing merged_hf directory inside --out")
    args = parser.parse_args()

    merged_dir = args.out / "merged_hf"
    if not args.skip_merge:
        merge_lora(args.base, args.lora, merged_dir)
    gguf_path, mmproj_path = convert_to_gguf(merged_dir, args.out, args.llama_cpp, args.quant)

    print("\n=== EXPORT COMPLETE ===")
    print("Model GGUF :", gguf_path)
    print("Vision proj:", mmproj_path)
    print("\nRun local VLM server for VectorAnything Engine v2 (AI Clipen):")
    print(f"  llama-server -m \"{gguf_path}\" --mmproj \"{mmproj_path}\" --host 127.0.0.1 --port 8080 -c 2048")


if __name__ == "__main__":
    main()
