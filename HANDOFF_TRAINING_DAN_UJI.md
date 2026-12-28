# Handoff Pindah Komputer, Training Colab L4 & Panduan Pengujian

Panduan ringkas ini merangkum seluruh status proyek, link notebook Colab L4, file lokal yang perlu disalin ke komputer baru, perintah uji, serta daftar langkah lanjutan setelah model hasil training selesai.

---

## 1. Ringkasan Proyek & Prinsip Arsitektur

- **Repo:** `https://github.com/jlsrngo/vectoranything` (branch `main`, HEAD terakhir: **`b470e7b`**)
- **Tujuan utama:** Membangun engine vektorisasi berbasis **kernel logika Rust** + **persepsi ONNX** untuk ilustrasi kompleks (streetwear, komik, halftone, arsiran, kertas kusut, teks kecil) — bukan sekadar logo simpel atau tracing buta ala Corel.
- **Pembagian tugas ketat:**
  - **Model ONNX hanya untuk persepsi** (mask latar, pembersihan raster/de-grain, pemisahan halftone, peta region 6-kelas, mask objek, OCR). Model tidak pernah menulis string `<path>` SVG.
  - **Kernel Rust murni mengerjakan 100% geometri SVG** (fitting kurva, pembersihan warna/lubang huruf, penegakan garis lurus, pencukur duri, rekonstruksi grid `<circle>`/`<rect>`, dan grouping `<g id="obj-...">`).
- **Aturan kerja proyek:**
  1. **Jangan training ML di PC lokal** — selalu gunakan Google Colab GPU minimal **NVIDIA L4 (24 GB VRAM)**.
  2. **Pakai model di bagian ia menang, jangan dipaksakan.**
  3. **Aturan git:** maksimal **3 file per commit**. Jangan pernah meng-commit `.kiro/`, `models/`, `samples/out/`, atau `training/data/`.

---

## 2. Status Progress Terakhir (HEAD `b470e7b`)

Semua unit test sudah hijau:
- `enhance`: **27/27 passed**
- `geom`: **196/196 passed**
- `trace`: **351/351 passed**
- `tracer`: **75/75 passed**
- `cargo check -p vectoranything-ui`: **OK**

### Komponen Kernel Rust (`core/tracer`) yang sudah selesai & aktif
- `core/tracer/src/region_map.rs` — analisis tile `16×16` (`BgPaper`, `FlatFill`, `InkOutline`, `Halftone`, `Hatching`, `DetailText`) + `RegionMap::from_pixel_classes` untuk output `RegionSeg`.
- `core/tracer/src/halftone_kernel.rs` — rekonstruksi mask halftone menjadi `<g id="Halftone"><circle .../></g>`.
- `core/tracer/src/object_group.rs` — grouping semantik `<g id="obj-{id}">` dari mask `SAM`/`EdgeSAM`.
- `core/tracer/src/kernel.rs` — orkestrator `trace_with_kernel` (menerima `PerceptionBundle` opsional).
- `core/tracer/src/cleanup/slivers.rs` — pembersihan sliver AA, false-hue bridge (`segment_dist_clamped`), **lubang huruf tertutup** (`absorb_enclosed_counter_false_hues` dengan pencarian induk **lokal** `±20 px` + cek arah hue OKLab berlawanan), serta guard `foreign_relapse` berbasis OKLab.
- `core/tracer/src/cleanup/neutral_aa.rs` — `guard_ink_white_seams_only` (merapikan piksel AA netral tepat di celah hitam ↔ putih seperti tali hoodie agar tidak tertarik ke warna pastel/lilac).
- `core/tracer/src/cleanup/despike.rs` — 3-pass topology-preserving checkerboard despike.
- `core/tracer/src/cleanup/svg_post.rs` — `optimize_svg_geometry_and_colors` (sudah aktif di `trace_rgba_inner` saat `rapikan >= 15`): promosi bentang lurus `L`, **`shave_collinear_thorns`**, **`smooth_alternating_sawtooth`**, kunci sudut tajam, dan gabung warna OKLab `ΔE`.
- `core/tracer/src/cleanup/ink_merge.rs` — penggabungan charcoal dekat-hitam ke tinta utama.

### Slot & Runner ONNX (`core/enhance`) yang sudah siap
- `core/enhance/src/models.rs` & `core/enhance/src/perception.rs`:
  - `RemoveBg` (`birefnet_lite_fp16.onnx`)
  - `DeGrain` (`scunet_color_real.onnx` + `.data`)
  - `ObjectSeg` (`edgesam_encoder.onnx` + `edgesam_decoder.onnx`)
  - `DeHalftone` (`dehalftone_2head_fp16.onnx`) — *menunggu hasil Colab L4*
  - `RegionSeg` (`region_seg_6cls_fp16.onnx`) — *menunggu hasil Colab L4*
  - `OcrDet` + `OcrRec` + `FontDna` (`ppocrv5_*`, `glyphdna_int8.onnx`)
- `core/enhance/examples/perception_bench.rs` — benchmark live ONNX → `trace_with_kernel`.

### Temuan Empiris Penting (Agar Tidak Diulang di Komputer Baru)
- **Menang besar (1×):** `BiRefNet_lite FP16` + `SCUNet` + `EdgeSAM` + Kernel Rust baru.
  - Bercak kuning nyasar di manset/celana: **0 px**.
  - Lilac di tali hoodie: turun **`329 → 2 px`** (`WHITE_PX = 254`).
  - Bercak cokelat di `SAP STD`: turun **`52 → 8 px`** (`S`, `A`, `S`, `T`, `D` bersih; sisa 1 titik kecil `8 px` di lubang sempit huruf `P`).
  - `dead_chill` `sablon`: `1818.2 KB → 1135.6 KB` (`-35%` node).
  - `primo_pizzakaya` `ilustrasi`: `249.2 KB → 98.4 KB` (detail merah/hitam tetap tajam).
- **Terbukti TIDAK cocok pada komik halftone:** upscaler generik (`SpanArt 2×`, `RealESRGAN Anime 4×`, `RealESR General WDN 4×`).
  - Di crop celana & tali hoodie `SAPSTD`, ketiganya justru **menyatukan/melelehkan titik halftone kotak-kotak** menjadi gumpalan acak atau jaring silang (*crosshatch*) yang menempel ke garis outline.
  - Jadi masalah utama celana & tali hoodie **bukan kurang resolusi**, melainkan **halftone belum dipisahkan dari garis tinta dan warna dasar** sebelum ditrace.
- **OCR (`PP-OCRv5` + `font_curves`):** bekerja baik pada teks blok bersih (`DEAD CHILL` IoU `0.60`, `IZZAKAYA` IoU `0.76`, `671-989-7439` IoU `0.77`), namun teks kecil 2-baris `SAP STD` masih di-skip gate keamanan (`rec=0.68`).

---

## 3. Link Training Google Colab L4 & Lokasi Hasil Model

Semua notebook sudah dioptimasi untuk **minimal NVIDIA L4 (24 GB VRAM)** (`BF16`/`TF32`, `OneCycleLR`, `AUTO_DOWNLOAD = True`):

1. **Prioritas #1 — De-Halftone 2-Head (`ConvNeXt-Tiny`, 2 output: `clean` + `halftone_mask`)**
   - Colab: https://colab.research.google.com/github/jlsrngo/vectoranything/blob/main/training/train_dehalftone_2head.ipynb
   - File lokal: `training/train_dehalftone_2head.ipynb`
   - Letakkan hasil di: **`models/dehalftone_2head_fp16.onnx`**
2. **Prioritas #2 — Region Segmentation 6-Kelas (`SegFormer-B1`)**
   - Colab: https://colab.research.google.com/github/jlsrngo/vectoranything/blob/main/training/train_region_seg.ipynb
   - File lokal: `training/train_region_seg.ipynb`
   - Letakkan hasil di: **`models/region_seg_6cls_fp16.onnx`**
3. **Ekspor Ulang Model Persepsi Pretrained (jika tidak menyalin `models/` dari PC lama)**
   - Colab: https://colab.research.google.com/github/jlsrngo/vectoranything/blob/main/training/export_perception_onnx.ipynb
   - Menghasilkan: `birefnet_lite_fp16.onnx`, `scunet_color_real.onnx` (+ `.data`), `edgesam_encoder.onnx`, `edgesam_decoder.onnx`.
4. **Opsional — Shape MLP Kecil (`core/trace`)**
   - Colab: https://colab.research.google.com/github/jlsrngo/vectoranything/blob/main/training/train_shape_mlp.ipynb
   - Letakkan hasil di: **`core/trace/src/shape_ai/weights.bin`**

---

## 4. File Lokal yang Wajib Disalin ke Komputer Baru (Tidak Ada di Git)

### A. Folder `models/`
Salin seluruh isi folder `models/` dari PC lama ke `models/` di PC baru (terutama file wajib berikut):
- Runtime: `onnxruntime.dll`, `onnxruntime_providers_shared.dll`
- Persepsi:
  - `birefnet_lite_fp16.onnx` (`~109 MB`)
  - `scunet_color_real.onnx` (`~3.6 MB`) **wajib bersama** `scunet_color_real_psnr.onnx.data` (`~70 MB`)
  - `edgesam_encoder.onnx` (`~21 MB`), `edgesam_decoder.onnx` (`~15 MB`)
- OCR & Font:
  - `ppocrv5_mobile_det.onnx`, `ppocrv5_latin_rec.onnx`, `ppocrv5_latin_dict.txt`, `ppocrv5_cls.onnx`
  - `glyphdna_int8.onnx`
  - `storia_fonts_mapping.yaml`, `storia_model_config.yaml`
- Model tambahan (sudah ada):
  - `vectorclean_2x_v2_fp16.onnx`, `vectorclean_2x_fp16.onnx`, `vectorrefine_1x_fp16.onnx`
  - `pathrefiner_128_fp16.onnx`
  - `lineart/contour.onnx`, `lineart/opensketch.onnx`
  - `RealESRGAN_x4plus_anime_6B.onnx`, `realesr-general-wdn-x4v3.onnx`
  - `restorer.onnx`, `u2netp.onnx`
- **Tambahkan setelah Colab selesai:**
  - `models/dehalftone_2head_fp16.onnx`
  - `models/region_seg_6cls_fp16.onnx`

### B. Folder `samples/target/`
Pastikan 3 gambar target ikut disalin ke `samples/target/`:
- `samples/target/primo_pizzakaya.jpg` (`736×920`)
- `samples/target/dead_chill.jpg` (`736×920`)
- `samples/target/sapstd_return_of_hope.jpg` (`1200×1600`)

---

## 5. Setup & Perintah Pengujian di Komputer Baru (Windows PowerShell)

```powershell
# 1. Clone atau pull kode terbaru
git clone https://github.com/jlsrngo/vectoranything.git
cd vectoranything
# (jika sudah ada repo): git pull origin main

# 2. Pastikan model Colab sudah ada di folder models/
Get-ChildItem .\models -Filter "*.onnx" | Select-Object Name, Length

# 3. Verifikasi seluruh unit test & build UI
cargo test -p geom -p trace -p tracer -p enhance
cargo check -p vectoranything-ui

# 4. Jalankan diagnostik kernel murni (output ke samples/out/diag_report.md)
cargo run --release -p tracer --example target_diag

# 5. Jalankan benchmark ONNX -> Rust Kernel (output ke samples/out/perception_bench_report.md)
cargo run --release -p enhance --features onnx --example perception_bench

# 6. Jalankan aplikasi desktop
cargo run --release -p vectoranything-ui
```

> Catatan: Jika ingin menjalankan `perception_bench` dan membandingkan sebelum/sesudah model Colab, simpan dulu laporan `samples/out/perception_bench_report.md` sebelum menaruh `dehalftone_2head_fp16.onnx` dan `region_seg_6cls_fp16.onnx`.

---

## 6. Checklist Evaluasi Visual Setelah Training Selesai

Periksa **langsung hasil render SVG** (bukan hanya angka path/node):

1. **`sapstd_return_of_hope.jpg`**
   - [ ] Area **arsiran kotak-kotak di celana cokelat** tidak lagi menyatu jadi gumpalan gerigi hitam — warna dasar celana cokelat rata, arsiran terpisah bersih (atau direkonstruksi `<circle>`/`<rect>` rapi).
   - [ ] **Garis lipatan lurus** di celana & bawah lengan bersih dan tegas.
   - [ ] **Tali hoodie** putih bersih (0 lilac), lurus, tanpa duri halftone di sisinya.
   - [ ] **Manset hoodie** bebas bintik kuning/cyan/lilac.
   - [ ] **`SAP STD`** bersih di dalam semua lubang huruf (termasuk sisa titik cokelat `8 px` di `P`).
   - [ ] **`saputrostudio@gmail.com`** terbaca rapi (tidak hancur oleh halftone di belakangnya).
   - [ ] **Wajah, mata, bulu mata, api merah** tetap halus (tidak ikut terpotong lurus).
2. **`primo_pizzakaya.jpg`**
   - [ ] Ombak Godzilla & bayangan meriam (halftone) tidak meledakkan jumlah path.
   - [ ] Nomor telepon `671-989-7439` & papan catur merah tetap utuh (tidak terpotong `BiRefNet`).
3. **`dead_chill.jpg`**
   - [ ] Kertas kusut luar hilang bersih (dibantu `BiRefNet` + `SCUNet`).
   - [ ] Es batu putih di dalam desain tetap putih (tidak terhapus).

---

## 7. Daftar TODO Lanjutan (Siap Lanjut di Komputer Baru)

Setelah `dehalftone_2head_fp16.onnx` dan `region_seg_6cls_fp16.onnx` sudah ditaruh di `models/`, ini 4 langkah berikutnya yang paling berdampak:

1. **Aktifkan `DeHalftone` & `RegionSeg` di `core/enhance/examples/perception_bench.rs`:**
   - Panggil `enhancer.dehalftone_rgba(...)` dan `enhancer.segment_regions_rgba(...)` lalu masukkan ke `PerceptionBundle` (`dehalftone_clean_rgba`, `halftone_mask`, `region_classes`).
   - Uji 5 model penuh pada `samples/target/` dan bandingkan visual sebelum vs sesudah.
2. **Sambungkan `trace_with_kernel` penuh ke aplikasi desktop (`ui/src/app/tracing.rs`):**
   - Saat ini aplikasi desktop masih memanggil `trace_rgba` standar — belum otomatis menyalakan orkestrasi `BiRefNet_lite` + `SCUNet` + `EdgeSAM` + `DeHalftone` + `RegionSeg`.
3. **Jika pola arsiran kotak-kotak rapat (seperti celana `SAPSTD`) masih belum cukup bersih pada v1:**
   - Tambahkan generator pola **square/diamond halftone screen rapat yang menempel tepi garis hitam** ke `training/train_dehalftone_2head.ipynb` + masukkan crop desain asli ke `CUSTOM_ART_DIR` untuk 1× fine-tune di Colab L4.
   - Tambahkan opsi rekonstruksi grid `<rect>` (selain `<circle>`) di `core/tracer/src/halftone_kernel.rs`.
4. **Penyempurnaan geometri & OCR opsional:**
   - Stabilisasi lebar garis paralel (*ribbon*) untuk tali hoodie tipis agar ketebalannya seragam.
   - Perbaiki deteksi/gate OCR untuk teks kecil bertumpuk 2 baris seperti `SAP STD`.
