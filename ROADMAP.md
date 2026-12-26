# Peta Pengerjaan — VectorAnything (Pure Rust + AI-Assisted Tracing)

Target: aplikasi desktop **pure Rust** (`gpui-kit`) dengan arsitektur **crate kecil & build cepat** (pola `F:\JS\Aetheria`), mesin vektor **`vectorcraft-trace`**, dan asisten **AI kecil (ONNX 2–9 MB)** sebagai pra-proses sebelum tracing agar hasil SVG mengalahkan tool raster→vektor biasa.

```text
Gambar (PNG/JPG/WEBP/GIF/BMP)
  └─► [Opsional, core/enhance] AI Pre-process (ONNX via `ort`, DirectML/CPU)
        ├─ Denoise / de-JPEG         (realesr-general-wdn-x4v3.onnx, ~4.9 MB)
        ├─ Tajamkan tepi / flat art  (RealESRGAN_x4plus_anime_6B.onnx, ~8.6 MB)
        └─ Hapus latar pintar        (u2netp.onnx, Apache-2.0)
  └─► [Wajib, core/tracer] `vectorcraft-trace`
        ├─ Kuantisasi / sub-pixel edge / denoise
        ├─ Kurva Bézier, snap garis/lingkaran/bentuk, gradient
        └─ Serialisasi SVG murni (tanpa <image>) + statistik palet
  └─► [ui] `gpui-kit` Desktop App
        └─ Preview Vektor / Asli / Banding, zoom, latar, Salin & Simpan SVG
```

---

## Struktur Workspace Target

```text
F:\JS\vector\
├── .cargo/config.toml        # linker = "rust-lld.exe" (x86_64-pc-windows-msvc)
├── .gitignore                # target/, Cargo.lock, models/
├── Cargo.toml                # [workspace], profil dev/test/release ala Aetheria
├── core/
│   ├── tracer/               # Engine tracing + preset + SVG serializer + unit test
│   └── enhance/              # (v2, opsional) ONNX Runtime (`ort`) + download/load model
└── ui/                       # `gpui-kit` (lib + bin), feature engine/no-engine/enhance
```

> Catatan: batas lama "maks 3 file" sudah dicabut. Kode web lama (`index.html`, `src/main.rs`) tetap aman di commit `8fcec56` sampai versi desktop siap menggantikan.

---

## Tahap 0 — Keputusan Awal & Probe (Prasyarat)
- [ ] Putuskan branch git: `main` vs branch baru (`feat/gpui`).
- [ ] Putuskan status tracking `.specify/`, `specs/`, dan `ROADMAP.md` di git.
- [ ] Putuskan **OQ-2..OQ-6** di `specs/001-pure-rust-gpui/spec.md`:
  - `vectorcraft-trace` langsung git dep penuh (`storytold/vectorcraft` rev `2007dc96`) atau engine lama dulu.
  - Scope UI v1 (apakah contoh gambar bawaan & mode Banding masuk v1).
  - Input `.svg` didukung di v1 atau raster saja.
  - Preset `Logo` pakai `Mode::Logo` atau `Mode::Color`.
  - Hapus latar klasik: `ignore_white`/`ignore_background` bawaan atau flood-fill tepi kustom (+ toleransi).
- [ ] Probe kompilasi **`core/tracer`** dengan `vectorcraft-trace` native Windows (cek konflik `kurbo` & waktu compile).
- [ ] Probe jendela minimal **`gpui-kit = "1"` (`1.1.0`)** + **`rust-lld.exe`** di Windows.

**Output tahap 0:** semua keputusan terkunci, risiko compile selesai terpetakan.

---

## Tahap 1 — Fondasi Workspace & Build Cepat
- [ ] Tambah `.cargo/config.toml` (`linker = "rust-lld.exe"`).
- [ ] Tambah `.gitignore` (`target/`, `Cargo.lock`, `models/`).
- [ ] Ubah root `Cargo.toml` jadi `[workspace]` (`members = ["core/tracer", "ui"]`, `default-members = ["ui"]`) + profil `dev` (`line-tables-only`, dep berat `opt-level = 2`), `test` (`tracer` `opt-level = 2`), dan `release` (`lto = "thin"`, `codegen-units = 16`, `strip = true`).
- [ ] Siapkan `ui/Cargo.toml` dengan feature flag:
  - `default = ["engine"]`
  - `engine = ["dep:tracer"]`
  - `no-engine = []` (UI tetap bisa dibangun/diuji instan dengan `TracerStub`).

**Gate:** `cargo check --workspace --tests` hijau & mode `no-engine` compile cepat.

---

## Tahap 2 — Mesin Vektor Deterministik (`core/tracer`)
- [ ] `params.rs`: `UiMode` (`Color`, `Gray`, `Bw`), 5 preset (`Logo`, `Ilustrasi`, `Foto`, `Line art`, `Stiker`), mapping `TraceSettings` → `vectorcraft_trace::TraceParams`.
- [ ] `bg.rs` *(bila OQ-6 memilih flood-fill kustom)*: hapus latar tepi + cek gambar kosong/full transparan.
- [ ] `svg.rs`: konversi `craft_geom::PathData` / `TracedPath` → `<svg>` murni (tanpa `<image>`), hitung warna terpakai, persentase palet, path/shape, byte size.
- [ ] `lib.rs`: `trace_bytes()` / `trace_rgba()` (decode, validasi ukuran/dimensi/alpha, downscale proporsional bila melewati batas, `Raster::new`, `trace`).
- [ ] Unit test: 5 preset, 3 mode, validasi error, integritas SVG, statistik palet.

**Gate:** `cargo test -p tracer` hijau.

---

## Tahap 3 — Aplikasi Desktop v1 (`ui` dengan `gpui-kit`)
- [ ] `tracer_client.rs`: trait `TracerClient` + implementasi real (`engine`) + `TracerStub` (`no-engine` / `--stub`).
- [ ] `theme.rs` + tema JSON via `ThemeRegistry` (seluruh teks Bahasa Indonesia).
- [ ] Window `TitleBar` (`#![cfg_attr(not(test), windows_subsystem = "windows")]`), layout topbar + sidebar + workspace.
- [ ] Impor gambar: tombol buka file native (`rfd`), drag-drop (`ExternalPaths`), tempel clipboard (`Ctrl+V`).
- [ ] Kontrol sidebar: info sumber/ganti/hapus, 5 preset, Atur ulang, mode warna, slider (warna/ambang, detail, kehalusan, toleransi), toggle hapus latar.
- [ ] Trace asinkron di `background_executor` + debounce + `trace_seq` guard + status *"Menjiplak bentuk…"* + tampilan error ramah.
- [ ] Pratinjau: rasterisasi SVG ke `Arc<RenderImage>` (`svg_renderer`), tab **Vektor / Asli** (+ **Banding**), latar checker/krem/gelap, zoom `-` / reset / `+`.
- [ ] Ekspor: resultbar (swatch palet klik-salin, statistik warna/bentuk/ms/ukuran), tombol **Salin SVG** & **Simpan SVG** (`rfd`), toast notifikasi.
- [ ] *(Opsional sesuai OQ-3)* contoh gambar bawaan di layar awal.

**Gate v1:** `cargo test -p tracer`, `cargo check -p vectoranything-ui --no-default-features --features no-engine`, `cargo build --release`, smoke test manual end-to-end di Windows.

---

## Tahap 4 — AI-Assisted Preprocessing (`core/enhance`, v2)
Tujuan: **memperjelas & membersihkan gambar sebelum masuk `core/tracer`**, tanpa memperlambat build dasar (`enhance` sebagai crate & feature flag opsional).

- [ ] Buat `core/enhance` dengan runtime **`ort` (ONNX Runtime)** — dukungan **DirectML** (GPU NVIDIA/AMD/Intel di Windows) dengan fallback otomatis ke **CPU**.
- [ ] **Model manager lokal** (folder data app / `models/`, **tidak** di-commit ke git):
  - Deteksi model tersedia, verifikasi checksum SHA-256, fallback mulus ke mode non-AI bila model belum ada/gagal load.
  - Tombol unduh model opsional hanya atas izin user (default app tetap 100% offline).
- [ ] Integrasi pipeline **tiling** (`[1, 3, H, W]` dinamis, overlap blend supaya tanpa garis sambungan tile):
  - **Denoise / de-JPEG**: `realesr-general-wdn-x4v3.onnx` (~4.9 MB, BSD-3-Clause).
  - **Tajamkan tepi & warna flat**: `RealESRGAN_x4plus_anime_6B.onnx` (~8.6 MB, BSD-3-Clause).
  - **Hapus latar pintar**: `u2netp.onnx` (Apache-2.0, output alpha mask → merge ke RGBA sebelum `core/tracer`).
- [ ] Tambah kontrol UI (tampil jika feature `enhance` aktif):
  - Toggle **Tajamkan dengan AI** (pilihan: *Otomatis / Ilustrasi & Logo / Bersihkan JPEG*).
  - Toggle **Hapus latar AI** (opsional menggantikan / melengkapi flood-fill warna tepi).
  - Progress/status tahap: *Mempertajam gambar…* → *Menjiplak bentuk…*.
- [ ] Cache hasil enhance per `(hash gambar, model)` supaya geser slider tracing **tidak** mengulang inferensi AI.
- [ ] Benchmark & tuning ukuran input: bandingkan hasil **tanpa AI vs dengan AI** (jumlah path, ukuran SVG, ketajaman tepi, waktu proses) pada set gambar uji (logo kecil, screenshot ber-JPEG, ilustrasi, foto, line art).

**Gate v2:** `cargo test -p enhance` + uji banding visual nyata (sebelum vs sesudah AI) & fallback CPU/non-AI terverifikasi.

---

## Tahap 5 — Kualitas & Rilis (v3)
- [ ] Uji perbandingan hasil SVG VectorAnything terhadap tool umum (mis. Potrace/VTracer) pada logo kecil, ilustrasi ber-noise, sketsa, dan foto.
- [ ] Optimasi lanjutan bila perlu: preset **Smart Auto** (otomatis pilih model AI & `Mode::Logo`/`Color`/`BlackAndWhite` berdasar karakteristik gambar).
- [ ] Rapikan dokumentasi, lisensi model (BSD-3-Clause / Apache-2.0), dan packaging binary Windows rilis.

---

## Referensi Dokumen Terkait
- `.specify/memory/constitution.md` — prinsip & aturan arsitektur proyek
- `specs/001-pure-rust-gpui/spec.md` — kebutuhan fungsional, preset, edge case, OQ-2..OQ-6
- `specs/001-pure-rust-gpui/plan.md` — detail teknis & profil build Cargo
- `specs/001-pure-rust-gpui/tasks.md` — checklist task harian Phase 0–4
