# Tasks 001 — VectorAnything Pure Rust (`gpui-kit` + workspace 2 crate)

**Prasyarat:** Semua task implementasi baru dijalankan **setelah** OQ-2..OQ-6 di `spec.md` dikonfirmasi.

## Phase 0 — Verifikasi & Keputusan
- [x] **T000** Pelajari arsitektur UI & build cepat di `F:\JS\Aetheria` (`gpui-kit = "1"`, workspace crate kecil, `rust-lld.exe`, profil dev/test/release, `engine`/`no-engine` + stub).
- [ ] **T001** Jawab OQ-2..OQ-6 di `specs/001-pure-rust-gpui/spec.md` (plus keputusan track/exclude `.specify/` & `specs/`).
- [ ] **T002** Verifikasi compile probe `core/tracer` dengan `vectorcraft-trace` (rev `2007dc961be1eba29cb8df9559c2584b30363fc9`) native Windows (`cargo check` / `build`), catat isu `kurbo` bila ada.
- [ ] **T003** Verifikasi minimal window `gpui-kit = "1"` (`1.1.0`) + `rust-lld.exe` di Windows terbuka mulus.

## Phase 1 — Scaffolding Workspace & Profil Build Cepat
- [ ] **T010** Tambah `.cargo/config.toml` (`linker = "rust-lld.exe"`) dan `.gitignore` (`target/`, `Cargo.lock`).
- [ ] **T011** Ubah root `Cargo.toml` menjadi `[workspace]` (`members = ["core/tracer", "ui"]`, `default-members = ["ui"]`) + profil `dev`/`test`/`release` ala `F:\JS\Aetheria`.
- [ ] **T012** Buat `ui/Cargo.toml` dengan `gpui-kit`, `features = { default = ["engine"], engine = ["dep:tracer"], no-engine = [] }`, dan `rfd`.

## Phase 2 — Engine Crate (`core/tracer`)
- [ ] **T020** `core/tracer/src/params.rs`: `UiMode`, `PresetId` (5 preset), `TraceSettings`, dan mapping ke `vectorcraft_trace::TraceParams`.
- [ ] **T021** `core/tracer/src/bg.rs` *(jika OQ-6 memilih flood-fill kustom)*: hapus latar dari tepi + validasi gambar kosong/transparan.
- [ ] **T022** `core/tracer/src/svg.rs`: konversi `craft_geom::PathData` / `TracedPath` → SVG string murni + statistik palet & byte size.
- [ ] **T023** `core/tracer/src/lib.rs`: `trace_bytes()` / `trace_rgba()` (decode, validasi dimensi/batas piksel, `Raster::new`, `trace`).
- [ ] **T024** Unit test `core/tracer` (5 preset, 3 mode, validasi error, `<svg`/`<path` tanpa `<image>`, statistik palet).
- [ ] **T025** Verifikasi `cargo test -p tracer`.

## Phase 3 — UI Crate (`ui`, `gpui-kit`)
- [ ] **T030** `ui/src/tracer_client.rs`: trait `TracerClient`, impl real (`#[cfg(feature = "engine")]`), dan `TracerStub` (`no-engine` / `--stub`).
- [ ] **T031** `ui/src/theme.rs` + `ui/themes/vectoranything.json`: tema aplikasi via `ThemeRegistry`.
- [ ] **T032** `ui/src/main.rs` + `ui/src/shell/`: jendela `TitleBar`, topbar Bahasa Indonesia, sidebar, workspace (hero kosong + editor).
- [ ] **T033** Input gambar: tombol dialog native (`rfd`), drag-drop (`ExternalPaths`), dan `Ctrl+V` clipboard (`Image` & `ExternalPaths`).
- [ ] **T034** Kontrol sidebar (`ui/src/components/`): info sumber + ganti/hapus, 5 preset, Atur ulang, segmented mode warna, slider (warna/ambang, detail, kehalusan, toleransi), toggle hapus latar.
- [ ] **T035** Integrasi `background_executor` + debounce + `trace_seq` guard + overlay status *"Menjiplak bentuk…"* + pesan error.
- [ ] **T036** Verifikasi build cepat mode stub: `cargo check -p vectoranything-ui --no-default-features --features no-engine`.

## Phase 4 — Pratinjau, Ekspor & Finalisasi
- [ ] **T040** Rasterisasi SVG hasil ke `Arc<RenderImage>` lewat `cx.svg_renderer()`.
- [ ] **T041** Tab **Vektor / Asli** (+ **Banding** sesuai OQ-3), latar checker/krem/gelap, zoom `-` / reset / `+`.
- [ ] **T042** Resultbar: swatch palet (klik → salin hex), statistik (warna, bentuk, ms, ukuran SVG), tombol **Salin SVG** & **Simpan SVG** (`rfd`), toast status.
- [ ] **T043** *(Opsional, sesuai OQ-3)* Tambahkan contoh gambar bawaan di layar awal.
- [ ] **T044** Hapus artefak lama web/WASM (`index.html`, `src/main.rs` lama) sesuai OQ-4.
- [ ] **T045** Jalankan `cargo check --workspace --tests`, `cargo test -p tracer`, `cargo build --release` (catat ukuran binary).
- [ ] **T046** Smoke test manual end-to-end di Windows & push ke branch target.
