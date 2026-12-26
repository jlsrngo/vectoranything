# Plan 001 — Arsitektur Workspace Pure Rust (`gpui-kit` + `core/tracer`)

**Status:** Draft (pola workspace & build disepakati; menunggu klarifikasi OQ-2..OQ-6)

## 1. Stack & Dependensi (terverifikasi di lingkungan lokal)
- Toolchain: Rust / Cargo `1.100.1` (`stable-x86_64-pc-windows-msvc`).
- Linker: `rust-lld.exe` (via `.cargo/config.toml`).
- **`ui`**:
  - `gpui-kit = { version = "1", default-features = false, features = ["gpui-pre", "component", "assets"] }` (`1.1.0`, sudah ter-cache lokal dari `F:\JS\Aetheria`).
  - `dev-dependencies`: `gpui-kit` + `"test-support"`.
  - `tracer = { path = "../core/tracer", optional = true }`.
  - Features: `default = ["engine"]`, `engine = ["dep:tracer"]`, `no-engine = []`.
  - `rfd` *(dicek saat implementasi)* — dialog Buka/Simpan file native Windows.
- **`core/tracer`**:
  - `vectorcraft-trace = { git = "https://github.com/storytold/vectorcraft", rev = "2007dc961be1eba29cb8df9559c2584b30363fc9" }` *(OQ-2: tetap penuh atau bertahap)*.
    - Catatan Cargo: `[patch.crates-io]` di repo git dependency diabaikan Cargo, jadi `kurbo` akan resolve dari crates.io (perlu diverifikasi saat build probe).
  - `image` *(versi diselaraskan dengan transitif `gpui-kit`)* — decode file raster ke RGBA8.
  - Tanpa dependensi UI / `gpui-kit` agar tetap ringan dan cepat dikompilasi/diuji terpisah.

## 2. Struktur Workspace (pola ringkas ala `F:\JS\Aetheria`)
```text
F:\JS\vector\
├── .cargo\
│   └── config.toml         # linker = "rust-lld.exe"
├── .gitignore              # target/, Cargo.lock (sesuai kebijakan repo)
├── Cargo.toml              # [workspace], members = ["core/tracer", "ui"], default-members = ["ui"], profiles
├── core\
│   └── tracer\
│       ├── Cargo.toml
│       └── src\
│           ├── lib.rs      # API publik: TraceSettings, TraceOutput, PresetId, trace_bytes()
│           ├── params.rs   # Preset + mapping TraceSettings -> vectorcraft_trace::TraceParams
│           ├── bg.rs       # (opsional, OQ-6) flood-fill remove_background + validasi alpha
│           └── svg.rs      # PathData / TracedPath -> SVG string murni + statistik palet
└── ui\
    ├── Cargo.toml          # lib + bin (windows_subsystem = "windows"), feature engine/no-engine
    ├── themes\
    │   └── vectoranything.json
    └── src\
        ├── main.rs         # entry point gpui_kit::application(), TitleBar, WindowOptions, keybinds
        ├── lib.rs
        ├── theme.rs        # ThemeRegistry loader (light/dark atau krem default)
        ├── tracer_client.rs # trait TracerClient + impl real (feature engine) + TracerStub
        ├── state.rs        # AppState, trace_seq, debounce
        ├── components\     # slider, swatch, dropzone, view tabs, toast
        └── shell\          # topbar, sidebar, workspace (hero + editor + resultbar)
```

> Catatan: tidak menambah crate baru selain 2 crate (`core/tracer`, `ui`) kecuali memang muncul kebutuhan nyata (hindari over-engineering).

## 3. Profil Build Cepat (`Cargo.toml` root)
Meniru `F:\JS\Aetheria\Cargo.toml`:
```toml
[workspace]
resolver = "2"
members = ["core/tracer", "ui"]
default-members = ["ui"]

[profile.dev]
opt-level = 0
debug = "line-tables-only"
codegen-units = 16
incremental = true

[profile.dev.package."*"]
opt-level = 1
debug = 0

[profile.dev.package.image]
opt-level = 2
[profile.dev.package.flate2]
opt-level = 2
[profile.dev.package.png]
opt-level = 2
[profile.dev.package.zune-jpeg]
opt-level = 2
[profile.dev.package.skrifa]
opt-level = 2
[profile.dev.package.serde]
opt-level = 2
[profile.dev.package.serde_json]
opt-level = 2

[profile.test]
opt-level = 0
debug = "line-tables-only"
codegen-units = 16

[profile.test.package."*"]
opt-level = 0
debug = 0

[profile.test.package.tracer]
opt-level = 2

[profile.release]
opt-level = 3
lto = "thin"
codegen-units = 16
strip = true
```

## 4. Kontrak Data & Boundary `core/tracer` ↔ `ui`

### 4.1 Trait `TracerClient` (`ui/src/tracer_client.rs`)
```rust
pub trait TracerClient: Send + Sync {
    fn trace(&self, rgba: &[u8], width: u32, height: u32, settings: &TraceSettings) -> Result<TraceOutput, String>;
}
```
- `#[cfg(feature = "engine")]`: implementasi memanggil `tracer::trace_rgba(...)`.
- `TracerStub` (selalu tersedia, aktif saat `--features no-engine` atau arg `--stub`): mengembalikan SVG dummy cepat untuk pengembangan/uji UI instan.

### 4.2 Mapping `TraceSettings` → `vectorcraft_trace::TraceParams`
- `mode`:
  - `UiMode::Color` → `Mode::Color` (atau `Mode::Logo` untuk preset `Logo` — tunggu OQ-6).
  - `UiMode::Gray` → `Mode::Grayscale`.
  - `UiMode::Bw` → `Mode::BlackAndWhite`.
- `colors`: `settings.colors` (`2..=24`).
- `threshold`: `((settings.threshold.clamp(15, 85) as f32 / 100.0) * 255.0).round() as u8`.
- `paths` (fidelity 0–100): turunan dari `detail` dan `smoothing` (diuji unit test).
- `corners` (0–100): menurun saat `smoothing` naik.
- `noise`: menurun saat `detail` naik.
- `ignore_white` / `ignore_background`: aktif saat `remove_bg == true` *(atau ditambah pra-proses flood-fill `bg.rs` bila OQ-6 meminta toleransi warna latar non-putih)*.
- `method`: `Method::Abutting`, `fills: true`, `strokes: false`.

### 4.3 Konversi `TraceResult.paths` → SVG (`core/tracer/src/svg.rs`)
- Header: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">`
- Untuk tiap `TracedPath`:
  - Konversi `craft_geom::PathData` → string `d` (`M`, `L`, `C`, `Q`, `Z`, angka ringkas).
  - `stroke: None` → `<path fill="#rrggbb" fill-rule="evenodd" d="..."/>`.
  - `stroke: Some(sw)` → `<path fill="none" stroke="#rrggbb" stroke-width="..." stroke-linecap="..." d="..."/>`.
  - `gradient: Some(g)` → `<defs><linearGradient ...>` + `fill="url(#gN)"` bila diaktifkan.
- Tidak pernah mengemisikan elemen `<image>` raster.

## 5. Arsitektur UI `gpui-kit`
- Entry (`ui/src/main.rs`): `#![cfg_attr(not(test), windows_subsystem = "windows")]`, `gpui_kit::application().with_assets(AllAssets).run(...)`, `gpui_kit::init(cx)`, `TitleBar::window_options()`, keybind `ctrl-v` (tempel gambar/path).
- Komponen `gpui-kit` yang dipakai: `TitleBar`, `Button`, `Scrollable`, `ThemeRegistry` (tema JSON), `Icon`/`AllAssets`, serta elemen dasar GPUI (`img()`, `canvas()`, `svg_renderer()`, `ClipboardItem`, `ExternalPaths`).
- Concurrency:
  - Naikkan `trace_seq` tiap jadwal trace.
  - Debounce perubahan slider sebelum memanggil `cx.background_executor().spawn(...)`.
  - Hasil hanya diterapkan bila `seq == self.trace_seq`.

## 6. Risiko & Mitigasi
| Risiko | Mitigasi |
|---|---|
| Fetch/build git `storytold/vectorcraft` lambat atau konflik `kurbo` | Verifikasi dulu di probe terpisah (`core/tracer` compile test); berkat isolasi crate, `ui` tetap cepat dikembangkan dengan `--features no-engine` / `--stub`. |
| Build `gpui-kit` + `vectorcraft-trace` menarik dua versi `image`/`serde` | Selaraskan versi `image`/`serde` di workspace setelah `Cargo.lock` pertama terbentuk. |
| `render_single_frame` SVG besar lambat saat zoom | Rasterisasi sekali per hasil/skala ke `Arc<RenderImage>`; tampilkan lewat `img()`. |
| UI freeze pada gambar besar | Validasi/downscale proporsional + jalankan trace di `background_executor` + `trace_seq` guard. |
| Orphan process saat build lama terputus | Jalankan 1 proses Cargo saja per waktu; preflight `cargo check --workspace --tests` dulu. |

## 7. Strategi Verifikasi
- `cargo check --workspace --tests` (preflight cepat tanpa link).
- `cargo test -p tracer` (mapping preset/mode, validasi input, `PathData` → SVG, palet, `bg.rs`).
- `cargo build -p vectoranything-ui --no-default-features --features no-engine` (pastikan mode stub/UI independen tetap hijau).
- `cargo build --release` (cek ukuran binary & link `rust-lld`).
- Smoke test manual Windows: impor PNG/JPG/WEBP, drag-drop, `Ctrl+V`, 5 preset, 3 mode, hapus latar, error handling, `Salin SVG` & `Simpan SVG`.
