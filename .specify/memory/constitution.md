# Constitution — VectorAnything

## 1. Visi & Stack Inti
- **Pure Rust end-to-end**: mesin penjiplak + antarmuka desktop ditulis 100% dalam Rust.
- **UI**: `gpui-kit = "1"` (`1.1.0`, features: `["gpui-pre", "component", "assets"]`, dev: `+ "test-support"`) — mengikuti pola `F:\JS\Aetheria` (bukan `gpui` mentah).
- **Mesin tracing**: `vectorcraft-trace` (`https://github.com/storytold/vectorcraft`, rev `2007dc961be1eba29cb8df9559c2584b30363fc9`), bukan model generatif VLM.
- **100% lokal**: tidak ada unggahan jaringan, tidak ada telemetri, tidak ada akun, tidak ada dependensi browser/WASM untuk frontend baru.

## 2. Arsitektur Workspace & Build Cepat (pola `F:\JS\Aetheria`)
- **Pecah jadi crate kecil per tanggung jawab** agar rebuild inkremental cepat:
  - `core/tracer` — mesin tracing & serialisasi SVG, bebas dependensi UI.
  - `ui` — antarmuka `gpui-kit` + binary desktop (`default-members = ["ui"]`).
- **UI terpisah dari engine** lewat trait (`TracerClient`) + stub + feature flag `engine` / `no-engine` sehingga UI dapat dikompilasi dan diuji tanpa rebuild engine berat.
- **Linker cepat Windows**: `.cargo/config.toml` memakai `linker = "rust-lld.exe"` untuk `x86_64-pc-windows-msvc`.
- **Profil Cargo**:
  - `dev`: `opt-level = 0`, `debug = "line-tables-only"`, `codegen-units = 16`, `incremental = true`.
  - `dev.package."*"`: `opt-level = 1`, `debug = 0`; dep berat gambar/serialisasi (`image`, `png`, `zune-jpeg`, `flate2`, `skrifa`, `serde`, `serde_json`, `ring`) `opt-level = 2`.
  - `test`: `opt-level = 0`, `debug = "line-tables-only"`, `codegen-units = 16`; `test.package.tracer` `opt-level = 2` agar test tracing cepat sementara `ui` tetap cepat dicompile.
  - `release`: `opt-level = 3`, `lto = "thin"`, `codegen-units = 16`, `strip = true`.
- **Disiplin build**: preflight `cargo check --workspace --tests` sebelum link penuh; `cargo test -p <crate>`; jangan jalankan 2 proses Cargo paralel; jangan ubah `Cargo.toml` tanpa alasan task.

## 3. Bahasa & Identitas Produk
- Nama produk: **VectorAnything**.
- Seluruh teks UI, error, tooltip, status, dan pesan kosong dalam **Bahasa Indonesia** yang ringkas dan jelas.
- Pengidentifikasi kode, nama symbol, error library asli, path file tetap dalam bentuk aslinya.

## 4. Aturan Repositori
- **Batas lama maks 3 file dicabut** (diganti struktur workspace multi-crate seperti `F:\JS\Aetheria`).
- Jangan commit `target/` atau `Cargo.lock` *(perbarui `.gitignore` atau `.git/info/exclude` saat implementasi; pastikan kebijakan tracking `.specify/` & `specs/` jelas)*.
- Riwayat git rapi & fokus per perubahan/area.
- Jangan sentuh kode aplikasi sebelum keputusan terbuka di `spec.md` (`[NEEDS CLARIFICATION]`) dikonfirmasi.

## 5. Standar Kualitas & Kesederhanaan
- Manfaatkan komponen bawaan `gpui-kit` (`TitleBar`, `Button`, `Input`, `menu`, `resizable`, `scroll`, `ThemeRegistry`, `AllAssets`) dan API bawaan GPUI (`svg_renderer`/resvg, `img()`, `canvas()`, `ClipboardItem`, `ExternalPaths`).
- Tambah crate baru hanya jika ada kebutuhan nyata yang tidak dicover stdlib/dep yang sudah ada (mis. `rfd` untuk dialog file native).
- Tidak ada abstraksi spekulatif, config mati, atau scaffolding "untuk nanti".
- Validasi input gambar pada batas baca file (dimensi > 0, batas piksel, ukuran file, format didukung, gambar tidak kosong/full transparan).
- Tracing wajib berjalan di luar thread UI utama; perubahan slider di-debounce dan hasil trace lama yang usang (`trace_seq`) diabaikan.
- Error selalu tampil sebagai pesan UI yang bisa dipahami user, bukan panic/crash.
- Logika non-trivial (`core/tracer`: konversi `PathData` → SVG, mapping parameter, statistik palet, validasi input) wajib punya unit test Rust lewat `cargo test -p tracer`.

## 6. Penanganan Target Lama
- Versi web (`index.html` + WASM ABI di `src/main.rs`) tetap utuh di `main` (`8fcec56`) sampai refactor GPUI disetujui dan siap menggantikan.
