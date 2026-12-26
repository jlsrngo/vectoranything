# Spec 001 — VectorAnything Pure Rust (`gpui-kit` + `vectorcraft-trace`)

**Status:** Draft (struktur workspace disepakati; menunggu klarifikasi OQ-2..OQ-6 sebelum implementasi)
**Tanggal:** 2026-12-26
**Branch target:** `main` atau branch baru *(lihat OQ-4)*

## Ringkasan
Mengganti antarmuka web/WASM VectorAnything menjadi aplikasi desktop **pure Rust** berbasis **`gpui-kit`** dengan arsitektur **workspace multi-crate** (mengikuti pola `F:\JS\Aetheria`: crate kecil `core/tracer` + `ui` untuk build cepat) dan mesin penjiplak `vectorcraft-trace`. Seluruh proses berjalan lokal di perangkat pengguna.

## User Stories

### US-1: Impor Gambar
Sebagai pengguna, saya ingin memasukkan gambar lewat:
- tombol **Pilih gambar / Ganti gambar** (dialog file native),
- **drag & drop** file ke jendela aplikasi,
- **tempel dari clipboard** (`Ctrl+V` — data gambar maupun path file),

agar saya bisa langsung mulai menjiplak tanpa proses rumit.

**Acceptance Criteria:**
- Mendukung minimal PNG, JPG/JPEG, WEBP, GIF, BMP *(SVG input: lihat OQ-5)*.
- Gambar yang rusak, tidak didukung, terlalu besar (> 25 MB atau dimensi melampaui batas tracer), atau seluruhnya transparan menampilkan pesan error Bahasa Indonesia di UI tanpa crash.
- Informasi sumber (nama file, dimensi, ukuran) dan thumbnail tampil di sidebar.
- Pengguna dapat menghapus/mengosongkan sumber kembali ke layar awal.

### US-2: Preset Gaya Cepat
Sebagai pengguna, saya ingin memilih satu dari 5 preset gaya yang langsung mengatur parameter dan memicu trace ulang:

| Preset | Mode | `colors` | `detail` | `smoothing` | `threshold` | `removeBg` | `tol` |
|---|---|---:|---:|---:|---:|---|---:|
| Logo | `color` *(atau `Mode::Logo`? OQ-6)* | 7 | 76 | 40 | 55 | `true` | 38 |
| Ilustrasi *(default)* | `color` | 12 | 68 | 52 | 55 | `false` | 34 |
| Foto | `color` | 18 | 74 | 46 | 55 | `false` | 34 |
| Line art | `bw` | 2 | 82 | 22 | 58 | `true` | 40 |
| Stiker | `color` | 8 | 72 | 64 | 55 | `true` | 38 |

**Acceptance Criteria:**
- Preset aktif tersorot jelas.
- Mengubah slider/mode/toggle secara manual melepas status preset aktif (mode kustom).
- Tombol **Atur ulang** mengembalikan preset aktif (atau `Ilustrasi` jika sedang kustom).

### US-3: Pengaturan Trace Manual
Sebagai pengguna, saya ingin mengatur parameter secara langsung:
- **Mode warna**: `Warna` (`color`), `Abu-abu` (`gray`), `Hitam putih` (`bw`).
- **Jumlah warna / abu-abu**: `2..=24` (tampil saat mode `Warna`/`Abu-abu`).
- **Ambang tinta**: `15..=85%` (tampil saat mode `Hitam putih`).
- **Detail bentuk**: `10..=100`.
- **Kehalusan kurva**: `0..=100`.
- **Hapus latar belakang**: toggle on/off.
- **Toleransi latar**: `0..=100` (tampil saat `Hapus latar belakang` aktif dan bukan mode `Hitam putih`).

**Acceptance Criteria:**
- Perubahan parameter di-debounce agar UI tetap responsif saat slider digeser.
- Trace berjalan di background thread; indikator *"Menjiplak bentuk…"* tampil selama proses.
- Jika parameter berubah saat trace sedang berjalan, hasil trace lama tidak boleh menimpa hasil terbaru.

### US-4: Pratinjau Hasil
Sebagai pengguna, saya ingin melihat dan memeriksa hasil SVG:
- Tab tampilan: **Vektor**, **Asli**, **Banding** *(split slider Asli vs Vektor — lihat OQ-3)*.
- Latar pratinjau: papan kotak (checker), krem, gelap.
- Zoom: perkecil, label zoom (klik untuk reset ke pas/100%), perbesar (`50%`–`400%`).
- Bar hasil: palet warna terpakai (klik swatch untuk salin hex `#rrggbb` + indikator transparan bila ada), jumlah warna, jumlah bentuk/path, waktu proses (`ms`), ukuran SVG.

### US-5: Ekspor SVG
Sebagai pengguna, saya ingin:
- **Salin SVG**: menyalin teks SVG utuh ke clipboard.
- **Unduh / Simpan SVG**: membuka dialog simpan native dengan nama default `vectoranything-<nama-dasar>.svg`.

**Acceptance Criteria:**
- Tombol **Salin SVG** dan **Simpan SVG** nonaktif saat belum ada hasil atau sedang menjiplak/error.
- SVG hasil valid (`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 W H" width="W" height="H">...`) dan berisi path vektor murni (bukan `<image>` raster tersemat).
- Notifikasi status singkat muncul saat salin/simpan berhasil atau gagal.

### US-6: Pengalaman Pengembangan Cepat (Developer Experience)
Sebagai pengembang, saya ingin membangun dan menguji UI tanpa menunggu kompilasi ulang engine tracing:
- `ui` dapat dibangun & dijalankan dengan mode stub (`--features no-engine` atau argumen `--stub`).
- Perubahan di `ui` tidak memicu kompilasi ulang `core/tracer` (dan sebaliknya).

## Non-Goals (di luar scope v1)
- Model AI/VLM generatif (seperti `Unlimited-SVG`).
- Editor node Bézier manual di dalam app.
- Upload ke cloud / akun / riwayat online.
- Target Web/WASM untuk frontend `gpui-kit` (app ini native desktop).
- Cross-platform packaging/installer (fokus awal: build & jalan di Windows `x86_64-pc-windows-msvc`).

## Edge Cases
- Gambar sangat kecil (mis. 8×8 px) atau sangat besar (mis. > `MAX_PIXELS` milik `vectorcraft-trace`).
- Gambar transparan penuh atau hasil trace menghasilkan 0 path.
- Clipboard berisi teks biasa atau gambar dengan format non-standar saat `Ctrl+V`.
- Drag-drop banyak file sekaligus: ambil file gambar valid pertama (atau tampilkan pesan bila bukan gambar).
- Pengguna membatalkan dialog Buka / Simpan file: state tidak berubah, tidak ada error.
- Pergantian gambar saat trace sebelumnya masih berjalan: hasil lama dibuang.

## Open Questions (`[NEEDS CLARIFICATION]`)
- ~~**OQ-1 (Batas 3 file repo):**~~ **Selesai** — batas 3 file dicabut, diganti workspace multi-crate (`core/tracer` + `ui`) mengikuti `F:\JS\Aetheria`. *(Masih perlu konfirmasi singkat: `.specify/` + `specs/` di-track di git atau tidak?)*
- **OQ-2 (`vectorcraft-trace` dependency):** Tetap pakai git dep penuh `storytold/vectorcraft` (tarik juga `craft-libs`, compile awal lambat/besar), atau mau fallback/opsi lain (mis. tetap engine lama dulu di `core/tracer` lalu tukar ke `vectorcraft-trace`)?
- **OQ-3 (Scope UI v1):** Fitur mana yang **wajib** di v1 vs ditunda ke v2?
  - Contoh gambar bawaan (`Senja di Bukit`, `Ngopi Dulu`, `Ladang Poppies`).
  - Mode **Banding** (compare split slider).
  - Zoom & pilihan latar (checker/krem/gelap).
- **OQ-4 (Git strategy):** Lanjut timpa di branch `main` atau kerjakan di branch baru dulu (mis. `feat/gpui`)?
- **OQ-5 (Input SVG):** Apakah v1 harus menerima file `.svg` (dirasterisasi dulu lewat `SvgRenderer` / `resvg` sebelum dijiplak), atau cukup format raster (PNG/JPG/WEBP/GIF/BMP)?
- **OQ-6 (Preset Logo & `ignore_color`):** Untuk preset `Logo`, pakai `Mode::Logo` milik `vectorcraft-trace` atau `Mode::Color`? Dan untuk `remove_bg` + `tol`, cukup `ignore_white`/`ignore_background` milik `vectorcraft-trace` atau tambahkan flood-fill tepi kustom sebelum `Raster::new` agar mendukung warna latar non-putih + slider toleransi?
