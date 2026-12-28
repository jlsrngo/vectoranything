# Panduan Model AI Lokal — VectorAnything

Semua model bersifat **100% lokal & opsional**. Letakkan file `.onnx` di folder `models/` sejajar dengan executable atau root proyek (atau pilih file `.onnx` dari lokasi mana pun lewat tombol **Pilih model .onnx…** di sidebar).

Engine `core/enhance` otomatis mendeteksi:
- Presisi **FP16** maupun **FP32** (FP16 lebih kecil 2× dan lebih cepat di GPU/DirectML)
- Skala **1×, 2×, 3×, atau 4×** dari bentuk output model
- Resolusi input model hapus latar (320×320 / 512×512 / 1024×1024)

---

## Rekomendasi Model Ringan (< 100 MB, Cocok untuk PC Rumahan)

| Slot UI | Nama File Prioritas di `models/` | Ukuran Perkiraan | Kegunaan |
|---|---|---|---|
| **SPAN Art** *(Rekomendasi utama)* | `2x_ModernSpanimationV1_fp16.onnx` atau `2x_ModernSpanimationV1.onnx` *(alternatif: `2x_HFA2k_LUDVAE_SPAN.onnx`)* | **~2–4 MB** | Tajamkan logo, ilustrasi flat, dan garis tanpa halo sebelum tracing. 6–7× lebih cepat dari Real-ESRGAN 4×. |
| **SPAN Foto** | `2x_NomosUni_span_multijpg_fp16.onnx` atau `2x_NomosUni_span_multijpg.onnx` *(alternatif: `2x_NomosUni_compact_otf.onnx`)* | **~2–4 MB** | Bersihkan artefak kompresi JPEG & noise pada foto/gambar umum sebelum tracing. |
| **Logo 1×** | `restorer_fp16.onnx` atau `restorer.onnx` (`Logolabs/inkvec-denoiser-001`, Apache-2.0) | **~38 MB** (FP16) / ~76 MB (FP32) | Pulihkan logo & flat-art beresolusi menengah/tinggi pada skala **1× asli** (dengan *white-composite*, padding kelipatan 16, dan *extreme-snap*). |
| **Hapus Latar AI** | `birefnet_lite_fp16.onnx` / `isnet-general-use.onnx` / `modnet.onnx` *(fallback: `u2netp.onnx`)* | **~4.7–88 MB** | Pisahkan subjek utama dari latar foto kompleks (mendukung resolusi hingga 1024×1024 + dekontaminasi warna tepi). |

> **Kompatibilitas lama:** Jika Anda sudah memiliki `RealESRGAN_x4plus_anime_6B.onnx` atau `realesr-general-wdn-x4v3.onnx` di folder `models/`, keduanya tetap terbaca otomatis sebagai fallback untuk slot **SPAN Art** dan **SPAN Foto** dengan deteksi skala 4× otomatis.

---

## Sumber Model & Konversi ke ONNX

- **SPAN 2× (OpenModelDB):** cari `2x-ModernSpanimationV1`, `2x-HFA2k-LUDVAE-SPAN`, atau `2x-NomosUni-span-multijpg` di [openmodeldb.info](https://openmodeldb.info/) lalu konversi `.pth` → `.onnx` (FP16/FP32) lewat **chaiNNer** atau `spandrel`.
- **Logolabs Restorer:** `Logolabs/inkvec-denoiser-001` di Hugging Face (`restorer.onnx`).
- **Hapus Latar:** `onnx-community/BiRefNet_lite-ONNX`, `isnet-general-use.onnx`, `modnet.onnx`, atau `u2netp.onnx`.
- **Model Kustom:** Anda bisa memuat model `.onnx` image-to-image apa saja (1×/2×/4×, FP16/FP32) lewat tombol **Pilih model .onnx…** di sidebar.
