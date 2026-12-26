# Kode analisis

| Berkas | Fungsi |
| --- | --- |
| `batik_analyzer.py` | Metode computer vision deterministik versi `cv-0.4.0`: kualitas foto, skor kerumitan motif (Sobel, GLCM, fraktal, FFT, LBP), dan estimasi jumlah warna di CIELAB dengan CIEDE2000 serta segmentasi kain/latar. |
| `reproduce.py` | Menghitung ulang metrik utama dari `data/` dan mencocokkannya dengan `evaluasi_konsensus.json` serta `warna_analisis.json`. |
| `ml_baseline.py` | Baseline pembelajaran mesin tanpa prior motif dengan validasi leave-one-motif-out: enam fitur tangan dan embedding CLIP ViT-B/32. Memverifikasi `data/ml_baseline_output.json`. |
| `extract_clip.py` | Ekstraksi embedding vision beku CLIP ViT-B/32 dari model ONNX. Model tidak disertakan; embedding hasil ekstraksi tersedia di `data/clip_embeddings.npz`. |
| `analysis_extra/run_extra.py` | Metrik kerumitan tanpa ambang dan ambang bersarang, prior silang anotator, pemeriksaan dHash/pHash, korelasi fitur, audit palet, dan CLIP + fitur tangan. |
| `analysis_extra/run_color_nested.py` | Grid ambang warna 10–20, ambang bersarang leave-one-motif-out, dan regresi ordinal palet (Ridge/GBR). |

## Menjalankan

Dari akar repositori:

```bash
python -m pip install -r requirements.txt
python code/reproduce.py
```

Keluaran `reproduce.py` memuat angka utama n = 281 foto kain:

- kerumitan A1–A2: 82,6% tepat, κ 0,734, QWK 0,850, α ordinal 0,866;
- kerumitan tanpa prior: 43,4%, κ 0,085, QWK 0,018;
- kerumitan dengan prior motif: 78,6%, κ 0,664, QWK 0,792;
- prior motif saja: 72,6%;
- jumlah warna A1–A2: 80,4% tepat, 100% ±1, MAE 0,196, ICC 0,953;
- jumlah warna sistem (ambang 15): 24,6% tepat, 74,4% ±1, MAE 1,114, bias +0,580, ICC 0,613;
- sensitivitas n = 300: kerumitan manusia 82,3%, tanpa prior 43,7%, dengan prior 78,0%; warna manusia 80,7%, sistem 23,3%.

Analisis tambahan (`analysis_extra/`):

- kerumitan tanpa ambang: Spearman 0,050; C-index ordinal 0,524;
- ambang kerumitan bersarang LOMO: 29,9% (κ −0,126; QWK −0,200);
- prior silang anotator: A2→A1 75,4%; A1→A2 73,0%; tanpa 7 pasangan hampir-duplikat 78,3%;
- warna ambang bersarang LOMO: 34,9% tepat; MAE 0,936;
- regresi ordinal palet Ridge: 36,7% tepat; MAE 0,872; GBR 34,2%; MAE 0,932;
- CLIP + 6 fitur tangan (linear SVM): 58,0%; macro-F1 0,576; κ 0,356.

Baseline ML:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python code/ml_baseline.py
```

Pada mesin dengan memori kecil, batasi thread OpenBLAS seperti di atas. Skrip
ini memeriksa akurasi dan kappa setiap model terhadap
`data/ml_baseline_output.json`; jika tidak cocok, proses berhenti dengan
`MISMATCH`. Tambahkan `--write` untuk memperbarui arsip dari hitungan saat ini,
lalu jalankan ulang tanpa `--write` untuk verifikasi. Embedding sudah tersedia,
sehingga model ONNX tidak diperlukan.

Analisis tambahan:

```bash
python code/analysis_extra/run_extra.py
python code/analysis_extra/run_color_nested.py
```

Kedua skrip menulis ulang `data/extra_metrics.json` dan
`data/color_nested.json`.

Ekstraksi ulang embedding (opsional):

```bash
python code/extract_clip.py --model /path/clip_vision_quant.onnx
```

Membutuhkan `onnxruntime` dan Pillow. Model vision encoder CLIP ViT-B/32
terkuantisasi tidak disertakan di repositori.

## Catatan metodologis

- Analisis utama memakai 281 foto kain (`kategori = foto`); 19 citra
  digital/vektor dikeluarkan. Seluruh 300 citra dipakai untuk sensitivitas.
- A1 dan A2 menilai tanpa codebook. A3 hanya mengadjudikasi 53 sengketa
  kerumitan dan 9 sengketa warna. Acuan warna adalah label final A1 setelah 12
  koreksi terdokumentasi; 55 dari 281 foto kain berselisih satu warna dari A2
  dan tidak melalui adjudikasi.
- Prior motif adalah informasi label eksternal, bukan fitur citra: rata-rata
  label ordinal A1 foto lain dalam motif yang sama + 0,1 × z skor visual
  (leave-one-out).
- Bobot `0,32/0,28/0,22/0,18`, ambang `35/68`, dan ambang warna `15` adalah
  nilai awal eksploratif. Grid ambang 10–20 dilaporkan lengkap di
  `warna_analisis.json`.
- Tidak ada test set berlabel eksternal; semua angka adalah estimasi internal.
