# AnalytikBatikMotifWarna

Repositori data dan kode untuk penelitian **“Reliabilitas Anotator dan Baseline Citra Digital untuk Kerumitan Motif dan Jumlah Warna Pewarna Batik”**. Cakupannya dua atribut visual:
kerumitan motif (ordinal) dan jumlah warna pewarna (diskret). Repositori memuat
label anotator, keluaran sistem, evaluasi, dan baseline pembelajaran mesin.

**Batas klaim.** Tidak ada test set berlabel eksternal. Seluruh angka adalah
estimasi internal pada 281 foto kain (analisis utama) dan 300 citra (analisis
sensitivitas). Angka ini bukan klaim validasi eksternal atau kesiapan produksi.

## Isi repositori

```text
.
├── analisis_batik_motif_warna.ipynb   # Notebook reproduksi angka utama
├── code/
│   ├── batik_analyzer.py              # Metode cv-0.4.0 (warna + kerumitan)
│   ├── extract_clip.py                # Ekstraksi embedding CLIP (ONNX)
│   ├── ml_baseline.py                 # Baseline ML leave-one-motif-out
│   ├── reproduce.py                   # Reproduksi metrik utama
│   ├── analysis_extra/                # Analisis tambahan naskah
│   │   ├── run_extra.py               # Metrik tanpa ambang, prior silang, duplikat, audit
│   │   └── run_color_nested.py        # Ambang warna bersarang + regresi ordinal palet
│   └── README.md
├── data/
│   ├── foto/                          # 300 citra, 20 motif × 15
│   ├── 123.xlsx                       # Label final A1/A2/A3 + keluaran sistem
│   ├── annotator_agreement.csv        # Label kerumitan A1 dan A2
│   ├── audit_citra_digital.csv        # Kategori foto (281) vs digital (19)
│   ├── kaggle_sumber.json             # Provenance, lisensi, resolusi dataset
│   ├── clip_embeddings.npz            # Embedding CLIP ViT-B/32 (300 × 512)
│   ├── evaluasi_konsensus.json        # Evaluasi kerumitan (manusia + sistem)
│   ├── extra_metrics.json             # Metrik tanpa ambang, prior silang, duplikat, audit
│   ├── color_nested.json              # Ambang warna bersarang + regresi ordinal palet
│   ├── color_nested_ci.json           # CI bootstrap dan McNemar ambang/ordinal
│   ├── fitur_motif.json               # Fitur analyzer per citra
│   ├── hasil.json                     # Skor, kelas, jumlah warna, palet
│   ├── konsensus_kerumitan.csv        # 53 adjudikasi kerumitan A3
│   ├── konsensus_warna.csv            # 9 adjudikasi warna A3
│   ├── ml_baseline_output.json        # Luaran baseline ML
│   ├── sensitivitas_citra.json        # Perbandingan n=281 vs n=300
│   ├── warna_300_rater123.csv         # Gabungan label warna/kerumitan
│   ├── warna_analisis.json            # Ablasi, grid ambang, pembanding warna
│   ├── warna_gabungan.csv             # Label A1/A2 + keluaran sistem
│   ├── warna_koreksi.csv              # 15 koreksi warna (12 diterapkan, 3 usulan)
│   └── README.md
└── requirements.txt
```

## Menjalankan

```bash
git clone https://github.com/Pekalonganskripsi/AnalytikBatikMotifWarna.git
cd AnalytikBatikMotifWarna
python -m pip install -r requirements.txt

python code/reproduce.py
```

`reproduce.py` menghitung ulang metrik utama dari `data/123.xlsx`,
`annotator_agreement.csv`, `konsensus_kerumitan.csv`, `hasil.json`, dan
`audit_citra_digital.csv`, lalu mencocokkannya dengan `evaluasi_konsensus.json`
dan `warna_analisis.json`.

Baseline pembelajaran mesin:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python code/ml_baseline.py
```

Skrip ini memverifikasi ulang `data/ml_baseline_output.json`. Pada mesin dengan
memori kecil, batasi jumlah thread OpenBLAS seperti di atas; prosesnya memakai
scikit-learn dan dapat memakan waktu beberapa menit. Embedding CLIP sudah
tersedia di `data/clip_embeddings.npz`, sehingga model ONNX tidak diperlukan
untuk menjalankan baseline. Tambahkan `--write` bila arsip perlu diperbarui dari
hitungan saat ini, lalu jalankan ulang tanpa `--write` untuk verifikasi.

Analisis tambahan naskah (metrik tanpa ambang, prior silang, duplikat, korelasi
fitur, audit palet, dan ambang warna bersarang):

```bash
python code/analysis_extra/run_extra.py
python code/analysis_extra/run_color_nested.py
```

Kedua skrip memerlukan dependensi pada `requirements.txt` dan menulis ulang
`data/extra_metrics.json` serta `data/color_nested.json`.

Untuk mengekstrak ulang embedding dari model ONNX:

```bash
python code/extract_clip.py --model /path/clip_vision_quant.onnx
```

Model tidak disertakan di repositori. Skrip ini membutuhkan `onnxruntime`.

## Angka utama (n = 281 foto kain)

| Metrik | Hasil |
| --- | ---: |
| Kerumitan manusia A1–A2 | 82,6% tepat; κ 0,734; QWK 0,850; α ordinal 0,866 |
| Kerumitan sistem tanpa prior | 43,4% (95% CI 37,7–49,1); κ 0,085; QWK 0,018 |
| Kerumitan sistem dengan prior motif | 78,6% (74,0–83,3); κ 0,664; QWK 0,792 |
| Prior motif saja | 72,6%; κ 0,569; QWK 0,724 |
| Baseline 6 fitur tangan (terbaik) | Ridge ordinal 44,1%; κ 0,085 |
| Baseline CLIP ViT-B/32 (linear SVM, LOMO) | 57,7%; macro-F1 0,575; κ 0,352 |
| Baseline CLIP + 6 fitur tangan (linear SVM) | 58,0%; macro-F1 0,576; κ 0,356 |
| Kerumitan tanpa ambang | Spearman 0,050; C-index ordinal 0,524 |
| Kerumitan ambang bersarang LOMO | 29,9%; κ −0,126; QWK −0,200 |
| Prior silang anotator | A2→A1 75,4%; A1→A2 73,0% |
| Prior tanpa 7 pasangan hampir-duplikat | 78,3%; κ 0,658; QWK 0,787 |
| Jumlah warna manusia A1–A2 | 80,4% tepat; 100% ±1; MAE 0,196; ICC 0,953 |
| Jumlah warna sistem, ambang 15 | 24,6% tepat; 74,4% ±1; MAE 1,114; bias +0,580; ICC 0,613 |
| Ablasi warna | K-means 0,0%; +merge 20,3%; +area 19,9%; +segmentasi 24,6% |
| Pembanding warna | GMM 26,7%; median-cut 24,2% |
| Warna, ambang bersarang LOMO | 34,9% tepat; ±1 81,9%; MAE 0,936 |
| Warna, regresi ordinal palet (Ridge) | 36,7% tepat; ±1 81,9%; MAE 0,872; bias −0,053 |

Sensitivitas n = 300: kerumitan manusia 82,3%, tanpa prior 43,7%, dengan prior
78,0%, warna manusia 80,7%, warna sistem 23,3%. Arah kesimpulan tidak berubah.

Grid ambang CIEDE2000 (n = 281): 10 → 6,8%; 12 → 15,3%; 15 → 24,6%;
18 → 32,0%; 20 → 35,2% tepat. Ambang 15 adalah titik kerja eksploratif, bukan
hasil optimasi; ambang 18 memberi angka lebih baik tetapi tetap internal.
Ambang bersarang memilih 19–20; McNemar terhadap ambang 15: p = 0,008
(bersarang) dan p < 0,001 (regresi ordinal palet).

Audit palet kesalahan warna: pada 156 foto overestimasi, 73 (46,8%) memiliki
klaster area <5%; pada 56 foto underestimasi, 11 (19,6%) memiliki pasangan
warna ΔE <10; pada 69 foto tepat tidak ada pasangan ΔE <10.

## Protokol anotasi dan batas interpretasi

- A1 dan A2 menilai 300 citra secara independen **tanpa codebook/rubrik**.
- Pada 300 citra terdapat 53 sengketa kerumitan dan 58 sengketa warna.
  A3 mengadjudikasi seluruh 53 sengketa kerumitan dan hanya 9 sengketa warna.
- Acuan warna adalah label final A1 setelah 12 koreksi terdokumentasi
  (`warna_koreksi.csv`); 55 dari 281 foto kain masih berselisih satu warna
  dari A2 dan tidak melalui adjudikasi. Karena itu reliabilitas warna adalah
  kesepakatan dua anotator, bukan konsensus tiga anotator.
- Konsensus kerumitan sama dengan A1 pada 252/281 foto, sehingga acuan tidak
  sepenuhnya independen.
- Prior motif adalah **informasi label eksternal**, bukan fitur citra. Ia memakai
  label A1 foto lain dalam motif yang sama (leave-one-out) dan tidak tersedia
  untuk motif baru.
- Bobot `0,32/0,28/0,22/0,18`, ambang `35/68`, dan ambang warna `15` adalah
  nilai awal eksploratif. Sensitivitas ±10% dilaporkan di naskah dan di
  `evaluasi_konsensus.json`.
- 19 citra digital/vektor dikeluarkan dari analisis utama; daftarnya di
  `audit_citra_digital.csv`. Citra tersebut tidak dipakai sebagai contoh visual
  foto kain.

## Sumber data dan lisensi

Citra berasal dari dataset publik Kaggle `hydiexe/dataset-fix` versi 1. Metadata
lisensi yang tercatat di Kaggle adalah **CC0**; ini adalah metadata yang
dideklarasikan sumber, bukan verifikasi hukum independen. Label kerumitan dan
jumlah warna tidak ada di dataset mentah; seluruh label berasal dari anotator.
Rincian provenance, jumlah berkas, dan resolusi ada di `data/kaggle_sumber.json`.

Repositori tidak memuat kredensial, data pribadi, berkas sesi, atau kode proyek
lain.
