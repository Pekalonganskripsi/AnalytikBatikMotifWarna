# Data penelitian

Semua berkas di folder ini adalah data penelitian kerumitan motif dan jumlah
warna pewarna batik. Tidak ada kredensial, data pribadi, atau berkas proyek lain.

## Citra dan provenance

| Berkas | Isi |
| --- | --- |
| `foto/` | 300 citra, 20 motif, 15 citra per motif, dikelompokkan per motif. |
| `audit_citra_digital.csv` | Audit visual 300 citra: `kategori` = `foto` (281) atau `digital` (19); `subtipe` menjelaskan ilustrasi/vektor/line art. |
| `kaggle_sumber.json` | Provenance dataset Kaggle `hydiexe/dataset-fix` versi 1: jumlah berkas, lisensi metadata (CC0), resolusi, dan catatan audit. |

Seluruh citra berasal dari dataset publik Kaggle
[`hydiexe/dataset-fix`](https://www.kaggle.com/datasets/hydiexe/dataset-fix).
Metadata lisensi yang tercatat adalah **CC0**; ini adalah deklarasi sumber, bukan
verifikasi hukum independen. Dataset mentah tidak memuat label kerumitan maupun
jumlah warna; seluruh label berasal dari anotator A1–A3.

Sembilan belas citra kategori `digital` tetap disertakan agar himpunan 300 citra
dapat direproduksi, tetapi dikeluarkan dari analisis utama (n = 281). Citra
tersebut tidak boleh dipakai sebagai contoh visual foto kain.

## Label dan anotasi

| Berkas | Isi |
| --- | --- |
| `123.xlsx` | Tabel final 300 baris. Sheet `warna_300_rater123` memuat `motif`, `nomor`, `file_r1`, `r1_kerumitan`, `r1_warna`, `r2_kerumitan`, `r2_warna`, `r3_kerumitan`, `r3_warna`, `sistem_tanpa_dasar`. `r1_warna` adalah acuan warna final setelah koreksi terdokumentasi. |
| `annotator_agreement.csv` | Label kerumitan A1 dan A2 untuk 300 citra beserta nama berkas. |
| `konsensus_kerumitan.csv` | 53 baris adjudikasi kerumitan A3: label A1/A2/A3, konsensus, dan status. |
| `konsensus_warna.csv` | 9 baris adjudikasi jumlah warna A3. |
| `warna_300_rater123.csv` | Gabungan label kerumitan dan warna A1/A2/A3 serta keluaran sistem per citra. |
| `warna_gabungan.csv` | Gabungan label A1/A2, selisih jumlah warna, dan keluaran sistem. |
| `warna_koreksi.csv` | 15 koreksi jumlah warna: 12 diterapkan dan 3 masih usulan. Contoh: pengecualian putih pada Betawi 1–9; suplemen A2 untuk Bokor Kencono 13–15. |

**Protokol.** A1 dan A2 menilai seluruh 300 citra secara independen tanpa rubrik
atau codebook, tanpa diskusi, dan tanpa melihat keluaran sistem. Pada 300 citra
terdapat 53 sengketa kerumitan dan 58 sengketa warna. A3 mengadjudikasi seluruh
53 sengketa kerumitan dan hanya 9 sengketa warna, dengan rubrik tertulis dan
sembilan foto acuan, tanpa melihat label A1/A2 maupun keluaran sistem.

Untuk kerumitan, konsensus = label A1–A2 saat sepakat atau hasil adjudikasi A3
saat berbeda. Pada 281 foto kain, konsensus sama dengan A1 pada 252 foto (89,7%).
Untuk jumlah warna, acuan adalah label final A1 (`r1_warna`) setelah 12 koreksi
terdokumentasi; 55 dari 281 foto kain berselisih satu warna dari A2 dan tidak
melalui adjudikasi. Karena itu reliabilitas warna adalah kesepakatan dua
anotator, bukan konsensus tiga anotator.

## Luaran analisis

| Berkas | Isi |
| --- | --- |
| `hasil.json` | 300 keluaran analyzer cv-0.4.0: skor kerumitan, kelas, subskor, metrik, jumlah warna, dan palet. Skor ini yang dipakai untuk evaluasi kerumitan. |
| `fitur_motif.json` | Fitur per citra (edge density, entropi GLCM, dimensi fraktal, kepadatan komponen, rasio FFT, LBP, skor, jumlah warna). Dibaca `code/ml_baseline.py`. |
| `evaluasi_konsensus.json` | Evaluasi kerumitan: reliabilitas A1–A2, sistem tanpa prior, dengan prior, prior saja, dekomposisi, PRF, McNemar, sensitivitas ±10%, dan CI bootstrap. |
| `warna_analisis.json` | Analisis warna n = 281 dan n = 300: reliabilitas A1–A2, sistem ambang 15, ablasi kumulatif, grid ambang 10–20, pembanding GMM/median-cut, dan akurasi per nilai acuan. |
| `sensitivitas_citra.json` | Perbandingan ringkas n = 281 (foto kain) vs n = 300 (semua citra). |
| `ml_baseline_output.json` | Luaran baseline ML leave-one-motif-out: enam fitur tangan dan embedding CLIP; akurasi disimpan sebagai fraksi (mis. 0,5765 = 57,65%). |
| `clip_embeddings.npz` | Embedding vision beku CLIP ViT-B/32, 300 × 512, dinormalisasi L2; memuat `emb`, `motif`, `nomor`, `filename`. |
| `extra_metrics.json` | Metrik kerumitan tanpa ambang (Spearman, C-index), ambang bersarang, prior silang anotator, pemeriksaan duplikat, korelasi fitur, audit palet, dan CLIP + fitur tangan. |
| `color_nested.json` | Grid ambang warna 10–20 per citra, ambang bersarang leave-one-motif-out, dan regresi ordinal palet (Ridge/GBR) beserta prediksi per citra. |
| `color_nested_ci.json` | CI bootstrap 95% dan McNemar untuk ambang bersarang serta regresi ordinal palet terhadap ambang tetap 15. |

## Catatan reproduksi

- `motif` dan `nomor` adalah kunci pasangan baris antartabel.
- Nama berkas citra untuk A1 pada `annotator_agreement.csv` dipakai untuk
  memasangkan skor `hasil.json` ke kunci `(motif, nomor)`.
- Angka naskah diambil dari luaran terarsip di atas. `code/reproduce.py`
  menghitung ulang metrik utama dan mencocokkannya dengan JSON terarsip.
- Seluruh angka adalah estimasi internal; tidak ada test set berlabel eksternal.
