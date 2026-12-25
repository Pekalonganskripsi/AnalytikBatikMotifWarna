# Data penelitian

Semua berkas di folder ini adalah data penelitian analisis motif dan jumlah
warna batik. Tidak ada kredensial, data pribadi, atau berkas proyek lain.

## Citra

| Berkas | Isi |
| --- | --- |
| `foto/` | 300 citra, 20 motif, 15 citra per motif. Berkas dikelompokkan per motif. |
| `audit_citra_digital.csv` | Audit visual 300 citra: `kategori` bernilai `foto` (281) atau `digital` (19). Kolom `subtipe` menjelaskan jenis ilustrasi/vektor/line art. |

**Provenance dan lisensi.** Seluruh citra batik berasal dari dataset publik
Kaggle [`hydiexe/dataset-fix`](https://www.kaggle.com/datasets/hydiexe/dataset-fix)
yang digunakan semata sebagai sumber citra motif batik. Citra mentah dari
sumber tersebut **tidak memuat** label kerumitan maupun jumlah warna; seluruh
label dalam penelitian ini murni diberikan oleh anotator (A1–A3). Citra
digunakan untuk keperluan penelitian sesuai ketentuan lisensi dataset sumber
pada Kaggle. Sebagian citra membawa metadata EXIF kamera konsumen/prosumer.

Sembilan belas citra kategori `digital` tetap disertakan agar dataset 300 citra
dan analisis utama dapat direproduksi. Citra tersebut tidak boleh dipakai
sebagai contoh visual foto kain; analisis sensitivitas tanpa 19 citra itu
dilaporkan terpisah (n=281).

## Tabel dan luaran analisis

| Berkas | Isi |
| --- | --- |
| `123.xlsx` | Tabel final 300 baris. Memuat `motif`, `nomor`, nama berkas rater 1, label kerumitan dan jumlah warna rater 1/2/3, serta `sistem_tanpa_dasar` (jumlah warna sistem tanpa warna dasar). |
| `annotator_agreement.csv` | Label kerumitan rater 1 dan rater 2 untuk 300 citra, beserta nama berkas masing-masing. |
| `konsensus_kerumitan.csv` | 53 baris adjudikasi kerumitan oleh rater 3 (A3): label rater 1/2/3, konsensus, dan status. |
| `konsensus_warna.csv` | 9 baris adjudikasi jumlah warna oleh rater 3. |
| `warna_koreksi.csv` | 15 koreksi jumlah warna: 12 diterapkan dan 3 masih berupa usulan. |
| `warna_300_rater123.csv` | Gabungan label kerumitan dan warna rater 1/2/3 serta keluaran sistem per citra. |
| `warna_gabungan.csv` | Gabungan label rater 1/2, selisih jumlah warna, dan keluaran sistem. |
| `hasil.json` | 300 keluaran analyzer terarsip: nama berkas, skor kerumitan, kelas tebakan, jumlah warna tebakan, dan catatan. Skor inilah yang dipakai untuk evaluasi kerumitan sistem. |
| `warna_analisis.json` | Keluaran analisis kesepakatan jumlah warna pada berbagai tahap koreksi (mentah, koreksi diterapkan, usulan, final), termasuk MAE, ICC, QWK, dan selang kepercayaan. |
| `evaluasi_konsensus.json` | Keluaran evaluasi kerumitan sistem terhadap rater 1, rater 2, dan konsensus: akurasi, kappa, QWK, macro-F1, konfusi, CI bootstrap, subgrup, diagnostik 53 sengketa, dan McNemar. |
| `sensitivitas_citra.json` | Keluaran analisis sensitivitas n=300 vs n=281 foto tanpa 19 citra digital/vektor. |
| `fitur_motif.json` | Fitur motif per citra (edge density, entropi GLCM, dimensi fraktal, kepadatan komponen, rasio FFT, LBP, skor, jumlah warna) — keluaran deterministik `code/batik_analyzer.py` pada `data/foto/`; dibaca `code/ml_baseline.py`. |
| `ml_baseline_output.json` | Keluaran baseline pembelajaran mesin tanpa prior (regresi ordinal Gradient Boosting/Ridge, Random Forest, SVM RBF; leave-one-motif-out). Dihasilkan oleh `code/ml_baseline.py`. |
| `uji_pengguna_profil.csv` | Profil anonim 10 responden survei persepsi: `id`, `peran`, `pengalaman_tahun`, `pernah_pakai_aplikasi` (tanpa nama/usia). |
| `uji_pengguna_persepsi.csv` | Persepsi P1–P5 dan kepercayaan pada usulan sistem, skala 1–5, per responden. |
| `uji_pengguna_sus.csv` | Jawaban 10 item System Usability Scale (S1–S10, skala 1–5) dan skor SUS 0–100 per responden. |
| `uji_pengguna_komentar.csv` | Masukan terbuka responden (membantu, membingungkan, saran); teks telah dipisahkan dari identitas. |

**Survei persepsi pengguna.** Data `uji_pengguna_*.csv` berasal dari studi
persepsi kegunaan pendahuluan (n=10) berbasis demonstrasi alur modul, bukan uji
kinerja tugas atau pengukuran waktu. Data dianonimkan; usia tidak disertakan.
Rerata SUS 86,2 (SD 5,2; median 83,8; rentang 80,0–95,0), persepsi keseluruhan
4,46/5, kepercayaan 4,30/5. Analisis: `code/analisis_uji_pengguna.py`.

## Pemetaan singkat

- `motif` dan `nomor` adalah kunci pasangan baris antartabel.
- Nama berkas citra untuk rater 1 pada `annotator_agreement.csv` dipakai untuk
  memasangkan skor `hasil.json` ke kunci `(motif, nomor)`.
- Konsensus kerumitan = label rater 1 bila rater 1 dan rater 2 sepakat; bila
  tidak sepakat (53 citra), dipakai hasil adjudikasi pada
  `konsensus_kerumitan.csv`.
- Tiga citra Bokor Kencono (nomor 13–15) tidak memiliki angka jumlah warna
  rater 2 pada arsip awal; suplemen dari peneliti (12 Desember 2026) diterapkan
  dan dicatat di `warna_koreksi.csv`. Rincian tahapannya ada di
  `warna_analisis.json`.
