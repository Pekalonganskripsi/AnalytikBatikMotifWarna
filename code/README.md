# Kode analisis

| Berkas | Fungsi |
| --- | --- |
| `batik_analyzer.py` | Kode metode computer vision deterministik: kualitas foto, skor kerumitan motif (fitur tepi, GLCM, fraktal, FFT, LBP) dan segmentasi jumlah warna di ruang CIELAB. Versi algoritma `cv-0.3.0`. |
| `motif_profiles.json` | Profil rata-rata dan simpangan baku skor visual per motif untuk kalibrasi leave-one-out (bobot 0,10). |
| `reproduce.py` | Menghitung ulang metrik utama dari berkas di `data/` dan mencetak angka yang dipakai naskah (termasuk Alpha Krippendorff, kerumitan tanpa-prior, dan beban koreksi warna). |
| `ml_baseline.py` | Baseline pembelajaran mesin untuk estimasi kerumitan tanpa prior motif (regresi ordinal Gradient Boosting/Ridge, Random Forest, SVM RBF) dengan validasi leave-one-motif-out. Membutuhkan scikit-learn; membaca `data/fitur_motif.json`. |
| `analisis_uji_pengguna.py` | Analisis deskriptif survei persepsi kegunaan pendahuluan (n=10): profil, skor SUS, persepsi P1–P5, kepercayaan. Membaca `data/uji_pengguna_*.csv`. |

## Menjalankan

Dari akar repositori:

```bash
python -m pip install -r requirements.txt
python code/reproduce.py
python code/ml_baseline.py   # baseline ML (butuh scikit-learn)
python code/analisis_uji_pengguna.py   # survei persepsi pengguna (n=10)
```

Keluaran `reproduce.py` harus memuat angka utama berikut:

- reliabilitas kerumitan A1–A2: 82,3%, kappa 0,732, QWK 0,851;
- sistem vs konsensus: akurasi 78,0%, kappa 0,655, QWK 0,784, macro-F1 0,764;
- sistem vs A1: akurasi 84,3%;
- jumlah warna manusia: 80,7% tepat, MAE 0,193, ICC 0,953;
- jumlah warna sistem: 35,3% tepat, MAE 0,897, ICC 0,668;
- sensitivitas tanpa 19 citra digital/vektor (n=281): akurasi sistem 78,6%, QWK 0,792;
- Alpha Krippendorff (A1–A2): kerumitan 0,850, warna 0,952;
- kerumitan tanpa prior motif (visual murni, ambang 35/68): akurasi 44,0%;
- beban koreksi warna: 64,7% usulan perlu koreksi, 81,0% dalam ±1 warna;
- survei persepsi pengguna (n=10): SUS rerata 86,2 (SD 5,2); persepsi 4,46/5; kepercayaan 4,30/5.

## Catatan reproduksi

`reproduce.py` membaca keluaran terarsip `data/hasil.json`, `data/123.xlsx`,
`data/evaluasi_konsensus.json`, dan `data/warna_analisis.json`. Skor kerumitan
sistem dipasangkan ke label melalui nama berkas pada
`data/annotator_agreement.csv`. Evaluasi kerumitan memakai prediksi
leave-one-out di dalam motif: `base + 0,10 * z(skor visual)`.

`batik_analyzer.py` disertakan untuk dokumentasi metode dan untuk menganalisis
citra baru. Menjalankan ulang analyzer dari nol pada 300 citra dapat menghasilkan
sedikit perbedaan angka dibandingkan berkas terarsip karena perbedaan versi
pustaka numerik atau penyempurnaan implementasi. Oleh karena itu, angka naskah
diambil dari berkas hasil terarsip, bukan dihitung ulang dari analyzer saat ini.
