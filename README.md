# AnalitikBatikMotifWarna

Repositori data dan kode untuk analisis kerumitan motif dan jumlah warna batik.
Isinya hanya berkas yang berkaitan dengan penelitian ini: notebook analisis,
kode metode, data label/anotasi, citra penelitian, dan luaran evaluasi terarsip.

## Isi repositori

```text
.
├── analisis_batik_motif_warna.ipynb   # Notebook analisis dan verifikasi angka
├── code/
│   ├── batik_analyzer.py              # Metode computer vision (cv-0.3.0)
│   ├── motif_profiles.json            # Profil motif untuk kalibrasi
│   ├── reproduce.py                   # Reproduksi metrik utama via CLI
│   ├── ml_baseline.py                 # Baseline ML tanpa prior (scikit-learn)
│   ├── analisis_uji_pengguna.py       # Analisis deskriptif survei persepsi (n=10)
│   └── README.md
├── data/
│   ├── foto/                          # 300 citra, 20 motif × 15
│   ├── 123.xlsx                       # Tabel label final 300 baris
│   ├── hasil.json                     # Skor dan keluaran analyzer terarsip
│   ├── evaluasi_konsensus.json        # Evaluasi kerumitan sistem
│   ├── warna_analisis.json            # Analisis kesepakatan jumlah warna
│   ├── sensitivitas_citra.json        # Analisis sensitivitas n=281
│   ├── audit_citra_digital.csv        # Audit 19 citra digital/vektor
│   ├── fitur_motif.json               # Fitur motif per citra (keluaran analyzer)
│   ├── ml_baseline_output.json        # Keluaran baseline ML (code/ml_baseline.py)
│   ├── uji_pengguna_profil.csv        # Profil 10 responden (anonim, tanpa usia)
│   ├── uji_pengguna_persepsi.csv      # Persepsi P1–P5 + kepercayaan (1–5)
│   ├── uji_pengguna_sus.csv           # 10 item SUS + skor 0–100
│   ├── uji_pengguna_komentar.csv      # Masukan terbuka responden
│   └── README.md                      # Dokumentasi setiap berkas data
└── requirements.txt
```

## Menjalankan

```bash
git clone https://github.com/Pekalonganskripsi/AnalytikBatikMotifWarna.git
cd AnalytikBatikMotifWarna
python -m pip install -r requirements.txt
python code/reproduce.py
python code/ml_baseline.py   # baseline ML (butuh scikit-learn)
python code/analisis_uji_pengguna.py   # survei persepsi pengguna (n=10)
```

Untuk melihat analisis langkah demi langkah, buka
`analisis_batik_motif_warna.ipynb` dengan Jupyter atau VS Code. Notebook
dapat dijalankan dari awal tanpa langkah persiapan tambahan selain
`requirements.txt`.

## Angka utama yang direproduksi

| Metrik | Hasil |
| --- | ---: |
| Dataset utama | 300 citra, 20 motif, 15 citra/motif |
| Citra digital/vektor (audit) | 19 dari 300 (6,3%) |
| Kesepakatan kerumitan A1–A2 | 82,3%; kappa 0,732; QWK 0,851 |
| Sistem kerumitan vs A1 | 84,3%; QWK 0,832 |
| Sistem kerumitan vs konsensus | 78,0%; kappa 0,655; QWK 0,784; macro-F1 0,764 |
| Sistem kerumitan, prior motif saja | 74,0% (vs konsensus) |
| Jumlah warna manusia (label final) | 242/300 (80,7%); MAE 0,193; ICC(2,1) 0,953 |
| Jumlah warna sistem vs rater 1 | 106/300 (35,3%); MAE 0,897; ICC(2,1) 0,668 |
| Sensitivitas tanpa 19 citra digital (n=281) | akurasi sistem 78,6%; QWK 0,792 |
| Alpha Krippendorff (A1–A2) | kerumitan 0,850; warna 0,952 |
| Kerumitan tanpa prior motif (visual murni) | 44,0% vs konsensus |
| Beban koreksi warna (sistem vs A1) | 64,7% perlu koreksi; 81,0% dalam ±1 warna |
| Baseline ML tanpa prior (leave-one-motif-out) | ordinal GBR 41,0%; Ridge 41,7%; RF 37,3%; SVM 34,7% |
| Survei persepsi pengguna (n=10, berbasis demo) | SUS rerata 86,2 (SD 5,2); persepsi 4,46/5; kepercayaan 4,30/5 |
| Profil responden | 6 pengrajin, 2 pemilik butik, 2 konsumen; pengalaman median 10 tahun |

Angka di atas berasal dari berkas terarsip di `data/`. Notebook juga menghitung
ulang metrik dari `123.xlsx`, `hasil.json`, dan `annotator_agreement.csv`, lalu
mencocokkannya dengan `evaluasi_konsensus.json`, `warna_analisis.json`, dan
`sensitivitas_citra.json`. Metrik survei pengguna dihitung dari CSV anonim
`data/uji_pengguna_*.csv` oleh `code/analisis_uji_pengguna.py` dan notebook.
Survei ini eksploratif (berbasis demo, tanpa pengukuran waktu/kinerja tugas).

## Batasan dan catatan reproduksi

- **Sumber angka naskah adalah luaran terarsip.** Metrik jumlah warna tidak
  dihitung ulang dengan menjalankan analyzer warna saat ini. `batik_analyzer.py`
  disertakan untuk dokumentasi metode dan analisis citra baru; menjalankannya
  dari nol pada 300 citra dapat menghasilkan selisih kecil karena versi
  pustaka numerik atau penyempurnaan implementasi.
- **19 citra digital/vektor tetap ada dalam dataset 300 citra** agar analisis
  utama dapat direproduksi. Daftarnya ada di `data/audit_citra_digital.csv`.
  Citra tersebut tidak boleh dipakai sebagai contoh visual foto kain. Analisis
  sensitivitas tanpa 19 citra itu dilaporkan terpisah (n=281).
- **Tiga suplemen jumlah warna rater 2 untuk Bokor Kencono 13–15** dan koreksi
  putih Betawi tercatat di `data/warna_koreksi.csv`.
- **Sumber citra:** seluruh citra batik berasal dari dataset publik Kaggle
  `hydiexe/dataset-fix`, dipakai semata sebagai sumber citra motif; citra mentah
  tidak berlabel kerumitan/warna, sehingga seluruh label murni dari anotator.
- **Survei persepsi pengguna bersifat pendahuluan** (n=10, berbasis demo):
  tidak mengukur waktu penyelesaian atau kinerja tugas, dan data disimpan
  anonim tanpa usia maupun nama. Angka SUS 86,2 menunjukkan penerimaan awal,
  bukan bukti efisiensi kerja.
- Repositori ini tidak memuat kredensial, data pribadi, berkas sesi, atau kode
  proyek lain.
