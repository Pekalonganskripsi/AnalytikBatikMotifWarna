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
│   └── README.md
├── data/
│   ├── foto/                          # 300 citra, 20 motif × 15
│   ├── 123.xlsx                       # Tabel label final 300 baris
│   ├── hasil.json                     # Skor dan keluaran analyzer terarsip
│   ├── evaluasi_konsensus.json        # Evaluasi kerumitan sistem
│   ├── warna_analisis.json            # Analisis kesepakatan jumlah warna
│   ├── sensitivitas_citra.json        # Analisis sensitivitas n=281
│   ├── audit_citra_digital.csv        # Audit 19 citra digital/vektor
│   └── README.md                      # Dokumentasi setiap berkas data
└── requirements.txt
```

## Menjalankan

```bash
git clone https://github.com/Pekalonganskripsi/AnalytikBatikMotifWarna.git
cd AnalytikBatikMotifWarna
python -m pip install -r requirements.txt
python code/reproduce.py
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

Angka di atas berasal dari berkas terarsip di `data/`. Notebook juga menghitung
ulang metrik dari `123.xlsx`, `hasil.json`, dan `annotator_agreement.csv`, lalu
mencocokkannya dengan `evaluasi_konsensus.json`, `warna_analisis.json`, dan
`sensitivitas_citra.json`.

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
- Repositori ini tidak memuat kredensial, data pribadi, berkas sesi, atau kode
  proyek lain.
