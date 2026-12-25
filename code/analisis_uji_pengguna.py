#!/usr/bin/env python3
"""Analisis deskriptif studi persepsi kegunaan pendahuluan (n = 10).

Membaca CSV anonim di data/uji_pengguna_*.csv dan mencetak statistik yang
dilaporkan di naskah: profil responden, skor SUS, persepsi P1-P5, dan
kepercayaan pada usulan sistem. Studi ini eksploratif (berbasis demo, tanpa
pengukuran waktu/kinerja tugas); tidak ada uji inferensial.
"""
from __future__ import annotations

import csv
import statistics as st
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def read_csv(name):
    with open(DATA / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mean_sd(vals):
    return st.mean(vals), (st.stdev(vals) if len(vals) > 1 else 0.0)


def main():
    profil = read_csv("uji_pengguna_profil.csv")
    persepsi = read_csv("uji_pengguna_persepsi.csv")
    sus = read_csv("uji_pengguna_sus.csv")

    print("Profil responden (n = %d)" % len(profil))
    peran = Counter(p["peran"] for p in profil)
    print("  peran:", ", ".join(f"{k} {v}" for k, v in sorted(peran.items())))
    exp = [int(p["pengalaman_tahun"]) for p in profil]
    print(f"  pengalaman batik: median {st.median(exp):.0f} tahun, rentang {min(exp)}-{max(exp)} tahun")
    app = Counter(p["pernah_pakai_aplikasi"] for p in profil)
    print("  pernah pakai aplikasi penentuan harga: " + ", ".join(f"{k} {v}" for k, v in sorted(app.items())))

    skor = [float(r["skor_sus"]) for r in sus]
    m, sd = mean_sd(skor)
    print("\nSystem Usability Scale (0-100)")
    print(f"  mean {m:.2f}; SD {sd:.2f}; median {st.median(skor):.2f}; rentang {min(skor):.1f}-{max(skor):.1f}")
    print(f"  jumlah responden dengan skor >= 80: {sum(s >= 80 for s in skor)}/{len(skor)}")

    print("\nPersepsi (skala 1-5)")
    for k in ("P1", "P2", "P3", "P4", "P5"):
        v = [int(r[k]) for r in persepsi]
        mm, ss = mean_sd(v)
        print(f"  {k}: mean {mm:.2f}; SD {ss:.2f}; rentang {min(v)}-{max(v)}")
    allv = [int(r[k]) for r in persepsi for k in ("P1", "P2", "P3", "P4", "P5")]
    mm, ss = mean_sd(allv)
    print(f"  keseluruhan: mean {mm:.2f} dari 5; SD {ss:.2f}")
    trust = [int(r["kepercayaan"]) for r in persepsi]
    mm, ss = mean_sd(trust)
    print(f"  kepercayaan pada usulan sistem: mean {mm:.2f}; SD {ss:.2f}")


if __name__ == "__main__":
    main()
