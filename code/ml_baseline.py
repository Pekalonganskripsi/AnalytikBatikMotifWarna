#!/usr/bin/env python3
"""Baseline pembelajaran mesin untuk estimasi kerumitan TANPA prior motif.

Membandingkan beberapa model pada enam fitur yang sama (lihat naskah Subbagian
2.5): edge density, entropi GLCM, dimensi fraktal, kepadatan komponen, rasio
FFT, dan jumlah warna sistem. Validasi leave-one-motif-out (20 lipatan);
fitur dinormalisasi per lipatan memakai statistik data latih.

Model:
  - Regresi ordinal Gradient Boosting dan Ridge (target {0,1,2}, dibulatkan).
  - Random Forest dan SVM RBF (klasifier).
  - Acuan degeneratif: selalu memprediksi kelas modus data latih.

Fitur per foto dibaca dari ``data/fitur_motif.json`` (keluaran deterministik
``code/batik_analyzer.py`` pada ``data/foto/``). Label konsensus kerumitan
dibentuk dari ``data/annotator_agreement.csv`` + ``data/konsensus_kerumitan.csv``.

Jalankan dari akar repositori:

    python code/ml_baseline.py

Membutuhkan scikit-learn (lihat requirements.txt).
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

KELAS = ["sederhana", "sedang", "rumit"]
IDX = {k: i for i, k in enumerate(KELAS)}
FITUR = [
    "edge_density",
    "glcm_entropy",
    "fractal_dimension",
    "component_density",
    "fft_high_ratio",
    "warna_tebak",
]
SEED = 42


def load_konsensus():
    r1 = {}
    for row in csv.DictReader(open(DATA / "annotator_agreement.csv", encoding="utf-8")):
        r1[(row["motif"], int(row["nomor"]))] = row["label_rater1"].strip().lower()
    kons = dict(r1)
    for row in csv.DictReader(open(DATA / "konsensus_kerumitan.csv", encoding="utf-8")):
        kons[(row["motif"], int(row["nomor"]))] = row["konsensus"].strip().lower()
    return r1, kons


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    acc = float(np.mean(y_true == y_pred))
    return {
        "akurasi": acc,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
    }


def main():
    _, kons = load_konsensus()
    fitur = json.loads((DATA / "fitur_motif.json").read_text(encoding="utf-8"))

    rows = []
    for f in fitur:
        key = (f["motif"], f["nomor"])
        if key not in kons or kons[key] not in IDX:
            continue
        x = [float(f[c]) if f[c] is not None else 0.0 for c in FITUR]
        rows.append((key, x, IDX[kons[key]]))

    keys = [k for k, _, _ in rows]
    X = np.array([x for _, x, _ in rows], dtype=float)
    y = np.array([yy for _, _, yy in rows], dtype=int)
    motif = np.array([k[0] for k in keys])
    motif_list = sorted(set(motif.tolist()))
    print(f"n={len(y)} fitur={len(FITUR)} motif={len(motif_list)}")

    def lomo(make_model, ordinal):
        yp = np.zeros_like(y)
        for m in motif_list:
            tr, te = motif != m, motif == m
            mu, sd = X[tr].mean(0), X[tr].std(0)
            sd[sd == 0] = 1
            model = make_model()
            model.fit((X[tr] - mu) / sd, y[tr])
            if ordinal:
                yp[te] = np.clip(np.round(model.predict((X[te] - mu) / sd)), 0, 2).astype(int)
            else:
                yp[te] = model.predict((X[te] - mu) / sd)
        return yp

    models = {
        "Regresi ordinal Gradient Boosting": (lambda: GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=3, random_state=SEED), True),
        "Regresi ordinal Ridge": (lambda: Ridge(alpha=1.0, random_state=SEED), True),
        "Random Forest (500 pohon)": (lambda: RandomForestClassifier(
            n_estimators=500, random_state=SEED, n_jobs=-1), False),
        "SVM RBF": (lambda: SVC(kernel="rbf", C=1.0, gamma="scale", random_state=SEED), False),
    }

    print("\nBaseline tanpa prior motif (leave-one-motif-out) vs konsensus:")
    results = {}
    for nama, (make, ordinal) in models.items():
        yp = lomo(make, ordinal)
        mm = metrics(y.tolist(), yp.tolist())
        results[nama] = mm
        print(f"  {nama:34s} acc={100 * mm['akurasi']:5.1f}%  macroF1={mm['macro_f1']:.3f}  "
              f"kappa={mm['kappa']:.3f}  qwk={mm['qwk']:.3f}")

    # acuan degeneratif: modus global
    modus = Counter(y.tolist()).most_common(1)[0][0]
    acc_deg = float(np.mean(y == modus))
    print(f"  {'Selalu prediksi kelas modus':34s} acc={100 * acc_deg:5.1f}%  (kelas '{KELAS[modus]}')")

    out = {"models": results, "degenerate_mode": KELAS[modus], "degenerate_acc": acc_deg,
           "features": FITUR, "n": len(y)}
    (DATA / "ml_baseline_output.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\nTersimpan: data/ml_baseline_output.json")


if __name__ == "__main__":
    main()
