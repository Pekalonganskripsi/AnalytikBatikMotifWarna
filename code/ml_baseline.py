#!/usr/bin/env python3
"""Baseline pembelajaran mesin kerumitan tanpa prior motif (leave-one-motif-out).

Dua keluarga fitur dibandingkan pada tugas yang sama:

1. Enam fitur tangan dari analyzer: edge density, entropi GLCM, dimensi
   fraktal, kepadatan komponen, rasio FFT, dan jumlah warna sistem.
2. Embedding citra beku CLIP ViT-B/32 (512 dimensi) dari
   ``data/clip_embeddings.npz``. Embedding diekstrak luring dengan model
   vision ONNX terkuantisasi; lihat ``code/extract_clip.py``.

Label acuan adalah konsensus kerumitan. Validasi leave-one-motif-out: seluruh
foto dari satu motif diuji bersama, sehingga tidak ada kebocoran motif.
Fitur distandardisasi memakai statistik data latih pada setiap lipatan.

Jalankan dari akar repositori:

    python code/ml_baseline.py

Membutuhkan scikit-learn dan numpy.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.svm import LinearSVC, SVC

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

KELAS = ["sederhana", "sedang", "rumit"]
IDX = {k: i for i, k in enumerate(KELAS)}
FITUR_TANGAN = [
    "edge_density", "glcm_entropy", "fractal_dimension",
    "component_density", "fft_high_ratio", "warna_tebak",
]
SEED = 42


def load_labels():
    agr = {}
    for row in csv.DictReader(open(DATA / "annotator_agreement.csv", encoding="utf-8")):
        agr[(row["motif"], int(row["nomor"]))] = row["label_rater1"].strip().lower()
    kons = dict(agr)
    for row in csv.DictReader(open(DATA / "konsensus_kerumitan.csv", encoding="utf-8")):
        kons[(row["motif"], int(row["nomor"]))] = row["konsensus"].strip().lower()
    audit = {
        (r["motif"], int(r["nomor"])): r["kategori"]
        for r in csv.DictReader(open(DATA / "audit_citra_digital.csv", encoding="utf-8"))
    }
    return kons, audit


def metrics(y, p):
    y = np.asarray(y, int); p = np.asarray(p, int)
    return {
        "n": int(len(y)),
        "acc": float((y == p).mean()),
        "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)),
        "kappa": float(cohen_kappa_score(y, p)),
        "qwk": float(cohen_kappa_score(y, p, weights="quadratic")),
    }


def lomo(X, y, motifs, make_model, ordinal=False):
    X = np.asarray(X, float); y = np.asarray(y, int); motifs = np.asarray(motifs)
    yp = np.zeros_like(y)
    for m in sorted(set(motifs.tolist())):
        tr, te = motifs != m, motifs == m
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd[sd == 0] = 1.0
        model = make_model()
        model.fit((X[tr] - mu) / sd, y[tr])
        if ordinal:
            yp[te] = np.clip(np.round(model.predict((X[te] - mu) / sd)), 0, 2).astype(int)
        else:
            yp[te] = model.predict((X[te] - mu) / sd)
    return metrics(y, yp), yp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true",
                    help="tulis ulang data/ml_baseline_output.json dari hitungan ini")
    args = ap.parse_args()
    kons, audit = load_labels()
    fitur = {(r["motif"], int(r["nomor"])): r for r in json.loads(
        (DATA / "fitur_motif.json").read_text(encoding="utf-8"))}
    npz = np.load(DATA / "clip_embeddings.npz", allow_pickle=True)
    emb_keys = [(str(m), int(n)) for m, n in zip(npz["motif"], npz["nomor"])]
    emb = npz["emb"].astype(np.float64)
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    eidx = {k: i for i, k in enumerate(emb_keys)}

    res = {}
    for tag, keys in [
        ("foto281", [k for k in sorted(fitur) if k in kons and audit.get(k) == "foto"]),
        ("all300", [k for k in sorted(fitur) if k in kons]),
    ]:
        y = np.array([IDX[kons[k]] for k in keys], int)
        motifs = [k[0] for k in keys]
        X_hand = np.array([[float(fitur[k][c]) for c in FITUR_TANGAN] for k in keys])
        X_clip = np.array([emb[eidx[k]] for k in keys])
        out = {
            "n": len(keys),
            "features": FITUR_TANGAN,
            "embedding_dim": int(X_clip.shape[1]),
            "degenerate_mode": None,
            "models": {},
        }
        mode = Counter(y.tolist()).most_common(1)[0][0]
        out["degenerate_mode"] = KELAS[mode]
        pred_mode = np.full_like(y, mode)
        out["models"]["selalu_modus"] = {
            "n": len(y), "acc": float((y == mode).mean()),
            "macro_f1": float(f1_score(y, pred_mode, average="macro", zero_division=0)),
            "kappa": 0.0, "qwk": 0.0,
        }
        specs = {
            "tangan_GBR_ordinal": (X_hand, lambda: GradientBoostingRegressor(
                n_estimators=200, learning_rate=0.05, max_depth=3, random_state=SEED), True),
            "tangan_Ridge_ordinal": (X_hand, lambda: Ridge(alpha=1.0, random_state=SEED), True),
            "tangan_RF_500": (X_hand, lambda: RandomForestClassifier(
                n_estimators=500, random_state=SEED, n_jobs=1), False),
            "tangan_SVM_RBF": (X_hand, lambda: SVC(
                kernel="rbf", C=1.0, gamma="scale", random_state=SEED), False),
            "CLIP_logreg_C1": (X_clip, lambda: LogisticRegression(
                C=1.0, max_iter=2000, random_state=SEED), False),
            "CLIP_linearSVM_C1": (X_clip, lambda: SVC(
                kernel="linear", C=1.0, random_state=SEED), False),
            "CLIP_ridge": (X_clip, lambda: Ridge(alpha=10.0, random_state=SEED), True),
        }
        for name, (X, mk, ordinal) in specs.items():
            mm, yp = lomo(X, y, motifs, mk, ordinal)
            mm["pred_dist"] = {KELAS[k]: int(v) for k, v in Counter(yp.tolist()).items()}
            out["models"][name] = mm
            print(f"{tag:7s} {name:22s} acc={100*mm['acc']:5.1f}% "
                  f"macroF1={mm['macro_f1']:.3f} kappa={mm['kappa']:.3f} qwk={mm['qwk']:.3f}")
        res[tag] = out

    stored = json.loads((DATA / "ml_baseline_output.json").read_text(encoding="utf-8"))
    mismatches = []
    for tag in ("foto281", "all300"):
        for name, mm in res[tag]["models"].items():
            want = stored[tag]["models"][name]
            if abs(mm["acc"] - want["acc"]) > 1e-9 or abs(mm["kappa"] - want["kappa"]) > 1e-9:
                mismatches.append((tag, name, mm["acc"], want["acc"], mm["kappa"], want["kappa"]))
    if args.write:
        (DATA / "ml_baseline_output.json").write_text(
            json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\ntertulis: {DATA / 'ml_baseline_output.json'}")
        if mismatches:
            print("catatan: hasil berbeda dari arsip lama (diperbarui):")
            for tag, name, a, wa, k, wk in mismatches:
                print(f"  {tag} {name}: acc {wa:.6f} -> {a:.6f}; kappa {wk:.6f} -> {k:.6f}")
    elif mismatches:
        for tag, name, a, wa, k, wk in mismatches:
            print(f"MISMATCH {tag} {name}: acc {a:.6f} vs {wa:.6f}; kappa {k:.6f} vs {wk:.6f}")
        raise SystemExit("Jalankan dengan --write untuk memperbarui arsip, "
                         "lalu jalankan ulang tanpa --write untuk verifikasi.")
    else:
        print("\nCocok dengan data/ml_baseline_output.json (n=281 dan n=300).")


if __name__ == "__main__":
    main()
