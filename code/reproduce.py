#!/usr/bin/env python3
"""Reproduksi angka utama naskah AnalytikBatik Motif & Warna.

Metrik dihitung dari berkas di ``data/``:

- ``123.xlsx``: label final jumlah warna rater 1/2/3 (referensi utama r1);
- ``annotator_agreement.csv`` dan ``konsensus_kerumitan.csv``: label
  kerumitan rater 1/2 dan adjudikasi rater 3;
- ``hasil.json``: keluaran analyzer cv-0.4.0 untuk 300 citra (skor kerumitan
  dan jumlah warna);
- ``audit_citra_digital.csv``: kategori foto (281) vs digital/vektor (19).

Analisis utama memakai 281 foto kain; seluruh 300 citra dipakai sebagai
sensitivitas. Tidak ada test set berlabel eksternal: semua angka adalah
estimasi internal. Jalankan dari akar repositori:

    python code/reproduce.py
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

KELAS = ["sederhana", "sedang", "rumit"]
IDX = {k: i for i, k in enumerate(KELAS)}
BOBOT_VISUAL = 0.10
B_BOOTSTRAP = 2000
SEED = 42


# --------------------------------------------------------------------- load
def load_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def load_labels():
    wb = load_workbook(DATA / "123.xlsx", read_only=True, data_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    header = list(rows[0])
    xlsx = {}
    for row in rows[1:]:
        d = dict(zip(header, row))
        xlsx[(d["motif"], int(d["nomor"]))] = d
    agr = {}
    for row in csv.DictReader(open(DATA / "annotator_agreement.csv", encoding="utf-8")):
        agr[(row["motif"], int(row["nomor"]))] = (
            row["label_rater1"].strip().lower(),
            row["label_rater2"].strip().lower(),
        )
    kons = {k: v[0] for k, v in agr.items()}
    for row in csv.DictReader(open(DATA / "konsensus_kerumitan.csv", encoding="utf-8")):
        kons[(row["motif"], int(row["nomor"]))] = row["konsensus"].strip().lower()
    audit = {
        (r["motif"], int(r["nomor"])): r["kategori"]
        for r in csv.DictReader(open(DATA / "audit_citra_digital.csv", encoding="utf-8"))
    }
    return xlsx, agr, kons, audit


# ------------------------------------------------------------------ metrik
def classification_metrics(y, p):
    y = np.asarray(y, int); p = np.asarray(p, int); n = len(y)
    cm = np.bincount(y * 3 + p, minlength=9).reshape(3, 3).astype(float)
    acc = float(np.trace(cm) / n)
    h1, h2 = cm.sum(1), cm.sum(0)
    exp = np.outer(h1, h2) / n
    pe = float(np.trace(exp) / n)
    kappa = (acc - pe) / (1.0 - pe) if pe < 1.0 else float("nan")
    w = np.array([[(i - j) ** 2 / 4.0 for j in range(3)] for i in range(3)])
    qwk = 1.0 - float((w * cm).sum() / (w * exp).sum())
    f1 = []
    for i in range(3):
        tp = cm[i, i]
        prec = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
        rec = tp / cm[i, :].sum() if cm[i, :].sum() else 0.0
        f1.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return {"n": int(n), "accuracy": acc, "kappa": float(kappa),
            "qwk": float(qwk), "macro_f1": float(np.mean(f1))}


def icc_2_1(x, y):
    data = np.column_stack([np.asarray(x, float), np.asarray(y, float)])
    n, k = data.shape
    grand = data.mean(); rm = data.mean(1); cm = data.mean(0)
    ss_total = ((data - grand) ** 2).sum()
    ss_row = k * ((rm - grand) ** 2).sum()
    ss_col = n * ((cm - grand) ** 2).sum()
    ss_err = ss_total - ss_row - ss_col
    ms_row = ss_row / (n - 1); ms_col = ss_col / (k - 1)
    ms_err = ss_err / ((n - 1) * (k - 1))
    return float((ms_row - ms_err) / (ms_row + (k - 1) * ms_err + k * (ms_col - ms_err) / n))


def kripp_alpha(pairs, ordinal=False):
    """Alpha Krippendorff dua rater; metrik interval atau ordinal (3 tingkat)."""
    pairs = [(float(a), float(b)) for a, b in pairs]
    n = len(pairs)
    if n < 2:
        return float("nan")
    values = sorted({v for pair in pairs for v in pair})
    if ordinal:
        # delta2 ordinal Krippendorff untuk 3 kategori terurut (0,1,2)
        pos = {v: i for i, v in enumerate(values)}
        ranks = Counter()
        for a, b in pairs:
            ranks[pos[a]] += 1; ranks[pos[b]] += 1
        total = sum(ranks.values())
        cum = {}
        running = 0
        for i in range(len(values)):
            running += ranks[i]
            cum[i] = running - ranks[i] / 2.0

        def d2(a, b):
            i, j = pos[a], pos[b]
            if i == j:
                return 0.0
            return ((cum[i] - cum[j]) / total) ** 2
    else:
        def d2(a, b):
            return (a - b) ** 2
    do = float(np.mean([d2(a, b) for a, b in pairs]))
    cnt = Counter()
    for a, b in pairs:
        cnt[a] += 1; cnt[b] += 1
    total = sum(cnt.values())
    num = 0.0
    vals = sorted(cnt)
    for i, a in enumerate(vals):
        for b in vals[i + 1:]:
            num += 2 * cnt[a] * cnt[b] * d2(a, b)
    de = num / (total * (total - 1))
    return float(1.0 - do / de) if de else float("nan")


def pair_metrics(ref, pred):
    ref = np.asarray(ref, int); pred = np.asarray(pred, int); d = pred - ref
    return {
        "n": int(len(ref)),
        "exact_pct": float((d == 0).mean()),
        "within1_pct": float((np.abs(d) <= 1).mean()),
        "mae": float(np.abs(d).mean()),
        "rmse": float(np.sqrt((d ** 2).mean())),
        "bias": float(d.mean()),
        "icc": icc_2_1(ref, pred),
        "alpha_interval": kripp_alpha(list(zip(ref.tolist(), pred.tolist())), ordinal=False),
        "abs_dist": {str(k): int(v) for k, v in sorted(Counter(np.abs(d).tolist()).items())},
        "signed_dist": {str(k): int(v) for k, v in sorted(Counter(d.tolist()).items())},
    }


def no_prior_predictions(scores):
    out = []
    for s in scores:
        out.append(0 if s < 35.0 else 1 if s < 68.0 else 2)
    return np.array(out, int)


def prior_predictions(keys, r1_labels, scores, weight=BOBOT_VISUAL):
    """leave-one-out: rata-rata ordinal A1 foto lain dalam motif + weight * z."""
    from collections import defaultdict
    groups = defaultdict(list)
    for k in keys:
        groups[k[0]].append(k)
    out = []
    for k in keys:
        motif = k[0]
        others = [o for o in groups[motif] if o != k]
        base = float(np.mean([IDX[r1_labels[o]] for o in others]))
        other_scores = [scores[o] for o in others]
        mu = float(np.mean(other_scores))
        sd = float(np.std(other_scores))
        sd = sd if sd > 0 else 1.0
        z = (scores[k] - mu) / sd
        out.append(int(min(2, max(0, round(base + weight * z)))))
    return np.array(out, int)


def mcnemar_exact(y, pa, pb):
    from math import comb
    y = np.asarray(y, int); pa = np.asarray(pa, int); pb = np.asarray(pb, int)
    # b = model B benar & model A salah; c = model A benar & model B salah
    b = int(((pb == y) & (pa != y)).sum())
    c = int(((pa == y) & (pb != y)).sum())
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p": 1.0}
    small = min(b, c)
    p = min(1.0, 2.0 * sum(comb(n, i) for i in range(small + 1)) / (2 ** n))
    return {"b": b, "c": c, "p": p}


# -------------------------------------------------------------------- main
def evaluate(keys, labels, hasil):
    xlsx, agr, kons, _ = labels
    y_h = np.array([IDX[agr[k][0]] for k in keys])
    p_h = np.array([IDX[agr[k][1]] for k in keys])
    y_k = np.array([IDX[kons[k]] for k in keys])
    scores = {k: float(hasil[k]["skor"]) for k in keys}
    p_np = no_prior_predictions([scores[k] for k in keys])
    p_pr = prior_predictions(keys, {k: agr[k][0] for k in keys}, scores, BOBOT_VISUAL)
    p_po = prior_predictions(keys, {k: agr[k][0] for k in keys}, scores, 0.0)
    out = {}
    out["n"] = len(keys)
    out["complexity_human"] = classification_metrics(y_h, p_h)
    out["complexity_human"]["alpha_ordinal"] = kripp_alpha(
        [(int(a), int(b)) for a, b in zip(y_h, p_h)], ordinal=True)
    out["complexity_no_prior"] = classification_metrics(y_k, p_np)
    out["complexity_prior"] = classification_metrics(y_k, p_pr)
    out["complexity_prior_only"] = classification_metrics(y_k, p_po)
    out["complexity_prior_vs_A1"] = classification_metrics(y_h, p_pr)
    out["complexity_mcnemar_prior_only_vs_full"] = mcnemar_exact(y_k, p_po, p_pr)

    ref_c = [int(xlsx[k]["r1_warna"]) for k in keys]
    r2_c = [int(xlsx[k]["r2_warna"]) for k in keys]
    pred_c = [int(hasil[k]["warna_tebak"]) for k in keys]
    out["color_human"] = pair_metrics(ref_c, r2_c)
    out["color_system"] = pair_metrics(ref_c, pred_c)
    return out


def main():
    xlsx, agr, kons, audit = load_labels()
    hasil_rows = load_json("hasil.json")
    hasil = {(r["motif"], int(r["nomor"])): r for r in hasil_rows}
    all_keys = sorted(hasil)
    keys281 = [k for k in all_keys if audit[k] == "foto"]
    labels = (xlsx, agr, kons, audit)
    res = {"foto281": evaluate(keys281, labels, hasil),
           "all300": evaluate(all_keys, labels, hasil)}

    # verifikasi terhadap berkas evaluasi terarsip
    stored_c = load_json("evaluasi_konsensus.json")
    stored_w = load_json("warna_analisis.json")
    for tag in ("foto281", "all300"):
        r = res[tag]; sc = stored_c[tag]; sw = stored_w[tag]
        checks = [
            ("human complexity acc", r["complexity_human"]["accuracy"], sc["human"]["acc"]),
            ("no-prior acc", r["complexity_no_prior"]["accuracy"], sc["no_prior"]["acc"]),
            ("prior acc", r["complexity_prior"]["accuracy"], sc["prior"]["acc"]),
            ("prior-only acc", r["complexity_prior_only"]["accuracy"], sc["prior_only"]["acc"]),
            ("human color exact", r["color_human"]["exact_pct"], sw["human"]["exact_pct"]),
            ("system color exact", r["color_system"]["exact_pct"], sw["system"]["final_count"]["exact_pct"]),
        ]
        for name, got, want in checks:
            if abs(got - want) > 1e-9:
                raise SystemExit(f"MISMATCH {tag} {name}: {got} vs {want}")

    print("=== Analisis utama: 281 foto kain ===")
    r = res["foto281"]
    print(f"Kerumitan manusia A1-A2: acc={100*r['complexity_human']['accuracy']:.1f}% "
          f"kappa={r['complexity_human']['kappa']:.3f} QWK={r['complexity_human']['qwk']:.3f} "
          f"alpha_ordinal={r['complexity_human']['alpha_ordinal']:.3f}")
    print(f"Kerumitan tanpa prior:   acc={100*r['complexity_no_prior']['accuracy']:.1f}% "
          f"kappa={r['complexity_no_prior']['kappa']:.3f} QWK={r['complexity_no_prior']['qwk']:.3f}")
    print(f"Kerumitan prior motif:   acc={100*r['complexity_prior']['accuracy']:.1f}% "
          f"kappa={r['complexity_prior']['kappa']:.3f} QWK={r['complexity_prior']['qwk']:.3f}")
    print(f"Kerumitan prior saja:    acc={100*r['complexity_prior_only']['accuracy']:.1f}% "
          f"McNemar vs lengkap b={r['complexity_mcnemar_prior_only_vs_full']['b']} "
          f"c={r['complexity_mcnemar_prior_only_vs_full']['c']} "
          f"p={r['complexity_mcnemar_prior_only_vs_full']['p']:.4g}")
    print(f"Warna manusia (final):   exact={100*r['color_human']['exact_pct']:.1f}% "
          f"MAE={r['color_human']['mae']:.3f} ICC={r['color_human']['icc']:.3f}")
    print(f"Warna sistem (th 15):    exact={100*r['color_system']['exact_pct']:.1f}% "
          f"within1={100*r['color_system']['within1_pct']:.1f}% MAE={r['color_system']['mae']:.3f} "
          f"bias={r['color_system']['bias']:+.3f} ICC={r['color_system']['icc']:.3f}")
    print("\n=== Sensitivitas: 300 citra ===")
    a = res["all300"]
    print(f"Kerumitan manusia={100*a['complexity_human']['accuracy']:.1f}% "
          f"tanpa prior={100*a['complexity_no_prior']['accuracy']:.1f}% "
          f"prior={100*a['complexity_prior']['accuracy']:.1f}%")
    print(f"Warna manusia exact={100*a['color_human']['exact_pct']:.1f}% "
          f"sistem exact={100*a['color_system']['exact_pct']:.1f}%")
    print("\nSemua pemeriksaan cocok dengan data/*.json.")


if __name__ == "__main__":
    main()
