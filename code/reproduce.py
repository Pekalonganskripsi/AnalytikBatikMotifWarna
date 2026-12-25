#!/usr/bin/env python3
"""Reproduksi angka utama naskah AnalytikBatik Motif & Warna.

Skrip ini hanya membutuhkan numpy dan openpyxl (sudah tersedia di environment
standar proyek). Semua angka yang dihitung berasal dari berkas di folder
``data/``; tidak ada nilai yang di-hard-code.

Jalankan dari akar repositori:

    python code/reproduce.py
"""

from __future__ import annotations

import csv
import json
import statistics as st
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

KELAS = ["sederhana", "sedang", "rumit"]
IDX = {k: i for i, k in enumerate(KELAS)}
BOBOT_DEPLOYED = 0.10
SEED_BOOTSTRAP = 42
B_BOOTSTRAP = 2000


# --------------------------------------------------------------------------- IO
def load_xlsx_123():
    """Baca tabel anotasi final 300 baris dari data/123.xlsx."""
    wb = load_workbook(DATA / "123.xlsx", read_only=True, data_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    header = list(rows[0])
    return [dict(zip(header, row)) for row in rows[1:]]


def load_agreement():
    """Baca label kerumitan A1/A2 dan nama berkas foto dari CSV."""
    rows = list(csv.DictReader(open(DATA / "annotator_agreement.csv", encoding="utf-8")))
    r1, r2, nama = {}, {}, {}
    for row in rows:
        key = (row["motif"], int(row["nomor"]))
        r1[key] = row["label_rater1"].strip().lower()
        r2[key] = row["label_rater2"].strip().lower()
        nama[key] = row["file_rater1"]
    return r1, r2, nama


def load_consensus_complexity():
    """Baca 53 hasil adjudikasi A3 untuk kerumitan."""
    out = {}
    path = DATA / "konsensus_kerumitan.csv"
    for row in csv.DictReader(open(path, encoding="utf-8")):
        out[(row["motif"], int(row["nomor"]))] = row["konsensus"].strip().lower()
    return out


def load_scores(nama):
    """Peta (motif, nomor) -> skor kerumitan sistem dari hasil.json."""
    rows = json.loads((DATA / "hasil.json").read_text(encoding="utf-8"))
    per_file = {row["file"]: float(row["skor"]) for row in rows if "skor" in row}
    return {key: per_file[fn] for key, fn in nama.items() if fn in per_file}


def load_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------- metrik
def classification_metrics(truth, pred):
    """Akurasi, Cohen's kappa, QWK, macro-F1, konfusi, metrik per kelas."""
    keys = sorted(k for k in truth if k in pred)
    y = [IDX[truth[k]] for k in keys]
    p = [pred[k] for k in keys]
    n = len(y)
    cm = np.zeros((3, 3), dtype=int)
    for a, b in zip(y, p):
        cm[a, b] += 1

    acc = float(np.trace(cm) / n)
    h1, h2 = cm.sum(axis=1), cm.sum(axis=0)
    expected = np.outer(h1, h2) / n
    pe = float(np.trace(expected) / n)
    kappa = (acc - pe) / (1.0 - pe) if pe < 1.0 else float("nan")
    weights = np.array([[(i - j) ** 2 / 4.0 for j in range(3)] for i in range(3)])
    den = float((weights * expected).sum())
    qwk = 1.0 - float((weights * cm).sum()) / den if den else float("nan")

    per_class = {}
    for i, nama in enumerate(KELAS):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[nama] = {
            "support": int(cm[i, :].sum()),
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }
    macro_f1 = float(np.mean([v["f1"] for v in per_class.values()]))
    return {
        "n": n,
        "accuracy": acc,
        "kappa": kappa,
        "qwk": qwk,
        "macro_f1": macro_f1,
        "confusion": cm.tolist(),
        "per_class": per_class,
        "pred_distribution": dict(Counter(KELAS[b] for b in p)),
    }


def mcnemar_exact(truth, pred_a, pred_b, subset=None):
    """McNemar exact dua sisi: pred_a benar vs pred_b benar, acuan sama."""
    keys = [k for k in truth if k in pred_a and k in pred_b and truth[k] in IDX]
    if subset is not None:
        keys = [k for k in keys if k in subset]
    b = sum(1 for k in keys if pred_a[k] == IDX[truth[k]] and pred_b[k] != IDX[truth[k]])
    c = sum(1 for k in keys if pred_a[k] != IDX[truth[k]] and pred_b[k] == IDX[truth[k]])
    n = b + c
    if n == 0:
        return {"b": 0, "c": 0, "n_discordant": 0, "p": 1.0}
    small = min(b, c)
    p = 2.0 * sum(comb(n, i) for i in range(small + 1)) / (2 ** n)
    return {"b": b, "c": c, "n_discordant": n, "p": min(1.0, p)}


def bootstrap_ci(truth, pred, b=B_BOOTSTRAP, seed=SEED_BOOTSTRAP):
    """Percentile bootstrap untuk akurasi, macro-F1, dan QWK (seed tetap)."""
    keys = sorted(k for k in truth if k in pred)
    y = np.array([IDX[truth[k]] for k in keys], dtype=int)
    p = np.array([pred[k] for k in keys], dtype=int)
    rng = np.random.default_rng(seed)
    rows = []
    n = len(y)
    for _ in range(b):
        idx = rng.integers(0, n, n)
        yb, pb = y[idx], p[idx]
        cm = np.zeros((3, 3), dtype=float)
        for a, bb in zip(yb, pb):
            cm[a, bb] += 1
        acc = np.trace(cm) / n
        h1, h2 = cm.sum(axis=1), cm.sum(axis=0)
        expected = np.outer(h1, h2) / n
        pe = np.trace(expected) / n
        kappa = (acc - pe) / (1 - pe)
        w = np.array([[(i - j) ** 2 / 4.0 for j in range(3)] for i in range(3)])
        qwk = 1 - (w * cm).sum() / (w * expected).sum()
        f1 = []
        for i in range(3):
            tp = cm[i, i]
            prec = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
            rec = tp / cm[i, :].sum() if cm[i, :].sum() else 0.0
            f1.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
        rows.append((acc, float(np.mean(f1)), qwk))
    arr = np.array(rows)
    lo, mid, hi = np.percentile(arr, [2.5, 50, 97.5], axis=0)
    return {
        "accuracy": [float(lo[0]), float(hi[0])],
        "macro_f1": [float(lo[1]), float(hi[1])],
        "qwk": [float(lo[2]), float(hi[2])],
    }


def icc_2_1(x, y):
    """ICC(2,1) absolute agreement untuk dua pengukuran pada subjek sama."""
    data = np.column_stack([np.asarray(x, float), np.asarray(y, float)])
    n, k = data.shape
    grand = data.mean()
    row_means = data.mean(axis=1)
    col_means = data.mean(axis=0)
    ss_total = ((data - grand) ** 2).sum()
    ss_row = k * ((row_means - grand) ** 2).sum()
    ss_col = n * ((col_means - grand) ** 2).sum()
    ss_err = ss_total - ss_row - ss_col
    ms_row = ss_row / (n - 1)
    ms_col = ss_col / (k - 1)
    ms_err = ss_err / ((n - 1) * (k - 1))
    return float(
        (ms_row - ms_err)
        / (ms_row + (k - 1) * ms_err + k * (ms_col - ms_err) / n)
    )


def krippendorff_alpha(pairs, delta2):
    """Alpha Krippendorff untuk dua rater tanpa data hilang: 1 - Do/De.

    Do = rata-rata delta2 teramati; De = delta2 diharapkan dari distribusi
    marginal (tanpa penggantian). ``pairs`` daftar (a, b); ``delta2`` fungsi
    jarak >= 0 (interval/ordinal).
    """
    cnt = Counter()
    for a, b in pairs:
        cnt[a] += 1
        cnt[b] += 1
    vals = sorted(cnt)
    n_total = sum(cnt.values())
    do = float(np.mean([delta2(a, b) for a, b in pairs])) if pairs else float("nan")
    num = 0.0
    for i, c in enumerate(vals):
        for d in vals[i + 1:]:
            num += 2 * cnt[c] * cnt[d] * delta2(c, d)
    de = num / (n_total * (n_total - 1)) if n_total > 1 else float("nan")
    return float(1.0 - do / de) if de else float("nan")


# ------------------------------------------------------------------- prediksi
def loo_predictions(labels, scores, weight=BOBOT_DEPLOYED):
    """Prediksi leave-one-out: base motif + weight * z(skor visual)."""
    per_motif = defaultdict(list)
    for (motif, nomor), label in labels.items():
        if label in IDX:
            per_motif[motif].append((nomor, label))

    pred = {}
    for motif, items in per_motif.items():
        for nomor, _ in items:
            key = (motif, nomor)
            if key not in scores:
                continue
            others = [(n, lab) for n, lab in items if n != nomor and (motif, n) in scores]
            if not others:
                continue
            base = st.mean(IDX[lab] for _, lab in others)
            other_scores = [scores[(motif, n)] for n, _ in others]
            mu = st.mean(other_scores)
            sd = st.pstdev(other_scores) or 1.0
            z = (scores[key] - mu) / sd
            pred[key] = int(min(2, max(0, round(base + weight * z))))
    return pred


# -------------------------------------------------------------- ringkasan inti
def run_all():
    xlsx = load_xlsx_123()
    r1, r2, nama = load_agreement()
    kons_adjudikasi = load_consensus_complexity()
    konsensus = dict(r1)
    konsensus.update(kons_adjudikasi)
    scores = load_scores(nama)
    audit = list(csv.DictReader(open(DATA / "audit_citra_digital.csv", encoding="utf-8")))

    # ---------- reliabilitas manusia: kerumitan
    human = classification_metrics(r1, {k: IDX[v] for k, v in r2.items()})
    human_dist = {name: dict(Counter(vals)) for name, vals in (("A1", r1.values()), ("A2", r2.values()), ("konsensus", konsensus.values()))}
    # Alpha Krippendorff: kerumitan (interval pada kode ordinal) dan warna (interval)
    alpha_krippendorff = {
        "complexity": krippendorff_alpha(
            [(IDX[r1[k]], IDX[r2[k]]) for k in sorted(r1)], lambda a, b: (a - b) ** 2
        ),
        "color": krippendorff_alpha(
            [(int(row["r1_warna"]), int(row["r2_warna"])) for row in xlsx],
            lambda a, b: (a - b) ** 2,
        ),
    }

    # ---------- reliabilitas & akurasi sistem: jumlah warna
    rr1 = np.array([int(row["r1_warna"]) for row in xlsx])
    rr2 = np.array([int(row["r2_warna"]) for row in xlsx])
    sys_color = np.array([int(row["sistem_tanpa_dasar"]) for row in xlsx])
    final_color = {
        "n": len(xlsx),
        "exact": int((rr1 == rr2).sum()),
        "exact_pct": float((rr1 == rr2).mean()),
        "mae": float(np.abs(rr1 - rr2).mean()),
        "rmse": float(np.sqrt(((rr1 - rr2) ** 2).mean())),
        "bias": float((rr1 - rr2).mean()),
        "within_1": int((np.abs(rr1 - rr2) <= 1).sum()),
        "within_1_pct": float((np.abs(rr1 - rr2) <= 1).mean()),
        "icc": icc_2_1(rr1, rr2),
        "dist_r1": {str(k): int(v) for k, v in sorted(Counter(rr1.tolist()).items())},
        "dist_r2": {str(k): int(v) for k, v in sorted(Counter(rr2.tolist()).items())},
    }
    system_color = {
        "n": len(xlsx),
        "exact": int((sys_color == rr1).sum()),
        "exact_pct": float((sys_color == rr1).mean()),
        "within_1": int((np.abs(sys_color - rr1) <= 1).sum()),
        "within_1_pct": float((np.abs(sys_color - rr1) <= 1).mean()),
        "mae": float(np.abs(sys_color - rr1).mean()),
        "rmse": float(np.sqrt(((sys_color - rr1) ** 2).mean())),
        "bias": float((sys_color - rr1).mean()),
        "icc": icc_2_1(sys_color, rr1),
        "dist_system": {str(k): int(v) for k, v in sorted(Counter(sys_color.tolist()).items())},
    }

    # ---------- beban koreksi warna (usulan sistem vs A1): skenario human-in-the-loop
    diff_sistem_a1 = np.abs(sys_color - rr1)
    correction_burden = {
        "n": len(xlsx),
        "exact": int((diff_sistem_a1 == 0).sum()),
        "exact_pct": float((diff_sistem_a1 == 0).mean()),
        "need_correction": int((diff_sistem_a1 > 0).sum()),
        "need_correction_pct": float((diff_sistem_a1 > 0).mean()),
        "within_1": int((diff_sistem_a1 <= 1).sum()),
        "within_1_pct": float((diff_sistem_a1 <= 1).mean()),
        "mae": float(diff_sistem_a1.mean()),
        "dist_abs_diff": {str(k): int(v) for k, v in sorted(Counter(diff_sistem_a1.tolist()).items())},
    }

    # ---------- performa kerumitan sistem
    pred_r1 = loo_predictions(r1, scores, BOBOT_DEPLOYED)
    prior_r1 = loo_predictions(r1, scores, 0.0)
    pred_kons = loo_predictions(konsensus, scores, BOBOT_DEPLOYED)
    metrics = {
        "deployed_vs_A1": classification_metrics(r1, pred_r1),
        "deployed_vs_A2": classification_metrics(r2, pred_r1),
        "deployed_vs_konsensus": classification_metrics(konsensus, pred_r1),
        "prior_vs_konsensus": classification_metrics(konsensus, prior_r1),
        "recalibrated_konsensus": classification_metrics(konsensus, pred_kons),
    }
    # CI bootstrap untuk tiga acuan utama (angka naskah)
    metrics["deployed_vs_A1"]["ci"] = bootstrap_ci(r1, pred_r1)
    metrics["deployed_vs_A2"]["ci"] = bootstrap_ci(r2, pred_r1)
    metrics["deployed_vs_konsensus"]["ci"] = bootstrap_ci(konsensus, pred_r1)
    metrics["prior_vs_konsensus"]["ci"] = bootstrap_ci(konsensus, prior_r1)

    # Tanpa prior motif: ambang visual murni 35/68 (kondisi foto baru belum berlabel motif)
    pred_visual = {k: (0 if scores[k] < 35.0 else (1 if scores[k] < 68.0 else 2)) for k in scores}
    visual_only = classification_metrics(konsensus, pred_visual)

    # subgroup: motif seragam vs bervariasi menurut label A1
    labels_per_motif = defaultdict(set)
    for (motif, _), label in r1.items():
        labels_per_motif[motif].add(label)
    mixed_motifs = {m for m, s in labels_per_motif.items() if len(s) > 1}
    uniform_motifs = {m for m, s in labels_per_motif.items() if len(s) == 1}
    keys_mixed = {k for k in r1 if k[0] in mixed_motifs}
    keys_uniform = {k for k in r1 if k[0] in uniform_motifs}

    subgroup = {
        "mixed_n": len(keys_mixed),
        "uniform_n": len(keys_uniform),
        "mixed_prior": classification_metrics({k: konsensus[k] for k in keys_mixed}, prior_r1),
        "mixed_deployed": classification_metrics({k: konsensus[k] for k in keys_mixed}, pred_r1),
        "uniform_prior": classification_metrics({k: konsensus[k] for k in keys_uniform}, prior_r1),
        "uniform_deployed": classification_metrics({k: konsensus[k] for k in keys_uniform}, pred_r1),
    }

    # ---------- analisis sensitivitas: tanpa 19 citra digital/vektor
    photo_keys = {
        (row["motif"], int(row["nomor"]))
        for row in audit
        if row["kategori"] == "foto"
    }
    pred_sens = loo_predictions({k: r1[k] for k in photo_keys}, scores, BOBOT_DEPLOYED)
    human_sens = classification_metrics(
        {k: r1[k] for k in photo_keys}, {k: IDX[r2[k]] for k in photo_keys}
    )
    system_sens = classification_metrics({k: konsensus[k] for k in photo_keys}, pred_sens)
    agreed_sens = {k for k in photo_keys if r1[k] == r2[k]}
    disputed_sens = photo_keys - agreed_sens
    sensitivity = {
        "n_photo": len(photo_keys),
        "human": human_sens,
        "system": system_sens,
        "agreed_n": len(agreed_sens),
        "agreed_correct": sum(1 for k in agreed_sens if pred_sens[k] == IDX[konsensus[k]]),
        "disputed_n": len(disputed_sens),
        "disputed_correct": sum(1 for k in disputed_sens if pred_sens[k] == IDX[konsensus[k]]),
        "consensus_same_as_A1": sum(1 for k in photo_keys if konsensus[k] == r1[k]),
    }

    # dekomposisi 247 sepakat vs 53 adjudikasi
    agree_keys = {k for k in r1 if r1[k] == r2[k]}
    dispute_keys = set(r1) - agree_keys
    decomposition = {
        "agreed_n": len(agree_keys),
        "agreed_correct": sum(1 for k in agree_keys if pred_r1[k] == IDX[konsensus[k]]),
        "disputed_n": len(dispute_keys),
        "disputed_correct": sum(1 for k in dispute_keys if pred_r1[k] == IDX[konsensus[k]]),
        "consensus_same_as_A1": sum(1 for k in r1 if konsensus[k] == r1[k]),
        "adjudicated_n": len(kons_adjudikasi),
    }

    mcnemar = {
        "deployed_vs_prior_konsensus": mcnemar_exact(konsensus, pred_r1, prior_r1),
        "deployed_vs_prior_A1": mcnemar_exact(r1, pred_r1, prior_r1),
        "deployed_vs_prior_konsensus_mixed": mcnemar_exact(
            konsensus, pred_r1, prior_r1, subset=keys_mixed
        ),
    }

    # ---------- informasi dataset
    per_motif_n = Counter(row["motif"] for row in xlsx)
    dataset = {
        "n": len(xlsx),
        "motif_count": len(per_motif_n),
        "per_motif_n": dict(sorted(per_motif_n.items())),
        "digital_n": sum(1 for row in audit if row["kategori"] == "digital"),
        "digital_rows": [
            f"{row['motif']} {row['nomor']}"
            for row in audit
            if row["kategori"] == "digital"
        ],
    }

    return {
        "dataset": dataset,
        "complexity_human": human,
        "complexity_distributions": human_dist,
        "color_human_final": final_color,
        "color_human_stages": load_json("warna_analisis.json"),
        "color_system": system_color,
        "complexity_system": metrics,
        "subgroup": subgroup,
        "sensitivity": sensitivity,
        "decomposition": decomposition,
        "mcnemar": mcnemar,
        "uniform_motifs": sorted(uniform_motifs),
        "mixed_motifs": sorted(mixed_motifs),
        "alpha_krippendorff": alpha_krippendorff,
        "correction_burden": correction_burden,
        "visual_only_no_prior": visual_only,
    }


def _fmt_pct(x):
    return f"{100 * x:.1f}%"


def main():
    res = run_all()
    d = res["dataset"]
    ch = res["complexity_human"]
    print("DATASET")
    print(f"  n={d['n']} motif={d['motif_count']} per_motif={set(d['per_motif_n'].values())} digital={d['digital_n']}")
    print("\nRELIABILITAS MANUSIA — KERUMITAN")
    print(f"  exact={ch['accuracy']:.4f} ({_fmt_pct(ch['accuracy'])}) kappa={ch['kappa']:.4f} qwk={ch['qwk']:.4f}")
    print(f"  konfusi={ch['confusion']}")
    print("\nRELIABILITAS MANUSIA — JUMLAH WARNA (label final)")
    f = res["color_human_final"]
    print(f"  exact={f['exact']}/{f['n']} ({_fmt_pct(f['exact_pct'])}) mae={f['mae']:.4f} icc={f['icc']:.4f}")
    print(f"  arsip mentah: {_fmt_pct(res['color_human_stages']['mentah']['cocok_persen'])} mae={res['color_human_stages']['mentah']['mae']:.3f} icc={res['color_human_stages']['mentah']['icc']:.4f}")
    s = res["color_system"]
    print("\nSISTEM — JUMLAH WARNA")
    print(f"  exact={s['exact']}/{s['n']} ({_fmt_pct(s['exact_pct'])}) mae={s['mae']:.3f} icc={s['icc']:.3f}")
    print("\nSISTEM — KERUMITAN")
    for key in ["deployed_vs_A1", "deployed_vs_A2", "deployed_vs_konsensus", "prior_vs_konsensus"]:
        m = res["complexity_system"][key]
        print(f"  {key}: acc={_fmt_pct(m['accuracy'])} kappa={m['kappa']:.3f} qwk={m['qwk']:.3f} macro_f1={m['macro_f1']:.3f}")
    print(f"  CI akurasi vs konsensus: {res['complexity_system']['deployed_vs_konsensus']['ci']['accuracy']}")
    print("\nDEKOMPOSISI & McNEmar")
    print("  ", res["decomposition"])
    for k, v in res["mcnemar"].items():
        print(f"  {k}: b={v['b']} c={v['c']} p={v['p']:.6f}")
    print("\nSUBGROP SERAGAM/BERVARIASI")
    sg = res["subgroup"]
    print(f"  uniform n={sg['uniform_n']} prior={_fmt_pct(sg['uniform_prior']['accuracy'])} deployed={_fmt_pct(sg['uniform_deployed']['accuracy'])}")
    print(f"  mixed   n={sg['mixed_n']} prior={_fmt_pct(sg['mixed_prior']['accuracy'])} deployed={_fmt_pct(sg['mixed_deployed']['accuracy'])}")
    sens = res["sensitivity"]
    hs, ss = sens["human"], sens["system"]
    print("\nSENSITIVITAS TANPA 19 CITRA DIGITAL (n=281)")
    print(f"  manusia: exact={_fmt_pct(hs['accuracy'])} kappa={hs['kappa']:.3f} qwk={hs['qwk']:.3f}")
    print(f"  sistem:  acc={_fmt_pct(ss['accuracy'])} kappa={ss['kappa']:.3f} qwk={ss['qwk']:.3f} macro_f1={ss['macro_f1']:.3f}")
    print(f"  sepakat={sens['agreed_correct']}/{sens['agreed_n']} sengketa={sens['disputed_correct']}/{sens['disputed_n']} konsensus=A1 {sens['consensus_same_as_A1']}/{sens['n_photo']}")

    ak = res["alpha_krippendorff"]
    print("\nALPHA KRIPPENDORFF (A1-A2)")
    print(f"  kerumitan (interval pada kode ordinal): {ak['complexity']:.3f}")
    print(f"  warna (interval): {ak['color']:.3f}")

    cb = res["correction_burden"]
    print("\nBEBAN KOREKSI WARNA (usulan sistem vs A1)")
    print(f"  perlu koreksi = {cb['need_correction']}/{cb['n']} ({_fmt_pct(cb['need_correction_pct'])})")
    print(f"  dalam +/-1 warna = {_fmt_pct(cb['within_1_pct'])} | MAE = {cb['mae']:.3f}")
    print(f"  distribusi |selisih| = {cb['dist_abs_diff']}")

    vo = res["visual_only_no_prior"]
    print("\nTANPA PRIOR MOTIF (visual murni, ambang 35/68) vs konsensus")
    print(f"  acc={_fmt_pct(vo['accuracy'])} kappa={vo['kappa']:.3f} qwk={vo['qwk']:.3f} macro_f1={vo['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
