#!/usr/bin/env python3
"""Analisis tambahan naskah v4 (persisten): metrik tanpa ambang, ambang bersarang,
prior silang anotator, duplikat, korelasi fitur, audit kesalahan, CLIP+fitur tangan."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.svm import SVC

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / 'data'
OUT = DATA / 'extra_metrics.json'
KELAS = ['sederhana', 'sedang', 'rumit']
IDX = {k: i for i, k in enumerate(KELAS)}


def load_csv(name):
    with open(DATA / name, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def load_json(name):
    return json.loads((DATA / name).read_text(encoding='utf-8'))


hasil = {(r['motif'], int(r['nomor'])): r for r in load_json('hasil.json')}
fitur = {(r['motif'], int(r['nomor'])): r for r in load_json('fitur_motif.json')}
audit = {(r['motif'], int(r['nomor'])): r['kategori'] for r in load_csv('audit_citra_digital.csv')}
agr = {(r['motif'], int(r['nomor'])): (r['label_rater1'].strip().lower(), r['label_rater2'].strip().lower())
       for r in load_csv('annotator_agreement.csv')}
kons = {k: v[0] for k, v in agr.items()}
for r in load_csv('konsensus_kerumitan.csv'):
    kons[(r['motif'], int(r['nomor']))] = r['konsensus'].strip().lower()

from openpyxl import load_workbook
wb = load_workbook(DATA / '123.xlsx', read_only=True, data_only=True)
ws = wb['warna_300_rater123'] if 'warna_300_rater123' in wb.sheetnames else wb.active
rows = list(ws.iter_rows(values_only=True)); header = list(rows[0])
xlsx = {}
for row in rows[1:]:
    d = dict(zip(header, row)); xlsx[(d['motif'], int(d['nomor']))] = d

photo = [k for k in sorted(hasil) if audit.get(k) == 'foto']
scores = {k: float(hasil[k]['skor']) for k in photo}
y_k = np.array([IDX[kons[k]] for k in photo])
y_1 = np.array([IDX[agr[k][0]] for k in photo])
y_2 = np.array([IDX[agr[k][1]] for k in photo])
motifs = np.array([k[0] for k in photo])


def metrics(y, p):
    y = np.asarray(y, int); p = np.asarray(p, int); n = len(y)
    cm = np.bincount(y * 3 + p, minlength=9).reshape(3, 3).astype(float)
    acc = float(np.trace(cm) / n)
    h1, h2 = cm.sum(1), cm.sum(0)
    exp = np.outer(h1, h2) / n
    pe = float(np.trace(exp) / n)
    kappa = (acc - pe) / (1 - pe) if pe < 1 else float('nan')
    w = np.array([[(i - j) ** 2 / 4 for j in range(3)] for i in range(3)])
    qwk = 1 - float((w * cm).sum() / (w * exp).sum())
    f1 = []
    for c in range(3):
        tp = cm[c, c]; fp = cm[:, c].sum() - tp; fn = cm[c, :].sum() - tp
        pr = tp / (tp + fp) if tp + fp else 0
        rc = tp / (tp + fn) if tp + fn else 0
        f1.append(2 * pr * rc / (pr + rc) if pr + rc else 0)
    return {'acc': acc, 'kappa': float(kappa), 'qwk': float(qwk),
            'macro_f1': float(np.mean(f1)), 'confusion': cm.astype(int).tolist()}


def ordinal_cindex(y, s):
    y = np.asarray(y); s = np.asarray(s)
    c = d = t = 0
    for i, j in combinations(range(len(y)), 2):
        if y[i] == y[j]:
            continue
        if s[i] == s[j]:
            t += 1
        elif (y[i] > y[j] and s[i] > s[j]) or (y[i] < y[j] and s[i] < s[j]):
            c += 1
        else:
            d += 1
    return (c + 0.5 * t) / (c + d + t)


def pred_no(s, lo=35.0, hi=68.0):
    return np.array([0 if v < lo else 1 if v < hi else 2 for v in s])


def choose_thresholds(y, s):
    best = None
    for lo in range(20, 56):
        for hi in range(45, 86):
            if hi <= lo:
                continue
            m = metrics(y, pred_no(s, lo, hi))
            key = (m['acc'], m['qwk'], -abs(lo - 35) - abs(hi - 68))
            if best is None or key > best[0]:
                best = (key, lo, hi, m)
    return best[1], best[2], best[3]


def nested_thresholds():
    pred = np.zeros_like(y_k)
    chosen = []
    s_all = np.array([scores[k] for k in photo])
    for m in sorted(set(motifs.tolist())):
        tr, te = motifs != m, motifs == m
        lo, hi, _ = choose_thresholds(y_k[tr], s_all[tr])
        pred[te] = pred_no(s_all[te], lo, hi)
        chosen.append([m, lo, hi])
    m = metrics(y_k, pred)
    return {'thresholds': chosen, 'metrics': m,
            'pred_dist': {KELAS[i]: int((pred == i).sum()) for i in range(3)}}


def prior_predictions(labels, weight=0.10):
    groups = defaultdict(list)
    for k in photo:
        groups[k[0]].append(k)
    out = {}
    for k in photo:
        others = [o for o in groups[k[0]] if o != k]
        base = float(np.mean([IDX[labels[o]] for o in others]))
        so = [scores[o] for o in others]
        z = (scores[k] - float(np.mean(so))) / (float(np.std(so)) or 1.0)
        out[k] = int(min(2, max(0, round(base + weight * z))))
    return np.array([out[k] for k in photo])


def prior_only(labels):
    groups = defaultdict(list)
    for k in photo:
        groups[k[0]].append(k)
    return np.array([int(min(2, max(0, round(float(np.mean([IDX[labels[o]] for o in groups[k[0]] if o != k]))))))
                     for k in photo])


def cross_rater_prior():
    res = {}
    for name, labels, target in [
        ('A2->A1', {k: agr[k][1] for k in photo}, y_1),
        ('A1->A2', {k: agr[k][0] for k in photo}, y_2),
    ]:
        res[name] = {'prior': metrics(target, prior_predictions(labels)),
                     'prior_only': metrics(target, prior_only(labels))}
    return res


def duplicate_check():
    def dhash(path, size=8):
        im = Image.open(path).convert('L').resize((size + 1, size), Image.Resampling.LANCZOS)
        a = np.asarray(im, int)
        return (a[:, 1:] > a[:, :-1]).flatten()

    def phash(path, size=32, low=8):
        im = Image.open(path).convert('L').resize((size, size), Image.Resampling.LANCZOS)
        a = np.asarray(im, float)
        d = np.abs(np.fft.fft2(a))[:low, :low]
        return (d > np.median(d)).flatten()

    paths = {}
    for r in load_csv('audit_citra_digital.csv'):
        paths[(r['motif'], int(r['nomor']))] = next((DATA / 'foto').rglob(r['file']))
    dh = {k: dhash(paths[k]) for k in photo}
    ph = {k: phash(paths[k]) for k in photo}
    res = {'dhash_pairs_le5': [], 'dhash_pairs_le10': [], 'phash_pairs_le5': [],
           'phash_pairs_le10': [], 'exact_duplicate_bytes': []}
    hashes = {}
    for k in photo:
        hashes.setdefault(hashlib.sha256(paths[k].read_bytes()).hexdigest(), []).append(k)
    res['exact_duplicate_bytes'] = [v for v in hashes.values() if len(v) > 1]
    by = defaultdict(list)
    for k in photo:
        by[k[0]].append(k)
    for m, ks in by.items():
        for a, b in combinations(ks, 2):
            dd = int(np.count_nonzero(dh[a] != dh[b]))
            pd = int(np.count_nonzero(ph[a] != ph[b]))
            if dd <= 5:
                res['dhash_pairs_le5'].append([m, a[1], b[1], dd])
            if dd <= 10:
                res['dhash_pairs_le10'].append([m, a[1], b[1], dd])
            if pd <= 5:
                res['phash_pairs_le5'].append([m, a[1], b[1], pd])
            if pd <= 10:
                res['phash_pairs_le10'].append([m, a[1], b[1], pd])
    return res


def duplicate_aware_prior(dup):
    pairs = set()
    for key in ['dhash_pairs_le10', 'phash_pairs_le10']:
        for m, a, b, _ in dup[key]:
            pairs.add((m, a, b)); pairs.add((m, b, a))
    groups = defaultdict(list)
    for k in photo:
        groups[k[0]].append(k)
    out = {}
    for k in photo:
        others = [o for o in groups[k[0]] if o != k and (k[0], k[1], o[1]) not in pairs]
        if not others:
            others = [o for o in groups[k[0]] if o != k]
        base = float(np.mean([IDX[agr[o][0]] for o in others]))
        so = [scores[o] for o in others]
        z = (scores[k] - float(np.mean(so))) / (float(np.std(so)) or 1.0)
        out[k] = int(min(2, max(0, round(base + 0.10 * z))))
    pred = np.array([out[k] for k in photo])
    return {'pairs_excluded': len(pairs) // 2,
            'vs_consensus': metrics(y_k, pred), 'vs_A1': metrics(y_1, pred)}


def feature_correlations():
    feats = ['edge_density', 'glcm_entropy', 'fractal_dimension', 'component_density',
             'fft_high_ratio', 'lbp_entropy', 'garis', 'tekstur', 'bentuk', 'frekuensi', 'skor']
    out = {}
    for name in feats:
        vals = []
        for k in photo:
            if name in hasil[k]:
                vals.append(float(hasil[k][name]))
            elif name in hasil[k].get('subscores', {}):
                vals.append(float(hasil[k]['subscores'][name]))
            else:
                vals.append(float(fitur[k][name]))
        vals = np.array(vals)
        out[name] = {'spearman_consensus': float(spearmanr(vals, y_k).statistic),
                     'spearman_A1': float(spearmanr(vals, y_1).statistic),
                     'spearman_A2': float(spearmanr(vals, y_2).statistic)}
    return out


def error_audit():
    import sys
    sys.path.insert(0, str(REPO / 'code'))
    import batik_analyzer as ba

    def lab_from_hex(h):
        rgb = np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float) / 255.0
        return ba.srgb_to_lab(rgb.reshape(1, 1, 3))[0, 0]

    over, under, exact = [], [], []
    for k in photo:
        ref = int(xlsx[k]['r1_warna']); pred = int(hasil[k]['warna_tebak'])
        pal = hasil[k]['palette']; nonbg = [p for p in pal if not p['is_background']]
        labs = [lab_from_hex(p['hex']) for p in nonbg]
        min_de = float('inf')
        for a, b in combinations(range(len(labs)), 2):
            min_de = min(min_de, float(ba.ciede2000(labs[a], labs[b])))
        rec = {'motif': k[0], 'nomor': k[1], 'ref': ref, 'pred': pred,
               'n_clusters': len(pal), 'n_low_area': sum(1 for p in nonbg if p['percent'] < 5.0),
               'min_delta_e': 0.0 if not np.isfinite(min_de) else min_de,
               'coverage': sum(p['percent'] for p in nonbg) / 100.0}
        (over if pred > ref else under if pred < ref else exact).append(rec)

    def summarize(recs):
        return {'n': len(recs),
                'mean_clusters': float(np.mean([r['n_clusters'] for r in recs])) if recs else None,
                'with_low_area': int(sum(1 for r in recs if r['n_low_area'] >= 1)),
                'mean_min_delta_e': float(np.mean([r['min_delta_e'] for r in recs])) if recs else None,
                'with_near_duplicate_de10': int(sum(1 for r in recs if r['min_delta_e'] < 10)),
                'mean_coverage': float(np.mean([r['coverage'] for r in recs])) if recs else None}
    return {'over': summarize(over), 'under': summarize(under), 'exact': summarize(exact),
            'over_examples': sorted(over, key=lambda r: -(r['pred'] - r['ref']))[:10],
            'under_examples': sorted(under, key=lambda r: (r['pred'] - r['ref']))[:10],
            'exact_examples': exact[:10]}


def clip_plus_handcrafted():
    npz = np.load(DATA / 'clip_embeddings.npz', allow_pickle=True)
    ekey = [(str(m), int(n)) for m, n in zip(npz['motif'], npz['nomor'])]
    eidx = {k: i for i, k in enumerate(ekey)}
    emb = npz['emb'].astype(float)
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    X_clip = np.array([emb[eidx[k]] for k in photo])
    X_hand = np.array([[float(fitur[k][c]) for c in ['edge_density', 'glcm_entropy', 'fractal_dimension',
                                                     'component_density', 'fft_high_ratio', 'warna_tebak']]
                       for k in photo])
    specs = {'CLIP': (X_clip, 10.0), 'hand': (X_hand, 1.0),
             'CLIP+hand': (np.hstack([X_clip, X_hand]), 10.0)}
    res = {}
    for name, (X, ridge_alpha) in specs.items():
        res[name] = {}
        for mname, mk, ordinal in [
            ('logreg', lambda: LogisticRegression(C=1.0, max_iter=2000, random_state=42), False),
            ('linearSVM', lambda: SVC(kernel='linear', C=1.0, random_state=42), False),
            ('ridge', lambda: Ridge(alpha=ridge_alpha, random_state=42), True),
        ]:
            X = np.asarray(X, float); y = y_k; yp = np.zeros_like(y)
            for m in sorted(set(motifs.tolist())):
                tr, te = motifs != m, motifs == m
                mu, sd = X[tr].mean(0), X[tr].std(0); sd[sd == 0] = 1
                model = mk(); model.fit((X[tr] - mu) / sd, y[tr])
                yp[te] = (np.clip(np.round(model.predict((X[te] - mu) / sd)), 0, 2).astype(int)
                          if ordinal else model.predict((X[te] - mu) / sd))
            res[name][mname] = metrics(y, yp)
    return res


def main():
    res = {}
    s_all = [scores[k] for k in photo]
    res['threshold_free'] = {
        'spearman_consensus': float(spearmanr(s_all, y_k).statistic),
        'spearman_A1': float(spearmanr(s_all, y_1).statistic),
        'spearman_A2': float(spearmanr(s_all, y_2).statistic),
        'ordinal_cindex_consensus': ordinal_cindex(y_k, s_all),
        'ordinal_cindex_A1': ordinal_cindex(y_1, s_all),
        'ordinal_cindex_A2': ordinal_cindex(y_2, s_all),
        'fixed_35_68': metrics(y_k, pred_no(s_all)),
    }
    res['nested_thresholds'] = nested_thresholds()
    res['cross_rater_prior'] = cross_rater_prior()
    res['duplicates'] = duplicate_check()
    res['duplicate_aware_prior'] = duplicate_aware_prior(res['duplicates'])
    res['feature_correlations'] = feature_correlations()
    res['error_audit'] = error_audit()
    res['clip_plus_handcrafted'] = clip_plus_handcrafted()
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding='utf-8')
    print('written', OUT)
    print(json.dumps({k: res[k] for k in ['threshold_free', 'nested_thresholds', 'cross_rater_prior',
                                          'duplicate_aware_prior', 'clip_plus_handcrafted']},
                     indent=1, ensure_ascii=False)[:10000])


if __name__ == '__main__':
    main()
