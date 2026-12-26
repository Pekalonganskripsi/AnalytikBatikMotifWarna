#!/usr/bin/env python3
"""Ambang warna per citra 10-20, ambang bersarang, dan regresi ordinal palet."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / 'data'
sys.path.insert(0, str(REPO / 'code'))
import batik_analyzer as ba

OUT = DATA / 'color_nested.json'
THRESHOLDS = list(range(10, 21))


def load_csv(name):
    with open(DATA / name, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def load_json(name):
    return json.loads((DATA / name).read_text(encoding='utf-8'))


def counts_for_image(path):
    img = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
    cfg = ba.DEFAULTS
    small = ba._resize(img, cfg['color_size'])
    if cfg.get('color_median'):
        small = small.filter(ImageFilter.MedianFilter(int(cfg['color_median'])))
    arr = np.asarray(small, dtype=np.float32) / 255.0
    grid_lab = ba.srgb_to_lab(arr)
    lab = grid_lab.copy()
    if cfg.get('flatten_light'):
        light = ba.ndimage.gaussian_filter(grid_lab[..., 0], sigma=cfg['color_size'] / 8.0)
        offset = float(np.median(grid_lab[..., 0]))
        lab[..., 0] = np.clip(grid_lab[..., 0] - light + offset, 0.0, 100.0)
    cloth, _ = ba.segment_cloth(grid_lab, cfg['bg_min_l'], cfg['bg_max_chroma'])
    rgb_all = arr.reshape(-1, 3); lab_all = lab.reshape(-1, 3)
    cloth_idx = np.flatnonzero(cloth.reshape(-1))
    rng = np.random.default_rng(7)
    _ = rng.choice(len(lab_all), size=min(int(cfg['color_fit_pixels']), len(lab_all)), replace=False)
    fit_idx = rng.choice(cloth_idx, size=min(int(cfg['color_fit_pixels']), len(cloth_idx)), replace=False)
    lab_cloth = lab_all[cloth_idx]; rgb_cloth = rgb_all[cloth_idx]
    _, labels = ba._kmeans_fit_predict(lab_all[fit_idx], lab_cloth, int(cfg['kmeans_k']),
                                       int(cfg['kmeans_iters']), 7)
    clab, crgb, counts = ba._cluster_stats(labels, lab_cloth, rgb_cloth, int(cfg['kmeans_k']))
    out = {}
    for th in THRESHOLDS:
        l2, r2, c2 = ba._merge_clusters_ciede2000(clab.copy(), crgb.copy(), counts.copy(), th)
        frac = c2 / (c2.sum() or 1.0)
        keep = frac >= float(cfg['min_area_frac'])
        if not keep.any():
            keep[int(np.argmax(frac))] = True
        l2, r2, frac = l2[keep], r2[keep], frac[keep]
        is_bg = (l2[:, 0] >= float(cfg['bg_min_l'])) & (
            np.hypot(l2[:, 1], l2[:, 2]) <= float(cfg['bg_max_chroma']))
        if bool(is_bg.all()):
            is_bg[int(np.argmax(frac))] = False
        out[str(th)] = int((~is_bg).sum())
    return out


def icc_2_1(x, y):
    d = np.column_stack([np.asarray(x, float), np.asarray(y, float)])
    n, k = d.shape
    grand = d.mean(); rm = d.mean(1); cm = d.mean(0)
    SSR = k * ((rm - grand) ** 2).sum(); SSC = n * ((cm - grand) ** 2).sum()
    SST = ((d - grand) ** 2).sum(); SSE = SST - SSR - SSC
    MSR = SSR / (n - 1); MSC = SSC / (k - 1); MSE = SSE / ((n - 1) * (k - 1))
    return float((MSR - MSE) / (MSR + (k - 1) * MSE + k / n * (MSC - MSE)))


def metrics_count(ref, pred):
    ref = np.asarray(ref, int); pred = np.asarray(pred, int); d = pred - ref
    return {'exact': float((d == 0).mean()), 'within1': float((np.abs(d) <= 1).mean()),
            'mae': float(np.abs(d).mean()), 'bias': float(d.mean()),
            'icc': float(icc_2_1(ref, pred))}


def main():
    hasil = {(r['motif'], int(r['nomor'])): r for r in load_json('hasil.json')}
    audit = {(r['motif'], int(r['nomor'])): r['kategori'] for r in load_csv('audit_citra_digital.csv')}
    from openpyxl import load_workbook
    wb = load_workbook(DATA / '123.xlsx', read_only=True, data_only=True)
    ws = wb['warna_300_rater123'] if 'warna_300_rater123' in wb.sheetnames else wb.active
    rows = list(ws.iter_rows(values_only=True)); header = list(rows[0])
    xlsx = {}
    for row in rows[1:]:
        d = dict(zip(header, row)); xlsx[(d['motif'], int(d['nomor']))] = d
    photo = [k for k in sorted(hasil) if audit.get(k) == 'foto']
    paths = {(r['motif'], int(r['nomor'])): next((DATA / 'foto').rglob(r['file']))
             for r in load_csv('audit_citra_digital.csv')}
    counts = {}
    for i, k in enumerate(photo):
        counts[k] = counts_for_image(paths[k])
        if (i + 1) % 50 == 0:
            print(i + 1, flush=True)
    ref = np.array([int(xlsx[k]['r1_warna']) for k in photo])
    mismatch = [k for k in photo if counts[k]['15'] != int(hasil[k]['warna_tebak'])]
    print('th15 mismatch', len(mismatch), mismatch[:3])
    fixed = {}
    for th in THRESHOLDS:
        fixed[str(th)] = metrics_count(ref, np.array([counts[k][str(th)] for k in photo]))
    motifs = np.array([k[0] for k in photo])
    chosen = {}
    for m in sorted(set(motifs.tolist())):
        tr, te = motifs != m, motifs == m
        best = None
        for th in THRESHOLDS:
            pred = np.array([counts[k][str(th)] for k, t in zip(photo, tr) if t])
            mm = metrics_count(ref[tr], pred)
            key = (mm['exact'], -mm['mae'])
            if best is None or key > best[0]:
                best = (key, th)
        chosen[m] = best[1]
    pred_nested = np.array([counts[k][str(chosen[k[0]])] for k in photo])
    nested = metrics_count(ref, pred_nested)
    feats = []
    for k in photo:
        c = counts[k]; pal = hasil[k]['palette']
        nonbg = [p for p in pal if not p['is_background']]
        areas = sorted([p['percent'] for p in nonbg], reverse=True)
        labs = []
        for p in nonbg:
            rgb = np.array([int(p['hex'][i:i + 2], 16) for i in (1, 3, 5)], float) / 255.0
            labs.append(ba.srgb_to_lab(rgb.reshape(1, 1, 3))[0, 0])
        min_de = 999.0
        for a in range(len(labs)):
            for b in range(a + 1, len(labs)):
                min_de = min(min_de, float(ba.ciede2000(labs[a], labs[b])))
        feats.append([c[str(t)] for t in THRESHOLDS] + [len(nonbg), max(areas) if areas else 0,
                     min_de, sum(areas) / 100.0, len(pal)])
    X = np.array(feats, float); y = ref
    yp_ridge = np.zeros_like(y); yp_gbr = np.zeros_like(y)
    for m in sorted(set(motifs.tolist())):
        tr, te = motifs != m, motifs == m
        mu, sd = X[tr].mean(0), X[tr].std(0); sd[sd == 0] = 1
        for yp, mk in [(yp_ridge, lambda: Ridge(alpha=1.0, random_state=42)),
                       (yp_gbr, lambda: GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                                                  max_depth=3, random_state=42))]:
            model = mk(); model.fit((X[tr] - mu) / sd, y[tr])
            yp[te] = np.clip(np.round(model.predict((X[te] - mu) / sd)), 1, 10).astype(int)
    out = {'n': len(photo), 'fixed': fixed, 'nested': nested, 'chosen': chosen,
           'ordinal_palette': {'ridge': metrics_count(y, yp_ridge), 'gbr': metrics_count(y, yp_gbr)},
           'counts_th15_match': len(mismatch),
           'keys': [[k[0], k[1]] for k in photo],
           'counts': {f'{k[0]}|{k[1]}': counts[k] for k in photo},
           'pred_nested': pred_nested.tolist(), 'pred_ridge': yp_ridge.tolist(),
           'pred_gbr': yp_gbr.tolist(), 'ref': ref.tolist()}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: out[k] for k in ['n', 'fixed', 'nested', 'chosen', 'ordinal_palette', 'counts_th15_match']},
                     indent=1, ensure_ascii=False)[:9000])


if __name__ == '__main__':
    main()
