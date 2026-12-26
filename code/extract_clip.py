#!/usr/bin/env python3
"""Ekstrak embedding vision beku CLIP ViT-B/32 untuk 300 citra.

Model yang dipakai dalam naskah adalah vision encoder CLIP ViT-B/32 dalam
format ONNX terkuantisasi (``clip-vit-b-32-vision-quantized.onnx``). Model
tidak disertakan di repositori; unduh/ekspor sendiri lalu jalankan:

    python code/extract_clip.py --model /path/clip_vision_quant.onnx

Keluaran: ``data/clip_embeddings.npz`` berisi ``emb`` (300 x 512), ``motif``,
``nomor``, dan ``filename``. Skrip ini membutuhkan ``onnxruntime`` dan Pillow.
Embedding yang sudah diekstrak tersedia di repositori sehingga
``code/ml_baseline.py`` dapat dijalankan tanpa model tersebut.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def preprocess(path, size=224):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = img.size
    scale = size / min(w, h)
    nw, nh = max(size, round(w * scale)), max(size, round(h * scale))
    img = img.resize((nw, nh), Image.Resampling.BICUBIC)
    left, top = (nw - size) // 2, (nh - size) // 2
    img = img.crop((left, top, left + size, top + size))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return np.transpose(arr, (2, 0, 1)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="path ke vision encoder ONNX")
    ap.add_argument("--out", default=str(DATA / "clip_embeddings.npz"))
    args = ap.parse_args()
    import onnxruntime as ort

    audit = list(csv.DictReader(open(DATA / "audit_citra_digital.csv", encoding="utf-8")))
    paths = []
    for row in audit:
        path = next((DATA / "foto").rglob(row["file"]))
        paths.append((row["motif"], int(row["nomor"]), row["file"], path))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(args.model, sess_options=opts,
                                providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    feats = []
    for i, (_, _, _, path) in enumerate(paths):
        x = preprocess(path)[None, ...]
        out = sess.run(None, {in_name: x})[0]
        feats.append(out.reshape(-1, out.shape[-1])[0] if out.ndim > 2 else out.reshape(-1))
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/300", flush=True)
    emb = np.asarray(feats, dtype=np.float32)
    np.savez_compressed(
        args.out, emb=emb,
        motif=np.array([p[0] for p in paths]),
        nomor=np.array([p[1] for p in paths], dtype=np.int64),
        filename=np.array([p[2] for p in paths]),
    )
    print("tersimpan", args.out, emb.shape)


if __name__ == "__main__":
    main()
