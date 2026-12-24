"""Analisis visual batik: skor kerumitan motif dan jumlah warna.

Pendekatan: computer vision deterministik (tanpa training) menggunakan
numpy + scipy + Pillow saja, agar ringan di server ARM tanpa GPU.

Output bersifat *saran*: setiap hasil menyertakan skor, subskor, dan
tingkat keyakinan supaya pengguna tetap bisa mengoreksi.

Versi algoritma: lihat ALGORITHM_VERSION. Ambang batas ada di DEFAULTS
dan sengaja dikumpulkan di satu tempat untuk memudahkan kalibrasi.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage

ALGORITHM_VERSION = "cv-0.3.0"

DEFAULTS: dict[str, Any] = {
    # Ukuran kerja (piksel sisi terpanjang). Kecil = cepat, cukup untuk metrik global.
    "work_size": 640,
    "color_size": 192,
    "glcm_levels": 32,
    "glcm_distance": 1,
    # Warna
    "kmeans_k": 10,
    "kmeans_iters": 20,
    "merge_delta_e": 12.0,
    "merge_hue_tol": 15.0,
    "merge_hue_chroma_min": 10.0,
    "min_area_frac": 0.015,
    "max_colors": 20,
    "background_min_l": 70.0,
    "background_max_chroma": 14.0,
    "flatten_light": True,
    "color_median": 3,
    "color_lightness_weight": 0.30,
    # Klasifikasi kerumitan
    "thresholds": {"sederhana": 35.0, "sedang": 68.0},
    "weights": {"garis": 0.32, "tekstur": 0.28, "bentuk": 0.22, "frekuensi": 0.18},
    # Normalisasi subskor (provisional, perlu kalibrasi dengan data berlabel)
    "edge_density_range": [0.03, 0.45],   # 0 .. 100
    "freq_ratio_range": [0.12, 0.85],
    "component_density_range": [3.0, 160.0],  # per 100k piksel
    "fractal_range": [1.10, 1.92],
}


# ---------------------------------------------------------------- utilitas


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def _scale(v: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 0.0
    return _clamp((v - lo) / (hi - lo)) * 100.0


def _resize(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    longest = max(w, h)
    if longest <= max_side:
        return img
    factor = max_side / float(longest)
    return img.resize((max(1, round(w * factor)), max(1, round(h * factor))), Image.Resampling.LANCZOS)


def load_image(path: str, work_size: int = 1024) -> Image.Image:
    """Buka gambar, hormati orientasi EXIF, dan kecilkan sebelum diproses."""
    img = Image.open(path)
    try:
        img.draft("RGB", (work_size, work_size))  # percepat decode JPEG
    except Exception:
        pass
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        img = bg
    else:
        img = img.convert("RGB")
    return _resize(img, work_size)


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """rgb float 0..1 (...,3) -> CIELAB (...,3)."""
    mask = rgb > 0.04045
    lin = np.where(mask, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    matrix = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float32,
    )
    xyz = lin @ matrix.T
    xyz /= np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    return np.stack(
        [116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])],
        axis=-1,
    ).astype(np.float32)


def to_hex(rgb: np.ndarray) -> str:
    r, g, b = (int(round(float(v))) for v in rgb)
    return f"#{_clamp(r, 0, 255):02x}{_clamp(g, 0, 255):02x}{_clamp(b, 0, 255):02x}"


# ---------------------------------------------------------------- kualitas


def assess_quality(img: Image.Image, work_size: int) -> dict[str, Any]:
    gray = np.asarray(img.convert("L"), dtype=np.float32)[::2, ::2]
    lap = ndimage.laplace(gray)
    # Ketajaman diukur per blok lalu diambil persentil ke-90, supaya area kain
    # yang polos tidak membuat foto yang tajam dianggap blur.
    h, w = gray.shape
    ys = np.linspace(0, h, 9).astype(int)
    xs = np.linspace(0, w, 9).astype(int)
    block_vars = [
        float(lap[ys[i] : ys[i + 1], xs[j] : xs[j + 1]].var())
        for i in range(8)
        for j in range(8)
        if ys[i + 1] > ys[i] and xs[j + 1] > xs[j]
    ]
    sharp = float(np.percentile(block_vars, 90)) if block_vars else 0.0
    blur = _clamp(sharp / 700.0)

    dark = float(np.mean(gray < 18.0))
    bright = float(np.mean(gray > 242.0))
    exposure = _clamp(1.0 - (dark + bright) * 2.5)
    long_side = max(img.size)
    resolution = _clamp(long_side / float(work_size))

    warnings: list[str] = []
    if exposure < 0.55:
        warnings.append("Pencahayaan tidak merata atau ada area terlalu gelap/terang.")
    if resolution < 0.55:
        warnings.append("Resolusi foto rendah; gunakan foto yang lebih besar.")
    if blur < 0.35:
        warnings.append("Foto kurang fokus; hasil analisa bisa meleset.")

    score = 0.45 * blur + 0.35 * exposure + 0.20 * resolution
    return {
        "score": round(score, 3),
        "sharpness": round(sharp, 1),
        "blur": round(blur, 3),
        "exposure": round(exposure, 3),
        "resolution": round(resolution, 3),
        "warnings": warnings,
    }


# ---------------------------------------------------------------- warna


def _kmeans(x: np.ndarray, k: int, iters: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """K-means sederhana dengan inisialisasi k-means++ deterministik."""
    rng = np.random.default_rng(seed)
    centers = [x[rng.integers(len(x))].copy()]
    d2 = ((x - centers[0]) ** 2).sum(axis=1)
    for _ in range(1, k):
        total = float(d2.sum())
        if total <= 1e-9:
            centers.append(x[rng.integers(len(x))].copy())
            continue
        idx = int(rng.choice(len(x), p=(d2 / total)))
        centers.append(x[idx].copy())
        d2 = np.minimum(d2, ((x - centers[-1]) ** 2).sum(axis=1))
    c = np.asarray(centers, dtype=np.float32)

    labels = np.zeros(len(x), dtype=np.int32)
    x_sq = (x * x).sum(axis=1)[:, None]
    for _ in range(iters):
        # ||x-c||^2 = ||x||^2 - 2x.c + ||c||^2  (pakai matmul, jauh lebih cepat)
        dist = x_sq - 2.0 * (x @ c.T) + (c * c).sum(axis=1)[None, :]
        new_labels = dist.argmin(axis=1)
        new_c = c.copy()
        for j in range(k):
            member = new_labels == j
            if member.any():
                new_c[j] = x[member].mean(axis=0)
        if np.allclose(new_c, c, atol=1e-2):
            labels = new_labels
            c = new_c
            break
        labels, c = new_labels, new_c
    counts = np.bincount(labels, minlength=k).astype(np.float64)
    return c, labels, counts


def _merge_clusters(
    space: np.ndarray, lab: np.ndarray, rgb: np.ndarray, counts: np.ndarray, threshold: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Gabungkan cluster yang jaraknya di bawah threshold (di ruang `space`)."""
    space = space.copy()
    lab = lab.copy()
    rgb = rgb.copy()
    counts = counts.copy()
    while len(space) > 2:
        diff = space[:, None, :] - space[None, :, :]
        dist = np.sqrt((diff ** 2).sum(axis=2))
        np.fill_diagonal(dist, np.inf)
        i, j = np.unravel_index(np.argmin(dist), dist.shape)
        if dist[i, j] > threshold:
            break
        total = counts[i] + counts[j]
        if total <= 0:
            break
        space[i] = (space[i] * counts[i] + space[j] * counts[j]) / total
        lab[i] = (lab[i] * counts[i] + lab[j] * counts[j]) / total
        rgb[i] = (rgb[i] * counts[i] + rgb[j] * counts[j]) / total
        counts[i] = total
        space = np.delete(space, j, axis=0)
        lab = np.delete(lab, j, axis=0)
        rgb = np.delete(rgb, j, axis=0)
        counts = np.delete(counts, j, axis=0)
    return space, lab, rgb, counts


def _merge_by_hue(
    space: np.ndarray,
    lab: np.ndarray,
    rgb: np.ndarray,
    counts: np.ndarray,
    hue_tol: float,
    chroma_min: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Gabungkan cluster yang hue-nya berdekatan (beda hanya gelap/terang).

    Pewarna batik dihitung sebagai jenis warna, bukan gradasi bayangan/ketebalan,
    sehingga dua cluster dengan hue hampir sama dianggap satu warna.
    Warna netral (kroma rendah, mis. hitam/putih kain) tidak ikut digabung.
    """
    space = space.copy()
    lab = lab.copy()
    rgb = rgb.copy()
    counts = counts.copy()

    def hue(c: np.ndarray) -> float:
        return math.degrees(math.atan2(float(c[2]), float(c[1]))) % 360.0

    while len(space) > 2:
        chroma = np.hypot(lab[:, 1], lab[:, 2])
        best = (math.inf, -1, -1)
        for i in range(len(space)):
            if chroma[i] < chroma_min:
                continue
            for j in range(i + 1, len(space)):
                if chroma[j] < chroma_min:
                    continue
                d = abs(hue(lab[i]) - hue(lab[j])) % 360.0
                d = min(d, 360.0 - d)
                if d < best[0]:
                    best = (d, i, j)
        if best[1] < 0 or best[0] > hue_tol:
            break
        d, i, j = best
        total = counts[i] + counts[j]
        if total <= 0:
            break
        space[i] = (space[i] * counts[i] + space[j] * counts[j]) / total
        lab[i] = (lab[i] * counts[i] + lab[j] * counts[j]) / total
        rgb[i] = (rgb[i] * counts[i] + rgb[j] * counts[j]) / total
        counts[i] = total
        space = np.delete(space, j, axis=0)
        lab = np.delete(lab, j, axis=0)
        rgb = np.delete(rgb, j, axis=0)
        counts = np.delete(counts, j, axis=0)
    return space, lab, rgb, counts


def analyze_colors(img: Image.Image, cfg: dict[str, Any], seed: int = 7) -> dict[str, Any]:
    small = _resize(img, cfg["color_size"])
    # Median filter meredam noise sensor dan bintik kecil, tetapi bisa
    # menghilangkan garis tipis. 0 = mati.
    if cfg.get("color_median"):
        small = small.filter(ImageFilter.MedianFilter(int(cfg["color_median"])))
    arr = np.asarray(small, dtype=np.float32) / 255.0
    flat = arr.reshape(-1, 3)
    # subsample agar konsisten dan cepat
    step = max(1, len(flat) // (cfg["color_size"] ** 2))
    flat = flat[::step]
    lab = srgb_to_lab(flat)
    if cfg.get("flatten_light"):
        # Kurangi gradasi pencahayaan/bayangan: L dikurangi komponen L yang halus.
        grid = srgb_to_lab(arr)
        light = ndimage.gaussian_filter(grid[..., 0], sigma=cfg["color_size"] / 8.0)
        offset = float(np.median(grid[..., 0]))
        lab[:, 0] = np.clip(lab[:, 0] - light.reshape(-1)[::step] + offset, 0.0, 100.0)

    # Pengelompokan dilakukan pada (a, b, L*0.3): hue/kroma dominan, terang-gelap
    # hanya berpengaruh kecil, sehingga bayangan kain tidak dihitung sebagai warna baru.
    weight = float(cfg["color_lightness_weight"])
    space = np.stack([lab[:, 1], lab[:, 2], (lab[:, 0] - 50.0) * weight], axis=1).astype(np.float32)

    k = min(cfg["kmeans_k"], max(2, len(flat) // 8))
    centers_space, labels, counts = _kmeans(space, k, cfg["kmeans_iters"], seed)

    centers_lab = np.zeros((len(centers_space), 3), dtype=np.float32)
    centers_rgb = np.zeros((len(centers_space), 3), dtype=np.float32)
    for j in range(len(centers_space)):
        member = labels == j
        if member.any():
            centers_lab[j] = lab[member].mean(axis=0)
            centers_rgb[j] = flat[member].mean(axis=0)

    centers_space, centers_lab, centers_rgb, counts = _merge_clusters(
        centers_space, centers_lab, centers_rgb, counts, cfg["merge_delta_e"]
    )
    # Gabung lagi berdasarkan hue: pewarna sama yang tampak lebih gelap/terang
    # karena lipatan atau ketebalan canting tetap dihitung satu warna.
    centers_space, centers_lab, centers_rgb, counts = _merge_by_hue(
        centers_space,
        centers_lab,
        centers_rgb,
        counts,
        cfg["merge_hue_tol"],
        cfg["merge_hue_chroma_min"],
    )

    total = float(counts.sum()) or 1.0
    frac = counts / total
    order = np.argsort(-frac)
    centers_space = centers_space[order]
    centers_lab, centers_rgb, frac = centers_lab[order], centers_rgb[order], frac[order]

    # Batasi jumlah warna maksimum: gabungkan yang terkecil ke tetangga terdekat.
    while len(frac) > cfg["max_colors"]:
        dist = np.sqrt(((centers_space[:, None, :] - centers_space[None, :, :]) ** 2).sum(-1))
        np.fill_diagonal(dist, np.inf)
        i, j = np.unravel_index(np.argmin(dist), dist.shape)
        total_frac = frac[i] + frac[j]
        for arr_ in (centers_space, centers_lab, centers_rgb):
            arr_[i] = (arr_[i] * frac[i] + arr_[j] * frac[j]) / total_frac
        frac[i] = total_frac
        keep = [idx for idx in range(len(frac)) if idx != j]
        centers_space, centers_lab, centers_rgb, frac = (
            centers_space[keep],
            centers_lab[keep],
            centers_rgb[keep],
            frac[keep],
        )

    kept = frac >= cfg["min_area_frac"]
    if kept.sum() < 1:
        kept[int(np.argmax(frac))] = True

    palette = []
    for lab_c, rgb_c, f, ok in zip(centers_lab, centers_rgb, frac, kept):
        if not ok:
            continue
        r, g, b = (int(round(float(v) * 255.0)) for v in rgb_c)
        is_bg = (
            float(lab_c[0]) >= cfg["background_min_l"]
            and math.hypot(float(lab_c[1]), float(lab_c[2])) <= cfg["background_max_chroma"]
        )
        palette.append(
            {
                "hex": f"#{r:02x}{g:02x}{b:02x}",
                "rgb": [r, g, b],
                "percent": round(float(f) * 100.0, 1),
                "is_background": bool(is_bg),
            }
        )

    # Pemisahan warna minimum (di bidang a-b) -> indikator palet mudah dipisahkan.
    kept_lab = [c for c, ok in zip(centers_lab, kept) if ok]
    sep = math.inf
    for a in range(len(kept_lab)):
        for b in range(a + 1, len(kept_lab)):
            sep = min(sep, math.hypot(float(kept_lab[a][1] - kept_lab[b][1]), float(kept_lab[a][2] - kept_lab[b][2])))
    if not math.isfinite(sep):
        sep = 0.0

    non_bg = [p for p in palette if not p["is_background"]]
    count_all = len(palette)
    count_fg = len(non_bg) if non_bg else count_all
    coverage = float(sum(p["percent"] for p in palette)) / 100.0
    confidence = _clamp(0.42 + 0.30 * coverage + 0.02 * max(0.0, sep - 8.0), 0.30, 0.95)

    return {
        "count": count_all,
        "count_excluding_background": count_fg,
        "palette": palette,
        "delta_e_min": round(sep, 2),
        "coverage": round(coverage, 3),
        "confidence": round(confidence, 3),
    }


# ---------------------------------------------------------------- motif


def _sobel_magnitude(gray: np.ndarray) -> np.ndarray:
    gx = ndimage.sobel(gray, axis=1, mode="reflect")
    gy = ndimage.sobel(gray, axis=0, mode="reflect")
    return np.hypot(gx, gy)


def _edge_map(gray: np.ndarray) -> tuple[np.ndarray, float]:
    smooth = ndimage.gaussian_filter(gray, 1.2)
    mag = _sobel_magnitude(smooth)
    # Ambang adaptif: relatif terhadap kontras gambar, dengan lantai absolut.
    thr = max(38.0, 0.28 * float(np.percentile(mag, 99.0)))
    edges = mag > thr
    return edges, float(edges.mean())


def _glcm_features(gray: np.ndarray, levels: int, distance: int) -> dict[str, float]:
    quant = np.clip((gray.astype(np.float32) / 256.0 * levels).astype(np.int32), 0, levels - 1)
    props = {"contrast": [], "homogeneity": [], "energy": [], "entropy": [], "correlation": []}
    offsets = [(0, distance), (distance, 0), (distance, distance), (distance, -distance)]
    i_idx, j_idx = np.meshgrid(np.arange(levels), np.arange(levels), indexing="ij")
    i_f = i_idx.astype(np.float32)
    j_f = j_idx.astype(np.float32)

    for dy, dx in offsets:
        a = quant[max(0, dy) : quant.shape[0] + min(0, dy), max(0, dx) : quant.shape[1] + min(0, dx)]
        b = quant[max(0, -dy) : quant.shape[0] + min(0, -dy), max(0, -dx) : quant.shape[1] + min(0, -dx)]
        if a.size == 0:
            continue
        idx = a.ravel().astype(np.int64) * levels + b.ravel().astype(np.int64)
        hist = np.bincount(idx, minlength=levels * levels).astype(np.float64).reshape(levels, levels)
        hist += hist.T
        total = hist.sum()
        if total <= 0:
            continue
        p = hist / total
        nz = p[p > 0]
        props["contrast"].append(float(((i_f - j_f) ** 2 * p).sum()))
        props["homogeneity"].append(float((p / (1.0 + np.abs(i_f - j_f))).sum()))
        props["energy"].append(float(np.sqrt((p ** 2).sum())))
        props["entropy"].append(float(-(nz * np.log2(nz)).sum()))
        mean_i = float((i_f * p).sum())
        mean_j = float((j_f * p).sum())
        std_i = float(np.sqrt(((i_f - mean_i) ** 2 * p).sum()))
        std_j = float(np.sqrt(((j_f - mean_j) ** 2 * p).sum()))
        denom = std_i * std_j
        props["correlation"].append(
            float((((i_f - mean_i) * (j_f - mean_j)) * p).sum() / denom) if denom > 0 else 0.0
        )

    return {key: float(np.mean(vals)) if vals else 0.0 for key, vals in props.items()}


def _fractal_dimension(edges: np.ndarray) -> float:
    sizes = [2, 4, 8, 16, 32, 64]
    counts: list[float] = []
    used: list[float] = []
    h, w = edges.shape
    for size in sizes:
        pad_h = (-h) % size
        pad_w = (-w) % size
        padded = np.pad(edges, ((0, pad_h), (0, pad_w)), constant_values=False)
        boxes = padded.reshape(padded.shape[0] // size, size, padded.shape[1] // size, size)
        n = int(boxes.any(axis=(1, 3)).sum())
        if n > 0:
            counts.append(math.log(n))
            used.append(math.log(1.0 / size))
    if len(counts) < 2:
        return 1.0
    slope = float(np.polyfit(used, counts, 1)[0])
    return _clamp(slope, 1.0, 2.0)


def _fft_ratio(gray: np.ndarray) -> float:
    g = gray.astype(np.float32) - float(gray.mean())
    window = np.outer(np.hanning(g.shape[0]), np.hanning(g.shape[1])).astype(np.float32)
    spectrum = np.fft.rfft2(g * window)
    power = np.abs(spectrum) ** 2
    h, w = gray.shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    radius = np.sqrt(fy ** 2 + fx ** 2)
    total = float(power.sum())
    if total <= 0:
        return 0.0
    return float(power[radius > 0.14].sum() / total)


def _lbp_entropy(gray: np.ndarray) -> float:
    g = gray.astype(np.int16)
    codes = np.zeros(g.shape, dtype=np.uint16)
    neighbors = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    for bit, (dy, dx) in enumerate(neighbors):
        shifted = np.roll(np.roll(g, dy, axis=0), dx, axis=1)
        codes |= ((shifted >= g).astype(np.uint16) << bit)
    hist = np.bincount(codes.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    nz = p[p > 0]
    return float(-(nz * np.log2(nz)).sum() / 8.0)


def analyze_motif(img: Image.Image, cfg: dict[str, Any]) -> dict[str, Any]:
    gray_img = _resize(img.convert("L"), cfg["work_size"])
    gray = np.asarray(gray_img, dtype=np.float32)

    edges, edge_density = _edge_map(gray)
    glcm = _glcm_features(gray, cfg["glcm_levels"], cfg["glcm_distance"])
    fd = _fractal_dimension(edges)

    labeled, n_components = ndimage.label(ndimage.binary_dilation(edges, iterations=1))
    comp_density = n_components / (gray.size / 100000.0)
    freq_ratio = _fft_ratio(gray)
    lbp = _lbp_entropy(gray)

    contrast_norm = float(glcm["contrast"]) / (cfg["glcm_levels"] - 1) ** 2
    texture = 100.0 * _clamp(
        0.45 * (glcm["entropy"] / 10.0)
        + 0.25 * (1.0 - glcm["homogeneity"])
        + 0.20 * (1.0 - glcm["energy"])
        + 0.10 * lbp
    )
    subs = {
        "garis": _scale(edge_density, *cfg["edge_density_range"]),
        "tekstur": texture,
        "bentuk": 100.0
        * _clamp(
            0.5 * _scale(fd, *cfg["fractal_range"]) / 100.0
            + 0.5 * _scale(comp_density, *cfg["component_density_range"]) / 100.0
        ),
        "frekuensi": _scale(freq_ratio, *cfg["freq_ratio_range"]),
    }
    score = sum(subs[k] * w for k, w in cfg["weights"].items())
    score = round(score, 1)

    thresholds = cfg["thresholds"]
    if score < thresholds["sederhana"]:
        kelas = "sederhana"
    elif score < thresholds["sedang"]:
        kelas = "sedang"
    else:
        kelas = "rumit"

    spread = float(np.std(list(subs.values())))
    confidence = _clamp(0.9 - spread / 55.0, 0.30, 0.95)

    return {
        "score": score,
        "kelas": kelas,
        "confidence": round(confidence, 3),
        "detected": bool(edge_density >= 0.012),
        "subscores": {k: round(v, 1) for k, v in subs.items()},
        "metrics": {
            "edge_density": round(edge_density, 4),
            "glcm_contrast": round(float(glcm["contrast"]), 2),
            "glcm_homogeneity": round(float(glcm["homogeneity"]), 4),
            "glcm_energy": round(float(glcm["energy"]), 4),
            "glcm_entropy": round(float(glcm["entropy"]), 3),
            "glcm_correlation": round(float(glcm["correlation"]), 4),
            "fractal_dimension": round(fd, 3),
            "component_density": round(comp_density, 2),
            "fft_high_ratio": round(freq_ratio, 4),
            "lbp_entropy": round(lbp, 4),
        },
    }


def _profiles_path() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "motif_profiles.json")


_PROFILE_CACHE: dict[str, Any] | None = None


def load_motif_profiles() -> dict[str, Any]:
    """Tabel profil motif hasil kalibrasi (opsional).

    Bila berkas tidak ada, aplikasi tetap berjalan dengan ambang global.
    """
    global _PROFILE_CACHE
    if _PROFILE_CACHE is None:
        try:
            with open(_profiles_path(), "r", encoding="utf-8") as handle:
                _PROFILE_CACHE = json.load(handle)
        except (OSError, ValueError):
            _PROFILE_CACHE = {"version": 0, "weight": 0.0, "kelas": ["sederhana", "sedang", "rumit"], "profiles": {}}
    return _PROFILE_CACHE


def classify_with_profile(score: float, motif: str | None) -> dict[str, Any] | None:
    """Kelas kerumitan memakai profil jenis motif (bila tersedia)."""
    if not motif:
        return None
    data = load_motif_profiles()
    profile = (data.get("profiles") or {}).get(motif)
    if not profile:
        return None
    weight = float(data.get("weight", 0.1))
    sd = float(profile.get("sd") or 1.0)
    z = (score - float(profile["mean"])) / sd if sd > 0 else 0.0
    raw = float(profile["base"]) + weight * z
    index = int(min(2, max(0, round(raw))))
    return {
        "kelas_index": index,
        "kelas": data["kelas"][index],
        "motif": motif,
        "motif_nama": profile.get("nama", motif),
        "base": round(float(profile["base"]), 3),
        "z": round(z, 2),
        "nilai": round(raw, 3),
        "n": int(profile.get("n", 0)),
        "distribusi": profile.get("distribusi", {}),
    }


# ---------------------------------------------------------------- orkestrasi


def analyze_image(
    path: str, cfg: dict[str, Any] | None = None, motif: str | None = None
) -> dict[str, Any]:
    cfg = {**DEFAULTS, **(cfg or {})}
    started = time.perf_counter()
    img = load_image(path, cfg["work_size"])
    quality = assess_quality(img, cfg["work_size"])
    result_motif = analyze_motif(img, cfg)
    colors = analyze_colors(img, cfg, seed=7)

    # Keyakinan gabungan: kualitas foto membatasi keyakinan kedua metrik.
    q = quality["score"]
    result_motif["confidence"] = round(_clamp(result_motif["confidence"] * (0.55 + 0.45 * q), 0.2, 0.95), 3)
    colors["confidence"] = round(_clamp(colors["confidence"] * (0.5 + 0.5 * q), 0.2, 0.95), 3)
    if not result_motif["detected"]:
        quality["warnings"].append("Motif tidak terdeteksi; pastikan kain memenuhi frame foto.")

    # Kelas dari ambang global (dipakai bila jenis motif tidak dipilih).
    result_motif["kelas_global"] = result_motif["kelas"]
    result_motif["motif_dipakai"] = None
    classified = classify_with_profile(result_motif["score"], motif)
    if classified:
        result_motif["kelas"] = classified["kelas"]
        result_motif["kelas_index"] = classified["kelas_index"]
        result_motif["motif_dipakai"] = {
            "slug": classified["motif"],
            "nama": classified["motif_nama"],
            "base": classified["base"],
            "z": classified["z"],
            "n": classified["n"],
        }
        # Profil motif membuat hasil lebih dapat diandalkan, tetapi foto yang
        # menyimpang jauh dari pola motifnya tetap menurunkan keyakinan.
        spread = max(0.15, 1.0 - min(1.0, abs(classified["z"]) / 2.5))
        result_motif["confidence"] = round(
            _clamp(0.55 + 0.4 * result_motif["confidence"] * spread, 0.3, 0.95), 3
        )

    return {
        "ok": True,
        "algorithm": ALGORITHM_VERSION,
        "image": {"width": img.size[0], "height": img.size[1]},
        "quality": quality,
        "motif": result_motif,
        "colors": colors,
        "processing_ms": int((time.perf_counter() - started) * 1000),
    }
