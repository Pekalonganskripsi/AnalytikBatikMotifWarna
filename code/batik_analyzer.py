"""Analisis visual batik: skor kerumitan motif dan jumlah warna.

Pendekatan: computer vision deterministik (tanpa training) menggunakan
numpy + scipy + Pillow saja, agar ringan di server ARM tanpa GPU.

Output bersifat *saran*: setiap hasil menyertakan skor, subskor, dan
tingkat keyakinan.

Versi algoritma: lihat ALGORITHM_VERSION. Ambang batas ada di DEFAULTS
dan sengaja dikumpulkan di satu tempat untuk memudahkan kalibrasi.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage

ALGORITHM_VERSION = "cv-0.4.0"

DEFAULTS: dict[str, Any] = {
    # Ukuran kerja (piksel sisi terpanjang). Kecil = cepat, cukup untuk metrik global.
    "work_size": 640,
    "color_size": 192,
    "glcm_levels": 32,
    "glcm_distance": 1,
    # Warna (pipeline cv-0.4.0: CIELAB, CIEDE2000, segmentasi kain/latar)
    "kmeans_k": 10,
    "kmeans_iters": 15,
    "color_fit_pixels": 6000,
    "merge_ciede2000": 15.0,
    "min_area_frac": 0.015,
    "max_colors": 20,
    "bg_min_l": 75.0,
    "bg_max_chroma": 12.0,
    "flatten_light": True,
    "color_median": 3,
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


def ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Jarak warna CIEDE2000 (Sharma et al., 2005) vektor numpy."""
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    Cbar = (C1 + C2) / 2.0
    G = 0.5 * (1 - np.sqrt(Cbar ** 7 / (Cbar ** 7 + 25.0 ** 7)))
    a1p = (1 + G) * a1
    a2p = (1 + G) * a2
    C1p = np.hypot(a1p, b1)
    C2p = np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    dLp = L2 - L1
    dCp = C2p - C1p
    dhp = h2p - h1p
    dhp = np.where(dhp > 180, dhp - 360, np.where(dhp < -180, dhp + 360, dhp))
    dhp = np.where((C1p * C2p) == 0, 0.0, dhp)
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp) / 2.0)
    Lbarp = (L1 + L2) / 2.0
    Cbarp = (C1p + C2p) / 2.0
    hsum = h1p + h2p
    hdiff = np.abs(h1p - h2p)
    hbarp = np.where((C1p * C2p) == 0, hsum,
                     np.where(hdiff <= 180, hsum / 2.0,
                              np.where(hsum < 360, (hsum + 360) / 2.0,
                                       (hsum - 360) / 2.0)))
    T = (1 - 0.17 * np.cos(np.radians(hbarp - 30))
         + 0.24 * np.cos(np.radians(2 * hbarp))
         + 0.32 * np.cos(np.radians(3 * hbarp + 6))
         - 0.20 * np.cos(np.radians(4 * hbarp - 63)))
    dtheta = 30 * np.exp(-(((hbarp - 275) / 25.0) ** 2))
    RC = 2 * np.sqrt(Cbarp ** 7 / (Cbarp ** 7 + 25.0 ** 7))
    SL = 1 + (0.015 * (Lbarp - 50) ** 2) / np.sqrt(20 + (Lbarp - 50) ** 2)
    SC = 1 + 0.045 * Cbarp
    SH = 1 + 0.015 * Cbarp * T
    RT = -np.sin(np.radians(2 * dtheta)) * RC
    termL = dLp / SL
    termC = dCp / SC
    termH = dHp / SH
    return np.sqrt(np.maximum(0.0, termL ** 2 + termC ** 2 + termH ** 2
                              + RT * termC * termH))


def segment_cloth(grid_lab: np.ndarray, bg_min_l: float, bg_max_chroma: float):
    """Pisahkan latar terang-netral yang terhubung ke tepi citra dari kain."""
    L, a, b = grid_lab[..., 0], grid_lab[..., 1], grid_lab[..., 2]
    C = np.hypot(a, b)
    bright_neutral = (L >= bg_min_l) & (C <= bg_max_chroma)
    lbl, _ = ndimage.label(bright_neutral)
    border_labels = set(np.unique(np.concatenate([
        lbl[0, :], lbl[-1, :], lbl[:, 0], lbl[:, -1]])))
    border_labels.discard(0)
    ext_bg = np.isin(lbl, list(border_labels)) if border_labels else np.zeros_like(bright_neutral)
    cloth = ~ext_bg
    if float(cloth.mean()) < 0.15:
        cloth = np.ones_like(cloth, dtype=bool)
        ext_bg = np.zeros_like(cloth, dtype=bool)
    return cloth, ext_bg


def _kmeans_fit_predict(
    x_fit: np.ndarray, x_all: np.ndarray, k: int, iters: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """K-means++ deterministik pada subsampel, lalu tetapkan semua piksel kain."""
    rng = np.random.default_rng(seed)
    centers = [x_fit[rng.integers(len(x_fit))].copy()]
    d2 = ((x_fit - centers[0]) ** 2).sum(axis=1)
    for _ in range(1, k):
        total = float(d2.sum())
        if total <= 1e-9:
            centers.append(x_fit[rng.integers(len(x_fit))].copy())
            continue
        idx = int(rng.choice(len(x_fit), p=d2 / total))
        centers.append(x_fit[idx].copy())
        d2 = np.minimum(d2, ((x_fit - centers[-1]) ** 2).sum(axis=1))
    c = np.asarray(centers, dtype=np.float32)
    for _ in range(iters):
        dist = ((x_fit[:, None, :] - c[None, :, :]) ** 2).sum(-1)
        lb = dist.argmin(axis=1)
        new_c = c.copy()
        for j in range(k):
            member = lb == j
            if member.any():
                new_c[j] = x_fit[member].mean(axis=0)
        if np.allclose(new_c, c, atol=1e-3):
            c = new_c
            break
        c = new_c
    labels = np.zeros(len(x_all), dtype=np.int32)
    for start in range(0, len(x_all), 20000):
        chunk = x_all[start:start + 20000]
        labels[start:start + 20000] = (
            (chunk[:, None, :] - c[None, :, :]) ** 2
        ).sum(-1).argmin(axis=1)
    return c, labels


def _cluster_stats(
    labels: np.ndarray, lab: np.ndarray, rgb: np.ndarray, k: int
):
    counts = np.bincount(labels, minlength=k).astype(np.float64)
    clab = np.zeros((k, 3), dtype=np.float32)
    crgb = np.zeros((k, 3), dtype=np.float32)
    for j in range(k):
        member = labels == j
        if member.any():
            clab[j] = lab[member].mean(axis=0)
            crgb[j] = rgb[member].mean(axis=0)
    return clab, crgb, counts


def _merge_clusters_ciede2000(
    lab: np.ndarray, rgb: np.ndarray, counts: np.ndarray, threshold: float
):
    """Gabungkan pusat klaster dengan CIEDE2000 <= threshold (rata-rata berbobot)."""
    lab = lab.copy()
    rgb = rgb.copy()
    counts = counts.astype(np.float64).copy()
    keep = counts > 0
    lab, rgb, counts = lab[keep], rgb[keep], counts[keep]
    while len(lab) > 1:
        d = ciede2000(lab[:, None, :], lab[None, :, :])
        np.fill_diagonal(d, np.inf)
        i, j = np.unravel_index(int(np.argmin(d)), d.shape)
        if float(d[i, j]) > threshold:
            break
        total = counts[i] + counts[j]
        if total <= 0:
            break
        lab[i] = (lab[i] * counts[i] + lab[j] * counts[j]) / total
        rgb[i] = (rgb[i] * counts[i] + rgb[j] * counts[j]) / total
        counts[i] = total
        idx = [t for t in range(len(counts)) if t != j]
        lab, rgb, counts = lab[idx], rgb[idx], counts[idx]
    return lab, rgb, counts


def analyze_colors(img: Image.Image, cfg: dict[str, Any], seed: int = 7) -> dict[str, Any]:
    """Estimasi jumlah warna pewarna: CIELAB, CIEDE2000, segmentasi kain/latar."""
    small = _resize(img, cfg["color_size"])
    if cfg.get("color_median"):
        small = small.filter(ImageFilter.MedianFilter(int(cfg["color_median"])))
    arr = np.asarray(small, dtype=np.float32) / 255.0
    grid_lab = srgb_to_lab(arr)
    lab = grid_lab.copy()
    if cfg.get("flatten_light"):
        light = ndimage.gaussian_filter(grid_lab[..., 0], sigma=cfg["color_size"] / 8.0)
        offset = float(np.median(grid_lab[..., 0]))
        lab[..., 0] = np.clip(grid_lab[..., 0] - light + offset, 0.0, 100.0)

    cloth, ext_bg = segment_cloth(grid_lab, cfg["bg_min_l"], cfg["bg_max_chroma"])
    rgb_all = arr.reshape(-1, 3)
    lab_all = lab.reshape(-1, 3)
    cloth_idx = np.flatnonzero(cloth.reshape(-1))
    rng = np.random.default_rng(seed)
    # Stream RNG yang sama dipakai untuk subsampel ablasi seluruh piksel dan
    # pipeline kain, sehingga kedua jalur dapat dibandingkan secara deterministik.
    _ = rng.choice(len(lab_all), size=min(int(cfg["color_fit_pixels"]), len(lab_all)), replace=False)
    fit_idx = rng.choice(
        cloth_idx, size=min(int(cfg["color_fit_pixels"]), len(cloth_idx)), replace=False
    )
    lab_cloth = lab_all[cloth_idx]
    rgb_cloth = rgb_all[cloth_idx]
    _, labels = _kmeans_fit_predict(
        lab_all[fit_idx], lab_cloth, int(cfg["kmeans_k"]), int(cfg["kmeans_iters"]), seed
    )
    clab, crgb, counts = _cluster_stats(labels, lab_cloth, rgb_cloth, int(cfg["kmeans_k"]))
    clab, crgb, counts = _merge_clusters_ciede2000(
        clab, crgb, counts, float(cfg["merge_ciede2000"])
    )

    frac = counts / (counts.sum() or 1.0)
    keep = frac >= float(cfg["min_area_frac"])
    if not keep.any():
        keep[int(np.argmax(frac))] = True
    clab, crgb, frac = clab[keep], crgb[keep], frac[keep]
    is_bg = (clab[:, 0] >= float(cfg["bg_min_l"])) & (
        np.hypot(clab[:, 1], clab[:, 2]) <= float(cfg["bg_max_chroma"])
    )
    if bool(is_bg.all()):
        is_bg[int(np.argmax(frac))] = False

    order = np.argsort(-frac)
    palette = []
    for j in order:
        r, g, b = (int(round(float(v) * 255.0)) for v in crgb[j])
        palette.append({
            "hex": f"#{r:02x}{g:02x}{b:02x}",
            "rgb": [r, g, b],
            "percent": round(float(frac[j]) * 100.0, 1),
            "L": round(float(clab[j, 0]), 1),
            "is_background": bool(is_bg[j]),
        })
    count = int((~is_bg).sum())
    sep = math.inf
    bg_lab = clab[~is_bg]
    for a in range(len(bg_lab)):
        for b in range(a + 1, len(bg_lab)):
            sep = min(sep, float(ciede2000(bg_lab[a], bg_lab[b])))
    if not math.isfinite(sep):
        sep = 0.0
    coverage = float(sum(p["percent"] for p in palette if not p["is_background"])) / 100.0
    confidence = _clamp(0.42 + 0.30 * coverage + 0.02 * max(0.0, sep - 8.0), 0.30, 0.95)
    return {
        "count": count,
        "count_all": len(palette),
        "palette": palette,
        "seg_bg_frac": round(float(ext_bg.mean()), 4),
        "seg_cloth_frac": round(float(cloth.mean()), 4),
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


def analyze_image(
    path: str, cfg: dict[str, Any] | None = None
) -> dict[str, Any]:
    cfg = {**DEFAULTS, **(cfg or {})}
    started = time.perf_counter()
    raw = Image.open(path)
    try:
        raw.draft("RGB", (max(cfg["work_size"], cfg["color_size"]), max(cfg["work_size"], cfg["color_size"])))
    except Exception:
        pass
    img = ImageOps.exif_transpose(raw)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        img = bg
    else:
        img = img.convert("RGB")
    quality_img = _resize(img, max(cfg["work_size"], cfg["color_size"]))
    quality = assess_quality(quality_img, cfg["work_size"])
    # Analisis motif dan warna memakai citra asli (resolusi masing-masing diatur internal)
    # agar deterministik dan konsisten dengan evaluasi data 300 citra.
    original = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    result_motif = analyze_motif(original, cfg)
    colors = analyze_colors(original, cfg, seed=7)

    # Keyakinan gabungan: kualitas foto membatasi keyakinan kedua metrik.
    q = quality["score"]
    result_motif["confidence"] = round(_clamp(result_motif["confidence"] * (0.55 + 0.45 * q), 0.2, 0.95), 3)
    colors["confidence"] = round(_clamp(colors["confidence"] * (0.5 + 0.5 * q), 0.2, 0.95), 3)
    if not result_motif["detected"]:
        quality["warnings"].append("Motif tidak terdeteksi; pastikan kain memenuhi frame foto.")

    # Kelas memakai ambang global; prior motif adalah informasi label eksternal
    # yang hanya dipakai dalam evaluasi, bukan fitur analyzer.
    result_motif["kelas_global"] = result_motif["kelas"]

    return {
        "ok": True,
        "algorithm": ALGORITHM_VERSION,
        "image": {"width": img.size[0], "height": img.size[1]},
        "quality": quality,
        "motif": result_motif,
        "colors": colors,
        "processing_ms": int((time.perf_counter() - started) * 1000),
    }
