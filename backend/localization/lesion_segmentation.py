"""Classical leaf-lesion segmentation (Digital Image Processing course core).

Pipeline (all pure functions on uint8 RGB arrays, masks are bool):
  1. preprocess      : downscale (longest side <= 512) + median filter
  2. leaf_mask       : Excess Green (chromatic) + Otsu, brown/yellow pixels near green,
                       largest connected component, closing, hole filling
  3. lesion_*        : pixels inside the leaf that deviate from healthy green
                       (Lab a* + Otsu | HSV thresholds | k-means in Lab)
  4. clean_mask      : opening / closing / minimum-area filter
  5. components      : connected components, contours, bounding boxes
  6. severity        : lesion area / leaf area (%)

CLI (from backend/):
  python -m localization.lesion_segmentation --input localization/samples --out localization/outputs/classic [--method lab|hsv|kmeans|all]
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

METHODS = ('lab', 'hsv', 'kmeans')
DEFAULT_METHOD = 'lab'
# Minimum colour shift (Lab a* units, OpenCV 8-bit scale) between healthy tissue and a
# lesion. Stops Otsu / k-means from splitting a uniformly healthy leaf into two classes.
# Chosen on the PlantSeg *val* subset (eval_dice.py --tune; grid 8/12/16 x 0.25/0.5).
# A first visual choice (12 / 0.25) gave cleaner PlantVillage panels but lower val Dice.
MIN_A_SHIFT = 8.0
# Weight of the b* (yellowing) shift relative to a*.
B_WEIGHT = 0.5


# ----------------------------------------------------------------------------- basics
def preprocess(img: np.ndarray, max_side: int = 512, median_k: int = 5) -> np.ndarray:
    """Downscale so the longest side is <= max_side (never upscale), then median filter."""
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return cv2.medianBlur(img, median_k) if median_k > 1 else img.copy()


def _kernel(size: int) -> np.ndarray:
    size = max(1, int(size)) | 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _scale_k(mask_or_img: np.ndarray, frac: float) -> int:
    """Kernel size proportional to the image size (so 256 px and 512 px behave alike)."""
    return max(3, int(round(max(mask_or_img.shape[:2]) * frac)) | 1)


def otsu_threshold(values: np.ndarray) -> float:
    """Otsu threshold of a 1-D float array (any range), computed on a 256-bin histogram."""
    values = np.asarray(values, np.float64).ravel()
    if values.size == 0:
        return 0.0
    lo, hi = float(values.min()), float(values.max())
    if hi - lo < 1e-9:
        return hi
    q = np.round((values - lo) / (hi - lo) * 255).astype(np.uint8)
    t, _ = cv2.threshold(q.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return lo + (t + 0.5) / 255 * (hi - lo)


def excess_green(img: np.ndarray) -> np.ndarray:
    """ExG = 2g - r - b on chromatic (brightness-normalised) coordinates, range [-1, 2]."""
    f = img.astype(np.float32)
    s = f.sum(axis=2) + 1e-6
    r, g, b = f[..., 0] / s, f[..., 1] / s, f[..., 2] / s
    return 2 * g - r - b


def largest_component(mask: np.ndarray) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros(mask.shape, bool)
    return labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill background regions not connected to the image border (flood fill from a padded corner)."""
    m = np.pad(mask.astype(np.uint8), 1)
    flood = m.copy()
    cv2.floodFill(flood, np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8), (0, 0), 1)
    return (m.astype(bool) | (flood == 0))[1:-1, 1:-1]


# ----------------------------------------------------------------------------- leaf
def yellow_green_index(img: np.ndarray) -> np.ndarray:
    """Lab b* - a* (OpenCV 8-bit Lab, both centred at 128).

    Green (a* < 128, b* > 128), yellow (b* >> 128) and brown (b* > a* > 128) tissue are all
    positive; grey/white/black backgrounds are ~0 and blue/purple backgrounds negative.
    Unlike ExG it does not exclude brown lesions or very dark green.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    return lab[..., 2] - lab[..., 1]


def greenness(img: np.ndarray) -> np.ndarray:
    """128 - a* (OpenCV 8-bit Lab): positive only for green tissue (incl. dark and bluish
    green). Brown soil, wood, skin and grey backgrounds are <= 0."""
    return 128.0 - cv2.cvtColor(img, cv2.COLOR_RGB2LAB)[..., 1].astype(np.float32)


# index -> (function, floor, cap). Threshold = clip(Otsu, floor, cap). The cap matters for
# 'green': when the leaf fills the frame, Otsu would split light vs dark green instead of
# leaf vs background. 'exg' is the classic Excess Green index (kept for the report).
LEAF_INDICES = {'green': (greenness, 3.0, 6.0), 'lab': (yellow_green_index, 6.0, 12.0), 'exg': (excess_green, 0.05, 1.0)}
DEFAULT_LEAF_INDEX = 'green'


def index_mask(img: np.ndarray, index: str) -> np.ndarray:
    func, floor, cap = LEAF_INDICES[index]
    score = func(img)
    return score > float(np.clip(otsu_threshold(score), floor, cap))


def leaf_mask(img: np.ndarray, index: str = DEFAULT_LEAF_INDEX) -> np.ndarray:
    """Segment the main leaf.

    1. seed: green tissue (index mask, default Lab 128-a* with Otsu clipped to [3, 6])
    2. add yellow/brown pixels (Lab b*-a* index) only within a band around the green seed,
       so lesions on the leaf margin are kept but distant brown soil/wood is not
    3. opening -> largest connected component -> closing -> hole filling
       (lesions enclosed by the leaf become part of it)
    """
    seed = index_mask(img, index)
    if index == 'green':
        band = cv2.dilate(seed.astype(np.uint8), _kernel(_scale_k(img, 0.04))).astype(bool)
        seed = seed | (index_mask(img, 'lab') & band)
    plant = cv2.morphologyEx(seed.astype(np.uint8), cv2.MORPH_OPEN, _kernel(3)).astype(bool)
    leaf = largest_component(plant)
    leaf = cv2.morphologyEx(leaf.astype(np.uint8), cv2.MORPH_CLOSE, _kernel(_scale_k(img, 0.04))).astype(bool)
    return fill_holes(leaf)


# ----------------------------------------------------------------------------- lesions
def _inner(leaf: np.ndarray) -> np.ndarray:
    """Leaf mask eroded by a few pixels: the boundary mixes background colour into the leaf."""
    return cv2.erode(leaf.astype(np.uint8), _kernel(_scale_k(leaf, 0.012))).astype(bool)


def lesion_lab_otsu(img: np.ndarray, leaf: np.ndarray) -> np.ndarray:
    """Lab a* (green -> red/brown) thresholded with Otsu over leaf pixels.

    Score = a* shift from the leaf's healthy reference (25th percentile, i.e. the greenest
    quarter) plus B_WEIGHT x the b* (yellowing) shift. Threshold = max(Otsu, MIN_A_SHIFT).
    Dark green shadow (low L*, a* < 128) is excluded.
    """
    inner = _inner(leaf)
    if inner.sum() < 50:
        return np.zeros(leaf.shape, bool)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    a_ref, b_ref = np.percentile(a[inner], 25), np.percentile(b[inner], 25)
    score = (a - a_ref) + B_WEIGHT * np.maximum(b - b_ref, 0)
    t = max(otsu_threshold(score[inner]), MIN_A_SHIFT)
    # Dark pixels have compressed a*/b*; a dark pixel counts only if it is not green (a* >= 128).
    shadow = (L < 50) & (a < 128)
    return inner & (score > t) & ~shadow


def lesion_hsv(img: np.ndarray, leaf: np.ndarray) -> np.ndarray:
    """Fixed HSV rules: hue outside the green band, or very dark, or washed-out grey/white."""
    inner = _inner(leaf)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    not_green = (h < 30) | (h > 90)            # < 60 deg (yellow, brown, red) or > 180 deg
    necrotic = (v < 60) & ((h < 30) | (s < 60))  # black/brown spots, not dark green shadow
    greyish = (s < 45) & (v < 230)              # grey centres, mildew (not specular white)
    return inner & (not_green | necrotic | greyish)


def lesion_kmeans(img: np.ndarray, leaf: np.ndarray, k: int = 4, seed: int = 0) -> np.ndarray:
    """k-means on the (a*, b*) chromaticity of leaf pixels; clusters whose centre is clearly
    redder/yellower than the greenest large cluster are lesions. L* is left out on purpose:
    with it the clusters split by brightness (light/shadow) instead of by colour."""
    inner = _inner(leaf)
    if inner.sum() < k * 20:
        return np.zeros(leaf.shape, bool)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    pixels = np.ascontiguousarray(lab[inner][:, 1:])
    cv2.setRNGSeed(seed)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, labels, centres = cv2.kmeans(pixels, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    counts = np.bincount(labels, minlength=k)
    # Healthy reference: the greenest cluster among those holding >= 15 % of leaf pixels.
    big = np.where(counts >= 0.15 * counts.sum())[0]
    ref = big[np.argmin(centres[big, 0])] if big.size else int(np.argmin(centres[:, 0]))
    shift = (centres[:, 0] - centres[ref, 0]) + B_WEIGHT * np.maximum(centres[:, 1] - centres[ref, 1], 0)
    is_lesion = shift > MIN_A_SHIFT
    out = np.zeros(leaf.shape, bool)
    out[inner] = is_lesion[labels]
    return out


LESION_FUNCS = {'lab': lesion_lab_otsu, 'hsv': lesion_hsv, 'kmeans': lesion_kmeans}


# ----------------------------------------------------------------------------- post
def clean_mask(mask: np.ndarray, open_k: int | None = None, close_k: int | None = None,
               min_area_frac: float = 0.0008, ref_area: int | None = None) -> np.ndarray:
    """Opening (remove speckle) -> closing (merge spot fragments) -> drop small components.
    min_area_frac is relative to ref_area (leaf area) or the image area."""
    open_k = open_k or 3
    close_k = close_k or _scale_k(mask, 0.012)
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, _kernel(open_k))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _kernel(close_k))
    min_area = max(4, int(min_area_frac * (ref_area if ref_area else mask.size)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[labels]


@dataclass
class Lesion:
    box: tuple[int, int, int, int]      # x, y, w, h
    area: int
    contour: np.ndarray = field(repr=False)


def components(mask: np.ndarray) -> list[Lesion]:
    """Connected components (8-neighbourhood) with bounding boxes and outer contours."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        cs, _ = cv2.findContours((labels == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out.append(Lesion((x, y, w, h), area, max(cs, key=cv2.contourArea)))
    return sorted(out, key=lambda l: -l.area)


def severity(lesion: np.ndarray, leaf: np.ndarray) -> float:
    """Affected area in percent of the leaf area."""
    la = int(leaf.sum())
    return 0.0 if la == 0 else 100.0 * int((lesion & leaf).sum()) / la


@dataclass
class Segmentation:
    image: np.ndarray = field(repr=False)        # preprocessed RGB
    leaf: np.ndarray = field(repr=False)
    lesion_raw: np.ndarray = field(repr=False)
    lesion: np.ndarray = field(repr=False)
    lesions: list[Lesion]
    severity: float
    method: str
    ms: float


def segment(img: np.ndarray, method: str = DEFAULT_METHOD, max_side: int = 512) -> Segmentation:
    t0 = time.perf_counter()
    proc = preprocess(img, max_side)
    leaf = leaf_mask(proc)
    raw = LESION_FUNCS[method](proc, leaf)
    lesion = clean_mask(raw, ref_area=int(leaf.sum()) or None) & leaf
    ms = (time.perf_counter() - t0) * 1000
    return Segmentation(proc, leaf, raw, lesion, components(lesion), severity(lesion, leaf), method, ms)


# ----------------------------------------------------------------------------- io / cli
def read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f'cannot read image: {path}')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def image_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))


def main(argv=None):
    from . import viz
    ap = argparse.ArgumentParser(description='Classical leaf-lesion segmentation')
    ap.add_argument('--input', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--method', default=DEFAULT_METHOD, choices=(*METHODS, 'all'))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    summary = []
    for path in image_files(args.input):
        img = read_rgb(path)
        methods = METHODS if args.method == 'all' else (args.method,)
        segs = {m: segment(img, m) for m in methods}
        if args.method == 'all':
            first = segs[METHODS[0]]
            tiles = [viz.tile(first.image, 'Orijinal'), viz.tile(viz.mask_rgb(first.leaf), 'Yaprak maskesi')]
            tiles += [viz.tile(viz.overlay(s.image, s.lesions), f'{m}: %{s.severity:.1f}  ({s.ms:.0f} ms)') for m, s in segs.items()]
            panel = viz.hstack(tiles)
        else:
            s = segs[args.method]
            panel = viz.hstack([viz.tile(s.image, 'Orijinal'), viz.tile(viz.mask_rgb(s.leaf), 'Yaprak maskesi'),
                                viz.tile(viz.lesion_rgb(s.leaf, s.lesion), 'Lezyon maskesi'),
                                viz.tile(viz.overlay(s.image, s.lesions), f'Kontur  %{s.severity:.1f}')])
        viz.save(panel, args.out / f'{path.stem}.png')
        summary.append({'file': path.name, **{m: {'severity': round(s.severity, 2), 'lesions': len(s.lesions),
                                                   'ms': round(s.ms, 1)} for m, s in segs.items()}})
        print(path.name, {m: f'{s.severity:.1f}%' for m, s in segs.items()})
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
