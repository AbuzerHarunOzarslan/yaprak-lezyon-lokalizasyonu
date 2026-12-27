"""Improved classical segmentation (v2), developed on atldsd_dev + plantseg_val only.

Fixes three failure modes seen on dev images:
  leaf   : yellow leaves were cut at the green border -> morphological reconstruction of the
           green|yellow mask from the green seed, accepted only when the result does not
           run along the image border (plain background); otherwise the v1 mask is kept
  lesion : midrib and leaf edge were taken for lesions -> thin components are removed with the
           distance transform (area / (pi r_max^2) large = line-like)
  lesion : black necrotic spots were missed -> L* well below the leaf median
"""
import cv2
import numpy as np
from .. import lesion_segmentation as ls

P = dict(shift=14.0, b=0.0, amin=122.0, dark=0.55, thin=5.0, border=0.25, erode=0.012)


def leaf_mask(img, p=P):
    v1 = ls.leaf_mask(img)
    cand = (ls.index_mask(img, 'green') | ls.index_mask(img, 'lab')).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, ls._kernel(ls._scale_k(img, 0.012)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    if n < 2:
        return v1
    overlap = np.bincount(lab[v1], minlength=n); overlap[0] = 0
    if not overlap.any():
        return v1
    m = lab == int(overlap.argmax())
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, ls._kernel(ls._scale_k(img, 0.08))).astype(bool)
    m = ls.fill_holes(m)
    edge = np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]])
    return m if edge.mean() < p['border'] else v1


def features(img, leaf, p=P):
    inner = cv2.erode(leaf.astype(np.uint8), ls._kernel(ls._scale_k(leaf, p['erode']))).astype(bool)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    return inner, lab


def lesion_mask(img, leaf, p=P):
    inner, lab = features(img, leaf, p)
    if inner.sum() < 50:
        return np.zeros(leaf.shape, bool)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    ar, br, Lr = np.percentile(a[inner], 25), np.percentile(b[inner], 25), np.median(L[inner])
    score = (a - ar) + p['b'] * np.maximum(b - br, 0)
    brown = (score > p['shift']) & (a > p['amin']) & ~((L < 50) & (a < 128))
    dark = (L < p['dark'] * Lr) & (a > p.get('adark', 118))
    m = ls.clean_mask(inner & (brown | dark), ref_area=int(leaf.sum())).astype(np.uint8)
    n, lb, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n < 2:
        return m.astype(bool)
    r = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    rmax = np.zeros(n); np.maximum.at(rmax, lb.ravel(), r.ravel())
    keep = st[:, 4] / (np.pi * np.maximum(rmax, 1) ** 2) < p['thin']; keep[0] = False
    return keep[lb] & leaf
