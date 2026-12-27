"""Hybrid localization: classical lesion mask gated by the classifier's CAM, plus panels.

Final lesions = classical lesion mask  ∩  (CAM > thr)
  mode='pixel'     : literal pixel-wise intersection
  mode='component' : keep a whole classical lesion component if its MEAN CAM value > thr
                     (the 4x4 CAM is very coarse; a pixel intersection cuts lesions along
                     the blurred CAM border, component gating keeps the classical outline.
                     The peak value was tried first but rejected almost nothing: the
                     upsampled CAM is a broad blob that touches nearly every component.)
If the classifier *confidently* predicts a healthy class, no lesion is reported
(cam.suppress_lesions). Defaults (pixel mode, thr 0.4) were chosen on the PlantSeg val subset.

CLI (from backend/):
  python -m localization.combine --input localization/samples --out localization/outputs
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import viz
from .cam import LABELS, BACKEND, load_model, predict_with_cam, suppress_lesions
from .lesion_segmentation import (DEFAULT_METHOD, METHODS, Lesion, components, image_files, read_rgb,
                                  segment, severity)

DEFAULT_THR = 0.4
DEFAULT_MODE = 'pixel'


def _turkish_names() -> dict[str, str]:
    try:
        plants = json.loads((BACKEND / 'model_plants.json').read_text(encoding='utf-8'))
        return {c['label']: f"{p['name']} – {c['name']}" for p in plants for c in p['classes']}
    except (OSError, KeyError, ValueError):
        return {}


TR_NAMES = _turkish_names()


@dataclass
class Combined:
    lesion: np.ndarray = field(repr=False)
    lesions: list[Lesion]
    rejected: list[Lesion]
    severity: float


def combine(lesion: np.ndarray, leaf: np.ndarray, cam_map: np.ndarray, healthy: bool,
            thr: float = DEFAULT_THR, mode: str = DEFAULT_MODE) -> Combined:
    if cam_map.shape != lesion.shape:
        raise ValueError(f'CAM {cam_map.shape} and mask {lesion.shape} differ')
    if healthy:
        return Combined(np.zeros_like(lesion, bool), [], components(lesion), 0.0)
    hot = cam_map > thr
    if mode == 'pixel':
        out = lesion & hot
        kept = components(out)
        rejected = [l for l in components(lesion) if not (hot[l.contour[:, 0, 1], l.contour[:, 0, 0]]).any()]
    elif mode == 'component':
        n, labels = cv2.connectedComponents(lesion.astype(np.uint8), connectivity=8)
        if n > 1:
            area = np.bincount(labels.ravel(), minlength=n)
            mean = np.bincount(labels.ravel(), weights=cam_map.ravel(), minlength=n) / np.maximum(area, 1)
            keep = mean > thr
            keep[0] = False
            out = keep[labels]
        else:
            out = np.zeros_like(lesion, bool)
        kept = components(out)
        rejected = components(lesion & ~out)
    else:
        raise ValueError(mode)
    return Combined(out, kept, rejected, severity(out, leaf))


def make_panel(seg, pred: dict, comb: Combined, thr: float, title: str = '') -> np.ndarray:
    img = seg.image
    final_title = 'Birleşik (sağlıklı: lezyon yok)' if suppress_lesions(pred) else f'Birleşik  %{comb.severity:.1f}'
    tiles = [viz.tile(img, 'Orijinal'),
             viz.tile(viz.mask_rgb(seg.leaf), 'Yaprak maskesi'),
             viz.tile(viz.lesion_rgb(seg.leaf, seg.lesion), f'Klasik lezyon  %{seg.severity:.1f}'),
             viz.tile(viz.overlay(img, comb.lesions, rejected=comb.rejected), final_title),
             viz.tile(viz.heatmap(img, pred['cam'], thr=thr), f'CAM (eşik {thr:.2f})')]
    name = TR_NAMES.get(pred['label'], pred['label'])
    flag = ' · belirsiz' if pred['uncertain'] else ''
    text = (f"{title}  |  Tahmin: {name} ({pred['probability'] * 100:.0f}%{flag})  |  "
            f"klasik {seg.ms:.0f} ms, CAM+model {pred['ms']:.0f} ms")
    return viz.footer(viz.hstack(tiles), text)


def run(input_dir: Path, out_dir: Path, method: str = DEFAULT_METHOD, thr: float = DEFAULT_THR,
        mode: str = DEFAULT_MODE) -> list[dict]:
    runtime = load_model()
    sources = {}
    src_file = input_dir / 'source.json'
    if src_file.exists():
        sources = {r['file']: r for r in json.loads(src_file.read_text(encoding='utf-8'))}
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for path in image_files(input_dir):
        img = read_rgb(path)
        seg = segment(img, method)
        h, w = seg.image.shape[:2]
        pred = predict_with_cam(runtime, seg.image, (w, h))
        t0 = time.perf_counter()
        comb = combine(seg.lesion, seg.leaf, pred['cam'], suppress_lesions(pred), thr, mode)
        comb_ms = (time.perf_counter() - t0) * 1000
        viz.save(make_panel(seg, pred, comb, thr, path.stem), out_dir / f'{path.stem}.png')
        src = sources.get(path.name, {})
        row = {'file': path.name, 'source': src.get('source'), 'expected': src.get('label'),
               'predicted': pred['label'], 'probability': round(pred['probability'], 4), 'uncertain': pred['uncertain'],
               'method': method, 'cam_threshold': thr, 'mode': mode, 'size': [w, h],
               'severity_classic': round(seg.severity, 2), 'severity_combined': round(comb.severity, 2),
               'lesions_classic': len(seg.lesions), 'lesions_combined': len(comb.lesions),
               'boxes': [l.box for l in comb.lesions],
               'ms': {'classic': round(seg.ms, 1), 'model_cam': round(pred['ms'], 1), 'combine': round(comb_ms, 1)}}
        summary.append(row)
        print(f"{path.name:36s} pred={pred['label']:40s} p={pred['probability']:.2f} "
              f"klasik={seg.severity:5.1f}% birlesik={comb.severity:5.1f}%")
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description='Hybrid lesion localization (classical + CAM)')
    ap.add_argument('--input', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--method', default=DEFAULT_METHOD, choices=METHODS)
    ap.add_argument('--thr', type=float, default=DEFAULT_THR)
    ap.add_argument('--mode', default=DEFAULT_MODE, choices=('component', 'pixel'))
    args = ap.parse_args(argv)
    run(args.input, args.out, args.method, args.thr, args.mode)


if __name__ == '__main__':
    main()
