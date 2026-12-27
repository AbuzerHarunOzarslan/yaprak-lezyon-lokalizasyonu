"""Convert LabelMe JSON annotations to binary masks for eval_dice.py.

Labels:
  'leaf' / 'yaprak'          -> leaf_masks/<stem>.png   (optional; enables severity error)
  anything else (e.g. 'lezyon', 'lesion', disease names) -> masks/<stem>.png
Shapes supported: polygon, rectangle, circle, line/linestrip (drawn 3 px), point (ignored).
'mask' shapes (LabelMe >= 5.3, base64 PNG inside the box) are supported too.

Usage (from backend/):
  python -m localization.labelme_to_mask --input localization/eval/manual/json --out localization/eval/manual
"""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np

LEAF_LABELS = {'leaf', 'yaprak'}


def shapes_to_masks(data: dict) -> tuple[np.ndarray, np.ndarray]:
    h, w = int(data['imageHeight']), int(data['imageWidth'])
    lesion = np.zeros((h, w), np.uint8)
    leaf = np.zeros((h, w), np.uint8)
    for s in data.get('shapes', []):
        target = leaf if s.get('label', '').strip().lower() in LEAF_LABELS else lesion
        pts = np.asarray(s.get('points', []), np.float64)
        kind = s.get('shape_type') or 'polygon'
        if kind == 'polygon' and len(pts) >= 3:
            cv2.fillPoly(target, [np.round(pts).astype(np.int32)], 255)
        elif kind == 'rectangle' and len(pts) == 2:
            (x0, y0), (x1, y1) = np.round(pts).astype(int)
            cv2.rectangle(target, (min(x0, x1), min(y0, y1)), (max(x0, x1), max(y0, y1)), 255, -1)
        elif kind == 'circle' and len(pts) == 2:
            c = np.round(pts[0]).astype(int)
            cv2.circle(target, tuple(int(v) for v in c), int(round(np.linalg.norm(pts[1] - pts[0]))), 255, -1)
        elif kind in ('line', 'linestrip') and len(pts) >= 2:
            cv2.polylines(target, [np.round(pts).astype(np.int32)], False, 255, 3)
        elif kind == 'mask' and s.get('mask') and len(pts) == 2:
            m = cv2.imdecode(np.frombuffer(base64.b64decode(s['mask']), np.uint8), cv2.IMREAD_GRAYSCALE)
            (x0, y0) = np.round(pts[0]).astype(int)
            hh, ww = min(m.shape[0], h - y0), min(m.shape[1], w - x0)
            target[y0:y0 + hh, x0:x0 + ww][m[:hh, :ww] > 0] = 255
    # Lesions are part of the leaf by definition.
    if leaf.any():
        leaf |= lesion
    return lesion, leaf


def main(argv=None):
    ap = argparse.ArgumentParser(description='LabelMe JSON -> binary masks')
    ap.add_argument('--input', type=Path, required=True, help='folder with LabelMe .json files')
    ap.add_argument('--out', type=Path, required=True, help='dataset folder (masks/, leaf_masks/, images/)')
    ap.add_argument('--copy-images', action='store_true', help='also copy/extract the images into out/images')
    args = ap.parse_args(argv)
    for sub in ('masks', 'leaf_masks', 'images'):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    n = 0
    for js in sorted(args.input.glob('*.json')):
        data = json.loads(js.read_text(encoding='utf-8'))
        lesion, leaf = shapes_to_masks(data)
        cv2.imwrite(str(args.out / 'masks' / f'{js.stem}.png'), lesion)
        if leaf.any():
            cv2.imwrite(str(args.out / 'leaf_masks' / f'{js.stem}.png'), leaf)
        if args.copy_images:
            if data.get('imageData'):
                img = cv2.imdecode(np.frombuffer(base64.b64decode(data['imageData']), np.uint8), cv2.IMREAD_COLOR)
            else:
                img = cv2.imdecode(np.fromfile(str(js.parent / data['imagePath']), np.uint8), cv2.IMREAD_COLOR)
            cv2.imwrite(str(args.out / 'images' / f'{js.stem}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        n += 1
    print(f'{n} annotation(s) converted -> {args.out}')


if __name__ == '__main__':
    main()
