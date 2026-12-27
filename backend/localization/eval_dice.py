"""Evaluate lesion localization against ground-truth masks: IoU, Dice, pixel accuracy, time.

Dataset folder layout:
  images/<stem>.jpg|png          input photos
  masks/<stem>.png               lesion ground truth (non-zero = lesion)
  leaf_masks/<stem>.png          optional leaf ground truth -> severity error (percentage points)
  exclude.json                   optional {"files": {"<file>": "reason"}} -> reported as "leaf-only" subset
  source.json                    optional, per-file class labels (PlantSeg subset)

Methods compared (all at the preprocessing resolution, longest side <= 512):
  classic_lab / classic_hsv / classic_kmeans : classical lesion mask only
  cam_only                                   : (CAM > thr) ∩ leaf mask
  combined_component / combined_pixel        : classic_lab gated by CAM (see combine.py)
Combined methods and cam_only report no lesion when the classifier is confidently healthy.

Usage (from backend/):
  python -m localization.eval_dice --data localization/eval/plantseg_test --out localization/outputs/eval_test.json
  python -m localization.eval_dice --data localization/eval/plantseg_val --tune      # parameter grid on val
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from . import lesion_segmentation as ls
from .cam import load_model, predict_with_cam, suppress_lesions
from .combine import DEFAULT_THR, combine

METHODS = ('classic_lab', 'classic_hsv', 'classic_kmeans', 'cam_only', 'combined_component', 'combined_pixel')


def metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    tp = int((pred & gt).sum()); fp = int((pred & ~gt).sum()); fn = int((~pred & gt).sum())
    tn = int(gt.size - tp - fp - fn)
    if tp + fp + fn == 0:          # both empty
        return {'iou': 1.0, 'dice': 1.0, 'acc': 1.0, 'tp': tp, 'fp': fp, 'fn': fn}
    return {'iou': tp / (tp + fp + fn), 'dice': 2 * tp / (2 * tp + fp + fn), 'acc': (tp + tn) / gt.size,
            'tp': tp, 'fp': fp, 'fn': fn}


def load_mask(path: Path, size: tuple[int, int]) -> np.ndarray:
    m = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(m, size, interpolation=cv2.INTER_NEAREST) > 0


def dataset(folder: Path):
    excluded = {}
    if (folder / 'exclude.json').exists():
        excluded = json.loads((folder / 'exclude.json').read_text(encoding='utf-8'))['files']
    labels = {}
    if (folder / 'source.json').exists():
        src = json.loads((folder / 'source.json').read_text(encoding='utf-8'))
        for r in (src['items'] if isinstance(src, dict) else src):
            labels[r['file']] = r.get('plantseg_class') or r.get('label')
    for img_path in ls.image_files(folder / 'images'):
        mask = folder / 'masks' / f'{img_path.stem}.png'
        if not mask.exists():
            continue
        leaf = folder / 'leaf_masks' / f'{img_path.stem}.png'
        yield img_path, mask, (leaf if leaf.exists() else None), labels.get(img_path.name, ''), img_path.name in excluded


class Cache:
    """Per-image expensive results, so a parameter grid does not rerun the model."""

    def __init__(self, folder: Path, runtime):
        self.items = []
        for img_path, mask_path, leaf_path, cls, excl in dataset(folder):
            img = ls.read_rgb(img_path)
            proc = ls.preprocess(img)
            h, w = proc.shape[:2]
            t0 = time.perf_counter()
            leaf = ls.leaf_mask(proc)
            leaf_ms = (time.perf_counter() - t0) * 1000
            pred = predict_with_cam(runtime, proc, (w, h))
            self.items.append({'name': img_path.name, 'cls': cls, 'excluded': excl, 'img': proc, 'leaf': leaf,
                               'leaf_ms': leaf_ms, 'pred': pred, 'gt': load_mask(mask_path, (w, h)),
                               'gt_leaf': load_mask(leaf_path, (w, h)) if leaf_path else None})


def lesion_mask(item, method: str) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    raw = ls.LESION_FUNCS[method](item['img'], item['leaf'])
    m = ls.clean_mask(raw, ref_area=int(item['leaf'].sum()) or None) & item['leaf']
    return m, item['leaf_ms'] + (time.perf_counter() - t0) * 1000


def predict_all(item, thr: float) -> dict[str, tuple[np.ndarray, float]]:
    out = {}
    for m in ls.METHODS:
        out[f'classic_{m}'] = lesion_mask(item, m)
    p = item['pred']
    lab, lab_ms = out['classic_lab']
    off = suppress_lesions(p)
    cam_mask = np.zeros_like(lab) if off else (p['cam'] > thr) & item['leaf']
    out['cam_only'] = (cam_mask, item['leaf_ms'] + p['ms'])
    for mode in ('component', 'pixel'):
        t0 = time.perf_counter()
        c = combine(lab, item['leaf'], p['cam'], off, thr, mode)
        out[f'combined_{mode}'] = (c.lesion, lab_ms + p['ms'] + (time.perf_counter() - t0) * 1000)
    return out


def summarize(rows: list[dict], methods=METHODS) -> dict:
    res = {}
    for m in methods:
        r = [x[m] for x in rows]
        tp = sum(x['tp'] for x in r); fp = sum(x['fp'] for x in r); fn = sum(x['fn'] for x in r)
        res[m] = {'n': len(r), 'dice': float(np.mean([x['dice'] for x in r])) if r else 0.0,
                  'iou': float(np.mean([x['iou'] for x in r])) if r else 0.0,
                  'acc': float(np.mean([x['acc'] for x in r])) if r else 0.0,
                  'dice_pooled': 2 * tp / max(2 * tp + fp + fn, 1),
                  'ms': float(np.mean([x['ms'] for x in r])) if r else 0.0}
        sev = [x['severity_err'] for x in r if x.get('severity_err') is not None]
        if sev:
            res[m]['severity_mae'] = float(np.mean(sev))
    return res


def evaluate(cache: Cache, thr: float) -> list[dict]:
    rows = []
    for item in cache.items:
        row = {'file': item['name'], 'class': item['cls'], 'excluded': item['excluded'],
               'predicted': item['pred']['label'], 'pred_healthy': item['pred']['healthy'],
               'probability': round(item['pred']['probability'], 3), 'gt_fraction': float(item['gt'].mean())}
        for m, (mask, ms) in predict_all(item, thr).items():
            r = metrics(mask, item['gt'])
            r['ms'] = ms
            if item['gt_leaf'] is not None:
                r['severity_err'] = abs(ls.severity(mask, item['gt_leaf']) - ls.severity(item['gt'], item['gt_leaf']))
            row[m] = r
        rows.append(row)
    return rows


def table(res: dict, title: str) -> str:
    has_sev = any('severity_mae' in v for v in res.values())
    head = '| Yöntem | n | Dice (ort.) | IoU (ort.) | Piksel doğr. | Dice (havuz) | Süre (ms) |' + (' Şiddet MAE (puan) |' if has_sev else '')
    lines = [f'**{title}**', '', head, '|' + '---|' * (head.count('|') - 1)]
    for m, v in res.items():
        line = f"| {m} | {v['n']} | {v['dice']:.3f} | {v['iou']:.3f} | {v['acc']:.3f} | {v['dice_pooled']:.3f} | {v['ms']:.1f} |"
        if has_sev:
            line += f" {v.get('severity_mae', float('nan')):.1f} |"
        lines.append(line)
    return '\n'.join(lines)


def per_class(rows: list[dict], methods=('classic_lab', 'cam_only', 'combined_component')) -> str:
    groups = defaultdict(list)
    for r in rows:
        groups[r['class']].append(r)
    head = '| Sınıf | n | ' + ' | '.join(f'Dice {m}' for m in methods) + ' |'
    lines = [head, '|' + '---|' * (len(methods) + 2)]
    for c, rs in sorted(groups.items()):
        lines.append(f'| {c} | {len(rs)} | ' + ' | '.join(f"{np.mean([r[m]['dice'] for r in rs]):.2f}" for m in methods) + ' |')
    return '\n'.join(lines)


def tune(cache: Cache) -> dict:
    """Small grid on the val split: lesion colour floor, b* weight, CAM threshold."""
    best, grid = None, []
    defaults = (ls.MIN_A_SHIFT, ls.B_WEIGHT)
    try:
        for shift, bw in itertools.product((8.0, 12.0, 16.0), (0.25, 0.5)):
            ls.MIN_A_SHIFT, ls.B_WEIGHT = shift, bw
            for thr in (0.2, 0.3, 0.4, 0.5):
                res = summarize(evaluate(cache, thr), ('classic_lab', 'cam_only', 'combined_component', 'combined_pixel'))
                grid.append({'min_a_shift': shift, 'b_weight': bw, 'cam_thr': thr,
                             **{m: round(v['dice'], 4) for m, v in res.items()}})
                print(grid[-1], flush=True)
                if best is None or res['combined_component']['dice'] > best['combined_component']:
                    best = grid[-1]
    finally:
        ls.MIN_A_SHIFT, ls.B_WEIGHT = defaults
    return {'best_by_combined_component': best, 'grid': grid}


def main(argv=None):
    ap = argparse.ArgumentParser(description='Lesion localization evaluation (IoU / Dice / accuracy / time)')
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--out', type=Path, help='per-image JSON output')
    ap.add_argument('--thr', type=float, default=DEFAULT_THR)
    ap.add_argument('--tune', action='store_true')
    args = ap.parse_args(argv)
    cache = Cache(args.data, load_model())
    print(f'{len(cache.items)} images', flush=True)
    if args.tune:
        result = tune(cache)
        print('BEST', result['best_by_combined_component'])
        if args.out:
            args.out.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        return
    rows = evaluate(cache, args.thr)
    all_res, leaf_res = summarize(rows), summarize([r for r in rows if not r['excluded']])
    print(table(all_res, f'Tüm görseller ({args.data.name})'))
    print()
    print(table(leaf_res, f'Yalnız yaprak görselleri ({args.data.name})'))
    print()
    print(per_class([r for r in rows if not r['excluded']]))
    healthy = sum(r['pred_healthy'] for r in rows)
    print(f'\nSınıflandırıcı "sağlıklı" dedi: {healthy}/{len(rows)} hastalıklı görsel')
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({'thr': args.thr, 'min_a_shift': ls.MIN_A_SHIFT, 'b_weight': ls.B_WEIGHT,
                                        'all': all_res, 'leaf_only': leaf_res, 'rows': rows},
                                       indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
