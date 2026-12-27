"""Excess Green vs. the shipped a* index for the leaf mask; the lesion step (Lab) is identical.  python -m localization.final.exg_eval"""
import json
from pathlib import Path
import cv2
import numpy as np
from localization import lesion_segmentation as ls
L = Path(__file__).parent.parent; out = {}; leaf_mask = ls.leaf_mask


def dice(p, g): s = int(p.sum() + g.sum()); return 2 * int((p & g).sum()) / s if s else 1.0


sets = {'plantseg': [('plantseg_test', r['file']) for r in json.loads((L / 'outputs/eval_test.json').read_text(encoding='utf-8'))['rows'] if not r['excluded']]}
for r in json.loads((L / 'eval/atldsd_test/source.json').read_text()): sets.setdefault(r['label'], []).append(('atldsd_test', r['file']))
for k, fs in sets.items():
    v = {'green': [], 'exg': []}
    for d, f in fs:
        im = ls.read_rgb(L / 'eval' / d / 'images' / f); h, w = ls.preprocess(im).shape[:2]
        g = cv2.resize(cv2.imdecode(np.fromfile(str(L / 'eval' / d / 'masks' / f'{Path(f).stem}.png'), np.uint8), 0), (w, h), interpolation=0) > 0
        for i in v:
            ls.leaf_mask = lambda q, i=i: leaf_mask(q, i)
            v[i].append(dice(ls.segment(im).lesion > 0, g))
    out[k] = {i: float(np.mean(x)) for i, x in v.items()}; print(k, len(fs), {i: round(x, 3) for i, x in out[k].items()}, flush=True)
print('atldsd4', {i: round(np.mean([out[k][i] for k in out if k != 'plantseg']), 3) for i in ('green', 'exg')})
(Path(__file__).parent / 'exg_results.json').write_text(json.dumps(out, indent=1))
