"""H3 final measurement: shipped method, unchanged parameters, held-out atldsd_test.
  python -m localization.final.eval_atldsd dice <class>    # 60 images of one disease
  python -m localization.final.eval_atldsd healthy <ATLDSD folder>   # false alarms, 100 healthy leaves
"""
import json
import random
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
from localization import eval_dice as e, lesion_segmentation as ls
from localization.cam import load_model, predict_with_cam, suppress_lesions
from localization.combine import combine
from localization.final.single_leaf_eval import bootstrap

HERE = Path(__file__).parent
torch.set_num_threads(2)


def dice(cls):
    full = e.dataset
    e.dataset = lambda f: (x for x in full(f) if x[3] == cls)
    rows = e.evaluate(e.Cache(HERE.parent / 'eval/atldsd_test', load_model()), 0.4)
    s = e.summarize(rows)
    for m in e.METHODS:
        d = [r[m]['dice'] for r in rows]
        s[m] |= {'ci95': bootstrap(d), 'median': float(np.median(d)), 'ge_070': sum(x >= .7 for x in d)}
        print(cls, m, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s[m].items() if k != 'ms'})
    (HERE / f'atldsd_{cls}.json').write_text(json.dumps({'summary': s, 'rows': rows}, indent=1), encoding='utf-8')


def healthy(root):
    rt, out = load_model(), []
    files = sorted((Path(root) / 'Healthy leaf/image').iterdir())
    for f in random.Random(0).sample(files, 100):
        im = ls.read_rgb(f); ys, xs = np.where(im.max(2) > 12)
        s = ls.segment(im[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
        h, w = s.image.shape[:2]; p = predict_with_cam(rt, s.image, (w, h)); off = suppress_lesions(p)
        c = combine(s.lesion, s.leaf, p['cam'], off)
        out.append({'file': f.name, 'label': p['label'], 'p': p['probability'], 'confident_healthy': bool(off), 'severity': c.severity, 'alarm': bool(c.lesion.any())})
    a = [r['alarm'] for r in out]; sv = [r['severity'] for r in out if r['alarm']]
    print('healthy', len(out), 'alarms', sum(a), 'confident', sum(r['confident_healthy'] for r in out), 'alarm>2%', sum(x > 2 for x in sv), 'median sev', np.median(sv) if sv else None)
    (HERE / 'atldsd_healthy.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    {'dice': dice, 'healthy': healthy}[sys.argv[1]](sys.argv[2])
