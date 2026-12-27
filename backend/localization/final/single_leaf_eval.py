"""H3: evaluation on the single-leaf subset of the expert-masked PlantSeg images.

Images were picked by eye from unlabelled contact sheets (one leaf dominates the frame),
before any per-image score was looked at. `split` keeps the original PlantSeg-subset split:
parameters were tuned on val, so only `test` is a clean hold-out.
Run from backend/:  python -m localization.final.single_leaf_eval
"""
import json
from pathlib import Path
import numpy as np
from localization.cam import load_model
from localization.eval_dice import Cache, METHODS, evaluate, summarize

HERE = Path(__file__).parent


def bootstrap(v, n=5000):
    r = np.random.default_rng(0); v = np.asarray(v)
    return [round(float(x), 3) for x in np.percentile(v[r.integers(0, len(v), (n, len(v)))].mean(1), [2.5, 97.5])]


def main():
    sel = json.loads((HERE / 'single_leaf.json').read_text(encoding='utf-8'))
    rt, rows = load_model(), []
    for split in ('test', 'val'):
        for r in evaluate(Cache(HERE.parent / f'eval/plantseg_{split}', rt), 0.4):
            if r['file'] in sel[split]:
                rows.append({'split': split, **r})
    out = {}
    for name, rs in (('test', [r for r in rows if r['split'] == 'test']), ('test+val', rows)):
        out[name] = summarize(rs)
        for m in METHODS:
            d = [r[m]['dice'] for r in rs]
            out[name][m] |= {'median': float(np.median(d)), 'ci95': bootstrap(d), 'ge_070': sum(x >= .7 for x in d)}
            v = out[name][m]
            print(f"{name:9s} {m:19s} n={v['n']} dice={v['dice']:.3f} {v['ci95']} med={v['median']:.3f} iou={v['iou']:.3f} >=0.70:{v['ge_070']}")
    (HERE / 'single_leaf_results.json').write_text(json.dumps({'summary': out, 'rows': rows}, indent=1, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
