"""YOLO11n-seg on exactly the same held-out images, resolution and Dice as the hybrid method.
Confidence threshold is chosen on the YOLO validation split only.
  python localization/final/yolo_eval.py"""
import json
import random
import sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ultralytics import YOLO, settings
from localization import lesion_segmentation as ls
settings.update({'sync': False})
H = Path(__file__).parent; L = H.parent; R = L.parent / '.yolo'
model = YOLO(str(R / 'runs/yolo11n/weights/best.pt'))
MIN = 0.05


def predict(im):
    r = model.predict(im[..., ::-1], imgsz=640, conf=MIN, device=0, retina_masks=True, verbose=False)[0]
    if r.masks is None: return np.zeros((0, *im.shape[:2]), bool), np.zeros(0), r.speed
    return r.masks.data.cpu().numpy() > .5, r.boxes.conf.cpu().numpy(), r.speed


def union(ms, cf, t): return ms[cf >= t].any(0) if (cf >= t).any() else np.zeros(ms.shape[1:], bool)
def dice(p, g): s = int(p.sum() + g.sum()); return 2 * int((p & g).sum()) / s if s else 1.0
def iou(p, g): u = int((p | g).sum()); return int((p & g).sum()) / u if u else 1.0
def mask(p, sz): return cv2.resize(cv2.imdecode(np.fromfile(str(p), np.uint8), 0), sz, interpolation=0) > 0
def small(im): h, w = im.shape[:2]; s = min(1, 512 / max(h, w)); return cv2.resize(im, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else im
def boot(v): r = np.random.default_rng(0); v = np.asarray(v); return [round(float(x), 3) for x in np.percentile(v[r.integers(0, len(v), (5000, len(v)))].mean(1), [2.5, 97.5])]


# threshold on the validation split
val = []
for f in sorted((R / 'data/images/val').iterdir()):
    im = ls.read_rgb(f); h, w = im.shape[:2]; g = np.zeros((h * 4, w * 4), np.uint8)
    for ln in (R / 'data/labels/val' / f'{f.stem}.txt').read_text().splitlines():
        p = np.array(ln.split()[1:], float).reshape(-1, 2) * [w * 4, h * 4]; cv2.fillPoly(g, [np.round(p).astype(np.int32)], 1)
    val.append((*predict(im)[:2], cv2.resize(g, (w, h), interpolation=0) > 0))
grid = {t: float(np.mean([dice(union(m, c, t), g) for m, c, g in val])) for t in (.05, .1, .15, .2, .25, .3, .4, .5)}
thr = max(grid, key=grid.get); print('val dice by conf', {k: round(v, 3) for k, v in grid.items()}, '->', thr)
out = {'threshold': thr, 'val_grid': grid, 'sets': {}, 'ms': []}; sets = {}
for r in json.loads((L / 'eval/atldsd_test/source.json').read_text()): sets.setdefault(r['label'], []).append(('atldsd_test', r['file']))
sets['plantseg'] = [('plantseg_test', r['file']) for r in json.loads((L / 'outputs/eval_test.json').read_text(encoding='utf-8'))['rows'] if not r['excluded']]
for k, fs in sets.items():
    rows = []
    for d, f in fs:
        im = small(ls.read_rgb(L / 'eval' / d / 'images' / f)); m, c, sp = predict(im); p = union(m, c, thr); g = mask(L / 'eval' / d / 'masks' / f'{Path(f).stem}.png', im.shape[1::-1])
        rows.append({'file': f, 'dice': dice(p, g), 'iou': iou(p, g)}); out['ms'].append(sum(sp.values()))
    d = [r['dice'] for r in rows]; out['sets'][k] = {'n': len(d), 'dice': float(np.mean(d)), 'iou': float(np.mean([r['iou'] for r in rows])), 'ci95': boot(d), 'ge_070': sum(x >= .7 for x in d), 'rows': rows}
    print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in out['sets'][k].items() if a != 'rows'})
a = [r for k in ('rust', 'gray', 'alternaria', 'brown') for r in out['sets'][k]['rows']]; print('atldsd all', round(np.mean([r['dice'] for r in a]), 3), round(np.mean([r['iou'] for r in a]), 3))
hf = sorted((L / 'eval/atldsd_raw/x/ATLDSD/Healthy leaf/image').iterdir()); al = 0
for f in random.Random(0).sample(hf, 100):
    im = ls.read_rgb(f); y, x = np.where(im.max(2) > 12); m, c, _ = predict(im[y.min():y.max() + 1, x.min():x.max() + 1]); al += bool(union(m, c, thr).any())
wk = L / 'week02/healthy'; w2 = sum(bool(union(*predict(small(ls.read_rgb(f)))[:2], thr).any()) for f in ls.image_files(wk))
out['healthy_atldsd_alarms'] = al; out['healthy_46_alarms'] = w2; out['ms_mean_gpu'] = float(np.mean(out.pop('ms')))
print('healthy alarms', al, '/100;', w2, '/', len(ls.image_files(wk)), 'gpu ms', round(out['ms_mean_gpu'], 1)); (H / 'yolo_results.json').write_text(json.dumps(out, indent=1))
