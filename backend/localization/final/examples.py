"""Example tiles for the report: expert outline vs. app output. Run from backend/: python -m localization.final.examples"""
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from localization import lesion_segmentation as ls
from localization.cam import load_model, predict_with_cam, suppress_lesions
from localization.combine import combine
torch.set_num_threads(2)
H = Path(__file__).parent; L = H.parent; S = 420
rt = load_model()


def draw(im, m, c):
    k = S / max(im.shape[:2]); big = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    mm = cv2.resize(m.astype(np.uint8), big.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(big, cs, -1, c, 2)
    out = np.full((S, S, 3), 255, np.uint8); y, x = (S - big.shape[0]) // 2, (S - big.shape[1]) // 2
    out[y:y + big.shape[0], x:x + big.shape[1]] = big
    return out


def run(path, crop=False):
    im = ls.read_rgb(path)
    if crop:
        ys, xs = np.where(im.max(2) > 12); im = im[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    s = ls.segment(im); h, w = s.image.shape[:2]; p = predict_with_cam(rt, s.image, (w, h))
    return s, combine(s.lesion, s.leaf, p['cam'], suppress_lesions(p)), p


def save(n, a): cv2.imencode('.png', a[..., ::-1])[1].tofile(str(H / 'figures' / n))


E = L / 'eval/atldsd_test'; cap = {}
for n in ('rust_004229', 'rust_IMG_20190727_164305', 'rust_004851', 'rust_IMG_20190727_162823'):
    s, c, p = run(E / f'images/{n}.png'); g = cv2.imdecode(np.fromfile(str(E / f'masks/{n}.png'), np.uint8), 0)
    g = cv2.resize(g, s.image.shape[1::-1], interpolation=0) > 0
    save(f'ex_{n}.png', np.hstack([draw(s.image, g, (255, 0, 0)), draw(s.image, c.lesion, (0, 90, 255))]))
al = json.loads((H / 'atldsd_healthy.json').read_text()); al = sorted([r for r in al if r['alarm']], key=lambda r: r['severity'])
hl = L / 'eval/atldsd_raw/x/ATLDSD/Healthy leaf/image'
paths = [(hl / al[len(al) // 2]['file'], True, f"%{al[len(al) // 2]['severity']:.1f}")] + [(L / 'week02/healthy' / f, False, '') for f in ('pd_apple_healthy1.jpg', 'pd_tomato_healthy6.jpg', 'pd_tomato_healthy1.jpg')]
tiles = []
for f, cr, _ in paths:
    s, c, p = run(f, cr); tiles.append(draw(s.image, c.lesion, (0, 90, 255))); print(f.name, round(c.severity, 1), p['label'])
save('alarms.png', np.hstack(tiles))
