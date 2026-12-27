"""Hybrid vs YOLO11n-seg figures (system Python). Example images are not hand-picked: for each disease,
the test image whose average of the two Dice scores is the median.   python localization/final/yolo_figs.py"""
import json
import sys
from pathlib import Path
import cv2
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from localization import lesion_segmentation as ls
from localization.cam import load_model, predict_with_cam, suppress_lesions
from localization.combine import combine
torch.set_num_threads(2)
H = Path(__file__).parent; L = H.parent; F = H / 'figures'; J = json.loads((H / 'yolo_results.json').read_text()); S = J['sets']
NAME = {'rust': 'Elma pası', 'gray': 'Gri leke', 'alternaria': 'Alternaria', 'brown': 'Kahverengi leke'}; BLUE, ORANGE = '#1E3A8A', '#D97706'
hyb = {k: json.loads((H / f'atldsd_{k}.json').read_text()) for k in NAME}; f3 = lambda x: f'{x:.3f}'.replace('.', ',')
plt.rcParams.update({'font.family': 'Arial', 'font.size': 10})
fig, ax = plt.subplots(figsize=(7.2, 3.1))
for j, (lab, col, get) in enumerate((('Önerilen hibrit (maske etiketi kullanmaz)', BLUE, lambda k: hyb[k]['summary']['combined_pixel']), ('YOLO11n-seg (maskelerle eğitilmiş)', ORANGE, lambda k: S[k]))):
    for i, k in enumerate(NAME):
        v = get(k); x = i + (j - .5) * .38; ax.bar(x, v['dice'], .34, color=col, label=lab if i == 0 else None)
        ax.errorbar(x, v['dice'], [[v['dice'] - v['ci95'][0]], [v['ci95'][1] - v['dice']]], color='#111827', capsize=3, lw=1); ax.text(x, v['ci95'][1] + .02, f3(v['dice']), ha='center', fontsize=9, weight='bold')
ax.axhline(.7, color='#B91C1C', ls='--', lw=1); ax.text(3.55, .71, 'hedef 0,70', color='#B91C1C', ha='right', fontsize=8.5)
ax.set_xticks(range(4), list(NAME.values())); ax.set_ylim(0, 1.05); ax.set_ylabel('Ortalama Dice'); ax.spines[['top', 'right']].set_visible(False); ax.yaxis.set_major_formatter(lambda v, _: f'{v:.1f}'.replace('.', ','))
ax.legend(frameon=False, fontsize=8.5, loc='lower center', bbox_to_anchor=(.5, 1), ncol=2); fig.tight_layout(); fig.savefig(F / 'compare.png', dpi=200)

rt = load_model(); model = YOLO(str(L.parent / '.yolo/runs/yolo11n/weights/best.pt')); E = L / 'eval/atldsd_test'
def draw(im, m, c, s=360):
    k = s / max(im.shape[:2]); big = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC); cs, _ = cv2.findContours(cv2.resize(m.astype(np.uint8), big.shape[1::-1], interpolation=0), 0, 1)
    cv2.drawContours(big, cs, -1, c, 2); o = np.full((s, s, 3), 255, np.uint8); y, x = (s - big.shape[0]) // 2, (s - big.shape[1]) // 2; o[y:y + big.shape[0], x:x + big.shape[1]] = big; return o
fig, axs = plt.subplots(3, 4, figsize=(7.2, 5.7))
for i, k in enumerate(NAME):
    a = {r['file']: r['combined_pixel']['dice'] for r in hyb[k]['rows']}; b = {r['file']: r['dice'] for r in S[k]['rows']}; assert set(a) == set(b)
    f = sorted(a, key=lambda q: (a[q] + b[q], q))[len(a) // 2]
    s = ls.segment(ls.read_rgb(E / 'images' / f)); h, w = s.image.shape[:2]; p = predict_with_cam(rt, s.image, (w, h)); hm = combine(s.lesion, s.leaf, p['cam'], suppress_lesions(p)).lesion > 0
    raw = ls.read_rgb(E / 'images' / f); g = cv2.resize(cv2.imdecode(np.fromfile(str(E / 'masks' / f'{Path(f).stem}.png'), np.uint8), 0), raw.shape[1::-1], interpolation=0) > 0
    r = model.predict(raw[..., ::-1], imgsz=640, conf=J['threshold'], device=0, retina_masks=True, verbose=False)[0]; ym = np.zeros(raw.shape[:2], bool) if r.masks is None else (r.masks.data.cpu().numpy() > .5).any(0)
    dc = lambda q: 2 * (q & g).sum() / max(1, q.sum() + g.sum()); print(k, f, 'stored', round(a[f], 3), round(b[f], 3), 'redrawn yolo', round(float(dc(ym)), 3))
    for ax, m, c, t in zip(axs[:, i], (g, cv2.resize(hm.astype(np.uint8), raw.shape[1::-1], interpolation=0) > 0, ym), ((220, 0, 0), (0, 90, 255), (240, 120, 0)), (NAME[k], f'Hibrit: {f3(a[f])}', f'YOLO11n: {f3(b[f])}')):
        ax.imshow(draw(raw, m, c)); ax.set_title(t, fontsize=9); ax.set_xticks([]); ax.set_yticks([]); ax.spines[:].set_visible(False)
for ax, t in zip(axs[:, 0], ('Uzman maskesi', 'Önerilen hibrit', 'YOLO11n-seg')): ax.set_ylabel(t, fontsize=9)
fig.tight_layout(pad=.4); fig.savefig(F / 'yolo_examples.png', dpi=200)
