"""Charts for the report (needs matplotlib): python localization/final/charts.py"""
import json
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
H = Path(__file__).parent; F = H / 'figures'; BLUE, GREY = '#1E3A8A', '#9CA3AF'
plt.rcParams.update({'font.family': 'Arial', 'font.size': 10})
img = lambda p: plt.imread(str(p))
# 1. Dice per set
rows = []
ps = [r for r in json.loads((H.parent / 'outputs/eval_test.json').read_text(encoding='utf-8'))['rows'] if not r['excluded']]
rows.append(('PlantSeg, tümü\n(n=124)', np.mean([r['combined_pixel']['dice'] for r in ps]), None))
s = json.loads((H / 'single_leaf_results.json').read_text(encoding='utf-8'))['summary']['test+val']['combined_pixel']; rows.append(('PlantSeg,\ntek yaprak (n=75)', s['dice'], s['ci95']))
for c, t in (('rust', 'Elma pası'), ('gray', 'Gri leke'), ('alternaria', 'Alternaria'), ('brown', 'Kahverengi leke')):
    v = json.loads((H / f'atldsd_{c}.json').read_text())['summary']['combined_pixel']; rows.append((f'{t}\n(n=60)', v['dice'], v['ci95']))
fig, ax = plt.subplots(figsize=(7.2, 3))
for i, (t, d, ci) in enumerate(rows):
    ax.bar(i, d, .6, color=BLUE if d >= .7 else GREY)
    if ci: ax.errorbar(i, d, [[d - ci[0]], [ci[1] - d]], color='#111827', capsize=3, lw=1)
    ax.text(i, (ci[1] if ci else d) + .02, f'{d:.3f}'.replace('.', ','), ha='center', weight='bold')
ax.axhline(.7, color='#B91C1C', ls='--', lw=1); ax.text(5.45, .715, 'hedef 0,70', color='#B91C1C', ha='right')
ax.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=8.5); ax.set_ylim(0, 1); ax.set_ylabel('Ortalama Dice'); ax.spines[['top', 'right']].set_visible(False)
ax.yaxis.set_major_formatter(lambda v, _: f'{v:.1f}'.replace('.', ','))
fig.tight_layout(); fig.savefig(F / 'dice.png', dpi=200)
# 2. examples
ex = [('rust_004229', 'En iyilerden: Dice 0,92'), ('rust_IMG_20190727_164305', 'Ortanca: Dice 0,80'), ('rust_004851', 'Kötü örnek: Dice 0,09'), ('rust_IMG_20190727_162823', '“Sağlıklı” denip bastırılan: Dice 0,00')]
fig, axs = plt.subplots(2, 2, figsize=(7.2, 3.9))
for a, (n, t) in zip(axs.flat, ex): a.imshow(img(F / f'ex_{n}.png')); a.set_title(t, fontsize=9); a.axis('off')
fig.tight_layout(pad=.4, h_pad=1.4); fig.savefig(F / 'examples.png', dpi=200)
# 3. method diagram
fig, ax = plt.subplots(figsize=(7.2, 2.5)); ax.set_xlim(0, 100); ax.set_ylim(0, 36); ax.axis('off')
def box(x, y, w, t, c='#EEF2FF'):
    ax.add_patch(plt.matplotlib.patches.FancyBboxPatch((x, y), w, 10, boxstyle='round,pad=0.3,rounding_size=1', fc=c, ec=BLUE, lw=1)); ax.text(x + w / 2, y + 5, t, ha='center', va='center', fontsize=7.8)
def arr(a, b): ax.annotate('', b, a, arrowprops=dict(arrowstyle='->', color=BLUE, lw=1.2))
box(1, 13, 12, 'Yaprak\nfotoğrafı', '#DBEAFE'); box(18, 24, 14, 'Medyan 5×5\nRGB → L*a*b*'); box(37, 24, 15, 'Yaprak maskesi\nOtsu + morfoloji'); box(57, 24, 15, 'Lezyon maskesi\na*, b* + Otsu')
box(18, 2, 14, 'ResNet18\n(128×128)'); box(37, 2, 15, 'Hastalık adı\n(38 sınıf)'); box(57, 2, 15, 'CAM (4×4 →\ngörüntü boyutu)'); box(80, 13, 18, 'Kesişim, CAM > 0,4\nkontur, kutu,\netkilenen alan %', '#DBEAFE')
arr((13.5, 20), (17.5, 27)); arr((13.5, 16), (17.5, 9))
for y in (29, 7): arr((32.5, y), (36.5, y)); arr((52.5, y), (56.5, y))
arr((72.5, 28), (79.5, 20)); arr((72.5, 8), (79.5, 16))
fig.savefig(F / 'method.png', dpi=200, bbox_inches='tight')
