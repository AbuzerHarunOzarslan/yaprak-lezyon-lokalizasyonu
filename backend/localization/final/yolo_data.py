"""YOLO11n-seg training data from the ATLDSD *development* blocks (never the test blocks).
One class (lesion). Every 5th dev block is the validation split for early stopping / threshold.
Healthy negatives: leaves that are not among the 100 healthy test images, nor within 2 file names of one.
  python -m localization.final.yolo_data <ATLDSD folder>"""
import random
import sys
from pathlib import Path
import cv2
import numpy as np
from localization.final.prepare_atldsd import SHORT, read

OUT = Path(__file__).resolve().parents[2] / '.yolo/data'


def add(split, name, im, lesion):
    ys, xs = np.where(im.max(2) > 12); b = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; im, lesion = im[b], lesion[b]
    h, w = lesion.shape; rows = []
    # 4x upscaling keeps pixel-accurate outlines for spots of a few pixels
    cs, _ = cv2.findContours(cv2.resize(lesion.astype(np.uint8), None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cs:
        if len(c) >= 3: rows.append('0 ' + ' '.join(f'{x / (4 * w):.5f} {y / (4 * h):.5f}' for x, y in c[:, 0]))
    for k in ('images', 'labels'): (OUT / k / split).mkdir(parents=True, exist_ok=True)
    cv2.imencode('.png', im)[1].tofile(str(OUT / 'images' / split / f'{name}.png'))
    (OUT / 'labels' / split / f'{name}.txt').write_text('\n'.join(rows))


def main(root):
    n = {'train': {}, 'val': {}}
    for d, s in SHORT.items():
        im, mk = ({p.stem: p for p in (root / d / k).iterdir()} for k in ('image', 'label')); names = sorted(set(im) & set(mk))
        for i, x in enumerate(names):
            if i // 10 % 2: continue                                   # test block
            m = read(mk[x]); lesion = m.any(2) & ~((m[..., 0] == 0) & (m[..., 1] == 0) & (m[..., 2] > 0))
            if not lesion.any(): continue
            sp = 'val' if i // 20 % 5 == 4 else 'train'; add(sp, f'{s}_{x}', read(im[x]), lesion); n[sp][s] = n[sp].get(s, 0) + 1
    fs = sorted((root / 'Healthy leaf/image').iterdir()); test = {f.name for f in random.Random(0).sample(fs, 100)}
    bad = {j for i, f in enumerate(fs) if f.name in test for j in range(i - 2, i + 3)}
    for k, i in enumerate(sorted(set(range(len(fs))) - bad)):
        im = read(fs[i]); sp = 'val' if k % 5 == 4 else 'train'; add(sp, f'healthy_{fs[i].stem}', im, np.zeros(im.shape[:2], bool)); n[sp]['healthy'] = n[sp].get('healthy', 0) + 1
    T = {p.name for p in (Path(__file__).parent.parent / 'eval/atldsd_test/images').iterdir()}
    assert not T & {p.name for p in OUT.rglob('*.png')}, 'test image leaked into training data'
    (OUT / 'data.yaml').write_text(f'path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\nnames: [lesion]\n', encoding='utf-8'); print(n)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
