"""ATLDSD (Feng & Chao 2022, DOI 10.11922/sciencedb.01627, CC BY-NC-SA 4.0) -> eval folders.

Mask colours: black = background, dark red = healthy leaf, any other colour = lesion.
Letterbox bars are cropped. Sorted names are cut into blocks of 10 that alternate dev/test
(neighbouring numbers can be the same leaf); 60 images per disease and split, fixed seed.
Images whose mask has no lesion pixel are skipped and counted. Run from backend/:
  python -m localization.final.prepare_atldsd <extracted ATLDSD folder>
"""
import json
import random
import sys
from pathlib import Path
import cv2
import numpy as np

EVAL = Path(__file__).parent.parent / 'eval'
SHORT = {'Alternaria leaf spot': 'alternaria', 'Brown spot': 'brown', 'Gray spot': 'gray', 'Rust': 'rust'}
N = 60


def read(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def write(p, a):
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode('.png', a)[1].tofile(str(p))


def main(root: Path):
    rng, stats = random.Random(0), {}
    meta = {'dev': [], 'test': []}
    for d in sorted(x for x in root.iterdir() if x.is_dir()):
        short = SHORT.get(d.name)
        if not short:
            print('skipped folder', d.name); continue
        imgs, masks = ({p.stem: p for p in (d / k).iterdir()} for k in ('image', 'label'))
        names = sorted(set(imgs) & set(masks))
        groups = {'dev': [n for i, n in enumerate(names) if i // 10 % 2 == 0], 'test': [n for i, n in enumerate(names) if i // 10 % 2]}
        stats[short] = {'pairs': len(names), 'no_lesion_mask': 0}
        for split, g in groups.items():
            rng.shuffle(g); kept = 0
            for n in g:
                if kept == N:
                    break
                m, im = read(masks[n]), read(imgs[n])
                leaf = m.any(2)
                lesion = leaf & ~((m[..., 0] == 0) & (m[..., 1] == 0) & (m[..., 2] > 0))
                if not lesion.any():
                    stats[short]['no_lesion_mask'] += 1; continue
                ys, xs = np.where(im.max(2) > 12)
                box = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
                name, out = f'{short}_{n}', EVAL / f'atldsd_{split}'
                write(out / 'images' / f'{name}.png', im[box])
                write(out / 'masks' / f'{name}.png', lesion[box].astype(np.uint8) * 255)
                write(out / 'leaf_masks' / f'{name}.png', leaf[box].astype(np.uint8) * 255)
                meta[split].append({'file': f'{name}.png', 'label': short}); kept += 1
            stats[short][split] = kept
    for split, items in meta.items():
        (EVAL / f'atldsd_{split}/source.json').write_text(json.dumps(items, indent=1), encoding='utf-8')
    print(json.dumps(stats))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
