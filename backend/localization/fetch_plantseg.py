"""Fetch an expert-annotated evaluation subset from PlantSeg (Wei et al., Scientific Data 2025,
https://doi.org/10.5281/zenodo.17719108, CC BY-NC 4.0) without downloading the 1 GB ZIP:
only the needed members are read with HTTP Range requests.

Only diseases that are also classes of our PlantVillage model are taken.
  val  split -> eval/plantseg_val   (parameter tuning)
  test split -> eval/plantseg_test  (final numbers; never used for tuning)
Each folder: images/<name>.jpg, masks/<name>.png (0 = background, 255 = lesion), source.json

Usage (from backend/):  python -m localization.fetch_plantseg [--per-class-test 8 --per-class-val 4]
"""
import argparse
import json
import re
import zipfile
from pathlib import Path

import cv2
import numpy as np

from .remote_zip import HttpRangeFile

URL = 'https://zenodo.org/api/records/17719108/files/plantseg.zip/content'
SIZE = 1057281724
HERE = Path(__file__).resolve().parent
MAX_SIDE = 1024

# PlantSeg class prefix -> PlantVillage label of our model
CLASS_MAP = {
    'apple_scab': 'Apple___Apple_scab', 'apple_black_rot': 'Apple___Black_rot', 'apple_rust': 'Apple___Cedar_apple_rust',
    'bell_pepper_bacterial_spot': 'Pepper,_bell___Bacterial_spot',
    'cherry_powdery_mildew': 'Cherry_(including_sour)___Powdery_mildew',
    'corn_gray_leaf_spot': 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
    'corn_northern_leaf_blight': 'Corn_(maize)___Northern_Leaf_Blight', 'corn_rust': 'Corn_(maize)___Common_rust_',
    'grape_black_rot': 'Grape___Black_rot',
    'potato_early_blight': 'Potato___Early_blight', 'potato_late_blight': 'Potato___Late_blight',
    'squash_powdery_mildew': 'Squash___Powdery_mildew', 'strawberry_leaf_scorch': 'Strawberry___Leaf_scorch',
    'tomato_bacterial_leaf_spot': 'Tomato___Bacterial_spot', 'tomato_early_blight': 'Tomato___Early_blight',
    'tomato_late_blight': 'Tomato___Late_blight', 'tomato_leaf_mold': 'Tomato___Leaf_Mold',
    'tomato_mosaic_virus': 'Tomato___Tomato_mosaic_virus', 'tomato_septoria_leaf_spot': 'Tomato___Septoria_leaf_spot',
    'tomato_yellow_leaf_curl_virus': 'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
}
_PREFIX = re.compile(r'^(.*?)_(?:google|bing|baidu)?_?\d+$', re.I)


def class_of(stem: str):
    m = _PREFIX.match(stem)
    return m.group(1) if m and m.group(1) in CLASS_MAP else None


def resize_pair(img, mask):
    h, w = img.shape[:2]
    s = MAX_SIDE / max(h, w)
    if s < 1:
        size = (round(w * s), round(h * s))
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    return img, mask


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--per-class-test', type=int, default=8)
    ap.add_argument('--per-class-val', type=int, default=4)
    args = ap.parse_args(argv)
    z = zipfile.ZipFile(HttpRangeFile(URL, SIZE, block=256 * 1024))
    names = set(z.namelist())
    for split, per_class, folder in (('val', args.per_class_val, 'plantseg_val'), ('test', args.per_class_test, 'plantseg_test')):
        out = HERE / 'eval' / folder
        (out / 'images').mkdir(parents=True, exist_ok=True)
        (out / 'masks').mkdir(parents=True, exist_ok=True)
        picked = {}
        for n in sorted(names):
            if n.startswith(f'plantseg/annotations/{split}/') and n.endswith('.png'):
                stem = Path(n).stem
                c = class_of(stem)
                if c and len(picked.setdefault(c, [])) < per_class:
                    picked[c].append(stem)
        records = []
        for c, stems in sorted(picked.items()):
            for stem in stems:
                img_name = next((f'plantseg/images/{split}/{stem}{e}' for e in ('.jpg', '.jpeg', '.png', '.JPG')
                                 if f'plantseg/images/{split}/{stem}{e}' in names), None)
                if img_name is None:
                    print('no image for', stem); continue
                img = cv2.imdecode(np.frombuffer(z.read(img_name), np.uint8), cv2.IMREAD_COLOR)
                ann = cv2.imdecode(np.frombuffer(z.read(f'plantseg/annotations/{split}/{stem}.png'), np.uint8), cv2.IMREAD_UNCHANGED)
                if img is None or ann is None:
                    print('decode failed', stem); continue
                if ann.ndim == 3:
                    ann = ann.max(axis=2)
                if ann.shape != img.shape[:2]:
                    ann = cv2.resize(ann, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
                mask = np.where(ann > 0, 255, 0).astype(np.uint8)
                img, mask = resize_pair(img, mask)
                cv2.imwrite(str(out / 'images' / f'{stem}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 93])
                cv2.imwrite(str(out / 'masks' / f'{stem}.png'), mask)
                records.append({'file': f'{stem}.jpg', 'plantseg_class': c, 'label': CLASS_MAP[c], 'split': split,
                                'lesion_fraction': round(float((mask > 0).mean()), 4)})
            print(split, c, len(stems))
        (out / 'source.json').write_text(json.dumps({
            'dataset': 'PlantSeg (Wei et al., 2025)', 'doi': '10.5281/zenodo.17719108', 'license': 'CC BY-NC 4.0',
            'note': f'subset: first {per_class} files per class (sorted names) of the {split} split; resized to max side {MAX_SIDE}',
            'items': records}, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print(split, 'total', len(records))


if __name__ == '__main__':
    main()
