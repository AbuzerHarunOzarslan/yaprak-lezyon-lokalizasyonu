"""Download a small, fixed set of sample leaf images (PlantVillage + PlantDoc) for the
localization prototype. Only downloads; nothing is uploaded. Writes samples/source.json.

Usage (from backend/):  python -m localization.fetch_samples
"""
import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / 'samples'
PV_REPO, PV_REF = 'spMohanty/PlantVillage-Dataset', 'master'
PD_REPO, PD_REF = 'pratikkayal/PlantDoc-Dataset', '5467f6012d78d1c446145d5f582da6096f852ae8'  # same as download_plantdoc.py

# (folder in repo, expected PlantVillage class, short file stem)
PLANTVILLAGE = [
    ('raw/color/Tomato___Early_blight', 'Tomato___Early_blight', 'pv_tomato_early_blight'),
    ('raw/color/Tomato___Late_blight', 'Tomato___Late_blight', 'pv_tomato_late_blight'),
    ('raw/color/Tomato___Bacterial_spot', 'Tomato___Bacterial_spot', 'pv_tomato_bacterial_spot'),
    ('raw/color/Tomato___Septoria_leaf_spot', 'Tomato___Septoria_leaf_spot', 'pv_tomato_septoria'),
    ('raw/color/Apple___Apple_scab', 'Apple___Apple_scab', 'pv_apple_scab'),
    ('raw/color/Apple___Black_rot', 'Apple___Black_rot', 'pv_apple_black_rot'),
    ('raw/color/Grape___Black_rot', 'Grape___Black_rot', 'pv_grape_black_rot'),
    ('raw/color/Corn_(maize)___Common_rust_', 'Corn_(maize)___Common_rust_', 'pv_corn_common_rust'),
    ('raw/color/Potato___Early_blight', 'Potato___Early_blight', 'pv_potato_early_blight'),
    ('raw/color/Pepper,_bell___Bacterial_spot', 'Pepper,_bell___Bacterial_spot', 'pv_pepper_bacterial_spot'),
    ('raw/color/Tomato___healthy', 'Tomato___healthy', 'pv_tomato_healthy'),
    ('raw/color/Apple___healthy', 'Apple___healthy', 'pv_apple_healthy'),
    ('raw/color/Grape___healthy', 'Grape___healthy', 'pv_grape_healthy'),
]
PLANTDOC = [
    # 4th item: index in the sorted folder listing (chosen by eye: single leaves or real field
    # photos; slides, collages and watermarked stock photos skipped).
    ('test/Tomato Early blight leaf', 'Tomato___Early_blight', 'pd_tomato_early_blight', 6),
    ('test/Tomato Early blight leaf', 'Tomato___Early_blight', 'pd_tomato_early_blight_field', 2),
    ('test/Tomato Septoria leaf spot', 'Tomato___Septoria_leaf_spot', 'pd_tomato_septoria', 1),
    ('test/Tomato Septoria leaf spot', 'Tomato___Septoria_leaf_spot', 'pd_tomato_septoria_field', 4),
    ('test/Tomato leaf bacterial spot', 'Tomato___Bacterial_spot', 'pd_tomato_bacterial_spot'),
    ('test/Tomato leaf late blight', 'Tomato___Late_blight', 'pd_tomato_late_blight'),
    ('test/Apple Scab Leaf', 'Apple___Apple_scab', 'pd_apple_scab', 1),
    ('test/grape leaf black rot', 'Grape___Black_rot', 'pd_grape_black_rot'),
    ('test/Corn rust leaf', 'Corn_(maize)___Common_rust_', 'pd_corn_rust'),
    ('test/Potato leaf early blight', 'Potato___Early_blight', 'pd_potato_early_blight', 4),
    ('test/Bell_pepper leaf spot', 'Pepper,_bell___Bacterial_spot', 'pd_pepper_leaf_spot'),
    ('test/Tomato leaf', 'Tomato___healthy', 'pd_tomato_healthy'),
    ('test/Apple leaf', 'Apple___healthy', 'pd_apple_healthy'),
]
MAX_SIDE = 1024
UA = {'User-Agent': 'localization-sample-fetcher'}


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read()


def first_image(repo, ref, folder, skip=0):
    api = f'https://api.github.com/repos/{repo}/contents/{urllib.parse.quote(folder)}?ref={ref}'
    items = sorted((i for i in json.loads(get(api)) if i['name'].lower().endswith(('.jpg', '.jpeg', '.png'))), key=lambda i: i['name'])
    return items[skip]


def main():
    OUT.mkdir(exist_ok=True)
    records = []
    for repo, ref, rows, source, license_ in [
        (PV_REPO, PV_REF, PLANTVILLAGE, 'PlantVillage', 'CC BY-SA 4.0 (spMohanty/PlantVillage-Dataset; doğrulanmalı)'),
        (PD_REPO, PD_REF, PLANTDOC, 'PlantDoc', 'CC BY 4.0'),
    ]:
        for folder, label, stem, *idx in rows:
            dest = OUT / f'{stem}.jpg'
            item = first_image(repo, ref, folder, idx[0] if idx else 0)
            url = f'https://raw.githubusercontent.com/{repo}/{ref}/{urllib.parse.quote(item["path"])}'
            data = get(url)
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                print('skip (decode failed)', url); continue
            h, w = img.shape[:2]
            s = MAX_SIDE / max(h, w)
            if s < 1: img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(dest), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            records.append({'file': dest.name, 'source': source, 'label': label, 'url': url,
                            'original_sha256': hashlib.sha256(data).hexdigest(), 'original_size': [w, h],
                            'resized_to_max_side': MAX_SIDE if s < 1 else None, 'license': license_})
            print('ok', dest.name, f'{w}x{h}')
    (OUT / 'source.json').write_text(json.dumps(records, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
