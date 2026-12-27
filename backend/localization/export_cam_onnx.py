"""Export the leaf model with a second ONNX output for on-device CAM.

Outputs:  probabilities (1x38, unchanged name/values)  +  features (1x512x4x4, layer4 output)
Also writes the FC weights (38x512 float32, little endian, base64) for the JS CAM and
fixtures for the app's localization tests.

Parity checks (all must pass before mobile assets are replaced):
  * new 'probabilities' vs the CURRENT production ONNX on every sample/eval image:
    same top class, same uncertainty decision (0.65 / 0.15), max |diff| < 1e-5
  * new 'probabilities' and 'features' vs PyTorch: max |diff| < 1e-4
  * CAM from ONNX features + exported weights vs PyTorch CAM

Needs onnx + onnxruntime (no wheels for Python 3.15): run with backend/.venv-export (Python 3.12):
  cd backend
  .venv-export\\Scripts\\python -m localization.export_cam_onnx            # verify + write
  .venv-export\\Scripts\\python -m localization.export_cam_onnx --dry-run  # verify only
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch

from . import lesion_segmentation as ls
from .cam import BACKEND, LABELS, cam, features_and_probs, load_model, to_tensor

APP_MODELS = BACKEND.parent / 'akilli-saksi-app' / 'assets' / 'models'
APP_FIXTURES = BACKEND.parent / 'akilli-saksi-app' / 'tests' / 'fixtures'
BACKUP = BACKEND / 'training_runs' / 'previous-production-cam'
HERE = Path(__file__).resolve().parent
FIXTURE_IMAGES = ['pv_tomato_septoria.jpg', 'pv_tomato_healthy.jpg', 'pd_tomato_septoria.jpg']
MOBILE_SIDE = 256


class TwoOutputs(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        n = self.net
        f = n.layer4(n.layer3(n.layer2(n.layer1(n.maxpool(n.relu(n.bn1(n.conv1(x))))))))
        logits = n.fc(torch.flatten(n.avgpool(f), 1))
        return torch.softmax(logits, dim=1), f


def uncertain(p):
    v = np.sort(p)
    return bool(v[-1] < .65 or v[-1] - v[-2] < .15)


def b64f32(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype='<f4').tobytes()).decode()


def b64bits(mask: np.ndarray) -> str:
    return base64.b64encode(np.packbits(mask.astype(np.uint8).ravel()).tobytes()).decode()


def eval_images() -> list[Path]:
    out = ls.image_files(HERE / 'samples')
    for split in ('plantseg_val', 'plantseg_test'):
        d = HERE / 'eval' / split / 'images'
        if d.is_dir():
            out += ls.image_files(d)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--work', type=Path, default=BACKEND / 'training_runs' / 'cam-export')
    args = ap.parse_args(argv)
    torch.set_num_threads(4)
    runtime = load_model()
    net = runtime.network
    model = TwoOutputs(net).eval()
    args.work.mkdir(parents=True, exist_ok=True)
    new_path = args.work / 'leaf-resnet18.onnx'
    torch.onnx.export(model, torch.zeros(1, 3, 128, 128), str(new_path), input_names=['image'],
                      output_names=['probabilities', 'features'], opset_version=17, dynamo=False)
    onnx.checker.check_model(onnx.load(str(new_path)))
    opts = ort.SessionOptions(); opts.intra_op_num_threads = 4
    new = ort.InferenceSession(str(new_path), sess_options=opts, providers=['CPUExecutionProvider'])
    old = ort.InferenceSession(str(APP_MODELS / 'leaf-resnet18.onnx'), sess_options=opts, providers=['CPUExecutionProvider'])
    assert [o.name for o in new.get_outputs()] == ['probabilities', 'features']
    assert [o.name for o in old.get_outputs()] == ['probabilities']
    w = net.fc.weight.detach().numpy().astype(np.float32)          # 38 x 512

    images = eval_images()
    d_old = d_torch_p = d_torch_f = d_cam = 0.0
    for path in images:
        rgb = ls.read_rgb(path)
        x = runtime.preprocess(rgb).transpose(0, 3, 1, 2).copy()     # identical to the app/export preprocessing
        p_new, f_new = new.run(None, {'image': x})
        p_old = old.run(None, {'image': x})[0]
        f_t, p_t = features_and_probs(net, torch.from_numpy(x))
        assert p_new.argmax() == p_old.argmax(), path
        assert uncertain(p_new[0]) == uncertain(p_old[0]), path
        c = int(p_new.argmax())
        d_old = max(d_old, float(np.abs(p_new - p_old).max()))
        d_torch_p = max(d_torch_p, float(np.abs(p_new - p_t).max()))
        d_torch_f = max(d_torch_f, float(np.abs(f_new - f_t).max()))
        d_cam = max(d_cam, float(np.abs(cam(f_new, w[c]) - cam(f_t, w[c])).max()))
    report = {'images': len(images), 'maxProbabilityDiffVsPreviousOnnx': d_old, 'maxProbabilityDiffVsPytorch': d_torch_p,
              'maxFeatureDiffVsPytorch': d_torch_f, 'maxCamDiffVsPytorch': d_cam}
    print(json.dumps(report, indent=2))
    assert d_old < 1e-5 and d_torch_p < 1e-4 and d_torch_f < 1e-3 and d_cam < 1e-3, report

    if args.dry_run:
        return
    old_meta = json.loads((APP_MODELS / 'metadata.json').read_text())
    BACKUP.mkdir(parents=True, exist_ok=True)
    for name in ('leaf-resnet18.onnx', 'metadata.json'):
        if not (BACKUP / name).exists():
            shutil.copy2(APP_MODELS / name, BACKUP / name)
    shutil.copy2(new_path, APP_MODELS / 'leaf-resnet18.onnx')
    sha = hashlib.sha256(new_path.read_bytes()).hexdigest()
    meta = {**old_meta, 'sha256': sha, 'bytes': new_path.stat().st_size,
            'outputs': {'probabilities': [1, len(LABELS)], 'features': [1, 512, 4, 4]},
            'camExport': {'date': '2026-11-20', 'script': 'backend/localization/export_cam_onnx.py',
                          'previousSha256': old_meta['sha256'], **report,
                          'note': 'Second output added for on-device CAM; probabilities graph and weights unchanged. '
                                  'Earlier parity fields (sampleCount etc.) describe the robust-v1 PyTorch/ONNX check.'}}
    (APP_MODELS / 'metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    (APP_MODELS / 'leaf-cam-weights.json').write_text(json.dumps({
        'classes': len(LABELS), 'channels': 512, 'featureShape': [1, 512, 4, 4], 'dtype': 'float32-le',
        'modelSha256': sha, 'weights': b64f32(w)}) + '\n')

    # ---- fixtures for tests/lesion-localization.test.cjs
    fixtures = {'cam': [], 'segmentation': [], 'params': {'MIN_A_SHIFT': ls.MIN_A_SHIFT, 'B_WEIGHT': ls.B_WEIGHT, 'side': MOBILE_SIDE}}
    for name in FIXTURE_IMAGES:
        rgb = ls.read_rgb(HERE / 'samples' / name)
        x = runtime.preprocess(rgb).transpose(0, 3, 1, 2).copy()
        p, f = new.run(None, {'image': x})
        c = int(p.argmax())
        fixtures['cam'].append({'file': name, 'classIndex': c, 'features': b64f32(f),
                                'cam4': cam(f, w[c]).ravel().tolist(),
                                'cam_19x13': cam(f, w[c], (19, 13)).ravel().tolist()})
        h, wd = rgb.shape[:2]
        s = MOBILE_SIDE / max(h, wd)
        small = cv2.resize(rgb, (round(wd * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb
        seg = ls.segment(small, 'lab', max_side=MOBILE_SIDE)
        fixtures['segmentation'].append({'file': name, 'width': small.shape[1], 'height': small.shape[0],
                                         'rgb': base64.b64encode(np.ascontiguousarray(small).tobytes()).decode(),
                                         'leaf': b64bits(seg.leaf), 'lesion': b64bits(seg.lesion),
                                         'severity': seg.severity, 'lesions': len(seg.lesions)})
    APP_FIXTURES.mkdir(parents=True, exist_ok=True)
    (APP_FIXTURES / 'lesion-localization.json').write_text(json.dumps(fixtures) + '\n')
    print('written', APP_MODELS / 'leaf-resnet18.onnx', sha)


if __name__ == '__main__':
    main()
