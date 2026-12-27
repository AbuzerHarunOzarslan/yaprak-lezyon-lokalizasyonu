"""Class Activation Mapping (CAM) for the production ResNet18 leaf model.

ResNet18 ends with global average pooling followed by a single linear layer, so the
gradient-free CAM of Zhou et al. (2016) is exact:

    CAM_c(x, y) = sum_k  w[c, k] * F_k(x, y)          F = layer4 output (512 x 4 x 4 @ 128 px)

No back-propagation is needed, which is what makes it cheap on a phone: the mobile ONNX
model only has to expose F as a second output and the app multiplies it with the FC
weights in JavaScript. Grad-CAM is included for comparison; for this architecture its
channel weights are w[c, k] / (H*W), i.e. proportional to CAM (checked in the tests).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

BACKEND = Path(__file__).resolve().parent.parent
LABELS = json.loads((BACKEND / 'plantvillage_classes.json').read_text())
INPUT = 128


def is_healthy(label: str) -> bool:
    return label.lower().endswith('healthy')


def suppress_lesions(pred: dict) -> bool:
    """Draw no lesion only when the classifier is *confidently* healthy (app's 0.65 / 0.15
    uncertainty rule). Suppressing on every healthy prediction cost Dice on PlantSeg val,
    where the classifier called 10/61 diseased leaves healthy, mostly with low confidence."""
    return bool(pred['healthy'] and not pred['uncertain'])


def tentative_lesions(pred: dict) -> bool:
    """Top class healthy but not confident: the app shows the regions only on request.
    Dev images: false alarms on healthy apple leaves 67/80 -> 17/80; rust hidden by default 11/60."""
    return bool(pred['healthy'] and pred['uncertain'])


def load_model(path: Path = BACKEND / 'best_model.pth'):
    from model_runtime import ResNetRuntime
    return ResNetRuntime(path, len(LABELS))


def to_tensor(img: np.ndarray) -> torch.Tensor:
    """Same preprocessing as model_runtime.ResNetRuntime.preprocess (stretch to 128, /255)."""
    pixels = cv2.resize(img, (INPUT, INPUT), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    return torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).contiguous()


def backbone(net, x: torch.Tensor) -> torch.Tensor:
    """torchvision ResNet forward up to (and including) layer4."""
    x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
    return net.layer4(net.layer3(net.layer2(net.layer1(x))))


def features_and_probs(net, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Returns F (1x512xhxw) and softmax probabilities (1xC), identical to net(x).softmax."""
    with torch.inference_mode():
        f = backbone(net, x)
        logits = net.fc(torch.flatten(net.avgpool(f), 1))
        return f.numpy(), logits.softmax(dim=1).numpy()


def fc_weights(net) -> tuple[np.ndarray, np.ndarray]:
    return net.fc.weight.detach().numpy(), net.fc.bias.detach().numpy()


def cam(features: np.ndarray, weights_c: np.ndarray, size: tuple[int, int] | None = None) -> np.ndarray:
    """CAM for one class. features: 512xhxw (or 1x512xhxw), weights_c: 512.
    ReLU, then scale to [0, 1] by the maximum, then optional bilinear upsampling to size=(w, h)."""
    f = features[0] if features.ndim == 4 else features
    m = np.tensordot(weights_c.astype(np.float32), f.astype(np.float32), axes=1)   # h x w
    m = np.maximum(m, 0)
    peak = float(m.max())
    m = m / peak if peak > 0 else np.zeros_like(m)
    if size is not None:
        m = cv2.resize(m, size, interpolation=cv2.INTER_LINEAR)
    return m.astype(np.float32)


def grad_cam(net, x: torch.Tensor, c: int, size: tuple[int, int] | None = None) -> np.ndarray:
    """Grad-CAM (Selvaraju et al., 2017) on layer4, w.r.t. the class logit."""
    x = x.clone()
    with torch.enable_grad():
        f = backbone(net, x)
        f.retain_grad()
        logit = net.fc(torch.flatten(net.avgpool(f), 1))[0, c]
        net.zero_grad(set_to_none=True)
        logit.backward()
        alpha = f.grad[0].mean(dim=(1, 2))                    # 512
        m = torch.relu((alpha[:, None, None] * f[0]).sum(0)).detach().numpy()
    peak = float(m.max())
    m = m / peak if peak > 0 else np.zeros_like(m)
    if size is not None:
        m = cv2.resize(m, size, interpolation=cv2.INTER_LINEAR)
    return m.astype(np.float32)


def predict_with_cam(runtime, img: np.ndarray, size: tuple[int, int] | None = None) -> dict:
    """Run the classifier once and return label, probability and the CAM of the top class."""
    t0 = time.perf_counter()
    net = runtime.network
    feats, probs = features_and_probs(net, to_tensor(img))
    c = int(probs[0].argmax())
    w, _ = fc_weights(net)
    heat = cam(feats, w[c], size or (img.shape[1], img.shape[0]))
    top2 = np.sort(probs[0])[-2:]
    return {'index': c, 'label': LABELS[c], 'probability': float(probs[0, c]),
            'uncertain': bool(top2[1] < 0.65 or top2[1] - top2[0] < 0.15),   # same rule as the app
            'healthy': is_healthy(LABELS[c]), 'cam': heat, 'features': feats, 'probs': probs[0],
            'ms': (time.perf_counter() - t0) * 1000}
