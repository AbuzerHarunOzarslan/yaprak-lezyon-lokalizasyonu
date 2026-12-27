"""Inference adapter for the ResNet18 checkpoint produced by train.py."""
import cv2
import numpy as np
import torch
from torchvision.models import resnet18


class ResNetRuntime:
    def __init__(self, path, class_count):
        self.network = resnet18(weights=None, num_classes=class_count)
        self.network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        self.network.eval()

    def preprocess(self, image):
        # train.py uses A.Resize(128, 128), OpenCV bilinear interpolation,
        # RGB, and division by 255 (no ImageNet mean/std normalization).
        pixels = cv2.resize(np.asarray(image), (128, 128), interpolation=cv2.INTER_LINEAR)
        return np.expand_dims(pixels.astype(np.float32) / 255.0, 0)

    def predict(self, pixels, verbose=0):
        tensor = torch.from_numpy(pixels).permute(0, 3, 1, 2).contiguous()
        with torch.inference_mode():
            return self.network(tensor).softmax(dim=1).cpu().numpy()
