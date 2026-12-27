"""Drawing helpers for side-by-side panels (OpenCV + Pillow for Turkish text)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TILE_H = 256
_FONT_PATHS = ('C:/Windows/Fonts/arial.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')


def _font(size: int):
    for p in _FONT_PATHS:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _ascii(text: str) -> str:
    return text.translate(str.maketrans('çğıöşüÇĞİÖŞÜ', 'cgiosuCGIOSU'))


def put_text(img: np.ndarray, text: str, xy=(6, 4), size=15, color=(255, 255, 255), bg=(0, 0, 0)) -> np.ndarray:
    font = _font(size)
    if isinstance(font, ImageFont.ImageFont):   # bitmap fallback has no Turkish glyphs
        text = _ascii(text)
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    box = d.textbbox(xy, text, font=font)
    d.rectangle((box[0] - 3, box[1] - 2, box[2] + 3, box[3] + 2), fill=bg)
    d.text(xy, text, font=font, fill=color)
    return np.asarray(pil).copy()


def tile(img: np.ndarray, title: str = '', h: int = TILE_H) -> np.ndarray:
    s = h / img.shape[0]
    out = cv2.resize(img, (max(1, round(img.shape[1] * s)), h), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return put_text(out, title) if title else out


def hstack(tiles: list[np.ndarray], gap: int = 4) -> np.ndarray:
    h = max(t.shape[0] for t in tiles)
    parts = []
    for i, t in enumerate(tiles):
        if i:
            parts.append(np.full((h, gap, 3), 255, np.uint8))
        parts.append(t)
    return np.hstack(parts)


def footer(panel: np.ndarray, text: str, h: int = 30) -> np.ndarray:
    bar = np.full((h, panel.shape[1], 3), 30, np.uint8)
    return np.vstack([panel, put_text(bar, text, (8, 6), 16, bg=(30, 30, 30))])


def mask_rgb(mask: np.ndarray) -> np.ndarray:
    return np.repeat((mask.astype(np.uint8) * 255)[..., None], 3, axis=2)


def lesion_rgb(leaf: np.ndarray, lesion: np.ndarray) -> np.ndarray:
    out = np.zeros((*leaf.shape, 3), np.uint8)
    out[leaf] = (40, 110, 40)
    out[lesion] = (255, 60, 60)
    return out


def overlay(img: np.ndarray, lesions, color=(255, 40, 40), box_color=(255, 230, 0), rejected=()) -> np.ndarray:
    out = img.copy()
    t = max(1, round(max(img.shape[:2]) / 256))
    for l in rejected:
        cv2.drawContours(out, [l.contour], -1, (80, 160, 255), t)
    for l in lesions:
        cv2.drawContours(out, [l.contour], -1, color, t)
        x, y, w, h = l.box
        cv2.rectangle(out, (x, y), (x + w - 1, y + h - 1), box_color, t)
    return out


def heatmap(img: np.ndarray, cam: np.ndarray, alpha: float = 0.45, thr: float | None = None) -> np.ndarray:
    jet = cv2.applyColorMap(np.uint8(np.clip(cam, 0, 1) * 255), cv2.COLORMAP_JET)
    jet = cv2.cvtColor(jet, cv2.COLOR_BGR2RGB)
    out = cv2.addWeighted(img, 1 - alpha, jet, alpha, 0)
    if thr is not None:
        cs, _ = cv2.findContours((cam > thr).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, (255, 255, 255), max(1, round(max(img.shape[:2]) / 256)))
    return out


def save(panel: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode('.png', cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
    if not ok:
        raise IOError(path)
    buf.tofile(str(path))
