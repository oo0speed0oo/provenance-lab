"""Synthetic teaching images. 'real' has camera-style grain; 'ai' is smooth with a faint repeating pattern.

These are NOT real photos or real AI output. They exist so tests are deterministic and so newcomers can
see what each forensic panel does. Real AI images often show none of these patterns.
"""
from __future__ import annotations

import cv2
import numpy as np


def _scene(W, H, rng):
    y = np.mgrid[0:H, 0:W][0].astype(np.float32)
    img = np.zeros((H, W, 3), np.float32)
    t = np.clip(y / (H * .46), 0, 1)[..., None]
    img[:] = (1 - t) * np.array([70, 110, 190]) + t * np.array([245, 170, 130])
    s = H / 720
    for bx, bw, bh, col in [(0, 120, 330, (60, 60, 75)), (110, 90, 270, (85, 70, 80)), (190, 130, 300, (50, 55, 70)), (310, 170, 350, (75, 65, 70))]:
        cv2.rectangle(img, (int(bx * s), int((450 - bh) * s)), (int((bx + bw) * s), int(420 * s)), col, -1)
        for wy in range(int((470 - bh) * s), int(400 * s), int(34 * s)):
            for wx in range(int((bx + 10) * s), int((bx + bw - 14) * s), int(26 * s)):
                c = (250, 210, 120) if rng.random() < .45 else (35, 40, 55)
                cv2.rectangle(img, (wx, wy), (wx + int(12 * s), wy + int(18 * s)), c, -1)
    gy = int(420 * s)
    img[gy:] = np.array([78, 76, 84])
    tex = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.3) * 22
    tex += cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 5) * 30
    img[gy:] += tex[gy:, :, None]
    cv2.circle(img, (int(170 * s), int(360 * s)), int(36 * s), (235, 140, 40), -1)
    cv2.rectangle(img, (int(130 * s), int(400 * s)), (int(215 * s), int(520 * s)), (30, 30, 30), -1)
    for k in range(0, 85, 12):
        cv2.line(img, (int((130 + k) * s), int(400 * s)), (int((130 + k) * s), int(520 * s)), (235, 140, 40), max(1, int(4 * s)))
    cv2.rectangle(img, (int(340 * s), int(405 * s)), (int(400 * s), int(500 * s)), (200, 40, 40), -1)
    cv2.circle(img, (int(370 * s), int(380 * s)), int(26 * s), (220, 185, 150), -1)
    return np.clip(img, 0, 255)


def make(kind: str = "real", W: int = 480, H: int = 720, seed: int = 42) -> np.ndarray:
    """Return an RGB uint8 array."""
    rng = np.random.default_rng(seed)
    base = _scene(W, H, rng)
    if kind == "real":
        img = cv2.GaussianBlur(base, (0, 0), .6)
        lum = img.mean(2, keepdims=True) / 255
        img = img + rng.normal(0, 1, (H, W, 1)).astype(np.float32) * (2 + 5 * np.sqrt(lum))
        img = img + cv2.GaussianBlur(rng.normal(0, 1, (H, W, 3)).astype(np.float32), (0, 0), .8) * 2.2
        img = img + .5 * (img - cv2.GaussianBlur(img, (0, 0), 1.2))
    else:
        img = cv2.GaussianBlur(base, (0, 0), 1.0)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        pat = np.sin(2 * np.pi * xx / 8) * np.sin(2 * np.pi * yy / 8) * 3.2 + np.sin(2 * np.pi * xx / 16 + .7) * np.sin(2 * np.pi * yy / 16) * 2.4
        img = img + pat[..., None]
        sm = cv2.GaussianBlur(img, (0, 0), 2.2)
        img = np.where((yy > H * .58)[..., None], .7 * sm + .3 * img, img)
    return np.clip(img, 0, 255).astype(np.uint8)


def save_jpeg(rgb: np.ndarray, path: str, q: int = 90):
    cv2.imwrite(path, rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])


def make_video(path: str, kind: str = "real", frames: int = 36, fps: int = 12, W: int = 320, H: int = 480):
    """A short moving-figure clip built from the sample scene (for tests and demos)."""
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for i in range(frames):
        f = make(kind, W, H, seed=100 + i)
        M = np.float32([[1, 0, i * 2], [0, 1, 0]])
        f = cv2.warpAffine(f, M, (W, H), borderMode=cv2.BORDER_REFLECT)
        vw.write(f[..., ::-1])
    vw.release()
