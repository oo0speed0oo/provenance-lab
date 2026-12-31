"""File sniffing and safe image loading. We trust magic bytes, never filenames or MIME types."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = 120_000_000  # decompression-bomb guard

try:  # iPhone photos (HEIC/HEIF). Optional: pip install pillow-heif   (or: pip install -e '.[heic]')
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIC_OK = True
except Exception:  # not installed, or no wheel for this machine
    HEIC_OK = False


def sniff(head: bytes) -> str:
    """Return 'image', 'video' or 'unknown'."""
    if head[:3] == b"\xff\xd8\xff" or head[:8] == b"\x89PNG\r\n\x1a\n":
        return "image"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image"
    if head[:6] in (b"GIF87a", b"GIF89a") or head[:2] == b"BM":
        return "image"
    if head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand in (b"heic", b"heix", b"hevc", b"mif1", b"avif", b"heim", b"heis", b"hevm", b"hevs", b"msf1"):
            return "image" if HEIC_OK else "unsupported-image"
        return "video"
    if head[:4] == b"\x1aE\xdf\xa3":  # webm / mkv
        return "video"
    if head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        return "video"
    return "unknown"


def image_format(head: bytes) -> str:
    if head[:3] == b"\xff\xd8\xff":
        return "JPEG"
    if head[:4] == b"\x89PNG":
        return "PNG"
    if head[4:8] == b"ftyp":
        return "HEIC"
    if head[:4] == b"RIFF":
        return "WebP"
    if head[:3] == b"GIF":
        return "GIF"
    return "image"


def load_rgb(path: str) -> np.ndarray:
    """Load as RGB uint8, respecting EXIF orientation."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im)
        return np.asarray(im.convert("RGB"))


def analysis_crop(rgb: np.ndarray, limit: int | None = None, size: int | None = None):
    """Big images are analysed as a native-resolution centre crop so fine detail survives."""
    from . import settings

    limit, size = limit or settings.crop_limit(), size or settings.crop_size()
    h, w = rgb.shape[:2]
    if max(h, w) <= limit:
        return rgb, False
    ch, cw = min(h, size), min(w, size)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return rgb[y0:y0 + ch, x0:x0 + cw], True
