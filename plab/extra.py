"""Extra check: a local vision model (served by Ollama) looks at the file slowly and says what looks odd.

This is a WEAK OPINION, not evidence. It never changes the verdict. A general chat/vision model cannot
see the pixel-level patterns real detectors use, and it sounds confident even when it is wrong.
What it can do is point at visible oddities (hands, text, reflections) for a human to check.

Everything stays on your machine: the default address is the local Ollama (http://127.0.0.1:11434).
Settings (all optional):
  PLAB_OLLAMA_URL     where Ollama listens
  PLAB_OLLAMA_MODEL   which model to use (default: first vision-capable model found)
  PLAB_EXTRA_FRAMES   video frames to look at (default 6, power mode 12)
  PLAB_EXTRA_TIMEOUT  seconds to wait for one look (default 900)
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import urllib.error
import urllib.request
from typing import Iterator

import numpy as np
from PIL import Image

from . import media, settings
from .stages import video

# Name fragments of Ollama models that can read images. Override with PLAB_OLLAMA_MODEL.
VISION_HINTS = ("llava", "vision", "minicpm-v", "qwen2-vl", "qwen2.5vl", "qwen2.5-vl", "qwen3-vl", "gemma3",
                "moondream", "bakllava", "llama4", "mistral-small3", "pixtral", "granite3.2-vision")

LONG_SIDE = 1024

PROMPT_WHOLE = (
    "You are helping a person check whether this {what} might be AI-generated.\n"
    "List only concrete things you can actually SEE that look physically wrong or unnatural, such as hands and fingers, "
    "teeth, text or logos, reflections, shadows, repeating patterns, skin or surfaces that look too smooth, objects "
    "melting into each other, or lighting that does not match.\n"
    "Do not guess from the style or the subject. If you see nothing odd, say 'Nothing obvious'.\n"
    "Use at most 5 short bullet points. On the last line write exactly one of: "
    "Opinion: real, Opinion: AI, Opinion: unsure."
)
PROMPT_CROP = (
    "This is a close-up piece ({where}) of a {what} that a person is checking for AI generation.\n"
    "List only concrete things you can actually SEE that look physically wrong or unnatural in this piece: "
    "warped details, garbled text, smeared textures, repeating patterns, edges that melt together.\n"
    "If you see nothing odd, say 'Nothing obvious'. Use at most 4 short bullet points. "
    "On the last line write exactly one of: Opinion: real, Opinion: AI, Opinion: unsure."
)
DISCLAIMER = ("Weak opinion, not evidence. A chat model cannot see the hidden pixel patterns that real detectors use. "
              "This never changes the verdict above.")


class ExtraUnavailable(Exception):
    """Raised with a plain-words message when the extra check cannot run."""


def base_url() -> str:
    return os.environ.get("PLAB_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")


def _timeout() -> int:
    try:
        return int(os.environ.get("PLAB_EXTRA_TIMEOUT", "900"))
    except ValueError:
        return 900


def _frames_wanted() -> int:
    try:
        return int(os.environ.get("PLAB_EXTRA_FRAMES", 12 if settings.power() else 6))
    except ValueError:
        return 6


def _request(path: str, payload: dict | None = None, timeout: float = 10):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(base_url() + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def pick_model() -> str:
    """Return the model name to use, or raise ExtraUnavailable with a plain-words reason."""
    try:
        tags = _request("/api/tags", timeout=5)
    except (urllib.error.URLError, OSError, ValueError):
        raise ExtraUnavailable(f"Could not reach Ollama at {base_url()}. Is it running on this machine?")
    names = [m.get("name", "") for m in tags.get("models", [])]
    want = os.environ.get("PLAB_OLLAMA_MODEL")
    if want:
        if want in names or any(n.split(":")[0] == want for n in names):
            return want
        raise ExtraUnavailable(f"Model '{want}' is not installed in Ollama. Installed: {', '.join(names) or 'none'}.")
    for n in names[:40]:                      # ask Ollama itself which models can read images (newer versions say so)
        try:
            caps = _request("/api/show", {"model": n}, timeout=8).get("capabilities") or []
        except (urllib.error.URLError, OSError, ValueError):
            continue
        if "vision" in caps:
            return n
    for n in names:                           # older Ollama: fall back to guessing from the name
        if any(h in n.lower() for h in VISION_HINTS):
            return n
    have = ", ".join(names[:12]) or "none"
    raise ExtraUnavailable(f"None of the models in Ollama can read images (installed: {have}). "
                           "Install one (for example: ollama pull llama3.2-vision) or set PLAB_OLLAMA_MODEL.")


def info() -> dict:
    try:
        return {"available": True, "model": pick_model(), "disclaimer": DISCLAIMER}
    except ExtraUnavailable as e:
        return {"available": False, "message": str(e), "disclaimer": DISCLAIMER}


def _jpeg_b64(rgb: np.ndarray) -> str:
    im = Image.fromarray(rgb)
    s = LONG_SIDE / max(im.size)
    if s < 1:
        im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def _looks(path: str, kind: str) -> list[tuple[str, str, str]]:
    """The list of (label, prompt, image_b64) the model will be shown."""
    out: list[tuple[str, str, str]] = []
    if kind == "video":
        frames, idxs = video.sample_frames(path, _frames_wanted())
        if not frames:
            raise ExtraUnavailable("Could not read frames from this video.")
        for i, (f, idx) in enumerate(zip(frames, idxs), 1):
            out.append((f"Frame {i} of {len(frames)} (frame #{idx})", PROMPT_WHOLE.format(what="video frame"), _jpeg_b64(f)))
        return out
    rgb = media.load_rgb(path)
    out.append(("Whole image", PROMPT_WHOLE.format(what="image"), _jpeg_b64(rgb)))
    h, w = rgb.shape[:2]
    if max(h, w) >= 800:  # slow part: look at the four quarters at full detail
        names = {(0, 0): "top-left", (0, 1): "top-right", (1, 0): "bottom-left", (1, 1): "bottom-right"}
        for (r, c), name in names.items():
            tile = rgb[r * h // 2:(r + 1) * h // 2, c * w // 2:(c + 1) * w // 2]
            out.append((f"Close-up: {name}", PROMPT_CROP.format(where=name, what="image"), _jpeg_b64(tile)))
    return out


def _opinion(text: str) -> str:
    m = re.findall(r"opinion\s*:\s*(real|ai|unsure)", text, flags=re.I)
    return m[-1].lower() if m else "unsure"


def _ask(model: str, prompt: str, b64: str) -> str:
    resp = _request("/api/chat", {
        "model": model, "stream": False, "keep_alive": "5m",
        "options": {"temperature": 0.2},
        "messages": [{"role": "user", "content": prompt, "images": [b64]}],
    }, timeout=_timeout())
    return (resp.get("message", {}).get("content") or "").strip()[:1500]


def _unload(model: str) -> None:
    """Free the GPU for other things (the graphics cards may be shared)."""
    try:
        _request("/api/chat", {"model": model, "keep_alive": 0, "messages": []}, timeout=10)
    except Exception:
        pass


def run(path: str) -> Iterator[dict]:
    """Yield {'type':'start'|'note'|'done'|'error', ...}. Never raises for expected problems."""
    try:
        with open(path, "rb") as fh:
            kind = media.sniff(fh.read(64))
        if kind not in ("image", "video"):
            yield {"type": "error", "message": "The extra check supports photos and videos only."}
            return
        model = pick_model()
        looks = _looks(path, kind)
    except ExtraUnavailable as e:
        yield {"type": "error", "message": str(e)}
        return
    except Exception as e:  # unreadable file etc.
        yield {"type": "error", "message": f"Could not prepare the file: {type(e).__name__}: {e}"}
        return
    yield {"type": "start", "model": model, "total": len(looks)}
    tally = {"ai": 0, "real": 0, "unsure": 0}
    failed = 0
    try:
        for i, (label, prompt, b64) in enumerate(looks, 1):
            try:
                text = _ask(model, prompt, b64)
            except (urllib.error.URLError, OSError, ValueError) as e:
                failed += 1
                yield {"type": "note", "index": i, "total": len(looks), "label": label, "text": f"This look failed: {e}", "opinion": "unsure", "failed": True}
                continue
            op = _opinion(text)
            tally[op] += 1
            yield {"type": "note", "index": i, "total": len(looks), "label": label, "text": text or "(no answer)", "opinion": op}
    finally:
        _unload(model)
    yield {"type": "done", "model": model, "tally": tally, "failed": failed, "disclaimer": DISCLAIMER}
