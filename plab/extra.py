"""Extra check: a local vision model (served by Ollama) looks at the file slowly and says what looks odd.

This is a WEAK OPINION, not evidence. It never changes the verdict. A general chat/vision model cannot
see the pixel-level patterns real detectors use, and it sounds confident even when it is wrong.
What it can do is point at visible oddities (hands, text, reflections) for a human to check.

Everything stays on your machine: the default address is the local Ollama (http://127.0.0.1:11434).
Settings (all optional):
  PLAB_OLLAMA_URL     where Ollama listens
  PLAB_OLLAMA_MODEL   which model to use by default (otherwise: the largest model Ollama says can read images)
  PLAB_EXTRA_FRAMES   video frames to look at (default 6, power mode 12)
  PLAB_EXTRA_TIMEOUT  seconds of silence allowed from the model (default 1800: loading from a slow disk takes minutes)
  PLAB_EXTRA_LIMIT    seconds a whole extra check may run before it is stopped (default 3600)
  PLAB_EXTRA_THINK    1 = let "thinking" models think first (slower). Default off.
  PLAB_EXTRA_PROTECT  comma list of models that are never unloaded (default: llama3.2:3b,qwen2.5:0.5b)

Rules: only models Ollama says can read images are used. Nothing is unloaded without a yes from the person: the page asks
first and sends the names it was allowed to unload. Models are never deleted or changed.
"""
from __future__ import annotations

import base64
import io
import json
import os
import queue
import re
import threading
import time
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


PROTECTED_DEFAULT = ("llama3.2:3b", "qwen2.5:0.5b")


class Cancelled(Exception):
    pass


class TimeLimit(Exception):
    pass


def base_url() -> str:
    return os.environ.get("PLAB_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _read_timeout() -> int:
    return _env_int("PLAB_EXTRA_TIMEOUT", 1800)


def _limit() -> int:
    return _env_int("PLAB_EXTRA_LIMIT", 3600)


def _think() -> bool:
    return os.environ.get("PLAB_EXTRA_THINK", "").strip().lower() in ("1", "true", "yes", "on")


def _frames_wanted() -> int:
    return _env_int("PLAB_EXTRA_FRAMES", 12 if settings.power() else 6)


def protected() -> set[str]:
    raw = os.environ.get("PLAB_EXTRA_PROTECT")
    names = raw.split(",") if raw is not None else list(PROTECTED_DEFAULT)
    return {n.strip() for n in names if n.strip()}


def _request(path: str, payload: dict | None = None, timeout: float = 10):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(base_url() + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


_CAPS: dict[str, tuple[float, bool]] = {}


def _is_vision(name: str) -> bool:
    """Ask Ollama whether the model can read images. Old Ollama versions don't say, so then the name is used as a hint."""
    key = base_url() + "|" + name
    hit = _CAPS.get(key)
    if hit and time.time() - hit[0] < 120:
        return hit[1]
    try:
        caps = _request("/api/show", {"model": name}, timeout=8).get("capabilities")
    except (urllib.error.URLError, OSError, ValueError):
        caps = None
    vision = ("vision" in caps) if caps is not None else any(h in name.lower() for h in VISION_HINTS)
    _CAPS[key] = (time.time(), vision)
    return vision


def loaded() -> list[dict]:
    """Models Ollama has in memory right now: [{'name','size'}]."""
    try:
        ps = _request("/api/ps", timeout=5)
    except (urllib.error.URLError, OSError, ValueError):
        return []
    return [{"name": m.get("name") or m.get("model") or "?", "size": int(m.get("size") or 0)} for m in ps.get("models", [])]


def list_models() -> list[dict]:
    """Every installed model: [{'name','size','vision','loaded'}]. Raises ExtraUnavailable if Ollama can't be reached."""
    try:
        tags = _request("/api/tags", timeout=5)
    except (urllib.error.URLError, OSError, ValueError):
        raise ExtraUnavailable(f"Could not reach Ollama at {base_url()}. Is it running on this machine?")
    on = {m["name"] for m in loaded()}
    return [{"name": m.get("name", ""), "size": int(m.get("size") or 0), "vision": _is_vision(m.get("name", "")), "loaded": m.get("name", "") in on}
            for m in tags.get("models", [])[:80] if m.get("name")]


def pick_model(requested: str | None = None) -> str:
    """The model to use: the one asked for (it must be installed and able to read images), else PLAB_OLLAMA_MODEL,
    else the largest model that can read images. Raises ExtraUnavailable with a plain-words reason."""
    models = list_models()
    want = requested or os.environ.get("PLAB_OLLAMA_MODEL")
    if want:
        m = next((x for x in models if x["name"] == want or x["name"].split(":")[0] == want), None)
        if not m:
            raise ExtraUnavailable(f"Model '{want}' is not installed in Ollama. Installed: {', '.join(x['name'] for x in models) or 'none'}.")
        if not m["vision"]:
            raise ExtraUnavailable(f"'{m['name']}' can't read images, so it can't be used for this check.")
        return m["name"]
    vision = sorted((x for x in models if x["vision"]), key=lambda x: -x["size"])
    if vision:
        return vision[0]["name"]
    have = ", ".join(x["name"] for x in models[:12]) or "none"
    raise ExtraUnavailable(f"None of the models in Ollama can read images (installed: {have}). "
                           "Install one (for example: ollama pull llama3.2-vision) or set PLAB_OLLAMA_MODEL.")


def plan(model: str) -> dict:
    """What is in memory now, and what would have to be unloaded to run `model` (needs the person's yes)."""
    now = loaded()
    prot = protected()
    return {"loaded": now, "would_unload": [m for m in now if m["name"] != model and m["name"] not in prot]}


def info(requested: str | None = None) -> dict:
    try:
        models = list_models()
        vision = sorted((m for m in models if m["vision"]), key=lambda m: -m["size"])
        try:
            sel = pick_model(requested)
        except ExtraUnavailable:
            if requested:               # a stale choice: fall back to the default instead of failing
                sel = pick_model(None)
            else:
                raise
        return {"available": True, "model": sel, "models": vision, **plan(sel), "protected": sorted(protected()), "disclaimer": DISCLAIMER}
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


def _quiet_close(r) -> None:
    try:
        r.close()
    except Exception:
        pass


def _stream_lines(req, idle_timeout: float, cancel, deadline: float):
    """Yield the lines of a streaming HTTP answer. A helper thread does the blocking reads so that Cancel and the
    time limit still work while the model is loading from a slow disk (when no bytes arrive for minutes)."""
    q: queue.Queue = queue.Queue()
    stop = threading.Event()
    holder: dict = {}

    def pump():
        try:
            r = urllib.request.urlopen(req, timeout=idle_timeout)
            holder["r"] = r
            if stop.is_set():
                r.close()
                return
            for raw in r:
                if stop.is_set():
                    break
                q.put(("line", raw))
            q.put(("end", None))
        except Exception as e:  # reported to the caller
            q.put(("err", e))

    threading.Thread(target=pump, daemon=True).start()
    try:
        while True:
            try:
                kind, val = q.get(timeout=0.5)
            except queue.Empty:
                if cancel():
                    raise Cancelled()
                if time.time() > deadline:
                    raise TimeLimit()
                continue
            if cancel():
                raise Cancelled()
            if time.time() > deadline:
                raise TimeLimit()
            if kind == "line":
                yield val
            elif kind == "end":
                return
            else:
                raise val
    finally:
        stop.set()
        r = holder.get("r")
        if r is not None:       # closing can wait for the blocked reader, so never make the caller wait for it
            threading.Thread(target=lambda: _quiet_close(r), daemon=True).start()


def _ask_stream(model: str, prompt: str, b64: str, cancel, deadline: float):
    """Ask one question about one picture. Yields {'phase':'looking'} at the first answer byte and {'live': text so far}
    now and then; returns the final text."""
    payload = {"model": model, "stream": True, "keep_alive": "5m", "think": _think(),
               "options": {"temperature": 0.2, "num_predict": 500},
               "messages": [{"role": "user", "content": prompt, "images": [b64]}]}
    req = urllib.request.Request(base_url() + "/api/chat", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    text, first, last_live = "", True, 0.0
    for raw in _stream_lines(req, _read_timeout(), cancel, deadline):
        raw = raw.strip()
        if not raw:
            continue
        obj = json.loads(raw)
        if first:
            first = False
            yield {"phase": "looking"}
        if obj.get("error"):
            raise OSError(str(obj["error"])[:300])
        text += (obj.get("message") or {}).get("content") or ""
        if time.time() - last_live > 0.7:
            last_live = time.time()
            yield {"live": text[-800:]}
        if obj.get("done"):
            break
    return text.strip()[:1500]


def _unload(model: str) -> None:
    """Free the graphics cards (they are shared). Only ever asks Ollama to drop a model from memory; never deletes it."""
    try:
        _request("/api/chat", {"model": model, "keep_alive": 0, "messages": []}, timeout=10)
    except Exception:
        pass


def run(path: str, model: str | None = None, unload_ok=(), cancel=lambda: False, limit: int | None = None) -> Iterator[dict]:
    """Yield events: error, unloaded, start, phase, live, note, done, stopped. Never raises for expected problems.
    `unload_ok` lists the loaded models the person said may be unloaded to make room; nothing else is ever unloaded."""
    deadline = time.time() + (limit or _limit())
    try:
        with open(path, "rb") as fh:
            kind = media.sniff(fh.read(64))
        if kind not in ("image", "video"):
            yield {"type": "error", "message": "The extra check supports photos and videos only."}
            return
        model = pick_model(model)
        looks = _looks(path, kind)
        pl = plan(model)
    except ExtraUnavailable as e:
        yield {"type": "error", "message": str(e)}
        return
    except Exception as e:  # unreadable file etc.
        yield {"type": "error", "message": f"Could not prepare the file: {type(e).__name__}: {e}"}
        return
    ok = set(unload_ok or ())
    need = [m["name"] for m in pl["would_unload"] if m["name"] not in ok]
    if need:
        yield {"type": "error", "need_confirm": need, "message": "This needs room, so it would unload: " + ", ".join(need) + ". Nothing was unloaded because it was not confirmed."}
        return
    if pl["would_unload"]:
        for m in pl["would_unload"]:
            _unload(m["name"])
        yield {"type": "unloaded", "models": [m["name"] for m in pl["would_unload"]]}
    yield {"type": "start", "model": model, "total": len(looks)}
    yield {"type": "phase", "phase": "loading"}
    tally = {"ai": 0, "real": 0, "unsure": 0}
    failed = 0
    try:
        for i, (label, prompt, b64) in enumerate(looks, 1):
            if cancel():
                raise Cancelled()
            gen = _ask_stream(model, prompt, b64, cancel, deadline)
            text = ""
            try:
                while True:
                    ev = next(gen)
                    if "phase" in ev:
                        yield {"type": "phase", "phase": ev["phase"]}
                    else:
                        yield {"type": "live", "index": i, "total": len(looks), "label": label, "text": ev["live"]}
            except StopIteration as stop:
                text = stop.value or ""
            except (urllib.error.URLError, OSError, ValueError) as e:
                failed += 1
                yield {"type": "note", "index": i, "total": len(looks), "label": label, "text": f"This look failed: {e}", "opinion": "unsure", "failed": True}
                continue
            op = _opinion(text)
            tally[op] += 1
            yield {"type": "note", "index": i, "total": len(looks), "label": label, "text": text or "(no answer)", "opinion": op}
    except Cancelled:
        yield {"type": "stopped", "reason": "cancelled", "message": "Cancelled. The looks finished so far are shown below."}
        return
    except TimeLimit:
        yield {"type": "stopped", "reason": "limit", "message": f"Stopped at the time limit ({(limit or _limit()) // 60} minutes). The looks finished so far are shown below."}
        return
    finally:
        _unload(model)
    yield {"type": "done", "model": model, "tally": tally, "failed": failed, "disclaimer": DISCLAIMER}
