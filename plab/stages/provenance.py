"""Stage 1: what does the file itself say about where it came from?

This is the only stage that can produce *strong* evidence. Absence of data is neutral:
social apps and screenshots strip it, and so do many AI workflows.
"""
from __future__ import annotations

import io
import json
import re
import shutil
import subprocess

from PIL import Image

from ..media import image_format
from ..types import Signal, StageResult

GENERATORS = [
    (rb"midjourney", "Midjourney"),
    (rb"dall[\s\xb7.\-_]?e", "DALL-E"),
    (rb"stable[\s_-]?diffusion|\bsdxl\b", "Stable Diffusion"),
    (rb"adobe firefly|\bfirefly\b", "Adobe Firefly"),
    (rb"\bimagen\b", "Google Imagen"),
    (rb"gemini", "Google Gemini"),
    (rb"black forest labs|\bflux\.?1", "FLUX"),
    (rb"leonardo\.?ai", "Leonardo"),
    (rb"comfyui", "ComfyUI"),
    (rb"invokeai", "InvokeAI"),
    (rb"ideogram", "Ideogram"),
    (rb"openai|chatgpt", "OpenAI"),
    (rb"\bsora\b", "Sora"),
    (rb"runway(ml)?\b", "Runway"),
    (rb"pika labs|pika\.art", "Pika"),
    (rb"kling", "Kling"),
    (rb"Steps: \d+, Sampler: ", "Stable Diffusion (WebUI settings)"),
]
SD_PNG_KEYS = {"parameters", "prompt", "workflow", "sd-metadata", "Dream", "invokeai_metadata"}
EDITORS = re.compile(r"photoshop|lightroom|gimp|snapseed|canva|capture one|affinity", re.I)


def _read_for_scan(path: str, head=16 << 20, tail=4 << 20) -> bytes:
    """Metadata lives near the start (or end) of a file; don't read multi-GB videos whole."""
    import os

    size = os.path.getsize(path)
    with open(path, "rb") as f:
        if size <= head + tail:
            return f.read()
        a = f.read(head)
        f.seek(size - tail)
        return a + f.read(tail)


def _png_text_keys(data: bytes) -> list[str]:
    keys, p = [], 8
    while p + 12 <= len(data):
        ln = int.from_bytes(data[p:p + 4], "big")
        typ = data[p + 4:p + 8]
        if typ in (b"tEXt", b"iTXt"):
            body = data[p + 8:p + 8 + min(ln, 80)]
            keys.append(body.split(b"\x00", 1)[0][:40].decode("latin-1"))
        if typ == b"IEND":
            break
        p += 12 + ln
    return keys


def _exif(path: str) -> dict:
    try:
        with Image.open(path) as im:
            ex = im.getexif()
            d = {int(k): v for k, v in ex.items()}
            try:
                d.update({int(k): v for k, v in ex.get_ifd(0x8769).items()})
            except Exception:
                pass
            return d
    except Exception:
        return {}


def _c2patool(path: str) -> dict | None:
    exe = shutil.which("c2patool")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, path], capture_output=True, text=True, timeout=30)
        if out.returncode == 0 and out.stdout.strip().startswith("{"):
            return json.loads(out.stdout)
    except Exception:
        return None
    return None


def run(path: str, kind: str, probe_tags: dict | None = None) -> StageResult:
    data = _read_for_scan(path)
    sig: list[Signal] = []
    info: dict = {"has_camera": False, "c2pa": False}

    hits = [name for rx, name in GENERATORS if re.search(rx, data, re.I)]
    stripped = re.sub(rb"compositeWithTrainedAlgorithmicMedia", b"", data)
    full = re.search(rb"trainedAlgorithmicMedia|algorithmicMedia", stripped) is not None
    partial = re.search(rb"compositeWithTrainedAlgorithmicMedia|compositeSynthetic", data) is not None
    c2pa = re.search(rb"c2pa", data, re.I) is not None and re.search(rb"jum[bd]", data, re.I) is not None
    info["c2pa"] = c2pa

    # tags the video container reports (encoder, comment, handler...)
    tag_text = " ".join(str(v) for v in (probe_tags or {}).values())
    if tag_text:
        for rx, name in GENERATORS:
            if re.search(rx.decode("latin-1"), tag_text, re.I) and name not in hits:
                hits.append(name)

    png_keys = _png_text_keys(data) if data[:8] == b"\x89PNG\r\n\x1a\n" else []
    sd_keys = [k for k in png_keys if k in SD_PNG_KEYS]

    if full:
        sig.append(Signal("ai", 4, "File declares it is AI-generated",
                          'The embedded metadata carries the standard "trained algorithmic media" label that AI tools add to media they create.', True))
    if partial:
        sig.append(Signal("ai", 3, "File says parts of it are AI-generated",
                          "The metadata marks this as a composite that includes AI-generated content (for example a generative-fill edit).", True))
    if hits:
        sig.append(Signal("ai", 4, "AI tool named in the file", "The file data mentions: " + ", ".join(hits) + ".", True))
    if sd_keys:
        sig.append(Signal("ai", 4, "Image-generator settings saved inside",
                          f"This PNG contains text chunks ({', '.join(sd_keys)}) that image generators write: prompts, seeds, samplers.", True))

    manifest = _c2patool(path)
    if manifest is not None:
        info["c2pa_manifest"] = True
        sig.append(Signal("info", 0, "Content Credentials read",
                          "A provenance record is attached and was read by c2patool. Check the 'claim_generator' and actions in the manifest; the signature chain was validated by c2patool.", False))
    elif c2pa:
        ai_seen = full or partial or bool(hits)
        sig.append(Signal("info", 0, "Content Credentials (C2PA) found",
                          ("A signed provenance record is attached. See the AI evidence above. " if ai_seen else
                           "A signed provenance record is attached; we found no AI label in it, but did not verify the signature. ")
                          + "To check the signature, upload the file at contentcredentials.org/verify."))

    if kind == "image" and data[:3] == b"\xff\xd8\xff":
        ex = _exif(path)
        make, model, sw = ex.get(0x010F), ex.get(0x0110), ex.get(0x0131)
        shot = ex.get(0x829A) or ex.get(0x8827) or ex.get(0x829D)
        bits = [str(x).strip() for x in (make, model) if x]
        bits_text = " ".join(bits)
        if ex.get(0x829D):
            bits_text += f" · f/{float(ex[0x829D]):.1f}"
        if ex.get(0x8827):
            bits_text += f" · ISO {ex[0x8827]}"
        if ex.get(0x9003):
            bits_text += f" · {ex[0x9003]}"
        if (make or model) and shot:
            info["has_camera"] = True
            sig.append(Signal("real", -1, "Camera shooting data present",
                              bits_text.strip(" ·") + ". Real cameras write this; it can also be copied or faked, so it is a point for real, not proof."))
        elif make or model:
            info["has_camera"] = True
            sig.append(Signal("real", -0.5, "Camera make/model present", bits_text + ". Mild evidence (easy to fake)."))
        if sw and not hits:
            edited = bool(EDITORS.search(str(sw)))
            sig.append(Signal("info", 0, f"Software tag: {sw}",
                              "The image went through an editing program. That does not mean AI by itself." if edited
                              else "Recorded by the device or app that saved the file."))

    if kind == "video" and probe_tags:
        mk = {k: v for k, v in probe_tags.items() if k in ("encoder", "handler_name", "com.apple.quicktime.make", "com.apple.quicktime.model", "comment")}
        if mk:
            sig.append(Signal("info", 0, "Container tags", "; ".join(f"{k}: {v}" for k, v in mk.items()) + "."))
        if any(k.startswith("com.apple.quicktime.") for k in probe_tags):
            info["has_camera"] = True
            sig.append(Signal("real", -0.5, "Phone-camera tags in the video",
                              "Apple camera tags are present. Mild evidence (tags can be copied)."))

    if not sig:
        sig.append(Signal("info", 0, "No hidden data to read",
                          "No camera info, no AI tags, no Content Credentials. Social apps and screenshots strip this, and so do many AI workflows, so this is neutral."))

    strong = any(s.strong for s in sig)
    for s in sig:
        s.stage = "provenance"
    summary = ("The file itself names an AI tool or carries an AI label." if strong else
               "Content Credentials present." if c2pa else
               "Camera data present." if info["has_camera"] else
               "No provenance data found (neutral).")
    return StageResult("provenance", "done", summary, sig, extra=info)


def basic_info(path: str, head: bytes, kind: str) -> dict:
    import os

    d = {"kind": kind, "bytes": os.path.getsize(path)}
    if kind == "image":
        d["format"] = image_format(head)
    return d
