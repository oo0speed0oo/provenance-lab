"""A plain-words summary picture (PNG) or one-page PDF of a saved check, made to send to a friend.

It always says this is a hint, never proof, and it shows what the verdict rests on.
"""
from __future__ import annotations

import io
import os
import textwrap
import time

from PIL import Image, ImageDraw, ImageFont

from . import library

W = 1080
PAD = 56
INK, MUT, LINE = (22, 22, 29), (74, 74, 85), (214, 212, 203)
BG, CARD = (246, 245, 241), (255, 255, 255)
AI, REAL, SOFT = (179, 38, 30), (11, 110, 79), (237, 236, 230)

_FONT_DIRS = ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu", "/Library/Fonts", "/System/Library/Fonts/Supplemental", "C:/Windows/Fonts")


def _font(size: int, bold: bool = False):
    names = ("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf") if bold else ("DejaVuSans.ttf", "Arial.ttf", "arial.ttf")
    for d in _FONT_DIRS:
        for n in names:
            f = os.path.join(d, n)
            if os.path.isfile(f):
                try:
                    return ImageFont.truetype(f, size)
                except OSError:
                    pass
    return ImageFont.load_default(size=size)


def _ascii(s: str) -> str:
    """The built-in font has no Japanese or emoji glyphs, so anything else is dropped rather than drawn as boxes."""
    return "".join(c for c in s if 32 <= ord(c) < 127 or c in "·–—’‘“”…")


def _wrap(draw, text: str, font, width: int) -> list[str]:
    lines: list[str] = []
    for para in _ascii(text).split("\n"):
        cur = ""
        for word in para.split():
            t = (cur + " " + word).strip()
            if draw.textlength(t, font=font) <= width:
                cur = t
            else:
                if cur:
                    lines.append(cur)
                cur = word
        lines.append(cur)
    return lines


def _evidence(events: list[dict]) -> list[dict]:
    sigs = [s for e in events if e.get("type") == "stage_done" for s in (e.get("signals") or []) if s.get("dir") in ("ai", "real")]
    sigs.sort(key=lambda s: (not s.get("strong"), -abs(float(s.get("w", 0)))))
    return sigs[:5]


def render(item_id: str, fmt: str = "png") -> tuple[bytes, str, str]:
    """Return (bytes, media_type, file_extension)."""
    rep = library.load_report(item_id)
    item, events = rep["item"], rep["events"]
    verdict = next(e for e in events if e["type"] == "verdict")["verdict"]
    votes = [v for e in events if e.get("type") == "stage_done" for v in (e.get("votes") or [])]

    thumb_path, _ = library.file_path(item_id, "copy") if item["has_copy"] and item["kind"] == "image" else library.file_path(item_id, "thumb")
    photo = Image.open(thumb_path).convert("RGB")
    photo.thumbnail((W - 2 * PAD, 520), Image.LANCZOS)

    col = AI if verdict["call"] == "ai" else REAL if verdict["call"] == "real" else INK
    big, mid, small, tiny = _font(54, True), _font(26, True), _font(24), _font(20)
    measure = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    inner = W - 2 * PAD

    blocks: list = []   # (kind, payload)
    sub = _wrap(measure, verdict["sub"], small, inner)
    ev = _evidence(events)
    ev_lines = [(_wrap(measure, s["title"], mid, inner - 30), _wrap(measure, s["text"], small, inner - 30)[:3], s) for s in ev]
    notes = [_wrap(measure, n, tiny, inner)[:3] for n in (verdict.get("notes") or [])[:2]]
    foot = _wrap(measure, "This is a hint, not proof. Re-saved, screenshotted or social-media copies hide most evidence, and a modern AI image can look "
                 "like a real photo. Treat \"Can't tell\" as a real answer.", tiny, inner)

    h = PAD + 40 + 24 + photo.height + 30 + 70 + 14 + 30 * len(sub) + 36 + 18 + 60
    if votes:
        h += 44
    if ev_lines:
        h += 50 + sum(34 * len(t) + 30 * len(x) + 26 for t, x, _ in ev_lines)
    h += sum(24 * len(n) + 8 for n in notes) + 30 + 26 * len(foot) + 40 + PAD

    im = Image.new("RGB", (W, h), BG)
    d = ImageDraw.Draw(im)
    y = PAD
    d.text((PAD, y), "PROVENANCE LAB", font=tiny, fill=MUT)
    d.text((W - PAD, y), time.strftime("%b %d, %Y", time.localtime(item["saved"])), font=tiny, fill=MUT, anchor="ra")
    y += 40 + 24
    im.paste(photo, ((W - photo.width) // 2, y))
    d.rectangle((((W - photo.width) // 2) - 2, y - 2, ((W + photo.width) // 2) + 1, y + photo.height + 1), outline=LINE, width=2)
    y += photo.height + 30
    d.text((PAD, y), _ascii(verdict["label"]), font=big, fill=col)
    y += 70 + 14
    for line in sub:
        d.text((PAD, y), line, font=small, fill=MUT)
        y += 30
    y += 36
    # meter
    x0, x1 = PAD, W - PAD
    for i in range(x1 - x0):
        t = i / (x1 - x0)
        c = tuple(int(a + (b - a) * (t / 0.5)) for a, b in zip((11, 110, 79), (217, 215, 238))) if t < 0.5 else \
            tuple(int(a + (b - a) * ((t - 0.5) / 0.5)) for a, b in zip((217, 215, 238), (179, 38, 30)))
        d.line((x0 + i, y, x0 + i, y + 14), fill=c)
    mx = x0 + int((x1 - x0) * float(verdict["pos"]))
    d.rounded_rectangle((mx - 4, y - 6, mx + 4, y + 20), radius=3, fill=INK, outline=BG, width=2)
    y += 18
    d.text((x0, y + 8), "looks real", font=tiny, fill=MUT)
    d.text((x1, y + 8), "looks AI", font=tiny, fill=MUT, anchor="ra")
    y += 60
    if votes:
        a = sum(1 for v in votes if v.get("call") == "ai")
        d.text((PAD, y), f"{a} of {len(votes)} detector models say AI.", font=small, fill=INK)
        y += 44
    if ev_lines:
        d.text((PAD, y), "What it found", font=mid, fill=INK)
        y += 50
        for title, text, s in ev_lines:
            c = AI if s["dir"] == "ai" else REAL
            top = y
            for line in title:
                d.text((PAD + 30, y), line, font=mid, fill=INK)
                y += 34
            for line in text:
                d.text((PAD + 30, y), line, font=small, fill=MUT)
                y += 30
            d.rounded_rectangle((PAD, top, PAD + 8, y - 4), radius=4, fill=c)
            y += 26
    for n in notes:
        for line in n:
            d.text((PAD, y), line, font=tiny, fill=MUT)
            y += 24
        y += 8
    y += 30
    d.line((PAD, y - 14, W - PAD, y - 14), fill=LINE, width=2)
    for line in foot:
        d.text((PAD, y), line, font=tiny, fill=MUT)
        y += 26
    name = item["name"]
    if name and name == _ascii(name):
        d.text((PAD, y + 10), f"File: {name}", font=tiny, fill=MUT)

    if fmt == "pdf":
        buf = io.BytesIO()
        im.save(buf, "PDF", resolution=110)
        return buf.getvalue(), "application/pdf", "pdf"
    buf = io.BytesIO()
    im.save(buf, "PNG", optimize=True)
    return buf.getvalue(), "image/png", "png"
