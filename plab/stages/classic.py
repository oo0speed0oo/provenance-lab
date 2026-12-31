"""Stage 2: classic image forensics (edges, noise, frequency, re-save error, tile grids).

These are measurement and visualisation tools. They are good at showing *where* something looks odd
and weak at proving *AI*. Pixel signals here are deliberately capped so they can never reach
"AI" on their own.
"""
from __future__ import annotations

import cv2
import numpy as np

from .. import settings
from ..types import Panel, Signal, StageResult

AI_SIZES = {
    (512, 512), (768, 768), (1024, 1024), (1536, 1536), (2048, 2048), (1024, 1536), (1536, 1024),
    (1024, 1792), (1792, 1024), (832, 1216), (1216, 832), (896, 1152), (1152, 896), (1344, 768),
    (768, 1344), (1664, 928), (928, 1664),
}


# ---------- measurements ----------
def to_gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)


def sobel(g):
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))


def laplace(g):
    return np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=1))


def resid(g):
    return g - cv2.blur(g, (3, 3))


def norm01(a, p=99.5):
    m = float(np.percentile(a, p))
    return np.clip(a / (m + 1e-6), 0, 1)


def fft_display(g):
    h, w = g.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    f = np.fft.fftshift(np.fft.fft2((g - g.mean()) * win))
    L = np.log(np.abs(f) + 1e-3)
    m, s = L.mean(), L.std() or 1.0
    return np.clip((L - (m - 1.5 * s)) / (4.5 * s), 0, 1)


def spectrum(g):
    """Centre crop FFT with a count of isolated peaks above the radial average."""
    h, w = g.shape
    N = 256
    while N > min(h, w):
        N //= 2
    if N < 64:
        return None
    y0, x0 = (h - N) // 2, (w - N) // 2
    c = g[y0:y0 + N, x0:x0 + N]
    win = np.hanning(N).astype(np.float32)
    f = np.fft.fftshift(np.fft.fft2((c - c.mean()) * np.outer(win, win)))
    L = np.log(np.abs(f) + 1e-3)
    yy, xx = np.mgrid[0:N, 0:N]
    dx, dy = xx - N // 2, yy - N // 2
    r = np.hypot(dx, dy)
    ri = np.rint(r).astype(int)
    R = N // 2
    sums = np.bincount(ri.ravel(), weights=L.ravel(), minlength=R + 2)
    cnt = np.bincount(ri.ravel(), minlength=R + 2)
    avg = sums / np.maximum(cnt, 1)
    res = L - avg[np.clip(ri, 0, R + 1)]
    mask = (ri <= R) & (r >= N * 0.1) & (r <= N * 0.47) & (np.abs(dx) > 2) & (np.abs(dy) > 2) & (res > 2.6)
    ys, xs = np.nonzero(mask)
    spikes = sorted(zip(xs.tolist(), ys.tolist(), res[mask].tolist()), key=lambda t: -t[2])
    return {"N": N, "disp": fft_display(c), "spikes": spikes, "count": len(spikes)}


def noise_stats(r, G=8):
    h, w = r.shape
    cw, ch = w / G, h / G
    P = int(min(64, cw, ch))
    if P < 8:
        return None
    cells = []
    for gy in range(G):
        for gx in range(G):
            cx, cy = int((gx + .5) * cw), int((gy + .5) * ch)
            x0, y0 = cx - P // 2, cy - P // 2
            patch = r[y0 + 1:y0 + P - 1, x0 + 1:x0 + P - 1]
            cells.append(float(patch.std()))
    s = sorted(cells)
    return {"G": G, "cells": cells, "floor": s[int(len(s) * .1)], "median": s[len(s) // 2]}


def ela(rgb, q=90):
    ok, buf = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])
    dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1]
    return np.abs(rgb.astype(np.float32) - dec.astype(np.float32)).max(2)


def cell_cv(a, G=8):
    h, w = a.shape
    ch, cw = h // G, w // G
    if ch < 1 or cw < 1:
        return 0.0
    v = a[:ch * G, :cw * G].reshape(G, ch, G, cw).mean(axis=(1, 3)).ravel()
    return float(v.std() / v.mean()) if v.mean() else 0.0


# ---------- rendering ----------
def _png(rgb_u8: np.ndarray) -> bytes:
    return cv2.imencode(".png", rgb_u8[..., ::-1])[1].tobytes()


def _gray_png(a01):
    g = (np.clip(a01, 0, 1) * 255).astype(np.uint8)
    return _png(np.stack([g, g, g], -1))


def _cmap_png(a01, cmap):
    c = cv2.applyColorMap((np.clip(a01, 0, 1) * 255).astype(np.uint8), cmap)
    return _png(c[..., ::-1])


def _grid_overlay(rgb):
    out = rgb.copy()
    h, w = out.shape[:2]
    th, tw = h // 5, w // 5
    lw = max(1, w // 300)
    for i in range(1, 5):
        cv2.line(out, (i * tw, 0), (i * tw, h), (255, 40, 60), lw)
        cv2.line(out, (0, i * th), (w, i * th), (255, 40, 60), lw)
    fs = max(0.35, w / 1300)
    for r in range(5):
        for c in range(5):
            cv2.rectangle(out, (c * tw + 3, r * th + 3), (c * tw + 3 + int(38 * fs * 2), r * th + 3 + int(16 * fs * 2)), (120, 0, 10), -1)
            cv2.putText(out, f"#{r * 5 + c + 1}", (c * tw + 6, r * th + 3 + int(13 * fs * 2)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _tile_sheet(tiles, T=120, pad=4):
    S = np.full((5 * T + 6 * pad,) * 2 + (3,), 14, np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, 5)
        im = cv2.resize((np.clip(t, 0, 1) * 255).astype(np.uint8), (T, T), interpolation=cv2.INTER_AREA)
        y, x = pad + r * (T + pad), pad + c * (T + pad)
        S[y:y + T, x:x + T] = im[..., None]
        cv2.putText(S, f"#{i + 1}", (x + 4, y + 14), cv2.FONT_HERSHEY_SIMPLEX, .42, (235, 235, 235), 1, cv2.LINE_AA)
    return S


def _tiles(a, fn=lambda t: t):
    h, w = a.shape[:2]
    th, tw = h // 5, w // 5
    return [fn(a[r * th:(r + 1) * th, c * tw:(c + 1) * tw]) for r in range(5) for c in range(5)]


def _tile_fft(t):
    s = min(t.shape[:2])
    return fft_display(t[:s, :s])


def _grain_grid(rgb, ns):
    h, w = rgb.shape[:2]
    cells = np.array(ns["cells"])
    rg = float(cells.max() - cells.min()) or 1.0
    t = ((cells - cells.min()) / rg).reshape(ns["G"], ns["G"])
    heat = cv2.applyColorMap((cv2.resize(t, (w, h), interpolation=cv2.INTER_NEAREST) * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    out = cv2.addWeighted(rgb, 0.45, heat, 0.55, 0)
    for i in range(1, ns["G"]):
        cv2.line(out, (int(i * w / ns["G"]), 0), (int(i * w / ns["G"]), h), (255, 255, 255), 1)
        cv2.line(out, (0, int(i * h / ns["G"])), (w, int(i * h / ns["G"])), (255, 255, 255), 1)
    return out


# ---------- the stage ----------
def run(rgb: np.ndarray, orig_size: tuple[int, int], has_camera: bool, cropped: bool) -> StageResult:
    g = to_gray(rgb)
    h, w = g.shape
    sob, lap, r = sobel(g), laplace(g), resid(g)
    ns = noise_stats(r)
    sp = spectrum(g)
    e = ela(rgb)
    cv_ela = cell_cv(e)

    P: list[Panel] = []
    P.append(Panel("orig", "Pixels analysed",
                   "The exact pixels the other panels are built from." + (" Large image: a native-resolution centre crop is analysed." if cropped else ""), _png(rgb)))
    P.append(Panel("edges", "Edge map", "Where brightness changes sharply. Look for melted, doubled or oddly smooth outlines (hair, fingers, text).", _gray_png(norm01(sob))))
    P.append(Panel("detail", "Fine detail", "Tiny texture everywhere? Real skin, fabric and leaves are busy. Smooth areas next to over-sharp ones deserve a look.", _cmap_png(norm01(lap), cv2.COLORMAP_BONE)))
    sd = float(r.std()) or 1.0
    P.append(Panel("noise", "Noise residual", "The image minus a blurred copy: leftover grain. Real grain looks similar everywhere; patches that differ may be edited; plain gray can be AI or heavy denoising.",
                   _gray_png(0.5 + np.clip(r / (4 * sd), -1, 1) * 0.5)))
    P.append(Panel("ela", "Re-save error (ELA)", "Re-saves as JPEG and shows what changed. A patch unlike its surroundings can mean an edit. A tampering tool, not an AI detector.",
                   _cmap_png(norm01(e), cv2.COLORMAP_INFERNO)))
    P.append(Panel("gradmap", "Color-mapped gradient", "Edge strength on a purple-to-yellow scale so small differences are easier to see. Look for regions whose texture doesn't match the rest.",
                   _cmap_png(norm01(np.log1p(sobel(cv2.GaussianBlur(g, (0, 0), 1.0)))), cv2.COLORMAP_VIRIDIS)))
    if sp:
        N = sp["N"]
        fc = cv2.applyColorMap((sp["disp"] * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1].copy()
        for x, y, _ in sp["spikes"][:40]:
            cv2.circle(fc, (x, y), 5, (255, 45, 85), 1, cv2.LINE_AA)
        P.append(Panel("fft", "Frequency map (FFT)", "Bright center = coarse shapes; outward = fine detail. Grid-like dots (red circles) can hint at resizing or generator patterns. Camera JPEGs make some too.", _png(fc)))
    if ns:
        P.append(Panel("grain", "Grain grid", "Each square's grain level (blue = quiet, red = busy). Look for a square whose grain doesn't match similar areas nearby.", _png(_grain_grid(rgb, ns))))
    if settings.power():
        tiles = []
        for q in (95, 85, 70):
            e_q = norm01(ela(rgb, q))
            s = min(1.0, 800 / max(h, w))
            if s < 1:
                e_q = cv2.resize(e_q, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            tiles.append((cv2.applyColorMap((e_q * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1]))
        P.append(Panel("elamulti", "Re-save error at 3 qualities (95 / 85 / 70)", "The same re-save test at three JPEG qualities, side by side. An edited patch often stands out at one quality and vanishes at another; honest areas change together.", _png(np.hstack(tiles))))
    if min(h, w) >= 150:
        P.append(Panel("grid", "25-tile grid", "The image cut into 25 numbered squares. The same measurement runs on each so you can compare neighbours.", _png(_grid_overlay(rgb))))
        P.append(Panel("edgetiles", "Edge tiles #1-#25", "Edge map of each tile. Tiles of similar content (sky, wall, ground) should behave alike; one that doesn't is worth a look.", _png(_tile_sheet(_tiles(norm01(sob))))))
        P.append(Panel("ffttiles", "Frequency tiles #1-#25", "Frequency map per tile. Neighbouring tiles of the same material should look alike; an odd ring or lattice in one tile is the clue.", _png(_tile_sheet(_tiles(g, _tile_fft)))))

    sig: list[Signal] = []
    if ns:
        f = ns["floor"]
        if f < 0.5:
            sig.append(Signal("ai", 0.6, "Almost no grain", f"The quietest patches have a noise level of {f:.2f} (scale 0-255). Camera photos usually show some grain; AI images, strong denoising and screenshots can be this smooth. Weak hint."))
        elif 1 <= f <= 12:
            sig.append(Signal("real", -0.4, "Grain-like noise present", f"Quiet patches still carry fine noise (level {f:.2f}), the way sensors do. Some AI images add fake grain, so this is weak."))
        else:
            sig.append(Signal("info", 0, "Noise level", f"Quietest patches measure {f:.2f} on a 0-255 scale. Not distinctive either way."))
    ow, oh = orig_size
    if not has_camera and ((ow, oh) in AI_SIZES or (oh, ow) in AI_SIZES):
        sig.append(Signal("ai", 0.5, "Typical AI output size", f"At {ow}x{oh} this matches sizes many image generators produce, and there is no camera data. Many ordinary images share these sizes, so it is very weak."))
    if sp and sp["count"] >= 10:
        sig.append(Signal("info", 0, "Regular dots in the frequency map", f"The frequency panel shows {sp['count']} isolated bright points (circled in red). Repeating patterns come from resizing, JPEG compression and some generators. Shown for curiosity, not scored."))
    if cv_ela > 0.9:
        sig.append(Signal("info", 0, "Uneven re-save response", "Some areas react to re-saving very differently from others. That can mean an edit or paste, but plain texture differences cause it too. Not scored, and not an AI test."))
    for s in sig:
        s.stage = "classic"
    metrics = {"noise_floor": ns["floor"] if ns else None, "spikes": sp["count"] if sp else None, "ela_cv": round(cv_ela, 3)}
    leaning = "No strong pixel-level signal" if not any(s.dir != "info" for s in sig) else "Weak pixel hints only"
    return StageResult("classic", "done", f"{len(P)} panels. {leaning}.", sig, P, extra=metrics)
