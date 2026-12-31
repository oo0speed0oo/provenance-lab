"""Video stage: container facts, evenly sampled frames, per-frame measurements and a temporal view.

Honest scope: video compression (H.264/H.265) erases most grain, so these measurements are weaker than
the image ones. What this stage reliably gives you is (a) container/provenance facts and (b) frames to
feed the image pipeline and detectors.
"""
from __future__ import annotations

import json
import subprocess

import cv2
import numpy as np

from ..types import Panel, Signal, StageResult
from .. import settings
from . import classic



def probe(path: str) -> dict:
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path],
                             capture_output=True, text=True, timeout=30)
        return json.loads(out.stdout or "{}")
    except Exception:
        return {}


def tags(info: dict) -> dict:
    t = {}
    for blob in [info.get("format", {})] + info.get("streams", []):
        for k, v in (blob.get("tags") or {}).items():
            t[str(k).lower()] = v
    return t


def summarize(info: dict) -> dict:
    v = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), {})
    fmt = info.get("format", {})
    num, _, den = str(v.get("avg_frame_rate", "0/1")).partition("/")
    try:
        fps = float(num) / float(den or 1)
    except Exception:
        fps = 0.0
    dur = float(fmt.get("duration") or v.get("duration") or 0)
    return {"width": v.get("width"), "height": v.get("height"), "codec": v.get("codec_name"), "fps": round(fps, 2),
            "duration": round(dur, 2), "has_audio": any(s.get("codec_type") == "audio" for s in info.get("streams", []))}


def sample_frames(path: str, n: int | None = None):
    n = n or settings.frames()
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return [], []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames, idxs = [], []

    def push(bgr, i):
        h, w = bgr.shape[:2]
        s = settings.frame_max_side() / max(h, w)
        if s < 1:
            bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        frames.append(bgr[..., ::-1].copy())
        idxs.append(i)

    if total > n:
        for i in np.linspace(0, total - 1, n).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, f = cap.read()
            if ok:
                push(f, int(i))
    if len(frames) < min(n, 3):  # seek failed or tiny clip: read sequentially
        cap.release()
        cap = cv2.VideoCapture(path)
        allf, i = [], 0
        while len(allf) < 900:
            ok, f = cap.read()
            if not ok:
                break
            allf.append((i, f))
            i += 1
        frames, idxs = [], []
        step = max(1, len(allf) // n)
        for i, f in allf[::step][:n]:
            push(f, i)
    cap.release()
    return frames, idxs


def temporal_flow(path: str, pairs: int | None = None):
    """Optical flow between consecutive frames, then warp each frame back and measure what flow can't explain.

    Real camera footage is mostly explained by motion. Morphing, flicker and re-drawn detail show up as
    warp error that motion can't account for. This is a hint for you to look at, never scored.
    """
    pairs = pairs or settings.flow_pairs()
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total > pairs + 2:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total // 2 - pairs // 2))
    grays = []
    for _ in range(pairs + 1):
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        s = 480 / max(h, w)
        if s < 1:
            f = cv2.resize(f, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        grays.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    cap.release()
    if len(grays) < 4:
        return None
    errs, mags, mid = [], [], None
    h, w = grays[0].shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    for i, (a, b) in enumerate(zip(grays, grays[1:])):
        flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        warped = cv2.remap(b, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        errs.append(float(np.abs(warped.astype(np.float32) - a.astype(np.float32)).mean()))
        mag = np.hypot(flow[..., 0], flow[..., 1])
        mags.append(float(mag.mean()))
        if i == len(grays) // 2 - 1 or mid is None:
            mid = mag
    return {"errs": errs, "mags": mags, "mid": mid}


def _chart(series: dict[str, list[float]], W=720, H=240) -> np.ndarray:
    img = np.full((H, W, 3), 250, np.uint8)
    cols = {"grain": (60, 76, 214), "sharpness": (11, 110, 79), "warp error": (160, 60, 180), "motion": (200, 120, 20)}
    for name, ys in series.items():
        a = np.array(ys, float)
        if len(a) < 2:
            continue
        lo, hi = a.min(), a.max()
        pts = [(int(30 + i * (W - 60) / (len(a) - 1)), int(H - 40 - (v - lo) / ((hi - lo) or 1) * (H - 80))) for i, v in enumerate(a)]
        cv2.polylines(img, [np.array(pts)], False, cols.get(name, (0, 0, 0)), 2, cv2.LINE_AA)
    y = 22
    for name in series:
        cv2.putText(img, name + " (per sampled frame, each scaled to its own range)", (30, y), cv2.FONT_HERSHEY_SIMPLEX, .5, cols.get(name, (0, 0, 0)), 1, cv2.LINE_AA)
        y += 20
    cv2.putText(img, "start", (30, H - 12), cv2.FONT_HERSHEY_SIMPLEX, .45, (80, 80, 80), 1, cv2.LINE_AA)
    cv2.putText(img, "end", (W - 60, H - 12), cv2.FONT_HERSHEY_SIMPLEX, .45, (80, 80, 80), 1, cv2.LINE_AA)
    return img


def _contact(frames, cols=4, rows=2, T=240) -> np.ndarray:
    pick = np.linspace(0, len(frames) - 1, min(len(frames), cols * rows)).astype(int)
    h = int(T * 9 / 16) if frames[0].shape[1] >= frames[0].shape[0] else T
    w = T if frames[0].shape[1] >= frames[0].shape[0] else int(T * 9 / 16)
    S = np.full((rows * h + (rows + 1) * 4, cols * w + (cols + 1) * 4, 3), 14, np.uint8)
    for k, i in enumerate(pick):
        r, c = divmod(k, cols)
        S[4 + r * (h + 4):4 + r * (h + 4) + h, 4 + c * (w + 4):4 + c * (w + 4) + w] = cv2.resize(frames[i], (w, h), interpolation=cv2.INTER_AREA)
    return S


def run(path: str, info: dict, frames: list[np.ndarray], idxs: list[int]) -> StageResult:
    meta = summarize(info)
    sig: list[Signal] = []
    if not frames:
        return StageResult("video", "error", "Couldn't decode any frames from this video.", extra={"meta": meta})

    sharp, floor = [], []
    for f in frames:
        g = classic.to_gray(f)
        sharp.append(float(cv2.Laplacian(g, cv2.CV_32F).var()))
        ns = classic.noise_stats(classic.resid(g), G=6)
        floor.append(ns["floor"] if ns else 0.0)
    med_floor = float(np.median(floor))
    cv_sharp = float(np.std(sharp) / (np.mean(sharp) or 1))

    sig.append(Signal("info", 0, "Video facts",
                      f"{meta['width']}x{meta['height']}, {meta['fps']} fps, {meta['duration']} s, codec {meta['codec']}, audio {'yes' if meta['has_audio'] else 'no'}. {len(frames)} frames sampled evenly."))
    if med_floor < 0.3:
        sig.append(Signal("ai", 0.3, "Very clean frames", f"Median grain level across sampled frames is {med_floor:.2f}. Video compression and AI video both produce clean frames, so this is a very weak hint."))
    else:
        sig.append(Signal("info", 0, "Grain across frames", f"Median grain level {med_floor:.2f} (0-255 scale), varying {cv_sharp * 100:.0f}% in sharpness between sampled frames. Not distinctive either way."))
    for s in sig:
        s.stage = "video"

    flow = temporal_flow(path)
    flow_panels = []
    if flow:
        me = float(np.median(flow["errs"]))
        cv_e = float(np.std(flow["errs"]) / (np.mean(flow["errs"]) or 1))
        sig.append(Signal("info", 0, "Motion consistency",
                          f"Across {len(flow['errs'])} consecutive frame pairs, optical flow explains the motion with a typical leftover error of {me:.2f} (0-255 scale), varying {cv_e * 100:.0f}% between pairs. "
                          "Big jumps with little motion can mean flicker or morphing, but cuts and fast action cause them too. Shown for you to look at, not scored.", stage="video"))
        m = flow["mid"]
        heat = cv2.applyColorMap((np.clip(m / (np.percentile(m, 99.5) + 1e-6), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1]
        flow_panels = [
            Panel("flow", "Motion map", "How far each pixel moved between two consecutive frames (bright = more). Real motion follows objects; smeared or boiling motion in flat areas is worth a look.", classic._png(np.ascontiguousarray(heat))),
            Panel("warperr", "Motion vs. unexplained change", "Orange: how much moved. Purple: change that motion could NOT explain, per frame pair. Spikes in purple with little orange can mean flicker or morphing.",
                  classic._png(_chart({"motion": flow["mags"], "warp error": flow["errs"]}))),
        ]

    panels = [
        Panel("frames", "Sampled frames", "Frames spread evenly through the clip. Scrub through them for objects that change shape, text that morphs, or hands and faces that drift.", classic._png(_contact(frames))),
        Panel("temporal", "Grain and sharpness over time", "Sudden jumps can be scene cuts or edits. Steady lines are normal. Neither proves anything alone.", classic._png(_chart({"grain": floor, "sharpness": sharp}))),
    ] + flow_panels
    return StageResult("video", "done", f"{meta['duration']} s clip, {len(frames)} frames sampled.", sig, panels,
                       extra={"meta": meta, "median_floor": round(med_floor, 3)})
