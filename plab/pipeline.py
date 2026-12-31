"""The pipeline: runs the stages one after another and yields events as each one finishes."""
from __future__ import annotations

import time
from typing import Iterator

import numpy as np

from . import media, settings, verdict
from .stages import classic, detectors, provenance, video
from .types import Signal, StageResult, Vote

STAGES = {
    "provenance": ("Provenance", "File markers (C2PA, AI tags) · EXIF / container tags · c2patool if installed"),
    "video": ("Video analysis", "ffprobe · OpenCV frame sampling · per-frame measurements"),
    "classic": ("Classic forensics", "OpenCV · NumPy FFT · re-save error · 25-tile grids"),
    "detectors": ("Trained AI detectors", "Plugins from detectors.yaml (none enabled by default)"),
    "localization": ("Edit localization", "Plugin slot for TruFor-style models (none installed yet)"),
    "verdict": ("Verdict", "Provenance outranks everything"),
}
PLAN = {
    "image": ["provenance", "classic", "detectors", "localization", "verdict"],
    "video": ["provenance", "video", "classic", "detectors", "localization", "verdict"],
}


def _stage_event(res: StageResult, ms: int) -> dict:
    return {"type": "stage_done", "id": res.id, "status": res.status, "summary": res.summary, "ms": ms,
            "signals": [s.to_dict() for s in res.signals], "panels": [p.to_dict() for p in res.panels],
            "votes": [v.to_dict() for v in res.votes], "extra": res.extra}


def run(path: str, detector_list=None) -> Iterator[dict]:
    t0 = time.time()
    with open(path, "rb") as f:
        head = f.read(64)
    kind = media.sniff(head)
    if kind == "unsupported-image":
        yield {"type": "error", "message": "HEIC/AVIF photos can't be opened on this machine yet. Export it as JPG or PNG first, or install support with:  pip install pillow-heif"}
        return
    if kind not in ("image", "video"):
        yield {"type": "error", "message": "That doesn't look like an image or video file we can read (JPG, PNG, WebP, MP4, MOV, WebM)."}
        return

    import os
    file_info = {"kind": kind, "bytes": os.path.getsize(path), "format": media.image_format(head) if kind == "image" else "video"}
    plan = PLAN[kind]
    yield {"type": "plan", "file": file_info, "stages": [{"id": i, "name": STAGES[i][0], "tools": STAGES[i][1]} for i in plan]}

    all_signals: list[Signal] = []
    votes: list[Vote] = []
    ctx: dict = {"has_camera": False, "rgb": None, "frames": [], "idxs": [], "probe": {}, "cropped": False, "orig": (0, 0)}
    timings: dict[str, int] = {}

    def do(stage_id: str, fn) -> Iterator[dict]:
        yield {"type": "stage_start", "id": stage_id, "name": STAGES[stage_id][0]}
        t = time.time()
        try:
            res: StageResult = fn()
        except Exception as e:  # one broken stage must not sink the report
            res = StageResult(stage_id, "error", f"This stage failed: {type(e).__name__}: {e}"[:300])
        ms = int((time.time() - t) * 1000)
        timings[stage_id] = ms
        all_signals.extend(res.signals)
        votes.extend(res.votes)
        yield _stage_event(res, ms)

    # ---- provenance ----
    def prov():
        if kind == "video":
            ctx["probe"] = video.probe(path)
        r = provenance.run(path, kind, video.tags(ctx["probe"]) if kind == "video" else None)
        ctx["has_camera"] = r.extra.get("has_camera", False)
        return r
    yield from do("provenance", prov)

    # ---- video ----
    if kind == "video":
        def vid():
            ctx["frames"], ctx["idxs"] = video.sample_frames(path)
            return video.run(path, ctx["probe"], ctx["frames"], ctx["idxs"])
        yield from do("video", vid)

    # ---- classic ----
    def cls():
        if kind == "image":
            rgb = media.load_rgb(path)
            ctx["orig"] = (rgb.shape[1], rgb.shape[0])
            crop, cropped = media.analysis_crop(rgb)
            ctx["rgb"], ctx["cropped"] = crop, cropped
            ctx["frames"] = [crop]
        else:
            if not ctx["frames"]:
                return StageResult("classic", "skipped", "No decodable frames, so the image checks were skipped.")
            mid = ctx["frames"][len(ctx["frames"]) // 2]
            ctx["rgb"] = mid
            ctx["orig"] = (mid.shape[1], mid.shape[0])
        return classic.run(ctx["rgb"], ctx["orig"], ctx["has_camera"], ctx["cropped"])
    yield from do("classic", cls)

    # ---- detectors ----
    def det():
        frames = ctx["frames"][:: max(1, len(ctx["frames"]) // settings.detector_frames())] if kind == "video" else ctx["frames"]
        if not frames:
            return StageResult("detectors", "skipped", "No frames to examine.")
        return detectors.run(frames, detector_list)
    yield from do("detectors", det)

    # ---- localization (plugin slot) ----
    yield from do("localization", lambda: StageResult(
        "localization", "skipped",
        "No edit-localization model is installed. This slot is reserved for TruFor-style models once a license is confirmed."))

    # ---- verdict ----
    yield {"type": "stage_start", "id": "verdict", "name": "Verdict"}
    v = verdict.combine(all_signals, votes, kind)
    timings["verdict"] = 0
    yield {"type": "stage_done", "id": "verdict", "status": "done", "summary": v["label"], "ms": 0, "signals": [], "panels": [], "votes": [], "extra": {}}
    yield {"type": "verdict", "verdict": v, "file": file_info, "total_ms": int((time.time() - t0) * 1000),
           "dims": f"{ctx['orig'][0]}x{ctx['orig'][1]}", "cropped": ctx["cropped"]}
