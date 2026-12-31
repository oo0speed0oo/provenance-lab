"""Stage 3: trained AI-image detectors, loaded as plugins from detectors.yaml.

Nothing is enabled by default. Model weights are big downloads with their own licenses; read
DETECTORS.md, verify each license for *your* use, then set `enabled: true`.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import yaml

from ..types import StageResult, Vote

AI_LABEL = re.compile(r"\b(ai|fake|artificial|synthetic|generated|gen|deepfake|sd|diffusion)\b", re.I)
REAL_LABEL = re.compile(r"\b(real|human|natural|authentic|genuine|photo|camera)\b", re.I)


class Detector:
    id = "base"
    name = "base"
    license = "unverified"
    weight = 1.0
    note = ""

    def predict(self, rgb: np.ndarray) -> float:  # probability the image is AI, 0..1
        raise NotImplementedError


class StubDetector(Detector):
    """Fixed answer. Used by tests and demos; never enabled by default."""

    def __init__(self, cfg):
        self.id, self.name = cfg["id"], cfg.get("name", cfg["id"])
        self.license, self.weight = cfg.get("license", "n/a"), float(cfg.get("weight", 1))
        self.value = float(cfg.get("value", 0.5))
        self.note = cfg.get("note", "stub")

    def predict(self, rgb):
        return self.value


class HFDetector(Detector):
    """Any Hugging Face image-classification model whose labels say AI/real."""

    def __init__(self, cfg):
        self.id, self.name = cfg["id"], cfg.get("name", cfg["id"])
        self.license, self.weight = cfg.get("license", "unverified"), float(cfg.get("weight", 1))
        self.model_id = cfg["model"]
        self.note = cfg.get("note", "")
        self.ai_labels = [s.lower() for s in cfg.get("ai_labels", [])]
        self._pipe = None

    def _load(self):
        if self._pipe is None:
            try:
                from transformers import pipeline
            except ImportError as e:  # pragma: no cover
                raise RuntimeError("Install model extras: pip install '.[models]'") from e
            self._pipe = pipeline("image-classification", model=self.model_id, top_k=None)
        return self._pipe

    def predict(self, rgb):
        from PIL import Image

        out = self._load()(Image.fromarray(rgb))
        ai = real = 0.0
        for o in out:
            lab = str(o["label"]).lower()
            if self.ai_labels:
                is_ai = lab in self.ai_labels
            else:
                is_ai = bool(AI_LABEL.search(lab)) and not REAL_LABEL.search(lab)
            if is_ai:
                ai += o["score"]
            else:
                real += o["score"]
        tot = ai + real
        return ai / tot if tot else 0.5


KINDS = {"stub": StubDetector, "hf": HFDetector}


def config_path() -> Path:
    return Path(os.environ.get("PLAB_DETECTORS", Path(__file__).resolve().parents[2] / "detectors.yaml"))


def load_config(path: Path | None = None) -> list[dict]:
    p = path or config_path()
    if not p.exists():
        return []
    return (yaml.safe_load(p.read_text()) or {}).get("detectors", [])


def load_enabled(path: Path | None = None) -> list[Detector]:
    out = []
    for cfg in load_config(path):
        if cfg.get("enabled") and cfg.get("kind") in KINDS:
            out.append(KINDS[cfg["kind"]](cfg))
    return out


def run(frames: list[np.ndarray], detectors: list[Detector] | None = None) -> StageResult:
    """frames: one image, or several sampled video frames."""
    dets = load_enabled() if detectors is None else detectors
    if not dets:
        return StageResult("detectors", "skipped",
                           "No AI-detector models are enabled. Provenance and pixel checks still ran. See DETECTORS.md to enable models.")
    votes: list[Vote] = []
    errors = []
    for d in dets:
        try:
            ps = [d.predict(f) for f in frames]
            votes.append(Vote(d.id, d.name, float(np.mean(ps)), d.weight, d.license, d.note, len(ps)))
        except Exception as e:  # a broken model must never break the whole report
            errors.append(f"{d.name}: {type(e).__name__}: {e}")
    if not votes:
        return StageResult("detectors", "error", "Every enabled detector failed to run. " + " | ".join(errors)[:300], extra={"errors": errors})
    ai = sum(v.call == "ai" for v in votes)
    real = sum(v.call == "real" for v in votes)
    summary = f"{ai} of {len(votes)} detectors say AI, {real} say real."
    if errors:
        summary += f" {len(errors)} failed to run."
    return StageResult("detectors", "done", summary, votes=votes, extra={"errors": errors})
