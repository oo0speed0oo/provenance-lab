from __future__ import annotations

import base64
from dataclasses import dataclass, field


@dataclass
class Signal:
    """One piece of evidence. dir: 'ai' | 'real' | 'info'. w: signed weight (+ = AI)."""

    dir: str
    w: float
    title: str
    text: str
    strong: bool = False  # only provenance data inside the file may be strong
    stage: str = ""

    def to_dict(self) -> dict:
        return {"dir": self.dir, "w": self.w, "title": self.title, "text": self.text,
                "strong": self.strong, "stage": self.stage}


@dataclass
class Panel:
    id: str
    title: str
    tip: str
    png: bytes

    def to_dict(self) -> dict:
        return {"id": self.id, "title": self.title, "tip": self.tip,
                "png": "data:image/png;base64," + base64.b64encode(self.png).decode()}


@dataclass
class Vote:
    """One detector's opinion. p_ai in 0..1."""

    detector: str
    name: str
    p_ai: float
    weight: float = 1.0
    license: str = "unverified"
    note: str = ""
    frames: int = 1

    @property
    def call(self) -> str:
        return "ai" if self.p_ai >= 0.6 else "real" if self.p_ai <= 0.4 else "unsure"

    def to_dict(self) -> dict:
        return {"detector": self.detector, "name": self.name, "p_ai": round(self.p_ai, 3),
                "call": self.call, "weight": self.weight, "license": self.license,
                "note": self.note, "frames": self.frames}


@dataclass
class StageResult:
    id: str
    status: str = "done"  # done | skipped | error
    summary: str = ""
    signals: list[Signal] = field(default_factory=list)
    panels: list[Panel] = field(default_factory=list)
    votes: list[Vote] = field(default_factory=list)
    extra: dict = field(default_factory=dict)
