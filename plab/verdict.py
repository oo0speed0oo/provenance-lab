"""Combine evidence into a verdict that never claims more than the evidence supports.

Rules (kept deliberately simple so they can be argued about in pull requests):
  1. Provenance data inside the file that names an AI tool is the only thing that can be called confirmed.
  2. Pixel heuristics are weak and capped: on their own they can never reach "Leans AI".
  3. Trained detectors add evidence. Several that agree count for more than one. Disagreement is flagged.
"""
from __future__ import annotations

from .types import Signal, Vote

LEAN_AI, LEAN_REAL = 1.5, -1.2


def combine(signals: list[Signal], votes: list[Vote], kind: str = "image") -> dict:
    score = sum(s.w for s in signals)
    strong = [s for s in signals if s.strong]
    notes: list[str] = []

    ai_votes = sum(v.call == "ai" for v in votes)
    real_votes = sum(v.call == "real" for v in votes)
    disagreement = ai_votes > 0 and real_votes > 0

    if votes:
        wsum = sum(v.weight for v in votes) or 1.0
        mean_p = sum(v.p_ai * v.weight for v in votes) / wsum
        factor = 6.0 if len(votes) >= 2 else 4.0
        score += (mean_p - 0.5) * factor
        if len(votes) == 1:
            notes.append("Only one detector ran, so its vote counts for less.")
        if disagreement:
            notes.append("Detectors disagree. Older or narrowly trained models are the usual reason; treat the result as a hunch.")
    else:
        notes.append("No trained detectors ran. Pixel hints alone can never say 'AI'.")

    if kind == "video":
        notes.append("Video compression erases grain and many image detectors weren't trained on video frames, so video results carry extra doubt.")

    pos = min(0.96, max(0.04, 0.5 + score / 6))
    if strong:
        call, level = "ai", "confirmed"
        label, sub = "AI-made, and the file says so", "Provenance data inside the file names an AI tool. That is the strongest kind of evidence this tool can get."
        pos = 0.97
    elif score >= LEAN_AI:
        call, level = "ai", "leans"
        label = "Leans AI"
        sub = (f"{ai_votes} of {len(votes)} detectors flagged it, but nothing in the file proves it." if votes
               else "Only weak hints. Treat it as a hunch.")
    elif score <= LEAN_REAL:
        call, level = "real", "leans"
        label, sub = "Leans real", "Camera data and natural grain point to a real capture, but both can be faked."
    else:
        call, level = "unsure", "unsure"
        label, sub = "Can't tell", "Nothing in the file or pixels settles it. A modern AI image and a real photo can look identical to these tests."
    if disagreement and level == "leans":
        label += " (contested)"
    return {
        "call": call, "level": level, "label": label, "sub": sub, "score": round(score, 2), "pos": round(pos, 3),
        "strong": bool(strong), "ai_votes": ai_votes, "real_votes": real_votes, "total_votes": len(votes),
        "disagreement": disagreement, "notes": notes,
    }
