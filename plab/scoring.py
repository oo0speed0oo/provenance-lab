"""Score the tool against examples you already know the answer for.

Put known-real files in   FOLDER/real/   and known-AI files in   FOLDER/ai/ .
Then run:  plab score FOLDER
You get a CSV of every file plus a plain-words summary: how often it was right, wrong, or said "can't tell".
Use it to compare settings (for example, with and without detector models) on YOUR kind of images.
"""
from __future__ import annotations

import csv
import os
import time
from typing import Callable

from . import pipeline

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}
VIDEO_EXT = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}
COLUMNS = ["file", "truth", "kind", "call", "level", "label", "score", "ai_votes", "real_votes", "seconds", "error"]


def collect(root: str) -> list[tuple[str, str]]:
    """Return [(path, 'real'|'ai')]. Raises ValueError with a plain message if the folders are missing."""
    root = os.path.abspath(root)
    out: list[tuple[str, str]] = []
    for truth in ("real", "ai"):
        d = os.path.join(root, truth)
        if not os.path.isdir(d):
            raise ValueError(f"Missing folder: {d}\nMake two folders named 'real' and 'ai' inside {root} and put your example files in them.")
        for dirpath, _, names in os.walk(d):
            for n in sorted(names):
                if os.path.splitext(n)[1].lower() in IMAGE_EXT | VIDEO_EXT:
                    out.append((os.path.join(dirpath, n), truth))
    if not out:
        raise ValueError(f"No images or videos found in {root}/real or {root}/ai.")
    return out


def auc(real_scores: list[float], ai_scores: list[float]) -> float | None:
    """Chance that a random AI file scores higher than a random real file (0.5 = coin flip, 1.0 = perfect)."""
    if not real_scores or not ai_scores:
        return None
    wins = 0.0
    for a in ai_scores:
        for r in real_scores:
            wins += 1.0 if a > r else 0.5 if a == r else 0.0
    return wins / (len(ai_scores) * len(real_scores))


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if not r.get("error") and r.get("call")]
    real = [r for r in ok if r["truth"] == "real"]
    ai = [r for r in ok if r["truth"] == "ai"]

    def count(rs, call):
        return sum(1 for r in rs if r["call"] == call)

    right = count(real, "real") + count(ai, "ai")
    wrong = count(real, "ai") + count(ai, "real")
    unsure = count(real, "unsure") + count(ai, "unsure")
    decided = right + wrong
    return {
        "files": len(rows), "errors": len(rows) - len(ok), "real_n": len(real), "ai_n": len(ai),
        "right": right, "wrong": wrong, "unsure": unsure,
        "accuracy_when_it_calls": (right / decided) if decided else None,
        "calls_made": (decided / len(ok)) if ok else None,
        "false_alarms": count(real, "ai"),           # real files called AI
        "misses": count(ai, "real"),                 # AI files called real
        "ai_caught": count(ai, "ai"),
        "real_cleared": count(real, "real"),
        "auc": auc([float(r["score"]) for r in real], [float(r["score"]) for r in ai]),
    }


def report(s: dict) -> str:
    pct = lambda x: "n/a" if x is None else f"{x * 100:.0f}%"
    L = [f"Files scored: {s['files']}  ({s['real_n']} real, {s['ai_n']} AI, {s['errors']} could not be read)", ""]
    L.append(f"It gave an answer for {pct(s['calls_made'])} of files and said \"can't tell\" for {s['unsure']}.")
    L.append(f"When it gave an answer it was right {pct(s['accuracy_when_it_calls'])} of the time ({s['right']} right, {s['wrong']} wrong).")
    L.append(f"  AI files caught: {s['ai_caught']} of {s['ai_n']}   |   missed (called real): {s['misses']}")
    L.append(f"  Real files cleared: {s['real_cleared']} of {s['real_n']}   |   false alarms (called AI): {s['false_alarms']}")
    if s["auc"] is not None:
        L.append(f"Ranking quality (AUC): {s['auc']:.2f}   (0.50 = coin flip, 1.00 = perfect)")
    if s["calls_made"] is not None and s["calls_made"] < 0.3:
        L.append("")
        L.append("It said \"can't tell\" for most files. That is expected until detector models are turned on (see DETECTORS.md). "
                 "The ranking quality line above still shows whether the pixel hints lean the right way.")
    if min(s["real_n"], s["ai_n"]) < 20:
        L.append("")
        L.append("Careful: fewer than 20 files in one group. These numbers can swing a lot. Try 50 or more of each.")
    if s["false_alarms"]:
        L.append("False alarms matter most: a real photo called AI can hurt someone. Check those files first.")
    return "\n".join(L)


def run_score(root: str, out_csv: str = "plab-score.csv", say: Callable[[str], None] = print) -> dict:
    files = collect(root)
    rows: list[dict] = []
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        for i, (path, truth) in enumerate(files, 1):
            t = time.time()
            row = {"file": os.path.relpath(path, root), "truth": truth}
            try:
                for ev in pipeline.run(path):
                    if ev["type"] == "error":
                        row["error"] = ev["message"]
                    elif ev["type"] == "verdict":
                        v = ev["verdict"]
                        row.update(kind=ev["file"]["kind"], call=v["call"], level=v["level"], label=v["label"], score=v["score"],
                                   ai_votes=v["ai_votes"], real_votes=v["real_votes"])
            except Exception as e:  # a broken file must not stop the sweep
                row["error"] = f"{type(e).__name__}: {e}"
            row["seconds"] = round(time.time() - t, 1)
            rows.append(row)
            w.writerow(row)
            fh.flush()
            say(f"[{i}/{len(files)}] {truth:>4}  {row['file']}: {row.get('label') or row.get('error')}")
    summary = summarize(rows)
    summary["csv"] = out_csv
    return summary
