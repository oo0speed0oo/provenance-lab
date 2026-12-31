"""Watched inbox: drop photos or videos into a folder and they are checked and saved to the library by themselves.

  plab watch ~/plab-inbox            keep watching (Ctrl+C to stop)
  plab watch ~/plab-inbox --once     check what is there now, then stop
  plab watch ~/plab-inbox --move-done   move each file into a 'checked' subfolder afterwards

A file is only picked up once it has stopped changing (so half-copied files are left alone).
What was already handled is remembered in a small state file inside the library folder.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Callable

from . import library, pipeline

MEDIA_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}
SKIP_DIRS = {"checked", "failed"}


def _state_file(folder: Path) -> Path:
    return library.root() / f"watch-{hashlib.sha1(str(folder.resolve()).encode()).hexdigest()[:12]}.json"


def _load(folder: Path) -> dict:
    try:
        return json.loads(_state_file(folder).read_text())
    except (OSError, ValueError):
        return {}


def _save(folder: Path, state: dict) -> None:
    _state_file(folder).write_text(json.dumps(state))


def _candidates(folder: Path):
    for dirpath, dirs, names in os.walk(folder):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
        for n in sorted(names):
            if not n.startswith(".") and os.path.splitext(n)[1].lower() in MEDIA_EXT:
                yield Path(dirpath) / n


def _unique(dest_dir: Path, name: str) -> Path:
    dest_dir.mkdir(exist_ok=True)
    p = dest_dir / name
    i = 1
    while p.exists():
        p = dest_dir / f"{p.stem.rsplit(' (', 1)[0]} ({i}){Path(name).suffix}"
        i += 1
    return p


def scan_once(folder: str | Path, state: dict, move_done: bool = False, min_age: float = 2.0, size: int | None = None,
              keep_video: bool = False, say: Callable[[str], None] = print) -> list[dict]:
    """One pass. Returns what was processed this pass: [{'file','status','label'|'error'}]."""
    folder = Path(folder)
    out: list[dict] = []
    seen_now = set()
    for path in _candidates(folder):
        key = str(path.relative_to(folder))
        seen_now.add(key)
        try:
            st = path.stat()
        except OSError:
            continue
        sig = [st.st_size, st.st_mtime_ns]
        rec = state.get(key)
        if rec is None or rec["sig"] != sig:
            state[key] = {"sig": sig, "status": "seen"}      # new or still changing: look again next pass
            continue
        if rec["status"] != "seen" or time.time() - st.st_mtime < min_age:
            continue
        evs, err = [], None
        try:
            for ev in pipeline.run(str(path)):
                if ev["type"] == "error":
                    err = ev["message"]
                if ev["type"] in ("plan", "stage_done", "verdict"):
                    evs.append(ev)
            if err is None:
                item = library.add_item(str(path), path.name, evs, size, keep_video)
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        if err:
            state[key] = {"sig": sig, "status": "error", "error": err}
            out.append({"file": key, "status": "error", "error": err})
            say(f"  could not check {key}: {err}")
            if move_done:
                _move(path, folder / "failed")
                state.pop(key, None)
        else:
            state[key] = {"sig": sig, "status": "done", "item": item["id"]}
            out.append({"file": key, "status": "done", "label": item["label"], "item": item["id"]})
            say(f"  checked {key}: {item['label']}")
            if move_done:
                _move(path, folder / "checked")
                state.pop(key, None)
    for key in [k for k in state if k not in seen_now]:       # forget files that were removed
        state.pop(key)
    return out


def _move(path: Path, dest_dir: Path) -> None:
    try:
        shutil.move(str(path), str(_unique(dest_dir, path.name)))
    except OSError:
        pass


def run(folder: str, every: float = 10.0, once: bool = False, move_done: bool = False, say: Callable[[str], None] = print,
        size: int | None = None, keep_video: bool = False, stop: Callable[[], bool] = lambda: False) -> int:
    if not library.enabled():
        raise ValueError("The library is turned off (PLAB_LIBRARY=off), so there is nowhere to save the results.")
    f = Path(folder).expanduser()
    f.mkdir(parents=True, exist_ok=True)
    state = _load(f)
    say(f"Watching {f}  (checking every {every:g}s, saving to {library.root()})")
    total = 0
    passes = 0
    while not stop():
        done = scan_once(f, state, move_done=move_done, min_age=0 if once else 2.0, size=size, keep_video=keep_video, say=say)
        total += sum(1 for d in done if d["status"] == "done")
        _save(f, state)
        passes += 1
        if once and passes >= 2:       # the first pass only notes files, the second checks the stable ones
            break
        time.sleep(0.2 if once else every)
    return total
