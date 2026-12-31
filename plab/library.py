"""Private library: every check can be kept, searched, sorted into folders, shrunk or deleted.

Everything lives in ONE folder on the machine that runs the server (default ~/.plab/library):
  library.db                 the index (SQLite)
  items/<id>/thumb.jpg       small preview
  items/<id>/copy.<ext>      the saved copy of the photo (resized to save space) or, if you chose, the video
  items/<id>/panels/N.webp   the forensic panels (compressed copies, about 7x smaller than the originals)
  items/<id>/report.json.gz  the full report, replayed when you open the item
  items/<id>/extra.json      the slow "extra check" notes, if you ran one

Set PLAB_LIBRARY=/some/folder to move it, or PLAB_LIBRARY=off to turn saving off (for a shared server).
Deleting an item deletes its whole folder from disk. Nothing is sent anywhere.
"""
from __future__ import annotations

import base64
import copy
import gzip
import io
import json
import os
import re
import shutil
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image

from . import media

_LOCK = threading.RLock()
ID_RE = re.compile(r"[0-9a-f]{16}")
THUMB_SIDE = 360
SORTS = {"new": "i.saved DESC", "old": "i.saved ASC", "name": "i.name COLLATE NOCASE ASC",
         "score": "i.score DESC", "size": "i.disk_bytes DESC"}


def enabled() -> bool:
    return os.environ.get("PLAB_LIBRARY", "").strip().lower() not in ("off", "0", "false", "no")


def root() -> Path:
    p = Path(os.environ.get("PLAB_LIBRARY") or (Path.home() / ".plab" / "library")).expanduser()
    (p / "items").mkdir(parents=True, exist_ok=True)
    return p


def default_size() -> int:
    try:
        return _clamp_size(int(os.environ.get("PLAB_SAVE_SIZE", "1600")))
    except ValueError:
        return 1600


def _clamp_size(n: int | None) -> int:
    """0 means keep the original. Otherwise the long side in pixels, kept between 200 and 8000."""
    if n is None:
        return default_size()
    return 0 if n <= 0 else max(200, min(8000, int(n)))


def _connect() -> sqlite3.Connection:
    con = sqlite3.connect(root() / "library.db", timeout=15)
    con.row_factory = sqlite3.Row
    con.executescript("""
    CREATE TABLE IF NOT EXISTS folders(id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE COLLATE NOCASE, created REAL NOT NULL);
    CREATE TABLE IF NOT EXISTS items(
      id TEXT PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL, saved REAL NOT NULL,
      orig_bytes INTEGER, disk_bytes INTEGER, call TEXT, level TEXT, label TEXT, score REAL, dims TEXT,
      folder_id INTEGER REFERENCES folders(id) ON DELETE SET NULL, note TEXT NOT NULL DEFAULT '',
      copy_ext TEXT, panels_n INTEGER NOT NULL DEFAULT 0, has_extra INTEGER NOT NULL DEFAULT 0);
    CREATE INDEX IF NOT EXISTS items_saved ON items(saved);
    """)
    con.execute("PRAGMA foreign_keys=ON")
    return con


@contextmanager
def _db():
    con = _connect()
    try:
        with con:           # commit on success, roll back on error
            yield con
    finally:
        con.close()


def _check_id(item_id: str) -> str:
    if not isinstance(item_id, str) or not ID_RE.fullmatch(item_id):
        raise KeyError("No such item.")
    return item_id


def item_dir(item_id: str) -> Path:
    return root() / "items" / _check_id(item_id)


def _disk_bytes(d: Path) -> int:
    return sum(f.stat().st_size for f in d.rglob("*") if f.is_file())


def _public(r: sqlite3.Row) -> dict:
    d = dict(r)
    d["has_copy"] = bool(d.pop("copy_ext"))
    d["has_panels"] = d["panels_n"] > 0
    d["has_extra"] = bool(d["has_extra"])
    d["folder"] = d.pop("folder_name", None)
    return d


_SELECT = "SELECT i.*, f.name AS folder_name FROM items i LEFT JOIN folders f ON f.id = i.folder_id"


# ---------------------------------------------------------------- images


def _thumb(rgb: np.ndarray) -> bytes:
    im = Image.fromarray(rgb)
    im.thumbnail((THUMB_SIDE, THUMB_SIDE), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=80)
    return b.getvalue()


def _resized_jpeg(path: str | Path, side: int) -> bytes | None:
    """JPEG of the photo shrunk so its long side is at most `side`. None if it is already that small."""
    rgb = media.load_rgb(str(path))
    im = Image.fromarray(rgb)
    if max(im.size) <= side:
        return None
    s = side / max(im.size)
    im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=90)
    return b.getvalue()


PANEL_SIDE, PANEL_SMALL_SIDE = 1600, 900


def _save_panel(png_bytes: bytes, dest: Path, side: int, quality: int) -> None:
    im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    if max(im.size) > side:
        im.thumbnail((side, side), Image.LANCZOS)
    im.save(dest, "WEBP", quality=quality)


def _poster(path: str) -> np.ndarray:
    from .stages import video

    frames, _ = video.sample_frames(path, 3)
    if frames:
        return frames[len(frames) // 2]
    return np.full((270, 480, 3), 120, np.uint8)


def _ext_for(head: bytes) -> str:
    if head[:3] == b"\xff\xd8\xff":
        return "jpg"
    if head[:4] == b"\x89PNG":
        return "png"
    if head[:4] == b"RIFF":
        return "webp"
    if head[:3] == b"GIF":
        return "gif"
    if head[:2] == b"BM":
        return "bmp"
    return "bin"


# ---------------------------------------------------------------- items


def add_item(src: str, name: str, events: list[dict], size: int | None = None, keep_video: bool = False) -> dict:
    """Keep a finished check. `events` is the list of pipeline events (plan, stage_done..., verdict)."""
    verdict_ev = next((e for e in events if e.get("type") == "verdict"), None)
    if not verdict_ev:
        raise ValueError("Nothing to save: the check did not finish.")
    size = _clamp_size(size)
    item_id = uuid.uuid4().hex[:16]
    d = item_dir(item_id)
    (d / "panels").mkdir(parents=True)
    try:
        with open(src, "rb") as fh:
            head = fh.read(64)
        kind = media.sniff(head)
        kind = "video" if kind == "video" else "image"
        copy_ext = None
        if kind == "image":
            rgb = media.load_rgb(src)
            (d / "thumb.jpg").write_bytes(_thumb(rgb))
            small = _resized_jpeg(src, size) if size else None
            if size == 0 or small is None:      # keep the original bytes (asked for, or already small)
                copy_ext = _ext_for(head)
                shutil.copyfile(src, d / f"copy.{copy_ext}")
            else:
                copy_ext = "jpg"
                (d / "copy.jpg").write_bytes(small)
        else:
            (d / "thumb.jpg").write_bytes(_thumb(_poster(src)))
            if keep_video:
                ext = re.sub(r"[^a-z0-9]", "", os.path.splitext(name)[1].lower())[:5] or "mp4"
                copy_ext = ext
                shutil.copyfile(src, d / f"copy.{ext}")

        evs = copy.deepcopy(events)
        n = 0
        for e in evs:
            if e.get("type") != "stage_done":
                continue
            for p in e.get("panels") or []:
                png = p.get("png", "")
                if png.startswith("data:image/png;base64,"):
                    # stored as WebP: about 7x smaller than the PNG, fine for looking back at a result
                    _save_panel(base64.b64decode(png.split(",", 1)[1]), d / "panels" / f"{n}.webp", PANEL_SIDE, 85)
                    p["png"] = f"/api/library/items/{item_id}/panel/{n}"
                    n += 1
        with gzip.open(d / "report.json.gz", "wt", encoding="utf-8") as fh:
            json.dump(evs, fh)

        v = verdict_ev["verdict"]
        row = dict(id=item_id, name=(name or "untitled")[:200], kind=kind, saved=time.time(), orig_bytes=os.path.getsize(src),
                   disk_bytes=_disk_bytes(d), call=v["call"], level=v["level"], label=v["label"], score=v["score"],
                   dims=str(verdict_ev.get("dims", "")), copy_ext=copy_ext, panels_n=n)
        with _LOCK, _db() as con:
            con.execute("INSERT INTO items(id,name,kind,saved,orig_bytes,disk_bytes,call,level,label,score,dims,copy_ext,panels_n) "
                        "VALUES(:id,:name,:kind,:saved,:orig_bytes,:disk_bytes,:call,:level,:label,:score,:dims,:copy_ext,:panels_n)", row)
    except BaseException:
        shutil.rmtree(d, ignore_errors=True)
        raise
    return get_item(item_id)


def get_item(item_id: str) -> dict:
    _check_id(item_id)
    with _LOCK, _db() as con:
        r = con.execute(_SELECT + " WHERE i.id=?", (item_id,)).fetchone()
    if not r:
        raise KeyError("No such item.")
    return _public(r)


def load_report(item_id: str) -> dict:
    item = get_item(item_id)
    d = item_dir(item_id)
    with gzip.open(d / "report.json.gz", "rt", encoding="utf-8") as fh:
        events = json.load(fh)
    extra = None
    if (d / "extra.json").exists():
        extra = json.loads((d / "extra.json").read_text(encoding="utf-8"))
    return {"item": item, "events": events, "extra": extra}


def file_path(item_id: str, what: str, n: int | None = None) -> tuple[Path, str]:
    """Path and media type of a stored file: 'thumb', 'copy' or 'panel'."""
    item = get_item(item_id)
    d = item_dir(item_id)
    if what == "thumb":
        p, mt = d / "thumb.jpg", "image/jpeg"
    elif what == "panel":
        p, mt = d / "panels" / f"{int(n)}.webp", "image/webp"
    elif what == "copy":
        if not item["has_copy"]:
            raise KeyError("No saved copy.")
        ext = next((x.suffix[1:] for x in d.glob("copy.*")), "")
        p = d / f"copy.{ext}"
        mt = {"jpg": "image/jpeg", "png": "image/png", "webp": "image/webp", "gif": "image/gif", "bmp": "image/bmp",
              "mp4": "video/mp4", "webm": "video/webm", "mov": "video/quicktime"}.get(ext, "application/octet-stream")
    else:
        raise KeyError("No such file.")
    if not p.is_file():
        raise KeyError("File is missing.")
    return p, mt


def save_extra(item_id: str, data: dict) -> None:
    get_item(item_id)
    d = item_dir(item_id)
    (d / "extra.json").write_text(json.dumps(data), encoding="utf-8")
    with _LOCK, _db() as con:
        con.execute("UPDATE items SET has_extra=1, disk_bytes=? WHERE id=?", (_disk_bytes(d), item_id))


def update_item(item_id: str, name: str | None = None, note: str | None = None, folder_id: int | None | str = "keep") -> dict:
    get_item(item_id)
    sets, args = [], []
    if name is not None:
        name = name.strip()[:200]
        if not name:
            raise ValueError("The name can't be empty.")
        sets.append("name=?"); args.append(name)
    if note is not None:
        sets.append("note=?"); args.append(note.strip()[:2000])
    if folder_id != "keep":
        if folder_id is not None:
            _folder(folder_id)
        sets.append("folder_id=?"); args.append(folder_id)
    if sets:
        with _LOCK, _db() as con:
            con.execute(f"UPDATE items SET {', '.join(sets)} WHERE id=?", (*args, item_id))
    return get_item(item_id)


def shrink(item_id: str, side: int | None = None, drop_copy: bool = False, drop_panels: bool = False, small_panels: bool = False) -> dict:
    """Free disk space: make the saved photo smaller, remove the saved copy, make the panels smaller, and/or remove them.
    The verdict and the evidence list always stay."""
    item = get_item(item_id)
    d = item_dir(item_id)
    if drop_copy:
        for f in d.glob("copy.*"):
            f.unlink()
        copy_ext = None
    else:
        copy_ext = next((x.suffix[1:] for x in d.glob("copy.*")), None)
        if side and copy_ext and item["kind"] == "image":
            small = _resized_jpeg(d / f"copy.{copy_ext}", _clamp_size(side) or 8000)
            if small is not None:
                for f in d.glob("copy.*"):
                    f.unlink()
                (d / "copy.jpg").write_bytes(small)
                copy_ext = "jpg"
    panels_n = item["panels_n"]
    if small_panels and panels_n and not drop_panels:
        for f in sorted((d / "panels").glob("*.webp")):
            im = Image.open(f).convert("RGB")
            if max(im.size) > PANEL_SMALL_SIDE:
                im.thumbnail((PANEL_SMALL_SIDE, PANEL_SMALL_SIDE), Image.LANCZOS)
            im.save(f, "WEBP", quality=75)
    if drop_panels and panels_n:
        shutil.rmtree(d / "panels", ignore_errors=True)
        (d / "panels").mkdir()
        with gzip.open(d / "report.json.gz", "rt", encoding="utf-8") as fh:
            evs = json.load(fh)
        for e in evs:
            if e.get("type") == "stage_done":
                e["panels"] = []
        with gzip.open(d / "report.json.gz", "wt", encoding="utf-8") as fh:
            json.dump(evs, fh)
        panels_n = 0
    with _LOCK, _db() as con:
        con.execute("UPDATE items SET copy_ext=?, panels_n=?, disk_bytes=? WHERE id=?", (copy_ext, panels_n, _disk_bytes(d), item_id))
    return get_item(item_id)


def delete_items(ids: list[str]) -> int:
    n = 0
    for item_id in ids:
        try:
            d = item_dir(item_id)
        except KeyError:
            continue
        with _LOCK, _db() as con:
            n += con.execute("DELETE FROM items WHERE id=?", (item_id,)).rowcount
        shutil.rmtree(d, ignore_errors=True)
    return n


def move_items(ids: list[str], folder_id: int | None) -> int:
    if folder_id is not None:
        _folder(folder_id)
    ids = [i for i in ids if isinstance(i, str) and ID_RE.fullmatch(i)]
    if not ids:
        return 0
    with _LOCK, _db() as con:
        return con.execute(f"UPDATE items SET folder_id=? WHERE id IN ({','.join('?' * len(ids))})", (folder_id, *ids)).rowcount


# ---------------------------------------------------------------- search / list


def _like(term: str) -> str:
    return "%" + term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


def list_items(q: str = "", call: str = "", kind: str = "", folder: str = "all", sort: str = "new", limit: int = 60, offset: int = 0) -> dict:
    where, args = [], []
    for term in q.split()[:8]:
        where.append("(i.name LIKE ? ESCAPE '\\' OR i.label LIKE ? ESCAPE '\\' OR i.note LIKE ? ESCAPE '\\' OR f.name LIKE ? ESCAPE '\\' OR i.dims LIKE ? ESCAPE '\\')")
        args += [_like(term)] * 5
    if call in ("ai", "real", "unsure"):
        where.append("i.call=?"); args.append(call)
    if kind in ("image", "video"):
        where.append("i.kind=?"); args.append(kind)
    if folder == "none":
        where.append("i.folder_id IS NULL")
    elif folder not in ("all", "", None):
        where.append("i.folder_id=?"); args.append(int(folder))
    clause = (" WHERE " + " AND ".join(where)) if where else ""
    order = SORTS.get(sort, SORTS["new"])
    with _LOCK, _db() as con:
        total = con.execute(f"SELECT COUNT(*) FROM items i LEFT JOIN folders f ON f.id=i.folder_id{clause}", args).fetchone()[0]
        rows = con.execute(f"{_SELECT}{clause} ORDER BY {order}, i.id LIMIT ? OFFSET ?", (*args, max(1, min(200, limit)), max(0, offset))).fetchall()
    return {"items": [_public(r) for r in rows], "total": total}


def stats() -> dict:
    with _LOCK, _db() as con:
        c, b = con.execute("SELECT COUNT(*), COALESCE(SUM(disk_bytes),0) FROM items").fetchone()
        unsorted = con.execute("SELECT COUNT(*) FROM items WHERE folder_id IS NULL").fetchone()[0]
    return {"count": c, "bytes": b, "unsorted": unsorted, "path": str(root())}


# ---------------------------------------------------------------- folders


def _folder(folder_id: int) -> sqlite3.Row:
    with _LOCK, _db() as con:
        r = con.execute("SELECT * FROM folders WHERE id=?", (int(folder_id),)).fetchone()
    if not r:
        raise KeyError("No such folder.")
    return r


def _folder_name(name: str) -> str:
    name = " ".join((name or "").split())[:60]
    if not name:
        raise ValueError("Give the folder a name.")
    return name


def list_folders() -> list[dict]:
    with _LOCK, _db() as con:
        rows = con.execute("SELECT f.id, f.name, COUNT(i.id) AS n FROM folders f LEFT JOIN items i ON i.folder_id=f.id "
                           "GROUP BY f.id ORDER BY f.name COLLATE NOCASE").fetchall()
    return [dict(r) for r in rows]


def create_folder(name: str) -> dict:
    name = _folder_name(name)
    try:
        with _LOCK, _db() as con:
            cur = con.execute("INSERT INTO folders(name, created) VALUES(?,?)", (name, time.time()))
    except sqlite3.IntegrityError:
        raise ValueError("A folder with that name already exists.")
    return {"id": cur.lastrowid, "name": name, "n": 0}


def rename_folder(folder_id: int, name: str) -> dict:
    _folder(folder_id)
    name = _folder_name(name)
    try:
        with _LOCK, _db() as con:
            con.execute("UPDATE folders SET name=? WHERE id=?", (name, int(folder_id)))
    except sqlite3.IntegrityError:
        raise ValueError("A folder with that name already exists.")
    return {"id": int(folder_id), "name": name}


def delete_folder(folder_id: int) -> int:
    """Removes the folder only. Its items are kept and move to 'Unsorted'."""
    _folder(folder_id)
    with _LOCK, _db() as con:
        moved = con.execute("UPDATE items SET folder_id=NULL WHERE folder_id=?", (int(folder_id),)).rowcount
        con.execute("DELETE FROM folders WHERE id=?", (int(folder_id),))
    return moved
