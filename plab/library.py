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


def _resized_jpeg(path: str | Path, side: int, force: bool = False) -> bytes | None:
    """JPEG of the photo shrunk so its long side is at most `side`. None if it is already that small
    (unless force: then it is re-encoded anyway, used for formats browsers can't show, like HEIC)."""
    rgb = media.load_rgb(str(path))
    im = Image.fromarray(rgb)
    if max(im.size) <= side and not force:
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
            heic = head[4:8] == b"ftyp"          # browsers can't show HEIC, so the saved copy becomes a JPEG
            small = _resized_jpeg(src, size or 8000, force=heic) if (size or heic) else None
            if small is None:                   # keep the original bytes (asked for, or already small)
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


# ---------------------------------------------------------------- backup and restore

_MEMBER = re.compile(r"items/([0-9a-f]{16})/(thumb\.jpg|copy\.[a-z0-9]{1,5}|report\.json\.gz|extra\.json|panels/\d{1,4}\.webp)")
_ITEM_FIELDS = ("name", "kind", "saved", "orig_bytes", "call", "level", "label", "score", "dims", "note", "copy_ext", "panels_n", "has_extra")


def export_zip(dest: str) -> dict:
    """Write the whole library to a zip: every item's files, index.json (for restoring) and index.csv (for humans)."""
    import csv
    import zipfile

    with _LOCK, _db() as con:
        folders = [dict(r) for r in con.execute("SELECT id, name FROM folders ORDER BY id")]
        rows = [dict(r) for r in con.execute(_SELECT.replace("SELECT i.*", "SELECT i.*") + " ORDER BY i.saved")]
    fname = {f["id"]: f["name"] for f in folders}
    index = {"app": "provenance-lab", "version": 1, "exported": time.time(), "folders": [f["name"] for f in folders],
             "items": [{**{k: r[k] for k in ("id", *_ITEM_FIELDS)}, "folder": fname.get(r["folder_id"])} for r in rows]}
    n_files = 0
    with zipfile.ZipFile(dest, "w", allowZip64=True) as z:
        z.writestr("index.json", json.dumps(index, indent=1), compress_type=zipfile.ZIP_DEFLATED)
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["name", "kind", "saved", "verdict", "score", "folder", "note", "id"])
        for r in rows:
            w.writerow([r["name"], r["kind"], time.strftime("%Y-%m-%d %H:%M", time.localtime(r["saved"])), r["label"], r["score"],
                        fname.get(r["folder_id"], ""), r["note"], r["id"]])
        z.writestr("index.csv", buf.getvalue(), compress_type=zipfile.ZIP_DEFLATED)
        z.writestr("README.txt", "Provenance Lab library backup.\nindex.csv lists every item in plain form.\n"
                   "Restore with:  plab restore THIS_FILE.zip   (it adds items; nothing already in the library is changed)\n")
        for r in rows:
            d = root() / "items" / r["id"]
            for f in sorted(d.rglob("*")):
                if f.is_file():
                    z.write(f, f"items/{r['id']}/{f.relative_to(d).as_posix()}", compress_type=zipfile.ZIP_STORED)
                    n_files += 1
    return {"items": len(rows), "folders": len(folders), "files": n_files, "bytes": os.path.getsize(dest)}


def import_zip(src: str, max_bytes: int = 50 << 30) -> dict:
    """Add the items from a backup zip. Items that already exist are skipped; nothing is overwritten or deleted."""
    import zipfile

    try:
        z = zipfile.ZipFile(src)
    except zipfile.BadZipFile:
        raise ValueError("That is not a backup zip.")
    with z:
        try:
            info = z.getinfo("index.json")
            if info.file_size > 200 << 20:
                raise ValueError("The backup index is too big.")
            index = json.loads(z.read("index.json"))
        except KeyError:
            raise ValueError("That zip has no index.json, so it is not a Provenance Lab backup.")
        if index.get("app") != "provenance-lab" or not isinstance(index.get("items"), list):
            raise ValueError("That zip is not a Provenance Lab backup.")
        if sum(i.file_size for i in z.infolist()) > max_bytes:
            raise ValueError("That backup is bigger than the allowed size.")
        members: dict[str, list[tuple[str, zipfile.ZipInfo]]] = {}
        for info in z.infolist():
            m = _MEMBER.fullmatch(info.filename)
            if m and not info.is_dir():
                members.setdefault(m.group(1), []).append((m.group(2), info))
        added = skipped = 0
        folders_added = 0
        with _LOCK, _db() as con:
            have_folders = {r["name"].lower(): r["id"] for r in con.execute("SELECT id, name FROM folders")}
            have_items = {r["id"] for r in con.execute("SELECT id FROM items")}
        for it in index["items"]:
            iid = it.get("id") if isinstance(it, dict) else None
            files = members.get(iid) if isinstance(iid, str) and ID_RE.fullmatch(iid) else None
            if not files or not any(n == "report.json.gz" for n, _ in files) or not any(n == "thumb.jpg" for n, _ in files):
                skipped += 1
                continue
            if iid in have_items:
                skipped += 1
                continue
            d = item_dir(iid)
            try:
                for rel, info in files:
                    dest = d / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(info) as s_, open(dest, "wb") as t_:
                        shutil.copyfileobj(s_, t_)
                fname = str(it.get("folder") or "").strip()[:60]
                fid = None
                if fname:
                    fid = have_folders.get(fname.lower())
                    if fid is None:
                        fid = create_folder(fname)["id"]
                        have_folders[fname.lower()] = fid
                        folders_added += 1
                def s(k, n=200):
                    return str(it.get(k) or "")[:n]
                def num(k, default=0.0):
                    try:
                        return float(it.get(k, default))
                    except (TypeError, ValueError):
                        return default
                kind = "video" if it.get("kind") == "video" else "image"
                copy_ext = it.get("copy_ext") if isinstance(it.get("copy_ext"), str) and any(n == f"copy.{it['copy_ext']}" for n, _ in files) else None
                panels_n = sum(1 for n, _ in files if n.startswith("panels/"))
                row = dict(id=iid, name=s("name") or "untitled", kind=kind, saved=num("saved", time.time()), orig_bytes=int(num("orig_bytes")),
                           disk_bytes=_disk_bytes(d), call=s("call", 10), level=s("level", 20), label=s("label"), score=num("score"),
                           dims=s("dims"), folder_id=fid, note=s("note", 2000), copy_ext=copy_ext, panels_n=panels_n,
                           has_extra=1 if any(n == "extra.json" for n, _ in files) else 0)
                with _LOCK, _db() as con:
                    con.execute("INSERT INTO items(id,name,kind,saved,orig_bytes,disk_bytes,call,level,label,score,dims,folder_id,note,copy_ext,panels_n,has_extra) "
                                "VALUES(:id,:name,:kind,:saved,:orig_bytes,:disk_bytes,:call,:level,:label,:score,:dims,:folder_id,:note,:copy_ext,:panels_n,:has_extra)", row)
                added += 1
            except BaseException:
                shutil.rmtree(d, ignore_errors=True)
                raise
    return {"added": added, "skipped": skipped, "folders_added": folders_added}


# ---------------------------------------------------------------- compare two items


def _compare_pixels(a_id: str, b_id: str):
    """Both pictures as same-size float arrays, plus a note if only small previews were available."""
    arrs, note = [], ""
    for iid in (a_id, b_id):
        item = get_item(iid)
        if item["has_copy"] and item["kind"] == "image":
            p, _ = file_path(iid, "copy")
        else:
            p, _ = file_path(iid, "thumb")
            note = "At least one file has no saved photo, so the small preview pictures were compared."
        arrs.append(Image.fromarray(media.load_rgb(str(p))))
    a, b = arrs
    side = 640
    a.thumbnail((side, side), Image.LANCZOS)
    b = b.resize(a.size, Image.LANCZOS)
    return np.asarray(a, np.float32), np.asarray(b, np.float32), note


def compare_stats(a_id: str, b_id: str) -> dict:
    a, b, note = _compare_pixels(a_id, b_id)
    ia, ib = get_item(a_id), get_item(b_id)
    diff = np.abs(a - b).mean(axis=2)
    ga, gb = a.mean(axis=2), b.mean(axis=2)
    za, zb = ga - ga.mean(), gb - gb.mean()
    denom = float(np.sqrt((za ** 2).sum() * (zb ** 2).sum())) or 1.0
    corr = float((za * zb).sum() / denom)
    mean_diff = float(diff.mean() / 255 * 100)
    h, w = (diff.shape[0] // 16) * 16, (diff.shape[1] // 16) * 16
    blocks = diff[:h, :w].reshape(h // 16, 16, w // 16, 16).mean(axis=(1, 3))
    matched = float((blocks < 14).mean())                  # share of the picture that is almost identical
    changed = (1 - matched) * 100
    if corr > 0.95 and mean_diff < 4:
        verdict = "These are practically the same picture. One may just be a re-saved, resized or compressed copy of the other."
    elif matched >= 0.5:
        verdict = f"Same scene, but about {changed:.0f}% of the picture is different. Look at the difference map to see where."
    else:
        verdict = "These look like different pictures."
    ra, rb = ia["dims"], ib["dims"]
    return {"similarity": round(corr, 3), "mean_difference_pct": round(mean_diff, 2), "changed_area_pct": round(changed, 1),
            "summary": verdict, "note": note, "dims": [ra, rb]}


def compare_diff_png(a_id: str, b_id: str) -> bytes:
    a, b, _ = _compare_pixels(a_id, b_id)
    d = np.clip(np.abs(a - b).mean(axis=2) * 4, 0, 255) / 255.0       # amplified so small edits show
    out = np.zeros(d.shape + (3,), np.uint8)                          # black -> red -> yellow
    out[..., 0] = np.clip(d * 2, 0, 1) * 255
    out[..., 1] = np.clip(d * 2 - 1, 0, 1) * 255
    out[..., 2] = np.clip(d * 2 - 1.6, 0, 1) * 160
    buf = io.BytesIO()
    Image.fromarray(out).save(buf, "PNG")
    return buf.getvalue()
