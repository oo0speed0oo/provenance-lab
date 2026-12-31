"""Web server. Files are written to a temp file, analysed, and deleted. Nothing is kept."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.background import BackgroundTask
from fastapi.staticfiles import StaticFiles

from pydantic import BaseModel

from . import __version__, extra, fetch, library, media, pipeline, report, settings
from .stages import detectors

MAX_IMAGE = settings.max_image_mb() << 20
MAX_VIDEO = settings.max_video_mb() << 20
WEB = Path(__file__).resolve().parents[1] / "web"

app = FastAPI(title="Provenance Lab", version=__version__)


@app.get("/api/health")
def health():
    return {"ok": True, "version": __version__, "power": settings.power(), "links": fetch.links_enabled(), "ytdlp": fetch.ytdlp_available()}


@app.get("/api/detectors")
def list_detectors():
    return {"detectors": [{k: c.get(k) for k in ("id", "name", "kind", "model", "license", "enabled", "note")} for c in detectors.load_config()]}


async def _save_upload(file: UploadFile) -> str:
    head = await file.read(64)
    kind = media.sniff(head)
    limit = MAX_VIDEO if kind == "video" else MAX_IMAGE
    fd, path = tempfile.mkstemp(prefix="plab_", suffix=".bin")
    size = len(head)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(head)
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, f"File is over {limit >> 20} MB.")
                out.write(chunk)
    except BaseException:
        os.unlink(path)
        raise
    return path


def _check_response(path: str, name: str, do_save: bool, size, keep_video: bool, source: dict | None = None, cleanup: str | None = None):
    """Run the pipeline on a temp file, stream the events, save to the library, and always delete the temp file."""
    def stream():
        kept, failed = [], False
        try:
            if source:
                ev = {"type": "source", **source}
                kept.append(ev)
                yield json.dumps(ev) + "\n"
            for ev in pipeline.run(path):
                if ev["type"] == "error":
                    failed = True
                if do_save and ev["type"] in ("plan", "stage_done", "verdict"):
                    kept.append(ev)
                yield json.dumps(ev) + "\n"
            if do_save and not failed and any(e["type"] == "verdict" for e in kept):
                try:
                    item = library.add_item(path, name, kept, size, keep_video)
                    if source and source.get("url"):
                        item = library.update_item(item["id"], note=f"Source: {source['url']}")
                    yield json.dumps({"type": "saved", "item": item}) + "\n"
                except Exception as e:  # saving must never break a finished check
                    yield json.dumps({"type": "save_error", "message": f"Could not save to the library: {type(e).__name__}: {e}"}) + "\n"
        finally:
            for target in (path, cleanup):
                if target:
                    try:
                        shutil.rmtree(target) if os.path.isdir(target) else os.unlink(target)
                    except OSError:
                        pass

    return StreamingResponse(stream(), media_type="application/x-ndjson", headers={"Cache-Control": "no-store"})


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...), save: str = Form("1"), size: int = Form(None), keep_video: str = Form("0")):
    name = os.path.basename((file.filename or "untitled").replace("\\", "/"))
    path = await _save_upload(file)
    return _check_response(path, name, library.enabled() and save == "1", size, keep_video == "1")


@app.post("/api/analyze-url")
async def analyze_url(url: str = Form(...), save: str = Form("1"), size: int = Form(None), keep_video: str = Form("0")):
    if not fetch.links_enabled():
        raise HTTPException(404, "Checking by link is turned off on this server.")
    work = tempfile.mkdtemp(prefix="plab_link_")
    try:
        got = await run_in_threadpool(fetch.get, url, work, MAX_VIDEO)
    except fetch.FetchError as e:
        shutil.rmtree(work, ignore_errors=True)
        raise HTTPException(400, str(e))
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    with open(got["path"], "rb") as fh:
        kind = media.sniff(fh.read(64))
    if kind == "image" and os.path.getsize(got["path"]) > MAX_IMAGE:
        shutil.rmtree(work, ignore_errors=True)
        raise HTTPException(400, f"That photo is over {MAX_IMAGE >> 20} MB.")
    source = {"host": got["host"], "url": got["url"], "limited": got["limited"], "message": fetch.LIMITED_MSG if got["limited"] else ""}
    return _check_response(got["path"], got["name"], library.enabled() and save == "1", size, keep_video == "1", source, cleanup=work)


# ---- Extra check (slow, local vision model). One at a time: the graphics cards may be shared. ----
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()


def _extra_worker(job_id: str, path: str, model: str | None, unload_ok: list[str]):
    job = JOBS[job_id]
    try:
        for ev in extra.run(path, model=model, unload_ok=unload_ok, cancel=lambda: job["cancel"].is_set()):
            with JOBS_LOCK:
                t = ev["type"]
                if t == "start":
                    job.update(model=ev["model"], total=ev["total"])
                elif t == "unloaded":
                    job["unloaded"] = ev["models"]
                elif t == "phase":
                    job["phase"] = ev["phase"]
                elif t == "live":
                    job.update(step=ev["index"], total=ev["total"], live_label=ev["label"], live=ev["text"])
                elif t == "note":
                    job["notes"].append(ev)
                    job.update(step=ev["index"], live="", live_label="")
                elif t in ("done", "stopped"):
                    job.update(state="done" if t == "done" else "stopped", stop_message=ev.get("message", ""), live="")
                    if t == "done":
                        job.update(tally=ev["tally"], failed=ev["failed"])
                    if job.get("item") and job["notes"]:
                        try:
                            tally = ev.get("tally") or {k: sum(1 for n in job["notes"] if n.get("opinion") == k) for k in ("ai", "real", "unsure")}
                            library.save_extra(job["item"], {"model": job.get("model"), "notes": job["notes"], "tally": tally,
                                                             "failed": ev.get("failed", 0), "seconds": int(time.time() - job["started"]),
                                                             "partial": t == "stopped"})
                        except Exception:
                            pass  # the item may have been deleted while the check ran
                elif t == "error":
                    job.update(state="error", message=ev["message"])
        with JOBS_LOCK:
            if job["state"] == "running":
                job["state"] = "done"
    except Exception as e:  # never leave a job stuck on "running"
        with JOBS_LOCK:
            job.update(state="error", message=f"{type(e).__name__}: {e}")
    finally:
        job["finished"] = time.time()
        try:
            os.unlink(path)
        except OSError:
            pass


@app.get("/api/extra-info")
async def extra_info(model: str = ""):
    return await run_in_threadpool(extra.info, model or None)


@app.post("/api/extra")
async def extra_start(file: UploadFile = File(...), item: str = Form(""), model: str = Form(""), unload: str = Form("")):
    """Start a slow check in the background. `unload` = comma list of loaded models the person said may be unloaded."""
    status = await run_in_threadpool(extra.info, model or None)
    if not status["available"]:
        raise HTTPException(503, status["message"])
    chosen = model or status["model"]
    ok = {x.strip() for x in unload.split(",") if x.strip()}
    plan = await run_in_threadpool(extra.plan, chosen)
    need = [m["name"] for m in plan["would_unload"] if m["name"] not in ok]
    if need:   # nothing is ever unloaded without a yes: tell the page to ask first
        return JSONResponse({"need_confirm": need, "model": chosen, "message": "Running this check needs room on the graphics cards."}, status_code=409)
    with JOBS_LOCK:
        for k in [k for k, j in JOBS.items() if j.get("finished") and time.time() - j["finished"] > 3600]:
            del JOBS[k]
        if any(j["state"] == "running" for j in JOBS.values()):
            raise HTTPException(409, "An extra check is already running. Wait for it to finish.")
        job_id = uuid.uuid4().hex[:12]
        JOBS[job_id] = {"state": "running", "notes": [], "step": 0, "total": 0, "model": chosen, "phase": "starting", "live": "", "live_label": "",
                        "started": time.time(), "item": item or None, "cancel": threading.Event(), "limit_minutes": extra._limit() // 60}
    try:
        path = await _save_upload(file)
    except BaseException:
        with JOBS_LOCK:
            JOBS.pop(job_id, None)
        raise
    threading.Thread(target=_extra_worker, args=(job_id, path, chosen, sorted(ok)), daemon=True).start()
    return {"id": job_id}


@app.post("/api/extra/{job_id}/cancel")
def extra_cancel(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(404, "Unknown extra check.")
        job["cancel"].set()
    return {"ok": True}


@app.get("/api/extra/{job_id}")
def extra_status(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(404, "Unknown extra check.")
        return {**{k: v for k, v in job.items() if k not in ("finished", "item", "cancel")}, "seconds": int(time.time() - job["started"]), "disclaimer": extra.DISCLAIMER}


# ---- Library: keep, search, sort into folders, shrink, delete ----
class ItemPatch(BaseModel):
    name: str | None = None
    note: str | None = None
    folder_id: int | None = None
    set_folder: bool = False     # true = apply folder_id (null means "Unsorted")


class Shrink(BaseModel):
    side: int | None = None
    drop_copy: bool = False
    drop_panels: bool = False
    small_panels: bool = False


class Bulk(BaseModel):
    ids: list[str]
    action: str                  # "delete" or "move"
    folder_id: int | None = None


class FolderBody(BaseModel):
    name: str


def _lib_guard():
    if not library.enabled():
        raise HTTPException(404, "The library is turned off on this server.")


def _lib(fn, *a, **k):
    """Run a library call and turn its plain errors into clean HTTP answers."""
    _lib_guard()
    try:
        return fn(*a, **k)
    except KeyError as e:
        raise HTTPException(404, str(e.args[0]) if e.args else "Not found.")
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/library/config")
def lib_config():
    if not library.enabled():
        return {"enabled": False}
    return {"enabled": True, "default_size": library.default_size(), **library.stats()}


@app.get("/api/library")
def lib_list(q: str = "", call: str = "", kind: str = "", folder: str = "all", sort: str = "new", limit: int = 60, offset: int = 0):
    if folder not in ("all", "none", "") and not folder.isdigit():
        raise HTTPException(400, "Bad folder.")
    out = _lib(library.list_items, q, call, kind, folder, sort, limit, offset)
    return {**out, "folders": library.list_folders(), **library.stats()}


@app.get("/api/library/compare")
def lib_compare(a: str, b: str):
    return {"stats": _lib(library.compare_stats, a, b)}


@app.get("/api/library/compare/diff.png")
def lib_compare_diff(a: str, b: str):
    from fastapi.responses import Response

    return Response(_lib(library.compare_diff_png, a, b), media_type="image/png", headers={"Cache-Control": "no-store"})


@app.get("/api/library/items/{item_id}")
def lib_item(item_id: str):
    return _lib(library.load_report, item_id)


@app.get("/api/library/items/{item_id}/thumb")
def lib_thumb(item_id: str):
    p, mt = _lib(library.file_path, item_id, "thumb")
    return FileResponse(p, media_type=mt, headers={"Cache-Control": "private, max-age=3600"})


@app.get("/api/library/items/{item_id}/panel/{n}")
def lib_panel(item_id: str, n: int):
    p, mt = _lib(library.file_path, item_id, "panel", n)
    return FileResponse(p, media_type=mt, headers={"Cache-Control": "private, max-age=3600"})


@app.get("/api/library/items/{item_id}/copy")
def lib_copy(item_id: str, download: int = 0):
    p, mt = _lib(library.file_path, item_id, "copy")
    item = library.get_item(item_id)
    name = os.path.splitext(item["name"])[0] + p.suffix
    return FileResponse(p, media_type=mt, filename=name if download else None, headers={"Cache-Control": "private, no-cache"})


@app.get("/api/library/items/{item_id}/report")
def lib_report(item_id: str, format: str = "png", download: int = 0):
    from fastapi.responses import Response

    if format not in ("png", "pdf"):
        raise HTTPException(400, "Use format=png or format=pdf.")
    data, mt, ext = _lib(report.render, item_id, format)
    item = library.get_item(item_id)
    base = "".join(c for c in os.path.splitext(item["name"])[0] if c.isalnum() or c in " ._-")[:60].strip() or "report"
    disp = f'{"attachment" if download else "inline"}; filename="{base} - Provenance Lab report.{ext}"'
    return Response(data, media_type=mt, headers={"Content-Disposition": disp, "Cache-Control": "no-store"})


@app.patch("/api/library/items/{item_id}")
def lib_patch(item_id: str, body: ItemPatch):
    return _lib(library.update_item, item_id, body.name, body.note, body.folder_id if body.set_folder else "keep")


@app.post("/api/library/items/{item_id}/shrink")
def lib_shrink(item_id: str, body: Shrink):
    return _lib(library.shrink, item_id, body.side, body.drop_copy, body.drop_panels, body.small_panels)


@app.delete("/api/library/items/{item_id}")
def lib_delete(item_id: str):
    _lib_guard()
    return {"deleted": library.delete_items([item_id])}


@app.post("/api/library/bulk")
def lib_bulk(body: Bulk):
    if len(body.ids) > 500:
        raise HTTPException(400, "Too many items at once.")
    if body.action == "delete":
        _lib_guard()
        return {"changed": library.delete_items(body.ids)}
    if body.action == "move":
        return {"changed": _lib(library.move_items, body.ids, body.folder_id)}
    raise HTTPException(400, "Unknown action.")


@app.get("/api/library/export")
def lib_export():
    _lib_guard()
    fd, tmp = tempfile.mkstemp(prefix="plab_backup_", suffix=".zip")
    os.close(fd)
    try:
        library.export_zip(tmp)
    except BaseException:
        os.unlink(tmp)
        raise
    name = time.strftime("provenance-lab-backup-%Y-%m-%d.zip")
    return FileResponse(tmp, media_type="application/zip", filename=name, background=BackgroundTask(os.unlink, tmp))


@app.post("/api/library/import")
async def lib_import(file: UploadFile = File(...)):
    _lib_guard()
    fd, tmp = tempfile.mkstemp(prefix="plab_restore_", suffix=".zip")
    size = 0
    try:
        with os.fdopen(fd, "wb") as out:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > MAX_VIDEO:
                    raise HTTPException(413, f"Backup is over {MAX_VIDEO >> 20} MB.")
                out.write(chunk)
        return await run_in_threadpool(_lib, library.import_zip, tmp, MAX_VIDEO * 4)
    finally:
        os.unlink(tmp)


@app.post("/api/library/folders")
def lib_folder_new(body: FolderBody):
    return _lib(library.create_folder, body.name)


@app.patch("/api/library/folders/{folder_id}")
def lib_folder_rename(folder_id: int, body: FolderBody):
    return _lib(library.rename_folder, folder_id, body.name)


@app.delete("/api/library/folders/{folder_id}")
def lib_folder_delete(folder_id: int):
    return {"moved_to_unsorted": _lib(library.delete_folder, folder_id)}


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


if WEB.exists():
    app.mount("/static", StaticFiles(directory=WEB), name="static")
