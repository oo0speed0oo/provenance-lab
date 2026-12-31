"""Web server. Files are written to a temp file, analysed, and deleted. Nothing is kept."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import __version__, extra, media, pipeline, settings
from .stages import detectors

MAX_IMAGE = settings.max_image_mb() << 20
MAX_VIDEO = settings.max_video_mb() << 20
WEB = Path(__file__).resolve().parents[1] / "web"

app = FastAPI(title="Provenance Lab", version=__version__)


@app.get("/api/health")
def health():
    return {"ok": True, "version": __version__, "power": settings.power()}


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


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    path = await _save_upload(file)

    def stream():
        try:
            for ev in pipeline.run(path):
                yield json.dumps(ev) + "\n"
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

    return StreamingResponse(stream(), media_type="application/x-ndjson", headers={"Cache-Control": "no-store"})


# ---- Extra check (slow, local vision model). One at a time: the graphics cards may be shared. ----
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()


def _extra_worker(job_id: str, path: str):
    job = JOBS[job_id]
    try:
        for ev in extra.run(path):
            with JOBS_LOCK:
                if ev["type"] == "start":
                    job.update(model=ev["model"], total=ev["total"])
                elif ev["type"] == "note":
                    job["notes"].append(ev)
                    job["step"] = ev["index"]
                elif ev["type"] == "done":
                    job.update(state="done", tally=ev["tally"], failed=ev["failed"])
                elif ev["type"] == "error":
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
async def extra_info():
    return await run_in_threadpool(extra.info)


@app.post("/api/extra")
async def extra_start(file: UploadFile = File(...)):
    status = await run_in_threadpool(extra.info)
    if not status["available"]:
        raise HTTPException(503, status["message"])
    with JOBS_LOCK:
        for k in [k for k, j in JOBS.items() if j.get("finished") and time.time() - j["finished"] > 3600]:
            del JOBS[k]
        if any(j["state"] == "running" for j in JOBS.values()):
            raise HTTPException(409, "An extra check is already running. Wait for it to finish.")
        job_id = uuid.uuid4().hex[:12]
        JOBS[job_id] = {"state": "running", "notes": [], "step": 0, "total": 0, "model": status["model"], "started": time.time()}
    try:
        path = await _save_upload(file)
    except BaseException:
        with JOBS_LOCK:
            JOBS.pop(job_id, None)
        raise
    threading.Thread(target=_extra_worker, args=(job_id, path), daemon=True).start()
    return {"id": job_id}


@app.get("/api/extra/{job_id}")
def extra_status(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(404, "Unknown extra check.")
        return {**{k: v for k, v in job.items() if k != "finished"}, "seconds": int(time.time() - job["started"]), "disclaimer": extra.DISCLAIMER}


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


if WEB.exists():
    app.mount("/static", StaticFiles(directory=WEB), name="static")
