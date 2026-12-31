"""Web server. Files are written to a temp file, analysed, and deleted. Nothing is kept."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import __version__, media, pipeline, settings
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


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


if WEB.exists():
    app.mount("/static", StaticFiles(directory=WEB), name="static")
