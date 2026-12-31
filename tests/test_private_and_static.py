import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from plab import pipeline, samples, settings
from plab.stages import classic

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    d = tmp_path_factory.mktemp("m")
    samples.save_jpeg(samples.make("real"), str(d / "a.jpg"), 88)
    samples.save_jpeg(samples.make("ai"), str(d / "b.jpg"), 95)
    samples.make_video(str(d / "c.mp4"))
    return d


def test_power_mode_raises_limits(monkeypatch):
    monkeypatch.delenv("PLAB_POWER", raising=False)
    base = (settings.frames(), settings.crop_limit(), settings.max_video_mb())
    monkeypatch.setenv("PLAB_POWER", "1")
    power = (settings.frames(), settings.crop_limit(), settings.max_video_mb())
    assert all(p > b for p, b in zip(power, base))
    monkeypatch.setenv("PLAB_FRAMES", "7")
    assert settings.frames() == 7


def test_power_mode_adds_multi_quality_ela(media, monkeypatch):
    monkeypatch.delenv("PLAB_POWER", raising=False)
    plain = [e for e in pipeline.run(str(media / "a.jpg")) if e["type"] == "stage_done" and e["id"] == "classic"][0]
    monkeypatch.setenv("PLAB_POWER", "1")
    power = [e for e in pipeline.run(str(media / "a.jpg")) if e["type"] == "stage_done" and e["id"] == "classic"][0]
    assert "elamulti" not in {p["id"] for p in plain["panels"]}
    assert "elamulti" in {p["id"] for p in power["panels"]}


def test_video_gets_motion_consistency_check(media):
    vid = [e for e in pipeline.run(str(media / "c.mp4")) if e["type"] == "stage_done" and e["id"] == "video"][0]
    assert {"flow", "warperr"} <= {p["id"] for p in vid["panels"]}
    mc = [s for s in vid["signals"] if s["title"] == "Motion consistency"]
    assert mc and mc[0]["w"] == 0  # info only, never scored


def test_power_mode_samples_more_frames(media, monkeypatch):
    from plab.stages import video

    monkeypatch.delenv("PLAB_POWER", raising=False)
    f1, _ = video.sample_frames(str(media / "c.mp4"))
    monkeypatch.setenv("PLAB_POWER", "1")
    f2, _ = video.sample_frames(str(media / "c.mp4"))
    assert len(f2) > len(f1)


def test_batch_writes_csv_and_survives_bad_files(media, tmp_path):
    (media / "broken.jpg").write_bytes(b"nope" * 50)
    out = tmp_path / "r.csv"
    r = subprocess.run([sys.executable, "-m", "plab", "batch", str(media), "--out", str(out)], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    rows = list(csv.DictReader(open(out)))
    names = {r["file"] for r in rows}
    assert {"a.jpg", "b.jpg", "c.mp4", "broken.jpg"} <= names
    assert next(r for r in rows if r["file"] == "broken.jpg")["error"]
    assert next(r for r in rows if r["file"] == "a.jpg")["call"] in ("unsure", "real")


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_browser_engine_matches_python_engine(tmp_path):
    """The static edition (web-static/engine.js) must measure the same things as the Python edition."""
    exp = {}
    for k in ("real", "ai"):
        rgb = samples.make(k)
        h, w = rgb.shape[:2]
        (tmp_path / f"{k}.rgb").write_bytes(rgb.tobytes())
        g = classic.to_gray(rgb)
        ns, sp = classic.noise_stats(classic.resid(g)), classic.spectrum(g)
        exp[k] = {"w": w, "h": h, "floor": ns["floor"], "spikes": sp["count"]}
    (tmp_path / "expected.json").write_text(json.dumps(exp))
    r = subprocess.run(["node", str(ROOT / "web-static" / "parity.test.mjs"), str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "ALL OK" in r.stdout
