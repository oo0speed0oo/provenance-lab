import io
import json
import struct

import numpy as np
import pytest

from plab import pipeline, samples, verdict
from plab.stages import classic, detectors, provenance
from plab.stages.detectors import StubDetector
from plab.types import Signal, Vote


@pytest.fixture(scope="session")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("media")
    samples.save_jpeg(samples.make("real"), str(d / "real.jpg"), 88)
    samples.save_jpeg(samples.make("ai"), str(d / "ai.jpg"), 95)
    samples.make_video(str(d / "clip.mp4"))
    return d


def events(path, dets=None):
    return list(pipeline.run(str(path), dets))


def final(evs):
    return next(e for e in evs if e["type"] == "verdict")["verdict"]


def test_real_and_ai_samples_differ_in_grain(files):
    nr = classic.noise_stats(classic.resid(classic.to_gray(samples.make("real"))))
    na = classic.noise_stats(classic.resid(classic.to_gray(samples.make("ai"))))
    assert nr["floor"] > 3 > na["floor"]


def test_spectrum_finds_periodic_peaks_only_in_patterned_image():
    plain = classic.spectrum(classic.to_gray(samples.make("real")))
    patt = classic.spectrum(classic.to_gray(samples.make("ai")))
    assert patt["count"] > plain["count"]


def test_pipeline_event_order_image(files):
    evs = events(files / "real.jpg")
    types = [e["type"] for e in evs]
    assert types[0] == "plan" and types[-1] == "verdict"
    done = [e["id"] for e in evs if e["type"] == "stage_done"]
    assert done == ["provenance", "classic", "detectors", "localization", "verdict"]
    classic_ev = next(e for e in evs if e["type"] == "stage_done" and e["id"] == "classic")
    assert len(classic_ev["panels"]) == 11
    assert classic_ev["panels"][0]["png"].startswith("data:image/png;base64,")


def test_pixel_hints_alone_never_say_ai(files):
    for name in ("real.jpg", "ai.jpg"):
        v = final(events(files / name))
        assert v["call"] != "ai" and v["level"] != "confirmed"


def test_ai_marker_in_file_is_confirmed(files, tmp_path):
    data = (files / "ai.jpg").read_bytes()
    marked = data[:2] + b"\xff\xfe\x00\x40http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia" + data[2:]
    p = tmp_path / "marked.jpg"
    p.write_bytes(marked)
    v = final(events(p))
    assert v["call"] == "ai" and v["level"] == "confirmed" and v["strong"]


def test_generator_name_detected(files, tmp_path):
    data = (files / "real.jpg").read_bytes()
    p = tmp_path / "mj.jpg"
    p.write_bytes(data[:2] + b"\xff\xfe\x00\x20Made with Midjourney v6" + data[2:])
    r = provenance.run(str(p), "image")
    assert any(s.strong and "Midjourney" in s.text for s in r.signals)


def test_png_generator_chunk(tmp_path):
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo

    info = PngInfo()
    info.add_text("parameters", "a cat, Steps: 20, Sampler: Euler a, Seed: 1")
    p = tmp_path / "sd.png"
    Image.fromarray(samples.make("ai")).save(p, pnginfo=info)
    r = provenance.run(str(p), "image")
    assert any(s.strong for s in r.signals)


def test_exif_camera_gives_real_hint(tmp_path, files):
    from PIL import Image

    im = Image.open(files / "real.jpg")
    ex = Image.Exif()
    ex[0x010F], ex[0x0110] = "Canon", "EOS R5"
    ex.get_ifd(0x8769)[0x8827] = 200
    p = tmp_path / "cam.jpg"
    im.save(p, exif=ex)
    r = provenance.run(str(p), "image")
    assert r.extra["has_camera"] and any(s.dir == "real" for s in r.signals)


def test_detector_votes_and_disagreement(files):
    dets = [StubDetector({"id": "a", "value": .9}), StubDetector({"id": "b", "value": .85}), StubDetector({"id": "c", "value": .2})]
    v = final(events(files / "real.jpg", dets))
    assert v["total_votes"] == 3 and v["ai_votes"] == 2 and v["real_votes"] == 1 and v["disagreement"]
    # a 2-1 split plus real-looking grain is not enough to lean either way
    assert v["call"] == "unsure"


def test_contested_but_strong_majority_leans_ai_and_says_contested(files):
    dets = [StubDetector({"id": "a", "value": .95}), StubDetector({"id": "b", "value": .9}), StubDetector({"id": "c", "value": .3})]
    v = final(events(files / "ai.jpg", dets))
    assert v["call"] == "ai" and v["level"] == "leans" and "contested" in v["label"]


def test_unanimous_detectors_lean_ai_but_never_confirm(files):
    dets = [StubDetector({"id": i, "value": .95}) for i in "abc"]
    v = final(events(files / "ai.jpg", dets))
    assert v["call"] == "ai" and v["level"] == "leans" and not v["strong"]


def test_broken_detector_does_not_break_report(files):
    class Boom(StubDetector):
        def predict(self, rgb):
            raise RuntimeError("weights missing")

    ok = StubDetector({"id": "ok", "value": .1})
    boom = Boom({"id": "boom"})
    evs = events(files / "real.jpg", [boom, ok])
    det = next(e for e in evs if e["type"] == "stage_done" and e["id"] == "detectors")
    assert det["status"] == "done" and len(det["votes"]) == 1 and det["extra"]["errors"]


def test_video_pipeline(files):
    evs = events(files / "clip.mp4")
    done = [e["id"] for e in evs if e["type"] == "stage_done"]
    assert done == ["provenance", "video", "classic", "detectors", "localization", "verdict"]
    vid = next(e for e in evs if e["type"] == "stage_done" and e["id"] == "video")
    assert vid["status"] == "done" and {"frames", "temporal"} <= {p["id"] for p in vid["panels"]}
    assert any("extra doubt" in n for n in final(evs)["notes"])


def test_video_with_stub_detectors_runs_on_frames(files):
    evs = events(files / "clip.mp4", [StubDetector({"id": "s", "value": .8})])
    det = next(e for e in evs if e["type"] == "stage_done" and e["id"] == "detectors")
    assert det["votes"][0]["frames"] > 1


def test_rejects_garbage(tmp_path):
    p = tmp_path / "x.jpg"
    p.write_bytes(b"not an image at all" * 10)
    evs = events(p)
    assert evs[0]["type"] == "error"


def test_rejects_heic_with_helpful_message(tmp_path, monkeypatch):
    from plab import media
    monkeypatch.setattr(media, "HEIC_OK", False)          # as on a machine without pillow-heif
    p = tmp_path / "x.heic"
    p.write_bytes(b"\x00\x00\x00\x18ftypheic" + b"\x00" * 60)
    assert "JPG or PNG" in events(p)[0]["message"] and "pillow-heif" in events(p)[0]["message"]


def test_corrupt_heic_gives_a_clean_error_when_support_is_on(tmp_path, monkeypatch):
    from plab import media
    monkeypatch.setattr(media, "HEIC_OK", True)
    p = tmp_path / "x.heic"
    p.write_bytes(b"\x00\x00\x00\x18ftypheic" + b"\x00" * 60)
    evs = events(p)
    assert any(e["type"] in ("error", "stage_done") for e in evs)       # no crash


def test_verdict_math():
    weak = [Signal("ai", .6, "a", ""), Signal("ai", .5, "b", "")]
    assert verdict.combine(weak, [])["call"] == "unsure"
    real = [Signal("real", -1, "a", ""), Signal("real", -.4, "b", "")]
    assert verdict.combine(real, [])["call"] == "real"
    votes = [Vote("a", "A", .9), Vote("b", "B", .9)]
    assert verdict.combine([], votes)["call"] == "ai"


def test_server_end_to_end(files):
    from fastapi.testclient import TestClient

    from plab.server import app

    c = TestClient(app)
    assert c.get("/api/health").json()["ok"]
    assert "Provenance Lab" in c.get("/").text
    with open(files / "real.jpg", "rb") as f:
        r = c.post("/api/analyze", files={"file": ("a.jpg", f, "image/jpeg")})
    evs = [json.loads(l) for l in r.text.splitlines()]
    assert evs[0]["type"] == "plan" and any(e["type"] == "verdict" for e in evs)
    assert evs[-1]["type"] == "saved"          # the private edition keeps each check in its library
    r = c.post("/api/analyze", files={"file": ("a.txt", b"hello world" * 20, "text/plain")})
    assert json.loads(r.text.splitlines()[0])["type"] == "error"
