import csv
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from plab import extra, samples, scoring


class FakeOllama:
    """Stands in for Ollama so the extra check can be tested without a real model."""

    def __init__(self, models=("qwen3:8b", "llama3.2-vision:11b"), answer="- the left hand looks odd\nOpinion: AI", delay=0.0):
        self.calls, self.unloads, self.models, self.answer, self.delay = [], 0, list(models), answer, delay
        self.caps = {}
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, obj):
                body = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self._send({"models": [{"name": m} for m in outer.models]})

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(n))
                if self.path == "/api/show":
                    return self._send({"capabilities": outer.caps.get(payload.get("model"), ["completion"])})
                if not payload.get("messages"):
                    outer.unloads += 1
                    return self._send({})
                time.sleep(outer.delay)
                outer.calls.append(payload)
                self._send({"message": {"content": outer.answer}})

        self.srv = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_port}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()


@pytest.fixture
def fake(monkeypatch):
    f = FakeOllama()
    monkeypatch.setenv("PLAB_OLLAMA_URL", f.url)
    monkeypatch.delenv("PLAB_OLLAMA_MODEL", raising=False)
    yield f
    f.close()


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    d = tmp_path_factory.mktemp("x")
    samples.save_jpeg(samples.make("real"), str(d / "a.jpg"), 88)
    samples.make_video(str(d / "c.mp4"))
    from PIL import Image
    Image.open(d / "a.jpg").resize((1000, 1500)).save(d / "big.jpg", quality=90)   # large enough for close-ups
    (d / "junk.jpg").write_bytes(b"not an image at all" * 5)
    return d


# ---------- extra check ----------

def test_picks_the_vision_model_not_the_text_model(fake):
    assert extra.pick_model() == "llama3.2-vision:11b"


def test_uses_ollamas_own_capability_list_even_for_unfamiliar_names(monkeypatch):
    f = FakeOllama(models=("mystery-model:7b", "qwen3:8b"))
    f.caps = {"mystery-model:7b": ["completion", "vision"]}
    monkeypatch.setenv("PLAB_OLLAMA_URL", f.url)
    monkeypatch.delenv("PLAB_OLLAMA_MODEL", raising=False)
    try:
        assert extra.pick_model() == "mystery-model:7b"
    finally:
        f.close()


def test_env_model_override_and_missing(fake, monkeypatch):
    monkeypatch.setenv("PLAB_OLLAMA_MODEL", "qwen3:8b")
    assert extra.pick_model() == "qwen3:8b"
    monkeypatch.setenv("PLAB_OLLAMA_MODEL", "nope")
    with pytest.raises(extra.ExtraUnavailable):
        extra.pick_model()


def test_no_vision_model_gives_plain_message(monkeypatch):
    f = FakeOllama(models=("qwen3:8b",))
    monkeypatch.setenv("PLAB_OLLAMA_URL", f.url)
    monkeypatch.delenv("PLAB_OLLAMA_MODEL", raising=False)
    try:
        i = extra.info()
        assert not i["available"] and "ollama pull" in i["message"] and "qwen3:8b" in i["message"]
    finally:
        f.close()


def test_ollama_not_running(monkeypatch):
    monkeypatch.setenv("PLAB_OLLAMA_URL", "http://127.0.0.1:9")
    i = extra.info()
    assert not i["available"] and "Could not reach Ollama" in i["message"]


def test_image_extra_is_whole_plus_four_closeups_and_unloads(fake, media):
    evs = list(extra.run(str(media / "big.jpg")))
    assert evs[0]["type"] == "start" and evs[0]["total"] == 5
    notes = [e for e in evs if e["type"] == "note"]
    assert [n["label"] for n in notes][:2] == ["Whole image", "Close-up: top-left"]
    assert all(n["opinion"] == "ai" for n in notes)
    assert evs[-1]["type"] == "done" and evs[-1]["tally"]["ai"] == 5
    assert len(fake.calls) == 5 and all(c["messages"][0]["images"] for c in fake.calls)
    assert fake.unloads == 1                        # GPU freed afterwards


def test_video_extra_uses_frames(fake, media, monkeypatch):
    monkeypatch.setenv("PLAB_EXTRA_FRAMES", "3")
    evs = list(extra.run(str(media / "c.mp4")))
    assert evs[0]["total"] == 3
    assert sum(e["type"] == "note" for e in evs) == 3


def test_junk_file_and_unavailable_do_not_crash(fake, media):
    evs = list(extra.run(str(media / "junk.jpg")))
    assert evs[-1]["type"] == "error"


def test_extra_never_touches_the_verdict(fake, media):
    from plab import pipeline
    before = [e for e in pipeline.run(str(media / "a.jpg")) if e["type"] == "verdict"][0]["verdict"]
    list(extra.run(str(media / "a.jpg")))
    after = [e for e in pipeline.run(str(media / "a.jpg")) if e["type"] == "verdict"][0]["verdict"]
    assert before == after


def test_model_failure_is_reported_per_look(fake, media, monkeypatch):
    def boom(*a, **k):
        raise OSError("model crashed")
    monkeypatch.setattr(extra, "_ask", boom)
    evs = list(extra.run(str(media / "big.jpg")))
    assert evs[-1]["type"] == "done" and evs[-1]["failed"] == 5


# ---------- server endpoints ----------

def _wait(c, jid, timeout=30):
    t = time.time()
    while time.time() - t < timeout:
        j = c.get(f"/api/extra/{jid}").json()
        if j["state"] != "running":
            return j
        time.sleep(0.2)
    raise AssertionError("extra job never finished")


def test_server_extra_flow(fake, media):
    from fastapi.testclient import TestClient
    from plab.server import app
    c = TestClient(app)
    assert c.get("/api/extra-info").json()["available"] is True
    with open(media / "big.jpg", "rb") as fh:
        r = c.post("/api/extra", files={"file": ("a.jpg", fh, "image/jpeg")})
    assert r.status_code == 200
    j = _wait(c, r.json()["id"])
    assert j["state"] == "done" and len(j["notes"]) == 5 and "never changes" in j["disclaimer"]
    assert c.get("/api/extra/doesnotexist").status_code == 404


def test_server_extra_one_at_a_time(media, monkeypatch):
    from fastapi.testclient import TestClient
    from plab.server import app
    f = FakeOllama(delay=2.5)
    monkeypatch.setenv("PLAB_OLLAMA_URL", f.url)
    try:
        c = TestClient(app)
        with open(media / "a.jpg", "rb") as fh:
            first = c.post("/api/extra", files={"file": ("a.jpg", fh, "image/jpeg")})
        with open(media / "a.jpg", "rb") as fh:
            second = c.post("/api/extra", files={"file": ("a.jpg", fh, "image/jpeg")})
        assert first.status_code == 200 and second.status_code == 409
        _wait(c, first.json()["id"])
    finally:
        f.close()


def test_server_extra_when_ollama_missing(monkeypatch, media):
    from fastapi.testclient import TestClient
    from plab.server import app
    monkeypatch.setenv("PLAB_OLLAMA_URL", "http://127.0.0.1:9")
    c = TestClient(app)
    with open(media / "a.jpg", "rb") as fh:
        r = c.post("/api/extra", files={"file": ("a.jpg", fh, "image/jpeg")})
    assert r.status_code == 503 and "Ollama" in r.json()["detail"]


# ---------- scoring ----------

def test_auc_values():
    assert scoring.auc([0, 1], [2, 3]) == 1.0
    assert scoring.auc([2, 3], [0, 1]) == 0.0
    assert scoring.auc([1, 1], [1, 1]) == 0.5
    assert scoring.auc([], [1]) is None


def test_summarize_counts():
    rows = [
        {"truth": "real", "call": "real", "score": "-2"}, {"truth": "real", "call": "ai", "score": "2"},
        {"truth": "real", "call": "unsure", "score": "0"}, {"truth": "ai", "call": "ai", "score": "3"},
        {"truth": "ai", "call": "real", "score": "-1.5"}, {"truth": "ai", "call": "unsure", "score": "0.2"},
        {"truth": "ai", "error": "broken"},
    ]
    s = scoring.summarize(rows)
    assert (s["right"], s["wrong"], s["unsure"], s["errors"]) == (2, 2, 2, 1)
    assert s["false_alarms"] == 1 and s["misses"] == 1 and s["accuracy_when_it_calls"] == 0.5
    assert "false alarms" in scoring.report(s).lower()


def test_score_folder_end_to_end(tmp_path):
    for k in ("real", "ai"):
        (tmp_path / k).mkdir()
    for i in range(3):
        samples.save_jpeg(samples.make("real", seed=i), str(tmp_path / "real" / f"r{i}.jpg"), 88)
        samples.save_jpeg(samples.make("ai", seed=i), str(tmp_path / "ai" / f"a{i}.jpg"), 95)
    (tmp_path / "ai" / "broken.jpg").write_bytes(b"garbage" * 10)
    out = tmp_path / "out.csv"
    lines = []
    s = scoring.run_score(str(tmp_path), str(out), say=lines.append)
    assert s["files"] == 7 and s["errors"] == 1 and s["real_n"] == 3 and s["ai_n"] == 3
    assert s["auc"] is not None and s["auc"] > 0.5      # synthetic grain-vs-smooth is separable
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == 7 and {r["truth"] for r in rows} == {"real", "ai"}
    assert any(r["error"] for r in rows)
    assert "Careful" in scoring.report(s)


def test_score_missing_folders(tmp_path):
    with pytest.raises(ValueError, match="Missing folder"):
        scoring.collect(str(tmp_path))
