import csv
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from plab import extra, samples, scoring


class FakeOllama:
    """Stands in for Ollama so the extra check can be tested without a real model."""

    def __init__(self, models=("qwen3:8b", "llama3.2-vision:11b"), answer="- the left hand looks odd\nOpinion: AI", delay=0.0, loaded=()):
        self.calls, self.unloads, self.models, self.answer, self.delay = [], [], list(models), answer, delay
        self.caps = {}
        self.sizes = {}
        self.loaded = list(loaded)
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
                if self.path == "/api/ps":
                    return self._send({"models": [{"name": m, "size": 9_000_000_000} for m in outer.loaded]})
                self._send({"models": [{"name": m, "size": outer.sizes.get(m, 5_000_000_000)} for m in outer.models]})

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(n))
                if self.path == "/api/show":
                    default = ["completion", "vision"] if "vision" in payload.get("model", "") else ["completion"]
                    return self._send({"capabilities": outer.caps.get(payload.get("model"), default)})
                if self.path == "/api/ps":
                    return self._send({"models": [{"name": m, "size": 9_000_000_000} for m in outer.loaded]})
                if not payload.get("messages"):
                    outer.unloads.append(payload.get("model"))
                    if payload.get("model") in outer.loaded:
                        outer.loaded.remove(payload.get("model"))
                    return self._send({})
                outer.calls.append(payload)
                # streaming answer, like the real thing: a few small chunks, the first one after the delay
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                time.sleep(outer.delay)
                try:
                    words = outer.answer.split(" ")
                    for i, w in enumerate(words):
                        self.wfile.write((json.dumps({"message": {"content": w + (" " if i < len(words) - 1 else "")}, "done": False}) + "\n").encode())
                        self.wfile.flush()
                    self.wfile.write((json.dumps({"message": {"content": ""}, "done": True}) + "\n").encode())
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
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
    monkeypatch.setenv("PLAB_OLLAMA_MODEL", "llama3.2-vision:11b")
    assert extra.pick_model() == "llama3.2-vision:11b"
    monkeypatch.setenv("PLAB_OLLAMA_MODEL", "qwen3:8b")          # installed, but cannot read images
    with pytest.raises(extra.ExtraUnavailable, match="can't read images"):
        extra.pick_model()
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
    assert fake.unloads == ['llama3.2-vision:11b']   # GPU freed afterwards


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
        yield   # makes this a generator, like the real one
    monkeypatch.setattr(extra, "_ask_stream", boom)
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


# ---------- model picker, consent, cancel, limit ----------

def test_default_is_largest_vision_model_and_list_marks_vision(monkeypatch):
    f = FakeOllama(models=("small-vision:3b", "big-vision:27b", "text:70b"), loaded=("text:70b",))
    f.sizes = {"small-vision:3b": 3e9, "big-vision:27b": 17e9, "text:70b": 40e9}
    monkeypatch.setenv("PLAB_OLLAMA_URL", f.url)
    monkeypatch.delenv("PLAB_OLLAMA_MODEL", raising=False)
    try:
        i = extra.info()
        assert i["model"] == "big-vision:27b"
        assert [m["name"] for m in i["models"]] == ["big-vision:27b", "small-vision:3b"]   # text-only model never offered
        assert [m["name"] for m in i["would_unload"]] == ["text:70b"]
        assert extra.info("small-vision:3b")["model"] == "small-vision:3b"
        assert extra.info("gone:1b")["model"] == "big-vision:27b"                           # stale choice falls back
        with pytest.raises(extra.ExtraUnavailable):
            extra.pick_model("text:70b")
    finally:
        f.close()


def test_nothing_is_unloaded_without_a_yes(monkeypatch, media):
    f = FakeOllama(models=("v-vision:7b", "gpt-oss-64k"), loaded=("gpt-oss-64k",))
    monkeypatch.setenv("PLAB_OLLAMA_URL", f.url)
    try:
        evs = list(extra.run(str(media / "a.jpg")))
        assert evs[-1]["type"] == "error" and evs[-1]["need_confirm"] == ["gpt-oss-64k"]
        assert f.unloads == [] and f.calls == []
        evs = list(extra.run(str(media / "a.jpg"), unload_ok=["gpt-oss-64k"]))
        assert any(e["type"] == "unloaded" for e in evs) and evs[-1]["type"] == "done"
        assert "gpt-oss-64k" in f.unloads
    finally:
        f.close()


def test_protected_models_are_never_unloaded(monkeypatch, media):
    f = FakeOllama(models=("v-vision:7b", "llama3.2:3b"), loaded=("llama3.2:3b",))
    monkeypatch.setenv("PLAB_OLLAMA_URL", f.url)
    try:
        evs = list(extra.run(str(media / "a.jpg")))
        assert evs[-1]["type"] == "done" and "llama3.2:3b" not in f.unloads
    finally:
        f.close()


def test_cancel_stops_and_keeps_finished_looks(fake, media):
    seen = {"n": 0}

    def cancel():
        return seen["n"] >= 2

    out = []
    for e in extra.run(str(media / "big.jpg"), cancel=cancel):
        out.append(e)
        if e["type"] == "note":
            seen["n"] += 1
    assert out[-1]["type"] == "stopped" and out[-1]["reason"] == "cancelled"
    assert sum(e["type"] == "note" for e in out) == 2
    assert fake.unloads == ["llama3.2-vision:11b"]


def test_time_limit_stops_a_slow_model(monkeypatch, media):
    f = FakeOllama(delay=6)
    monkeypatch.setenv("PLAB_OLLAMA_URL", f.url)
    try:
        t = time.time()
        evs = list(extra.run(str(media / "a.jpg"), limit=1))
        assert evs[-1]["type"] == "stopped" and evs[-1]["reason"] == "limit"
        assert time.time() - t < 4
    finally:
        f.close()


def test_server_confirm_cancel_and_pick(monkeypatch, media):
    from fastapi.testclient import TestClient
    from plab.server import app
    f = FakeOllama(models=("a-vision:7b", "b-vision:3b", "gpt-oss-64k"), loaded=("gpt-oss-64k",), delay=3)
    monkeypatch.setenv("PLAB_OLLAMA_URL", f.url)
    monkeypatch.delenv("PLAB_OLLAMA_MODEL", raising=False)
    try:
        c = TestClient(app)
        with open(media / "a.jpg", "rb") as fh:
            r = c.post("/api/extra", files={"file": ("a.jpg", fh, "image/jpeg")}, data={"model": "b-vision:3b"})
        assert r.status_code == 409 and r.json()["need_confirm"] == ["gpt-oss-64k"]
        assert f.unloads == []
        with open(media / "a.jpg", "rb") as fh:
            r = c.post("/api/extra", files={"file": ("a.jpg", fh, "image/jpeg")}, data={"model": "b-vision:3b", "unload": "gpt-oss-64k"})
        assert r.status_code == 200
        jid = r.json()["id"]
        time.sleep(0.5)
        assert c.post(f"/api/extra/{jid}/cancel").json()["ok"]
        j = _wait(c, jid, 15)
        assert j["state"] == "stopped" and j["model"] == "b-vision:3b"
        assert "cancel" not in j and c.post("/api/extra/nope/cancel").status_code == 404
    finally:
        f.close()
