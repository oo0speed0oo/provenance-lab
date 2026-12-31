import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from plab import models

YAML = """# keep this comment
detectors:
  - id: good
    name: "Good one"
    kind: hf
    model: "someone/good-detector"
    license: "UNVERIFIED - check model card"
    enabled: false
    note: "x"

  - id: nc
    name: "Research one"
    kind: hf
    model: "someone/research-only"
    license: "UNVERIFIED - check model card"
    enabled: false

  - id: gone
    name: "Missing"
    kind: hf
    model: "someone/does-not-exist"
    license: "UNVERIFIED"
    enabled: false

  - id: demo
    name: "Stub"
    kind: stub
    value: 0.7
    license: "n/a"
    enabled: false
"""


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    p = tmp_path / "detectors.yaml"
    p.write_text(YAML)
    monkeypatch.setenv("PLAB_DETECTORS", str(p))

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def do_GET(self):
            data = {"/api/models/someone/good-detector": {"cardData": {"license": "apache-2.0"}, "pipeline_tag": "image-classification", "downloads": 5},
                    "/api/models/someone/research-only": {"tags": ["license:cc-by-nc-4.0"], "gated": True, "pipeline_tag": "image-classification"}}.get(self.path)
            self.send_response(200 if data else 404)
            self.end_headers()
            self.wfile.write(json.dumps(data or {}).encode())

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("HF_ENDPOINT", f"http://127.0.0.1:{srv.server_port}")
    yield p
    srv.shutdown()


def collect():
    out = []
    return out, out.append


def test_list(cfg):
    out, say = collect()
    assert models.cmd_list(say) == 0
    assert "good" in out[0] and "off" in out[0]


def test_licenses_report_and_write(cfg):
    out, say = collect()
    rc = models.cmd_licenses(write=True, say=say)
    text = "\n".join(out)
    assert "apache-2.0" in text and "permissive" in text
    assert "cc-by-nc-4.0" in text and "NOT clearly free" in text and "gated" in text
    assert "not found on Hugging Face" in text and rc == 1                     # the missing one is flagged
    written = cfg.read_text()
    assert "# keep this comment" in written                                     # comments survive
    assert 'license: "apache-2.0 (from model card' in written
    assert "someone/good-detector" in written


def test_enable_is_refused_until_license_checked(cfg):
    out, say = collect()
    assert models.cmd_enable("good", say=say) == 1 and "UNVERIFIED" in out[0]
    assert "enabled: false" in cfg.read_text()
    models.cmd_licenses(write=True, say=lambda *_: None)
    assert models.cmd_enable("good", say=say) == 0
    text = cfg.read_text()
    assert text.count("enabled: true") == 1 and "# keep this comment" in text
    assert models.cmd_enable("nc", force=True, say=say) == 0                    # explicit override
    assert models.cmd_enable("good", on=False, say=say) == 0 and text.count("enabled: true") == 1
    with pytest.raises(ValueError):
        models.cmd_enable("nope")


def test_test_command_with_stub(cfg):
    out, say = collect()
    assert models.cmd_test("demo", say=say) == 0
    assert "70.0% AI" in "\n".join(out) and "smoke test" in "\n".join(out)


def test_test_command_reports_a_failing_model(cfg, monkeypatch):
    def boom(self, rgb):
        raise RuntimeError("weights missing")
    monkeypatch.setattr("plab.stages.detectors.HFDetector.predict", boom)
    out, say = collect()
    assert models.cmd_test("good", say=say) == 1 and "FAILED: RuntimeError: weights missing" in "\n".join(out)


def test_hf_unreachable_is_plain(monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT", "http://127.0.0.1:9")
    with pytest.raises(RuntimeError, match="could not reach Hugging Face"):
        models.hf_info("a/b", timeout=2)
