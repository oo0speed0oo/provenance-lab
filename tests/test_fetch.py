import json
import os
import stat
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi.testclient import TestClient

from plab import fetch, samples


@pytest.fixture(scope="module")
def jpg_bytes(tmp_path_factory):
    p = tmp_path_factory.mktemp("f") / "p.jpg"
    samples.save_jpeg(samples.make("real"), str(p), 88)
    return p.read_bytes()


@pytest.fixture
def site(jpg_bytes):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def do_GET(self):
            routes = {
                "/photo.jpg": (200, "image/jpeg", jpg_bytes, {}),
                "/photo-noext": (200, "application/octet-stream", jpg_bytes, {"Content-Disposition": 'attachment; filename="holiday pic.jpg"'}),
                "/page": (200, "text/html", b"<html>hello</html>", {}),
                "/fake.jpg": (200, "image/jpeg", b"<html>not really</html>" * 5, {}),
                "/gone": (404, "text/plain", b"no", {}),
                "/blocked": (403, "text/plain", b"no", {}),
                "/hop": (302, "text/plain", b"", {"Location": "/photo.jpg"}),
                "/to-private": (302, "text/plain", b"", {"Location": "http://169.254.169.254/latest/meta-data/"}),
                "/loop": (302, "text/plain", b"", {"Location": "/loop"}),
                "/huge": (200, "image/jpeg", jpg_bytes, {"Content-Length": str(10 << 30)}),
            }
            code, ctype, body, extra = routes.get(self.path.split("?")[0], (404, "text/plain", b"", {}))
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            if "Content-Length" not in extra:
                self.send_header("Content-Length", str(len(body)))
            for k, v in extra.items():
                self.send_header(k, v)
            self.end_headers()
            if code == 200 and "Content-Length" in extra:
                return
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://example.test:{srv.server_port}"
    srv.shutdown()


@pytest.fixture
def pretend_public(monkeypatch):
    """Make example.test resolve to this machine and count it as public, so the download path can be tested offline.
    Every other address keeps the real rules."""
    real = fetch._is_public
    monkeypatch.setattr(fetch, "_resolve", lambda host, port: ["127.0.0.1"] if host == "example.test" else __import__("socket").getaddrinfo and [host])
    monkeypatch.setattr(fetch, "_is_public", lambda ip: True if ip == "127.0.0.1" else real(ip))


# ---------- the guard itself (no network needed) ----------

@pytest.mark.parametrize("ip", ["127.0.0.1", "10.1.2.3", "192.168.1.5", "172.16.0.9", "169.254.169.254", "100.101.211.49", "100.64.0.1",
                                "0.0.0.0", "::1", "fe80::1", "fc00::1", "::ffff:127.0.0.1", "224.0.0.1"])
def test_private_and_special_addresses_are_not_public(ip):
    assert fetch._is_public(ip) is False


@pytest.mark.parametrize("ip", ["8.8.8.8", "93.184.216.34", "2606:4700:4700::1111"])
def test_public_addresses_are_public(ip):
    assert fetch._is_public(ip) is True


@pytest.mark.parametrize("url", ["http://127.0.0.1/a.jpg", "http://localhost/a.jpg", "http://[::1]/a.jpg", "http://2130706433/a.jpg",
                                 "http://0x7f.0.0.1/a.jpg", "http://100.101.211.49:8000/", "http://169.254.169.254/latest/meta-data/",
                                 "http://192.168.0.1/", "http://10.0.0.1/"])
def test_private_targets_are_refused(url, tmp_path):
    with pytest.raises(fetch.FetchError):
        fetch.fetch(url, str(tmp_path), 1 << 20)


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://example.com/a.jpg", "gopher://x/", "javascript:alert(1)", "http://user:pw@example.com/a.jpg", "notalink", "", "http://", "x" * 3000])
def test_bad_links_are_refused(url, tmp_path):
    with pytest.raises(fetch.FetchError):
        fetch.fetch(url, str(tmp_path), 1 << 20)


def test_query_and_fragment_are_stripped_for_notes():
    assert fetch.clean_url("https://a.example/p/x.jpg?token=SECRET#frag") == "https://a.example/p/x.jpg"


def test_social_hosts():
    assert fetch.host_matches("scontent.cdninstagram.com", fetch.SOCIAL) and fetch.host_matches("www.tiktok.com", fetch.SOCIAL)
    assert not fetch.host_matches("nottiktok.com", fetch.SOCIAL) and not fetch.host_matches("example.com", fetch.SOCIAL)


# ---------- downloading (local stand-in website) ----------

def test_download_photo_and_names(site, pretend_public, tmp_path):
    got = fetch.fetch(site + "/photo.jpg?x=1", str(tmp_path), 50 << 20)
    assert got["name"] == "photo.jpg" and os.path.getsize(got["path"]) > 1000 and got["limited"] is False
    assert fetch.fetch(site + "/photo-noext", str(tmp_path), 50 << 20)["name"] == "holiday pic.jpg"
    assert fetch.fetch(site + "/hop", str(tmp_path), 50 << 20)["name"] == "photo.jpg"          # follows a redirect


def test_redirect_to_a_private_address_is_blocked(site, pretend_public, tmp_path):
    with pytest.raises(fetch.FetchError, match="private network"):
        fetch.fetch(site + "/to-private", str(tmp_path), 1 << 20)


@pytest.mark.parametrize("path,msg", [("/page", "web page"), ("/fake.jpg", "did not give a photo"), ("/gone", "404"), ("/blocked", "block downloads"),
                                      ("/loop", "too many times"), ("/huge", "too big")])
def test_download_problems_have_plain_messages(site, pretend_public, tmp_path, path, msg):
    with pytest.raises(fetch.FetchError, match=msg):
        fetch.fetch(site + path, str(tmp_path), 50 << 20)
    assert not [f for f in os.listdir(tmp_path)]                                              # nothing left behind


def test_size_limit_while_streaming(site, pretend_public, tmp_path):
    with pytest.raises(fetch.FetchError, match="too big"):
        fetch.fetch(site + "/photo.jpg", str(tmp_path), 1000)


# ---------- endpoint ----------

def _events(r):
    return [json.loads(x) for x in r.text.splitlines() if x.strip()]


def test_endpoint_checks_a_link_and_saves_it(site, pretend_public):
    from plab.server import app
    c = TestClient(app)
    r = c.post("/api/analyze-url", data={"url": site + "/photo.jpg?secret=abc"})
    evs = _events(r)
    assert evs[0]["type"] == "source" and evs[0]["limited"] is False and "secret" not in evs[0]["url"]
    assert any(e["type"] == "verdict" for e in evs) and evs[-1]["type"] == "saved"
    item = c.get("/api/library").json()["items"][0]
    assert item["name"] == "photo.jpg" and item["note"].startswith("Source: http://example.test") and "secret" not in item["note"]
    assert c.get(f"/api/library/items/{item['id']}").json()["events"][0]["type"] == "source"      # warning replays later


def test_endpoint_errors_and_switch(site, pretend_public, monkeypatch):
    from plab.server import app
    c = TestClient(app)
    r = c.post("/api/analyze-url", data={"url": "http://192.168.1.10:9/x.jpg"})
    assert r.status_code == 400 and "private network" in r.json()["detail"]
    assert c.post("/api/analyze-url", data={"url": site + "/page"}).status_code == 400
    assert c.get("/api/health").json()["links"] is True
    monkeypatch.setenv("PLAB_LINKS", "off")
    assert c.post("/api/analyze-url", data={"url": site + "/photo.jpg"}).status_code == 404
    assert c.get("/api/health").json()["links"] is False


# ---------- yt-dlp (stand-in program) ----------

@pytest.mark.skipif(sys.platform == "win32", reason="uses a shell script as a stand-in program")
def test_ytdlp_used_only_for_listed_sites(tmp_path, monkeypatch, jpg_bytes):
    bindir = tmp_path / "bin"; bindir.mkdir()
    (tmp_path / "sample.jpg").write_bytes(jpg_bytes)
    log = tmp_path / "calls.txt"
    exe = bindir / "yt-dlp"
    exe.write_text(f'#!/bin/sh\necho "$@" >> {log}\ncp {tmp_path}/sample.jpg item.jpg\n')
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    out = tmp_path / "out"; out.mkdir()
    got = fetch.get("https://www.instagram.com/p/ABC123/?igsh=zzz", str(out), 50 << 20)
    assert got["limited"] is True and got["name"] == "item.jpg" and os.path.getsize(got["path"]) == len(jpg_bytes)
    call = log.read_text()
    assert " -- https://www.instagram.com/p/ABC123/" in call and "--no-playlist" in call
    with pytest.raises(fetch.FetchError):
        fetch.get("https://evil.example.org/p/1", str(out), 1 << 20)       # not listed: never handed to yt-dlp
    assert log.read_text().count("\n") == 1
    with pytest.raises(fetch.FetchError):
        fetch.fetch_social("https://evil.example.org/p/1", str(out), 1 << 20)


def test_ytdlp_failure_is_explained(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"; bindir.mkdir()
    exe = bindir / "yt-dlp"
    exe.write_text("#!/bin/sh\necho 'ERROR: login required' >&2\nexit 1\n")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    with pytest.raises(fetch.FetchError, match="login required"):
        fetch.get("https://www.tiktok.com/@a/video/1", str(tmp_path), 1 << 20)
