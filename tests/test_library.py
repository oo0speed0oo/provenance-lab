import json
import os
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from plab import library, pipeline, samples
from test_extra_and_score import FakeOllama


@pytest.fixture(autouse=True)
def lib(tmp_path, monkeypatch):
    monkeypatch.setenv("PLAB_LIBRARY", str(tmp_path / "lib"))
    monkeypatch.delenv("PLAB_SAVE_SIZE", raising=False)
    return tmp_path / "lib"


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("lm")
    samples.save_jpeg(samples.make("real"), str(d / "beach.jpg"), 88)
    samples.save_jpeg(samples.make("ai", seed=3), str(d / "portrait.jpg"), 95)
    Image.open(d / "beach.jpg").resize((2400, 3600)).save(d / "huge.jpg", quality=92)
    samples.make_video(str(d / "clip.mp4"))
    return d


def keep(path, name=None, **kw):
    evs = [e for e in pipeline.run(str(path)) if e["type"] in ("plan", "stage_done", "verdict")]
    return library.add_item(str(path), name or os.path.basename(path), evs, **kw)


def test_save_and_reopen_with_details(files):
    it = keep(files / "beach.jpg")
    assert it["kind"] == "image" and it["has_copy"] and it["has_panels"] and it["label"]
    rep = library.load_report(it["id"])
    assert rep["item"]["id"] == it["id"]
    panels = [p for e in rep["events"] if e["type"] == "stage_done" for p in e.get("panels", [])]
    assert panels and all(p["png"].startswith("/api/library/items/") for p in panels)
    assert any(e["type"] == "verdict" for e in rep["events"])
    p, mt = library.file_path(it["id"], "panel", 0)
    assert p.read_bytes()[:4] == b"RIFF" and p.read_bytes()[8:12] == b"WEBP"
    assert it["disk_bytes"] < 8_000_000                                  # lossless PNG panels were ~20 MB
    assert library.file_path(it["id"], "thumb")[1] == "image/jpeg"


def test_saved_copy_is_resized_and_size_choices(files):
    big = keep(files / "huge.jpg", size=800)
    p, _ = library.file_path(big["id"], "copy")
    assert max(Image.open(p).size) == 800
    orig = keep(files / "huge.jpg", size=0)
    assert max(Image.open(library.file_path(orig["id"], "copy")[0]).size) == 3600
    assert orig["disk_bytes"] > big["disk_bytes"]


def test_search_and_filters(files):
    a = keep(files / "beach.jpg")
    b = keep(files / "portrait.jpg", name="Mum's portrait.jpg")
    library.update_item(a["id"], note="sent by Kenji on LINE")
    f = library.create_folder("Family")
    library.update_item(b["id"], folder_id=f["id"])
    names = lambda r: sorted(i["name"] for i in r["items"])
    assert names(library.list_items(q="portrait")) == ["Mum's portrait.jpg"]
    assert names(library.list_items(q="kenji")) == ["beach.jpg"]
    assert names(library.list_items(q="family")) == ["Mum's portrait.jpg"]
    assert names(library.list_items(folder=str(f["id"]))) == ["Mum's portrait.jpg"]
    assert names(library.list_items(folder="none")) == ["beach.jpg"]
    assert library.list_items(q="%")["total"] == 0                     # wildcard is literal
    assert library.list_items(q="x' OR 1=1 --")["total"] == 0          # no injection
    assert library.list_items(kind="video")["total"] == 0
    assert library.list_items(sort="name")["items"][0]["name"] == "beach.jpg"
    assert library.list_items(call=a["call"])["total"] >= 1


def test_folders_rename_delete_keeps_items(files):
    f = library.create_folder("  Scans  ")
    assert f["name"] == "Scans"
    with pytest.raises(ValueError):
        library.create_folder("scans")
    with pytest.raises(ValueError):
        library.create_folder("   ")
    it = keep(files / "beach.jpg")
    library.move_items([it["id"]], f["id"])
    assert library.get_item(it["id"])["folder"] == "Scans"
    library.rename_folder(f["id"], "Old scans")
    assert library.get_item(it["id"])["folder"] == "Old scans"
    assert library.delete_folder(f["id"]) == 1
    after = library.get_item(it["id"])
    assert after["folder"] is None and after["folder_id"] is None   # item survives, now Unsorted
    with pytest.raises(KeyError):
        library.move_items([it["id"]], 9999)


def test_delete_removes_files_from_disk(files):
    it = keep(files / "beach.jpg")
    d = library.item_dir(it["id"])
    assert d.exists()
    assert library.delete_items([it["id"], "nonsense", "../../x"]) == 1
    assert not d.exists() and library.stats()["count"] == 0


def test_shrink_frees_space_and_keeps_verdict(files):
    it = keep(files / "huge.jpg", size=0)
    s1 = library.shrink(it["id"], side=600)
    assert s1["disk_bytes"] < it["disk_bytes"] and max(Image.open(library.file_path(it["id"], "copy")[0]).size) == 600
    sm = library.shrink(it["id"], small_panels=True)
    assert sm["has_panels"] and sm["disk_bytes"] < s1["disk_bytes"]
    assert max(Image.open(library.file_path(it["id"], "panel", 0)[0]).size) <= 900
    s2 = library.shrink(it["id"], drop_panels=True)
    assert not s2["has_panels"] and s2["disk_bytes"] < sm["disk_bytes"]
    rep = library.load_report(it["id"])                                 # still opens, just without panels
    assert all(not e.get("panels") for e in rep["events"] if e["type"] == "stage_done")
    assert any(e["type"] == "verdict" for e in rep["events"])
    s3 = library.shrink(it["id"], drop_copy=True)
    assert not s3["has_copy"] and s3["label"] == it["label"]
    with pytest.raises(KeyError):
        library.file_path(it["id"], "copy")


def test_video_item(files):
    it = keep(files / "clip.mp4")
    assert it["kind"] == "video" and not it["has_copy"]                  # big videos are not kept unless asked
    assert library.file_path(it["id"], "thumb")[0].stat().st_size > 500
    kept = keep(files / "clip.mp4", keep_video=True)
    assert kept["has_copy"] and library.file_path(kept["id"], "copy")[1] == "video/mp4"


def test_bad_ids_cannot_escape_the_folder():
    for bad in ("../../etc/passwd", "..", "0123456789abcdeg", "", "A" * 16):
        with pytest.raises(KeyError):
            library.get_item(bad)
        with pytest.raises(KeyError):
            library.item_dir(bad)


# ------------------------------------------------------------ server

def _post_analyze(c, path, **data):
    with open(path, "rb") as fh:
        r = c.post("/api/analyze", files={"file": (os.path.basename(path), fh, "image/jpeg")}, data=data)
    assert r.status_code == 200
    return [json.loads(x) for x in r.text.splitlines() if x.strip()]


def test_server_auto_saves_and_reopens(files):
    from plab.server import app
    c = TestClient(app)
    evs = _post_analyze(c, files / "beach.jpg")
    saved = [e for e in evs if e["type"] == "saved"]
    assert len(saved) == 1 and evs[-1]["type"] == "saved"
    iid = saved[0]["item"]["id"]
    lst = c.get("/api/library").json()
    assert lst["total"] == 1 and lst["count"] == 1 and lst["items"][0]["name"] == "beach.jpg"
    rep = c.get(f"/api/library/items/{iid}").json()
    assert rep["item"]["id"] == iid and any(e["type"] == "verdict" for e in rep["events"])
    assert c.get(f"/api/library/items/{iid}/thumb").headers["content-type"] == "image/jpeg"
    assert c.get(f"/api/library/items/{iid}/copy").status_code == 200
    assert "attachment" in c.get(f"/api/library/items/{iid}/copy?download=1").headers["content-disposition"]
    r = c.patch(f"/api/library/items/{iid}", json={"note": "scan from Dec 30", "name": "scan.jpg"})
    assert r.json()["note"] == "scan from Dec 30"
    fo = c.post("/api/library/folders", json={"name": "Scans"}).json()
    c.patch(f"/api/library/items/{iid}", json={"set_folder": True, "folder_id": fo["id"]})
    assert c.get(f"/api/library?folder={fo['id']}&q=dec").json()["total"] == 1
    c.patch(f"/api/library/items/{iid}", json={"set_folder": True, "folder_id": None})
    assert c.get("/api/library?folder=none").json()["total"] == 1
    assert c.post("/api/library/folders", json={"name": "scans"}).status_code == 400
    assert c.post(f"/api/library/items/{iid}/shrink", json={"drop_panels": True}).json()["has_panels"] is False
    assert c.post("/api/library/bulk", json={"ids": [iid], "action": "delete"}).json()["changed"] == 1
    assert c.get(f"/api/library/items/{iid}").status_code == 404
    assert c.get("/api/library/items/zzzz").status_code == 404
    assert c.post("/api/library/bulk", json={"ids": [], "action": "boom"}).status_code == 400


def test_server_save_off_and_library_off(files, monkeypatch):
    from plab.server import app
    c = TestClient(app)
    evs = _post_analyze(c, files / "beach.jpg", save="0")
    assert not any(e["type"] == "saved" for e in evs) and c.get("/api/library").json()["total"] == 0
    monkeypatch.setenv("PLAB_LIBRARY", "off")
    evs = _post_analyze(c, files / "beach.jpg")
    assert not any(e["type"] == "saved" for e in evs) and any(e["type"] == "verdict" for e in evs)
    assert c.get("/api/library/config").json() == {"enabled": False}
    assert c.get("/api/library").status_code == 404


def test_server_bad_file_is_not_saved(tmp_path):
    from plab.server import app
    c = TestClient(app)
    p = tmp_path / "x.jpg"
    p.write_bytes(b"not an image" * 9)
    evs = _post_analyze(c, p)
    assert any(e["type"] == "error" for e in evs) and not any(e["type"] == "saved" for e in evs)
    assert c.get("/api/library").json()["total"] == 0


def test_extra_notes_attach_to_saved_item(files, monkeypatch):
    from plab.server import app
    f = FakeOllama()
    monkeypatch.setenv("PLAB_OLLAMA_URL", f.url)
    try:
        c = TestClient(app)
        iid = [e for e in _post_analyze(c, files / "huge.jpg") if e["type"] == "saved"][0]["item"]["id"]
        with open(files / "huge.jpg", "rb") as fh:
            jid = c.post("/api/extra", files={"file": ("huge.jpg", fh, "image/jpeg")}, data={"item": iid}).json()["id"]
        for _ in range(100):
            if c.get(f"/api/extra/{jid}").json()["state"] != "running":
                break
            time.sleep(0.2)
        time.sleep(0.3)
        rep = c.get(f"/api/library/items/{iid}").json()
        assert rep["item"]["has_extra"] and len(rep["extra"]["notes"]) == 5
    finally:
        f.close()


# ------------------------------------------------------------ backup and restore

def test_backup_and_restore_roundtrip(files, tmp_path, monkeypatch):
    f = library.create_folder("Family")
    a = keep(files / "beach.jpg"); b = keep(files / "clip.mp4")
    library.update_item(a["id"], note="from Kenji", folder_id=f["id"])
    z = tmp_path / "b.zip"
    r = library.export_zip(str(z))
    assert r["items"] == 2 and r["folders"] == 1
    import zipfile
    names = zipfile.ZipFile(z).namelist()
    assert "index.json" in names and "index.csv" in names and any(n.endswith("report.json.gz") for n in names)
    assert "from Kenji" in zipfile.ZipFile(z).read("index.csv").decode()
    # restore into a brand new library
    monkeypatch.setenv("PLAB_LIBRARY", str(tmp_path / "fresh"))
    out = library.import_zip(str(z))
    assert out == {"added": 2, "skipped": 0, "folders_added": 1}
    got = library.get_item(a["id"])
    assert got["note"] == "from Kenji" and got["folder"] == "Family" and got["has_panels"]
    assert any(e["type"] == "verdict" for e in library.load_report(a["id"])["events"])
    # restoring again changes nothing
    assert library.import_zip(str(z))["added"] == 0 and library.stats()["count"] == 2


def test_restore_rejects_junk_and_hostile_zips(tmp_path):
    import zipfile
    (tmp_path / "x.zip").write_bytes(b"not a zip")
    with pytest.raises(ValueError):
        library.import_zip(str(tmp_path / "x.zip"))
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as w:
        w.writestr("index.json", json.dumps({"app": "provenance-lab", "items": [
            {"id": "0123456789abcdef", "name": "x", "kind": "image", "folder": "../../evil"}]}))
        w.writestr("items/0123456789abcdef/report.json.gz", b"x")
        w.writestr("items/0123456789abcdef/thumb.jpg", b"x")
        w.writestr("items/../../escape.txt", b"nope")
        w.writestr("../escape2.txt", b"nope")
        w.writestr("items/0123456789abcdef/evil.sh", b"nope")
    out = library.import_zip(str(z))
    assert out["added"] == 1
    base = library.root()
    assert not (base.parent / "escape.txt").exists() and not (base / "escape2.txt").exists()
    assert sorted(p.name for p in (base / "items" / "0123456789abcdef").iterdir()) == ["report.json.gz", "thumb.jpg"]
    with zipfile.ZipFile(tmp_path / "n.zip", "w") as w:
        w.writestr("hello.txt", "hi")
    with pytest.raises(ValueError):
        library.import_zip(str(tmp_path / "n.zip"))


def test_server_backup_download_and_restore(files, tmp_path):
    from plab.server import app
    c = TestClient(app)
    _post_analyze(c, files / "beach.jpg")
    r = c.get("/api/library/export")
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip" and "backup" in r.headers["content-disposition"]
    z = tmp_path / "dl.zip"; z.write_bytes(r.content)
    iid = c.get("/api/library").json()["items"][0]["id"]
    c.delete(f"/api/library/items/{iid}")
    assert c.get("/api/library").json()["total"] == 0
    with open(z, "rb") as fh:
        res = c.post("/api/library/import", files={"file": ("b.zip", fh, "application/zip")})
    assert res.json()["added"] == 1 and c.get("/api/library").json()["total"] == 1
    bad = c.post("/api/library/import", files={"file": ("b.zip", b"junk", "application/zip")})
    assert bad.status_code == 400


# ------------------------------------------------------------ shareable report

def test_report_png_and_pdf(files):
    from io import BytesIO
    from plab import report
    it = keep(files / "beach.jpg")
    png, mt, ext = report.render(it["id"], "png")
    im = Image.open(BytesIO(png))
    assert mt == "image/png" and ext == "png" and im.width == 1080 and im.height > 900
    pdf, mt, ext = report.render(it["id"], "pdf")
    assert pdf[:5] == b"%PDF-" and mt == "application/pdf"
    vid = keep(files / "clip.mp4")
    assert report.render(vid["id"], "png")[0][:4] == b"\x89PNG"           # videos work (preview picture)
    jp = keep(files / "beach.jpg", name="\u5e02\u5834\u306e\u5199\u771f \U0001F600.jpg")
    assert report.render(jp["id"], "png")[0][:4] == b"\x89PNG"           # Japanese and emoji names do not crash


def test_report_endpoint(files):
    from plab.server import app
    c = TestClient(app)
    iid = [e for e in _post_analyze(c, files / "beach.jpg") if e["type"] == "saved"][0]["item"]["id"]
    r = c.get(f"/api/library/items/{iid}/report")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png" and "inline" in r.headers["content-disposition"]
    r = c.get(f"/api/library/items/{iid}/report?format=pdf&download=1")
    assert r.content[:5] == b"%PDF-" and "attachment" in r.headers["content-disposition"]
    assert c.get(f"/api/library/items/{iid}/report?format=gif").status_code == 400
    assert c.get("/api/library/items/zzzz/report").status_code == 404


# ------------------------------------------------------------ compare

def test_compare_same_edited_and_different(files, tmp_path):
    base = Image.open(files / "beach.jpg").convert("RGB")
    resaved = tmp_path / "resaved.jpg"; base.resize((300, 450)).save(resaved, quality=60)
    edited = base.copy(); edited.paste((255, 0, 255), (100, 150, 380, 450)); edited.save(tmp_path / "edited.jpg", quality=95)
    a = keep(files / "beach.jpg", size=0)
    b = keep(resaved, size=0)
    c = keep(tmp_path / "edited.jpg", size=0)
    import numpy as np
    rng = np.random.default_rng(5)
    Image.fromarray(rng.integers(0, 255, (24, 16, 3), dtype=np.uint8)).resize((480, 720), Image.NEAREST).save(tmp_path / "other.jpg", quality=95)
    d = keep(tmp_path / "other.jpg", size=0)
    same = library.compare_stats(a["id"], b["id"])
    assert same["similarity"] > 0.95 and "practically the same" in same["summary"]
    ed = library.compare_stats(a["id"], c["id"])
    assert 15 < ed["changed_area_pct"] < 40 and "Same scene" in ed["summary"]
    diff = library.compare_stats(a["id"], d["id"])
    assert "different pictures" in diff["summary"]
    png = library.compare_diff_png(a["id"], c["id"])
    im = Image.open(__import__("io").BytesIO(png))
    assert im.size[0] <= 640 and png[:4] == b"\x89PNG"


def test_compare_endpoint_and_video_fallback(files):
    from plab.server import app
    c = TestClient(app)
    a = [e for e in _post_analyze(c, files / "beach.jpg") if e["type"] == "saved"][0]["item"]["id"]
    v = keep(files / "clip.mp4")["id"]
    r = c.get(f"/api/library/compare?a={a}&b={v}").json()["stats"]
    assert "small preview" in r["note"]
    assert c.get(f"/api/library/compare/diff.png?a={a}&b={v}").headers["content-type"] == "image/png"
    assert c.get(f"/api/library/compare?a={a}&b=nope").status_code == 404


# ------------------------------------------------------------ HEIC (iPhone photos)

def test_heic_photo_is_checked_and_saved_as_a_viewable_jpeg(tmp_path):
    pytest.importorskip("pillow_heif")
    import numpy as np
    from plab import media
    assert media.HEIC_OK
    p = tmp_path / "IMG_0001.HEIC"
    Image.fromarray(samples.make("real")).save(p, quality=80)
    with open(p, "rb") as fh:
        assert media.sniff(fh.read(64)) == "image"
    it = keep(p, size=0)
    cp, mt = library.file_path(it["id"], "copy")
    assert mt == "image/jpeg" and Image.open(cp).format == "JPEG"            # viewable in any browser
    assert it["kind"] == "image" and it["label"]
    assert any(e["type"] == "verdict" for e in library.load_report(it["id"])["events"])
