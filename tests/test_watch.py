import os
import shutil
import time

import pytest

from plab import library, samples, watch


@pytest.fixture
def inbox(tmp_path):
    d = tmp_path / "inbox"
    d.mkdir()
    return d


def put(inbox, name, kind="real"):
    p = inbox / name
    samples.save_jpeg(samples.make(kind), str(p), 90)
    old = time.time() - 30
    os.utime(p, (old, old))
    return p


def test_files_wait_one_pass_then_get_checked_and_saved(inbox):
    put(inbox, "a.jpg"); put(inbox, "b.jpg", "ai")
    (inbox / "notes.txt").write_text("ignore me")
    state = {}
    assert watch.scan_once(inbox, state, say=lambda *_: None) == []          # first sight: just noted
    done = watch.scan_once(inbox, state, say=lambda *_: None)
    assert sorted(d["file"] for d in done) == ["a.jpg", "b.jpg"] and all(d["status"] == "done" for d in done)
    assert library.stats()["count"] == 2
    assert library.list_items(q="b.jpg")["total"] == 1
    assert watch.scan_once(inbox, state, say=lambda *_: None) == []          # never checked twice
    assert library.stats()["count"] == 2


def test_half_copied_file_is_left_alone_until_stable(inbox):
    p = put(inbox, "a.jpg")
    state = {}
    watch.scan_once(inbox, state, say=lambda *_: None)
    with open(p, "ab") as fh:                       # file grows between passes: still being copied
        fh.write(b"\0" * 10)
    assert watch.scan_once(inbox, state, say=lambda *_: None) == []
    assert watch.scan_once(inbox, state, say=lambda *_: None) == []            # modified just now: still too fresh
    os.utime(p, (time.time() - 30,) * 2)
    watch.scan_once(inbox, state, say=lambda *_: None)
    assert watch.scan_once(inbox, state, say=lambda *_: None)[0]["status"] == "done"


def test_broken_file_is_reported_once_and_does_not_stop_the_rest(inbox):
    (inbox / "bad.jpg").write_bytes(b"garbage" * 20)
    os.utime(inbox / "bad.jpg", (time.time() - 30,) * 2)
    put(inbox, "good.jpg")
    state = {}
    watch.scan_once(inbox, state, say=lambda *_: None)
    res = {r["file"]: r for r in watch.scan_once(inbox, state, say=lambda *_: None)}
    assert res["bad.jpg"]["status"] == "error" and res["good.jpg"]["status"] == "done"
    assert watch.scan_once(inbox, state, say=lambda *_: None) == []            # the broken one is not retried


def test_move_done_moves_into_checked(inbox):
    put(inbox, "a.jpg")
    state = {}
    watch.scan_once(inbox, state, move_done=True, say=lambda *_: None)
    watch.scan_once(inbox, state, move_done=True, say=lambda *_: None)
    assert not (inbox / "a.jpg").exists() and (inbox / "checked" / "a.jpg").exists()
    put(inbox, "a.jpg")                                                         # same name again: not overwritten
    watch.scan_once(inbox, state, move_done=True, say=lambda *_: None)
    watch.scan_once(inbox, state, move_done=True, say=lambda *_: None)
    assert len(list((inbox / "checked").iterdir())) == 2


def test_run_once_and_state_survives_restart(inbox):
    put(inbox, "a.jpg")
    say = lambda *_: None
    assert watch.run(str(inbox), once=True, say=say) == 1
    assert watch.run(str(inbox), once=True, say=say) == 0                       # remembered across runs
    assert library.stats()["count"] == 1


def test_library_off_is_a_clear_error(inbox, monkeypatch):
    monkeypatch.setenv("PLAB_LIBRARY", "off")
    with pytest.raises(ValueError, match="library is turned off"):
        watch.run(str(inbox), once=True)
