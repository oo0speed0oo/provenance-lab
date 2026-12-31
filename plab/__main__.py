"""Command line: `plab analyze FILE`, `plab serve`, `plab score FOLDER`, `plab extra FILE`, `plab batch`, `plab demo OUTDIR`."""
from __future__ import annotations

import argparse
import json
import os
import sys


def cmd_analyze(a):
    from .pipeline import run

    verdict = None
    for ev in run(a.file):
        if ev["type"] == "error":
            print("error:", ev["message"], file=sys.stderr)
            return 2
        if ev["type"] == "stage_done":
            print(f"[{ev['status']:>7}] {ev['id']:<13} {ev['summary']}")
            if a.verbose:
                for s in ev["signals"]:
                    print(f"          {s['dir']:>4} {s['w']:+.1f}  {s['title']}: {s['text']}")
                for v in ev["votes"]:
                    print(f"          vote {v['name']}: {v['p_ai']:.2f} ({v['call']})")
        if ev["type"] == "verdict":
            verdict = ev["verdict"]
    if verdict:
        print(f"\nVERDICT: {verdict['label']}\n  {verdict['sub']}")
        for n in verdict["notes"]:
            print("  note:", n)
        if a.json:
            print(json.dumps(verdict, indent=2))
    return 0


VIDEO_EXT = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}


def cmd_batch(a):
    """Analyse every image/video in a folder and write a CSV: handy for sweeping a whole camera roll."""
    import csv
    import time

    from .pipeline import run

    root = os.path.abspath(a.folder)
    files = sorted(os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs if os.path.splitext(f)[1].lower() in IMAGE_EXT | VIDEO_EXT)
    if not files:
        print("no images or videos found in", root)
        return 1
    cols = ["file", "kind", "call", "level", "label", "score", "ai_votes", "real_votes", "strong_provenance", "seconds", "error"]
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for i, path in enumerate(files, 1):
            t = time.time()
            row = {"file": os.path.relpath(path, root)}
            try:
                for ev in run(path):
                    if ev["type"] == "error":
                        row["error"] = ev["message"]
                    elif ev["type"] == "verdict":
                        v = ev["verdict"]
                        row.update(kind=ev["file"]["kind"], call=v["call"], level=v["level"], label=v["label"], score=v["score"],
                                   ai_votes=v["ai_votes"], real_votes=v["real_votes"], strong_provenance=v["strong"])
            except Exception as e:  # keep sweeping even if one file is broken
                row["error"] = f"{type(e).__name__}: {e}"
            row["seconds"] = round(time.time() - t, 1)
            w.writerow(row)
            fh.flush()
            print(f"[{i}/{len(files)}] {row['file']}: {row.get('label') or row.get('error')}")
    print("wrote", a.out)
    return 0


def cmd_score(a):
    """Score the tool on files whose answer you already know: FOLDER/real and FOLDER/ai."""
    from . import scoring

    try:
        summary = scoring.run_score(a.folder, a.out)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    print()
    print(scoring.report(summary))
    print("\nDetails for every file:", a.out)
    return 0


def cmd_extra(a):
    """Slow extra check with a local vision model (Ollama). A weak opinion, never evidence."""
    from . import extra

    ok = [x for x in (a.unload or "").split(",") if x]
    for ev in extra.run(a.file, model=a.model, unload_ok=ok):
        if ev["type"] == "error":
            print("error:", ev["message"], file=sys.stderr)
            if ev.get("need_confirm"):
                print("To allow it, add:  --unload " + ",".join(ev["need_confirm"]), file=sys.stderr)
            return 2
        if ev["type"] == "stopped":
            print(ev["message"])
            return 1
        if ev["type"] == "start":
            print(f"Using {ev['model']} ({ev['total']} looks). This can take a while.\n")
        if ev["type"] == "note":
            print(f"[{ev['index']}/{ev['total']}] {ev['label']}  ->  {ev['opinion']}\n{ev['text']}\n")
        if ev["type"] == "done":
            print(extra.DISCLAIMER)
    return 0


def cmd_backup(a):
    from . import library

    r = library.export_zip(a.out)
    print(f"Wrote {a.out}: {r['items']} items, {r['folders']} folders, {r['bytes'] / 1048576:.1f} MB")


def cmd_restore(a):
    from . import library

    try:
        r = library.import_zip(a.file)
    except ValueError as e:
        print("error:", e, file=sys.stderr)
        return 1
    print(f"Added {r['added']} items ({r['skipped']} skipped because they were already there or incomplete), {r['folders_added']} new folders.")


def cmd_watch(a):
    from . import watch

    try:
        n = watch.run(a.folder, every=a.every, once=a.once, move_done=a.move_done)
    except ValueError as e:
        print("error:", e, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0
    print(f"Checked {n} file(s).")


def cmd_models(a):
    from . import models

    if a.action == "list":
        return models.cmd_list()
    if a.action == "licenses":
        return models.cmd_licenses(write=a.write)
    if a.action in ("enable", "disable"):
        if not a.id:
            print("Say which one: plab models", a.action, "ID", file=sys.stderr)
            return 1
        try:
            return models.cmd_enable(a.id, on=a.action == "enable", force=a.force)
        except ValueError as e:
            print("error:", e, file=sys.stderr)
            return 1
    try:
        return models.cmd_test(a.id)
    except ValueError as e:
        print("error:", e, file=sys.stderr)
        return 1


def cmd_serve(a):
    import uvicorn

    uvicorn.run("plab.server:app", host=a.host, port=a.port)


def cmd_demo(a):
    from . import samples

    os.makedirs(a.outdir, exist_ok=True)
    samples.save_jpeg(samples.make("real"), os.path.join(a.outdir, "camera-like.jpg"), 88)
    samples.save_jpeg(samples.make("ai"), os.path.join(a.outdir, "ai-like.jpg"), 95)
    samples.make_video(os.path.join(a.outdir, "demo.mp4"))
    print("wrote camera-like.jpg, ai-like.jpg, demo.mp4 to", a.outdir)


def main():
    p = argparse.ArgumentParser(prog="plab")
    p.add_argument("--power", action="store_true", help="push the limits: more frames, bigger crops, bigger uploads (your own machine)")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("analyze"); s.add_argument("file"); s.add_argument("-v", "--verbose", action="store_true"); s.add_argument("--json", action="store_true"); s.set_defaults(fn=cmd_analyze)
    s = sub.add_parser("serve"); s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=8000); s.set_defaults(fn=cmd_serve)
    s = sub.add_parser("batch"); s.add_argument("folder"); s.add_argument("--out", default="plab-results.csv"); s.set_defaults(fn=cmd_batch)
    s = sub.add_parser("score"); s.add_argument("folder", help="folder containing 'real' and 'ai' subfolders"); s.add_argument("--out", default="plab-score.csv"); s.set_defaults(fn=cmd_score)
    s = sub.add_parser("extra"); s.add_argument("file"); s.add_argument("--model"); s.add_argument("--unload", help="comma list of loaded models you allow to be unloaded"); s.set_defaults(fn=cmd_extra)
    s = sub.add_parser("backup"); s.add_argument("out", help="zip file to write"); s.set_defaults(fn=cmd_backup)
    s = sub.add_parser("restore"); s.add_argument("file", help="backup zip to add to the library"); s.set_defaults(fn=cmd_restore)
    s = sub.add_parser("watch"); s.add_argument("folder"); s.add_argument("--every", type=float, default=10.0, help="seconds between looks"); s.add_argument("--once", action="store_true"); s.add_argument("--move-done", action="store_true", help="move checked files into a 'checked' subfolder"); s.set_defaults(fn=cmd_watch)
    s = sub.add_parser("models", help="set up detector models (run this on the machine that can reach Hugging Face)")
    s.add_argument("action", choices=["list", "licenses", "test", "enable", "disable"]); s.add_argument("id", nargs="?")
    s.add_argument("--write", action="store_true", help="licenses: write what the model card says into detectors.yaml")
    s.add_argument("--i-checked-the-license", dest="force", action="store_true"); s.set_defaults(fn=cmd_models)
    s = sub.add_parser("demo"); s.add_argument("outdir"); s.set_defaults(fn=cmd_demo)
    a = p.parse_args()
    if a.power:
        os.environ["PLAB_POWER"] = "1"
    sys.exit(a.fn(a) or 0)


if __name__ == "__main__":
    main()
