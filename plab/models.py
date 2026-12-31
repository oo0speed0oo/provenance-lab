"""Tools for setting up detector models on a machine that can reach Hugging Face (your AI box).

  plab models list                 what is configured, what is turned on
  plab models licenses [--write]   ask Hugging Face for each model's license (and whether the model exists at all)
  plab models test [ID]            load a model, run it on the demo pictures, show answers and timing
  plab models enable ID            turn a model on (refuses while its license is still marked UNVERIFIED)
  plab models disable ID

Nothing here decides for you whether a license fits your use. It shows what the model card says; you decide.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from .stages import detectors

PERMISSIVE = ("mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "cc0-1.0", "unlicense", "isc", "bsd")
NONCOMMERCIAL_HINTS = ("-nc", "non-commercial", "noncommercial", "research", "cc-by-nc", "agpl", "gpl", "openrail", "other", "unknown")


def hf_endpoint() -> str:
    return os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


def hf_info(model_id: str, timeout: float = 15) -> dict:
    """Facts from the model card. Raises RuntimeError with a plain message."""
    url = f"{hf_endpoint()}/api/models/{model_id}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "provenance-lab"}), timeout=timeout) as r:
            data = json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise RuntimeError("model not found on Hugging Face (check the id)")
        if e.code in (401, 403):
            raise RuntimeError("needs a Hugging Face login or you must accept its terms first")
        raise RuntimeError(f"Hugging Face answered {e.code}")
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise RuntimeError(f"could not reach Hugging Face ({e.__class__.__name__})")
    card = data.get("cardData") or {}
    lic = card.get("license")
    if not lic:
        lic = next((t.split(":", 1)[1] for t in data.get("tags", []) if t.startswith("license:")), None)
    return {"license": lic or "none stated", "gated": bool(data.get("gated")), "task": data.get("pipeline_tag"),
            "downloads": data.get("downloads"), "modified": data.get("lastModified")}


def license_hint(lic: str) -> str:
    low = (lic or "").lower()
    if low in PERMISSIVE:
        return "permissive: normally fine for personal and commercial use (still read the card)"
    if low == "none stated" or any(h in low for h in NONCOMMERCIAL_HINTS):
        return "NOT clearly free for public or commercial use: read the model card before using it on a public site"
    return "read the license text before using it beyond personal use"


# ---- editing detectors.yaml without losing its comments ----

def _set_field(path: Path, det_id: str, key: str, value: str) -> bool:
    lines = path.read_text().splitlines(keepends=True)
    in_entry = False
    for i, line in enumerate(lines):
        m = re.match(r"\s*-\s*id:\s*(\S+)", line)
        if m:
            in_entry = m.group(1).strip("\"'") == det_id
            continue
        if in_entry and re.match(rf"\s+{key}:", line):
            indent = re.match(r"\s*", line).group(0)
            lines[i] = f"{indent}{key}: {value}\n"
            path.write_text("".join(lines))
            return True
    return False


def _entry(det_id: str) -> dict:
    for c in detectors.load_config():
        if c.get("id") == det_id:
            return c
    raise ValueError(f"No detector with id '{det_id}'. Run: plab models list")


def cmd_list(say: Callable[[str], None] = print) -> int:
    cfg = detectors.load_config()
    if not cfg:
        say(f"No detectors configured. Edit {detectors.config_path()}")
        return 1
    for c in cfg:
        say(f"{'ON ' if c.get('enabled') else 'off'}  {c.get('id'):<18} {c.get('kind'):<5} {c.get('model', ''):<34} license: {c.get('license', '?')}")
    say(f"\nConfig file: {detectors.config_path()}")
    return 0


def cmd_licenses(write: bool = False, say: Callable[[str], None] = print) -> int:
    bad = 0
    for c in detectors.load_config():
        if c.get("kind") != "hf":
            continue
        say(f"{c['id']}  ({c['model']})")
        try:
            info = hf_info(c["model"])
        except RuntimeError as e:
            say(f"    ! {e}")
            bad += 1
            continue
        say(f"    license on the model card: {info['license']}" + ("   [gated: you must accept its terms]" if info["gated"] else ""))
        say(f"    {license_hint(info['license'])}")
        if info["task"] and info["task"] != "image-classification":
            say(f"    ! this model's task is '{info['task']}', not image-classification, so it will probably not work here")
        if write:
            if _set_field(detectors.config_path(), c["id"], "license", f'"{info["license"]} (from model card {time.strftime("%Y-%m-%d")}; you decide if it fits)"'):
                say("    wrote this into the config file")
    say("\nThis is what the model card says. It is not legal advice. Check it against how you will use the model.")
    return 1 if bad else 0


def cmd_enable(det_id: str, on: bool = True, force: bool = False, say: Callable[[str], None] = print) -> int:
    c = _entry(det_id)
    if on and "unverified" in str(c.get("license", "")).lower() and not force:
        say(f"'{det_id}' still has an UNVERIFIED license. Run:  plab models licenses --write   and read the result,")
        say("then enable it again (or add --i-checked-the-license if you checked it yourself).")
        return 1
    if not _set_field(detectors.config_path(), det_id, "enabled", "true" if on else "false"):
        say("Could not edit the config file automatically. Set enabled in it by hand.")
        return 1
    say(f"{'Enabled' if on else 'Disabled'} {det_id}. Restart the server (./box.sh restart) to use it.")
    return 0


def cmd_test(det_id: str | None = None, say: Callable[[str], None] = print) -> int:
    from . import samples

    cfgs = [_entry(det_id)] if det_id else [c for c in detectors.load_config() if c.get("enabled")]
    if not cfgs:
        say("Nothing to test. Name a detector (plab models test ID) or enable one first.")
        return 1
    try:
        import torch  # type: ignore
        say(f"Graphics card available to PyTorch: {'yes, ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no (it will run on the CPU, slower)'}")
    except ImportError:
        say("PyTorch is not installed here. Install the model extras first:  pip install -e '.[models]'")
    pics = {"camera-like demo": samples.make("real"), "AI-like demo": samples.make("ai")}
    failed = 0
    for c in cfgs:
        if c.get("kind") not in detectors.KINDS:
            say(f"{c.get('id')}: unknown kind '{c.get('kind')}'")
            failed += 1
            continue
        say(f"\n{c['id']}  ({c.get('model', c.get('kind'))})")
        try:
            det = detectors.KINDS[c["kind"]](c)
            for label, rgb in pics.items():
                t = time.time()
                p = det.predict(rgb)
                say(f"    {label:<18} says {p * 100:5.1f}% AI   ({time.time() - t:.1f}s{', includes loading the model' if label.startswith('camera') else ''})")
        except Exception as e:
            failed += 1
            say(f"    FAILED: {type(e).__name__}: {str(e)[:300]}")
    say("\nThe demo pictures are simple drawings, so the answers are only a smoke test (does it load and run). "
        "To judge accuracy, use:  plab score FOLDER   with your own real and AI files.")
    return 1 if failed else 0
