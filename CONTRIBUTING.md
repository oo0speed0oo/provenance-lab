# Contributing

Thanks for helping. The people most helped by this project are people who get fooled, so **honesty beats cleverness**.

## Ground rules

- **Never overclaim.** A new signal must say how it can be wrong. Pixel-level signals must stay weak (see `plab/verdict.py`); only provenance inside the file may be "strong".
- **Verify licenses** before adding any model or code, and record the license in `detectors.yaml` / `DETECTORS.md`. No copying code from projects whose license doesn't allow it.
- **Test with known cases.** Every new check needs a test that shows it firing and not firing. `plab/samples.py` makes deterministic synthetic images and clips.
- **Privacy:** uploads are deleted after analysis. Don't add logging or storage of user files.

## Dev setup

```bash
pip install -e ".[dev]"
pytest
```

## Where things live

| Want to... | Edit |
|---|---|
| add a check on the file's data | `plab/stages/provenance.py` |
| add a forensic panel or pixel signal | `plab/stages/classic.py` |
| add a detector model | `detectors.yaml`, or `plab/stages/detectors.py` |
| change how evidence becomes a verdict | `plab/verdict.py` (and its tests) |
| change the UI | `web/index.html` |

## Pull requests

Small and focused. Say what it detects, what fooled it in your testing, and what license any new dependency has.
