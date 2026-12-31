# Putting it online

There are two editions. Pick by what your host allows.

## 1. Browser edition (for you and your friends): `web-static/`

**Upload the contents of the `web-static/` folder to any web host.** That's it. No Python, no server software, no database.

```
web-static/
  index.html      the page
  app.js          page logic
  worker.js       runs the analysis in the background so the page never freezes
  engine.js       the measurements
  models.json     optional AI-detector models (all off by default)
  package.json    only used by the developer tests; harmless to upload or skip
  parity.test.mjs developer test; skip uploading
```

Put the files in a folder (for example `yoursite.com/check/`) and open `yoursite.com/check/`. To show it inside another page:

```html
<iframe src="/check/" style="width:100%;height:1400px;border:0" title="Provenance Lab"></iframe>
```

Things to know:

- **HTTPS is required** for the page to run properly (Web Workers and some video features need it). Almost every host serves HTTPS now.
- **Your files never leave the visitor's device.** Nothing is uploaded to your server, so there's no privacy risk or storage on your side.
- **Hosts that serve `.js` with the wrong type break it.** A host must send `.js` files as JavaScript. Every normal host does. If you see a blank page, open the browser console (F12) and look for a "MIME type" error.
- **Video** uses the visitor's own browser player. MP4 (H.264) and WebM work in current Chrome, Edge, Safari and Firefox. Some formats (like HEVC from iPhones) won't play in every browser; the page says so instead of failing silently.
- **Limits:** images up to 100 MB, videos up to 1 GB. Big files take longer; the page stays responsive and shows progress.

### Optional: AI-detector models in the browser

Edit `models.json`. For each model you want: verify that it exists in a browser-ready (ONNX / Transformers.js) form, read its license, write what you verified in `license`, and set `"enabled": true`. A "Deeper check" checkbox then appears on the page. Visitors' browsers download the model on first use (tens to hundreds of MB) and cache it.

Not tested: loading a real model. It was built and tested with stand-in detectors only, because model hosts were unreachable when this was written. Try one model first and watch the browser console.

## 2. Private edition (just for you): the Python server

Use this on your own computer or your own server to push the limits.

```bash
pip install -e .
plab --power serve --host 0.0.0.0 --port 8000
```

`--power` (or `PLAB_POWER=1`) raises the limits:

| | normal | power |
|---|---|---|
| video frames sampled | 24 | 96 |
| frame size | 720 px | 1080 px |
| image analysed at full resolution up to | 1600 px | 4096 px |
| max upload (image / video) | 50 MB / 200 MB | 500 MB / 4 GB |
| frames each detector sees | 12 | 48 |
| optical-flow frame pairs | 16 | 48 |
| extra panels | | re-save error at 3 qualities |

Every limit has its own variable (`PLAB_FRAMES`, `PLAB_FRAME_SIDE`, `PLAB_CROP_LIMIT`, `PLAB_CROP_SIZE`, `PLAB_MAX_IMAGE_MB`, `PLAB_MAX_VIDEO_MB`, `PLAB_DET_FRAMES`, `PLAB_FLOW_PAIRS`) if you want to turn one further.

Sweep a whole folder (camera roll, downloads) into a spreadsheet:

```bash
plab --power batch ~/Pictures --out results.csv
```

**If it's reachable from the internet**, put it behind HTTPS and a password or rate limit. Analysis is CPU-heavy, and power mode makes it heavier. A simple way to keep it private is to leave it on `127.0.0.1` (the default for `plab serve`) and reach it over an SSH tunnel or a private network such as Tailscale.

### Checking your hosting provider

Read the "fair use" / "acceptable use" and CPU-limit sections of your hosting terms. Sustained high CPU is what usually triggers warnings, and power mode can cause it. Shared hosting with a control panel (cPanel and similar) can't run the Python edition at all; use the browser edition there.


## Library on a shared server

The private edition saves a copy and a report of every check (see the README). If you run it for other people, turn that off with `PLAB_LIBRARY=off` so their files are not kept, or keep it only on a machine that just you can reach (for example over Tailscale).


## Fetching links, inbox and backups on a shared server

If other people can reach the server, consider `PLAB_LINKS=off` (no fetching of addresses), `PLAB_LIBRARY=off` (nothing is kept) and do not run `plab watch`. On a private machine reachable only by you (for example over Tailscale) all of them are fine.
