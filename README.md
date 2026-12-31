# Provenance Lab

Drop in a photo or video. Provenance Lab checks what the file says about itself, measures the pixels, optionally asks trained AI-detector models, and shows **every piece of evidence** instead of one confident number.

People get fooled by AI images every day. This project exists to give anyone a second opinion and, just as important, to teach what each forensic view actually shows.

![Image analysis](docs/screenshot-image.png)
*Screenshot taken with three stand-in demo detectors enabled so the votes section is visible. No real models ship enabled.*

## Two editions

| | Browser edition (`web-static/`) | Python edition (`plab/`) |
|---|---|---|
| Needs a server | **No.** Upload the folder to any website | Yes (Python, ffmpeg) |
| Where files go | Nowhere. Measured inside the visitor's browser | To your server, deleted after analysis |
| Best for | Sharing with friends, public pages | Your own machine: **power mode**, batch sweeps, optical-flow video checks, GPU models |

Upload steps and power-mode settings: [docs/DEPLOY.md](docs/DEPLOY.md). Both editions use the same verdict rules, and a test checks that the browser measurements match the Python ones.

## What it does

| Stage | What it checks | Can it prove AI? |
|---|---|---|
| 1. Provenance | AI labels and generator names in the file, PNG generator settings, Content Credentials (C2PA) markers, camera EXIF / container tags | **Yes**, when the file says so |
| 2. Classic forensics | Edge map, noise residual, FFT, re-save error (ELA), color-mapped gradient, grain grid, 25-tile grids | No. Weak hints and visual aids |
| 3. Trained detectors | Plugin system for Hugging Face image classifiers (see [DETECTORS.md](DETECTORS.md)) | Adds evidence; models disagree and age fast |
| 4. Edit localization | Reserved plugin slot | Not implemented yet |
| Video | ffprobe facts, 24 evenly sampled frames, per-frame grain/sharpness over time, then stages 2 and 3 on the frames | Same limits, plus extra doubt (see below) |

The verdict rules are short on purpose (`plab/verdict.py`):

1. Only provenance data inside the file can be called **confirmed AI**.
2. Pixel heuristics are capped. On their own they can never reach "Leans AI".
3. Several detectors that agree count for more than one. Disagreement is flagged, not hidden.
4. "Can't tell" is a normal, honest answer.

## Quick start

Requires Python 3.10+ and [ffmpeg](https://ffmpeg.org) (for video).

```bash
git clone https://github.com/oo0speed0oo/provenance-lab
cd provenance-lab
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e .
plab serve            # open http://127.0.0.1:8000
```

Command line:

```bash
plab analyze photo.jpg -v        # stages, evidence and verdict in the terminal
plab demo ./samples              # writes a camera-like image, an AI-like image and a short clip
```

Power mode and batch (your own machine): `plab --power serve`, `plab --power batch ~/Pictures --out results.csv`

Docker: `docker build -t provenance-lab . && docker run -p 8000:8000 provenance-lab`

## Video

![Video analysis](docs/screenshot-video.png)

Video works, with honest limits:

- H.264/H.265 compression erases most grain, so pixel measurements are weaker than for photos.
- Most open-source detectors were trained on still images. The Lab averages them over sampled frames and says so.
- Today there is no lip-sync, face-landmark or optical-flow analysis. See the roadmap.

## Detector models

Nothing is enabled by default. Models are large downloads with their own licenses. Read [DETECTORS.md](DETECTORS.md), verify the license for your use, fill it into `detectors.yaml`, then `pip install -e ".[models]"` and set `enabled: true`.

## Hosting it publicly

The server writes each upload to a temp file, analyses it and deletes it. Nothing is stored. Before you put it on the internet:

- Put it behind a reverse proxy (Caddy, nginx) with HTTPS and **rate limiting**. Analysis is CPU-heavy.
- Tune limits: `PLAB_MAX_IMAGE_MB` (default 50) and `PLAB_MAX_VIDEO_MB` (default 200).
- Check each enabled model's license allows public or commercial use.
- Say clearly on your page that results are evidence, not proof.

## Honest limits

- It cannot read invisible watermarks such as SynthID.
- It cannot prove a file is real, only that it found no evidence of AI.
- Screenshots and social-media re-uploads strip metadata and add compression, which weakens every check.
- New generators beat old detectors. Keep your models updated and keep the "disagreement" flag visible.

## Roadmap

- [ ] Verified, license-checked detector presets
- [ ] Edit localization plugin (TruFor-style)
- [ ] Video: face-region consistency, optical-flow checks, audio/lip-sync
- [ ] C2PA signature validation bundled (today: markers + optional `c2patool`)
- [ ] Learn mode: the same filters on a camera-like vs AI-like sample, side by side
- [ ] Browser edition: optical-flow video check and in-browser C2PA signature validation
- [ ] Shareable report (PDF/JSON export)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Adding a detector or a stage is meant to be a small pull request.

## License

MIT for this project's code (see [LICENSE](LICENSE)). Models, datasets and tools you plug in keep their own licenses.


## Score it on your own examples

Make a folder with two subfolders, `real/` and `ai/`, and put files you already know the answer for in each. Then:

```
plab score FOLDER
```

You get `plab-score.csv` (one row per file) and a plain summary: how often it was right, wrong or said "can't tell", how many real files were wrongly called AI, and a ranking-quality number (AUC). Use 50 or more files per group. Run it again after changing settings or turning on detector models to see whether the change really helped.

## Extra check (slow, optional, private edition)

If [Ollama](https://ollama.com) with a vision model is running on the same machine, the page shows an **Add extra check** button. The model looks at the whole file and then at four close-ups (or several video frames) and lists anything that looks odd. It can take several minutes.

This is a weak opinion, not evidence. It never changes the verdict. It also runs one check at a time and unloads the model afterwards so a shared graphics card is freed.

You pick the model from a list on the page (only models Ollama says can read images; your choice is remembered). The default is the largest one. It runs as a background job with a Cancel button and a time limit. If another model is using the graphics cards, the page asks before unloading it. Unloading only frees memory, nothing is deleted, and `llama3.2:3b` and `qwen2.5:0.5b` are never unloaded.

Command line: `plab extra FILE`. Settings: `PLAB_OLLAMA_URL`, `PLAB_OLLAMA_MODEL`, `PLAB_EXTRA_FRAMES`, `PLAB_EXTRA_TIMEOUT` (default 1800 s of silence), `PLAB_EXTRA_LIMIT` (default 3600 s total), `PLAB_EXTRA_THINK`, `PLAB_EXTRA_PROTECT`.


## Library (private edition)

The private (Python) edition keeps every check so you can find it again. Nothing is shared or sent anywhere.

- **Saved automatically.** Each check keeps the verdict, all the evidence, the forensic panels, a preview and a smaller copy of the photo, so you can reopen it later exactly as it looked. Untick "Save to my library" before you drop a file to keep nothing. Videos keep a preview picture and the report; tick "Keep video file too" to keep the video.
- **Search.** By file name, your own note, folder, or the verdict text. Filter by verdict or by photo/video, and sort by date, name, how AI-looking it was, or size on disk.
- **Folders, move, rename, notes, delete.** Select several items to move or delete them together. Deleting really removes the files from disk. Deleting a folder keeps its items (they go to Unsorted).
- **Free space.** Shrink a saved photo, make the panels smaller, remove the panels, or remove the saved copy. The verdict and evidence always stay.
- **Where it lives.** `~/.plab/library` by default. Set `PLAB_LIBRARY=/some/folder` to move it, `PLAB_SAVE_SIZE=800` to change the default saved-photo size (0 keeps the original), or `PLAB_LIBRARY=off` to turn saving off on a shared server.
- Saved panels are compressed copies (about 7x smaller than the originals), so they are good for looking back, not for re-measuring. Re-drop the original file to measure again.
- Back it up by copying that one folder.

The browser-only website edition never stores anything.


## More in the private edition

- **Compare two files.** Tick two items in the Library and press "Compare these two". You get both verdicts, a slider that fades between the pictures, a difference map (where they differ, amplified), and the same forensic panel side by side. Handy for an "original" next to a suspicious copy.
- **Shareable report.** Open a saved item and press "Report picture" or "Report PDF". It makes a plain-words summary (verdict, what it found, and a reminder that it is a hint, not proof) you can send to a friend.
- **Backup and restore.** "Download backup (.zip)" in the Library, or `plab backup FILE.zip`. Restore with the page or `plab restore FILE.zip`. Restoring only adds; it never overwrites or deletes. The zip also holds `index.csv`, a plain list of everything.
- **Inbox folder.** `plab watch ~/plab-inbox --move-done` checks every photo or video that lands in that folder and saves it to the Library, then moves it to `checked/`. Files still being copied are left alone. On the AI box: `./box.sh watch-start`, `watch-stop`, `watch-status`.
- **Paste a link.** A box under the drop area fetches a direct link to a photo or video. It refuses addresses that point at this machine or your private network (including Tailscale), checks every redirect, and limits size and time. Links from social sites are marked "limited evidence" because those sites re-compress everything. If `yt-dlp` is installed it is used for a short list of social sites (best effort, those sites change often). Turn the feature off with `PLAB_LINKS=off`.
- **iPhone photos (HEIC).** `pip install -e '.[heic]'` adds support. Saved copies of HEIC photos are stored as JPEG so any browser can show them.
- **Phone friendly.** The page works at phone width. Over Tailscale, open it in the phone's browser and pick a photo from the photo library. (Sharing straight into the page from other apps needs HTTPS, which plain Tailscale addresses do not have.)

## Setting up detector models (run on the machine that can reach Hugging Face)

```
pip install -e '.[models]'
plab models list                 # what is configured
plab models licenses --write     # asks Hugging Face for each model's license and records it
plab models test good-detector   # loads it, runs two demo pictures, shows timing
plab models enable good-detector # refuses while the license is still marked UNVERIFIED
```

Then restart the server. These tools show what the model card says; whether the license fits your use is your call. Use `plab score FOLDER` on your own real and AI files to see whether a model actually helps.
