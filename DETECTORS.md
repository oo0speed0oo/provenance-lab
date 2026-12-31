# Detectors and third-party projects

**Status of this table: licenses were NOT checked when it was written.** The build environment had no access to GitHub or Hugging Face model cards. Treat every row as "candidate", verify the repo and license yourself, and record what you verified in `detectors.yaml`.

Why this matters: many research detectors are released for non-commercial use only. If your instance is public or earns money, that can rule a model out.

| Project | Role | Where it fits | License | Status |
|---|---|---|---|---|
| c2pa-rs / `c2patool` | Read and validate Content Credentials | Stage 1 (used automatically if `c2patool` is on PATH) | verify | optional, wired in |
| ExifTool | Deeper metadata | Stage 1 | verify | not wired in (Pillow reads EXIF today) |
| Sherloq | Forensic algorithms to learn from | Stage 2 | verify | methods re-implemented in NumPy/OpenCV, no code copied |
| UniversalFakeDetect (UnivFD) | AI-image detector that generalizes across generators | Stage 3 | verify | candidate, needs a Hugging Face-style wrapper |
| NPR (up-sampling artifacts) | AI-image detector | Stage 3 | verify | candidate |
| CNNDetection | Older baseline detector | Stage 3 | verify | candidate (weak on new generators) |
| Community classifiers on Hugging Face | Quick AI-vs-photo classifiers | Stage 3 | per model card | example entries in `detectors.yaml`, disabled |
| TruFor / Noiseprint | Edit localization heat maps | Stage 4 | verify | planned |
| FaceForensics++-trained models | Face-swap detection for video | Video | verify | planned |

## How to add a detector

1. Verify the license allows your use.
2. For any Hugging Face image-classification model, add an entry to `detectors.yaml`:
   ```yaml
   - id: my-model
     name: "My model"
     kind: hf
     model: "owner/model-name"
     license: "what you verified"
     enabled: true
   ```
   If the labels aren't obviously AI/real, list the AI ones: `ai_labels: ["artificial"]`.
3. `pip install -e ".[models]"` and restart.
4. For anything that isn't a plain image classifier, subclass `Detector` in `plab/stages/detectors.py` (one method: `predict(rgb) -> probability AI`) and register it in `KINDS`.

A detector that crashes never breaks the report. It is listed as failed and the others still vote.
