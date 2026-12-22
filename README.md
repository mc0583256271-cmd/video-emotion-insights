# 🎞️ Video Emotion Insights

[![CI](https://github.com/mc0583256271-cmd/video-emotion-insights/actions/workflows/ci.yml/badge.svg)](https://github.com/mc0583256271-cmd/video-emotion-insights/actions/workflows/ci.yml)
[![Security](https://github.com/mc0583256271-cmd/video-emotion-insights/actions/workflows/security.yml/badge.svg)](https://github.com/mc0583256271-cmd/video-emotion-insights/actions/workflows/security.yml)
[![Docker](https://github.com/mc0583256271-cmd/video-emotion-insights/actions/workflows/docker.yml/badge.svg)](https://github.com/mc0583256271-cmd/video-emotion-insights/actions/workflows/docker.yml)
[![Coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/mc0583256271-cmd/video-emotion-insights/badges/coverage.json)](https://github.com/mc0583256271-cmd/video-emotion-insights/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5.1-5C3EE8?logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-1.5-0097A7)
![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-ViT-FFD21E)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.69-FF4B4B?logo=streamlit&logoColor=white)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://video-emotion-insights.streamlit.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Detects the faces in a video or image, classifies each face's facial expression, and turns the
results into insights: a per-person emotion timeline, dominant emotions, sharp emotion changes and an
annotated output video.**

🔗 **Live demo:** [video-emotion-insights.streamlit.app](https://video-emotion-insights.streamlit.app/)

![App screenshot: video analysis](docs/app_video.png)

<details>
<summary>Image analysis screenshot</summary>

![App screenshot: image analysis](docs/app_image.png)

</details>

## What it does

| | |
|---|---|
| **Input** | An image (`.jpg`, `.png`) or a short video (`.mp4`, `.mov`, up to 100 MB; the first 60 s are analyzed and longer videos are capped with a warning; videos over 10 minutes, 36,000 frames or 4K resolution are rejected). Two synthetic samples are included so you can try it without uploading anything. |
| **Frame sampling** | Analyzes *N* frames per second (default 2, adjustable) instead of every frame, to stay fast on a CPU. |
| **Face detection** | MediaPipe Face Detection (BlazeFace, full-range model) finds every face; each is cropped with a small margin. Faces smaller than 24 px are skipped. |
| **Tracking** | A lightweight IoU tracker with a center-distance fallback gives each person a **stable ID** across frames, so the timeline is per person, not per detection. |
| **Emotion classification** | A Vision Transformer fine-tuned on FER-2013 classifies all face crops of a frame in one batch, keeping the top label, its confidence and the full probability distribution. |
| **Insights** | Emotion-probability timeline per face, dominant emotion per face and overall (with %), *notable moments* where a face's expression changes sharply (with thumbnails), and summary stats (faces, analyzed frames, processing time). |
| **Outputs** | Downloadable annotated video (H.264 MP4) or image with boxes, face IDs and labels; per-frame results as **CSV**; a short **JSON** summary. |
| **Privacy** | Files are processed in memory and in a temporary folder that is deleted right after processing. Nothing is stored, logged or sent to third parties. |

## How it works

```mermaid
flowchart LR
    A[Video / image] --> B[Frame sampling<br/>N fps]
    B --> C[Face detection<br/>MediaPipe]
    C --> D[Tracking<br/>IoU + distance]
    D --> E[Emotion classification<br/>ViT, batched]
    E --> F[Insights<br/>timeline · dominant · change points]
    E --> G[Annotated video<br/>+ CSV / JSON]
```

* **Sampling** – every frame is read sequentially (more reliable than seeking), but only every
  `video_fps / sample_fps`-th frame is analyzed. The annotated video still contains *all* frames at the
  original frame rate; between analyzed frames the most recent annotations are shown.
* **Tracking** – detections are greedily matched to existing tracks by IoU (≥ 0.3). Because frames
  are sampled sparsely, faces can move far between samples, so a center-distance fallback (within one
  box size) is used when IoU is too low. Tracks unseen for more than 3 analyzed frames expire.
* **Notable moments** – for each face, consecutive analyzed frames are compared. A moment is reported
  when the top emotion changes **and** the total-variation distance between the two probability
  distributions, `½·Σ|p − q|`, is at least a threshold (default 0.35). An optional rolling-mean
  smoothing window suppresses one-frame flicker.

### Code structure

```
app.py                         Streamlit UI only (no business logic)
src/emotion_insights/
  video_io.py                  validation, frame sampling, H.264 writer
  face_detector.py             MediaPipe wrapper, Box, IoU, cropping
  emotion_classifier.py        Hugging Face model wrapper, batched CPU inference
  tracker.py                   IoU face tracker
  analyzer.py                  pipeline: frames -> detections -> emotions -> DataFrame
  insights.py                  dominant emotions, change points, summaries, exports
  visualize.py                 drawing boxes/labels, Plotly charts
  __main__.py                  CLI: python -m emotion_insights FILE
tests/                         unit, integration (mocked models), app and slow model tests
scripts/                       sample generator, screenshot capture
```

The detector and classifier are defined as `Protocol`s, so the pipeline is tested end to end with
lightweight fakes and no model download.

## Model

| | |
|---|---|
| **Model** | [`trpakov/vit-face-expression`](https://huggingface.co/trpakov/vit-face-expression) – ViT-Base (`google/vit-base-patch16-224-in21k`) fine-tuned on FER-2013 |
| **License** | Apache-2.0 |
| **Labels** | `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise` |
| **Size** | ~340 MB, downloaded from the Hugging Face Hub on first use and cached (never committed) |
| **Face detector** | MediaPipe Tasks Face Detector with the BlazeFace full-range model (`blaze_face_full_range.tflite`, Apache-2.0), bundled in `src/emotion_insights/models/` and verified by SHA-256 at load time |
| **Pinned revision** | The ViT model is loaded at a fixed Hugging Face commit (`DEFAULT_MODEL_REVISION` in `emotion_classifier.py`) in safetensors format; another model can be used only with an explicit `--revision` |

### Limitations – please read

* **Expressions are not feelings.** The model classifies *visible facial expressions*. A smile does
  not prove happiness, and a neutral face does not prove calm. Do not use this to judge people.
* **Dataset bias.** FER-2013 consists of low-resolution (48×48), mostly frontal, grayscale web images
  with noisy labels and uneven representation of ages, skin tones and cultures; accuracy will differ
  across groups. Some classes (e.g. `disgust`) are rare in the training data and less reliable.
* **Conditions matter.** Poor lighting, motion blur, occlusion (hands, masks, glasses), side or
  tilted faces and very small faces reduce both detection and classification quality.
* **Tracking is simple.** IDs can swap when people cross paths or leave and re-enter the frame;
  there is no re-identification.
* **Samples are synthetic – and show the domain gap.** The demo files in `samples/` are drawn
  programmatically (`scripts/make_samples.py`), with no real people. On these flat cartoon faces the
  model leans heavily toward `sad` (e.g. the neutral and surprised faces in `faces.jpg` are both read
  as `sad`), although it does pick up the smile in `demo.mp4` (a *sad → happy* notable moment at
  3.5 s). This is a concrete example of a model trained on real photos failing to generalize to a
  different image domain. Try it with your own real-world videos for representative results.

## Run locally

### Python

```bash
git clone https://github.com/mc0583256271-cmd/video-emotion-insights.git
cd video-emotion-insights
python3.11 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt                     # CPU-only PyTorch
streamlit run app.py                                    # http://localhost:8501
```

> On macOS, replace `torch==2.16.0+cpu` with `torch==2.16.0` in `requirements.txt`.
> On Linux you may need `sudo apt-get install libgl1 libglib2.0-0 libegl1 libgles2 libportaudio2`
> (OpenCV, MediaPipe Tasks and the `sounddevice` package that MediaPipe imports).

Command line (prints the JSON summary; `--output-dir` also writes the annotated video and CSV):

```bash
PYTHONPATH=src python -m emotion_insights samples/demo.mp4 --fps 2 --output-dir out
```

### Docker

```bash
docker compose up --build        # http://localhost:8501
```

`docker-compose.yml` mounts a named volume (`model-cache`) at the Hugging Face cache directory, so
the model is downloaded **once** on the first analysis and reused across container restarts.

Or run the published image from GitHub Container Registry with one command:

```bash
docker run -p 8501:8501 -v vei-model-cache:/home/app/.cache/huggingface \
  ghcr.io/mc0583256271-cmd/video-emotion-insights:latest
```

**Model weights: download at runtime vs. bake into the image.** By default the image does *not*
contain the model (~340 MB smaller, faster builds and pulls, model updates without a
rebuild); the trade-off is a one-time download on first use, which is why the cache volume exists.
For offline or air-gapped deployments, bake the weights in at build time:

```bash
docker build --build-arg PRELOAD_MODEL=true -t video-emotion-insights:offline .
```

The image is a multi-stage build on `python:3.11-slim` (pinned by digest): dependencies are installed
into a virtualenv in a builder stage and copied into a slim runtime stage with only the system
libraries OpenCV/MediaPipe need; pip, setuptools and wheel are removed from the runtime image. It runs
as a non-root user and has a `HEALTHCHECK` on Streamlit's `/_stcore/health` endpoint.

> Behind a TLS-inspecting proxy, pass the proxy's CA bundle as a build secret (it is not stored in the
> image): `docker build --secret id=extra_ca,src=proxy-ca.pem .`

## Tests

```bash
pytest                       # fast suite: unit + integration + app tests (no model download)
pytest --cov                 # with coverage (≈95% of src/)
pytest -m slow -s            # real-model smoke test (downloads the model)
ruff check . && ruff format --check . && mypy   # lint, format, strict type check
```

| Test file | What it covers |
|---|---|
| `test_video_io.py` | file-type validation, frame-sampling math, reading a generated test video, corrupted/empty files, H.264 writer |
| `test_face_detector.py` | IoU, clipping, cropping with margins, MediaPipe wrapper, model checksum check |
| `test_input_validation.py` | upload security: wrong type, image format mismatch, oversized and empty files, decompression bombs, corrupted images/videos, too-long or too-large videos, temp files deleted on failure, upload name never used as a path |
| `test_tracker.py` | stable IDs, new faces get new IDs, fast motion, track expiry |
| `test_emotion_classifier.py` | softmax/prediction logic; real ViT code path with a tiny random model built from the real config; `slow` real-model test |
| `test_analyzer.py` | full pipeline with **mocked** detector/classifier: tracking, batching, no faces, small faces, long-video cap, in-memory upload processing that leaves no temp files |
| `test_insights.py` | dominant emotions, tie-breaking, change-point detection and smoothing on synthetic data, JSON/CSV export |
| `test_visualize.py` | drawing, colors, Plotly figures |
| `test_app.py` | Streamlit `AppTest` runs of the real UI (mocked models) and a smoke test that starts the server and checks `/_stcore/health` |

Tests run on CPU only. Install the git hooks with `pre-commit install` (ruff, ruff-format,
end-of-file fixer, trailing whitespace, YAML check, Bandit, Gitleaks).

## CI/CD

```mermaid
flowchart LR
    P[git push / PR] --> Q[ci.yml<br/>ruff · mypy · pytest + coverage]
    P -->|main or tag v*| D[docker.yml<br/>Buildx build with cache]
    D --> S[Smoke test<br/>health check + real-model analysis]
    S --> T[Trivy image scan]
    T --> R[Push to GHCR<br/>latest · SHA · version]
    P -->|main| C[Streamlit Community Cloud<br/>auto-redeploy]
    W[weekly / manual] --> M[model-tests.yml<br/>slow real-model tests]
    P --> SEC[security.yml<br/>CodeQL · Bandit · pip-audit · Trivy · Gitleaks]
```

| Workflow | Trigger | What it does |
|---|---|---|
| [`ci.yml`](.github/workflows/ci.yml) | every push and pull request | `ruff check`, `ruff format --check`, strict `mypy` on `src/`, `pytest` with coverage (fails under 80%), uploads the coverage report as an artifact, publishes the coverage badge (on `main`); pip cache |
| [`docker.yml`](.github/workflows/docker.yml) | push to `main`, tags `v*`, manual | builds with Docker Buildx and GitHub Actions layer cache, starts the container, checks `/_stcore/health` and Docker's own health status, analyzes the sample video **inside the container with the real model**, scans the image with Trivy (fails on fixable CRITICAL/HIGH vulnerabilities), then pushes to `ghcr.io/mc0583256271-cmd/video-emotion-insights` tagged `latest`, the commit SHA and the version |
| [`model-tests.yml`](.github/workflows/model-tests.yml) | weekly + manual | runs the `slow` real-model tests and analyzes both samples, uploading the results |
| [`screenshots.yml`](.github/workflows/screenshots.yml) | manual | runs the app with the real model in a headless browser (Playwright) and uploads the README screenshots |
| [`security.yml`](.github/workflows/security.yml) | push to `main`, every pull request, weekly, manual | security scans – see [Security](#security) |
| [`dependabot.yml`](.github/dependabot.yml) | weekly | update PRs for pip packages, the Docker base image and GitHub Actions |

**Continuous deployment:** the live demo runs on Streamlit Community Cloud, which watches the `main`
branch and redeploys automatically on every push. `requirements.txt` pins CPU-only PyTorch and
`packages.txt` installs the system libraries OpenCV and MediaPipe need.

### Deploy your own copy on Streamlit Community Cloud

1. Fork this repository, then sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
2. **Create app → Deploy a public app from GitHub**: pick the repository, branch `main`, main file
   `app.py`.
3. Under **Advanced settings**, choose **Python 3.11**, then **Deploy**. The first build takes a few
   minutes (PyTorch); the first analysis downloads the model (~340 MB).

## Security

Report vulnerabilities privately – see [SECURITY.md](SECURITY.md).

### Threat model

| Threat | Protection in this repository |
|---|---|
| Malicious or malformed upload (wrong type, fake extension, corrupted file) | `video_io.validate_upload` checks the extension, rejects empty files and reads the real image format from the file header (only JPEG/PNG); videos must open with OpenCV and return a first frame, otherwise the upload is rejected |
| Resource exhaustion (huge files, decompression bombs, very long videos) | 100 MB upload limit (Streamlit `maxUploadSize` and an in-code check); images are limited to 40 megapixels from the header before decoding (`PIL.Image.MAX_IMAGE_PIXELS`, decompression-bomb warnings are errors); videos over 10 minutes, 36,000 frames or 4K are rejected; only the first 60 s are analyzed |
| Path traversal / leftover files | The uploaded file name is never used in a path: bytes go to a fixed name (`input.<ext>`) in a private `tempfile.TemporaryDirectory`, which is always deleted, also when analysis fails (tested) |
| Tampered or swapped model | The face-detector model is bundled and its SHA-256 is verified before use; the emotion model is pinned to a Hugging Face commit and loaded as safetensors (no pickle) |
| Vulnerable dependencies | `pip-audit` and Trivy in CI, Dependabot updates for pip, Docker and Actions |
| Committed secrets | Gitleaks on the full git history in CI and as a pre-commit hook; `.env` files are git-ignored. The app needs no secrets |
| Container breakout impact | Non-root user, slim base pinned by digest, multi-stage build, no packaging tools in the runtime image, no secrets in build args or layers (an optional proxy CA is passed as a BuildKit secret) |

### Automated checks

| Check | When | Fails the build when |
|---|---|---|
| CodeQL (Python, GitHub Actions; `security-extended`) | `security.yml`: push to `main`, every PR, weekly, manual | never – results go to the Security tab |
| Bandit (`bandit -r src -c pyproject.toml`, SARIF uploaded) | same | a finding of medium severity **and** medium confidence or higher |
| pip-audit (`requirements.txt`, plus the same PyTorch release by name because the `+cpu` wheel is not on PyPI) | same | a vulnerability has a fixed version (`scripts/pip_audit_gate.py`) |
| Trivy config (Dockerfile) | same | a HIGH/CRITICAL misconfiguration |
| Trivy image (SARIF uploaded) | same, and in `docker.yml` **before** the image is pushed | a CRITICAL/HIGH vulnerability with a fix available |
| Gitleaks (full history) | same, plus pre-commit | any finding |

### Limitations

* **Unfixed vulnerabilities are reported, not blocking.** The gates fail only when a fix exists. At
  the time of writing pip-audit reports one Pillow advisory (`CVE-2026-137940`) with no fixed release;
  it is visible in the CI log and in Dependabot alerts.
* **No authentication or per-user rate limiting.** The public demo is open to anyone; Streamlit
  Community Cloud provides the hosting limits. Within the size and length limits above, a determined
  user can still keep the CPU busy.
* **Video content is checked by OpenCV/FFmpeg.** A crafted video that exploits a bug in the FFmpeg
  build bundled with OpenCV is outside what this app can detect; keeping OpenCV up to date (Dependabot)
  is the mitigation.
* **The emotion model is downloaded from the Hugging Face Hub.** The commit pin protects against a
  changed model; the download still depends on the Hub being available.
* **Bandit and CodeQL are static analysis**; they reduce, but do not rule out, vulnerabilities.

## License

MIT – see [LICENSE](LICENSE). The model is Apache-2.0; MediaPipe is Apache-2.0.
