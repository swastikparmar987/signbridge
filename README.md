---
title: SignBridge
emoji: 🤟
colorFrom: red
colorTo: yellow
sdk: docker
app_port: 3099
pinned: false
---

<div align="center">

# 🤟 SignBridge

### Real-time American Sign Language recognition & learning

[![CI](https://github.com/swastikparmar987/signbridge/actions/workflows/ci.yml/badge.svg)](https://github.com/swastikparmar987/signbridge/actions/workflows/ci.yml)

</div>

---

## 🤟 What Is SignBridge?

SignBridge is a real-time **American Sign Language (ASL)** recognition system and interactive learning tool. It tracks hand landmarks via MediaPipe, turns them into **476 kinematic features per frame**, classifies **2,731 ASL glosses** with an ensemble of a **Conformer** and a **Pyramid BiGRU** (both with sub-center ArcFace heads and a NO_SIGN detector), and serves everything through a **FastAPI** backend and a **Next.js** studio.

On the full **ASL Citizen test set (32,941 clips from 11 signers never seen in training)**, the deployed model, **Ensemble V2**, reaches **71.89% Top-1** and **90.38% Top-5** accuracy in about **12 ms per window**. That is up from 34.84% Top-1 for the first GRU baseline, across 17 recorded experiments.

---

## 🎯 Chosen Vertical

**Vertical:** Accessibility and inclusive communication: an assistant that helps Deaf and hard-of-hearing people be understood.

**Persona:** a Deaf or hard-of-hearing person who signs ASL and wants to talk with hearing people who don't know sign language, plus learners who want to practise ASL. SignBridge works as their assistant: it watches the signs, works out what they mean, and turns them into English text and speech.

---

## 🧭 Approach & Logic

SignBridge is more than a fixed classifier. It changes what it does based on the user's context:

| Context | What SignBridge decides |
|---|---|
| **Kind of signing** | The user picks Word, Continuous or Fingerspelling mode. Each mode uses its own model, vocabulary and inference rate (about every 480 ms, 210 ms or 260 ms). |
| **Hand motion** | In Word mode, a sign starts when the hands move. It ends when the hands drop, hold still, or reach the maximum length. Only the frames of that sign are sent for prediction. |
| **Hands in view** | Two hand slots follow each hand between frames. Empty slots are zero-filled, so one-handed and two-handed signs both work. |
| **Confidence** | A NO_SIGN detector filters out idle movement. Top-5 candidates are shown with confidence, so unsure results can be told apart from sure ones. |
| **The individual user** | The Custom Sign Learner learns a user's own signs from 3 samples, with no retraining. A quality check rejects bad samples. |
| **Producing a sentence** | Recognised glosses are turned into English with ASL grammar rules first, with an LLM as fallback. Offline TTS can then speak the result. |

### How it works

1. The browser captures the webcam feed. MediaPipe extracts 21 3D landmarks per hand. During live recognition, only these landmarks are sent to the server, never the video frames.
2. The frontend segments signs, packs the frames and calls the FastAPI backend.
3. The backend normalises the landmarks into 476 kinematic features per frame. It runs the Conformer + BiGRU ensemble (ONNX) and returns the ranked glosses.
4. The UI shows the result, builds a sentence, translates it, and can speak it aloud.

### Assumptions

- The user signs **American Sign Language (ASL)**, not ISL or BSL, and mostly uses the 2,731 glosses in ASL Citizen.
- A webcam is available, with reasonable lighting and the hands in frame.
- Recognition uses **hand landmarks only**. Facial expressions and body pose, which carry grammar in ASL, are not modelled.
- A modern browser with WebAssembly support runs MediaPipe on the client side.
- Translation and speech work best-effort. The rule-based path works offline, and the LLM fallback needs network access.

---

## 📖 Table of Contents

- [🎯 Chosen Vertical](#-chosen-vertical)
- [🧭 Approach & Logic](#-approach--logic)
- [🚀 Quick Start](#-quick-start)
- [✨ Features](#-features)
- [🧠 Model Architecture](#-model-architecture)
- [📊 Benchmark Results](#-benchmark-results)
- [🌐 REST API](#-rest-api)
- [💻 CLI Tools](#-cli-tools)
- [🧪 Testing](#-testing)
- [📂 Project Structure](#-project-structure)

---

## 🚀 Quick Start

```bash
git clone https://github.com/swastikparmar987/signbridge.git
cd signbridge

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Terminal 1 — FastAPI backend (port 8001)
PYTHONPATH=. python -m uvicorn signbridge.web.app:app --host 127.0.0.1 --port 8001

# Terminal 2 — Next.js frontend (port 3000)
cd signbridge-web
npm install
npm run dev
```

👉 Then open [http://localhost:3000](http://localhost:3000) in your browser. The landing page is at `/` and the app is at `/app`.
The frontend proxies `/api/*` to the backend on port 8001 (override with `SIGNBRIDGE_API_URL`).

> **🖥️ System requirements**: Python 3.10+. CPU-only inference works out of the box; Apple Silicon uses Metal (`mps`) automatically; NVIDIA GPUs use CUDA if PyTorch with cuDNN is installed.

---

## ✨ Features

| Capability | Details |
|---|---|
| 🎥 **Live webcam recognition** | 32-frame rolling buffer with ~12 ms ensemble inference (ONNX, Apple M2 Pro) |
| 🔁 **Continuous signing & fingerspelling** | Motion-based sign segmentation and a CTC fingerspelling model |
| 🙌 **Custom Sign Learner** | Teach a new sign from 3 samples, no retraining |
| 🗣️ **Translation & speech** | Gloss → English (ASL grammar rules + LLM fallback chain) and offline Kokoro TTS |
| 📁 **Video file inference** | Upload `.mp4`, `.mov`, or `.webm` for offline analysis |
| 📚 **Interactive learning** | 2,731 glosses with demonstration videos and guided practice mode |
| 🛠️ **Diagnostic overlay** | Press `D` to toggle live telemetry (hand tracking, buffer health, API latency) |
| 🎯 **Confidence ranking** | Top-1 and ranked Top-5 predictions with per-gloss confidence bars |
| 🔌 **REST API** | JSON and multipart endpoints for sequence, video, and cache prediction |

---

## 🧠 Model Architecture

The recognition pipeline extracts **21 3D landmarks per hand** (42 keypoints x 3 coordinates = 126 values per frame) in the browser, stabilizes and normalizes them, expands them into **476 kinematic features per frame**, and classifies a 32-frame window with a two-model ensemble.

```
🎥 Webcam Feed
    │
    ▼
📷 MediaPipe Hands (in the browser) ──► 42 Landmarks x 3D
    │
    ▼
🔄 Rolling 32-Frame Window  (shape: 32 x 42 x 3)
    │
    ▼
🎯 Hand-slot stabilization, wrist centering, palm-scale normalization
    │
    ▼
📐 476-D kinematic features (coordinates, velocities, bone directions,
   joint flexion, distances, palm normals, inter-hand and wrist motion)
    │
    ├──► 🧠 SignConformer (exp16)      ─┐
    └──► 🧠 SignPyramidBiGRU (exp17)   ─┴─► weighted blend (0.55 / 0.45, T = 1.15)
    │
    ▼
🚦 NO_SIGN gate (OOD head + motion statistics)
    │
    ▼
📊 Ranked Gloss Predictions (Top-1 / Top-5) ──► English sentence ──► speech
```

### 🏗️ Production Model: Ensemble V2 (`trained_models/full_2731/ensemble_v2`)

| Parameter | SignConformer (exp16) | SignPyramidBiGRU (exp17) |
|---|---|---|
| 📐 Input shape | `[32, 476]` | `[32, 476]` |
| 🧠 Encoder | 4 Conformer blocks, 6 heads, width 384 | 3 residual BiGRU layers, hidden 320 |
| 👁️ Pooling | Masked mean + max + attention → 512-D embedding | same |
| 🎯 Head | Sub-center ArcFace (2,731 classes, 2 centres, s = 32, m = 0.30) + OOD head | same |
| 🔢 Parameters | 14.04 M | 11.20 M |
| ⚖️ Ensemble weight | 0.55 | 0.45 |

Both models are exported to ONNX (FP32 and INT8), so the production backend runs **without PyTorch** in a 512 MB container. The predictor is selected automatically when `SIGNBRIDGE_USE_ONNX=1` is set or PyTorch is absent.

### ⚙️ Training Configuration

| Setting | exp16 Conformer | exp17 Pyramid BiGRU |
|---|---|---|
| 🔧 Optimizer | AdamW, warm-up + cosine decay | AdamW, warm-up + cosine decay |
| 📈 Peak / min learning rate | 1.1e-3 / 2e-5 | 1.3e-3 / 2e-5 |
| 📦 Epochs / batch size | 38 / 256 | 30 / 256 |
| 📉 Loss | ArcFace + label smoothing 0.08 + OOD BCE (0.35) | same + distillation from exp16 (0.35, T = 2.0) |
| 🧹 Regularization | Dropout 0.2, DropPath 0.08, EMA 0.995 | Dropout 0.25, DropPath 0.08, EMA 0.995 |
| 🎲 Augmentation | Mirroring, skeleton warp, rotation/scale/offset, hold extension, time masking, 32 synthetic NO_SIGN negatives per batch | same |
| ⏱️ Training time (Apple M2 Pro, MPS) | 1.13 h | 0.61 h |

---

## 📊 Benchmark Results

All numbers below are on the official ASL Citizen test split (**32,941 clips, 2,731 glosses, 11 signers never seen in training or validation**). Model selection, ensemble weights, temperatures and the NO_SIGN threshold were chosen on the validation split only.

### 🚢 Production Model: Ensemble V2 (exp16 + exp17)

| Metric | exp16 Conformer | exp17 Pyramid BiGRU | **Ensemble V2 (deployed)** |
|---|---|---|---|
| 🎯 Test Top-1 | 70.66% | 69.43% | **71.89%** |
| 📊 Test Top-3 | 85.80% | 85.53% | **87.01%** |
| 🎯 Test Top-5 | 89.27% | 89.22% | **90.38%** |
| 📈 Macro F1 | 70.03% | 68.67% | **71.21%** |
| ✅ Validation Top-1 / Top-5 | 77.36% / 93.36% | 76.52% / 93.54% | 78.53% / 94.24% |
| 🪞 Mirrored input, Top-1 | 71.40% | 69.30% | 72.25% |
| ✂️ 20% frames dropped, Top-1 | 71.65% | 70.65% | 72.75% |
| 🚦 NO_SIGN AUROC | 0.99984 | 0.99952 | 0.99981 |
| ⚡ Latency per 32-frame window | — | — | 11.87 ms mean (ONNX, M2 Pro) |

Per-signer Top-1 ranges from 61.8% to 84.8% (Top-5: 84.3% to 97.7%). On 100 resting-hand streams the system produced zero false glosses.

### 📈 2731-Class Experiment Series (ASL Citizen test split)

| Experiment | Model | Test Top-1 | Test Top-3 | Test Top-5 | Macro F1 |
|---|---|---|---|---|---|
| Baseline | GRUClassifier (126-D coordinates) | 34.84% | — | 61.54% | — |
| exp1_augmented_finetune | GRUClassifier | 36.56% | 55.69% | 63.21% | 36.36% |
| exp2_bigru_attention_pooling | BiGRU + attention pooling | 47.47% | 65.90% | 72.32% | 47.25% |
| exp3_velocity | BiGRU + attention pooling | 45.69% | 65.05% | 71.62% | 45.41% |
| exp4_masked_temporal | Masked BiGRU | 43.05% | 61.98% | 68.89% | 42.91% |
| exp5_label_smoothing_cosine | BiGRU + attention pooling | 48.62% | 66.92% | 72.89% | 48.43% |
| exp6_class_balanced | BiGRU + attention pooling | 48.91% | 66.96% | 72.75% | 48.65% |
| exp7_arcface | BiGRU + ArcFace | 49.75% | 68.40% | 74.35% | 49.82% |
| exp8_domain_augmented | BiGRU + ArcFace | 49.20% | 68.50% | 74.72% | 49.07% |
| exp9_true_arcface | BiGRU + ArcFace | 51.09% | 69.92% | 75.97% | 50.41% |
| exp11_adapter_velocity | Adapter + BiGRU-ArcFace | 51.24% | 70.18% | 76.16% | 50.56% |
| exp12_stgcn | ST-GCN + ArcFace | 31.91% | 49.12% | 56.34% | 30.35% |
| exp13_arcface035_skeletonwarp | Adapter + BiGRU-ArcFace | 51.41% | 70.06% | 76.33% | 50.26% |
| exp14c_combined | Adapter + BiGRU-ArcFace (261-D) | 52.70% | 71.41% | 77.46% | 51.87% |
| exp17_pyramid_bigru | SignPyramidBiGRU (476-D) | 69.43% | 85.53% | 89.22% | 68.67% |
| exp16_kinematic_conformer | SignConformer (476-D) | 70.66% | 85.80% | 89.27% | 70.03% |
| **Ensemble V2 (deployed)** | **exp16 + exp17** | **71.89%** | **87.01%** | **90.38%** | **71.21%** |

### 📐 Benchmark Progression

```
Test Top-1
  72% ┤                                         ●  71.9  Ensemble V2
  70% ┤                                      ●     70.7  exp16 (476-D kinematic features)
      ┊                                      ┊
  52% ┤                           ●  ●  ●  ●       51–52.7  ArcFace, adapters, palm/inter-hand
  48% ┤            ●  ●  ●                         47.5–49.8  BiGRU + attention, label smoothing
  36% ┤   ●  ●                                     34.8–36.6  GRU baseline
      └──────────────────────────────────────────
```

The biggest single jump (**52.70% → 70.66%**) came from replacing raw coordinates with 476-D kinematic features, together with a Conformer encoder and sub-center ArcFace. Describing the hand better mattered far more than further classifier tuning.

> The older exp5 BiGRU checkpoint (48.62% Top-1) is still kept at `trained_models/production/best_model.pth` as a PyTorch fallback, but the app routes the default model to Ensemble V2.

### 🔤 50-Class Subset Evaluation

For the 50-sign demo subset, results are substantially higher due to reduced class ambiguity:

| Experiment | Top-1 | Top-3 | Top-5 | Samples |
|---|---|---|---|---|
| exp1_scratch (from scratch) | 87.05% | 95.41% | 96.07% | 610 |
| exp2_finetune (pretrained head) | 94.59% | 98.52% | 99.34% | 610 |
| exp3_augmented (+ augmentation) | 95.08% | 98.36% | 99.34% | 610 |

Transfer learning from the 2,731-class checkpoint yields a **+7.5 pp** Top-1 improvement over training from scratch on the 50-class subset.

### 🔍 Notable Patterns

- **Top-confusion pairs** for the deployed ensemble (e.g., `ART`↔`DRAW`, `RAZOR1`↔`SHAVE5`, `LIVE1`↔`ADDRESS`, `OR`↔`THEN`) are noun/verb pairs or signs that differ mainly in location or facial expression, which a hands-only model cannot fully see.
- **Best-class examples** (e.g., `ZEBRA`, `WORKSHOP`, `YAWN2`, `PARANOID`) are consistently near or at 100% accuracy, indicating the model excels on distinctive gestures.
- **Velocity features** (exp3) did not improve over the attention-pooling baseline, suggesting temporal dynamics are less discriminative than spatial handshape for this dataset.

---

## 🌐 REST API

| Method | Route | Description |
|:---:|---|---|
| `GET` | `/api/health` | Server status, accelerator device, class count |
| `POST` | `/api/predict/sequence` | Predict from JSON `{"sequence": [[[x,y,z],...]]}` shape `(32, 42, 3)` |
| `POST` | `/api/predict/video` | Multipart video upload (`.mp4`, `.mov`, `.webm`) |
| `GET` | `/api/vocabulary` | Paginated glossary with search filtering |
| `GET` | `/api/demonstration/{gloss}` | Demo video metadata for a specific gloss |
| `GET` | `/api/teach-me` | Random gloss recommendation for practice |

---

## 💻 CLI Tools

```bash
# 🔍 Run the full forensic verification suite (reproduces the numbers above)
PYTHONPATH=. python -m signbridge.inference.verify_pipeline

# 🎬 Predict from a video file
PYTHONPATH=. python -m signbridge.inference.predict_video --video path/to/sample.mp4

# 📦 Predict from a cached .npy landmark sequence
PYTHONPATH=. python -m signbridge.inference.predict_cache --index 339
```

The verification suite checks:
1. ✅ Model checkpoint loads correctly and class count matches (2,731)
2. ✅ Class mapping parity between the checkpoint and the ASL Citizen test split
3. ✅ Golden-sample parity on four reference indices
4. ✅ Exact reproduction of Top-1 (34.84%) and Top-5 (61.54%) accuracy on the original baseline model

---

## 🧪 Testing

Every push and pull request runs [CI](.github/workflows/ci.yml): lint, format check and tests for the backend; type check, lint, tests and a production build for the web app.

```bash
# Backend: ruff + pytest with coverage
pip install -r requirements-dev.txt
ruff check . && ruff format --check .
PYTHONPATH=. python -m pytest --cov=signbridge

# Web app: unit tests (Node's built-in runner) with coverage, lint and type check
cd signbridge-web
npm ci
npm run test:coverage
npm run lint && npx tsc --noEmit
```

| Suite | What it covers |
|-------|----------------|
| `tests/` (pytest) | API endpoints and request validation, security headers and rate limiting, preprocessing and feature parity, vocabulary filtering, ASL grammar, continuous segmentation and decoding, TTS service |
| `signbridge-web/tests/` (node:test) | Response parsing and confidence normalization, two-hand slot tracking, motion-based word stroke detection, frame sampling, camera error handling, hand-skeleton drawing, feedback bus, profile helpers |

Tests that need the large model weights or the dataset (not stored in git) skip themselves, so the suite runs on a fresh clone.

---

## 📂 Project Structure

```
signbridge/
├── signbridge/
│   ├── preprocessing/      # 📷 Landmarks, normalization, 476-D kinematic features
│   ├── models/, training/  # 🧠 Conformer, Pyramid BiGRU, ArcFace, training loop
│   ├── inference/          # 🔮 PyTorch & ONNX ensemble predictors, NO_SIGN gate, verification
│   ├── continuous/         # 🔁 Stroke segmenter and decoder for continuous signing
│   ├── fingerspelling/     # 🔤 CTC fingerspelling engine
│   ├── personalization/    # 🙌 Custom Sign Learner
│   ├── language/, tts/     # 🗣️ Gloss → English and text-to-speech
│   └── web/                # 🌐 FastAPI backend
├── signbridge-web/                 # 💻 Next.js studio frontend
├── trained_models/
│   ├── best_gru_normalized.pth     # 📊 Original baseline (34.84% Top-1)
│   ├── production/                 # 🛟 Legacy exp5 fallback checkpoint (48.62% Top-1)
│   ├── demo_50/                    # 🔤 50-class subset experiments
│   └── full_2731/                  # 📈 2731-class experiments + ensemble_v2 (deployed, 71.89% Top-1)
├── dataset/                        # 🗂️ ASL Citizen dataset (not in repo, ~46 GB)
├── docs/                           # 📖 Documentation and reference materials
├── requirements.txt
└── README.md
```

---

## 🛠️ Development & Deployment

For team setup, environment configuration, dataset access, and troubleshooting, see [README_DEPLOYMENT.md](README_DEPLOYMENT.md).

---

<div align="center">

Contributions, bug reports, and feature requests are welcome.

<a href="https://github.com/swastikparmar987/signbridge/stargazers"><img src="https://img.shields.io/github/stars/swastikparmar987/signbridge?label=Stars"></a>
<a href="https://github.com/swastikparmar987/signbridge/network"><img src="https://img.shields.io/github/forks/swastikparmar987/signbridge?label=Forks"></a>

</div>

---

