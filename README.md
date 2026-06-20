# AuraFace — Offline Face Recognition System

A fully offline, real-time face recognition system powered by **AuraFace-v1** (ONNX) with a modular, production-ready pipeline.

> The original AdaFace (PyTorch) prototype has been moved to [`legacy_archive/adaFace/`](legacy_archive/adaFace/).

---

## Features

| Capability | Details |
|---|---|
| **Face Detection** | YuNet (OpenCV ONNX) with 5-landmark alignment |
| **Face Embedding** | AuraFace-v1 / GlintR100 ONNX — 512-d L2-normalised vectors |
| **Vector Database** | HNSWLib cosine-space index + SQLite metadata |
| **Face Tracking** | SORT tracker (IoU + Hungarian assignment) |
| **Liveness Detection** | Heuristic bbox-motion detector (anti-static-photo) |
| **Real-time Recognition** | Webcam loop with per-track caching at 10-frame intervals |
| **Live Enrollment** | 5-shot capture with countdown UI and quality gates |

---

## Project Structure

```
facemodel/
├── offline_face_app/            # Main application package
│   ├── main.py                  # Webcam loop + enrollment UI
│   ├── engine.py                # OfflineFaceEngine — orchestrates the full pipeline
│   ├── detector.py              # YuNetDetector — detection + 5-landmark alignment
│   ├── embedder.py              # ArcFaceEmbedder — AuraFace-v1 ONNX inference
│   ├── database.py              # FaceDatabase — HNSWLib index + SQLite
│   ├── tracker.py               # SortTracker + KalmanBoxTracker
│   ├── liveness.py              # LivenessDetector — motion-based anti-spoofing
│   ├── evaluate_realtime.py     # Real-time accuracy evaluation script
│   ├── evaluate_threshold.py    # Threshold sweep & ROC analysis
│   └── models/
│       ├── auraface_v1.onnx         # Primary embedding model (AuraFace-v1)
│       ├── arcface_512.onnx         # Alternative embedding model (InsightFace R100)
│       └── face_detection_yunet.onnx # Face detector model
│
├── face_data.sqlite             # SQLite face embeddings store
├── face_index.bin               # HNSWLib HNSW index
├── benchmark_auraface.py        # Benchmarking script
├── verify_auraface.py           # Standalone verification utility
├── migrate_to_auraface.py       # Migration script from AdaFace PKL database
├── run_verify.py                # Quick verification runner
│
└── legacy_archive/              # Original AdaFace prototype (archived)
    ├── adaFace/
    └── android-face-stack/
```

---

## Requirements

- Python 3.10+
- OpenCV (`opencv-python`)
- ONNX Runtime (`onnxruntime` or `onnxruntime-gpu` for CUDA)
- HNSWLib (`hnswlib`)
- NumPy
- SciPy

## Installation

```bash
pip install opencv-python onnxruntime hnswlib numpy scipy
```

For GPU acceleration (CUDA):
```bash
pip install onnxruntime-gpu
```

## Model Downloads

Download the required ONNX models and place them in `offline_face_app/models/`:

| Model | Source | License |
|---|---|---|
| `auraface_v1.onnx` | [fal/AuraFace-v1 on HuggingFace](https://huggingface.co/fal/AuraFace-v1/resolve/main/glintr100.onnx) | Apache-2.0 |
| `face_detection_yunet.onnx` | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | MIT |

---

## Usage

### 1. Run Real-time Recognition

```bash
python -m offline_face_app.main
```

**Controls:**
- `R` — Enroll a new face (5-shot capture with live countdown)
- `ESC` — Exit

### 2. Enroll Faces

When you press `R`:
1. Enter a name at the terminal prompt
2. A 3-second countdown appears on the webcam window
3. The system captures **5 shots** automatically, spaced 0.8s apart
4. Enrollment is subject to quality gates (blur + detection confidence)

### 3. Migrate from Legacy AdaFace Database

If you have an old `face_database.pkl` from the AdaFace prototype:

```bash
python migrate_to_auraface.py
```

### 4. Evaluate Accuracy

```bash
# Real-time evaluation on test images
python -m offline_face_app.evaluate_realtime

# Threshold sweep + ROC curve
python -m offline_face_app.evaluate_threshold
```

---

## Architecture & Improvements

The engine implements **5 targeted accuracy improvements** over the original prototype:

### #1 — Higher HNSW Recall (`database.py`)
`ef` parameter raised from default (~10) to **50**, increasing the candidate pool explored during approximate nearest-neighbour search and reducing recall-side false negatives.

### #2 — k-NN Voting Search (`database.py`)
Replaced single nearest-neighbour lookup with **k=5 majority-vote search**. The top-5 candidates within the cosine distance threshold are tallied; the identity with the most votes wins (tie-break: lowest distance). This makes recognition robust to outlier embeddings.

### #3 — Enrollment Quality Filtering (`engine.py`)
Frames are rejected at enrollment time if:
- **YuNet confidence < 0.75** (low-quality detection)
- **Laplacian variance < 80** (blurry face crop)

Only sharp, high-confidence frames enter the database, reducing intra-class variance.

### #4 — CLAHE Lighting Compensation (`embedder.py`)
Before embedding, each 112×112 face crop undergoes **Contrast Limited Adaptive Histogram Equalization** on the luminance (Y) channel (`clipLimit=2.0`, `tileGridSize=4×4`). This normalises exposure differences between enrollment and recognition conditions (e.g., bright vs. dim lighting).

### #5 — Temporal EMA Score Smoothing (`engine.py`)
Per-track recognition scores are smoothed with an **Exponential Moving Average** (`α=0.4`). A stable identity produces a steadily increasing EMA score, reducing jitter in the displayed confidence. When identity changes, smoothing resets.

---

## Model Details

| Property | Value |
|---|---|
| **Network** | GlintR100 / ResNet-100 |
| **Embedding Size** | 512-d |
| **Input Size** | 112 × 112 (RGB, NCHW) |
| **Normalisation** | `(pixel − 127.5) / 128.0` (InsightFace standard) |
| **Output** | L2-normalised unit vector |
| **Recognition Threshold** | 0.20 cosine distance (≈ 80% similarity) |
| **Execution Providers** | CUDA → CPU (auto-fallback) |

---

## Database

| Component | Technology |
|---|---|
| **Vector Index** | HNSWLib (`cosine` space, `M=16`, `ef_construction=200`) |
| **Metadata Store** | SQLite (`face_data.sqlite`) |
| **Index File** | `face_index.bin` |
| **Max Capacity** | 100,000 embeddings |

---

## License

MIT License
