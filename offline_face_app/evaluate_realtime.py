"""
evaluate_realtime.py
────────────────────
Real-time pipeline performance profiler for the offline face recognition stack.

Measures per-stage latency and system utilisation live from webcam.

Metrics collected:
  • Average FPS (rolling + session)
  • Detection latency   (YuNet ONNX)
  • Embedding latency   (ArcFace / AuraFace ONNX)
  • HNSW search latency (hnswlib cosine index)
  • Total pipeline latency per frame
  • CPU utilisation     (psutil — always available)
  • GPU utilisation     (pynvml — only if CUDA card present)

Usage:
    cd offline_face_app
    python evaluate_realtime.py
    python evaluate_realtime.py --model models/glintr100.onnx --frames 300
    python evaluate_realtime.py --no-display          # headless / SSH

Requirements:
    pip install psutil
    pip install pynvml    # optional, only needed for GPU stats

Press [Q] or [ESC] to stop early.
"""

import os
import sys
import cv2
import time
import argparse
import collections
import numpy as np

# ── Local package imports ────────────────────────────────────────────────────
try:
    from offline_face_app.detector  import YuNetDetector
    from offline_face_app.embedder  import ArcFaceEmbedder
    from offline_face_app.database  import FaceDatabase
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from detector  import YuNetDetector
    from embedder  import ArcFaceEmbedder
    from database  import FaceDatabase

# ── Optional system monitoring ───────────────────────────────────────────────
try:
    import psutil
    _PSUTIL = True
except ImportError:
    _PSUTIL = False
    print("[WARN] psutil not installed. CPU stats unavailable.  pip install psutil")

try:
    import pynvml
    pynvml.nvmlInit()
    _GPU_HANDLE = pynvml.nvmlDeviceGetHandleByIndex(0)
    _PYNVML = True
except Exception:
    _PYNVML = False

# ── Defaults ─────────────────────────────────────────────────────────────────
_HERE            = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DETECTOR = os.path.join(_HERE, "models", "face_detection_yunet.onnx")
DEFAULT_MODEL    = os.path.join(_HERE, "models", "arcface_512.onnx")
DEFAULT_DB       = os.path.join(_HERE, "..", "face_data.sqlite")
DEFAULT_INDEX    = os.path.join(_HERE, "..", "face_index.bin")
FPS_WINDOW       = 30   # frames in rolling FPS average


# ─────────────────────────────────────────────────────────────────────────────
# Timing accumulator
# ─────────────────────────────────────────────────────────────────────────────

class Accumulator:
    """Collects a stream of float samples and computes running statistics."""
    def __init__(self, name: str, unit: str = "ms"):
        self.name    = name
        self.unit    = unit
        self.samples: list[float] = []

    def record(self, value: float):
        self.samples.append(value)

    @property
    def n(self) -> int:
        return len(self.samples)

    @property
    def mean(self) -> float:
        return float(np.mean(self.samples)) if self.samples else 0.0

    @property
    def std(self) -> float:
        return float(np.std(self.samples)) if self.samples else 0.0

    @property
    def minimum(self) -> float:
        return float(np.min(self.samples)) if self.samples else 0.0

    @property
    def maximum(self) -> float:
        return float(np.max(self.samples)) if self.samples else 0.0

    @property
    def p95(self) -> float:
        return float(np.percentile(self.samples, 95)) if self.samples else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# GPU helper
# ─────────────────────────────────────────────────────────────────────────────

def _gpu_util_pct() -> float:
    """Returns GPU utilisation % via pynvml, or -1 if unavailable."""
    if not _PYNVML:
        return -1.0
    try:
        rates = pynvml.nvmlDeviceGetUtilizationRates(_GPU_HANDLE)
        return float(rates.gpu)
    except Exception:
        return -1.0


def _gpu_name() -> str:
    if not _PYNVML:
        return "N/A"
    try:
        return pynvml.nvmlDeviceGetName(_GPU_HANDLE)
    except Exception:
        return "Unknown"


# ─────────────────────────────────────────────────────────────────────────────
# Print helpers
# ─────────────────────────────────────────────────────────────────────────────

def separator(char="─", width=72):
    print(char * width)


def _row(label: str, acc: Accumulator, n_label: str = "samples"):
    """Print one metrics row."""
    if acc.n == 0:
        print(f"  {label:<30}  {'N/A':>10}")
        return
    print(
        f"  {label:<30}  "
        f"{acc.mean:>8.2f} {acc.unit}  "
        f"± {acc.std:>7.2f}  "
        f"min {acc.minimum:>7.2f}  "
        f"max {acc.maximum:>7.2f}  "
        f"p95 {acc.p95:>7.2f}  "
        f"[{acc.n} {n_label}]"
    )


def print_summary(
    acc_fps:    Accumulator,
    acc_det:    Accumulator,
    acc_emb:    Accumulator,
    acc_hnsw:   Accumulator,
    acc_total:  Accumulator,
    cpu_samples: list[float],
    gpu_samples: list[float],
    frame_count: int,
    total_elapsed: float,
    args,
):
    separator("═")
    print("  REAL-TIME PIPELINE PERFORMANCE REPORT")
    separator("═")
    print(f"  Model (embedder) : {os.path.basename(args.model)}")
    print(f"  Detector         : {os.path.basename(args.detector)}")
    print(f"  Frames processed : {frame_count}")
    print(f"  Wall-clock time  : {total_elapsed:.1f} s")
    print(f"  GPU              : {_gpu_name() if _PYNVML else 'N/A (pynvml not installed)'}")
    separator()

    # Header
    print(
        f"  {'Metric':<30}  {'Mean':>10}   {'± Std':>9}  "
        f"{'Min':>9}  {'Max':>9}  {'P95':>9}  Count"
    )
    separator("·")

    # ── FPS ──────────────────────────────────────────────────────────────────
    _row("Average FPS",           acc_fps,   "frames")

    separator("·")
    # ── Latencies ─────────────────────────────────────────────────────────────
    _row("Detection latency",     acc_det,   "frames")
    _row("Embedding latency",     acc_emb,   "faces")
    _row("HNSW search latency",   acc_hnsw,  "faces")
    _row("Total pipeline latency",acc_total, "frames")

    separator("·")
    # ── System utilisation ────────────────────────────────────────────────────
    if cpu_samples:
        cpu_arr = np.array(cpu_samples)
        print(
            f"  {'CPU utilisation':<30}  "
            f"{np.mean(cpu_arr):>8.1f} %    "
            f"± {np.std(cpu_arr):>6.1f}  "
            f"min {np.min(cpu_arr):>6.1f}  "
            f"max {np.max(cpu_arr):>6.1f}  "
            f"p95 {np.percentile(cpu_arr, 95):>6.1f}  "
            f"[{len(cpu_arr)} samples]"
        )
    else:
        print(f"  {'CPU utilisation':<30}  N/A  (install psutil)")

    if gpu_samples and _PYNVML:
        gpu_arr = np.array(gpu_samples)
        print(
            f"  {'GPU utilisation':<30}  "
            f"{np.mean(gpu_arr):>8.1f} %    "
            f"± {np.std(gpu_arr):>6.1f}  "
            f"min {np.min(gpu_arr):>6.1f}  "
            f"max {np.max(gpu_arr):>6.1f}  "
            f"p95 {np.percentile(gpu_arr, 95):>6.1f}  "
            f"[{len(gpu_arr)} samples]"
        )
    else:
        print(f"  {'GPU utilisation':<30}  N/A  (no CUDA / pynvml not installed)")

    separator()

    # ── Bottleneck callout ────────────────────────────────────────────────────
    stage_means = {
        "Detection":      acc_det.mean,
        "Embedding":      acc_emb.mean,
        "HNSW search":    acc_hnsw.mean,
    }
    if any(v > 0 for v in stage_means.values()):
        bottleneck = max(stage_means, key=stage_means.get)
        print(f"  ⚡ Bottleneck stage : {bottleneck}  "
              f"({stage_means[bottleneck]:.2f} ms avg)")

    # ── Throughput target check ───────────────────────────────────────────────
    target_fps = 15.0
    achieved   = acc_fps.mean
    if achieved >= target_fps:
        print(f"  ✅ Throughput target ({target_fps:.0f} FPS) MET — achieved {achieved:.1f} FPS")
    else:
        print(f"  ❌ Throughput target ({target_fps:.0f} FPS) NOT MET — achieved {achieved:.1f} FPS")

    separator("═")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Real-time pipeline performance profiler."
    )
    parser.add_argument("--detector",  default=DEFAULT_DETECTOR,
                        help="YuNet ONNX path")
    parser.add_argument("--model",     default=DEFAULT_MODEL,
                        help="Embedder ONNX path")
    parser.add_argument("--db",        default=DEFAULT_DB,
                        help="SQLite face database path")
    parser.add_argument("--index",     default=DEFAULT_INDEX,
                        help="HNSWLib binary index path")
    parser.add_argument("--camera",    type=int, default=0,
                        help="Webcam index (default: 0)")
    parser.add_argument("--frames",    type=int, default=0,
                        help="Stop after N frames (0 = run until Q/ESC)")
    parser.add_argument("--warmup",    type=int, default=10,
                        help="Warmup frames to discard before measuring (default: 10)")
    parser.add_argument("--no-display", action="store_true",
                        help="Headless mode — do not open a display window")
    args = parser.parse_args()

    # ── Load models ──────────────────────────────────────────────────────────
    separator()
    print("  Loading models …")
    try:
        detector = YuNetDetector(args.detector)
        embedder = ArcFaceEmbedder(args.model)
        db       = FaceDatabase(db_path=args.db, index_path=args.index)
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)
    except Exception as e:
        print(f"[ERROR] Failed to load: {e}")
        sys.exit(1)

    print(f"  Detector  : {os.path.basename(args.detector)}")
    print(f"  Embedder  : {os.path.basename(args.model)}")
    print(f"  DB loaded : {db.index.element_count} enrolled face(s)")
    print(f"  GPU stats : {'pynvml available ✅' if _PYNVML else 'unavailable (pip install pynvml)'}")
    separator()

    # ── Open camera ──────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera index {args.camera}.")
        sys.exit(1)

    print(f"  Camera opened. Warming up for {args.warmup} frames …")
    if args.frames > 0:
        print(f"  Will stop after {args.frames} measured frames.")
    print("  Press [Q] or [ESC] to stop.\n")

    # ── Accumulators ─────────────────────────────────────────────────────────
    acc_fps   = Accumulator("Average FPS",            unit="fps")
    acc_det   = Accumulator("Detection latency",       unit="ms")
    acc_emb   = Accumulator("Embedding latency",       unit="ms")
    acc_hnsw  = Accumulator("HNSW search latency",     unit="ms")
    acc_total = Accumulator("Total pipeline latency",  unit="ms")

    cpu_samples: list[float] = []
    gpu_samples: list[float] = []

    fps_window = collections.deque(maxlen=FPS_WINDOW)  # rolling FPS
    frame_count = 0
    measured    = 0
    session_start = time.perf_counter()

    # Initialise psutil CPU percent (first call returns 0.0 by design)
    if _PSUTIL:
        psutil.cpu_percent(interval=None)

    # ── Capture loop ─────────────────────────────────────────────────────────
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Webcam read failed — stopping.")
            break

        frame_count += 1
        is_warmup = frame_count <= args.warmup

        t_frame_start = time.perf_counter()

        # ── STAGE 1: Detection ───────────────────────────────────────────────
        t0 = time.perf_counter()
        detections = detector.detect_and_align(frame)
        det_ms = (time.perf_counter() - t0) * 1000

        # ── STAGE 2 & 3: Embed + HNSW per face ──────────────────────────────
        emb_ms_this_frame  = 0.0
        hnsw_ms_this_frame = 0.0
        results = []

        for det in detections:
            # Embedding
            t0 = time.perf_counter()
            emb = embedder.embed(det["aligned_face"])
            emb_ms = (time.perf_counter() - t0) * 1000
            emb_ms_this_frame += emb_ms

            # HNSW search
            t0 = time.perf_counter()
            name, sim, _ = db.search(emb)   # updated: search() now returns 3 values
            hnsw_ms = (time.perf_counter() - t0) * 1000
            hnsw_ms_this_frame += hnsw_ms

            results.append({
                "bbox": det["bbox"],
                "name": name or "Unknown",
                "sim":  sim,
            })

            if not is_warmup:
                acc_emb.record(emb_ms)
                acc_hnsw.record(hnsw_ms)

        # ── Total pipeline time ──────────────────────────────────────────────
        total_ms = (time.perf_counter() - t_frame_start) * 1000
        fps_inst = 1000.0 / total_ms if total_ms > 0 else 0.0
        fps_window.append(fps_inst)
        fps_rolling = float(np.mean(fps_window))

        if not is_warmup:
            acc_det.record(det_ms)
            acc_total.record(total_ms)
            acc_fps.record(fps_rolling)
            measured += 1

            # CPU / GPU samples (every measured frame)
            if _PSUTIL:
                cpu_samples.append(psutil.cpu_percent(interval=None))
            gpu_pct = _gpu_util_pct()
            if gpu_pct >= 0:
                gpu_samples.append(gpu_pct)

        # ── Draw overlay (unless --no-display) ───────────────────────────────
        if not args.no_display:
            for r in results:
                x1, y1, x2, y2 = [int(v) for v in r["bbox"]]
                label = r["name"]
                if label != "Unknown":
                    label += f" {r['sim']*100:.1f}%"
                color = (0, 255, 0) if label != "Unknown" else (0, 200, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, max(y1 - 8, 16)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)

            status = "WARMUP" if is_warmup else f"FPS: {fps_rolling:.1f}"
            cv2.putText(frame, status, (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(frame,
                        f"Det {det_ms:.1f}ms  "
                        f"Emb {emb_ms_this_frame:.1f}ms  "
                        f"HNSW {hnsw_ms_this_frame:.1f}ms  "
                        f"Total {total_ms:.1f}ms",
                        (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)

            cv2.imshow("Pipeline Profiler", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q'), 27):   # Q or ESC
                break

        # ── Frame limit ──────────────────────────────────────────────────────
        if args.frames > 0 and measured >= args.frames:
            print(f"\n  Reached {args.frames} measured frames — stopping.")
            break

    cap.release()
    if not args.no_display:
        cv2.destroyAllWindows()

    total_elapsed = time.perf_counter() - session_start

    # ── Print summary table ───────────────────────────────────────────────────
    print_summary(
        acc_fps, acc_det, acc_emb, acc_hnsw, acc_total,
        cpu_samples, gpu_samples,
        frame_count, total_elapsed, args
    )


if __name__ == "__main__":
    main()
