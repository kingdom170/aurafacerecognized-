"""
benchmark_auraface.py
─────────────────────
Dedicated performance benchmark for the AuraFace-v1 pipeline.

Target Hardware: HP Victus · RTX 3050 · 16 GB RAM · Windows 11

Measures:
  1. Average FPS              (rolling + session mean)
  2. Detection latency        (YuNet ONNX — ms per frame)
  3. Embedding latency        (glintr100.onnx — ms per face)
  4. HNSW search latency      (hnswlib cosine — ms per face)
  5. Total pipeline latency   (end-to-end — ms per frame)
  6. CPU utilisation          (psutil — % per frame)
  7. GPU utilisation          (pynvml — % per frame, RTX 3050)

Additional outputs:
  - Per-stage breakdown table
  - Bottleneck identification
  - GPU vs CPU inference comparison (if CUDA available)
  - Throughput target (30 FPS) pass/fail
  - Optional CSV export

Usage:
    cd offline_face_app
    python benchmark_auraface.py
    python benchmark_auraface.py --model models/glintr100.onnx --frames 500
    python benchmark_auraface.py --gpu              # force GPU (requires CUDA ORT)
    python benchmark_auraface.py --compare-cpu-gpu  # run both and compare
    python benchmark_auraface.py --csv results.csv
    python benchmark_auraface.py --no-display       # headless

Requirements:
    pip install psutil pynvml
"""

import os
import sys
import cv2
import csv
import time
import argparse
import collections
import numpy as np

# ── Local imports ─────────────────────────────────────────────────────────────
try:
    from offline_face_app.detector import YuNetDetector
    from offline_face_app.embedder import ArcFaceEmbedder
    from offline_face_app.database import FaceDatabase
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from detector import YuNetDetector
    from embedder import ArcFaceEmbedder
    from database import FaceDatabase

# ── Optional system monitoring ────────────────────────────────────────────────
try:
    import psutil
    _PSUTIL = True
except ImportError:
    _PSUTIL = False
    print("[WARN] psutil not installed — CPU stats unavailable.  pip install psutil")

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
DEFAULT_MODEL    = os.path.join(_HERE, "models", "glintr100.onnx")
DEFAULT_DB       = os.path.join(_HERE, "..", "face_data.sqlite")
DEFAULT_INDEX    = os.path.join(_HERE, "..", "face_index.bin")

FPS_WINDOW       = 30    # rolling FPS window size
TARGET_FPS       = 30.0  # HP Victus RTX 3050 target
WARMUP_FRAMES    = 20    # discard before measuring (ONNX JIT warmup)


# ─────────────────────────────────────────────────────────────────────────────
# Accumulator
# ─────────────────────────────────────────────────────────────────────────────

class Acc:
    def __init__(self, name: str, unit: str = "ms"):
        self.name    = name
        self.unit    = unit
        self.data: list[float] = []

    def add(self, v: float):
        self.data.append(v)

    @property
    def n(self) -> int:
        return len(self.data)

    def _a(self) -> np.ndarray:
        return np.array(self.data) if self.data else np.array([0.0])

    @property
    def mean(self)   -> float: return float(np.mean(self._a()))
    @property
    def std(self)    -> float: return float(np.std(self._a()))
    @property
    def p50(self)    -> float: return float(np.percentile(self._a(), 50))
    @property
    def p95(self)    -> float: return float(np.percentile(self._a(), 95))
    @property
    def p99(self)    -> float: return float(np.percentile(self._a(), 99))
    @property
    def minimum(self)-> float: return float(np.min(self._a()))
    @property
    def maximum(self)-> float: return float(np.max(self._a()))


# ─────────────────────────────────────────────────────────────────────────────
# GPU helpers
# ─────────────────────────────────────────────────────────────────────────────

def gpu_util() -> float:
    if not _PYNVML:
        return -1.0
    try:
        r = pynvml.nvmlDeviceGetUtilizationRates(_GPU_HANDLE)
        return float(r.gpu)
    except Exception:
        return -1.0


def gpu_mem_mb() -> float:
    if not _PYNVML:
        return -1.0
    try:
        m = pynvml.nvmlDeviceGetMemoryInfo(_GPU_HANDLE)
        return m.used / 1024 / 1024
    except Exception:
        return -1.0


def gpu_name() -> str:
    if not _PYNVML:
        return "N/A"
    try:
        return pynvml.nvmlDeviceGetName(_GPU_HANDLE)
    except Exception:
        return "Unknown"


# ─────────────────────────────────────────────────────────────────────────────
# Report
# ─────────────────────────────────────────────────────────────────────────────

SEP  = "─" * 80
SEP2 = "═" * 80


def _row(label: str, acc: Acc, highlight_mean: bool = False):
    if acc.n == 0:
        print(f"  {label:<32}  {'N/A':>10}")
        return
    mean_str = f"{acc.mean:>8.2f} {acc.unit}"
    if highlight_mean and acc.unit == "fps" and acc.mean < TARGET_FPS:
        mean_str += " ⚠️"
    print(
        f"  {label:<32}  "
        f"{mean_str}  "
        f"± {acc.std:>7.2f}  "
        f"p50 {acc.p50:>7.2f}  "
        f"p95 {acc.p95:>7.2f}  "
        f"p99 {acc.p99:>7.2f}  "
        f"[n={acc.n}]"
    )


def _sys_row(label: str, samples: list[float], unit: str = "%"):
    if not samples:
        print(f"  {label:<32}  N/A")
        return
    a = np.array(samples)
    print(
        f"  {label:<32}  "
        f"{np.mean(a):>8.1f} {unit}  "
        f"± {np.std(a):>6.1f}  "
        f"p50 {np.percentile(a,50):>6.1f}  "
        f"p95 {np.percentile(a,95):>6.1f}  "
        f"p99 {np.percentile(a,99):>6.1f}  "
        f"[n={len(a)}]"
    )


def print_report(accs: dict[str, Acc], cpu_s: list, gpu_s: list, gpu_mem_s: list,
                 frame_count: int, measured: int, elapsed: float,
                 provider: str, args):
    print()
    print(SEP2)
    print("  AURAFACE-V1 PIPELINE BENCHMARK REPORT")
    print(SEP2)
    print(f"  Model      : {os.path.basename(args.model)}")
    print(f"  Detector   : {os.path.basename(args.detector)}")
    print(f"  Provider   : {provider}")
    print(f"  GPU        : {gpu_name()}")
    print(f"  Frames     : {frame_count} total  ({measured} measured,  {WARMUP_FRAMES} warmup discarded)")
    print(f"  Wall time  : {elapsed:.1f} s")
    print()

    print(f"  {'Metric':<32}  {'Mean':>12}  {'± Std':>9}  "
          f"{'p50':>9}  {'p95':>9}  {'p99':>9}  Count")
    print(SEP)

    _row("FPS (rolling avg)",    accs["fps"],   highlight_mean=True)
    print(SEP)
    _row("Detection latency",    accs["det"])
    _row("Embedding latency",    accs["emb"])
    _row("HNSW search latency",  accs["hnsw"])
    _row("Total pipeline",       accs["total"])
    print(SEP)
    _sys_row("CPU utilisation",  cpu_s,     unit="%")
    if gpu_s and _PYNVML:
        _sys_row("GPU utilisation",  gpu_s,  unit="%")
        _sys_row("GPU VRAM used",    gpu_mem_s, unit="MB")
    else:
        print(f"  {'GPU utilisation':<32}  N/A (no CUDA / pynvml not installed)")
    print(SEP)

    # ── Bottleneck ────────────────────────────────────────────────────────────
    stage_means = {
        "Detection":    accs["det"].mean,
        "Embedding":    accs["emb"].mean,
        "HNSW search":  accs["hnsw"].mean,
    }
    if any(v > 0 for v in stage_means.values()):
        bottleneck = max(stage_means, key=stage_means.get)
        total      = sum(stage_means.values())
        pct        = (stage_means[bottleneck] / total * 100) if total > 0 else 0
        print(f"\n  ⚡ Bottleneck : {bottleneck}  "
              f"({stage_means[bottleneck]:.2f} ms, {pct:.0f}% of pipeline)")

    # ── Stage breakdown ───────────────────────────────────────────────────────
    print(f"\n  Pipeline breakdown (mean latency):")
    for stage, key in [("Detection", "det"), ("Embedding", "emb"), ("HNSW", "hnsw")]:
        v = accs[key].mean
        bar_len = int(v / max(accs["total"].mean, 1) * 40)
        bar = "█" * bar_len
        print(f"    {stage:<12} {v:>7.2f} ms  {bar}")
    print(f"    {'Total':<12} {accs['total'].mean:>7.2f} ms")

    # ── FPS target check ──────────────────────────────────────────────────────
    achieved = accs["fps"].mean
    print()
    if achieved >= TARGET_FPS:
        print(f"  ✅ Throughput target {TARGET_FPS:.0f} FPS MET — achieved {achieved:.1f} FPS")
    else:
        print(f"  ❌ Throughput target {TARGET_FPS:.0f} FPS NOT MET — achieved {achieved:.1f} FPS")
        deficit = TARGET_FPS - achieved
        print(f"     Shortfall: {deficit:.1f} FPS ({deficit/TARGET_FPS*100:.0f}%)")
        print(f"     Suggestions:")
        if provider == "CPUExecutionProvider":
            print(f"       → Enable CUDA: install onnxruntime-gpu, set CUDAExecutionProvider")
        if accs["det"].mean > 15:
            print(f"       → Reduce YuNet input size (currently 320×320)")
        if accs["emb"].mean > 20:
            print(f"       → Use CUDA for embedding or quantize model (INT8)")

    print()
    print(SEP2)
    print()


def save_csv(path: str, accs: dict[str, Acc]):
    rows = min(len(accs["det"].data), len(accs["emb"].data),
               len(accs["hnsw"].data), len(accs["total"].data),
               len(accs["fps"].data))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "fps", "det_ms", "emb_ms", "hnsw_ms", "total_ms"])
        for i in range(rows):
            w.writerow([
                i + 1,
                f"{accs['fps'].data[i]:.2f}",
                f"{accs['det'].data[i]:.3f}",
                f"{accs['emb'].data[i]:.3f}",
                f"{accs['hnsw'].data[i]:.4f}",
                f"{accs['total'].data[i]:.3f}",
            ])
    print(f"  CSV saved → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Benchmark run
# ─────────────────────────────────────────────────────────────────────────────

def run_benchmark(detector, embedder, db, args, force_providers=None):
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {args.camera}")
        sys.exit(1)

    accs = {
        "fps":   Acc("FPS (rolling avg)", unit="fps"),
        "det":   Acc("Detection",         unit="ms"),
        "emb":   Acc("Embedding",         unit="ms"),
        "hnsw":  Acc("HNSW search",       unit="ms"),
        "total": Acc("Total pipeline",    unit="ms"),
    }

    cpu_samples:     list[float] = []
    gpu_util_s:      list[float] = []
    gpu_mem_s:       list[float] = []

    fps_window  = collections.deque(maxlen=FPS_WINDOW)
    frame_count = 0
    measured    = 0
    session_t0  = time.perf_counter()

    provider = embedder.session.get_providers()[0]

    if _PSUTIL:
        psutil.cpu_percent(interval=None)   # first call always 0

    print(f"\n  Running benchmark ({provider}) — warmup {WARMUP_FRAMES} frames, "
          f"measure {args.frames if args.frames else 'until Q/ESC'} frames …")
    print("  Press [Q] or [ESC] to stop.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Camera read failed — stopping.")
            break

        frame_count += 1
        is_warmup = frame_count <= WARMUP_FRAMES

        t_start = time.perf_counter()

        # ── Detection ─────────────────────────────────────────────────────────
        t0 = time.perf_counter()
        detections = detector.detect_and_align(frame)
        det_ms = (time.perf_counter() - t0) * 1000

        # ── Embedding + HNSW per face ─────────────────────────────────────────
        emb_ms_frame  = 0.0
        hnsw_ms_frame = 0.0
        overlays: list[dict] = []

        for det in detections:
            t0     = time.perf_counter()
            emb    = embedder.embed(det["aligned_face"])
            emb_ms = (time.perf_counter() - t0) * 1000
            emb_ms_frame += emb_ms

            t0      = time.perf_counter()
            name, sim, _ = db.search(emb)   # updated: search() now returns 3 values
            hnsw_ms = (time.perf_counter() - t0) * 1000
            hnsw_ms_frame += hnsw_ms

            if not is_warmup:
                accs["emb"].add(emb_ms)
                accs["hnsw"].add(hnsw_ms)

            overlays.append({
                "bbox": det["bbox"],
                "name": name or "Unknown",
                "sim":  sim,
            })

        # ── Frame totals ──────────────────────────────────────────────────────
        total_ms = (time.perf_counter() - t_start) * 1000
        fps_inst = 1000.0 / total_ms if total_ms > 0 else 0
        fps_window.append(fps_inst)
        fps_roll = float(np.mean(fps_window))

        if not is_warmup:
            accs["det"].add(det_ms)
            accs["total"].add(total_ms)
            accs["fps"].add(fps_roll)
            measured += 1

            if _PSUTIL:
                cpu_samples.append(psutil.cpu_percent(interval=None))
            g = gpu_util()
            if g >= 0:
                gpu_util_s.append(g)
                gpu_mem_s.append(gpu_mem_mb())

        # ── Overlay ───────────────────────────────────────────────────────────
        if not args.no_display:
            for o in overlays:
                x1, y1, x2, y2 = [int(v) for v in o["bbox"]]
                label = o["name"] + (f" {o['sim']*100:.0f}%" if o["name"] != "Unknown" else "")
                color = (0, 255, 0) if o["name"] != "Unknown" else (0, 200, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, max(y1-8, 16)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            status = "WARMUP" if is_warmup else f"FPS {fps_roll:.1f}"
            cv2.putText(frame, status, (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
            cv2.putText(frame,
                        f"Det {det_ms:.0f}ms  Emb {emb_ms_frame:.0f}ms  "
                        f"HNSW {hnsw_ms_frame:.1f}ms  Tot {total_ms:.0f}ms",
                        (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            cv2.imshow(f"Benchmark [{provider}]", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q'), 27):
                break

        if args.frames > 0 and measured >= args.frames:
            print(f"\n  Reached {args.frames} measured frames — stopping.")
            break

    cap.release()
    if not args.no_display:
        cv2.destroyAllWindows()

    elapsed = time.perf_counter() - session_t0
    print_report(accs, cpu_samples, gpu_util_s, gpu_mem_s,
                 frame_count, measured, elapsed, provider, args)

    return accs


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="AuraFace-v1 pipeline performance benchmark."
    )
    parser.add_argument("--detector", default=DEFAULT_DETECTOR,
                        help="YuNet ONNX path")
    parser.add_argument("--model",    default=DEFAULT_MODEL,
                        help=f"Embedder ONNX path (default: {DEFAULT_MODEL})")
    parser.add_argument("--db",       default=DEFAULT_DB)
    parser.add_argument("--index",    default=DEFAULT_INDEX)
    parser.add_argument("--camera",   type=int, default=0)
    parser.add_argument("--frames",   type=int, default=0,
                        help="Stop after N measured frames (0 = run until Q)")
    parser.add_argument("--warmup",   type=int, default=WARMUP_FRAMES,
                        help=f"Warmup frames (default: {WARMUP_FRAMES})")
    parser.add_argument("--gpu",      action="store_true",
                        help="Force CUDAExecutionProvider (requires onnxruntime-gpu)")
    parser.add_argument("--no-display", action="store_true",
                        help="Headless mode")
    parser.add_argument("--csv",      default=None,
                        help="Export per-frame latency CSV")
    args = parser.parse_args()

    global WARMUP_FRAMES
    WARMUP_FRAMES = args.warmup

    # ── Load models ───────────────────────────────────────────────────────────
    print()
    print(SEP2)
    print("  AURAFACE-V1 BENCHMARK — Loading models …")
    print(SEP2)

    if not os.path.exists(args.model):
        print(f"[ERROR] Model not found: {args.model}")
        print(f"        Download: https://huggingface.co/fal/AuraFace-v1/resolve/main/glintr100.onnx")
        sys.exit(1)

    if not os.path.exists(args.detector):
        print(f"[ERROR] Detector not found: {args.detector}")
        sys.exit(1)

    try:
        import onnxruntime as ort
        if args.gpu:
            # Override provider selection
            import offline_face_app.embedder as emb_mod
            emb_mod._get_providers = lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]

        detector = YuNetDetector(args.detector)
        embedder = ArcFaceEmbedder(args.model)
        db       = FaceDatabase(db_path=args.db, index_path=args.index)
    except Exception as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

    print(f"  DB: {db.index.element_count} face(s) enrolled")
    print(f"  GPU: {gpu_name() if _PYNVML else 'pynvml not installed — install for GPU stats'}")
    print()

    accs = run_benchmark(detector, embedder, db, args)

    if args.csv:
        save_csv(args.csv, accs)


if __name__ == "__main__":
    main()
