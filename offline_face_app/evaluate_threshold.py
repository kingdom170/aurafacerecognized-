"""
evaluate_threshold.py
─────────────────────
Threshold evaluation tool for the offline face recognition pipeline.

Usage (from the offline_face_app/ directory):
    python evaluate_threshold.py
    python evaluate_threshold.py --test-dir test_images --model models/glintr100.onnx
    python evaluate_threshold.py --csv results.csv

Folder layout expected under --test-dir:
    test_images/
    ├── Alice/
    │   ├── img1.jpg
    │   └── img2.jpg
    ├── Bob/
    │   └── img1.jpg
    └── ...

Each sub-folder name is treated as the person's identity label.
All persons in the folder are compared pairwise:
  - Same label  → Genuine pair
  - Diff label  → Impostor pair

Outputs:
  1. Genuine pair  mean / std / min / max
  2. Impostor pair mean / std / min / max
  3. FAR and FRR at every threshold step
  4. Equal Error Rate (EER) and EER threshold
  5. Suggested operating threshold (low-FAR bias)
  6. Optional CSV of the full FAR/FRR sweep
"""

import os
import sys
import cv2
import csv
import argparse
import itertools

import numpy as np

# ── Local package imports ────────────────────────────────────────────────────
# Run from inside offline_face_app/ OR from the project root.
# We try both import paths.
try:
    from offline_face_app.detector import YuNetDetector
    from offline_face_app.embedder import ArcFaceEmbedder
except ImportError:
    # Allow running directly from offline_face_app/
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from detector import YuNetDetector
    from embedder import ArcFaceEmbedder


# ── Defaults ─────────────────────────────────────────────────────────────────
_HERE            = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TEST_DIR = os.path.join(_HERE, "test_images")
DEFAULT_MODEL    = os.path.join(_HERE, "models", "auraface_v1.onnx")
DEFAULT_DETECTOR = os.path.join(_HERE, "models", "face_detection_yunet.onnx")

THRESHOLD_MIN    = 0.20   # cosine distance sweep start
THRESHOLD_MAX    = 0.80   # cosine distance sweep end
THRESHOLD_STEP   = 0.005  # granularity


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def separator(char="─", width=64):
    print(char * width)


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine distance in [0, 2].  0 = identical, 2 = opposite."""
    # Both vectors are already L2-normalised by ArcFaceEmbedder.
    # dot product of unit vectors == cosine similarity.
    sim = float(np.dot(a, b))
    sim = max(-1.0, min(1.0, sim))   # numerical clamp
    return 1.0 - sim


def _img_extensions():
    return {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 – Extract embeddings from all images in test_dir
# ─────────────────────────────────────────────────────────────────────────────

def extract_all_embeddings(test_dir: str, detector: YuNetDetector,
                           embedder: ArcFaceEmbedder) -> dict[str, list]:
    """
    Returns:
        { "PersonName": [emb1, emb2, ...], ... }

    Skips images where no face is detected and prints a warning.
    """
    embeddings: dict[str, list] = {}
    ext = _img_extensions()

    persons = sorted([
        d for d in os.listdir(test_dir)
        if os.path.isdir(os.path.join(test_dir, d))
    ])

    if not persons:
        print(f"[ERROR] No sub-directories found in: {test_dir}")
        sys.exit(1)

    print(f"\n  Found {len(persons)} person(s): {persons}\n")
    separator("·")

    total_ok  = 0
    total_skip = 0

    for person in persons:
        person_dir = os.path.join(test_dir, person)
        files = sorted([
            f for f in os.listdir(person_dir)
            if os.path.splitext(f)[1].lower() in ext
        ])

        if not files:
            print(f"  [{person}]  no images found — skipping.")
            continue

        person_embs = []
        for fname in files:
            img_path = os.path.join(person_dir, fname)
            img = cv2.imread(img_path)
            if img is None:
                print(f"  [{person}]  ✗ cannot read  {fname}")
                total_skip += 1
                continue

            detections = detector.detect_and_align(img)
            if not detections:
                print(f"  [{person}]  ✗ no face      {fname}")
                total_skip += 1
                continue

            # Use the largest detected face
            best = max(detections,
                       key=lambda d: (d["bbox"][2] - d["bbox"][0]) *
                                     (d["bbox"][3] - d["bbox"][1]))

            emb = embedder.embed(best["aligned_face"])
            person_embs.append(emb)
            total_ok += 1
            print(f"  [{person}]  ✓ embedded     {fname}")

        if person_embs:
            embeddings[person] = person_embs

    separator("·")
    print(f"\n  Embeddings extracted : {total_ok}")
    print(f"  Images skipped       : {total_skip}")
    return embeddings


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 – Build genuine and impostor distance lists
# ─────────────────────────────────────────────────────────────────────────────

def build_distance_lists(embeddings: dict[str, list]):
    """
    Returns:
        genuine_distances  : list[float]   — same-person pairs
        impostor_distances : list[float]   — different-person pairs
    """
    genuine   = []
    impostor  = []

    persons = list(embeddings.keys())

    # ── Genuine pairs: all combinations within the same person ───────────────
    for person, embs in embeddings.items():
        for e1, e2 in itertools.combinations(embs, 2):
            genuine.append(cosine_distance(e1, e2))

    # ── Impostor pairs: one sample per person against one from each other ────
    # Full cross-product can be very large with many samples; we take the
    # first embedding from each person for impostor pairs to keep it balanced.
    for p1, p2 in itertools.combinations(persons, 2):
        for e1 in embeddings[p1]:
            for e2 in embeddings[p2]:
                impostor.append(cosine_distance(e1, e2))

    return genuine, impostor


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 – FAR / FRR sweep
# ─────────────────────────────────────────────────────────────────────────────

def compute_far_frr_sweep(genuine: list[float], impostor: list[float]):
    """
    Sweeps threshold from THRESHOLD_MIN to THRESHOLD_MAX.

    At threshold t:
      Accept  if distance < t   (person IS recognised)
      Reject  if distance >= t  (person is NOT recognised)

    FAR(t) = impostors accepted / total impostor pairs   (false accept rate)
    FRR(t) = genuines  rejected / total genuine  pairs   (false reject rate)

    Returns:
        thresholds : np.ndarray
        far_values : np.ndarray
        frr_values : np.ndarray
    """
    g = np.array(genuine)
    i = np.array(impostor)

    thresholds = np.arange(THRESHOLD_MIN, THRESHOLD_MAX + THRESHOLD_STEP,
                           THRESHOLD_STEP)

    far_values = np.array([np.mean(i < t) for t in thresholds])
    frr_values = np.array([np.mean(g >= t) for t in thresholds])

    return thresholds, far_values, frr_values


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 – EER
# ─────────────────────────────────────────────────────────────────────────────

def compute_eer(thresholds, far_values, frr_values):
    """
    Equal Error Rate: the threshold where FAR ≈ FRR.

    We find the crossing point by looking for the smallest |FAR - FRR|.

    Returns:
        eer_threshold : float
        eer           : float   (the error rate at EER, as a fraction)
    """
    diff = np.abs(far_values - frr_values)
    idx  = int(np.argmin(diff))
    eer  = float((far_values[idx] + frr_values[idx]) / 2.0)
    return float(thresholds[idx]), eer


# ─────────────────────────────────────────────────────────────────────────────
# Step 5 – Suggested operating threshold
# ─────────────────────────────────────────────────────────────────────────────

def suggest_threshold(thresholds, far_values, frr_values,
                      target_far: float = 0.01):
    """
    For an attendance system we bias toward low FAR (security).
    Returns the highest threshold where FAR is still below target_far.
    Falls back to EER threshold if target cannot be met.
    """
    candidates = thresholds[far_values <= target_far]
    if len(candidates) == 0:
        # target FAR unachievable — fall back to EER
        eer_t, _ = compute_eer(thresholds, far_values, frr_values)
        return float(eer_t), False
    return float(candidates[-1]), True


# ─────────────────────────────────────────────────────────────────────────────
# Step 6 – Report
# ─────────────────────────────────────────────────────────────────────────────

def print_report(genuine, impostor, thresholds, far_values, frr_values,
                 current_db_threshold: float = 0.20):

    g = np.array(genuine)
    i = np.array(impostor)

    eer_threshold, eer = compute_eer(thresholds, far_values, frr_values)
    suggested, met     = suggest_threshold(thresholds, far_values, frr_values,
                                           target_far=0.01)

    # FAR / FRR at the current DB threshold
    cur_far = float(np.mean(i < current_db_threshold))
    cur_frr = float(np.mean(g >= current_db_threshold))

    separator()
    print("  FACE RECOGNITION THRESHOLD EVALUATION REPORT")
    separator()

    # ── Pair counts ──────────────────────────────────────────────────────────
    print(f"\n  Genuine pairs   : {len(genuine):>6,}")
    print(f"  Impostor pairs  : {len(impostor):>6,}")

    # ── Genuine statistics ───────────────────────────────────────────────────
    separator("·")
    print("\n  GENUINE PAIR DISTANCES  (same person, lower = better)")
    separator("·")
    print(f"  Mean            : {np.mean(g):.4f}")
    print(f"  Std Dev         : {np.std(g):.4f}")
    print(f"  Min             : {np.min(g):.4f}")
    print(f"  Max             : {np.max(g):.4f}")
    print(f"  Median          : {np.median(g):.4f}")
    print(f"  95th percentile : {np.percentile(g, 95):.4f}  ← worst genuine pair")

    # ── Impostor statistics ──────────────────────────────────────────────────
    separator("·")
    print("\n  IMPOSTOR PAIR DISTANCES  (different person, higher = better)")
    separator("·")
    print(f"  Mean            : {np.mean(i):.4f}")
    print(f"  Std Dev         : {np.std(i):.4f}")
    print(f"  Min             : {np.min(i):.4f}  ← closest impostor pair")
    print(f"  Max             : {np.max(i):.4f}")
    print(f"  Median          : {np.median(i):.4f}")
    print(f"  5th  percentile : {np.percentile(i, 5):.4f}  ← easiest-to-fool impostor")

    # ── Separability check ───────────────────────────────────────────────────
    gap = float(np.mean(i) - np.mean(g))
    sep_ratio = gap / (np.std(g) + np.std(i) + 1e-9)
    print(f"\n  Separability gap   : {gap:.4f}  (impostor_mean − genuine_mean)")
    print(f"  Fisher ratio (d')  : {sep_ratio:.4f}  (> 1.0 is good, > 2.0 is excellent)")

    if gap < 0.10:
        print("  ⚠  WARNING: distributions overlap heavily. Model may struggle.")
    elif gap < 0.20:
        print("  ⚠  Moderate separability. Threshold tuning is critical.")
    else:
        print("  ✅  Good separability. Accurate recognition expected.")

    # ── FAR / FRR at candidate thresholds ───────────────────────────────────
    separator("·")
    print("\n  FAR / FRR AT CANDIDATE THRESHOLDS")
    separator("·")
    print(f"  {'Threshold':>10}  {'FAR (%)':>10}  {'FRR (%)':>10}  {'Note'}")
    print(f"  {'─'*10}  {'─'*10}  {'─'*10}  {'─'*20}")

    candidates = np.arange(0.30, 0.65, 0.02)
    for t in candidates:
        idx = int(np.argmin(np.abs(thresholds - t)))
        far = far_values[idx] * 100
        frr = frr_values[idx] * 100
        note = ""
        if abs(t - eer_threshold) < 0.011:
            note = "← EER"
        elif abs(t - suggested) < 0.011:
            note = "← Suggested"
        elif abs(t - current_db_threshold) < 0.011:
            note = "← Current DB"
        print(f"  {t:>10.3f}  {far:>10.2f}  {frr:>10.2f}  {note}")

    # ── EER ─────────────────────────────────────────────────────────────────
    separator("·")
    print(f"\n  EQUAL ERROR RATE (EER)")
    separator("·")
    print(f"  EER threshold   : {eer_threshold:.4f}")
    print(f"  EER             : {eer*100:.2f}%")
    print(f"  At EER:  FAR = {float(np.mean(i < eer_threshold))*100:.2f}%"
          f"   FRR = {float(np.mean(g >= eer_threshold))*100:.2f}%")

    # ── Current threshold performance ────────────────────────────────────────
    separator("·")
    print(f"\n  CURRENT THRESHOLD  (database.py: {current_db_threshold})")
    separator("·")
    print(f"  FAR : {cur_far*100:.2f}%")
    print(f"  FRR : {cur_frr*100:.2f}%")

    # ── Suggested threshold ──────────────────────────────────────────────────
    separator("·")
    print(f"\n  SUGGESTED OPERATING THRESHOLD  (target FAR ≤ 1.00%)")
    separator("·")
    sug_idx = int(np.argmin(np.abs(thresholds - suggested)))
    sug_far = far_values[sug_idx] * 100
    sug_frr = frr_values[sug_idx] * 100

    if met:
        print(f"  Threshold       : {suggested:.4f}")
        print(f"  FAR at this t   : {sug_far:.2f}%")
        print(f"  FRR at this t   : {sug_frr:.2f}%")
    else:
        print(f"  ⚠  Target FAR ≤ 1% could not be met with this dataset.")
        print(f"  Falling back to EER threshold: {suggested:.4f}")
        print(f"  FAR : {sug_far:.2f}%   FRR : {sug_frr:.2f}%")

    separator()
    print(f"\n  ➤  Recommended change in database.py:")
    print(f"\n       threshold = {suggested:.4f}    # was {current_db_threshold}")
    print()
    separator()


# ─────────────────────────────────────────────────────────────────────────────
# Optional CSV export
# ─────────────────────────────────────────────────────────────────────────────

def save_csv(csv_path: str, thresholds, far_values, frr_values):
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["threshold", "FAR", "FRR"])
        for t, far, frr in zip(thresholds, far_values, frr_values):
            writer.writerow([f"{t:.4f}", f"{far:.6f}", f"{frr:.6f}"])
    print(f"  FAR/FRR curve saved → {csv_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="FAR/FRR/EER threshold evaluator for the offline face pipeline."
    )
    parser.add_argument(
        "--test-dir", "-d",
        default=DEFAULT_TEST_DIR,
        help=f"Directory of person sub-folders  (default: {DEFAULT_TEST_DIR})"
    )
    parser.add_argument(
        "--model", "-m",
        default=DEFAULT_MODEL,
        help=f"Path to embedder ONNX model  (default: {DEFAULT_MODEL})"
    )
    parser.add_argument(
        "--detector",
        default=DEFAULT_DETECTOR,
        help=f"Path to YuNet ONNX model  (default: {DEFAULT_DETECTOR})"
    )
    parser.add_argument(
        "--current-threshold", "-t",
        type=float,
        default=0.44,
        help="Current threshold in database.py for comparison  (default: 0.44)"
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="Optional path to save the full FAR/FRR sweep as CSV"
    )
    args = parser.parse_args()

    # ── Validate paths ───────────────────────────────────────────────────────
    if not os.path.isdir(args.test_dir):
        print(f"[ERROR] test-dir not found: {args.test_dir}")
        print(f"        Create it and add sub-folders named after each person.")
        sys.exit(1)

    if not os.path.exists(args.model):
        print(f"[ERROR] Embedder model not found: {args.model}")
        sys.exit(1)

    if not os.path.exists(args.detector):
        print(f"[ERROR] Detector model not found: {args.detector}")
        sys.exit(1)

    # ── Load models ──────────────────────────────────────────────────────────
    separator()
    print("  Loading models …")
    try:
        detector = YuNetDetector(args.detector)
        embedder = ArcFaceEmbedder(args.model)
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

    print(f"  Detector : {os.path.basename(args.detector)}")
    print(f"  Embedder : {os.path.basename(args.model)}")
    print(f"  Test dir : {args.test_dir}")
    separator()

    # ── Extract embeddings ───────────────────────────────────────────────────
    print("\n  Extracting embeddings …\n")
    embeddings = extract_all_embeddings(args.test_dir, detector, embedder)

    if len(embeddings) < 2:
        print("[ERROR] Need images from at least 2 different persons to compute "
              "genuine and impostor pairs.")
        sys.exit(1)

    total_samples = sum(len(v) for v in embeddings.values())
    if total_samples < 4:
        print("[ERROR] Too few successful embeddings. Need at least 4 total.")
        sys.exit(1)

    # ── Build pairs ──────────────────────────────────────────────────────────
    print("\n  Building genuine and impostor pairs …")
    genuine, impostor = build_distance_lists(embeddings)

    if not genuine:
        print("[WARNING] No genuine pairs found. Each person needs ≥ 2 images.")
    if not impostor:
        print("[WARNING] No impostor pairs found. Need ≥ 2 different persons.")

    if not genuine or not impostor:
        print("[ERROR] Cannot compute FAR/FRR without both genuine and "
              "impostor pairs.")
        sys.exit(1)

    print(f"  Genuine  pairs : {len(genuine):,}")
    print(f"  Impostor pairs : {len(impostor):,}")

    # ── Sweep ────────────────────────────────────────────────────────────────
    thresholds, far_values, frr_values = compute_far_frr_sweep(genuine, impostor)

    # ── Report ───────────────────────────────────────────────────────────────
    print_report(genuine, impostor, thresholds, far_values, frr_values,
                 current_db_threshold=args.current_threshold)

    # ── CSV ──────────────────────────────────────────────────────────────────
    if args.csv:
        save_csv(args.csv, thresholds, far_values, frr_values)


if __name__ == "__main__":
    main()
