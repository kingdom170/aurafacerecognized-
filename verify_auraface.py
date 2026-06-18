"""
verify_auraface.py
──────────────────
Model verification tool for glintr100.onnx (AuraFace-v1).

Validates:
  1. Model file exists and is loadable
  2. Input tensor name
  3. Input tensor shape (must be [N, 3, 112, 112])
  4. Output tensor name
  5. Output tensor shape (must be [N, 512])
  6. Output dimension == 512
  7. Input spatial size == 112 × 112
  8. Embedding quality (unit norm on random input)

Returns PASS or FAIL with full diagnostics.

Usage:
    python verify_auraface.py
    python verify_auraface.py --model path/to/glintr100.onnx
    python verify_auraface.py --sha256
"""

import os
import sys
import hashlib
import argparse
import numpy as np

# ── Expected values (verified from fal/AuraFace-v1 HuggingFace repository) ──
EXPECTED_INPUT_H   = 112
EXPECTED_INPUT_W   = 112
EXPECTED_INPUT_C   = 3
EXPECTED_OUT_DIM   = 512
EXPECTED_SHA256    = "a7933ea5330113b01c9b60351d8f4c33003f145d8470ac5f0e52ee2effe25c60"
EXPECTED_FILE_SIZE = 260_694_151   # bytes

_HERE         = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(_HERE, "offline_face_app", "models", "glintr100.onnx")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

class CheckResult:
    def __init__(self, name: str):
        self.name    = name
        self.passed  = False
        self.message = ""

    def ok(self, msg: str):
        self.passed  = True
        self.message = msg
        return self

    def fail(self, msg: str):
        self.passed  = False
        self.message = msg
        return self


def separator(c="─", w=64):
    print(c * w)


def print_check(result: CheckResult):
    icon = "✅ PASS" if result.passed else "❌ FAIL"
    print(f"  {icon}  {result.name}")
    print(f"         {result.message}")


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


# ─────────────────────────────────────────────────────────────────────────────
# Verification checks
# ─────────────────────────────────────────────────────────────────────────────

def run_checks(model_path: str, verify_sha: bool) -> list[CheckResult]:
    checks: list[CheckResult] = []

    # ── C1: File exists ───────────────────────────────────────────────────────
    c = CheckResult("Model file exists")
    if os.path.exists(model_path):
        size = os.path.getsize(model_path)
        c.ok(f"{model_path}  ({size:,} bytes)")
    else:
        c.fail(f"File not found: {model_path}")
        checks.append(c)
        print_check(c)
        print("\n  ⛔  Cannot continue without model file.")
        return checks
    checks.append(c)

    # ── C2: File size ─────────────────────────────────────────────────────────
    c = CheckResult("File size")
    actual_size = os.path.getsize(model_path)
    if actual_size == EXPECTED_FILE_SIZE:
        c.ok(f"{actual_size:,} bytes (matches expected {EXPECTED_FILE_SIZE:,})")
    else:
        delta = actual_size - EXPECTED_FILE_SIZE
        c.fail(f"Got {actual_size:,} bytes, expected {EXPECTED_FILE_SIZE:,} "
               f"(delta: {delta:+,} bytes)")
    checks.append(c)

    # ── C3: SHA256 (optional, slow for 260 MB) ────────────────────────────────
    if verify_sha:
        c = CheckResult("SHA256 checksum")
        print("  Computing SHA256 (260 MB — please wait ~5 s) …", end="", flush=True)
        actual_sha = sha256_file(model_path)
        print(" done.")
        if actual_sha.lower() == EXPECTED_SHA256.lower():
            c.ok(f"{actual_sha}")
        else:
            c.fail(f"Expected : {EXPECTED_SHA256}\n"
                   f"         Got      : {actual_sha}\n"
                   f"         File may be corrupted or is a different version.")
        checks.append(c)

    # ── C4: ONNX Runtime loads ────────────────────────────────────────────────
    c = CheckResult("ONNX Runtime loads model")
    try:
        import onnxruntime as ort
        session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        c.ok(f"ONNX Runtime {ort.__version__}  providers={session.get_providers()}")
    except Exception as e:
        c.fail(str(e))
        checks.append(c)
        print_check(c)
        return checks
    checks.append(c)

    # ── C5: Input tensor name ─────────────────────────────────────────────────
    c   = CheckResult("Input tensor name")
    inp = session.get_inputs()[0]
    c.ok(f'"{inp.name}"')
    checks.append(c)

    # ── C6: Input tensor shape ────────────────────────────────────────────────
    c     = CheckResult("Input tensor shape")
    shape = inp.shape   # e.g. [1, 3, 112, 112]
    h     = shape[2] if len(shape) == 4 else None
    w     = shape[3] if len(shape) == 4 else None
    ch    = shape[1] if len(shape) == 4 else None

    shape_ok = (
        len(shape) == 4
        and ch    == EXPECTED_INPUT_C
        and h     == EXPECTED_INPUT_H
        and w     == EXPECTED_INPUT_W
    )
    if shape_ok:
        c.ok(f"{shape}  (NCHW, C={ch}, H={h}, W={w})")
    else:
        c.fail(f"Got {shape}, expected [N, {EXPECTED_INPUT_C}, "
               f"{EXPECTED_INPUT_H}, {EXPECTED_INPUT_W}]")
    checks.append(c)

    # ── C7: Input spatial size 112 × 112 ─────────────────────────────────────
    c = CheckResult(f"Input spatial size == {EXPECTED_INPUT_H}×{EXPECTED_INPUT_W}")
    if shape_ok:
        c.ok(f"{h} × {w}")
    else:
        c.fail(f"Spatial dims: {h} × {w} — expected {EXPECTED_INPUT_H} × {EXPECTED_INPUT_W}")
    checks.append(c)

    # ── C8: Output tensor name ────────────────────────────────────────────────
    c   = CheckResult("Output tensor name")
    out = session.get_outputs()[0]
    c.ok(f'"{out.name}"')
    checks.append(c)

    # ── C9: Output tensor shape ───────────────────────────────────────────────
    c        = CheckResult("Output tensor shape")
    out_shape = out.shape
    c.ok(f"{out_shape}")
    checks.append(c)

    # ── C10: Output dimension == 512 ─────────────────────────────────────────
    c       = CheckResult(f"Output dimension == {EXPECTED_OUT_DIM}")
    out_dim  = out_shape[-1] if out_shape else None
    if out_dim == EXPECTED_OUT_DIM:
        c.ok(f"{out_dim}")
    else:
        c.fail(f"Got {out_dim}, expected {EXPECTED_OUT_DIM}")
    checks.append(c)

    # ── C11: Live inference smoke test ────────────────────────────────────────
    c = CheckResult("Live inference (random 112×112 input)")
    try:
        dummy = np.random.randn(1, EXPECTED_INPUT_C,
                                EXPECTED_INPUT_H,
                                EXPECTED_INPUT_W).astype(np.float32)
        out_arr = session.run(None, {inp.name: dummy})[0]
        emb     = out_arr.flatten()

        if emb.shape[0] != EXPECTED_OUT_DIM:
            c.fail(f"Output shape: {emb.shape} — expected ({EXPECTED_OUT_DIM},)")
        else:
            norm    = float(np.linalg.norm(emb))
            abs_val = float(np.max(np.abs(emb)))
            c.ok(f"Output shape: {emb.shape}  "
                 f"L2-norm: {norm:.6f}  "
                 f"Max |val|: {abs_val:.6f}")
    except Exception as e:
        c.fail(str(e))
    checks.append(c)

    # ── C12: Embedding norm ≈ 1.0 (model internally normalises) ──────────────
    c = CheckResult("Embedding is L2-normalised (‖emb‖ ≈ 1.0)")
    try:
        norm = float(np.linalg.norm(out_arr.flatten()))
        if abs(norm - 1.0) < 0.01:
            c.ok(f"‖emb‖ = {norm:.6f}  (within 0.01 of 1.0)")
        else:
            c.fail(f"‖emb‖ = {norm:.6f}  (model may not be internally normalised — "
                   f"embedder.py L2-norm step will handle this)")
    except Exception as e:
        c.fail(str(e))
    checks.append(c)

    return checks


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="AuraFace-v1 (glintr100.onnx) model verification tool."
    )
    parser.add_argument(
        "--model", "-m",
        default=DEFAULT_MODEL,
        help=f"Path to glintr100.onnx  (default: {DEFAULT_MODEL})"
    )
    parser.add_argument(
        "--sha256",
        action="store_true",
        help="Compute and verify SHA256 checksum (adds ~5 seconds for 260 MB file)"
    )
    args = parser.parse_args()

    separator("═")
    print("  AURAFACE-V1 MODEL VERIFICATION")
    print(f"  Model : {args.model}")
    separator("═")
    print()

    checks = run_checks(args.model, verify_sha=args.sha256)

    print()
    separator()

    passed = sum(1 for c in checks if c.passed)
    total  = len(checks)
    failed = [c for c in checks if not c.passed]

    # Re-print all results in table form
    print(f"\n  Results: {passed}/{total} checks passed\n")
    for c in checks:
        print_check(c)

    print()
    separator("═")

    if not failed:
        print("  ✅  PASS — AuraFace-v1 model is valid and ready for use.")
        print("       Next step: run migrate_to_auraface.py to prepare the database.")
    else:
        print(f"  ❌  FAIL — {len(failed)} check(s) did not pass:")
        for c in failed:
            print(f"       • {c.name}: {c.message}")
        print()
        print("  Resolve all failures before proceeding with migration.")

    separator("═")
    print()

    sys.exit(0 if not failed else 1)


if __name__ == "__main__":
    main()
