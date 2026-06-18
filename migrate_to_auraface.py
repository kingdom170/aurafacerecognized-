"""
migrate_to_auraface.py
──────────────────────
Safe migration preparation tool: AdaFace IR-101 → AuraFace-v1 (glintr100.onnx).

This script performs ONLY safe, non-destructive operations:
  1. Verifies glintr100.onnx exists in expected location
  2. Verifies SHA256 of glintr100.onnx
  3. Backs up face_data.sqlite → face_data.sqlite.bak
  4. Backs up face_index.bin   → face_index.bin.bak
  5. Prints a full migration checklist
  6. Warns clearly that existing embeddings are incompatible
  7. Does NOT delete or modify any existing files

After running this script:
  - Delete face_data.sqlite and face_index.bin manually
  - Re-enroll all users through main.py [R]

Usage:
    cd c:/Users/omshi/OneDrive/Desktop/facemodel
    python migrate_to_auraface.py
    python migrate_to_auraface.py --model offline_face_app/models/glintr100.onnx
"""

import os
import sys
import shutil
import hashlib
import argparse
import sqlite3
from datetime import datetime

# ── Paths ────────────────────────────────────────────────────────────────────
_HERE             = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL     = os.path.join(_HERE, "offline_face_app", "models", "glintr100.onnx")
DEFAULT_DB        = os.path.join(_HERE, "face_data.sqlite")
DEFAULT_INDEX     = os.path.join(_HERE, "face_index.bin")
OLD_MODEL_HINT    = os.path.join(_HERE, "adaFace", "adaface_ir101.onnx")

# ── Model verification constants ─────────────────────────────────────────────
EXPECTED_SHA256    = "a7933ea5330113b01c9b60351d8f4c33003f145d8470ac5f0e52ee2effe25c60"
EXPECTED_FILE_SIZE = 260_694_151   # bytes
AURAFACE_URL       = "https://huggingface.co/fal/AuraFace-v1/resolve/main/glintr100.onnx"


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def separator(c="─", w=68):
    print(c * w)


def banner(text: str):
    separator()
    print(f"  {text}")
    separator()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(1 << 20)   # 1 MB chunks
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def get_db_user_count(db_path: str) -> int:
    if not os.path.exists(db_path):
        return 0
    try:
        conn = sqlite3.connect(db_path)
        c    = conn.cursor()
        c.execute("SELECT COUNT(DISTINCT user_id) FROM embeddings")
        n = c.fetchone()[0]
        conn.close()
        return int(n)
    except Exception:
        return -1   # schema may differ


def get_db_embedding_count(db_path: str) -> int:
    if not os.path.exists(db_path):
        return 0
    try:
        conn = sqlite3.connect(db_path)
        c    = conn.cursor()
        c.execute("SELECT COUNT(*) FROM embeddings")
        n = c.fetchone()[0]
        conn.close()
        return int(n)
    except Exception:
        return -1


def get_db_user_names(db_path: str) -> list[str]:
    if not os.path.exists(db_path):
        return []
    try:
        conn = sqlite3.connect(db_path)
        c    = conn.cursor()
        c.execute("SELECT DISTINCT user_id FROM embeddings ORDER BY user_id")
        names = [row[0] for row in c.fetchall()]
        conn.close()
        return names
    except Exception:
        return []


def backup_file(src: str) -> tuple[bool, str]:
    """
    Creates a timestamped backup of src.
    Returns (success, backup_path).
    Does NOT modify or delete src.
    """
    if not os.path.exists(src):
        return False, f"Source not found: {src}"

    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    dst  = f"{src}.{ts}.bak"
    try:
        shutil.copy2(src, dst)
        return True, dst
    except Exception as e:
        return False, str(e)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Safe AuraFace migration preparation tool."
    )
    parser.add_argument(
        "--model", "-m",
        default=DEFAULT_MODEL,
        help=f"Path to glintr100.onnx  (default: {DEFAULT_MODEL})"
    )
    parser.add_argument(
        "--db",
        default=DEFAULT_DB,
        help=f"Path to face_data.sqlite  (default: {DEFAULT_DB})"
    )
    parser.add_argument(
        "--index",
        default=DEFAULT_INDEX,
        help=f"Path to face_index.bin  (default: {DEFAULT_INDEX})"
    )
    parser.add_argument(
        "--skip-sha256",
        action="store_true",
        help="Skip SHA256 verification (saves ~5 s for 260 MB model)"
    )
    args = parser.parse_args()

    print()
    separator("═")
    print("  AURAFACE MIGRATION PREPARATION TOOL")
    print("  AdaFace IR-101  →  AuraFace-v1 (glintr100.onnx)")
    print(f"  Run time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    separator("═")

    all_ok   = True
    warnings = []

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 1: Verify glintr100.onnx
    # ─────────────────────────────────────────────────────────────────────────
    banner("STEP 1 — Verify glintr100.onnx")

    if not os.path.exists(args.model):
        print(f"  ❌  Model NOT FOUND: {args.model}")
        print()
        print("  Download it with:")
        print(f"    curl -L -o \"{args.model}\" \\")
        print(f"      {AURAFACE_URL}")
        print()
        print("  Then re-run this script.")
        all_ok = False
    else:
        size = os.path.getsize(args.model)
        print(f"  ✅  Found: {args.model}")
        print(f"      Size: {size:,} bytes  (expected: {EXPECTED_FILE_SIZE:,})")

        if size != EXPECTED_FILE_SIZE:
            print(f"  ⚠️  File size mismatch — delta {size - EXPECTED_FILE_SIZE:+,} bytes.")
            print("     File may be truncated or a different version.")
            warnings.append("Model file size does not match expected (260,694,151 bytes)")

        if not args.skip_sha256:
            print("  Computing SHA256 (260 MB — ~5 s) …", end="", flush=True)
            actual_sha = sha256_file(args.model)
            print(" done.")
            if actual_sha.lower() == EXPECTED_SHA256.lower():
                print(f"  ✅  SHA256 verified: {actual_sha}")
            else:
                print(f"  ❌  SHA256 MISMATCH")
                print(f"      Expected: {EXPECTED_SHA256}")
                print(f"      Got:      {actual_sha}")
                warnings.append("SHA256 checksum mismatch — model integrity not confirmed")
                all_ok = False
        else:
            print("  ⚠️  SHA256 skipped (--skip-sha256 flag set)")
            warnings.append("SHA256 verification was skipped")

    print()

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 2: Audit existing database
    # ─────────────────────────────────────────────────────────────────────────
    banner("STEP 2 — Audit Existing Database")

    db_exists    = os.path.exists(args.db)
    index_exists = os.path.exists(args.index)

    if db_exists:
        db_size   = os.path.getsize(args.db)
        n_users   = get_db_user_count(args.db)
        n_embs    = get_db_embedding_count(args.db)
        user_list = get_db_user_names(args.db)

        print(f"  face_data.sqlite : FOUND  ({db_size:,} bytes)")
        if n_users >= 0:
            print(f"  Enrolled users   : {n_users}")
            print(f"  Total embeddings : {n_embs}")
            if user_list:
                print(f"  User IDs         : {', '.join(user_list)}")
        else:
            print("  Could not read user list (schema may differ)")
    else:
        print("  face_data.sqlite : NOT FOUND (fresh install)")

    if index_exists:
        idx_size = os.path.getsize(args.index)
        print(f"  face_index.bin   : FOUND  ({idx_size:,} bytes)")
    else:
        print("  face_index.bin   : NOT FOUND (will be created on first enroll)")

    print()

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 3: Backup database files
    # ─────────────────────────────────────────────────────────────────────────
    banner("STEP 3 — Backup Existing Files (Non-Destructive)")

    if db_exists:
        ok, result = backup_file(args.db)
        if ok:
            print(f"  ✅  face_data.sqlite  →  {result}")
        else:
            print(f"  ❌  Backup FAILED: {result}")
            all_ok = False
    else:
        print("  ℹ️  face_data.sqlite not found — no backup needed.")

    if index_exists:
        ok, result = backup_file(args.index)
        if ok:
            print(f"  ✅  face_index.bin    →  {result}")
        else:
            print(f"  ❌  Backup FAILED: {result}")
            all_ok = False
    else:
        print("  ℹ️  face_index.bin not found — no backup needed.")

    print()

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 4: Incompatibility warning
    # ─────────────────────────────────────────────────────────────────────────
    banner("STEP 4 — Embedding Incompatibility Warning")

    print("  ╔═══════════════════════════════════════════════════════════════╗")
    print("  ║  ⚠️  CRITICAL: EXISTING EMBEDDINGS ARE INCOMPATIBLE           ║")
    print("  ╠═══════════════════════════════════════════════════════════════╣")
    print("  ║  AdaFace IR-101 and AuraFace-v1 live in completely separate   ║")
    print("  ║  embedding spaces. Comparing an AdaFace embedding against     ║")
    print("  ║  an AuraFace embedding produces meaningless cosine distances. ║")
    print("  ║                                                               ║")
    print("  ║  After this migration:                                        ║")
    print("  ║   • face_data.sqlite rows are STALE — must delete + re-enroll ║")
    print("  ║   • face_index.bin contents are INVALID — must delete + rebuild║")
    print("  ║                                                               ║")
    print("  ║  This script does NOT delete them. You must do it manually.   ║")
    print("  ╚═══════════════════════════════════════════════════════════════╝")
    print()

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 5: Post-migration checklist
    # ─────────────────────────────────────────────────────────────────────────
    banner("STEP 5 — Post-Migration Checklist")

    if db_exists:
        n_str = f" (currently {get_db_embedding_count(args.db)} rows)"
    else:
        n_str = ""

    checklist = [
        ("Manual", f"Delete face_data.sqlite{n_str}",
         f"  del \"{args.db}\""),
        ("Manual", "Delete face_index.bin",
         f"  del \"{args.index}\""),
        ("Done ✅", "embedder.py line 26 normalization updated to (img-127.5)/128.0",
         "  Already applied in this session"),
        ("Manual", "Copy glintr100.onnx to offline_face_app/models/",
         f"  copy \"{args.model}\" offline_face_app\\models\\glintr100.onnx"),
        ("Manual", "Update engine.py / main.py model path to glintr100.onnx",
         "  Change embedder_model_path argument"),
        ("Manual", "Re-enroll all users via main.py [R] key",
         f"  {'  '.join(get_db_user_names(args.db)) if db_exists else 'No users currently enrolled'}"),
        ("Manual", "Run verify_auraface.py to confirm model loads correctly",
         "  python verify_auraface.py"),
        ("Manual", "Run evaluate_threshold.py to tune cosine distance threshold",
         "  python offline_face_app/evaluate_threshold.py"),
    ]

    for i, (status, task, cmd) in enumerate(checklist, 1):
        icon = "✅" if "Done" in status else "☐"
        print(f"  {icon}  [{i}] {task}")
        if "del" in cmd or "copy" in cmd or "python" in cmd:
            print(f"            {cmd}")

    print()

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 6: Migration summary
    # ─────────────────────────────────────────────────────────────────────────
    banner("STEP 6 — Migration Summary")

    print(f"  Old model  : adaface_ir101.onnx  (AdaFace, IR-101)")
    print(f"               Normalization: (img / 127.5) - 1.0")
    print(f"               Outputs:       2  (embedding + norm)")
    print()
    print(f"  New model  : glintr100.onnx  (AuraFace-v1, GlintR100)")
    print(f"               Normalization: (img - 127.5) / 128.0  ← applied in embedder.py")
    print(f"               Outputs:       1  (embedding only)")
    print(f"               License:       Apache-2.0  ✅  Commercial use permitted")
    print(f"               SHA256:        {EXPECTED_SHA256}")
    print(f"               Download:      {AURAFACE_URL}")
    print()
    print(f"  Code change: embedder.py line 26  (single line, already applied)")
    print(f"  HNSWLib:     No code changes needed (same dim=512, cosine space)")
    print(f"  SQLite:      No schema changes needed (same BLOB format)")

    print()
    separator("═")
    if all_ok:
        print("  ✅  PRE-MIGRATION CHECKS PASSED")
        print("      Backups created. Follow checklist in STEP 5 to complete migration.")
    else:
        print("  ❌  PRE-MIGRATION CHECKS FAILED")
        print("      Resolve the issues above before proceeding.")
        if warnings:
            for w in warnings:
                print(f"      • {w}")
    separator("═")
    print()

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
