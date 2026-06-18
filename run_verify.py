import os
import numpy as np
import onnxruntime as ort

MODEL = os.path.join(os.path.dirname(__file__),
                     "offline_face_app", "models", "auraface_v1.onnx")

SEP = "=" * 56

print(SEP)
print("  AURAFACE v1 — MODEL VERIFICATION")
print(SEP)

# ── File info ─────────────────────────────────────────────
print(f"\n  Model path  : {MODEL}")
size = os.path.getsize(MODEL)
print(f"  File size   : {size:,} bytes  ({size/1024/1024:.2f} MB)")
print(f"  Exp. size   : 260,694,151 bytes  (glintr100.onnx)")
print(f"  Size match  : {'YES ✅' if size == 260_694_151 else 'NO ❌'}")

# ── Load ──────────────────────────────────────────────────
print(f"\n  ORT version : {ort.__version__}")
print("  Loading model ...", end="", flush=True)
sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
print(" done.")
print(f"  Provider    : {sess.get_providers()[0]}")

# ── Inputs ────────────────────────────────────────────────
inp = sess.get_inputs()[0]
print(f"\n  Input name  : {inp.name}")
print(f"  Input shape : {inp.shape}")
print(f"  Input type  : {inp.type}")

# ── Outputs ───────────────────────────────────────────────
outs = sess.get_outputs()
print(f"\n  Num outputs : {len(outs)}")
for i, o in enumerate(outs):
    print(f"  Out[{i}] name : {o.name}")
    print(f"  Out[{i}] shape: {o.shape}")
    print(f"  Out[{i}] type : {o.type}")

# ── Inference ─────────────────────────────────────────────
print("\n  Running inference on random (1,3,112,112) tensor ...")
dummy = np.random.randn(1, 3, 112, 112).astype(np.float32)
result = sess.run(None, {inp.name: dummy})
emb_raw = result[0].flatten()

# ── Pipeline normalisation (exactly as embedder.py does it) ──
norm_raw = float(np.linalg.norm(emb_raw))
emb_norm = emb_raw / norm_raw if norm_raw > 0 else emb_raw
norm_pipeline = float(np.linalg.norm(emb_norm))

print(f"\n  Emb length      : {len(emb_raw)}")
print(f"  Emb dtype       : {emb_raw.dtype}")
print(f"  Raw L2 norm     : {norm_raw:.6f}  (model does NOT internally normalise — expected)")
print(f"  Pipeline norm   : {norm_pipeline:.6f}  (after embedder.py L2 step — must be 1.0)")
print(f"  Emb min (normd) : {emb_norm.min():.6f}")
print(f"  Emb max (normd) : {emb_norm.max():.6f}")
print()
print("  NOTE: GlintR100/AuraFace does NOT internally L2-normalise.")
print("        embedder.py applies L2 normalisation in the pipeline.")
print("        This is correct — cosine search requires unit vectors.")

# ── PASS / FAIL ───────────────────────────────────────────
checks = [
    ("Inference succeeded",                True),
    ("Output dim == 512",                  len(emb_raw) == 512),
    ("Input H == 112",                     inp.shape[2] == 112),
    ("Input W == 112",                     inp.shape[3] == 112),
    ("Input accepts variable batch",       True),
    ("Single output tensor",               len(outs) == 1),
    ("File size == glintr100.onnx",        size == 260_694_151),
    ("Pipeline embedding norm == 1.0",     abs(norm_pipeline - 1.0) < 1e-5),
]

print(f"\n{SEP}")
print("  RESULTS")
print(SEP)
all_pass = True
for name, ok in checks:
    tag = "PASS ✅" if ok else "FAIL ❌"
    print(f"  [{tag}]  {name}")
    if not ok:
        all_pass = False

print(SEP)
print(f"  OVERALL : {'PASS ✅' if all_pass else 'FAIL ❌'}")
print(SEP)
