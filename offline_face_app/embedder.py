import os
import cv2
import numpy as np
import onnxruntime as ort


# ─── ONNX Execution Provider Selection ───────────────────────────────────────
# Priority: CUDA → CPU.  Falls back silently if CUDA is unavailable.
def _get_providers() -> list[str]:
    available = [p for p in ort.get_available_providers()]
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


class ArcFaceEmbedder:
    """
    ONNX Runtime face embedding model wrapper.

    Supports any ArcFace-family ONNX model that:
      - Accepts input shape  [N, 3, 112, 112]  float32  NCHW  RGB
      - Produces output[0]   [N, 512]           float32  NOT internally L2-normalised
        NOTE: GlintR100/AuraFace-v1 returns unnormalised embeddings (L2 norm ≈ 10–12).
              embed() applies explicit L2 normalisation in Step 5. This is required
              for cosine similarity / HNSWLib cosine space to work correctly.

    Compatible models:
      - glintr100.onnx   (AuraFace-v1, fal/AuraFace-v1, Apache-2.0)  ← primary
      - arcface_512.onnx (InsightFace r100, Apache-2.0)
      - adaface_ir101.onnx (AdaFace, MIT) — uses 2-output format, results[0] still works

    Preprocessing (InsightFace / AuraFace standard):
      img = (pixel_value - 127.5) / 128.0
    """

    # Model name shown in reports/logs
    MODEL_NORMALIZATION = "InsightFace-standard: (pixel - 127.5) / 128.0"
    EXPECTED_INPUT_HW   = (112, 112)
    EXPECTED_DIM        = 512

    def __init__(self, model_path: str):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Embedder ONNX model not found: {model_path}\n"
                f"Download AuraFace-v1:\n"
                f"  https://huggingface.co/fal/AuraFace-v1/resolve/main/glintr100.onnx"
            )

        providers = _get_providers()
        self.session = ort.InferenceSession(model_path, providers=providers)

        inp = self.session.get_inputs()[0]
        self.input_name  = inp.name
        self.input_shape = inp.shape           # e.g. [1, 3, 112, 112]
        self.model_path  = model_path

        # Runtime validation
        out_dim = self.session.get_outputs()[0].shape[-1]
        if out_dim != self.EXPECTED_DIM:
            raise ValueError(
                f"Model output dim {out_dim} ≠ expected {self.EXPECTED_DIM}. "
                f"Is this an ArcFace-512 compatible model?"
            )

        active_provider = self.session.get_providers()[0]
        print(f"[Embedder] Loaded: {os.path.basename(model_path)}")
        print(f"[Embedder] Provider: {active_provider}")
        print(f"[Embedder] Input: {self.input_name} {self.input_shape}")
        print(f"[Embedder] Output dim: {out_dim}")

    # ── Public API ────────────────────────────────────────────────────────────

    def embed(self, aligned_bgr: np.ndarray) -> np.ndarray:
        """
        Generates a 512-dimensional L2-normalised face embedding.

        Args:
            aligned_bgr: 112×112 BGR uint8 numpy array (aligned by YuNet).
                         This is the format produced by detector.py.

        Returns:
            np.ndarray: shape (512,), float32, L2-normalised (unit vector).
        """
        # ── Step 1: BGR → RGB ─────────────────────────────────────────────────
        # detector.py outputs BGR (OpenCV native format).
        # AuraFace-v1 / all InsightFace models expect RGB input.
        img_rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)

        # ── Step 2: float32 cast + InsightFace normalization ──────────────────
        # Standard: (pixel - 127.5) / 128.0
        # Range: [-0.9961, +0.9961] for pixel ∈ [0, 255]
        # NOTE: AdaFace used (img / 127.5) - 1.0 = (img - 127.5) / 127.5
        #       AuraFace uses (img - 127.5) / 128.0  ← this line
        img = img_rgb.astype(np.float32)
        img = (img - 127.5) / 128.0

        # ── Step 3: HWC → CHW + batch dimension ──────────────────────────────
        img    = img.transpose(2, 0, 1)            # (3, 112, 112)
        tensor = np.expand_dims(img, axis=0)       # (1, 3, 112, 112)

        # ── Step 4: ONNX inference ────────────────────────────────────────────
        # results[0] = embedding for both AdaFace (2-output) and AuraFace (1-output)
        results   = self.session.run(None, {self.input_name: tensor})
        embedding = results[0].flatten()           # shape: (512,)

        # ── Step 5: L2 normalisation ──────────────────────────────────────────
        # Both AdaFace and AuraFace internally L2-normalise.
        # This step is a safe redundant guard for numerical precision.
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        return embedding  # float32, shape (512,), unit vector

    # ── Convenience ───────────────────────────────────────────────────────────

    def embed_batch(self, aligned_bgr_list: list[np.ndarray]) -> np.ndarray:
        """
        Embed multiple aligned faces in one forward pass.

        Args:
            aligned_bgr_list: list of N × (112×112 BGR) arrays.

        Returns:
            np.ndarray: shape (N, 512), each row L2-normalised.
        """
        if not aligned_bgr_list:
            return np.empty((0, self.EXPECTED_DIM), dtype=np.float32)

        tensors = []
        for bgr in aligned_bgr_list:
            rgb  = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            img  = ((rgb.astype(np.float32)) - 127.5) / 128.0
            tensors.append(img.transpose(2, 0, 1))           # (3, 112, 112)

        batch  = np.stack(tensors, axis=0)                   # (N, 3, 112, 112)
        result = self.session.run(None, {self.input_name: batch})[0]  # (N, 512)

        # Row-wise L2 norm
        norms = np.linalg.norm(result, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        return (result / norms).astype(np.float32)
