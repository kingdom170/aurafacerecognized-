import os
import cv2
import numpy as np
import onnxruntime as ort

def _get_providers() -> list[str]:
    available = [p for p in ort.get_available_providers()]
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]

class ArcFaceEmbedder:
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
        self.input_shape = inp.shape
        self.model_path  = model_path

        out_dim = self.session.get_outputs()[0].shape[-1]
        if out_dim != self.EXPECTED_DIM:
            raise ValueError(
                f"Model output dim {out_dim} ≠ expected {self.EXPECTED_DIM}. "
                f"Is this an ArcFace-512 compatible model?"
            )

        active_provider = self.session.get_providers()[0]
        print(f"[Embedder] Provider: {active_provider}")

    def embed(self, aligned_bgr: np.ndarray) -> np.ndarray:
        aligned_bgr = self._apply_clahe(aligned_bgr)
        
        # 1. Original embedding
        img_rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
        img = img_rgb.astype(np.float32)
        img = (img - 127.5) / 128.0
        img = img.transpose(2, 0, 1)            
        tensor = np.expand_dims(img, axis=0)       
        results = self.session.run(None, {self.input_name: tensor})
        emb_original = results[0].flatten()           

        # 2. Flipped embedding
        face_flip = cv2.flip(aligned_bgr, 1)
        img_rgb_flip = cv2.cvtColor(face_flip, cv2.COLOR_BGR2RGB)
        img_flip = img_rgb_flip.astype(np.float32)
        img_flip = (img_flip - 127.5) / 128.0
        img_flip = img_flip.transpose(2, 0, 1)            
        tensor_flip = np.expand_dims(img_flip, axis=0)       
        results_flip = self.session.run(None, {self.input_name: tensor_flip})
        emb_flip = results_flip[0].flatten()

        # 3. Average and normalize
        embedding = (emb_original + emb_flip) / 2.0
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        return embedding

    def _apply_clahe(self, bgr: np.ndarray) -> np.ndarray:
        clahe  = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        ycrcb  = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        ycrcb[:, :, 0] = clahe.apply(ycrcb[:, :, 0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    def embed_batch(self, aligned_bgr_list: list[np.ndarray]) -> np.ndarray:
        if not aligned_bgr_list:
            return np.empty((0, self.EXPECTED_DIM), dtype=np.float32)

        tensors = []
        for bgr in aligned_bgr_list:
            rgb  = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            img  = ((rgb.astype(np.float32)) - 127.5) / 128.0
            tensors.append(img.transpose(2, 0, 1))

        batch  = np.stack(tensors, axis=0)
        result = self.session.run(None, {self.input_name: batch})[0]

        norms = np.linalg.norm(result, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        return (result / norms).astype(np.float32)
