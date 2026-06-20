import os
import cv2
import numpy as np

REFERENCE_FACIAL_POINTS = np.array([
    [38.2946, 51.6963],  # Left eye
    [73.5318, 51.5014],  # Right eye
    [56.0252, 71.7366],  # Nose
    [41.5493, 92.3655],  # Left mouth
    [70.7299, 92.2041]   # Right mouth
], dtype=np.float32)

class YuNetDetector:
    def __init__(self, model_path: str, score_threshold=0.6, nms_threshold=0.3):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"YuNet model not found at {model_path}")
        
        self.detector = cv2.FaceDetectorYN.create(
            model=model_path,
            config="",
            input_size=(320, 320),
            score_threshold=score_threshold,
            nms_threshold=nms_threshold,
            top_k=5000
        )
        
    def detect_and_align(self, img_bgr, crop_size=(112, 112)):
        """Returns: list of dicts with 'bbox', 'score', 'aligned_face', 'lmk'"""
        height, width = img_bgr.shape[:2]
        self.detector.setInputSize((width, height))
        
        ret, faces = self.detector.detect(img_bgr)
        results = []
        
        if faces is None:
            return results
            
        for face in faces:
            x1, y1, w, h = face[0:4]
            score = face[-1]
            
            lmk = np.array([
                [face[4], face[5]],     # Left eye
                [face[6], face[7]],     # Right eye
                [face[8], face[9]],     # Nose
                [face[10], face[11]],   # Left mouth
                [face[12], face[13]]    # Right mouth
            ], dtype=np.float32)
            
            # Align
            tform, _ = cv2.estimateAffinePartial2D(lmk, REFERENCE_FACIAL_POINTS, method=cv2.LMEDS)
            if tform is None:
                continue
                
            aligned = cv2.warpAffine(img_bgr, tform, crop_size, borderValue=0.0)
            
            results.append({
                'bbox': [x1, y1, x1+w, y1+h],
                'score': score,
                'aligned_face': aligned, # BGR format
                'lmk': lmk
            })
            
        return results
