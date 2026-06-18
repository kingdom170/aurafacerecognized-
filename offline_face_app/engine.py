import cv2
import numpy as np

from offline_face_app.detector import YuNetDetector
from offline_face_app.embedder import ArcFaceEmbedder
from offline_face_app.tracker import SortTracker
from offline_face_app.database import FaceDatabase
from offline_face_app.liveness import LivenessDetector

class OfflineFaceEngine:
    def __init__(self, detector_model_path: str, embedder_model_path: str):
        self.detector = YuNetDetector(detector_model_path)
        self.embedder = ArcFaceEmbedder(embedder_model_path)
        self.tracker = SortTracker()
        self.db = FaceDatabase()
        self.liveness = LivenessDetector()
        
        self.recognition_cache = {} # track_id -> (name, similarity)
        self.frame_count = 0

    def process_frame(self, frame_bgr):
        self.frame_count += 1
        
        # 1. Detect & Align
        detections = self.detector.detect_and_align(frame_bgr)
        
        # Prepare for tracker: [x1, y1, x2, y2, score]
        dets_for_tracker = []
        for d in detections:
            bbox = d['bbox']
            dets_for_tracker.append([bbox[0], bbox[1], bbox[2], bbox[3], d['score']])
            
        dets_for_tracker = np.array(dets_for_tracker) if len(dets_for_tracker) > 0 else np.empty((0, 5))
        
        # 2. Track
        tracked_objects = self.tracker.update(dets_for_tracker)
        
        results = []
        # Match tracked objects back to detections to get the aligned face
        for trk in tracked_objects:
            x1, y1, x2, y2, score, track_id = trk
            track_id = int(track_id)
            
            # Find closest detection
            best_det = None
            best_iou = 0
            for d in detections:
                o = self._iou([x1, y1, x2, y2], d['bbox'])
                if o > best_iou:
                    best_iou = o
                    best_det = d
                    
            if best_det is None:
                continue
                
            # 3. Liveness Check
            is_live = self.liveness.is_live(track_id, [x1, y1, x2, y2])
            
            name = "Unknown"
            similarity = 0.0
            
            if not is_live:
                name = "Spoof Detected"
            else:
                # 4. Recognize (run every 10 frames per track_id to save CPU)
                if track_id not in self.recognition_cache or self.frame_count % 10 == 0:
                    emb = self.embedder.embed(best_det['aligned_face'])
                    found_name, sim = self.db.search(emb)
                    if found_name:
                        self.recognition_cache[track_id] = (found_name, sim)
                    else:
                        self.recognition_cache[track_id] = ("Unknown", sim)
                
                name, similarity = self.recognition_cache[track_id]
                
            results.append({
                'track_id': track_id,
                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                'name': name,
                'similarity': similarity,
                'is_live': is_live
            })
            
        return results

    def enroll(self, user_id, frame_bgr):
        detections = self.detector.detect_and_align(frame_bgr)
        if not detections:
            return False, "No face detected"
            
        # Get largest face
        best_det = max(detections, key=lambda d: (d['bbox'][2]-d['bbox'][0])*(d['bbox'][3]-d['bbox'][1]))
        
        emb = self.embedder.embed(best_det['aligned_face'])
        self.db.enroll(user_id, emb)
        return True, "Success"

    def _iou(self, bb_test, bb_gt):
        xx1 = max(bb_test[0], bb_gt[0])
        yy1 = max(bb_test[1], bb_gt[1])
        xx2 = min(bb_test[2], bb_gt[2])
        yy2 = min(bb_test[3], bb_gt[3])
        w = max(0., xx2 - xx1)
        h = max(0., yy2 - yy1)
        wh = w * h
        return wh / ((bb_test[2]-bb_test[0])*(bb_test[3]-bb_test[1]) + (bb_gt[2]-bb_gt[0])*(bb_gt[3]-bb_gt[1]) - wh)
