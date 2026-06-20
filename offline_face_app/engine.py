import cv2
import numpy as np
from collections import deque, Counter

from offline_face_app.detector import YuNetDetector
from offline_face_app.embedder import ArcFaceEmbedder
from offline_face_app.tracker import SortTracker
from offline_face_app.database import FaceDatabase
from offline_face_app.liveness import LivenessDetector

ENROLL_BLUR_THRESHOLD  = 100.0   
ENROLL_SCORE_THRESHOLD = 0.75   
ENROLL_WIDTH_THRESHOLD = 80

class OfflineFaceEngine:
    def __init__(self, detector_model_path: str, embedder_model_path: str):
        self.detector = YuNetDetector(detector_model_path)
        self.embedder = ArcFaceEmbedder(embedder_model_path)
        self.tracker = SortTracker()
        self.db = FaceDatabase()
        self.liveness = LivenessDetector()

        self.recognition_cache = {}   
        self.history = {}             
        self.frame_count = 0

    def process_frame(self, frame_bgr):
        self.frame_count += 1
        detections = self.detector.detect_and_align(frame_bgr)

        dets_for_tracker = []
        for d in detections:
            bbox = d['bbox']
            dets_for_tracker.append([bbox[0], bbox[1], bbox[2], bbox[3], d['score']])

        dets_for_tracker = np.array(dets_for_tracker) if len(dets_for_tracker) > 0 else np.empty((0, 5))
        tracked_objects = self.tracker.update(dets_for_tracker)

        results = []
        for trk in tracked_objects:
            x1, y1, x2, y2, score, track_id = trk
            track_id = int(track_id)

            best_det  = None
            best_iou  = 0
            for d in detections:
                o = self._iou([x1, y1, x2, y2], d['bbox'])
                if o > best_iou:
                    best_iou = o
                    best_det = d

            if best_det is None:
                continue

            is_live = self.liveness.is_live(track_id, [x1, y1, x2, y2])
            name = "Unknown"
            similarity = 0.0
            distance = 1.0

            if not is_live:
                name = "Spoof Detected"
            else:
                if track_id not in self.recognition_cache or self.frame_count % 10 == 0:
                    emb = self.embedder.embed(best_det['aligned_face'])
                    found_name, sim, dist = self.db.search(emb)
                    raw_name = found_name if found_name else "Unknown"

                    if track_id not in self.history:
                        self.history[track_id] = deque(maxlen=15)
                    self.history[track_id].append(raw_name)

                    counter = Counter(self.history[track_id])
                    stable_name = counter.most_common(1)[0][0]

                    self.recognition_cache[track_id] = (stable_name, sim, dist)

                name, similarity, distance = self.recognition_cache[track_id]

            results.append({
                'track_id' : track_id,
                'bbox'     : [int(x1), int(y1), int(x2), int(y2)],
                'name'     : name,
                'similarity': similarity,
                'distance' : distance,
                'is_live'  : is_live
            })

        return results

    def _frontal_face_score(self, bbox, lmk):
        left_eye = lmk[0]
        right_eye = lmk[1]
        nose = lmk[2]
        
        eye_center = (left_eye + right_eye) / 2.0
        
        eye_width = np.linalg.norm(right_eye - left_eye)
        if eye_width < 1.0:
            return 0.0
            
        nose_offset_x = abs(nose[0] - eye_center[0])
        symmetry_score = 1.0 - (nose_offset_x / eye_width)
        
        return max(0.0, symmetry_score)

    def _log_diagnostics(self, user_id, width, height, blur_score, yunet_score, accepted, rejection_reason):
        import os, csv
        from datetime import datetime
        csv_path = "enrollment_diagnostics.csv"
        file_exists = os.path.exists(csv_path)
        
        with open(csv_path, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["timestamp", "user_name", "face_width", "face_height", "blur_score", "yunet_score", "accepted", "rejection_reason"])
            
            ts = datetime.now().isoformat()
            writer.writerow([ts, user_id, int(width), int(height), round(float(blur_score), 2), round(float(yunet_score), 4), accepted, rejection_reason])
            
        if accepted:
            self._check_and_generate_stats(csv_path)

    def _check_and_generate_stats(self, csv_path):
        import csv
        import numpy as np
        
        accepted_widths = []
        try:
            with open(csv_path, mode='r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row['accepted'] == 'True':
                        accepted_widths.append(float(row['face_width']))
        except Exception:
            return
            
        if len(accepted_widths) == 100:
            print("\n" + "="*50)
            print("  ENROLLMENT DIAGNOSTICS: 100 ACCEPTED SHOTS")
            print("="*50)
            widths = np.array(accepted_widths)
            min_w = np.min(widths)
            max_w = np.max(widths)
            mean_w = np.mean(widths)
            median_w = np.median(widths)
            p5_w = np.percentile(widths, 5)
            p95_w = np.percentile(widths, 95)
            
            print(f"Total Accepted: {len(widths)}")
            print(f"Min Width:    {min_w:.1f} px")
            print(f"Max Width:    {max_w:.1f} px")
            print(f"Mean Width:   {mean_w:.1f} px")
            print(f"Median Width: {median_w:.1f} px")
            print(f"5th %ile:     {p5_w:.1f} px")
            print(f"95th %ile:    {p95_w:.1f} px")
            
            recommended = max(60, int(p5_w - 5))
            print(f"\n[RECOMMENDATION] Optimal ENROLL_WIDTH_THRESHOLD: {recommended} px")
            print("="*50 + "\n")

    def enroll(self, user_id: str, frame_bgr: np.ndarray):
        detections = self.detector.detect_and_align(frame_bgr)
        if not detections:
            self._log_diagnostics(user_id, 0, 0, 0.0, 0.0, False, "No face detected")
            return False, "No face detected"

        best_det = max(
            detections,
            key=lambda d: (d['bbox'][2] - d['bbox'][0]) * (d['bbox'][3] - d['bbox'][1])
        )

        width = best_det['bbox'][2] - best_det['bbox'][0]
        height = best_det['bbox'][3] - best_det['bbox'][1]
        x, y = best_det['bbox'][0], best_det['bbox'][1]
        score = best_det['score']
        
        gray = cv2.cvtColor(best_det['aligned_face'], cv2.COLOR_BGR2GRAY)
        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        frontal_score = self._frontal_face_score(best_det['bbox'], best_det['lmk'])
        
        print(f"[DEBUG] Face width = {int(width)} px")
        print(f"[DEBUG] Face bbox = ({int(x)}, {int(y)}, {int(width)}, {int(height)})")

        accepted = True
        rejection_reason = "Success"
        
        if width < ENROLL_WIDTH_THRESHOLD:
            accepted = False
            rejection_reason = f"Face too small (width={int(width)})"
        elif score < ENROLL_SCORE_THRESHOLD:
            accepted = False
            rejection_reason = "Low detector confidence"
        elif sharpness < ENROLL_BLUR_THRESHOLD:
            accepted = False
            rejection_reason = "Blurry image"
        # Removed frontal_score check to allow multi-pose enrollment

        self._log_diagnostics(user_id, width, height, sharpness, score, accepted, rejection_reason)

        if not accepted:
            return False, rejection_reason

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
