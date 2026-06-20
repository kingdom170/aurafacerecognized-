import cv2
import os
import sys
import time

from offline_face_app.engine import OfflineFaceEngine

def enroll_user(engine: OfflineFaceEngine, cap):
    TOTAL_SHOTS   = 10
    SHOT_DELAY    = 0.5   
    COUNTDOWN_SEC = 3

    print("\n" + "="*40)
    print("  ENROLLMENT MODE")
    print("="*40)
    name = input("Enter name for new person: ").strip()
    if not name:
        print("[CANCELLED] No name entered.")
        return

    print(f"Get ready! Capturing {TOTAL_SHOTS} shots in {COUNTDOWN_SEC} seconds...")
    deadline = time.time() + COUNTDOWN_SEC
    while time.time() < deadline:
        ret, frame = cap.read()
        if not ret:
            break
        remaining = int(deadline - time.time()) + 1
        cv2.putText(frame, f"Enrolling '{name}' — starting in {remaining}s",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
        cv2.putText(frame, f"Look straight at the camera",
                    (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.imshow("Offline Face Recognition", frame)
        cv2.waitKey(1)

    captured = 0
    failed   = 0

    pose_names = ["Look Straight", "Look Left", "Look Right", "Look Up", "Look Down"]

    while captured < TOTAL_SHOTS:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read from webcam.")
            break

        success, msg = engine.enroll(name, frame)

        if success:
            captured += 1
            print(f"[INFO] Captured shot {captured}/{TOTAL_SHOTS}")
            pose_idx = (captured - 1) // 2
            pose_name = pose_names[pose_idx] if pose_idx < 5 else "Done"
            shot_in_pose = ((captured - 1) % 2) + 1
            hint = f"[{pose_name.upper()}] Captured {shot_in_pose}/2"
            color = (0, 255, 100)
        else:
            failed += 1
            print(f"[REJECTED] {msg}")
            hint = f"No face detected — hold still ({msg})"
            color = (0, 100, 255)
            if failed > 50:
                print("[WARNING] Too many failed captures. Aborting.")
                break

        progress_w = int((captured / TOTAL_SHOTS) * 300)
        cv2.rectangle(frame, (20, frame.shape[0] - 50),
                      (320, frame.shape[0] - 25), (50, 50, 50), -1)
        cv2.rectangle(frame, (20, frame.shape[0] - 50),
                      (20 + progress_w, frame.shape[0] - 25), (0, 220, 100), -1)
        
        current_pose_idx = captured // 2
        current_pose = pose_names[current_pose_idx] if current_pose_idx < 5 else "Done!"
        cv2.putText(frame, f"Instruction: {current_pose}", (20, frame.shape[0] - 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    
        cv2.putText(frame, hint, (20, frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
        cv2.imshow("Offline Face Recognition", frame)
        cv2.waitKey(1)

        if success and captured < TOTAL_SHOTS:
            time.sleep(SHOT_DELAY)

    print("="*40)
    if captured >= TOTAL_SHOTS:
        print(f"[SUCCESS] Enrolled '{name}' with {captured}/{TOTAL_SHOTS} shots.")
    else:
        print(f"[FAILED]  Enrollment failed. Collected only {captured}/{TOTAL_SHOTS} valid shots (minimum {TOTAL_SHOTS} required).")
    print("="*40 + "\n")


def main():
    detector_path = os.path.join(os.path.dirname(__file__), "models", "face_detection_yunet.onnx")
    embedder_path = os.path.join(os.path.dirname(__file__), "models", "auraface_v1.onnx")
    
    print("Initializing Offline Face Engine...")
    try:
        engine = OfflineFaceEngine(detector_path, embedder_path)
    except FileNotFoundError as e:
        print(f"[ERROR] Model missing: {e}")
        print("Please ensure the .onnx models are placed in the offline_face_app/models/ directory.")
        sys.exit(1)
        
    print("Engine initialized successfully.")
    
    cap = cv2.VideoCapture(0)
    print("Webcam started.")
    print("Press [R] to register a new face")
    print("Press [ESC] to exit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        results = engine.process_frame(frame)
        
        for r in results:
            x1, y1, x2, y2 = r['bbox']
            name = r['name']
            sim = r['similarity']
            distance = r.get('distance', 1.0)
            
            if not r['is_live']:
                color = (0, 0, 255) # Red
                tier = "SPOOF"
            elif distance <= 0.60:
                color = (0, 255, 0) # Green
                tier = "VERIFIED"
            elif 0.60 < distance <= 0.70:
                color = (0, 255, 255) # Yellow
                tier = "POSSIBLE MATCH"
            else:
                color = (0, 0, 255) # Red
                tier = "UNKNOWN"
                name = "Unknown"
                
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            label = f"{name}"
            if name not in ("Unknown", "Spoof Detected"):
                label += f" | {tier} ({sim*100:.1f}%)"
            else:
                label = tier
                
            cv2.putText(frame, label, (x1, max(20, y1-10)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        cv2.putText(frame, "[R] Enroll | [ESC] Quit", (10, 20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    
        cv2.imshow("Offline Face Recognition", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == 27: # ESC
            break
        elif key in (ord('r'), ord('R')):
            enroll_user(engine, cap)
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
