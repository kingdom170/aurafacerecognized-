import cv2
import os
import sys
import time

from offline_face_app.engine import OfflineFaceEngine

def enroll_user(engine: OfflineFaceEngine, cap):
    print("\n" + "="*40)
    print("  ENROLLMENT MODE")
    print("="*40)
    name = input("Enter name for new person: ").strip()
    if not name:
        print("[CANCELLED] No name entered.")
        return

    print("Capturing in 3 seconds. Look at the camera...")
    time.sleep(3)
    
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Failed to read from webcam.")
        return
        
    success, msg = engine.enroll(name, frame)
    if success:
        print(f"[SUCCESS] Enrolled {name} successfully!")
    else:
        print(f"[FAILED] {msg}")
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
        
        # Draw results
        for r in results:
            x1, y1, x2, y2 = r['bbox']
            name = r['name']
            sim = r['similarity']
            
            if not r['is_live']:
                color = (0, 0, 255) # Red for spoof
            elif name == "Unknown":
                color = (0, 255, 255) # Yellow for unknown
            else:
                color = (0, 255, 0) # Green for recognized
                
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            label = f"{name}"
            if name not in ("Unknown", "Spoof Detected"):
                label += f" ({sim*100:.1f}%)"
                
            cv2.putText(frame, label, (x1, max(20, y1-10)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # UI Hints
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
