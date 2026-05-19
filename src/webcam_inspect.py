import os
import time
import cv2
from ultralytics import YOLO

BASE_DIR    = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_DIR    = os.path.join(BASE_DIR, 'data', 'mvtec')
MODELS_DIR  = os.path.join(BASE_DIR, 'models')
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')

def run_webcam():
    print("Loading YOLOv8 model...")
    model_path = os.path.join(MODELS_DIR, "yolov8_defect", "weights", "best.pt")
    if not os.path.exists(model_path):
        print("YOLO model not found. Please run train_yolo.py first.")
        return
        
    model = YOLO(model_path)
    cap = cv2.VideoCapture(0)
    
    os.makedirs(REPORTS_DIR, exist_ok=True)
    snapshots_dir = os.path.join(REPORTS_DIR, "snapshots")
    os.makedirs(snapshots_dir, exist_ok=True)
    
    prev_time = 0
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        # Inference
        results = model(frame, verbose=False)[0]
        
        status = "PASS"
        color = (0, 255, 0)
        
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            if conf > 0.5:
                status = "FAIL"
                color = (0, 0, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"Defect {conf:.2f}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time
        
        # Overlays
        cv2.putText(frame, f"FPS: {int(fps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.rectangle(frame, (10, 50), (150, 100), color, -1)
        cv2.putText(frame, status, (30, 85), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)
        
        cv2.imshow("Automated Visual Inspection", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            snap_path = os.path.join(snapshots_dir, f"defect_{int(time.time())}.jpg")
            cv2.imwrite(snap_path, frame)
            print(f"Snapshot saved: {snap_path}")
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_webcam()
