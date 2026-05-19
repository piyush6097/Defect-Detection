import os
import cv2
import yaml
import shutil
from ultralytics import YOLO

BASE_DIR    = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_DIR    = os.path.join(BASE_DIR, 'data', 'mvtec')
MODELS_DIR  = os.path.join(BASE_DIR, 'models')
YOLO_DIR    = os.path.join(BASE_DIR, 'data', 'yolo_format')

def convert_mvtec_to_yolo(data_dir, output_dir):
    """Converts MVTec ground truth masks to YOLO bounding box format."""
    print("Converting MVTec masks to YOLO format...")
    os.makedirs(os.path.join(output_dir, 'images', 'train'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels', 'train'), exist_ok=True)
    
    categories = ["metal_nut", "screw", "tile", "carpet", "leather"]
    
    for category in categories:
        test_dir = os.path.join(data_dir, category, 'test')
        gt_dir = os.path.join(data_dir, category, 'ground_truth')
        
        if not os.path.exists(test_dir) or not os.path.exists(gt_dir): continue
        
        for defect_type in os.listdir(test_dir):
            if defect_type == 'good': continue
            
            img_folder = os.path.join(test_dir, defect_type)
            mask_folder = os.path.join(gt_dir, defect_type)
            
            for img_name in os.listdir(img_folder):
                if not img_name.endswith('.png'): continue
                
                img_path = os.path.join(img_folder, img_name)
                mask_name = img_name.replace('.png', '_mask.png')
                mask_path = os.path.join(mask_folder, mask_name)
                
                if not os.path.exists(mask_path): continue
                
                # Read mask and find contours
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                h, w = mask.shape[:2]
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                yolo_labels = []
                for cnt in contours:
                    x, y, bw, bh = cv2.boundingRect(cnt)
                    # Convert to YOLO format: class x_center y_center width height (normalized)
                    x_center = (x + bw / 2.0) / w
                    y_center = (y + bh / 2.0) / h
                    norm_w = bw / w
                    norm_h = bh / h
                    yolo_labels.append(f"0 {x_center} {y_center} {norm_w} {norm_h}")
                
                if yolo_labels:
                    new_img_name = f"{category}_{defect_type}_{img_name}"
                    shutil.copy(img_path, os.path.join(output_dir, 'images/train', new_img_name))
                    with open(os.path.join(output_dir, 'labels/train', new_img_name.replace('.png', '.txt')), 'w') as f:
                        f.write('\n'.join(yolo_labels))

    # Create dataset.yaml
    yaml_content = {
        'path': os.path.abspath(output_dir),
        'train': 'images/train',
        'val': 'images/train', # Using train as val for simplicity in this demo
        'names': {0: 'defect'}
    }
    with open(os.path.join(output_dir, 'dataset.yaml'), 'w') as f:
        yaml.dump(yaml_content, f)

def train_yolo():
    yolo_dir = "../data/yolo_format"
    convert_mvtec_to_yolo("../data/mvtec", yolo_dir)
    
    print("Training YOLOv8n...")
    model = YOLO('yolov8n.pt')
    results = model.train(
        data=os.path.join(yolo_dir, 'dataset.yaml'),
        epochs=20,
        imgsz=224,
        batch=16,
        project='../models',
        name='yolov8_defect'
    )
    print("YOLOv8 training complete. Model saved to models/yolov8_defect/weights/best.pt")

if __name__ == "__main__":
    train_yolo()
