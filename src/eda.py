import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

BASE_DIR    = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_DIR    = os.path.join(BASE_DIR, 'data', 'mvtec')
MODELS_DIR  = os.path.join(BASE_DIR, 'models')
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')

CATEGORIES = ["metal_nut", "screw", "tile", "carpet", "leather"]

def run_eda():
    print("Starting Exploratory Data Analysis...")
    os.makedirs(REPORTS_DIR, exist_ok=True)
    defect_counts = Counter()
    class_counts = {'Good': 0, 'Defective': 0}
    image_sizes = []
    sample_images = {}

    for category in CATEGORIES:
        cat_dir = os.path.join(DATA_DIR, category)
        if not os.path.exists(cat_dir): continue
        
        for split in ['train', 'test']:
            split_dir = os.path.join(cat_dir, split)
            if not os.path.exists(split_dir): continue
            
            for class_name in os.listdir(split_dir):
                class_dir = os.path.join(split_dir, class_name)
                if not os.path.isdir(class_dir): continue
                
                is_good = (class_name == 'good')
                class_counts['Good' if is_good else 'Defective'] += len(os.listdir(class_dir))
                
                if not is_good:
                    defect_counts[f"{category}_{class_name}"] += len(os.listdir(class_dir))
                
                for img_name in os.listdir(class_dir):
                    if img_name.endswith(('.png', '.jpg')):
                        img_path = os.path.join(class_dir, img_name)
                        img = cv2.imread(img_path)
                        if img is not None:
                            image_sizes.append(img.shape[:2])
                            if class_name not in sample_images:
                                sample_images[class_name] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 1. Bar Chart: Defect Type Distribution
    plt.figure(figsize=(12, 6))
    plt.bar(defect_counts.keys(), defect_counts.values(), color='salmon')
    plt.xticks(rotation=45, ha='right')
    plt.title("Defect Type Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "defect_distribution.png"))
    
    # 2. Class Imbalance (Good vs Defective)
    plt.figure(figsize=(6, 6))
    plt.pie(class_counts.values(), labels=class_counts.keys(), autopct='%1.1f%%', colors=['lightgreen', 'lightcoral'])
    plt.title("Class Imbalance: Good vs Defective")
    plt.savefig(os.path.join(REPORTS_DIR, "class_imbalance.png"))

    # 3. Sample Images
    fig, axes = plt.subplots(2, len(sample_images)//2 + 1, figsize=(15, 6))
    axes = axes.flatten()
    for idx, (label, img) in enumerate(sample_images.items()):
        axes[idx].imshow(img)
        axes[idx].set_title(label)
        axes[idx].axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "sample_defects.png"))
    print("EDA complete. Plots saved to reports/ folder.")

if __name__ == "__main__":
    run_eda()
