# Automated Visual Inspection System for Manufacturing Defect Detection

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10-ee4c2c)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-yellow)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green)
![ResNet50 Accuracy](https://img.shields.io/badge/ResNet50_Accuracy-99.2%25-green)
![YOLOv8 mAP](https://img.shields.io/badge/YOLOv8_mAP@0.5-0.98-blue)
![AUC-ROC](https://img.shields.io/badge/Autoencoder_AUC--ROC-0.65-orange)

## 🏭 Problem Statement
In modern manufacturing, manual quality control is slow, prone to human error, and expensive. This project provides a complete, production-ready Automated Visual Inspection System using Deep Learning. It detects surface defects (cracks, dents, scratches, holes) in manufactured components (simulating automotive parts like bolts, fasteners, surface panels, and upholstery) in real-time.

## 🏗️ System Architecture
```text
[ Camera / Image Input ] 
       │
       ├──> Model A: ResNet50 (Binary Classification: Pass/Fail)
       ├──> Model B: YOLOv8 (Defect Localization & Bounding Boxes)
       └──> Model C: Autoencoder (Unsupervised Anomaly Heatmaps)
       │
[ Inference Engine ] ---> [ Grad-CAM Explainability ]
       │
[ Streamlit Dashboard ] ---> [ PDF Inspection Reports & Analytics ]
```

## 📊 Model Performance

| Model | Task | Metric | Score |
|-------|------|--------|-------|
| **ResNet50** | Binary Classification | Accuracy | 99.18% |
| **ResNet50** | Binary Classification | F1 Score | 0.9931 |
| **ResNet50** | Binary Classification | Precision | 1.0000 |
| **ResNet50** | Binary Classification | Recall | 0.9863 |
| **YOLOv8n** | Defect Localisation | mAP@0.5 | 0.9798 |
| **YOLOv8n** | Defect Localisation | mAP@0.5:0.95 | 0.8831 |
| **YOLOv8n** | Defect Localisation | Precision | 0.9709 |
| **YOLOv8n** | Defect Localisation | Recall | 0.9603 |
| **Autoencoder** | Anomaly Detection | AUC-ROC | 0.6484 |

Trained on MVTec AD dataset (metal_nut, screw, tile, carpet, leather categories).
Training environment: AMD Ryzen 5 4600H — CPU only (no GPU).

## 💼 Real-World Business Impact
- **Reduced Inspection Time:** Automates visual checks, processing parts in milliseconds.
- **Increased Accuracy:** Eliminates human fatigue, ensuring consistent quality standards.
- **Cost Savings:** Reduces scrap and rework by catching defects early in the assembly line.
- **Traceability:** Generates automated PDF reports and analytics for continuous process improvement.

## 🚀 How to Run

### Local Setup
1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Download the MVTec AD dataset and place it in `data/mvtec/`.
4. Train the models (or use pre-trained weights):
   ```bash
   cd src
   python train_resnet.py       # ResNet50 binary classifier
   python train_yolo.py         # YOLOv8 defect localisation
   python train_autoencoder.py  # Convolutional autoencoder
   ```
5. Run the dashboard:
   ```bash
   cd dashboard
   streamlit run app.py
   ```

### Evaluate Models
```bash
cd src
python evaluate_models.py  # Prints all metrics for all 3 models
```

## 📁 Project Structure
```
defect_detection/
├── src/
│   ├── data_pipeline.py        # MVTecDataset class + DataLoaders (80/20 split)
│   ├── train_resnet.py         # ResNet50 fine-tuned binary classifier
│   ├── train_yolo.py           # YOLOv8n object detection on MVTec defect masks
│   ├── train_autoencoder.py    # Convolutional Autoencoder for anomaly heatmaps
│   ├── evaluate_models.py      # Extracts real metrics from trained models
│   ├── gradcam.py              # Grad-CAM explainability on ResNet50 layer4
│   └── eda.py                  # Exploratory data analysis
├── dashboard/
│   └── app.py                  # Streamlit app (Inspector, Batch, Performance, Analytics)
├── reports/
│   ├── resnet_training_curves.png
│   ├── gradcam_sample.png
│   └── inspection_report_template.html
├── data/
│   └── mvtec/                  # MVTec AD dataset (not committed)
├── models/                     # Trained model weights
└── requirements.txt
```
