"""
Evaluate all 3 trained models and extract real metrics.
No retraining needed — loads saved weights and runs inference.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
import numpy as np
import cv2
from torchvision import models
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from data_pipeline import create_dataloaders
import albumentations as A
from albumentations.pytorch import ToTensorV2

BASE_DIR    = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_DIR    = os.path.join(BASE_DIR, 'data', 'mvtec')
MODELS_DIR  = os.path.join(BASE_DIR, 'models')
CATEGORIES  = ["metal_nut", "screw", "tile", "carpet", "leather"]


def evaluate_resnet():
    """Evaluate ResNet50 binary classifier on validation set."""
    print("=" * 60)
    print("EVALUATING ResNet50 Binary Classifier")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = os.path.join(MODELS_DIR, "resnet50_defect.pth")

    if not os.path.exists(model_path):
        print("[ERROR] ResNet50 model not found at", model_path)
        return

    # Load model
    model = models.resnet50()
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    # Create dataloaders (same 80/20 split with seed=42)
    _, val_loader, _, val_dataset = create_dataloaders(DATA_DIR, CATEGORIES)

    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())  # prob of defective class

    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, zero_division=0)
    rec = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)

    # AUC-ROC for ResNet too
    if len(set(all_labels)) == 2:
        auc = roc_auc_score(all_labels, all_probs)
    else:
        auc = None

    print(f"\nResNet50 Results:")
    print(f"  Val Accuracy  : {acc*100:.2f}%")
    print(f"  Val F1 Score  : {f1:.4f}")
    print(f"  Val Precision : {prec:.4f}")
    print(f"  Val Recall    : {rec:.4f}")
    if auc is not None:
        print(f"  Val AUC-ROC   : {auc:.4f}")
    print(f"  Total Val Samples: {len(all_labels)}")
    print(f"  Good: {all_labels.count(0)}, Defective: {all_labels.count(1) if isinstance(all_labels[0], int) else int(np.sum(np.array(all_labels)==1))}")

    return {"accuracy": acc, "f1": f1, "precision": prec, "recall": rec}


def evaluate_yolo():
    """Evaluate YOLOv8 on the YOLO-format validation set."""
    print("\n" + "=" * 60)
    print("EVALUATING YOLOv8n Defect Localisation")
    print("=" * 60)

    best_pt = os.path.join(MODELS_DIR, "yolov8_defect", "weights", "best.pt")
    yaml_path = os.path.join(BASE_DIR, "data", "yolo_format", "dataset.yaml")

    if not os.path.exists(best_pt):
        print("[ERROR] YOLOv8 model not found at", best_pt)
        return

    if not os.path.exists(yaml_path):
        print("[WARNING] dataset.yaml not found. Running YOLO conversion first...")
        from train_yolo import convert_mvtec_to_yolo
        convert_mvtec_to_yolo(DATA_DIR, os.path.join(BASE_DIR, "data", "yolo_format"))

    from ultralytics import YOLO
    model = YOLO(best_pt)

    # Run validation
    results = model.val(data=yaml_path, imgsz=224, batch=16, verbose=True)

    # Extract metrics
    map50 = results.box.map50
    map50_95 = results.box.map
    precision = results.box.mp
    recall = results.box.mr

    print(f"\nYOLOv8 Results (on val set):")
    print(f"  mAP@0.5      : {map50:.4f}")
    print(f"  mAP@0.5:0.95 : {map50_95:.4f}")
    print(f"  Precision     : {precision:.4f}")
    print(f"  Recall        : {recall:.4f}")

    return {"map50": map50, "map50_95": map50_95, "precision": precision, "recall": recall}


class Autoencoder(nn.Module):
    """Same architecture as in train_autoencoder.py"""
    def __init__(self):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 3, stride=2, padding=1, output_padding=1), nn.Sigmoid()
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def evaluate_autoencoder():
    """Evaluate Autoencoder AUC-ROC on test set (good vs defective)."""
    print("\n" + "=" * 60)
    print("EVALUATING Convolutional Autoencoder (Anomaly Detection)")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = os.path.join(MODELS_DIR, "autoencoder.pth")

    if not os.path.exists(model_path):
        print("[ERROR] Autoencoder model not found at", model_path)
        return

    model = Autoencoder()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    transform = A.Compose([
        A.Resize(224, 224),
        A.Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)),
        ToTensorV2()
    ])

    test_errors = []
    test_labels = []

    # Iterate through all test folders across all categories
    for cat in CATEGORIES:
        test_dir = os.path.join(DATA_DIR, cat, "test")
        if not os.path.exists(test_dir):
            continue

        for class_name in os.listdir(test_dir):
            class_dir = os.path.join(test_dir, class_name)
            if not os.path.isdir(class_dir):
                continue

            label = 0 if class_name == "good" else 1

            for img_name in os.listdir(class_dir):
                if not img_name.endswith((".png", ".jpg", ".jpeg")):
                    continue
                img_path = os.path.join(class_dir, img_name)
                img = cv2.imread(img_path)
                if img is None:
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                transformed = transform(image=img)["image"].unsqueeze(0).to(device)

                with torch.no_grad():
                    recon = model(transformed)
                error = torch.mean((transformed - recon) ** 2).item()
                test_errors.append(error)
                test_labels.append(label)

    print(f"  Total test samples: {len(test_labels)}")
    print(f"  Good: {test_labels.count(0)}, Defective: {test_labels.count(1)}")

    if len(set(test_labels)) == 2:
        auc = roc_auc_score(test_labels, test_errors)
        print(f"\nAutoencoder Results:")
        print(f"  AUC-ROC (anomaly detection): {auc:.4f}")

        # Also compute a threshold-based accuracy (using median error as threshold)
        errors_arr = np.array(test_errors)
        labels_arr = np.array(test_labels)
        
        # Find optimal threshold
        from sklearn.metrics import precision_recall_curve
        precisions, recalls, thresholds = precision_recall_curve(labels_arr, errors_arr)
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
        best_idx = np.argmax(f1_scores)
        best_threshold = thresholds[min(best_idx, len(thresholds)-1)]
        preds = (errors_arr > best_threshold).astype(int)
        ae_acc = accuracy_score(labels_arr, preds)
        ae_f1 = f1_score(labels_arr, preds)
        print(f"  Best threshold     : {best_threshold:.6f}")
        print(f"  Accuracy @threshold: {ae_acc*100:.2f}%")
        print(f"  F1 @threshold      : {ae_f1:.4f}")

        return {"auc_roc": auc}
    else:
        print("[WARNING] Only one class found in test set. Check folder structure.")
        return None


if __name__ == "__main__":
    print("=" * 60)
    print("  DEFECT DETECTION - FULL MODEL EVALUATION")
    print("  Device: " + ("CUDA" if torch.cuda.is_available() else "CPU"))
    print("=" * 60)

    resnet_metrics = evaluate_resnet()
    yolo_metrics = evaluate_yolo()
    ae_metrics = evaluate_autoencoder()

    # Final summary
    print("\n" + "=" * 60)
    print("  METRICS SUMMARY")
    print("=" * 60)

    if resnet_metrics:
        print(f"\n  ResNet50 Binary Classifier:")
        print(f"    Val Accuracy  : {resnet_metrics['accuracy']*100:.2f}%")
        print(f"    Val F1 Score  : {resnet_metrics['f1']:.4f}")
        print(f"    Val Precision : {resnet_metrics['precision']:.4f}")
        print(f"    Val Recall    : {resnet_metrics['recall']:.4f}")

    if yolo_metrics:
        print(f"\n  YOLOv8n Object Detection:")
        print(f"    mAP@0.5      : {yolo_metrics['map50']:.4f}")
        print(f"    mAP@0.5:0.95 : {yolo_metrics['map50_95']:.4f}")
        print(f"    Precision     : {yolo_metrics['precision']:.4f}")
        print(f"    Recall        : {yolo_metrics['recall']:.4f}")

    if ae_metrics:
        print(f"\n  Convolutional Autoencoder:")
        print(f"    AUC-ROC       : {ae_metrics['auc_roc']:.4f}")

    print("\n" + "=" * 60)
