import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt

BASE_DIR    = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_DIR    = os.path.join(BASE_DIR, 'data', 'mvtec')
MODELS_DIR  = os.path.join(BASE_DIR, 'models')
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')

class GoodImagesDataset(Dataset):
    def __init__(self, root_dir, categories):
        self.image_paths = []
        for cat in categories:
            train_good = os.path.join(root_dir, cat, 'train', 'good')
            if os.path.exists(train_good):
                for img in os.listdir(train_good):
                    if img.endswith('.png'):
                        self.image_paths.append(os.path.join(train_good, img))
                        
        self.transform = A.Compose([
            A.Resize(224, 224),
            A.Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)),
            ToTensorV2()
        ])

    def __len__(self): return len(self.image_paths)

    def __getitem__(self, idx):
        img = cv2.imread(self.image_paths[idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return self.transform(image=img)['image']

class Autoencoder(nn.Module):
    def __init__(self):
        super(Autoencoder, self).__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU()
        )
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 3, stride=2, padding=1, output_padding=1), nn.Sigmoid()
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x

def train_autoencoder():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    dataset = GoodImagesDataset(DATA_DIR, ["metal_nut", "screw", "tile", "carpet", "leather"])
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    model = Autoencoder().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    epochs = 15
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for imgs in loader:
            imgs = imgs.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, imgs)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs} - MSE Loss: {running_loss/len(loader):.6f}")
        
    torch.save(model.state_dict(), os.path.join(MODELS_DIR, "autoencoder.pth"))
    print("Autoencoder saved.")

    # --- Evaluation: compute AUC-ROC on test set ---
    from sklearn.metrics import roc_auc_score

    model.eval()
    test_errors = []
    test_labels_eval = []

    # Load test images (good=0, defective=1)
    categories_eval = ["metal_nut", "screw", "tile", "carpet", "leather"]
    for cat in categories_eval:
        test_dir = os.path.join(DATA_DIR, cat, "test")
        if not os.path.exists(test_dir):
            continue
        for class_name in os.listdir(test_dir):
            class_dir = os.path.join(test_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            lbl = 0 if class_name == "good" else 1
            for img_name in os.listdir(class_dir):
                if not img_name.endswith(".png"):
                    continue
                img_path = os.path.join(class_dir, img_name)
                img = cv2.imread(img_path)
                if img is None:
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                transformed = dataset.transform(image=img)["image"].unsqueeze(0).to(device)
                with torch.no_grad():
                    recon = model(transformed)
                error = torch.mean((transformed - recon) ** 2).item()
                test_errors.append(error)
                test_labels_eval.append(lbl)

    if len(set(test_labels_eval)) == 2:
        auc = roc_auc_score(test_labels_eval, test_errors)
        print(f"\nAutoencoder AUC-ROC (anomaly detection): {auc:.4f}")
    else:
        print("Warning: Only one class found in test set. Check folder structure.")

if __name__ == "__main__":
    train_autoencoder()
