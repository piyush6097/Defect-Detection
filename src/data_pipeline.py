import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader, random_split
import albumentations as A
from albumentations.pytorch import ToTensorV2

class MVTecDataset(Dataset):
    """
    Custom PyTorch Dataset for MVTec AD.
    Combines train and test folders to allow for a custom 80/20 split.
    """
    def __init__(self, root_dir, categories, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = []
        self.labels = [] # 0 for good, 1 for defective
        
        for category in categories:
            cat_dir = os.path.join(root_dir, category)
            if not os.path.exists(cat_dir):
                continue
                
            # Iterate through both train and test directories provided by MVTec
            for split in ['train', 'test']:
                split_dir = os.path.join(cat_dir, split)
                if not os.path.exists(split_dir):
                    continue
                    
                for class_name in os.listdir(split_dir):
                    class_dir = os.path.join(split_dir, class_name)
                    if not os.path.isdir(class_dir):
                        continue
                        
                    # 'good' folder means no defect (0), anything else is a defect (1)
                    label = 0 if class_name == 'good' else 1
                    
                    for img_name in os.listdir(class_dir):
                        if img_name.endswith(('.png', '.jpg', '.jpeg')):
                            self.image_paths.append(os.path.join(class_dir, img_name))
                            self.labels.append(label)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load image using OpenCV and convert BGR to RGB
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
            
        return image, label

def get_transforms():
    """
    Returns Albumentations transforms for training and validation.
    Normalizes pixel values to [0, 1] as requested.
    """
    train_transform = A.Compose([
        A.Resize(224, 224),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.RandomBrightnessContrast(p=0.2),
        A.GaussNoise(p=0.2),
        A.Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)), # Normalize to [0,1]
        ToTensorV2()
    ])
    
    val_transform = A.Compose([
        A.Resize(224, 224),
        A.Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)),
        ToTensorV2()
    ])
    
    return train_transform, val_transform

def create_dataloaders(data_dir, categories, batch_size=32, train_split=0.8):
    """
    Creates Train and Validation DataLoaders with an 80/20 split.
    """
    train_transform, val_transform = get_transforms()
    
    # Load full dataset without transforms first to split it
    full_dataset = MVTecDataset(data_dir, categories, transform=None)
    
    train_size = int(train_split * len(full_dataset))
    val_size = len(full_dataset) - train_size
    
    # Split dataset
    train_subset, val_subset = random_split(
        full_dataset, 
        [train_size, val_size], 
        generator=torch.Generator().manual_seed(42)
    )
    
    # Wrapper class to apply different transforms to train and val subsets
    class TransformSubset(Dataset):
        def __init__(self, subset, transform):
            self.subset = subset
            self.transform = transform
            
        def __len__(self):
            return len(self.subset)
            
        def __getitem__(self, idx):
            img, label = self.subset[idx]
            if self.transform:
                img = self.transform(image=img)['image']
            return img, label

    train_dataset = TransformSubset(train_subset, train_transform)
    val_dataset = TransformSubset(val_subset, val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    return train_loader, val_loader, train_dataset, val_dataset

def show_sample_grid(dataset):
    """
    Displays a 2x5 grid: 5 Good images (Top) vs 5 Defective images (Bottom).
    """
    good_imgs, bad_imgs = [], []
    
    for i in range(len(dataset)):
        img, label = dataset[i]
        if label == 0 and len(good_imgs) < 5:
            good_imgs.append(img)
        elif label == 1 and len(bad_imgs) < 5:
            bad_imgs.append(img)
            
        if len(good_imgs) == 5 and len(bad_imgs) == 5:
            break
            
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    fig.suptitle("MVTec AD Samples: Good (Top) vs Defective (Bottom)", fontsize=16, fontweight='bold')
    
    for i in range(5):
        # Convert tensor [C, H, W] back to numpy [H, W, C] for plotting
        g_img = good_imgs[i].permute(1, 2, 0).numpy()
        b_img = bad_imgs[i].permute(1, 2, 0).numpy()
        
        axes[0, i].imshow(g_img)
        axes[0, i].set_title("Good (Pass)")
        axes[0, i].axis('off')
        
        axes[1, i].imshow(b_img)
        axes[1, i].set_title("Defective (Fail)")
        axes[1, i].axis('off')
        
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Configuration
    DATA_DIR = "../data/mvtec"
    CATEGORIES = ["metal_nut", "screw", "tile", "carpet", "leather"]
    
    if os.path.exists(DATA_DIR):
        print("Initializing Data Pipeline...")
        train_loader, val_loader, train_dataset, val_dataset = create_dataloaders(DATA_DIR, CATEGORIES)
        
        print(f"[OK] Total Images: {len(train_dataset) + len(val_dataset)}")
        print(f"[OK] Training Set: {len(train_dataset)} images")
        print(f"[OK] Validation Set: {len(val_dataset)} images")
        
        print("Generating sample grid...")
        show_sample_grid(train_dataset)
    else:
        print(f"[WARNING] Data directory '{DATA_DIR}' not found. Please download and extract the MVTec AD dataset.")
