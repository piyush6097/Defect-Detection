import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import cv2
import numpy as np
from torchvision import models
import torch.nn as nn
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import matplotlib.pyplot as plt

BASE_DIR    = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_DIR    = os.path.join(BASE_DIR, 'data', 'mvtec')
MODELS_DIR  = os.path.join(BASE_DIR, 'models')
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')

def get_resnet_model(model_path):
    model = models.resnet50()
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    return model

def generate_gradcam(image_path, model):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (224, 224))
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    rgb_img_float = np.float32(rgb_img) / 255
    
    input_tensor = torch.tensor(rgb_img_float).permute(2, 0, 1).unsqueeze(0)
    
    target_layers = [model.layer4[-1]]
    cam = GradCAM(model=model, target_layers=target_layers)
    
    # Target class 1 (Defective)
    targets = [ClassifierOutputTarget(1)]
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0, :]
    
    visualization = show_cam_on_image(rgb_img_float, grayscale_cam, use_rgb=True)
    return rgb_img, visualization

if __name__ == "__main__":
    # Example usage
    model = get_resnet_model("../models/resnet50_defect.pth")
    # Provide a sample defective image path here to test
    # orig, cam_img = generate_gradcam("../data/mvtec/metal_nut/test/scratch/000.png", model)
    # plt.imshow(cam_img); plt.show()
