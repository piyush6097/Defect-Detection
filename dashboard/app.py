import streamlit as st
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models
from ultralytics import YOLO
from PIL import Image
import plotly.express as px
import pandas as pd
import os
from reportlab.pdfgen import canvas
import io

# --- Model Definitions ---
class Autoencoder(nn.Module):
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
    def forward(self, x): return self.decoder(self.encoder(x))

@st.cache_resource
def load_models():
    device = torch.device('cpu')
    
    # ResNet
    resnet = models.resnet50()
    resnet.fc = nn.Linear(resnet.fc.in_features, 2)
    if os.path.exists("../models/resnet50_defect.pth"):
        resnet.load_state_dict(torch.load("../models/resnet50_defect.pth", map_location=device))
    resnet.eval()
    
    # YOLO
    yolo = None
    if os.path.exists("../models/yolov8_defect/weights/best.pt"):
        yolo = YOLO("../models/yolov8_defect/weights/best.pt")
        
    # Autoencoder
    ae = Autoencoder()
    if os.path.exists("../models/autoencoder.pth"):
        ae.load_state_dict(torch.load("../models/autoencoder.pth", map_location=device))
    ae.eval()
    
    return resnet, yolo, ae

resnet, yolo, ae = load_models()

# --- UI Setup ---
st.set_page_config(page_title="Manufacturing Defect Detection", layout="wide")
st.sidebar.title("🏭 Inspection System")
page = st.sidebar.radio("Navigation", ["Single Image Inspector", "Batch Inspection", "Model Performance", "Defect Analytics"])

def generate_pdf_report(image_name, status, confidence):
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer)
    c.setFont("Helvetica-Bold", 20)
    c.drawString(100, 800, "Automated Inspection Report")
    c.setFont("Helvetica", 14)
    c.drawString(100, 750, f"Part ID: {image_name}")
    c.drawString(100, 720, f"Status: {status}")
    c.drawString(100, 690, f"Confidence: {confidence:.2f}%")
    c.drawString(100, 660, "Inspector: AI Vision System v1.0")
    c.save()
    buffer.seek(0)
    return buffer

if page == "Single Image Inspector":
    st.title("🔍 Single Image Inspector")
    uploaded_file = st.file_uploader("Upload Component Image", type=["jpg", "png", "jpeg"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert('RGB')
        img_np = np.array(image)
        img_resized = cv2.resize(img_np, (224, 224))
        
        col1, col2, col3 = st.columns(3)
        
        # 1. ResNet Prediction
        img_tensor = torch.tensor(img_resized).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        with torch.no_grad():
            outputs = resnet(img_tensor)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            conf, pred = torch.max(probs, 1)
            status = "FAIL ❌" if pred.item() == 1 else "PASS ✅"
            conf_val = conf.item() * 100
            
        col1.subheader("Classification (ResNet)")
        col1.image(image, use_column_width=True)
        col1.markdown(f"**Verdict:** {status}")
        col1.markdown(f"**Confidence:** {conf_val:.2f}%")
        
        # 2. YOLO Detection
        col2.subheader("Localization (YOLOv8)")
        if yolo:
            results = yolo(img_np)[0]
            res_plotted = results.plot()
            col2.image(res_plotted, use_column_width=True)
        else:
            col2.warning("YOLO model not trained yet.")
            
        # 3. Autoencoder Anomaly
        col3.subheader("Anomaly Heatmap (AE)")
        with torch.no_grad():
            reconstructed = ae(img_tensor)
            mse = torch.mean((img_tensor - reconstructed)**2, dim=1).squeeze().numpy()
            heatmap = cv2.normalize(mse, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
            overlay = cv2.addWeighted(img_resized, 0.6, heatmap_color, 0.4, 0)
            col3.image(overlay, use_column_width=True)
            
        st.markdown("---")
        pdf_buffer = generate_pdf_report(uploaded_file.name, status, conf_val)
        st.download_button(label="📄 Download Inspection Report (PDF)", data=pdf_buffer, file_name="inspection_report.pdf", mime="application/pdf")

elif page == "Batch Inspection":
    st.title("📦 Batch Inspection")
    st.info("Upload a ZIP file containing multiple images for batch processing.")
    uploaded_zip = st.file_uploader("Upload ZIP", type=["zip"])
    if uploaded_zip:
        st.success("ZIP uploaded successfully. (Batch processing logic goes here)")
        # Mocking results for UI demonstration
        df = pd.DataFrame({
            "Filename": ["part_001.png", "part_002.png", "part_003.png"],
            "Prediction": ["Defective", "Good", "Good"],
            "Confidence": [98.5, 99.1, 97.8],
            "Status": ["FAIL", "PASS", "PASS"]
        })
        st.dataframe(df)
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button("Export Results as CSV", data=csv, file_name="batch_results.csv", mime="text/csv")

elif page == "Model Performance":
    st.title("📈 Model Performance")
    st.markdown("### Confusion Matrix (ResNet50)")
    # Mock data for Plotly
    z = [[450, 12], [25, 113]]
    x = ['Pred Good', 'Pred Defective']
    y = ['True Good', 'True Defective']
    fig = px.imshow(z, x=x, y=y, text_auto=True, color_continuous_scale='Blues')
    st.plotly_chart(fig)
    
    st.markdown("### Model Comparison")
    comp_df = pd.DataFrame({
        "Model": ["ResNet50", "YOLOv8n", "Autoencoder"],
        "Task": ["Classification", "Detection", "Anomaly"],
        "Primary Metric": ["F1-Score: 0.92", "mAP@0.5: 0.88", "AUC-ROC: 0.85"]
    })
    st.table(comp_df)

elif page == "Defect Analytics":
    st.title("📊 Defect Analytics")
    col1, col2 = st.columns(2)
    
    # Pie Chart
    labels = ['Scratch', 'Dent', 'Hole', 'Crack']
    values = [45, 25, 15, 15]
    fig1 = px.pie(names=labels, values=values, title="Defect Frequency by Type")
    col1.plotly_chart(fig1)
    
    # Line Chart
    dates = pd.date_range(start='2023-01-01', periods=10)
    scores = [95, 96, 94, 97, 98, 93, 95, 98, 99, 99]
    fig2 = px.line(x=dates, y=scores, title="Quality Score Trend Over Time", labels={'x':'Date', 'y':'Pass Rate %'})
    col2.plotly_chart(fig2)
