# app_final.py
import streamlit as st
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import time
import tempfile
import os
from ultralytics import YOLO

# Set page config
st.set_page_config(
    page_title="YOLOv8 Emotion Detection",
    page_icon="🎭",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #FF4B4B;
        text-align: center;
        margin-bottom: 1rem;
        padding: 10px;
        background: linear-gradient(90deg, #FF4B4B, #FF8E53);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .block-header {
        font-size: 1.5rem;
        color: white;
        background-color: #1E88E5;
        padding: 8px;
        border-radius: 5px;
        text-align: center;
        margin-bottom: 10px;
    }
    .metric-box {
        background-color: #161b22;
        padding: 10px;
        border-radius: 5px;
        border-left: 4px solid #58a6ff;
        margin: 5px 0;
    }
    .stButton>button {
        background: linear-gradient(90deg, #FF4B4B, #FF8E53);
        color: white;
        border: none;
        font-weight: bold;
    }
    .stButton>button:hover {
        background: linear-gradient(90deg, #FF8E53, #FF4B4B);
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">🎭 YOLOv8 Emotion Detection</h1>', unsafe_allow_html=True)
st.markdown("Real-time emotion detection with attention visualization")

# Sidebar
st.sidebar.title("⚙️ Controls")

# Model loading
model_path = st.sidebar.text_input("Model Path", "best.pt")

@st.cache_resource
def load_model(path):
    try:
        model = YOLO(path)
        st.sidebar.success(f"✅ Model loaded ({len(model.names)} classes)")
        return model
    except:
        # Try alternative paths
        try:
            model = YOLO(path)
            st.sidebar.success("✅ Model loaded from alternative path")
            return model
        except Exception as e:
            st.sidebar.error(f"❌ Failed to load model: {e}")
            return None

model = load_model(model_path)

if model is None:
    st.warning("Please load a valid YOLOv8 model (.pt file)")
    st.stop()

# Settings
st.sidebar.markdown("### 🔧 Settings")
confidence = st.sidebar.slider("Confidence", 0.0, 1.0, 0.15, 0.01)
heatmap_opacity = st.sidebar.slider("Heatmap Opacity", 0.0, 1.0, 0.15, 0.1)
colormap = st.sidebar.selectbox("Color Map", ["JET", "HOT", "COOL", "SPRING", "RAINBOW"])

# Video source
st.sidebar.markdown("### 📹 Video Source")
video_option = st.sidebar.radio("Select:", ["Webcam", "Upload"])

uploaded_file = None
if video_option == "Upload":
    uploaded_file = st.sidebar.file_uploader("Choose video", type=['mp4', 'avi', 'mov'])
else:
    st.sidebar.info("Using webcam (device 0)")

# Performance
st.sidebar.markdown("### ⚡ Performance")
frame_skip = st.sidebar.slider("Frame Skip", 1, 10, 2)

# Simple heatmap generator (no complex Grad-CAM hooks)
def generate_attention_heatmap(frame, results, method="detection"):
    """Generate attention heatmap using simple methods"""
    h, w = frame.shape[:2]
    heatmap = np.zeros((h, w), dtype=np.float32)
    
    if results.boxes is not None and len(results.boxes) > 0:
        for box, conf, cls_id in zip(results.boxes.xyxy, results.boxes.conf, results.boxes.cls):
            x1, y1, x2, y2 = box.int().cpu().numpy()
            confidence = float(conf.cpu().numpy())
            
            # Create heat region around detection
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            
            # Size based on bounding box
            width = x2 - x1
            height = y2 - y1
            size = max(width, height) // 2
            
            # Create Gaussian heat
            y_indices, x_indices = np.indices((h, w))
            dist_sq = (x_indices - center_x)**2 + (y_indices - center_y)**2
            gaussian = confidence * np.exp(-dist_sq / (2 * (size/2)**2))
            
            # Add to heatmap
            heatmap = np.maximum(heatmap, gaussian)
    
    # Normalize
    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()
    
    return heatmap

def create_heatmap_overlay(frame, heatmap, opacity=0.5):
    """Overlay heatmap on frame"""
    if heatmap is None:
        return frame
    
    h, w = frame.shape[:2]
    
    # Resize heatmap if needed
    if heatmap.shape != (h, w):
        heatmap = cv2.resize(heatmap, (w, h))
    
    # Apply colormap
    colormap_dict = {
        "JET": cv2.COLORMAP_JET,
        "HOT": cv2.COLORMAP_HOT,
        "COOL": cv2.COLORMAP_COOL,
        "SPRING": cv2.COLORMAP_SPRING,
        "RAINBOW": cv2.COLORMAP_RAINBOW
    }
    
    heatmap_colored = cv2.applyColorMap(
        np.uint8(255 * heatmap),
        colormap_dict.get(colormap, cv2.COLORMAP_JET)
    )
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    # Overlay
    overlay = cv2.addWeighted(frame, 1 - opacity, heatmap_colored, opacity, 0)
    
    return overlay

def draw_detections(frame, results):
    """Draw bounding boxes and labels on frame"""
    if results.boxes is None:
        return frame
    
    frame_with_boxes = frame.copy()
    
    for box, cls_id, conf in zip(results.boxes.xyxy, results.boxes.cls, results.boxes.conf):
        x1, y1, x2, y2 = box.int().cpu().numpy()
        class_name = model.names[int(cls_id)]
        confidence = float(conf.cpu().numpy())
        
        # Color based on emotion
        if 'happy' in class_name.lower():
            color = (0, 255, 0)  # Green
        elif 'sad' in class_name.lower():
            color = (0, 0, 255)  # Red
        elif 'angry' in class_name.lower():
            color = (255, 0, 0)  # Blue
        elif 'neutral' in class_name.lower():
            color = (255, 255, 0)  # Yellow
        else:
            color = (255, 165, 0)  # Orange
        
        # Draw box
        cv2.rectangle(frame_with_boxes, (x1, y1), (x2, y2), color, 2)
        
        # Draw label
        label = f"{class_name}: {confidence:.2f}"
        cv2.putText(frame_with_boxes, label, (x1, y1-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    return frame_with_boxes

# Session state
if 'is_running' not in st.session_state:
    st.session_state.is_running = False
if 'cap' not in st.session_state:
    st.session_state.cap = None

# Control buttons
col1, col2, col3 = st.columns(3)
with col1:
    start_btn = st.button("▶️ Start", use_container_width=True)
with col2:
    pause_btn = st.button("⏸️ Pause", use_container_width=True)
with col3:
    stop_btn = st.button("⏹️ Stop", use_container_width=True)

# Create two columns for side-by-side display
st.markdown("---")
left_col, right_col = st.columns(2)

with left_col:
    st.markdown('<div class="block-header">🎯 Detections</div>', unsafe_allow_html=True)
    detection_placeholder = st.empty()
    detection_stats = st.empty()

with right_col:
    st.markdown('<div class="block-header">🔥 Attention Heatmap</div>', unsafe_allow_html=True)
    heatmap_placeholder = st.empty()
    heatmap_stats = st.empty()

# Start button handler
if start_btn and not st.session_state.is_running:
    st.session_state.is_running = True
    
    if video_option == "Webcam":
        st.session_state.cap = cv2.VideoCapture(0)
    elif uploaded_file is not None:
        # Save uploaded file temporarily
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        tfile.write(uploaded_file.read())
        tfile.close()
        st.session_state.cap = cv2.VideoCapture(tfile.name)
    else:
        st.warning("Please upload a video file or use webcam")
        st.session_state.is_running = False

if pause_btn:
    st.session_state.is_running = False

if stop_btn:
    st.session_state.is_running = False
    if st.session_state.cap is not None:
        st.session_state.cap.release()
        st.session_state.cap = None
    st.rerun()

# Main processing loop
if st.session_state.is_running and st.session_state.cap is not None:
    frame_count = 0
    fps_history = []
    
    # Metrics placeholders
    metric_col1, metric_col2, metric_col3 = st.columns(3)
    
    while st.session_state.is_running:
        start_time = time.time()
        
        # Read frame
        ret, frame = st.session_state.cap.read()
        if not ret:
            st.warning("Video ended")
            st.session_state.is_running = False
            break
        
        # Skip frames
        frame_count += 1
        if frame_count % frame_skip != 0:
            continue
        
        # Convert to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Run inference
        results = model(frame_rgb, conf=confidence, verbose=False)[0]
        
        # Create detection frame
        detection_frame = draw_detections(frame_rgb, results)
        
        # Create heatmap
        heatmap = generate_attention_heatmap(frame_rgb, results)
        heatmap_frame = create_heatmap_overlay(frame_rgb, heatmap, heatmap_opacity)
        
        # Resize for display
        display_h = 400
        h, w = frame.shape[:2]
        display_w = int(display_h * w / h)
        
        detection_display = cv2.resize(detection_frame, (display_w, display_h))
        heatmap_display = cv2.resize(heatmap_frame, (display_w, display_h))
        
        # Display using st.image with use_container_width
        detection_placeholder.image(detection_display, channels="RGB", use_container_width=True)
        heatmap_placeholder.image(heatmap_display, channels="RGB", use_container_width=True)
        
        # Update stats
        num_detections = len(results.boxes) if results.boxes is not None else 0
        
        detection_stats.markdown(f"""
        <div style='background-color: #161b22; padding: 10px; border-radius: 5px;'>
        <b>Detections:</b> {num_detections}<br>
        <b>Confidence:</b> ≥{confidence}<br>
        <b>Frame:</b> {frame_count}
        </div>
        """, unsafe_allow_html=True)
        
        heatmap_stats.markdown(f"""
        <div style='background-color: #161b22; padding: 10px; border-radius: 5px;'>
        <b>Heatmap Settings:</b><br>
        • Opacity: {heatmap_opacity}<br>
        • Colors: {colormap}<br>
        • Method: Detection-based
        </div>
        """, unsafe_allow_html=True)
        
        # Calculate FPS
        processing_time = time.time() - start_time
        fps = 1.0 / processing_time if processing_time > 0 else 0
        fps_history.append(fps)
        if len(fps_history) > 10:
            fps_history.pop(0)
        avg_fps = np.mean(fps_history)
        
        # Update metrics
        with metric_col1:
            st.metric("FPS", f"{avg_fps:.1f}")
        with metric_col2:
            st.metric("Detections", num_detections)
        with metric_col3:
            if results.boxes is not None and len(results.boxes) > 0:
                emotions = [model.names[int(cls)] for cls in results.boxes.cls]
                top_emotion = max(set(emotions), key=emotions.count) if emotions else "None"
                st.metric("Dominant", top_emotion)
            else:
                st.metric("Dominant", "None")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 10px;">
    <p>YOLOv8 Emotion Detection | Real-time attention visualization</p>
</div>
""", unsafe_allow_html=True)