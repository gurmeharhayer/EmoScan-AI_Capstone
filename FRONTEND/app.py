

import os
import json
import joblib
import numpy as np
import pandas as pd
import nltk
import re
import librosa
import tensorflow as tf
from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify, send_from_directory, Response
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import sqlite3
from datetime import datetime
import base64
import matplotlib.pyplot as plt
from io import BytesIO
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import warnings
warnings.filterwarnings('ignore')

# Video Analysis Imports
import cv2
import torch
from ultralytics import YOLO
import tempfile
import threading
import time

# Initialize Flask app
app = Flask(__name__)
app.secret_key = 'your-secret-key-here-change-in-production'
app.config['DATABASE'] = 'users.db'
app.config['UPLOAD_FOLDER'] = 'static/uploads/audio'
app.config['VIDEO_UPLOAD_FOLDER'] = 'static/uploads/video'
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size

# Create upload directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['VIDEO_UPLOAD_FOLDER'], exist_ok=True)

# Initialize Login Manager
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# User class for Flask-Login
class User(UserMixin):
    def __init__(self, id, username, email):
        self.id = id
        self.username = username
        self.email = email

# Database initialization
def init_db():
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    c.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            modality TEXT,
            input_data TEXT,
            prediction TEXT,
            confidence REAL,
            explanation TEXT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            language TEXT DEFAULT 'english',
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')
    c.execute('''
        CREATE TABLE IF NOT EXISTS video_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            session_id TEXT,
            video_path TEXT,
            mode TEXT,
            settings TEXT,
            start_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            end_time TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')
    conn.commit()
    conn.close()

# ====================== VIDEO ANALYSIS FUNCTIONS ======================
class VideoAnalysisSystem:
    def __init__(self):
        self.model = None
        self.cap = None
        self.is_running = False
        self.current_mode = "webcam"
        self.settings = {
            'confidence': 0.15,
            'heatmap_opacity': 0.15,
            'colormap': 'JET',
            'frame_skip': 2,
            'show_detections': True,
            'show_heatmap': True
        }
        self.stats = {
            'fps': 0,
            'detections': 0,
            'dominant_emotion': 'None'
        }
        # One thread owns the camera and runs the model; both streams read its output
        self._control_lock = threading.Lock()
        self._frame_ready = threading.Condition()
        self._thread = None
        self._stop_event = None
        self._jpegs = {'detections': None, 'heatmap': None}
        self._seq = 0
        self._viewers = 0
        self._last_viewed = 0.0

    def load_model(self, model_path="Models/Video/best.pt"):
        """Load YOLOv8 model"""
        try:
            self.model = YOLO(model_path)
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def generate_attention_heatmap(self, frame, results):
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
    
    def create_heatmap_overlay(self, frame, heatmap, opacity=0.5):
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
            colormap_dict.get(self.settings['colormap'], cv2.COLORMAP_JET)
        )
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        # Overlay
        overlay = cv2.addWeighted(frame, 1 - opacity, heatmap_colored, opacity, 0)
        
        return overlay
    
    def draw_detections(self, frame, results):
        """Draw bounding boxes and labels on frame"""
        if results.boxes is None:
            return frame
        
        frame_with_boxes = frame.copy()
        
        for box, cls_id, conf in zip(results.boxes.xyxy, results.boxes.cls, results.boxes.conf):
            x1, y1, x2, y2 = box.int().cpu().numpy()
            class_name = self.model.names[int(cls_id)]
            confidence = float(conf.cpu().numpy())
            
            if confidence < self.settings['confidence']:
                continue
            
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
    
    def process_frame(self, frame):
        """Process single frame for analysis"""
        if self.model is None:
            return frame, frame, 0, 'None'
        
        # Ultralytics expects numpy frames in OpenCV's BGR order
        results = self.model(frame, conf=self.settings['confidence'], verbose=False)[0]

        # Drawing and heatmap overlay work on an RGB copy
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Create detection frame
        detection_frame = self.draw_detections(frame_rgb, results)
        
        # Create heatmap
        heatmap = self.generate_attention_heatmap(frame_rgb, results)
        heatmap_frame = self.create_heatmap_overlay(frame_rgb, heatmap, self.settings['heatmap_opacity'])
        
        # Update stats
        num_detections = len(results.boxes) if results.boxes is not None else 0
        dominant_emotion = 'None'
        
        if results.boxes is not None and len(results.boxes) > 0:
            emotions = [self.model.names[int(cls)] for cls in results.boxes.cls]
            if emotions:
                dominant_emotion = max(set(emotions), key=emotions.count)
        
        return detection_frame, heatmap_frame, num_detections, dominant_emotion
    
    def start_webcam(self, device_id=0):
        """Start webcam capture"""
        try:
            return self._start(device_id, "webcam")
        except Exception as e:
            print(f"Error starting webcam: {e}")
            return False

    def start_video_file(self, video_path):
        """Start video file capture"""
        try:
            return self._start(video_path, "file")
        except Exception as e:
            print(f"Error starting video file: {e}")
            return False

    def stop(self):
        """Stop video capture"""
        with self._control_lock:
            self._stop_locked()

    def _stop_locked(self):
        if self._stop_event is not None:
            self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
            self._thread = None
        self.is_running = False
        with self._frame_ready:
            self._frame_ready.notify_all()

    def _start(self, source, mode):
        with self._control_lock:
            self._stop_locked()
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                cap.release()
                return False
            self.current_mode = mode
            self._jpegs = {'detections': None, 'heatmap': None}
            self.stats = {'fps': 0, 'detections': 0, 'dominant_emotion': 'None'}
            self._last_viewed = time.time()
            self._stop_event = threading.Event()
            self.is_running = True
            self._thread = threading.Thread(
                target=self._capture_loop, args=(cap, mode, self._stop_event), daemon=True)
            self._thread.start()
            return True

    def _capture_loop(self, cap, mode, stop_event):
        """Read frames, run the model once per frame, publish both JPEGs"""
        source_fps = cap.get(cv2.CAP_PROP_FPS) if mode == "file" else 0
        interval = 1.0 / source_fps if source_fps > 0 else 0
        frame_count = 0
        try:
            while not stop_event.is_set():
                started = time.time()
                # Release the camera if no page has been watching for a while
                if self._viewers == 0 and started - self._last_viewed > 15:
                    break
                ret, frame = cap.read()
                if not ret:
                    break
                frame_count += 1
                if frame_count % self.settings['frame_skip'] == 0:
                    detection, heatmap, count, emotion = self.process_frame(frame)
                    jpegs = {}
                    for kind, image in (('detections', detection), ('heatmap', heatmap)):
                        ok, buffer = cv2.imencode('.jpg', cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                                                  [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                        if ok:
                            jpegs[kind] = buffer.tobytes()
                    with self._frame_ready:
                        if stop_event.is_set() or len(jpegs) != 2:
                            continue
                        self._jpegs = jpegs
                        self._seq += 1
                        self.stats['detections'] = count
                        self.stats['dominant_emotion'] = emotion
                        self._frame_ready.notify_all()
                # Play uploaded files no faster than their own frame rate
                stop_event.wait(max(0.0, interval - (time.time() - started)))
        except Exception as e:
            print(f"Video processing error: {e}")
        finally:
            cap.release()
            if self._stop_event is stop_event:
                self.is_running = False
            with self._frame_ready:
                self._frame_ready.notify_all()

    def stream(self, kind):
        """MJPEG generator for 'detections' or 'heatmap'"""
        last_seq = None
        with self._frame_ready:
            self._viewers += 1
        try:
            while True:
                with self._frame_ready:
                    self._frame_ready.wait_for(
                        lambda: self._seq != last_seq or not self.is_running, timeout=1)
                    seq, jpeg, running = self._seq, self._jpegs[kind], self.is_running
                if jpeg is not None and seq != last_seq:
                    last_seq = seq
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + jpeg + b'\r\n')
                elif not running:
                    break
                elif jpeg is None:
                    time.sleep(0.05)
        finally:
            with self._frame_ready:
                self._viewers -= 1
                self._last_viewed = time.time()

# Global video analysis system
video_system = VideoAnalysisSystem()

# Load video model
def load_video_model():
    """Load video analysis model"""
    try:
        model_path = "Models/Video/best.pt"
        if not video_system.load_model(model_path):
            # Try alternative path
            model_path = r"Models\Video\best.pt"
            if not video_system.load_model(model_path):
                print("✗ Video model not found")
                return False
        print("✓ Video model loaded successfully")
        return True
    except Exception as e:
        print(f"✗ Error loading video model: {e}")
        return False

# ====================== COMMON AUDIO FUNCTIONS ======================
def add_noise(data, random=True, rate=0.035, threshold=0.075):
    if random:
        rate = np.random.random() * threshold
    noise = rate * np.random.uniform() * np.amax(data)
    augmented_data = data + noise * np.random.normal(size=data.shape[0])
    return augmented_data

def pitching(data, sr, pitch_factor=0.7, random=True):
    if random:
        pitch_factor = np.random.random() * pitch_factor
    return librosa.effects.pitch_shift(y=data, sr=sr, n_steps=pitch_factor)

def zcr(data, frame_length=2048, hop_length=512):
    zcr_feat = librosa.feature.zero_crossing_rate(data, frame_length=frame_length, hop_length=hop_length)
    return np.squeeze(zcr_feat)

def rmse(data, frame_length=2048, hop_length=512):
    rmse_feat = librosa.feature.rms(y=data, frame_length=frame_length, hop_length=hop_length)
    return np.squeeze(rmse_feat)

def mfcc(data, sr, frame_length=2048, hop_length=512, flatten=True):
    mfcc_feat = librosa.feature.mfcc(y=data, sr=sr, n_mfcc=20)
    return np.ravel(mfcc_feat.T) if flatten else np.squeeze(mfcc_feat.T)

def extract_features_cnn_conformer(data, sr, frame_length=2048, hop_length=512):
    """Extract features for CNN+Conformer model (used for Hindi and Telugu)"""
    result = np.array([])
    
    zcr_feat = zcr(data, frame_length, hop_length)
    rmse_feat = rmse(data, frame_length, hop_length)
    mfcc_feat = mfcc(data, sr, frame_length, hop_length, flatten=True)
    
    result = np.hstack((result, zcr_feat, rmse_feat, mfcc_feat))
    
    return result

# ====================== ENGLISH AUDIO MODEL ======================
def extract_features_english(audio_path):
    """Extract 193 features: MFCC(40) + Chroma(12) + Mel(128) + Contrast(7) + Tonnetz(6)"""
    try:
        y, sr = librosa.load(audio_path, sr=None)
        target_samples = int(sr * 4.0)
        if len(y) < target_samples:
            y = np.pad(y, (0, target_samples - len(y)), 'constant')
        else:
            y = y[:target_samples]

        stft = np.abs(librosa.stft(y))
        mfccs = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
        chroma = np.mean(librosa.feature.chroma_stft(S=stft, sr=sr).T, axis=0)
        mel = np.mean(librosa.feature.melspectrogram(y=y, sr=sr).T, axis=0)
        contrast = np.mean(librosa.feature.spectral_contrast(S=stft, sr=sr).T, axis=0)
        tonnetz = np.mean(librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr).T, axis=0)

        features = np.hstack([mfccs, chroma, mel, contrast, tonnetz])
        return features.reshape(1, -1)

    except Exception as e:
        print(f"English feature extraction error: {e}")
        return np.zeros((1, 193))

def predict_english_audio_emotion(audio_path, model_data):
    """Predict emotion using English model"""
    try:
        features = extract_features_english(audio_path)
        model = model_data['model']

        # Adapt to model input shape
        if model.input_shape[1:] == (193,):
            features_input = features
        elif model.input_shape[1:] == (1, 193, 1):
            features_input = features.reshape(1, 1, 193, 1)
        else:
            features_input = features.reshape(1, 193)

        prediction = model.predict(features_input, verbose=0)[0]
        probabilities = [float(p) for p in prediction]
        predicted_idx = int(np.argmax(probabilities))
        predicted_emotion = model_data['emotion_names'][predicted_idx]
        confidence = float(probabilities[predicted_idx])

        emotion_probs = {emo: prob for emo, prob in zip(model_data['emotion_names'], probabilities)}

        explanation = {
            'predicted_emotion': predicted_emotion,
            'confidence': confidence,
            'probabilities': emotion_probs,
            'all_emotions': [{'emotion': emo, 'probability': prob} for emo, prob in zip(model_data['emotion_names'], probabilities)],
            'top_alternative_emotions': [],
            'emotion_description': model_data['description'].get(predicted_emotion, ''),
            'language': 'english'
        }

        # Top 3 alternatives
        sorted_idx = np.argsort(probabilities)[::-1]
        for i in range(1, min(4, len(probabilities))):
            idx = sorted_idx[i]
            explanation['top_alternative_emotions'].append({
                'emotion': model_data['emotion_names'][idx],
                'probability': float(probabilities[idx])
            })

        return predicted_emotion, explanation

    except Exception as e:
        print(f"English audio prediction error: {e}")
        fallback = 'neutral'
        return fallback, {
            'predicted_emotion': fallback,
            'confidence': 0.5,
            'probabilities': {emo: 0.125 for emo in model_data['emotion_names']},
            'emotion_description': model_data['description'].get(fallback, ''),
            'language': 'english',
            'error': str(e)
        }

# ====================== HINDI AUDIO MODEL ======================
def predict_hindi_audio_emotion(audio_path, model_data, duration=2.5, offset=0.6):
    """Predict emotion using Hindi model"""
    try:
        data, sr = librosa.load(audio_path, offset=offset, duration=None)
        
        # Enforce exact duration
        target_samples = int(duration * sr)
        if len(data) > target_samples:
            data = data[:target_samples]
        else:
            data = np.pad(data, (0, max(0, target_samples - len(data))), mode='constant')
        
        # Extract features with augmentation
        f1 = extract_features_cnn_conformer(data, sr)
        f2 = extract_features_cnn_conformer(add_noise(data, random=True), sr)
        f3 = extract_features_cnn_conformer(pitching(data, sr, random=True), sr)
        pitched = pitching(data, sr, random=True)
        f4 = extract_features_cnn_conformer(add_noise(pitched, random=True), sr)
        
        feature_vector = np.mean([f1, f2, f3, f4], axis=0)
        
        print(f"Hindi feature vector length: {feature_vector.shape[0]}")
        
        feature_vector = feature_vector.reshape(1, -1)
        feature_vector = model_data['scaler'].transform(feature_vector)
        feature_vector = np.expand_dims(feature_vector, axis=2)
        
        prediction = model_data['model'].predict(feature_vector, verbose=0)[0]
        predicted_idx = np.argmax(prediction, axis=0)
        predicted_emotion = model_data['label_encoder'].classes_[predicted_idx]
        confidence = float(prediction[predicted_idx])
        
        emotion_probs = {emo: float(prob) for emo, prob in zip(model_data['label_encoder'].classes_, prediction)}
        
        explanation = {
            'predicted_emotion': predicted_emotion,
            'confidence': confidence,
            'probabilities': emotion_probs,
            'all_emotions': [{'emotion': emo, 'probability': float(prob)} for emo, prob in zip(model_data['label_encoder'].classes_, prediction)],
            'top_alternative_emotions': [],
            'emotion_description': model_data['description'].get(predicted_emotion, ''),
            'language': 'hindi'
        }
        
        # Top 3 alternatives
        sorted_idx = np.argsort(prediction)[::-1]
        for i in range(1, min(4, len(prediction))):
            idx = sorted_idx[i]
            explanation['top_alternative_emotions'].append({
                'emotion': model_data['label_encoder'].classes_[idx],
                'probability': float(prediction[idx])
            })
        
        print(f"Hindi Prediction: {predicted_emotion} ({confidence:.2%})")
        return predicted_emotion, explanation
        
    except Exception as e:
        print(f"Hindi audio prediction error: {e}")
        import traceback
        traceback.print_exc()
        fallback = 'neutral'
        return fallback, {
            'predicted_emotion': fallback,
            'confidence': 0.5,
            'probabilities': {emo: 0.125 for emo in model_data['label_encoder'].classes_},
            'emotion_description': model_data['description'].get(fallback, ''),
            'language': 'hindi',
            'error': str(e)
        }

# ====================== TELUGU AUDIO MODEL ======================
def predict_telugu_audio_emotion(audio_path, model_data, duration=2.5, offset=0.6):
    """Predict emotion using Telugu model"""
    try:
        data, sr = librosa.load(audio_path, offset=offset, duration=None)
        
        # Enforce exact duration
        target_samples = int(duration * sr)
        if len(data) > target_samples:
            data = data[:target_samples]
        else:
            data = np.pad(data, (0, max(0, target_samples - len(data))), mode='constant')
        
        # Extract features with augmentation (same as Hindi)
        f1 = extract_features_cnn_conformer(data, sr)
        f2 = extract_features_cnn_conformer(add_noise(data, random=True), sr)
        f3 = extract_features_cnn_conformer(pitching(data, sr, random=True), sr)
        pitched = pitching(data, sr, random=True)
        f4 = extract_features_cnn_conformer(add_noise(pitched, random=True), sr)
        
        feature_vector = np.mean([f1, f2, f3, f4], axis=0)
        
        print(f"Telugu feature vector length: {feature_vector.shape[0]}")
        
        feature_vector = feature_vector.reshape(1, -1)
        feature_vector = model_data['scaler'].transform(feature_vector)
        feature_vector = np.expand_dims(feature_vector, axis=2)
        
        prediction = model_data['model'].predict(feature_vector, verbose=0)[0]
        predicted_idx = np.argmax(prediction, axis=0)
        predicted_emotion = model_data['label_encoder'].classes_[predicted_idx]
        confidence = float(prediction[predicted_idx])
        
        emotion_probs = {emo: float(prob) for emo, prob in zip(model_data['label_encoder'].classes_, prediction)}
        
        explanation = {
            'predicted_emotion': predicted_emotion,
            'confidence': confidence,
            'probabilities': emotion_probs,
            'all_emotions': [{'emotion': emo, 'probability': float(prob)} for emo, prob in zip(model_data['label_encoder'].classes_, prediction)],
            'top_alternative_emotions': [],
            'emotion_description': model_data['description'].get(predicted_emotion, ''),
            'language': 'telugu'
        }
        
        # Top 3 alternatives
        sorted_idx = np.argsort(prediction)[::-1]
        for i in range(1, min(4, len(prediction))):
            idx = sorted_idx[i]
            explanation['top_alternative_emotions'].append({
                'emotion': model_data['label_encoder'].classes_[idx],
                'probability': float(prediction[idx])
            })
        
        print(f"Telugu Prediction: {predicted_emotion} ({confidence:.2%})")
        return predicted_emotion, explanation
        
    except Exception as e:
        print(f"Telugu audio prediction error: {e}")
        import traceback
        traceback.print_exc()
        fallback = 'neutral'
        return fallback, {
            'predicted_emotion': fallback,
            'confidence': 0.5,
            'probabilities': {emo: 0.125 for emo in model_data['label_encoder'].classes_},
            'emotion_description': model_data['description'].get(fallback, ''),
            'language': 'telugu',
            'error': str(e)
        }

# ====================== EXPLANATION FUNCTIONS ======================
def create_explanation_plot(explanation_data, language):
    """Create visualization for audio explanation (for Hindi/Telugu)"""
    try:
        emotion = explanation_data['emotion'].upper() if explanation_data['emotion'] else 'NEUTRAL'
        confidence = explanation_data.get('confidence', 0.5)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'🎭 {language.upper()} Audio Emotion Analysis: {emotion} ({confidence:.1%})', 
                    fontsize=16, fontweight='bold', y=1.02)
        
        # 1. Top feature importance
        ax1 = axes[0, 0]
        top_features = explanation_data.get('top_features', [])
        top_n = min(10, len(top_features))
        
        # Parse feature names for better display
        top_labels = []
        for feature_name, score in top_features[:top_n]:
            if '@' in feature_name:
                parts = feature_name.split('@')
                feature_type = parts[0]
                time = parts[1]
                if 'ZCR' in feature_type:
                    top_labels.append(f"Zero Crossing\n@ {time}")
                elif 'Energy' in feature_type:
                    top_labels.append(f"Energy/RMS\n@ {time}")
                elif 'MFCC' in feature_type or 'C' in feature_type:
                    if 'MFCC' in feature_type:
                        mfcc_num = feature_type.replace('MFCC', '').split('(')[0]
                        top_labels.append(f"MFCC-{mfcc_num}\n@ {time}")
                    else:
                        coeff_num = feature_type.replace('C', '')
                        top_labels.append(f"Coef-{coeff_num}\n@ {time}")
                else:
                    top_labels.append(f"{feature_type}\n@ {time}")
            else:
                top_labels.append(feature_name)
        
        top_scores = [score for _, score in top_features[:top_n]]
        colors = plt.cm.RdYlBu(np.linspace(0.2, 0.8, top_n))
        
        if top_n > 0:
            bars = ax1.barh(range(top_n), top_scores, color=colors, edgecolor='black', height=0.7)
            ax1.set_yticks(range(top_n))
            ax1.set_yticklabels(top_labels, fontsize=9)
            ax1.invert_yaxis()
            ax1.set_title(f'Top {top_n} Most Influential Audio Features', fontsize=12, fontweight='bold')
            ax1.set_xlabel('Importance Score')
            ax1.grid(True, alpha=0.3, axis='x')
            
            # Add value labels
            for bar, val in zip(bars, top_scores):
                width = bar.get_width()
                ax1.text(width * 1.01, bar.get_y() + bar.get_height()/2,
                        f'{val:.4f}', va='center', fontsize=8, fontweight='bold')
        else:
            ax1.text(0.5, 0.5, 'No feature importance data available', 
                    ha='center', va='center', fontsize=12, fontweight='bold')
            ax1.set_title('Feature Importance', fontsize=12, fontweight='bold')
        
        # 2. Feature type distribution
        ax2 = axes[0, 1]
        feature_types = {'Zero Crossing': 0, 'Energy': 0, 'MFCC': 0, 'Other': 0}
        
        for feature_name, _ in top_features[:20]:  # Top 20 features for distribution
            feature_name_lower = feature_name.lower()
            if 'zcr' in feature_name_lower:
                feature_types['Zero Crossing'] += 1
            elif 'energy' in feature_name_lower or 'rms' in feature_name_lower:
                feature_types['Energy'] += 1
            elif 'mfcc' in feature_name_lower or 'c' in feature_name_lower:
                feature_types['MFCC'] += 1
            else:
                feature_types['Other'] += 1
        
        # Remove zero values
        feature_types = {k: v for k, v in feature_types.items() if v > 0}
        
        if feature_types:
            colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#95A5A6'][:len(feature_types)]
            wedges, texts, autotexts = ax2.pie(feature_types.values(), 
                                              labels=feature_types.keys(),
                                              colors=colors,
                                              autopct='%1.1f%%',
                                              startangle=90,
                                              textprops={'fontsize': 10})
            
            ax2.set_title('Feature Type Distribution in Top 20', fontsize=12, fontweight='bold')
        else:
            ax2.text(0.5, 0.5, 'No feature type data available', 
                    ha='center', va='center', fontsize=12, fontweight='bold')
            ax2.set_title('Feature Type Distribution', fontsize=12, fontweight='bold')
        
        # 3. Confidence distribution (emotion probabilities)
        ax3 = axes[1, 0]
        probabilities = explanation_data.get('probabilities', {})
        predicted_emotion = explanation_data.get('emotion', 'neutral')
        
        if probabilities:
            emotions = list(probabilities.keys())
            probs = list(probabilities.values())
            
            # Sort by probability
            sorted_indices = np.argsort(probs)[::-1]
            emotions = [emotions[i] for i in sorted_indices]
            probs = [probs[i] for i in sorted_indices]
            
            colors = []
            for emotion in emotions:
                if emotion == predicted_emotion:
                    colors.append('#E74C3C')  # Red for predicted
                elif emotion in ['anger', 'happy', 'sad']:  # High probability emotions
                    colors.append('#3498DB')  # Blue for important
                else:
                    colors.append('#95A5A6')  # Gray for others
            
            bars = ax3.barh(range(len(emotions)), probs, color=colors, edgecolor='black', height=0.7)
            ax3.set_yticks(range(len(emotions)))
            ax3.set_yticklabels([e.capitalize() for e in emotions], fontsize=10)
            ax3.set_xlabel('Probability')
            ax3.set_title('All Emotion Probabilities', fontsize=12, fontweight='bold')
            ax3.grid(True, alpha=0.3, axis='x')
            
            # Add probability values
            for bar, prob, emotion in zip(bars, probs, emotions):
                width = bar.get_width()
                if prob > 0.05:  # Only show for probabilities > 5%
                    ax3.text(width + 0.01, bar.get_y() + bar.get_height()/2,
                            f'{prob:.3f}', va='center', fontsize=9, fontweight='bold')
        else:
            ax3.text(0.5, 0.5, 'No probability data available', 
                    ha='center', va='center', fontsize=12, fontweight='bold')
            ax3.set_title('Emotion Probabilities', fontsize=12, fontweight='bold')
        
        # 4. Time distribution of important features
        ax4 = axes[1, 1]
        
        # Extract time information from top features
        time_points = []
        for feature_name, _ in top_features[:15]:  # Top 15 features for time analysis
            if '@' in feature_name:
                time_str = feature_name.split('@')[1].replace('s', '').strip()
                try:
                    time = float(time_str)
                    time_points.append(time)
                except:
                    pass
        
        if time_points:
            # Create histogram of time distribution
            ax4.hist(time_points, bins=20, color='#9B59B6', edgecolor='black', alpha=0.7)
            ax4.set_title('Time Distribution of Important Features', fontsize=12, fontweight='bold')
            ax4.set_xlabel('Time (seconds)')
            ax4.set_ylabel('Number of Important Features')
            ax4.grid(True, alpha=0.3)
            
            # Add vertical line at mean time
            mean_time = np.mean(time_points)
            ax4.axvline(x=mean_time, color='red', linestyle='--', linewidth=2, alpha=0.7)
            ax4.text(mean_time, ax4.get_ylim()[1]*0.9, f'Mean: {mean_time:.2f}s', 
                    color='red', fontsize=9, ha='center', fontweight='bold')
        else:
            ax4.text(0.5, 0.5, 'No time information\navailable in features', 
                    ha='center', va='center', fontsize=12, fontweight='bold')
            ax4.set_title('Time Distribution', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        
        # Save plot to bytes
        img_bytes = BytesIO()
        plt.savefig(img_bytes, format='png', dpi=100, bbox_inches='tight', 
                   facecolor='#f8f9fa', edgecolor='none')
        plt.close(fig)
        img_bytes.seek(0)
        
        return base64.b64encode(img_bytes.read()).decode('utf-8')
        
    except Exception as e:
        print(f"Error creating explanation plot: {e}")
        import traceback
        traceback.print_exc()
        return None

def explain_prediction(model, scaler, label_encoder, audio_path, language, duration=2.5, offset=0.6):
    """
    Explain audio prediction with feature importance (for Hindi/Telugu)
    """
    try:
        # Load audio
        data, sr = librosa.load(audio_path, offset=offset, duration=None)
        target_samples = int(duration * sr)
        if len(data) > target_samples:
            data = data[:target_samples]
        else:
            data = np.pad(data, (0, max(0, target_samples - len(data))), mode='constant')
        
        # Feature extraction function for explanation (without augmentation)
        def extract_features_single(data, sr):
            result = np.array([])
            
            # ZCR
            zcr_feat = librosa.feature.zero_crossing_rate(data, frame_length=2048, hop_length=512)
            
            # RMSE
            rmse_feat = librosa.feature.rms(y=data, frame_length=2048, hop_length=512)
            
            # MFCC (20 coefficients)
            mfcc_feat = librosa.feature.mfcc(y=data, sr=sr, n_mfcc=20)
            
            # Flatten and concatenate
            result = np.hstack((result, 
                               np.ravel(zcr_feat.T), 
                               np.ravel(rmse_feat.T), 
                               np.ravel(mfcc_feat.T)))
            
            return result
        
        # Get features (without augmentation for explanation)
        features = extract_features_single(data, sr)
        
        # Prepare for model input
        features_scaled = scaler.transform(features.reshape(1, -1))
        features_final = np.expand_dims(features_scaled, axis=2)
        
        # Get prediction
        prediction = model.predict(features_final, verbose=0)[0]
        predicted_idx = np.argmax(prediction)
        predicted_emotion = label_encoder.classes_[predicted_idx]
        confidence = float(prediction[predicted_idx])
        
        # Calculate feature importance using gradients
        input_tensor = tf.convert_to_tensor(features_final, dtype=tf.float32)
        
        with tf.GradientTape() as tape:
            tape.watch(input_tensor)
            output = model(input_tensor)[0, predicted_idx]
        
        gradients = tape.gradient(output, input_tensor)
        gradients_np = np.abs(gradients.numpy()[0, :, 0])
        
        # Get feature importance scores
        importance_scores = gradients_np
        top_indices = np.argsort(importance_scores)[-15:][::-1]
        top_scores = importance_scores[top_indices]
        
        # Create feature labels
        feature_labels = []
        # librosa pads the signal (center=True), so frames = 1 + samples // hop
        n_frames = 1 + target_samples // 512
        if len(features) != n_frames * 22:  # ZCR + energy + 20 MFCCs per frame
            raise ValueError("Feature layout does not match the labels")
        
        # ZCR features
        for i in range(n_frames):
            time_sec = (i * 512) / sr
            feature_labels.append(f"ZCR@{time_sec:.1f}s")
        
        # RMSE features
        for i in range(n_frames):
            time_sec = (i * 512) / sr
            feature_labels.append(f"Energy@{time_sec:.1f}s")
        
        # MFCC features
        mfcc_coeffs = 20
        for frame in range(n_frames):
            time_sec = (frame * 512) / sr
            for coeff in range(mfcc_coeffs):
                if coeff == 0:
                    feature_labels.append(f"MFCC1(C0)@{time_sec:.1f}s")
                elif coeff == 1:
                    feature_labels.append(f"MFCC2(C1)@{time_sec:.1f}s")
                elif coeff < 5:
                    feature_labels.append(f"MFCC{coeff+1}(C{coeff})@{time_sec:.1f}s")
                else:
                    feature_labels.append(f"C{coeff}@{time_sec:.1f}s")
        
        # Prepare explanation data
        explanation = {
            'emotion': predicted_emotion,
            'confidence': confidence,
            'probabilities': {emo: float(prob) for emo, prob in zip(label_encoder.classes_, prediction)},
            'top_features': [(feature_labels[i] if i < len(feature_labels) else f'Feature_{i}', 
                            float(importance_scores[i])) for i in top_indices[:10]],
            'feature_importance': importance_scores.tolist(),
            'feature_labels': feature_labels,
            'language': language
        }
        
        # Create visualization
        visualization = create_explanation_plot(explanation, language)
        
        return explanation, visualization
        
    except Exception as e:
        print(f"Error explaining {language} prediction: {e}")
        import traceback
        traceback.print_exc()
        
        # Return fallback explanation
        fallback_explanation = {
            'emotion': 'neutral',
            'confidence': 0.5,
            'probabilities': {'anger': 0.125, 'happy': 0.125, 'sad': 0.125, 'neutral': 0.125, 
                             'fear': 0.125, 'disgust': 0.125, 'surprise': 0.125, 'calm': 0.125},
            'top_features': [],
            'feature_importance': [],
            'feature_labels': [],
            'language': language
        }
        
        return fallback_explanation, None

# ====================== AUDIO VISUALIZATION ======================
def create_audio_visualization(audio_path, explanation):
    try:
        y, sr = librosa.load(audio_path, duration=4.0)
        fig, axes = plt.subplots(3, 1, figsize=(12, 10))

        # Waveform
        librosa.display.waveshow(y, sr=sr, ax=axes[0], color='steelblue')
        axes[0].set_title('Waveform', fontweight='bold')
        axes[0].set_ylabel('Amplitude')

        # MFCC Heatmap
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        img = librosa.display.specshow(mfccs, x_axis='time', ax=axes[1], cmap='coolwarm')
        axes[1].set_title('MFCC', fontweight='bold')
        fig.colorbar(img, ax=axes[1])

        # Probability Bar Chart
        emotions = list(explanation['probabilities'].keys())
        probs = list(explanation['probabilities'].values())
        colors = ['#e74c3c' if e == explanation['predicted_emotion'] else '#3498db' for e in emotions]
        bars = axes[2].bar(emotions, probs, color=colors, edgecolor='black')
        axes[2].set_title('Emotion Probabilities', fontweight='bold')
        axes[2].set_ylabel('Probability')
        axes[2].set_ylim(0, 1)
        axes[2].tick_params(axis='x', rotation=45)
        for bar, prob in zip(bars, probs):
            if prob > 0.05:
                axes[2].text(bar.get_x() + bar.get_width()/2, prob + 0.01,
                            f'{prob:.3f}', ha='center', fontsize=9, fontweight='bold')

        plt.suptitle(f"Audio Emotion Analysis: {explanation['predicted_emotion'].upper()}", 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()

        img_bytes = BytesIO()
        plt.savefig(img_bytes, format='png', dpi=120, bbox_inches='tight', facecolor='white')
        plt.close()
        img_bytes.seek(0)
        return base64.b64encode(img_bytes.read()).decode('utf-8')

    except Exception as e:
        print(f"Audio visualization error: {e}")
        return None

# ====================== TEXT ANALYSIS ======================
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)

stop_words = set(nltk.corpus.stopwords.words('english'))
lemmatizer = nltk.stem.WordNetLemmatizer()

def clean_text_adv(text):
    """Advanced text cleaning function"""
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    tokens = nltk.word_tokenize(text)
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words and len(w) > 2]
    return ' '.join(tokens)

def explain_linear_prediction(text, pipeline, vectorizer, label_map, top_k=10):
    """Explain prediction using linear model coefficients"""
    model = pipeline.named_steps['clf']
    
    # Clean and transform text
    cleaned_text = clean_text_adv(text)
    X_tfidf = vectorizer.transform([cleaned_text])
    if X_tfidf.nnz == 0:
        raise ValueError('No recognisable English words found. Please enter a longer English sentence.')

    # Get prediction
    pred_label_id = model.predict(X_tfidf)[0]
    pred_label = list(label_map.keys())[list(label_map.values()).index(pred_label_id)]
    
    # LinearSVC has no probabilities. Softmax of its decision scores gives a 0-1
    # share for ranking classes against each other; it is not a calibrated probability.
    scores = model.decision_function(X_tfidf)[0]
    shares = np.exp(scores - scores.max())
    shares /= shares.sum()
    confidence = float(shares[list(model.classes_).index(pred_label_id)])

    # Get coefficients for predicted class
    if len(model.coef_.shape) > 1:
        coef_for_class = model.coef_[pred_label_id]
    else:
        coef_for_class = model.coef_
    
    # Calculate contributions
    nonzero_indices = X_tfidf[0].nonzero()[1]
    contributions = []
    
    for idx in nonzero_indices:
        tfidf_val = X_tfidf[0, idx]
        coef_val = coef_for_class[idx] if idx < len(coef_for_class) else 0
        contribution = coef_val * tfidf_val
        contributions.append({
            'feature': vectorizer.get_feature_names_out()[idx],
            'tfidf_value': float(tfidf_val),
            'coefficient': float(coef_val),
            'contribution': float(contribution),
            'abs_contribution': abs(contribution)
        })
    
    contributions.sort(key=lambda x: x['abs_contribution'], reverse=True)
    
    # Prepare explanation
    explanation = {
        'text': text,
        'cleaned_text': cleaned_text,
        'predicted_label': pred_label,
        'predicted_label_id': int(pred_label_id),
        'confidence': confidence,
        'top_supporting_features': [],
        'top_opposing_features': [],
        'total_positive_contribution': 0,
        'total_negative_contribution': 0
    }
    
    positive_contribs = [c for c in contributions if c['contribution'] > 0]
    negative_contribs = [c for c in contributions if c['contribution'] < 0]
    
    explanation['total_positive_contribution'] = sum(c['contribution'] for c in positive_contribs)
    explanation['total_negative_contribution'] = sum(c['contribution'] for c in negative_contribs)
    
    for i, contrib in enumerate(positive_contribs[:top_k]):
        explanation['top_supporting_features'].append({
            'feature': contrib['feature'],
            'tfidf_value': contrib['tfidf_value'],
            'coefficient': contrib['coefficient'],
            'contribution': contrib['contribution']
        })
    
    for i, contrib in enumerate(negative_contribs[:top_k]):
        explanation['top_opposing_features'].append({
            'feature': contrib['feature'],
            'tfidf_value': contrib['tfidf_value'],
            'coefficient': contrib['coefficient'],
            'contribution': contrib['contribution']
        })
    
    return explanation

def create_visualization(explanation):
    """Create visualization for text prediction explanation"""
    # Prepare data for plotting
    supporting_features = explanation['top_supporting_features'][:8]
    opposing_features = explanation['top_opposing_features'][:8]
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot supporting features
    if supporting_features:
        sup_names = [f['feature'] for f in supporting_features]
        sup_values = [f['contribution'] for f in supporting_features]
        y_pos = np.arange(len(sup_names))
        bars1 = ax1.barh(y_pos, sup_values, color=['#4CAF50', '#81C784', '#A5D6A7'])
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(sup_names)
        ax1.set_xlabel('Contribution Score')
        ax1.set_title('Supporting Features', fontsize=14, fontweight='bold')
        ax1.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, (bar, val) in enumerate(zip(bars1, sup_values)):
            ax1.text(val + (0.01 if val >= 0 else -0.01), bar.get_y() + bar.get_height()/2,
                    f'{val:.3f}', ha='left' if val >= 0 else 'right', va='center')
    
    # Plot opposing features
    if opposing_features:
        opp_names = [f['feature'] for f in opposing_features]
        opp_values = [f['contribution'] for f in opposing_features]
        y_pos = np.arange(len(opp_names))
        bars2 = ax2.barh(y_pos, opp_values, color=['#F44336', '#E57373', '#EF9A9A'])
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(opp_names)
        ax2.set_xlabel('Contribution Score')
        ax2.set_title('Opposing Features', fontsize=14, fontweight='bold')
        ax2.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, (bar, val) in enumerate(zip(bars2, opp_values)):
            ax2.text(val + (0.01 if val >= 0 else -0.01), bar.get_y() + bar.get_height()/2,
                    f'{val:.3f}', ha='left' if val >= 0 else 'right', va='center')
    
    plt.suptitle(f"Prediction: {explanation['predicted_label'].upper()}", fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    # Save plot to bytes
    img_bytes = BytesIO()
    plt.savefig(img_bytes, format='png', dpi=100, bbox_inches='tight', 
                facecolor='#f8f9fa', edgecolor='none')
    plt.close()
    img_bytes.seek(0)
    
    return base64.b64encode(img_bytes.read()).decode('utf-8')

# ====================== LOAD MODELS ======================
def load_models():
    """Load all trained models"""
    models = {}
    
    # Load text model
    try:
        model_path = 'Models/Text/emotion_tfidf_svc.joblib'
        svc_saved = joblib.load(model_path)
        models['text'] = {
            'pipeline': svc_saved["pipeline"],
            'vectorizer': svc_saved["pipeline"].named_steps['tfidf'],
            'label_map': {
                'anger': 0, 'boredom': 1, 'empty': 2, 'enthusiasm': 3, 'fun': 4, 
                'happiness': 5, 'hate': 6, 'love': 7, 'neutral': 8, 'relief': 9, 
                'sadness': 10, 'surprise': 11, 'worry': 12
            }
        }
        print("✓ Text model loaded successfully")
    except Exception as e:
        print(f"✗ Error loading text model: {e}")
        models['text'] = None
    
    # Load English audio model
    try:
        audio_model_path = r'Models\Audio\English\model_final.h5'
        audio_model = tf.keras.models.load_model(audio_model_path)
        print(f"✓ English audio model loaded: {audio_model_path}")
        print(f"   Input shape: {audio_model.input_shape}")

        models['english_audio'] = {
            'model': audio_model,
            'emotion_names': ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised'],
            'description': {
                'neutral': 'Even tone, no strong emotion',
                'calm': 'Relaxed, soft speech',
                'happy': 'Bright, energetic tone',
                'sad': 'Low energy, downward pitch',
                'angry': 'Loud, tense voice',
                'fearful': 'Trembling, high pitch',
                'disgust': 'Nasal, contemptuous',
                'surprised': 'Sudden pitch rise'
            }
        }
    except Exception as e:
        print(f"✗ English audio model error: {e}")
        models['english_audio'] = None
    
    # Load Hindi audio model
    try:
        hindi_model_path = r'Models\Audio\Hindi\CNNandconformer_hindi.h5'
        hindi_scaler_path = r'Models\Audio\Hindi\scaler_hindi.pkl'
        hindi_label_encoder_path = r'Models\Audio\Hindi\label_encoder_hindi.pkl'
        
        hindi_model = tf.keras.models.load_model(hindi_model_path)
        hindi_scaler = joblib.load(hindi_scaler_path)
        hindi_label_encoder = joblib.load(hindi_label_encoder_path)
        
        print(f"✓ Hindi audio model loaded: {hindi_model_path}")
        print(f"   Emotions: {hindi_label_encoder.classes_}")
        
        models['hindi_audio'] = {
            'model': hindi_model,
            'scaler': hindi_scaler,
            'label_encoder': hindi_label_encoder,
            'description': {
                'anger': 'Strong feeling of displeasure and hostility',
                'happy': 'Feeling or showing pleasure or contentment',
                'sad': 'Feeling or showing sorrow; unhappy',
                'neutral': 'No particular emotion or bias',
                'fear': 'Unpleasant emotion caused by threat or danger',
                'disgust': 'Strong feeling of disapproval or dislike',
                'surprise': 'Feeling caused by something unexpected'
            }
        }
    except Exception as e:
        print(f"✗ Hindi audio model error: {e}")
        import traceback
        traceback.print_exc()
        models['hindi_audio'] = None
    
    # Load Telugu audio model
    try:
        # Update these paths based on where your Telugu model files are located
        telugu_model_path = r'Models\Audio\Telugu\CNNandconformer.h5'  # Updated path
        telugu_scaler_path = r'Models\Audio\Telugu\scaler.pkl'  # Updated path
        telugu_label_encoder_path = r'Models\Audio\Telugu\label_encoder.pkl'  # Updated path
        
        telugu_model = tf.keras.models.load_model(telugu_model_path)
        telugu_scaler = joblib.load(telugu_scaler_path)
        telugu_label_encoder = joblib.load(telugu_label_encoder_path)
        
        print(f"✓ Telugu audio model loaded: {telugu_model_path}")
        print(f"   Emotions: {telugu_label_encoder.classes_}")
        
        models['telugu_audio'] = {
            'model': telugu_model,
            'scaler': telugu_scaler,
            'label_encoder': telugu_label_encoder,
            'description': {
                'anger': 'Strong feeling of displeasure and hostility',
                'happy': 'Feeling or showing pleasure or contentment',
                'sad': 'Feeling or showing sorrow; unhappy',
                'neutral': 'No particular emotion or bias',
                'fear': 'Unpleasant emotion caused by threat or danger',
                'disgust': 'Strong feeling of disapproval or dislike',
                'surprise': 'Feeling caused by something unexpected'
            }
        }
    except Exception as e:
        print(f"✗ Telugu audio model error: {e}")
        import traceback
        traceback.print_exc()
        models['telugu_audio'] = None
    
    # Load video model
    try:
        video_model_loaded = load_video_model()
        models['video'] = video_model_loaded
    except Exception as e:
        print(f"✗ Video model error: {e}")
        import traceback
        traceback.print_exc()
        models['video'] = False
    
    return models

# Load models globally
models = load_models()

# ====================== FLASK ROUTES ======================
@login_manager.user_loader
def load_user(user_id):
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    c.execute("SELECT id, username, email FROM users WHERE id = ?", (user_id,))
    user_data = c.fetchone()
    conn.close()
    
    if user_data:
        return User(user_data[0], user_data[1], user_data[2])
    return None

@app.before_request
def before_request():
    # Initialize database
    init_db()

# Allowed audio extensions
ALLOWED_AUDIO_EXTENSIONS = {'wav', 'mp3', 'm4a', 'flac', 'ogg'}

def allowed_audio_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_AUDIO_EXTENSIONS

# Allowed video extensions
ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'webm'}

def allowed_video_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_VIDEO_EXTENSIONS

# Routes
@app.route('/')
def home():
    return render_template('home.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        confirm_password = request.form['confirm_password']
        
        if password != confirm_password:
            flash('Passwords do not match!', 'error')
            return redirect(url_for('register'))
        
        conn = sqlite3.connect(app.config['DATABASE'])
        c = conn.cursor()
        
        try:
            hashed_password = generate_password_hash(password)
            c.execute("INSERT INTO users (username, email, password) VALUES (?, ?, ?)",
                     (username, email, hashed_password))
            conn.commit()
            flash('Registration successful! Please login.', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Username or email already exists!', 'error')
        finally:
            conn.close()
    
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        conn = sqlite3.connect(app.config['DATABASE'])
        c = conn.cursor()
        c.execute("SELECT id, username, email, password FROM users WHERE username = ? OR email = ?",
                 (username, username))
        user_data = c.fetchone()
        conn.close()
        
        if user_data and check_password_hash(user_data[3], password):
            user = User(user_data[0], user_data[1], user_data[2])
            login_user(user)
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid credentials!', 'error')
    
    return render_template('login.html')

@app.route('/dashboard')
@login_required
def dashboard():
    return render_template('dashboard.html', username=current_user.username)

@app.route('/text-analysis', methods=['GET', 'POST'])
@login_required
def text_analysis():
    if request.method == 'POST':
        text = request.form['text']
        explanation_type = request.form.get('explanation_type', 'advanced')
        
        if models['text'] is None:
            flash('Text model not loaded!', 'error')
            return redirect(url_for('text_analysis'))
        
        # Make prediction
        try:
            explanation = explain_linear_prediction(
                text,
                models['text']['pipeline'],
                models['text']['vectorizer'],
                models['text']['label_map'],
                top_k=10
            )
        except ValueError as e:
            flash(str(e), 'error')
            return redirect(url_for('text_analysis'))
        
        # Generate visualization
        visualization = None
        if explanation_type == 'advanced':
            try:
                visualization = create_visualization(explanation)
            except Exception as e:
                print(f"Visualization error: {e}")
                visualization = None
        
        # Save to database
        conn = sqlite3.connect(app.config['DATABASE'])
        c = conn.cursor()
        c.execute('''
            INSERT INTO predictions (user_id, modality, input_data, prediction, confidence, explanation)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (
            current_user.id,
            'text',
            text,
            explanation['predicted_label'],
            explanation['confidence'],
            json.dumps(explanation)
        ))
        conn.commit()
        conn.close()
        
        return render_template('text_result.html',
                             text=text,
                             prediction=explanation['predicted_label'],
                             explanation=explanation,
                             visualization=visualization,
                             explanation_type=explanation_type)
    
    return render_template('text_analysis.html')

@app.route('/audio-language')
@login_required
def audio_language():
    return render_template('audio_language.html')

@app.route('/audio-analysis/english', methods=['GET', 'POST'])
@login_required
def audio_analysis_english():
    if request.method == 'POST':
        if 'audio_file' not in request.files:
            flash('No file selected', 'error')
            return redirect(url_for('audio_analysis_english'))

        file = request.files['audio_file']
        if file.filename == '' or not allowed_audio_file(file.filename):
            flash('Invalid or no file', 'error')
            return redirect(url_for('audio_analysis_english'))

        if models['english_audio'] is None:
            flash('English audio model not available', 'error')
            return redirect(url_for('audio_analysis_english'))

        filename = secure_filename(file.filename)
        timestamped_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], timestamped_name)
        file.save(filepath)

        predicted_emotion, explanation = predict_english_audio_emotion(filepath, models['english_audio'])
        visualization = create_audio_visualization(filepath, explanation)

        # Save to database with language info
        conn = sqlite3.connect(app.config['DATABASE'])
        c = conn.cursor()
        c.execute('''
            INSERT INTO predictions (user_id, modality, input_data, prediction, confidence, explanation, language)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            current_user.id,
            'audio',
            filename,
            predicted_emotion,
            explanation['confidence'],
            json.dumps(explanation),
            'english'
        ))
        conn.commit()
        conn.close()

        return render_template('audio_result.html',
                             filename=filename,
                             prediction=predicted_emotion,
                             explanation=explanation,
                             visualization=visualization,
                             language='english')

    return render_template('audio_analysis.html', 
                         language='english',
                         audio_route='audio_analysis_english')

@app.route('/audio-analysis/hindi', methods=['GET', 'POST'])
@login_required
def audio_analysis_hindi():
    if request.method == 'POST':
        if 'audio_file' not in request.files:
            flash('No file selected', 'error')
            return redirect(url_for('audio_analysis_hindi'))

        file = request.files['audio_file']
        if file.filename == '' or not allowed_audio_file(file.filename):
            flash('Invalid or no file', 'error')
            return redirect(url_for('audio_analysis_hindi'))

        if models['hindi_audio'] is None:
            flash('Hindi audio model not available', 'error')
            return redirect(url_for('audio_analysis_hindi'))

        filename = secure_filename(file.filename)
        timestamped_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], timestamped_name)
        file.save(filepath)

        # Get prediction
        predicted_emotion, explanation = predict_hindi_audio_emotion(filepath, models['hindi_audio'])
        
        # Get detailed explanation with feature importance
        detailed_explanation, explanation_visualization = explain_prediction(
            model=models['hindi_audio']['model'],
            scaler=models['hindi_audio']['scaler'],
            label_encoder=models['hindi_audio']['label_encoder'],
            audio_path=filepath,
            language='hindi'
        )
        
        # Merge explanations
        explanation['detailed_explanation'] = detailed_explanation
        explanation['explanation_visualization'] = explanation_visualization

        # Save to database with language info
        conn = sqlite3.connect(app.config['DATABASE'])
        c = conn.cursor()
        c.execute('''
            INSERT INTO predictions (user_id, modality, input_data, prediction, confidence, explanation, language)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            current_user.id,
            'audio',
            filename,
            predicted_emotion,
            explanation['confidence'],
            json.dumps(explanation),
            'hindi'
        ))
        conn.commit()
        conn.close()

        return render_template('audio_result.html',
                             filename=filename,
                             prediction=predicted_emotion,
                             explanation=explanation,
                             visualization=explanation.get('explanation_visualization'),
                             language='hindi',
                             detailed_explanation=detailed_explanation)

    return render_template('audio_analysis.html', language='hindi', audio_route='audio_analysis_hindi')

@app.route('/audio-analysis/telugu', methods=['GET', 'POST'])
@login_required
def audio_analysis_telugu():
    if request.method == 'POST':
        if 'audio_file' not in request.files:
            flash('No file selected', 'error')
            return redirect(url_for('audio_analysis_telugu'))

        file = request.files['audio_file']
        if file.filename == '' or not allowed_audio_file(file.filename):
            flash('Invalid or no file', 'error')
            return redirect(url_for('audio_analysis_telugu'))

        if models['telugu_audio'] is None:
            flash('Telugu audio model not available', 'error')
            return redirect(url_for('audio_analysis_telugu'))

        filename = secure_filename(file.filename)
        timestamped_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], timestamped_name)
        file.save(filepath)

        # Get prediction
        predicted_emotion, explanation = predict_telugu_audio_emotion(filepath, models['telugu_audio'])
        
        # Get detailed explanation with feature importance
        detailed_explanation, explanation_visualization = explain_prediction(
            model=models['telugu_audio']['model'],
            scaler=models['telugu_audio']['scaler'],
            label_encoder=models['telugu_audio']['label_encoder'],
            audio_path=filepath,
            language='telugu'
        )
        
        # Merge explanations
        explanation['detailed_explanation'] = detailed_explanation
        explanation['explanation_visualization'] = explanation_visualization

        # Save to database with language info
        conn = sqlite3.connect(app.config['DATABASE'])
        c = conn.cursor()
        c.execute('''
            INSERT INTO predictions (user_id, modality, input_data, prediction, confidence, explanation, language)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            current_user.id,
            'audio',
            filename,
            predicted_emotion,
            explanation['confidence'],
            json.dumps(explanation),
            'telugu'
        ))
        conn.commit()
        conn.close()

        return render_template('audio_result.html',
                             filename=filename,
                             prediction=predicted_emotion,
                             explanation=explanation,
                             visualization=explanation.get('explanation_visualization'),
                             language='telugu',
                             detailed_explanation=detailed_explanation)

    return render_template('audio_analysis.html', language='telugu', audio_route='audio_analysis_telugu')

@app.route('/video-analysis')
@login_required
def video_analysis():
    """Video analysis main page"""
    if not models['video']:
        flash('Video model not loaded! Please check your model file at Models/Video/best.pt', 'error')
        return redirect(url_for('dashboard'))
    
    return render_template('video_analysis.html')

@app.route('/video-analysis/live')
@login_required
def video_analysis_live():
    """Live webcam analysis"""
    if not models['video']:
        flash('Video model not loaded!', 'error')
        return redirect(url_for('video_analysis'))
    
    return render_template('video_live.html')

@app.route('/video-analysis/upload', methods=['GET', 'POST'])
@login_required
def video_analysis_upload():
    """Upload video file analysis"""
    if request.method == 'POST':
        if 'video_file' not in request.files:
            flash('No file selected', 'error')
            return redirect(url_for('video_analysis_upload'))
        
        file = request.files['video_file']
        if file.filename == '' or not allowed_video_file(file.filename):
            flash('Invalid or no file', 'error')
            return redirect(url_for('video_analysis_upload'))
        
        if not models['video']:
            flash('Video model not loaded!', 'error')
            return redirect(url_for('video_analysis_upload'))
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        timestamped_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{filename}"
        filepath = os.path.join(app.config['VIDEO_UPLOAD_FOLDER'], timestamped_name)
        file.save(filepath)
        
        return render_template('video_file.html', video_file=timestamped_name)
    
    return render_template('video_upload.html')

@app.route('/video/start_live', methods=['POST'])
@login_required
def start_live_video():
    """Start live webcam analysis"""
    try:
        if video_system.start_webcam():
            return jsonify({'success': True, 'message': 'Webcam started'})
        else:
            return jsonify({'success': False, 'message': 'Failed to start webcam'})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/video/start_file', methods=['POST'])
@login_required
def start_video_file():
    """Start video file analysis"""
    try:
        data = request.get_json()
        video_file = secure_filename(data.get('video_file', ''))
        
        if not video_file:
            return jsonify({'success': False, 'message': 'No video file specified'})
        
        video_path = os.path.join(app.config['VIDEO_UPLOAD_FOLDER'], video_file)
        
        if not os.path.exists(video_path):
            return jsonify({'success': False, 'message': 'Video file not found'})
        
        if video_system.start_video_file(video_path):
            return jsonify({'success': True, 'message': 'Video file started'})
        else:
            return jsonify({'success': False, 'message': 'Failed to start video file'})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/video/stop', methods=['POST'])
@login_required
def stop_video():
    """Stop video analysis"""
    try:
        video_system.stop()
        return jsonify({'success': True, 'message': 'Video stopped'})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/video/update_settings', methods=['POST'])
@login_required
def update_video_settings():
    """Update video analysis settings"""
    try:
        data = request.get_json()
        
        if 'confidence' in data:
            video_system.settings['confidence'] = float(data['confidence'])
        if 'heatmap_opacity' in data:
            video_system.settings['heatmap_opacity'] = float(data['heatmap_opacity'])
        if 'colormap' in data:
            video_system.settings['colormap'] = data['colormap']
        if 'frame_skip' in data:
            video_system.settings['frame_skip'] = max(1, int(data['frame_skip']))
        
        return jsonify({'success': True, 'message': 'Settings updated'})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/video/feed_detections')
@login_required
def video_feed_detections():
    """Stream only detection boxes (no heatmap)"""
    return Response(video_system.stream('detections'), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/video/feed_heatmap')
@login_required
def video_feed_heatmap():
    """Stream only heatmap (no bounding boxes)"""
    return Response(video_system.stream('heatmap'), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/video/stats')
@login_required
def video_stats():
    """Get video analysis statistics"""
    return jsonify({
        'fps': video_system.stats['fps'],
        'detections': video_system.stats['detections'],
        'dominant_emotion': video_system.stats['dominant_emotion'],
        'is_running': video_system.is_running
    })

@app.route('/history')
@login_required
def history():
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    c.execute('''
        SELECT modality, input_data, prediction, confidence, timestamp, language, explanation
        FROM predictions 
        WHERE user_id = ? 
        ORDER BY timestamp DESC 
        LIMIT 50
    ''', (current_user.id,))
    rows = c.fetchall()
    conn.close()

    predictions = []
    for modality, input_data, prediction, confidence, timestamp, language, explanation in rows:
        if modality == 'text' and 'confidence' not in json.loads(explanation or '{}'):
            confidence = None
        predictions.append((modality, input_data, prediction, confidence, timestamp, language))
    
    return render_template('history.html', predictions=predictions)

@app.route('/api/predict/text', methods=['POST'])
@login_required
def api_predict_text():
    data = request.get_json()
    text = data.get('text', '')
    
    if models['text'] is None:
        return jsonify({'error': 'Text model not loaded'}), 500
    
    try:
        explanation = explain_linear_prediction(
            text,
            models['text']['pipeline'],
            models['text']['vectorizer'],
            models['text']['label_map']
        )
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    
    return jsonify({
        'prediction': explanation['predicted_label'],
        'confidence': explanation['confidence'],
        'explanation': explanation
    })

@app.route('/audio-analysis')
@login_required
def audio_analysis():
    """Redirect to language selection page"""
    return redirect(url_for('audio_language'))

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('Logged out successfully!', 'success')
    return redirect(url_for('home'))

@app.route('/audio-samples/<filename>')
@login_required
def serve_audio_sample(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/video-samples/<filename>')
@login_required
def serve_video_sample(filename):
    return send_from_directory(app.config['VIDEO_UPLOAD_FOLDER'], filename)

@app.errorhandler(413)
def too_large(e):
    flash('File too large (max 50MB)', 'error')
    return redirect(request.referrer or url_for('dashboard'))

if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['VIDEO_UPLOAD_FOLDER'], exist_ok=True)
    
    print("\n" + "="*60)
    print("🚀 EmoScan AI Server Starting")
    print("="*60)
    print("✓ Text model:", "Loaded" if models['text'] else "Failed")
    print("✓ English audio model:", "Loaded" if models['english_audio'] else "Failed")
    print("✓ Hindi audio model:", "Loaded" if models['hindi_audio'] else "Failed")
    print("✓ Telugu audio model:", "Loaded" if models['telugu_audio'] else "Failed")
    print("✓ Video model:", "Loaded" if models['video'] else "Failed")
    
    if models['english_audio']:
        print(f"   English emotions: {', '.join(models['english_audio']['emotion_names'])}")
    if models['hindi_audio']:
        print(f"   Hindi emotions: {', '.join(models['hindi_audio']['label_encoder'].classes_)}")
    if models['telugu_audio']:
        print(f"   Telugu emotions: {', '.join(models['telugu_audio']['label_encoder'].classes_)}")
    
    print("\n🌐 Visit: http://localhost:5000")
    print("="*60)
    
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)