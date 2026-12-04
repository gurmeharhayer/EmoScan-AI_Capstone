# Multimodal Emotion Recognition Using Explainable AI

## Project Overview

This project aims to build a multimodal emotion recognition system that integrates text, audio (in Telugu, Hindi, and English),
 and live video inputs for accurate emotion detection. The system uses machine learning algorithms such as Stacking (SVC, RF, LR, NB, KNN)
, CRNN, CNN, LSTM, and YOLO, along with explainable AI techniques like SHAP and Grad-CAM to provide transparency in predictions.

## Features

- **Text Emotion Recognition**: Detect emotions from text inputs in English.
- **Audio Emotion Recognition**: Analyze emotions from audio files in English, Telugu, and Hindi.
- **Live Video Emotion Recognition**: Detect emotions from live video streams using YOLO.
- **Explainability**: Use SHAP for text/audio and Grad-CAM for video to explain the predictions.
- **User Authentication**: Register, log in, and securely log out.
- **Database**: Store user data and emotion predictions in an SQLite database.

## Technologies Used

- **Backend**: Python (Flask)
- **Frontend**: HTML, CSS, JavaScript
- **Machine Learning**:
  - Text: Stacking (SVC, RF, LR, NB, KNN), Random Forest, XGBoost
  - Audio: CRNN, CRNN with Attention, CNN+Conformer
  - Video: YOLOv8, YOLOv12
- **Explainable AI**: SHAP, Grad-CAM
- **Database**: SQLite
- **Libraries**:
  - Flask
  - Numpy, Pandas
  - Librosa (for audio analysis)
  - OpenCV (for video processing)
  - Matplotlib (for visualizations)
  - TensorFlow (for deep learning)
  - Scikit-learn (for traditional machine learning)
  - YOLO (for live video emotion detection)

## Installation Instructions

### Datasets: 
English text: https://www.kaggle.com/datasets/simaanjali/emotion-analysis-based-on-text
English audio: https://www.kaggle.com/datasets/deepathangadurai/voice-emotion-regconition
Telugu Audio: https://www.kaggle.com/datasets/pranuthi19/bilingual-emotion-speech-datasetbesd
Hindi Audio: https://www.kaggle.com/datasets/vishlb/speech-emotion-recognition-hindi
Image Dataset: angry
happy
relax
rock
romantic
sad
surprise
