# 🔬 Melanoma Detection — Deep Learning Skin Cancer Classifier

> A **MobileNetV2-powered** transfer learning pipeline for binary classification of skin lesions as **benign or malignant**, with a Flask web interface for real-world deployment.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?style=flat-square&logo=tensorflow)
![Keras](https://img.shields.io/badge/Keras-Transfer%20Learning-red?style=flat-square)
![Flask](https://img.shields.io/badge/Flask-Web%20App-lightgrey?style=flat-square&logo=flask)
![OpenCV](https://img.shields.io/badge/OpenCV-Image%20Processing-green?style=flat-square)

---

## 🎯 Overview

This project implements a full melanoma detection pipeline using **transfer learning** with MobileNetV2 pre-trained on ImageNet. The model is fine-tuned on dermoscopic skin lesion images (ISIC dataset format) to distinguish between benign and malignant lesions.

---

## ✨ Features

- **🧠 Transfer Learning** — MobileNetV2 backbone pre-trained on ImageNet, fine-tuned for skin lesions
- **📊 Comprehensive Metrics** — Accuracy, Precision, Recall, F1-Score, AUC-ROC, Confusion Matrix
- **🌐 Flask Web App** — Upload a skin image and get instant malignancy prediction
- **🔬 Grad-CAM Ready** — Architecture supports explainability overlays
- **📈 Visualization** — Training curves, ROC curves, and confusion matrix plots

---

## 🏗️ Model Architecture

```
Input (224×224 RGB Image)
        │
        ▼
MobileNetV2 (ImageNet pretrained, frozen base)
        │
        ▼
GlobalAveragePooling2D
        │
        ▼
Dense(128, ReLU) → Dropout(0.3)
        │
        ▼
Dense(1, Sigmoid) → Binary Output
        │
   Benign / Malignant
```

| Setting | Value |
|---|---|
| Base Model | MobileNetV2 |
| Input Size | 224 × 224 |
| Batch Size | 32 |
| Loss Function | Binary Cross-Entropy |
| Optimizer | Adam |
| Data Augmentation | Flip, Rotation, Zoom, Brightness |

---

## 📊 Performance Metrics

The pipeline evaluates with a full suite of clinical-grade metrics:

| Metric | Description |
|---|---|
| Accuracy | Overall correct predictions |
| Precision | Low false positive rate |
| Recall (Sensitivity) | Low false negative rate (critical for cancer) |
| F1-Score | Harmonic mean of precision & recall |
| AUC-ROC | Area under the ROC curve |

---

## 🛠️ Setup & Installation

### Prerequisites
- Python 3.10+
- TensorFlow 2.x with GPU support (optional but recommended)
- ISIC dataset or custom dermoscopic dataset

### Install

```bash
# 1. Clone the repository
git clone https://github.com/maazjadoon/melanoma-detection.git
cd melanoma-detection

# 2. Create a virtual environment
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # Linux/macOS

# 3. Install dependencies
pip install tensorflow opencv-python scikit-learn matplotlib seaborn flask numpy
```

### Dataset Structure

Organize your dataset as follows:
```
data/
├── train/
│   ├── benign/
│   │   └── *.jpg
│   └── malignant/
│       └── *.jpg
└── val/
    ├── benign/
    └── malignant/
```

> 💡 Download the [ISIC 2020 Dataset](https://challenge2020.isic-archive.com/) or use any dermoscopic image dataset.

---

## 🚀 Usage

### Train the Model

```bash
python melanoma_pipeline.py
```

This will:
1. Load and preprocess the dataset with augmentation
2. Fine-tune MobileNetV2 on your data
3. Evaluate on the validation set with full metrics
4. Save the trained model as `melanoma_model.h5`
5. Generate ROC curve and confusion matrix plots

### Run the Web App

```bash
cd flask_app
python app.py
```

Open `http://localhost:5000`, upload a skin lesion image, and get a prediction.

---

## 📦 Project Structure

```
melanoma-detection/
├── melanoma_pipeline.py    # Full training + evaluation pipeline
├── test.py                 # Model testing script
├── flask_app/
│   ├── app.py              # Flask prediction web server
│   ├── static/style.css    # Frontend styling
│   └── templates/
│       ├── base.html
│       ├── index.html      # Upload interface
│       └── result.html     # Prediction result page
├── Report_Outline.md       # Project report structure
└── .gitignore
```

---

## ⚠️ Disclaimer

This tool is for **research and educational purposes only**. It is not a substitute for professional medical diagnosis. Always consult a qualified dermatologist for medical decisions.

---

## 👤 Author

**Muhammad Maaz Jadoon**
- GitHub: [@maazjadoon](https://github.com/maazjadoon)
- Email: mohazjadoon@gmail.com
- University: PAF-IAST, B.S. Artificial Intelligence (2023–2027)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
