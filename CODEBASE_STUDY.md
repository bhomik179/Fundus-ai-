# FundusAI - Comprehensive Codebase & Architecture Study Guide

This document provides a complete overview of the **FundusAI** project structure, architecture, hyperparameters, and source code. You can upload or copy-paste this file into Claude to request an in-depth code review, architectural evaluation, research paper writing, or enhancement recommendations.

---

## 📌 Project Overview
- **Project Name**: FundusAI - Retinal Image Classification & Clinical Decision-Support Suite
- **Dataset**: Kaggle `linchundan/fundusimage1000` (39 Retinal Disease Classes)
- **Frameworks**: PyTorch 2.x, torchvision, Streamlit, FastAPI, ReportLab, Optuna, Scikit-Learn, OpenCV
- **Primary Model**: EfficientNet-B0 (with support for ResNet18, ResNet50, DenseNet121, MobileNetV3)
- **Imbalance Handling**: Inverse class frequency `WeightedRandomSampler`
- **Explainability**: Grad-CAM & Grad-CAM++ activation heatmaps

---

## 📁 Repository Structure

```text
FundusAI/
├── app.py                      # Main Streamlit Entry Point (Glassmorphism Theme)
├── ui/
│   ├── patient_panel.py        # Patient Information & Examination Metadata UI
│   ├── prediction_panel.py     # Inference Control, Latency, Top-5 Chart & Grad-CAM UI
│   ├── dashboard.py            # Clinical Analytics Dashboard (KPIs, GPU, Trends)
│   ├── history_panel.py        # SQLite Scan History Log & CSV Exporter UI
│   └── report_panel.py         # PDF Diagnostic Reports Archive Viewer UI
├── services/
│   ├── inference.py            # Cached Model Loader (@st.cache_resource) & Latency Timer
│   ├── database.py             # SQLite CRUD Operations (database/history.db)
│   ├── clinical_summary.py     # Medical Decision-Support Text & Threshold Classifier
│   └── report_generator.py     # ReportLab PDF Clinical Report Generator
├── src/
│   ├── config.py              # Centralized dataclass & .env configuration
│   ├── augmentations.py       # Data Augmentation Pipelines (Train vs Val/Test)
│   ├── dataset.py            # ImageFolder, Corruption Checker & Stratified K-Fold
│   ├── model.py              # PyTorch Model Factory & PyTorch 2.x torch.compile
│   ├── utils.py              # GPU Benchmark Timer, Metrics & Plot Generators
│   ├── gradcam.py            # Grad-CAM & Grad-CAM++ Medical Heatmap Engine
│   ├── train.py              # AMP Mixed Precision Training Engine
│   ├── evaluate.py           # Test Set Metrics, Confusion Matrix & ROC Curves
│   ├── predict.py            # Single-Image CLI Predictor
│   ├── tune.py               # Optuna Hyperparameter Optimizer
│   ├── export_onnx.py        # ONNX Model Converter
│   └── export_torchscript.py # TorchScript JIT Converter
├── api/
│   └── app.py                # FastAPI REST Server (POST /predict)
├── database/
│   └── history.db            # SQLite Database
├── reports/                  # Generated PDF Diagnostic Reports
├── tests/                    # PyTest Unit Testing Suite
├── requirements.txt          # Dependencies
├── Dockerfile                # Production Container Definition
├── docker-compose.yml        # Docker Multi-Container Configuration
└── README.md                 # Complete User Guide
```

---

## 🔬 Core Hyperparameters & Training Settings

- **Image Size**: `(224, 224)`
- **Batch Size**: `16`
- **Epochs**: `25`
- **Optimizer**: Adam (`learning_rate=1e-4`, `weight_decay=1e-4`)
- **Loss Function**: `CrossEntropyLoss`
- **Scheduler**: `ReduceLROnPlateau` (factor=0.5, patience=3)
- **Early Stopping**: Patience = 7 epochs
- **Mixed Precision**: Enabled (`torch.cuda.amp`)
- **Augmentations**: Random Horizontal Flip, Random Rotation (15°), Random Affine, Random Resized Crop, Color Jitter, Random Perspective.

---

## 💡 Prompt Template to Use with Claude

Copy and paste the prompt below along with this file into Claude:

```text
Hi Claude! I am developing a medical AI project named FundusAI for 39-class retinal disease classification using PyTorch 2.x and Streamlit.

Please analyze the attached CODEBASE_STUDY.md file and provide a detailed study covering:
1. Architectural evaluation of the deep learning pipeline (transfer learning, weighted sampling, AMP, PyTorch 2.x features).
2. Assessment of clinical decision-support features (Grad-CAM, threshold confidence levels, SQLite history, PDF reports).
3. Suggestions for medical AI improvements (e.g., Vision Transformers, multi-label classification, active learning, deployment optimizations).
4. Outline for a scientific research paper based on this project structure.
```
