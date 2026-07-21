# 👁️ FundusAI: Retinal Disease Classification Framework

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)
![FastAPI](https://img.shields.io/badge/FastAPI-0.95%2B-green)
![Streamlit](https://img.shields.io/badge/Streamlit-1.22%2B-FF4B4B)
![License](https://img.shields.io/badge/License-MIT-yellow)

An industry-grade, research-ready PyTorch 2.x deep learning workspace for multi-class retinal disease classification on the Kaggle dataset **`linchundan/fundusimage1000`** (39 disease classes).

---

## 🌟 Key Features

- **Multi-Backbone Support**: Seamlessly switch between `EfficientNet-B0` (Default), `ResNet18`, `ResNet50`, `DenseNet121`, and `MobileNetV3`.
- **PyTorch 2.x Performance**: Supports `torch.compile(model)` for hardware-accelerated execution.
- **Handling Imbalance**: Integrated `WeightedRandomSampler` based on inverse class frequencies to handle severe class imbalance (16–228 images per class).
- **Stratified K-Fold CV**: Supports 5-Fold cross-validation (`--kfold 5`) alongside standard 70/15/15 stratified train/val/test split.
- **Medical Explainability**: Built-in **Grad-CAM** and **Grad-CAM++** visual heatmap generation for interpretability (`src/gradcam.py`).
- **Web & REST API**:
  - **FastAPI Backend**: `POST /predict` returning JSON diagnoses and confidence percentages.
  - **Streamlit Dashboard**: Interactive UI for fundus image uploads, top-5 prediction charts, and side-by-side Grad-CAM visualizations.
- **Optuna Tuning Engine**: Automated hyperparameter search for learning rate, batch size, weight decay, and dropout.
- **Deployment Exporters**: Export trained models to **ONNX** (`models/model.onnx`) and **TorchScript JIT** (`models/model.pt`).
- **Comprehensive Logging & Benchmarking**: TensorBoard event logs, CSV history (`history.csv`), JSON metrics, GPU memory & throughput metrics (`images/sec`, ETA).
- **Production Containerization**: Complete `Dockerfile` and `docker-compose.yml` configurations.

---

## 📁 Directory Structure

```text
FundusAI/
├── .vscode/                   # VS Code Launch Configurations & Tasks
│   ├── launch.json
│   └── tasks.json
├── api/                       # FastAPI Server Endpoint (POST /predict)
│   ├── __init__.py
│   └── app.py
├── dataset/                   # Retinal fundus image folder (39 disease subdirectories)
├── models/                    # Model weights & metadata
│   ├── best_model.pth
│   ├── last_model.pth
│   ├── class_names.json
│   └── preprocessing.json
├── outputs/                   # Training metrics & visual output artifacts
│   ├── confusion_matrix/
│   ├── checkpoints/
│   ├── plots/
│   └── logs/
├── src/                       # Core PyTorch source code
│   ├── __init__.py
│   ├── config.py              # Environment variable & Path configuration
│   ├── augmentations.py       # Data augmentation pipelines
│   ├── dataset.py            # Corruption cleaner, WeightedRandomSampler & K-Fold splitters
│   ├── model.py              # Architecture factory & PyTorch 2.x compilation
│   ├── utils.py              # GPU info, throughput counters, plot generators
│   ├── gradcam.py            # Grad-CAM / Grad-CAM++ medical heatmap overlay generator
│   ├── train.py              # Training loop with AMP, Early Stopping, TensorBoard
│   ├── evaluate.py           # Test set evaluator & metric reporter
│   ├── predict.py            # Single-image CLI inference tool
│   ├── tune.py               # Optuna hyperparameter optimizer
│   ├── export_onnx.py        # ONNX model converter
│   └── export_torchscript.py # TorchScript model converter
├── tests/                     # PyTest Unit Testing Suite
│   ├── test_dataset.py
│   ├── test_model.py
│   ├── test_train.py
│   └── test_predict.py
├── notebooks/
│   └── EDA.ipynb              # Exploratory Data Analysis Jupyter Notebook
├── app.py                     # Streamlit Web Application
├── main.py                    # Master CLI Entrypoint
├── setup.py                   # Package installer (`pip install -e .`)
├── requirements.txt           # Environment dependencies
├── .env                       # Configurable parameters
├── Dockerfile                 # Production Docker container
├── docker-compose.yml         # Container orchestrator
└── README.md
```

---

## 🚀 Quick Start Guide

### 1. Installation

Clone the repository and install requirements in your virtual environment:

```bash
git clone https://github.com/your-username/FundusAI.git
cd FundusAI

# Create virtual environment
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install dependencies and local package
pip install -r requirements.txt
pip install -e .
```

### 2. Download Dataset

Download the Kaggle dataset:
**Dataset Name**: [`linchundan/fundusimage1000`](https://www.kaggle.com/datasets/linchundan/fundusimage1000)

Place the class subdirectories directly into the `dataset/` folder:

```text
dataset/
├── Normal/
├── DR2/
├── Glaucoma/
└── ... (39 subfolders)
```

---

## 🏋️ Training the Model

### Standard Training (Single Command CLI)

```bash
python main.py --mode train
```

### 5-Fold Cross Validation Mode

```bash
python main.py --mode train --kfold 5
```

### Hyperparameter Search with Optuna

```bash
python main.py --mode tune --trials 15
```

---

## 📊 Evaluation & Inference

### 1. Model Evaluation (Test Set)

```bash
python main.py --mode evaluate
```

Generates:
- `outputs/plots/training_curves.png`
- `outputs/confusion_matrix/confusion_matrix.png`
- `outputs/plots/roc_curves.png`
- `outputs/logs/metrics.json`
- `outputs/logs/classification_report.txt`

### 2. Single Image Inference CLI

```bash
python predict.py --image dataset/Normal/sample_001.jpg
```

---

## 🌐 Serving & Web Dashboard

### Streamlit Interactive Web App

Launch the web visualizer to test image uploads with Grad-CAM overlays:

```bash
streamlit run app.py
```

Access at `http://localhost:8501`.

### FastAPI REST Server

Launch the REST service:

```bash
uvicorn api.app:app --reload --port 8000
```

#### Test `/predict` endpoint:

```bash
curl -X POST "http://localhost:8000/predict" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@dataset/Normal/sample_001.jpg"
```

---

## 🐳 Docker Deployment

To build and run both the API and Streamlit application in containers:

```bash
docker-compose up --build
```

- **Streamlit Web App**: `http://localhost:8501`
- **FastAPI Endpoint**: `http://localhost:8000`

---

## 🔬 Unit Testing Suite

Run PyTest to verify dataset loading, model forward passes, training steps, and inference:

```bash
pytest tests/
```

---

## 🛠️ VS Code Integration

Simply open the project folder in **Visual Studio Code**:
1. Press `F5` or go to **Run & Debug** to launch:
   - `FundusAI: Train Model`
   - `FundusAI: Evaluate Model`
   - `FundusAI: Run Streamlit Web App`
   - `FundusAI: Run FastAPI Server`
2. Open **Terminal -> Run Task** to run PyTest, start TensorBoard, or export models.

---

## 🔮 Future Improvements

- Add Vision Transformer (ViT / Swin) backbones.
- Integrate active learning and automated multi-label annotation.
- Deploy to AWS SageMaker / GCP AI Platform with CI/CD GitHub Actions pipeline.

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for details.
