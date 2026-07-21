"""
FastAPI REST Service for FundusAI Retinal Disease Prediction.
Exposes POST /predict endpoint returning JSON predictions and confidence scores.
"""

import io
import json
import logging
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import torch
import torch.nn.functional as F

from src.config import config
from src.augmentations import get_val_transforms
from src.model import create_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="FundusAI Retinal Inference API",
    description="Production REST API for deep learning retinal disease classification",
    version="1.0.0",
)

# Enable CORS for web apps
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for cached model
MODEL = None
CLASS_NAMES = {}
PREPROC_META = {}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@app.on_event("startup")
def load_inference_artifacts():
    """Loads model weights and metadata into memory during application startup."""
    global MODEL, CLASS_NAMES, PREPROC_META

    models_dir = config.models_dir
    model_path = models_dir / "best_model.pth"
    class_names_path = models_dir / "class_names.json"
    preprocessing_path = models_dir / "preprocessing.json"

    if class_names_path.exists():
        with open(class_names_path, "r", encoding="utf-8") as f:
            CLASS_NAMES = json.load(f)
    else:
        CLASS_NAMES = {str(i): f"Class_{i}" for i in range(39)}

    num_classes = len(CLASS_NAMES)

    if preprocessing_path.exists():
        with open(preprocessing_path, "r", encoding="utf-8") as f:
            PREPROC_META = json.load(f)
            model_name = PREPROC_META.get("model_name", config.model_name)
    else:
        model_name = config.model_name

    if model_path.exists():
        logger.info(f"Loading trained model '{model_name}' from '{model_path}' onto {DEVICE}...")
        MODEL = create_model(model_name=model_name, num_classes=num_classes).to(DEVICE)
        checkpoint = torch.load(model_path, map_location=DEVICE)
        MODEL.load_state_dict(checkpoint["model_state_dict"])
        MODEL.eval()
        logger.info("Model loaded successfully.")
    else:
        logger.warning(f"Weights file '{model_path}' missing. API will raise error on /predict calls.")


@app.get("/")
def root():
    return {
        "service": "FundusAI Retinal API",
        "status": "running",
        "endpoints": ["/health", "/predict"],
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": MODEL is not None,
        "device": str(DEVICE),
        "num_classes": len(CLASS_NAMES),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Inference endpoint accepting fundus image file upload.

    Returns:
        JSON response with top prediction and confidence.
    """
    if MODEL is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Please train the model and save best_model.pth first.",
        )

    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File uploaded must be an image format.")

    try:
        contents = await file.read()
        raw_img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image format: {e}")

    # Transform image
    transform = get_val_transforms(image_size=config.image_size)
    input_tensor = transform(raw_img).unsqueeze(0).to(DEVICE)

    # Forward pass
    with torch.no_grad():
        logits = MODEL(input_tensor)
        probs = F.softmax(logits, dim=1)[0]

    top5_probs, top5_indices = torch.topk(probs, k=min(5, len(CLASS_NAMES)))

    top_idx = int(top5_indices[0].item())
    top_confidence = round(float(top5_probs[0].item()) * 100.0, 2)
    top_prediction = CLASS_NAMES.get(str(top_idx), f"Class_{top_idx}")

    top5_list = []
    for p, idx in zip(top5_probs, top5_indices):
        c_idx = int(idx.item())
        top5_list.append(
            {
                "disease": CLASS_NAMES.get(str(c_idx), f"Class_{c_idx}"),
                "confidence": round(float(p.item()) * 100.0, 2),
            }
        )

    return {
        "prediction": top_prediction,
        "confidence": top_confidence,
        "top5_predictions": top5_list,
    }
