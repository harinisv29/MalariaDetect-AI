"""
Single-image inference pipeline used by the Flask application.

Loads the trained model once at process startup (see `get_model()`) and
exposes `predict_image()` which returns the classification result plus
Grad-CAM heatmap / overlay images saved to disk.
"""

import os
import uuid
import logging
from datetime import datetime

import numpy as np
import torch
from PIL import Image

import config
from models.model import load_trained_model
from training.dataset import get_eval_transforms
from gradcam.gradcam import generate_gradcam_visualisation

logger = logging.getLogger(__name__)

_model = None
_transform = get_eval_transforms()


def get_model():
    """Lazily loads (and caches) the trained model as a process-wide singleton."""
    global _model
    if _model is None:
        logger.info("Loading model into memory...")
        _model = load_trained_model()
        logger.info("Model ready on device: %s", config.DEVICE)
    return _model


def preprocess_image(image_path: str):
    """Returns (input_tensor[1,3,224,224], original_rgb_uint8_array)."""
    image = Image.open(image_path).convert("RGB")
    original_rgb = np.array(image)
    tensor = _transform(image).unsqueeze(0)
    return tensor, original_rgb


def predict_image(image_path: str, save_id: str = None) -> dict:
    """
    Runs the full pipeline: preprocess -> classify -> Grad-CAM -> save outputs.

    Returns a dict with all fields needed to render the result page / JSON API:
        prediction, confidence, status, risk_level, probabilities,
        heatmap_path, overlay_path (paths are relative to the static/ folder)
    """
    model = get_model()
    save_id = save_id or uuid.uuid4().hex

    input_tensor, original_rgb = preprocess_image(image_path)
    input_tensor = input_tensor.to(config.DEVICE)

    result = generate_gradcam_visualisation(model, input_tensor, original_rgb)
    class_idx = result["class_idx"]
    probs = result["probs"]

    predicted_class = config.CLASS_NAMES[class_idx]
    confidence = float(probs[class_idx]) * 100.0

    is_uncertain = float(probs[class_idx]) < config.CONFIDENCE_THRESHOLD

    status = config.REVIEW_STATUS_MESSAGE if is_uncertain else config.STATUS_MESSAGES[predicted_class]
    risk_level = config.REVIEW_RISK_LEVEL if is_uncertain else config.RISK_LEVELS[predicted_class]

    heatmap_filename = f"{save_id}_heatmap.png"
    overlay_filename = f"{save_id}_overlay.png"
    heatmap_path = os.path.join(config.GRADCAM_FOLDER, heatmap_filename)
    overlay_path = os.path.join(config.GRADCAM_FOLDER, overlay_filename)

    Image.fromarray(result["heatmap"]).save(heatmap_path)
    Image.fromarray(result["overlay"]).save(overlay_path)

    response = {
        "prediction": predicted_class,
        "confidence": round(confidence, 2),
        "status": status,
        "risk_level": risk_level,
        "is_uncertain": is_uncertain,
        "probabilities": {
            config.CLASS_NAMES[i]: round(float(probs[i]) * 100.0, 2)
            for i in range(len(config.CLASS_NAMES))
        },
        "heatmap_url": f"gradcam/{heatmap_filename}",
        "overlay_url": f"gradcam/{overlay_filename}",
        "prediction_time": datetime.now().isoformat(timespec="seconds"),
    }

    logger.info("Prediction complete: %s (%.2f%% confidence)", predicted_class, confidence)
    return response
