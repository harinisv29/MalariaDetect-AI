"""
Central configuration for the Malaria Detection application.
All paths, hyperparameters and constants live here so that training,
inference and the Flask app stay in sync.
"""

import os
import torch

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATASET_DIR = os.path.join(DATA_DIR, "cell_images")   # NIH dataset root
SPLIT_DIR = os.path.join(DATA_DIR, "splits")              # train/val/test symlink-free copies

SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
BEST_MODEL_PATH = os.path.join(SAVED_MODELS_DIR, "best_model.pth")
CHECKPOINT_PATH = os.path.join(SAVED_MODELS_DIR, "checkpoint.pth")
HISTORY_PATH = os.path.join(SAVED_MODELS_DIR, "training_history.json")

STATIC_DIR = os.path.join(BASE_DIR, "static")
UPLOAD_FOLDER = os.path.join(STATIC_DIR, "uploads")
RESULTS_FOLDER = os.path.join(STATIC_DIR, "results")
GRADCAM_FOLDER = os.path.join(STATIC_DIR, "gradcam")
REPORTS_FOLDER = os.path.join(STATIC_DIR, "reports")
PLOTS_FOLDER = os.path.join(STATIC_DIR, "results", "plots")

LOG_DIR = os.path.join(BASE_DIR, "logs")
LOG_FILE = os.path.join(LOG_DIR, "app.log")

for d in [SAVED_MODELS_DIR, UPLOAD_FOLDER, RESULTS_FOLDER, GRADCAM_FOLDER,
          REPORTS_FOLDER, PLOTS_FOLDER, LOG_DIR, DATA_DIR]:
    os.makedirs(d, exist_ok=True)

# ----------------------------------------------------------------------------
# Dataset / classes
# ----------------------------------------------------------------------------
CLASS_NAMES = ["Parasitized", "Uninfected"]
NUM_CLASSES = len(CLASS_NAMES)

TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

# ----------------------------------------------------------------------------
# Image / preprocessing
# ----------------------------------------------------------------------------
IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ----------------------------------------------------------------------------
# Training hyperparameters
# ----------------------------------------------------------------------------
BATCH_SIZE = 32
NUM_WORKERS = 4
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
NUM_EPOCHS = 30
FREEZE_EPOCHS = 5          # epochs during which the backbone stays frozen
EARLY_STOPPING_PATIENCE = 7
DROPOUT_RATE = 0.3
LR_SCHEDULER_PATIENCE = 3
LR_SCHEDULER_FACTOR = 0.5
SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------------------------------------------------------------
# Inference
# ----------------------------------------------------------------------------
CONFIDENCE_THRESHOLD = 0.85   # below this, prediction is flagged "uncertain" / needs manual review
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "tif", "tiff"}
MAX_CONTENT_LENGTH = 8 * 1024 * 1024  # 8 MB max upload size

RISK_LEVELS = {
    "Parasitized": "High",
    "Uninfected": "Low",
}

STATUS_MESSAGES = {
    "Parasitized": "Malaria Parasite Detected",
    "Uninfected": "Healthy Blood Cell",
}

# Overrides applied when confidence falls below CONFIDENCE_THRESHOLD, regardless
# of predicted class - a low-confidence "Uninfected" call is not safe to treat
# as low risk in a diagnostic-support tool.
REVIEW_STATUS_MESSAGE = "Uncertain — Manual Review Required"
REVIEW_RISK_LEVEL = "Review Required"

# ----------------------------------------------------------------------------
# Flask
# ----------------------------------------------------------------------------
SECRET_KEY = os.environ.get("MALARIA_APP_SECRET_KEY", "dev-secret-key-change-in-production")
DISCLAIMER = ("This AI model is intended only as a decision-support tool and "
              "should not replace professional medical diagnosis.")
