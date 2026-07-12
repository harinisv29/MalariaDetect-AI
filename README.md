# MalariaDetect AI

AI-powered malaria detection from microscopic blood smear images, built with
**Python, PyTorch, Flask, HTML, CSS and JavaScript** (no React / Django /
Streamlit). Classifies a single-cell image as **Parasitized** or
**Uninfected**, and explains the decision with a **Grad-CAM** heatmap.

## Features

- EfficientNet-B3 transfer learning (ImageNet pretrained backbone + custom head)
- Heavy data augmentation pipeline (flips, rotation, color jitter, affine, crop)
- Two-stage training: frozen backbone warm-up, then full fine-tuning
- AdamW + ReduceLROnPlateau + early stopping + best-model checkpointing + resume
- Full evaluation suite: Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix
- Grad-CAM explainability with heatmap + overlay generation
- Flask REST API (`/api/predict`) with drag-and-drop web UI
- Downloadable PDF report per prediction
- Responsive UI with dark/light theme toggle
- Input validation, file-type/size checks, structured logging, error handling

## Project Structure

```
malaria_detection_app/
├── app.py                     # Flask application (routes/API)
├── config.py                  # Central configuration (paths, hyperparameters)
├── requirements.txt
├── models/
│   └── model.py                # EfficientNet-B3 model definition
├── training/
│   ├── dataset.py               # Dataset split + augmentation + DataLoaders
│   ├── train.py                  # Training loop (two-stage, early stopping, resume)
│   └── evaluate.py               # Metrics + plots (ROC, confusion matrix, curves)
├── inference/
│   └── predict.py                # Single-image inference pipeline
├── gradcam/
│   └── gradcam.py                 # Grad-CAM implementation
├── utils/
│   ├── logger.py                  # Logging configuration
│   ├── validators.py              # Upload validation
│   └── report.py                  # PDF report generation
├── templates/                   # Jinja2 HTML templates
├── static/
│   ├── css/style.css              # Responsive styling + theming
│   ├── js/                        # theme.js, upload.js, result.js
│   ├── uploads/                    # Uploaded images (runtime)
│   ├── gradcam/                    # Generated heatmaps/overlays (runtime)
│   ├── reports/                    # Generated PDF reports (runtime)
│   └── results/plots/               # Training/evaluation plots (runtime)
├── saved_models/                # best_model.pth, checkpoint.pth, history (runtime)
├── data/cell_images/             # NIH dataset goes here (see below)
└── logs/                        # Rotating application logs
```

## 1. Installation

```bash
cd malaria_detection_app
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS/Linux

pip install -r requirements.txt
```

Requires Python 3.9+. A CUDA-capable GPU is strongly recommended for training
(inference runs fine on CPU too).

## 2. Dataset Preparation

Download the **NIH Malaria Cell Images Dataset** (a.k.a. "cell_images.zip")
from the NIH / NLM website or Kaggle, and extract it so the layout matches:

```
malaria_detection_app/data/cell_images/
    Parasitized/
        C33P1thinF_IMG_20150619_114756a_cell_179.png
        ...
    Uninfected/
        C1_thinF_IMG_20150604_104919_cell_9.png
        ...
```

No manual train/val/test split is needed — `training/dataset.py` performs a
deterministic **70/15/15** stratified split at runtime (seeded, so the split
is reproducible across training runs).

## 3. Training

```bash
python -m training.train
```

Optional flags:

```bash
python -m training.train --epochs 30 --batch-size 32 --lr 1e-4 --freeze-epochs 5
python -m training.train --resume          # resume from saved_models/checkpoint.pth
```

During training you'll see, every epoch:

```
Epoch  4/30 | Train Loss: 0.1123 Acc: 0.9614 | Val Loss: 0.0981 Acc: 0.9678 | LR: 1.00e-04 | 42.3s
```

Artifacts produced:

- `saved_models/best_model.pth` — best checkpoint by validation loss
- `saved_models/checkpoint.pth` — latest checkpoint (used by `--resume`)
- `saved_models/training_history.json` — per-epoch loss/accuracy history
- `static/results/plots/accuracy_curve.png`, `loss_curve.png`
- `static/results/plots/confusion_matrix.png`, `roc_curve.png`
- `static/results/plots/test_metrics.json` — final test-set metrics

Training automatically stops early if validation loss does not improve for
`EARLY_STOPPING_PATIENCE` (default 7) consecutive epochs.

## 4. Testing / Evaluation

Evaluation on the held-out test split runs automatically at the end of
`training/train.py`. To re-run evaluation only (e.g. after retraining),
you can call it directly:

```bash
python -c "
from training.dataset import get_dataloaders
from training.evaluate import evaluate_and_report
from models.model import load_trained_model
_, _, test_loader = get_dataloaders()
model = load_trained_model()
print(evaluate_and_report(model, test_loader))
"
```

## 5. Running the Web Application

```bash
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

> If no trained model is found at `saved_models/best_model.pth`, the app
> still starts (serving an ImageNet-initialised network) and logs a warning —
> useful for verifying the full UI/API flow before training completes, but
> predictions are not clinically meaningful until you've trained the model.

### Pages

| Route          | Description                                      |
|----------------|---------------------------------------------------|
| `/`            | Home                                               |
| `/about`       | About Malaria (educational)                        |
| `/upload`      | Drag-and-drop upload + live prediction              |
| `/result/<id>` | Prediction result, confidence, Grad-CAM images       |
| `/model-info`  | Architecture, training curves, test metrics          |
| `/history`     | Recent predictions (session-based)                    |

### API

`POST /api/predict` — multipart form field `image`; returns JSON:

```json
{
  "success": true,
  "prediction": "Parasitized",
  "confidence": 98.73,
  "status": "Malaria Parasite Detected",
  "risk_level": "High",
  "probabilities": {"Parasitized": 98.73, "Uninfected": 1.27},
  "heatmap_url": "gradcam/<id>_heatmap.png",
  "overlay_url": "gradcam/<id>_overlay.png",
  "result_url": "/result/<id>"
}
```

`GET /download/<result_id>` — downloads a PDF report for a past prediction.

## 6. Deployment Notes

- Use a production WSGI server (e.g. `waitress` on Windows, `gunicorn` on
  Linux) instead of `app.run(debug=True)`.
- Set `MALARIA_APP_SECRET_KEY` as an environment variable in production.
- The in-memory `_RESULTS_STORE` in `app.py` is process-local; for a
  multi-worker deployment, back it with a database or shared cache (e.g.
  Redis) so `/result/<id>` and `/download/<id>` work across workers.
- Ensure `static/uploads`, `static/gradcam` and `static/reports` are
  writable by the application process.

## Disclaimer

This AI model is intended only as a decision-support tool and should not
replace professional medical diagnosis.
