"""
Model evaluation utilities: computes Accuracy / Precision / Recall / F1 /
ROC-AUC / Confusion Matrix on a held-out DataLoader, and produces the
associated plots (accuracy curve, loss curve, confusion matrix, ROC curve).
"""

import os
import json
import logging

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")  # headless backend, safe for a Flask/server process
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix
)

import config

logger = logging.getLogger(__name__)


@torch.no_grad()
def run_inference_on_loader(model, loader, device=config.DEVICE):
    """Returns (y_true, y_pred, y_prob_positive) numpy arrays.

    y_prob_positive is the softmax probability of class index 0
    (Parasitized), used as the "positive" class for ROC-AUC.
    """
    model.eval()
    y_true, y_pred, y_prob = [], [], []

    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)
        preds = torch.argmax(probs, dim=1)

        y_true.extend(labels.numpy().tolist())
        y_pred.extend(preds.cpu().numpy().tolist())
        y_prob.extend(probs[:, 0].cpu().numpy().tolist())

    return np.array(y_true), np.array(y_pred), np.array(y_prob)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob_positive: np.ndarray) -> dict:
    """Positive class = index 0 = 'Parasitized' (see config.CLASS_NAMES)."""
    pos_label = 0
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=pos_label, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=pos_label, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0),
    }
    try:
        # roc_auc_score expects the score for the label treated as "1";
        # since our positive class is index 0, invert the label vector.
        y_true_binary = (y_true == pos_label).astype(int)
        metrics["roc_auc"] = roc_auc_score(y_true_binary, y_prob_positive)
    except ValueError:
        metrics["roc_auc"] = float("nan")

    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
    return metrics


def plot_confusion_matrix(cm, class_names, save_path):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")

    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_roc_curve(y_true, y_prob_positive, save_path):
    y_true_binary = (y_true == 0).astype(int)
    fpr, tpr, _ = roc_curve(y_true_binary, y_prob_positive)
    auc = roc_auc_score(y_true_binary, y_prob_positive)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"ROC curve (AUC = {auc:.3f})", color="#1b4965")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_training_curves(history: dict, accuracy_path: str, loss_path: str):
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, history["train_acc"], label="Train Accuracy", color="#1b4965")
    ax.plot(epochs, history["val_acc"], label="Validation Accuracy", color="#e07a5f")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(accuracy_path, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, history["train_loss"], label="Train Loss", color="#1b4965")
    ax.plot(epochs, history["val_loss"], label="Validation Loss", color="#e07a5f")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Loss Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(loss_path, dpi=150)
    plt.close(fig)


def evaluate_and_report(model, test_loader, class_names=config.CLASS_NAMES,
                         plots_dir: str = config.PLOTS_FOLDER) -> dict:
    """Runs full evaluation on the test set and saves plots + a JSON summary."""
    os.makedirs(plots_dir, exist_ok=True)

    y_true, y_pred, y_prob = run_inference_on_loader(model, test_loader)
    metrics = compute_metrics(y_true, y_pred, y_prob)

    cm = np.array(metrics["confusion_matrix"])
    plot_confusion_matrix(cm, class_names, os.path.join(plots_dir, "confusion_matrix.png"))
    plot_roc_curve(y_true, y_prob, os.path.join(plots_dir, "roc_curve.png"))

    with open(os.path.join(plots_dir, "test_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info("Test metrics: %s", {k: v for k, v in metrics.items() if k != "confusion_matrix"})
    return metrics
