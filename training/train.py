"""
Training entry point for the malaria detection model.

Usage:
    python -m training.train                 # fresh training run
    python -m training.train --resume         # resume from checkpoint.pth
    python -m training.train --epochs 25 --batch-size 32

Implements:
    - Two-stage transfer learning (frozen backbone -> full fine-tune)
    - AdamW optimiser, CrossEntropyLoss, ReduceLROnPlateau scheduler
    - Early stopping on validation loss
    - Best-model checkpointing + resumable training state
    - Per-epoch console logging of loss/accuracy for train & val
"""

import os
import sys
import json
import time
import argparse
import logging

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from models.model import build_model
from training.dataset import get_dataloaders
from training.evaluate import evaluate_and_report, plot_training_curves
from utils.logger import setup_logging

logger = setup_logging(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Train the malaria detection model.")
    parser.add_argument("--data-dir", default=config.RAW_DATASET_DIR)
    parser.add_argument("--epochs", type=int, default=config.NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--freeze-epochs", type=int, default=config.FREEZE_EPOCHS)
    parser.add_argument("--patience", type=int, default=config.EARLY_STOPPING_PATIENCE)
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint.pth")
    return parser.parse_args()


def run_epoch(model, loader, criterion, optimizer=None, device=config.DEVICE):
    """Runs one epoch. If optimizer is provided, trains; otherwise evaluates."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    running_loss, running_correct, total = 0.0, 0, 0

    torch.set_grad_enabled(is_train)
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        if is_train:
            optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        if is_train:
            loss.backward()
            optimizer.step()

        preds = torch.argmax(outputs, dim=1)
        running_loss += loss.item() * images.size(0)
        running_correct += (preds == labels).sum().item()
        total += images.size(0)

    torch.set_grad_enabled(True)
    return running_loss / total, running_correct / total


def save_checkpoint(path, model, optimizer, scheduler, epoch, history, best_val_loss):
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "history": history,
        "best_val_loss": best_val_loss,
    }, path)


def main():
    args = parse_args()
    torch.manual_seed(config.SEED)

    logger.info("Using device: %s", config.DEVICE)
    logger.info("Loading dataset from %s", args.data_dir)
    train_loader, val_loader, test_loader = get_dataloaders(
        raw_dir=args.data_dir, batch_size=args.batch_size
    )
    logger.info("Train batches: %d | Val batches: %d | Test batches: %d",
                len(train_loader), len(val_loader), len(test_loader))

    start_epoch = 0
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    # Stage 1: freeze backbone, train classifier head only
    model = build_model(pretrained=True, freeze=(args.freeze_epochs > 0))
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                       lr=args.lr, weight_decay=config.WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode="min",
                                   factor=config.LR_SCHEDULER_FACTOR,
                                   patience=config.LR_SCHEDULER_PATIENCE)

    if args.resume and os.path.isfile(config.CHECKPOINT_PATH):
        logger.info("Resuming training from %s", config.CHECKPOINT_PATH)
        checkpoint = torch.load(config.CHECKPOINT_PATH, map_location=config.DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_val_loss = checkpoint["best_val_loss"]
        history = checkpoint["history"]

    for epoch in range(start_epoch, args.epochs):
        # Unfreeze the backbone for full fine-tuning once the freeze phase ends.
        if epoch == args.freeze_epochs:
            model.unfreeze_backbone()
            optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=config.WEIGHT_DECAY)
            scheduler = ReduceLROnPlateau(optimizer, mode="min",
                                           factor=config.LR_SCHEDULER_FACTOR,
                                           patience=config.LR_SCHEDULER_PATIENCE)

        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer=None)
        scheduler.step(val_loss)
        elapsed = time.time() - t0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        current_lr = optimizer.param_groups[0]["lr"]
        logger.info(
            "Epoch %2d/%2d | Train Loss: %.4f Acc: %.4f | Val Loss: %.4f Acc: %.4f | LR: %.2e | %.1fs",
            epoch + 1, args.epochs, train_loss, train_acc, val_loss, val_acc, current_lr, elapsed
        )

        save_checkpoint(config.CHECKPOINT_PATH, model, optimizer, scheduler,
                         epoch, history, best_val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save({"model_state_dict": model.state_dict()}, config.BEST_MODEL_PATH)
            logger.info("New best model saved (val_loss=%.4f)", val_loss)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                logger.info("Early stopping triggered after %d epochs without improvement.",
                            args.patience)
                break

    with open(config.HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=2)

    plot_training_curves(
        history,
        accuracy_path=os.path.join(config.PLOTS_FOLDER, "accuracy_curve.png"),
        loss_path=os.path.join(config.PLOTS_FOLDER, "loss_curve.png"),
    )

    logger.info("Loading best model for final test-set evaluation.")
    best_ckpt = torch.load(config.BEST_MODEL_PATH, map_location=config.DEVICE)
    model.load_state_dict(best_ckpt["model_state_dict"])
    metrics = evaluate_and_report(model, test_loader)
    logger.info("Final test metrics: %s",
                {k: v for k, v in metrics.items() if k != "confusion_matrix"})


if __name__ == "__main__":
    main()
