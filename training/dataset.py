"""
Dataset preparation and PyTorch DataLoader construction for the
NIH Malaria Cell Images dataset.

Expected raw layout:

    data/cell_images/
        Parasitized/
            *.png
        Uninfected/
            *.png

This module performs a deterministic 70/15/15 (train/val/test) split
and builds `torchvision.datasets.ImageFolder`-compatible loaders with
heavy augmentation on the training split only.
"""

import os
import random
import logging
from typing import Tuple

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

import config

logger = logging.getLogger(__name__)


def _list_images(class_dir: str):
    valid_ext = tuple(f".{e}" for e in config.ALLOWED_EXTENSIONS)
    return [f for f in os.listdir(class_dir)
            if f.lower().endswith(valid_ext) and not f.startswith(".")]


def build_split_index(raw_dir: str = config.RAW_DATASET_DIR, seed: int = config.SEED):
    """
    Scans the raw dataset directory and returns a dict:
        {"train": [(path, label), ...], "val": [...], "test": [...]}
    Split is stratified per class using fixed ratios from config.py.
    """
    rng = random.Random(seed)
    splits = {"train": [], "val": [], "test": []}

    for class_idx, class_name in enumerate(config.CLASS_NAMES):
        class_dir = os.path.join(raw_dir, class_name)
        if not os.path.isdir(class_dir):
            raise FileNotFoundError(
                f"Expected class directory not found: {class_dir}. "
                f"Make sure the NIH dataset is extracted under {raw_dir}"
            )
        files = _list_images(class_dir)
        rng.shuffle(files)

        n = len(files)
        n_train = int(n * config.TRAIN_SPLIT)
        n_val = int(n * config.VAL_SPLIT)

        train_files = files[:n_train]
        val_files = files[n_train:n_train + n_val]
        test_files = files[n_train + n_val:]

        for f in train_files:
            splits["train"].append((os.path.join(class_dir, f), class_idx))
        for f in val_files:
            splits["val"].append((os.path.join(class_dir, f), class_idx))
        for f in test_files:
            splits["test"].append((os.path.join(class_dir, f), class_idx))

        logger.info("Class '%s': %d train / %d val / %d test",
                    class_name, len(train_files), len(val_files), len(test_files))

    for key in splits:
        rng.shuffle(splits[key])

    return splits


class MalariaDataset(Dataset):
    """Simple (path, label) dataset that loads images lazily with PIL."""

    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def get_train_transforms() -> transforms.Compose:
    """Heavy augmentation pipeline used only for the training split.

    ColorJitter/RandomGrayscale are intentionally strong: the NIH cell_images
    dataset has a known confound where Parasitized/Uninfected crops carry
    slightly different staining/background tint independent of the actual
    parasite marker, which lets a classifier shortcut on color instead of
    morphology. RandomErasing forces robustness against corner/edge artifacts
    (segmentation-mask background) rather than letting the model key off them.
    """
    return transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE + 32, config.IMAGE_SIZE + 32)),
        transforms.RandomCrop(config.IMAGE_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=25),
        transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.35, hue=0.1),
        transforms.RandomGrayscale(p=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=10),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
        transforms.RandomErasing(p=0.3, scale=(0.02, 0.12), ratio=(0.3, 3.3)),
    ])


def get_eval_transforms() -> transforms.Compose:
    """Deterministic pipeline for validation / test / inference."""
    return transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ])


def get_dataloaders(raw_dir: str = config.RAW_DATASET_DIR,
                     batch_size: int = config.BATCH_SIZE,
                     num_workers: int = config.NUM_WORKERS
                     ) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Builds train/val/test DataLoaders from the raw NIH dataset directory."""
    splits = build_split_index(raw_dir)

    train_ds = MalariaDataset(splits["train"], transform=get_train_transforms())
    val_ds = MalariaDataset(splits["val"], transform=get_eval_transforms())
    test_ds = MalariaDataset(splits["test"], transform=get_eval_transforms())

    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, pin_memory=pin_memory, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin_memory)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=pin_memory)

    return train_loader, val_loader, test_loader
