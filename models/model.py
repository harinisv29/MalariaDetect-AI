"""
EfficientNet-B3 based classifier for malaria parasite detection.

Architecture:
    EfficientNet-B3 (ImageNet pretrained) backbone
        -> Dropout
        -> Linear layer
        -> 2 output classes (Parasitized / Uninfected)

Supports freezing the backbone for the first N epochs, then unfreezing
for full fine-tuning.
"""

import os
import logging
import torch
import torch.nn as nn
from torchvision import models

import config

logger = logging.getLogger(__name__)


class MalariaEfficientNet(nn.Module):
    """EfficientNet-B3 with a custom classification head."""

    def __init__(self, num_classes: int = config.NUM_CLASSES,
                 dropout_rate: float = config.DROPOUT_RATE,
                 pretrained: bool = True):
        super().__init__()

        weights = models.EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.efficientnet_b3(weights=weights)

        in_features = self.backbone.classifier[1].in_features

        # Replace classifier head: Dropout -> Linear -> num_classes
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate, inplace=True),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x):
        return self.backbone(x)

    # ------------------------------------------------------------------
    # Freeze / unfreeze helpers used by the two-stage training schedule
    # ------------------------------------------------------------------
    def freeze_backbone(self):
        """Freeze every layer except the classification head."""
        for name, param in self.backbone.named_parameters():
            param.requires_grad = "classifier" in name
        logger.info("Backbone frozen. Only classifier head is trainable.")

    def unfreeze_backbone(self):
        """Unfreeze all layers for full fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        logger.info("Backbone unfrozen. Full network is trainable.")

    @property
    def target_layer(self):
        """Last convolutional feature block, used as the Grad-CAM target layer."""
        return self.backbone.features[-1]


def build_model(pretrained: bool = True, freeze: bool = False) -> MalariaEfficientNet:
    model = MalariaEfficientNet(pretrained=pretrained)
    if freeze:
        model.freeze_backbone()
    return model.to(config.DEVICE)


def load_trained_model(checkpoint_path: str = config.BEST_MODEL_PATH) -> MalariaEfficientNet:
    """Loads a trained model for inference. Falls back to an ImageNet-initialised
    network (with a warning) if no checkpoint is available yet, so the Flask
    app can still start up before training has been run."""
    model = MalariaEfficientNet(pretrained=True)

    if os.path.isfile(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=config.DEVICE)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state_dict)
        logger.info("Loaded trained weights from %s", checkpoint_path)
    else:
        logger.warning(
            "No trained checkpoint found at %s. Serving an ImageNet-initialised "
            "model - predictions will NOT be clinically meaningful until "
            "training/train.py has been run.", checkpoint_path
        )

    model.to(config.DEVICE)
    model.eval()
    return model
