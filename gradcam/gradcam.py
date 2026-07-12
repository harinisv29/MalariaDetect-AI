"""
Grad-CAM (Gradient-weighted Class Activation Mapping) implementation.

Given a trained model and an input tensor, produces a heatmap that
highlights the image regions most responsible for the predicted class,
plus a version of that heatmap overlaid on the original image.
"""

import logging
import cv2
import numpy as np
import torch
import torch.nn.functional as F

import config

logger = logging.getLogger(__name__)


class GradCAM:
    """Generic Grad-CAM wrapper around any CNN target layer."""

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def remove_hooks(self):
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def generate(self, input_tensor: torch.Tensor, class_idx: int = None):
        """
        Runs a forward + backward pass and returns:
            cam (H x W float32 array normalised to [0, 1]),
            predicted_class_idx,
            softmax probabilities (numpy array)
        """
        self.model.zero_grad()
        output = self.model(input_tensor)          # (1, num_classes)
        probs = F.softmax(output, dim=1)

        if class_idx is None:
            class_idx = int(torch.argmax(probs, dim=1).item())

        score = output[:, class_idx]
        score.backward(retain_graph=True)

        gradients = self.gradients[0]                 # (C, H, W)
        activations = self.activations[0]              # (C, H, W)

        weights = gradients.mean(dim=(1, 2))            # (C,)
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32, device=activations.device)
        for i, w in enumerate(weights):
            cam += w * activations[i]

        cam = F.relu(cam)
        cam = cam.cpu().numpy()

        if cam.max() > 0:
            cam = cam / cam.max()
        else:
            cam = np.zeros_like(cam)

        return cam, class_idx, probs.detach().cpu().numpy()[0]


def overlay_heatmap(cam: np.ndarray, original_bgr: np.ndarray, alpha: float = 0.45):
    """
    Resizes `cam` (H' x W', values in [0,1]) to match `original_bgr` and
    overlays it as a JET colourmap.

    Returns (heatmap_color_bgr, overlay_bgr) both uint8 BGR arrays.
    """
    h, w = original_bgr.shape[:2]
    cam_resized = cv2.resize(cam, (w, h))
    heatmap_color = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(heatmap_color, alpha, original_bgr, 1 - alpha, 0)
    return heatmap_color, overlay


def generate_gradcam_visualisation(model, input_tensor, original_image_rgb: np.ndarray,
                                    target_layer=None, class_idx: int = None):
    """
    High level helper used by the inference pipeline.

    Args:
        model: trained MalariaEfficientNet (in eval mode, gradients enabled)
        input_tensor: preprocessed (1, 3, H, W) tensor, requires_grad not needed
        original_image_rgb: original image as HxWx3 RGB uint8 numpy array
        target_layer: nn.Module to hook; defaults to model.target_layer
        class_idx: force a specific class index; None = predicted class

    Returns dict with keys: heatmap (RGB), overlay (RGB), class_idx, probs
    """
    if target_layer is None:
        target_layer = model.target_layer

    input_tensor = input_tensor.clone().to(config.DEVICE)
    input_tensor.requires_grad_(True)

    cam_extractor = GradCAM(model, target_layer)
    try:
        cam, pred_class_idx, probs = cam_extractor.generate(input_tensor, class_idx)
    finally:
        cam_extractor.remove_hooks()

    original_bgr = cv2.cvtColor(original_image_rgb, cv2.COLOR_RGB2BGR)
    heatmap_bgr, overlay_bgr = overlay_heatmap(cam, original_bgr)

    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)

    return {
        "heatmap": heatmap_rgb,
        "overlay": overlay_rgb,
        "class_idx": pred_class_idx,
        "probs": probs,
    }
