"""
Grad-CAM explainability module.
Generates heatmaps showing which image regions drove the model's prediction.
"""

import os
import numpy as np
import torch
from PIL import Image

import matplotlib.pyplot as plt
import matplotlib.cm as cm

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.data.dataset import IMAGENET_MEAN, IMAGENET_STD


def denormalize(tensor):
    """
    Reverse the ImageNet normalization so we can display the image properly.

    During preprocessing we did: pixel = (pixel - mean) / std
    To undo:                     pixel = pixel * std + mean

    Args:
        tensor: shape [3, H, W], normalized

    Returns:
        numpy array [H, W, 3], values clipped to [0, 1] for display
    """
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = tensor.cpu() * std + mean
    img = img.permute(1, 2, 0).numpy()      # [3,H,W] → [H,W,3]
    return np.clip(img, 0, 1)


def generate_gradcam(model, image_tensor, target_class=None, device="cpu"):
    """
    Generate a Grad-CAM heatmap for a single image.

    Args:
        model: trained BreastHistoClassifier
        image_tensor: single image tensor, shape [3, 224, 224] (already normalized)
        target_class: which class to explain. None = use the model's own prediction.
        device: "cpu" or "cuda"

    Returns:
        heatmap: numpy array [224, 224], values in [0, 1] — the raw activation map
        overlay: numpy array [224, 224, 3] — the heatmap painted on top of the image
        pred_class: int — the class the model predicted
        confidence: float — the model's confidence in that prediction
    """
    model.eval()
    model = model.to(device)

    # Add batch dimension: [3,224,224] → [1,3,224,224]
    input_tensor = image_tensor.unsqueeze(0).to(device)

    # The target layer is the last convolutional layer in ResNet50.
    # This is where the richest spatial features live — deep enough to encode
    # complex patterns, but still has spatial dimensions (7×7 for 224px input).
    # In ResNet50, this is the last block of layer4.
    target_layer = [model.backbone.layer4[-1]]

    # Get the model's prediction first
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)
        pred_class = logits.argmax(dim=1).item()
        confidence = probs[0, pred_class].item()

    # If no target class specified, explain the model's own prediction
    if target_class is None:
        target_class = pred_class

    # Grad-CAM needs gradients through the backbone to compute weights.
    # Temporarily enable them (doesn't affect training — we're in eval mode).
    for param in model.parameters():
        param.requires_grad = True

    # Create the Grad-CAM object and compute the heatmap
    cam = GradCAM(model=model, target_layers=target_layer)
    targets = [ClassifierOutputTarget(target_class)]

    # grayscale_cam shape: [1, 224, 224] → squeeze to [224, 224]
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
    heatmap = grayscale_cam[0]

    # Create the overlay: heatmap painted on the original image
    rgb_image = denormalize(image_tensor)
    overlay = show_cam_on_image(rgb_image, heatmap, use_rgb=True)

    return heatmap, overlay, pred_class, confidence


def save_gradcam_grid(model, dataset, indices, class_names,
                      device="cpu", save_path="outputs/gradcam_grid.png"):
    """
    Generate Grad-CAM for multiple images and save as a grid.

    Each row shows: [original image] [Grad-CAM heatmap] [overlay]
    with the prediction and confidence as the title.

    This is the visual centerpiece of your README — anyone can look at it
    and immediately understand what the model is "seeing."
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    n = len(indices)
    fig, axes = plt.subplots(n, 3, figsize=(10, 3.5 * n))
    if n == 1:
        axes = axes[np.newaxis, :]     # ensure 2D indexing works for single image

    for row, idx in enumerate(indices):
        image_tensor, true_label = dataset[idx]

        heatmap, overlay, pred_class, confidence = generate_gradcam(
            model, image_tensor, device=device
        )

        rgb_image = denormalize(image_tensor)

        true_name = class_names[true_label]
        pred_name = class_names[pred_class]
        correct = "✓" if pred_class == true_label else "✗"

        # Column 1: original image
        axes[row, 0].imshow(rgb_image)
        axes[row, 0].set_title(f"True: {true_name}", fontsize=10)
        axes[row, 0].axis("off")

        # Column 2: raw heatmap
        axes[row, 1].imshow(heatmap, cmap="jet")
        axes[row, 1].set_title("Grad-CAM heatmap", fontsize=10)
        axes[row, 1].axis("off")

        # Column 3: overlay
        axes[row, 2].imshow(overlay)
        axes[row, 2].set_title(
            f"Pred: {pred_name} ({confidence:.1%}) {correct}", fontsize=10
        )
        axes[row, 2].axis("off")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Grad-CAM grid saved to {save_path}")