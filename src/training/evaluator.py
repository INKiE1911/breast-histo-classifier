"""
Evaluation module.
Computes all metrics + generates confusion matrix and ROC curve plots.
"""

import os
import numpy as np
import torch
from torch.amp import autocast

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
)
import matplotlib.pyplot as plt
import seaborn as sns


# ── Inference ────────────────────────────────────────────────────────

@torch.no_grad()
def run_inference(model, dataloader, device="cpu"):
    """
    Run the model on an entire dataloader and collect predictions.

    Returns:
        all_labels: numpy array of true labels
        all_preds:  numpy array of predicted class indices
        all_probs:  numpy array of probabilities, shape [N, num_classes]
    """
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []

    for images, labels in dataloader:
        images = images.to(device)

        use_amp = (device == "cuda")
        with autocast("cuda", enabled=use_amp):
            logits = model(images)

        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)

        all_labels.extend(labels.numpy())
        all_preds.extend(preds.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


# ── Metrics ──────────────────────────────────────────────────────────

def compute_all_metrics(labels, preds, probs, num_classes=2):
    """
    Compute every metric we report.

    Returns a dict with:
        accuracy, macro_f1, macro_precision, macro_recall, auc_roc,
        per_class_precision, per_class_recall, per_class_f1
    """
    metrics = {
        "accuracy":        accuracy_score(labels, preds),
        "macro_f1":        f1_score(labels, preds, average="macro"),
        "macro_precision": precision_score(labels, preds, average="macro", zero_division=0),
        "macro_recall":    recall_score(labels, preds, average="macro", zero_division=0),
    }

    # Per-class breakdown (not averaged — one number per class)
    metrics["per_class_precision"] = precision_score(
        labels, preds, average=None, zero_division=0
    ).tolist()
    metrics["per_class_recall"] = recall_score(
        labels, preds, average=None, zero_division=0
    ).tolist()
    metrics["per_class_f1"] = f1_score(
        labels, preds, average=None, zero_division=0
    ).tolist()

    # AUC-ROC
    try:
        if num_classes == 2:
            metrics["auc_roc"] = roc_auc_score(labels, probs[:, 1])
        else:
            metrics["auc_roc"] = roc_auc_score(
                labels, probs, multi_class="ovr", average="macro"
            )
    except ValueError:
        metrics["auc_roc"] = 0.0

    return metrics


# ── Plots ────────────────────────────────────────────────────────────

def plot_confusion_matrix(labels, preds, class_names, save_path="outputs/confusion_matrix.png"):
    """
    Plot and save a confusion matrix heatmap.

    Each cell shows the count. Rows = actual class, columns = predicted class.
    The color intensity makes it immediately obvious where errors concentrate.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    cm = confusion_matrix(labels, preds)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,               # print the number in each cell
        fmt="d",                   # integer format
        cmap="Blues",              # color scheme
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Confusion matrix saved to {save_path}")


def plot_roc_curve(labels, probs, class_names, save_path="outputs/roc_curve.png"):
    """
    Plot and save the ROC curve.

    For binary: one curve showing the tradeoff between catching cancers
    (true positive rate) and false alarms (false positive rate).
    The dashed diagonal is a random classifier (AUC=0.5).
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))

    if len(class_names) == 2:
        # Binary: plot one curve using probability of positive class
        fpr, tpr, _ = roc_curve(labels, probs[:, 1])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, linewidth=2, label=f"AUC = {roc_auc:.3f}")
    else:
        # Multiclass: one curve per class (one-vs-rest)
        for i, name in enumerate(class_names):
            binary_labels = (labels == i).astype(int)
            fpr, tpr, _ = roc_curve(binary_labels, probs[:, i])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, linewidth=1.5, label=f"{name} (AUC={roc_auc:.3f})")

    # Random classifier baseline
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random (AUC=0.5)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"ROC curve saved to {save_path}")


def plot_training_history(history, save_path="outputs/training_curves.png"):
    """
    Plot training and validation loss + accuracy over epochs.
    These are the curves you'll screenshot for your README and W&B dashboard.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    epochs = [h["epoch"] for h in history]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Loss
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="Val")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss")
    axes[0].legend()

    # Accuracy
    axes[1].plot(epochs, [h["train_accuracy"] for h in history], label="Train")
    axes[1].plot(epochs, [h["val_accuracy"] for h in history], label="Val")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy")
    axes[1].legend()

    # Macro F1
    axes[2].plot(epochs, [h["train_macro_f1"] for h in history], label="Train")
    axes[2].plot(epochs, [h["val_macro_f1"] for h in history], label="Val")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Macro F1")
    axes[2].set_title("Macro F1")
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Training curves saved to {save_path}")


# ── Full evaluation orchestrator ─────────────────────────────────────

def full_evaluation(model, dataloader, class_names, num_classes=2,
                    device="cpu", output_dir="outputs"):
    """
    Run everything: inference → metrics → plots → classification report.

    This is the one function you call after training to generate all the
    evaluation artifacts for your README and resume.
    """
    print("=" * 60)
    print("FULL EVALUATION")
    print("=" * 60)

    # Run inference
    labels, preds, probs = run_inference(model, dataloader, device)

    # Compute metrics
    metrics = compute_all_metrics(labels, preds, probs, num_classes)

    # Print summary
    print(f"\nAccuracy:        {metrics['accuracy']:.4f}")
    print(f"Macro F1:        {metrics['macro_f1']:.4f}")
    print(f"Macro Precision: {metrics['macro_precision']:.4f}")
    print(f"Macro Recall:    {metrics['macro_recall']:.4f}")
    print(f"AUC-ROC:         {metrics['auc_roc']:.4f}")

    # Per-class breakdown
    print(f"\nPer-class F1:        {metrics['per_class_f1']}")
    print(f"Per-class Precision: {metrics['per_class_precision']}")
    print(f"Per-class Recall:    {metrics['per_class_recall']}")

    # sklearn's classification report (nicely formatted table)
    print(f"\n{classification_report(labels, preds, target_names=class_names)}")

    # Generate plots
    plot_confusion_matrix(
        labels, preds, class_names,
        save_path=os.path.join(output_dir, "confusion_matrix.png"),
    )
    plot_roc_curve(
        labels, probs, class_names,
        save_path=os.path.join(output_dir, "roc_curve.png"),
    )

    return metrics