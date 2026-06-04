"""Smoke test for the training loop — 2 epochs on a tiny subset."""

import torch
from src.data.dataset import create_dataloaders
from src.models.classifier import BreastHistoClassifier
from src.training.trainer import Trainer

DATA_DIR = (
    "data/BreakHis - Breast Cancer Histopathological Database"
    "/dataset_cancer_v1/dataset_cancer_v1"
)

# Use only 40X magnification for speed — ~2000 images instead of 8000
loaders = create_dataloaders(DATA_DIR, task="binary", magnification="40X", batch_size=16)

# Create model with frozen backbone (only 4,098 trainable params)
model = BreastHistoClassifier(num_classes=2, pretrained=True, freeze_backbone=True)

# Compute class weights from training set
weights = Trainer.compute_class_weights(loaders["train"])
print(f"Class weights: benign={weights[0]:.2f}, malignant={weights[1]:.2f}")

# Train for just 2 epochs — enough to verify the loop works
trainer = Trainer(
    model=model,
    train_loader=loaders["train"],
    val_loader=loaders["val"],
    num_classes=2,
    lr=3e-4,
    class_weights=weights,
    patience=5,
)

history = trainer.fit(epochs=2)
print(f"\nFinal val accuracy: {history[-1]['val_accuracy']:.3f}")
print("Training loop working.")