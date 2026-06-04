"""Smoke test for the classifier."""

import torch
from src.models.classifier import BreastHistoClassifier

# ── Test 1: create the model with frozen backbone ──
model = BreastHistoClassifier(num_classes=2, pretrained=True, freeze_backbone=True)
total = model.count_total_params()
trainable = model.count_trainable_params()
print(f"Total params:     {total:>12,}")
print(f"Trainable params: {trainable:>12,}  (head only)")
print(f"Frozen params:    {total - trainable:>12,}  (backbone)")

# ── Test 2: forward pass with a fake batch ──
fake_batch = torch.randn(4, 3, 224, 224)   # 4 images, 3 channels, 224x224
logits = model(fake_batch)
print(f"\nInput shape:  {fake_batch.shape}")   # [4, 3, 224, 224]
print(f"Output shape: {logits.shape}")          # [4, 2] — one score per class

# Convert logits to probabilities to see what a prediction looks like
probs = torch.softmax(logits, dim=1)
print(f"Probabilities: {probs.detach()}")       # random at this point — untrained

# ── Test 3: unfreeze and verify param count changes ──
model.unfreeze_backbone()
trainable_after = model.count_trainable_params()
print(f"\nAfter unfreeze: {trainable_after:>12,} trainable (should equal total)")
assert trainable_after == total, "Unfreeze failed"
print("Freeze/unfreeze working correctly.")