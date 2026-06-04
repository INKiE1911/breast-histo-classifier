"""Smoke test for the evaluation module."""

from src.data.dataset import create_dataloaders
from src.models.classifier import BreastHistoClassifier
from src.training.evaluator import full_evaluation

DATA_DIR = (
    "data/BreakHis - Breast Cancer Histopathological Database"
    "/dataset_cancer_v1/dataset_cancer_v1"
)

# Load only 40X for speed
loaders = create_dataloaders(DATA_DIR, task="binary", magnification="40X", batch_size=32)

# Untrained model — metrics will be ~random, but the code paths all execute
model = BreastHistoClassifier(num_classes=2, pretrained=True, freeze_backbone=True)

metrics = full_evaluation(
    model=model,
    dataloader=loaders["test"],
    class_names=["benign", "malignant"],
    num_classes=2,
    device="cpu",
    output_dir="outputs",
)

print(f"\nPlots saved in outputs/. Smoke test passed.")