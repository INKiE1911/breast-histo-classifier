"""Smoke test for Grad-CAM — uses untrained model, so heatmaps will be random."""

from src.data.dataset import create_dataloaders, BreaKHisDataset, get_eval_transforms, collect_images, patient_level_split
from src.models.classifier import BreastHistoClassifier
from src.explain.gradcam import save_gradcam_grid

DATA_DIR = (
    "data/BreakHis - Breast Cancer Histopathological Database"
    "/dataset_cancer_v1/dataset_cancer_v1"
)

# We need the Dataset (not DataLoader) to index individual images
df = collect_images(DATA_DIR, magnification="40X")
_, _, df_test = patient_level_split(df)
test_dataset = BreaKHisDataset(df_test, task="binary", transform=get_eval_transforms())

model = BreastHistoClassifier(num_classes=2, pretrained=True, freeze_backbone=True)

# Pick 4 test images (first 2 benign, first 2 malignant if possible)
benign_indices = [i for i, row in df_test.iterrows() if row["binary_label"] == "benign"][:2]
malignant_indices = [i for i, row in df_test.iterrows() if row["binary_label"] == "malignant"][:2]
indices = benign_indices + malignant_indices

save_gradcam_grid(
    model=model,
    dataset=test_dataset,
    indices=indices,
    class_names=["benign", "malignant"],
    device="cpu",
    save_path="outputs/gradcam_grid.png",
)
print("Grad-CAM smoke test passed.")