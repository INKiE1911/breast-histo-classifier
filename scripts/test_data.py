"""Quick smoke test for the data pipeline."""

from src.data.dataset import (
    collect_images, patient_level_split, create_dataloaders
)

DATA_DIR = (
    "data/BreakHis - Breast Cancer Histopathological Database"
    "/dataset_cancer_v1/dataset_cancer_v1"
)

# ── Test 1: does the parser find all images? ──
df = collect_images(DATA_DIR)
print(f"Total images: {len(df)}")
print(f"Unique patients: {df['patient_id'].nunique()}")
print(f"\nClass balance:\n{df['binary_label'].value_counts()}")
print(f"\nSubtypes:\n{df['subtype'].value_counts()}")
print(f"\nMagnifications:\n{df['magnification'].value_counts()}")

# ── Test 2: is the patient split leak-free? ──
df_train, df_val, df_test = patient_level_split(df)
train_p = set(df_train["patient_id"])
val_p   = set(df_val["patient_id"])
test_p  = set(df_test["patient_id"])

assert train_p.isdisjoint(val_p),   "LEAK: train ∩ val"
assert train_p.isdisjoint(test_p),  "LEAK: train ∩ test"
assert val_p.isdisjoint(test_p),    "LEAK: val ∩ test"
print("\nPatient split — zero leakage confirmed.")
print(f"  train patients: {len(train_p)}, val: {len(val_p)}, test: {len(test_p)}")

# ── Test 3: does the full DataLoader pipeline work? ──
loaders = create_dataloaders(DATA_DIR, task="binary", batch_size=4)
images, labels = next(iter(loaders["train"]))
print(f"\nBatch shape:  {images.shape}")      # expect [4, 3, 224, 224]
print(f"Label shape:  {labels.shape}")         # expect [4]
print(f"Labels:       {labels.tolist()}")
print(f"Pixel range:  [{images.min():.2f}, {images.max():.2f}]")  # normalized
print("\nData pipeline is working.")