"""
BreaKHis data pipeline.
Handles: filename parsing → patient-level split → Dataset → DataLoaders.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit

import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2


# ── Constants ────────────────────────────────────────────────────────

# ImageNet normalization values. Our pretrained ResNet was trained on ImageNet,
# so we must scale our pixel values to match. These are the channel-wise means
# and standard deviations of the entire ImageNet dataset. After normalizing,
# our pixels will be in roughly the same numeric range the network expects.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# Label maps: string → integer, because neural networks work with numbers.
BINARY_LABELS = {"benign": 0, "malignant": 1}

SUBTYPE_LABELS = {
    # Benign subtypes
    "A":  0,   # adenosis
    "F":  1,   # fibroadenoma
    "TA": 2,   # tubular adenoma
    "PT": 3,   # phyllodes tumor
    # Malignant subtypes
    "DC": 4,   # ductal carcinoma
    "LC": 5,   # lobular carcinoma
    "MC": 6,   # mucinous carcinoma
    "PC": 7,   # papillary carcinoma
}


# ── Filename parser ──────────────────────────────────────────────────

def parse_filename(filepath: str) -> dict:
    """
    Extract metadata from a BreaKHis filename.

    SOB_B_A-14-22549AB-40-001.png
        │ │  │     │     │   │
        │ │  │     │     │   └ sequence
        │ │  │     │     └ magnification
        │ │  │     └ patient_id  ← split key
        │ │  └ year
        │ └ subtype (A, F, TA, PT, DC, LC, MC, PC)
        └ class (B=benign, M=malignant)
    """
    name = Path(filepath).stem            # "SOB_B_A-14-22549AB-40-001"
    parts = name.split("-")               # ["SOB_B_A", "14", "22549AB", "40", "001"]
    prefix_parts = parts[0].split("_")    # ["SOB", "B", "A"]

    return {
        "filepath":      filepath,
        "binary_label":  "benign" if prefix_parts[1] == "B" else "malignant",
        "subtype":       prefix_parts[2],
        "patient_id":    parts[2],        # the key for patient-level split
        "magnification": parts[3],
    }


# ── Image collection ─────────────────────────────────────────────────

def collect_images(data_dir: str, magnification: str = None) -> pd.DataFrame:
    """
    Walk the binary classification folder and build a metadata table.
    Each row = one image with its filepath, label, subtype, patient, mag.

    Args:
        data_dir: path to the folder containing classificacao_binaria/
        magnification: optional filter like "40X" — None means use all four.
    """
    records = []
    binary_dir = os.path.join(data_dir, "classificacao_binaria")

    for mag_folder in sorted(os.listdir(binary_dir)):
        mag_path = os.path.join(binary_dir, mag_folder)
        if not os.path.isdir(mag_path):
            continue
        # If the user asked for a specific magnification, skip others
        if magnification and mag_folder != magnification:
            continue

        for label_folder in ["benign", "malignant"]:
            label_path = os.path.join(mag_path, label_folder)
            if not os.path.isdir(label_path):
                continue
            for fname in sorted(os.listdir(label_path)):
                if fname.endswith(".png"):
                    fpath = os.path.join(label_path, fname)
                    records.append(parse_filename(fpath))

    df = pd.DataFrame(records)
    return df


# ── Patient-level split ──────────────────────────────────────────────

def patient_level_split(df, val_frac=0.15, test_frac=0.15, seed=42):
    """
    Split by PATIENT with STRATIFICATION — ensures each split has a similar
    benign/malignant ratio, not just patient-level isolation.

    Uses StratifiedGroupKFold which respects both:
      - groups (no patient leaks across splits)
      - stratification (class balance preserved)
    """
    from sklearn.model_selection import StratifiedGroupKFold

    # We'll use K-fold to carve out test, then again for val
    # K = round(1/test_frac) gives us roughly the right fraction
    k_test = max(2, round(1 / test_frac))
    sgkf_test = StratifiedGroupKFold(n_splits=k_test, shuffle=True, random_state=seed)

    # Take the first fold's "test" portion as our test set
    train_val_idx, test_idx = next(
        sgkf_test.split(df, y=df["binary_label"], groups=df["patient_id"])
    )
    df_train_val = df.iloc[train_val_idx].reset_index(drop=True)
    df_test      = df.iloc[test_idx].reset_index(drop=True)

    # Now split train_val into train and val, same strategy
    k_val = max(2, round(1 / (val_frac / (1 - test_frac))))
    sgkf_val = StratifiedGroupKFold(n_splits=k_val, shuffle=True, random_state=seed)

    train_idx, val_idx = next(
        sgkf_val.split(df_train_val, y=df_train_val["binary_label"], groups=df_train_val["patient_id"])
    )
    df_train = df_train_val.iloc[train_idx].reset_index(drop=True)
    df_val   = df_train_val.iloc[val_idx].reset_index(drop=True)

    return df_train, df_val, df_test


# ── Transforms ───────────────────────────────────────────────────────

def get_train_transforms(img_size=224):
    """
    Training transforms — augmentation + normalization.

    Augmentation = randomly altering each image so the model sees a slightly
    different version every epoch. This forces it to learn the GENERAL pattern
    of cancer tissue rather than memorising specific images (overfitting).

    - HorizontalFlip / VerticalFlip: histology slides have no "right way up"
    - RandomRotate90: same reason — orientation is meaningless
    - ColorJitter: simulates staining variation across labs
    - Normalize: scales pixel values to match what the pretrained ResNet expects
    - ToTensorV2: converts the numpy array to a PyTorch tensor (C, H, W format)
    """
    return A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ColorJitter(
            brightness=0.2, contrast=0.2,
            saturation=0.2, hue=0.1, p=0.5
        ),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_eval_transforms(img_size=224):
    """
    Validation/test transforms — NO augmentation, just resize + normalize.
    We want a clean, deterministic evaluation — same input always gives same output.
    """
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


# ── Dataset ──────────────────────────────────────────────────────────

class BreaKHisDataset(Dataset):
    """
    PyTorch Dataset for BreaKHis.

    This is PyTorch's standard contract for data:
      - __len__  → how many items in this split
      - __getitem__ → load and return one (image_tensor, label) pair by index

    PyTorch's DataLoader calls __getitem__ repeatedly to build batches.
    Images are loaded lazily (only when requested), so we don't need
    9,000 images in RAM simultaneously.
    """

    def __init__(self, df: pd.DataFrame, task: str = "binary", transform=None):
        """
        Args:
            df: metadata DataFrame (one row per image, from patient_level_split)
            task: "binary" (benign vs malignant) or "multiclass" (8 subtypes)
            transform: albumentations Compose pipeline
        """
        self.df = df.reset_index(drop=True)
        self.task = task
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # Load image as a numpy array with shape (H, W, 3)
        # PIL opens it, .convert("RGB") ensures 3 channels, np.array makes it numpy
        image = np.array(Image.open(row["filepath"]).convert("RGB"))

        # Apply the transform pipeline (resize → augment → normalize → tensor)
        # albumentations returns a dict; the image is under the "image" key
        if self.transform:
            image = self.transform(image=image)["image"]

        # Convert the string label to an integer
        if self.task == "binary":
            label = BINARY_LABELS[row["binary_label"]]
        else:
            label = SUBTYPE_LABELS[row["subtype"]]

        return image, label


# ── DataLoader factory ───────────────────────────────────────────────

def create_dataloaders(data_dir, task="binary", magnification=None,
                       val_frac=0.15, test_frac=0.15, seed=42,
                       batch_size=32, img_size=224, num_workers=0):
    """
    Full pipeline: collect → split → Dataset → DataLoader.

    Args:
        data_dir: path containing classificacao_binaria/
        task: "binary" or "multiclass"
        magnification: "40X", "100X", "200X", "400X", or None (all)
        num_workers: parallel data-loading processes.
                     0 = load in main process (safe on WSL).
                     On Colab, set to 2 for speed.
    Returns:
        dict of {"train": DataLoader, "val": DataLoader, "test": DataLoader}
    """
    # Step 1 — collect all image paths and metadata into a table
    df = collect_images(data_dir, magnification=magnification)
    print(f"Collected {len(df)} images from {df['patient_id'].nunique()} patients")

    # Step 2 — split by patient
    df_train, df_val, df_test = patient_level_split(
        df, val_frac, test_frac, seed
    )

    # Step 3 — wrap each split in a Dataset with the right transforms
    datasets = {
        "train": BreaKHisDataset(df_train, task, get_train_transforms(img_size)),
        "val":   BreaKHisDataset(df_val,   task, get_eval_transforms(img_size)),
        "test":  BreaKHisDataset(df_test,  task, get_eval_transforms(img_size)),
    }

    # Step 4 — wrap each Dataset in a DataLoader
    loaders = {}
    for split, ds in datasets.items():
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),   # randomise order each epoch for training
            num_workers=num_workers,
            pin_memory=True,              # pre-stages data in page-locked RAM → faster GPU transfer
        )

    # Summary
    for split, ds in datasets.items():
        print(f"  {split:5s}: {len(ds):>5d} images")

    return loaders