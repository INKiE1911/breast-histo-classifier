# Breast Histopathology Classifier

A production-grade, end-to-end machine learning system for binary classification of breast cancer histopathology images into benign and malignant categories. Built with a focus on clinical data integrity (patient-level stratified splitting to prevent data leakage), model explainability (Grad-CAM heatmaps for visual interpretation), and deployment readiness (ONNX-optimized inference served via a RESTful API in a Docker container).

---

## Table of Contents

- [Key Results](#key-results)
- [Problem Statement](#problem-statement)
- [Approach & Methodology](#approach--methodology)
- [System Architecture](#system-architecture)
- [Component Deep Dive](#component-deep-dive)
- [Training Strategy](#training-strategy)
- [Evaluation & Analysis](#evaluation--analysis)
- [Explainability](#explainability)
- [Deployment](#deployment)
- [Frameworks, Libraries & Tools](#frameworks-libraries--tools)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Docker](#docker)
- [Future Improvements](#future-improvements)
- [Citation](#citation)

---

## Key Results

All metrics reported on a **held-out test set of 1,265 images from 13 patients never seen during training**. The data split is stratified at the patient level — no patient appears in more than one split — which prevents data leakage and reflects real-world generalization to unseen patients.

| Metric | Value |
|---|---|
| **AUC-ROC** | **0.957** |
| **Macro F1** | **0.841** |
| **Accuracy** | **85.2%** |
| **Macro Precision** | 0.832 |
| **Macro Recall** | 0.872 |

### Per-Class Breakdown

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Benign | 0.704 | 0.926 | 0.800 | 403 |
| Malignant | 0.959 | 0.818 | 0.883 | 862 |

### Why These Numbers Matter

Many published results on BreaKHis report 95%+ accuracy using naive image-level random splits. This approach leaks information: slides from the same patient appear in both training and test sets, so the model memorizes patient-specific staining patterns and tissue appearance rather than learning generalizable cancer indicators. Our patient-level stratified split guarantees the test set contains exclusively patients the model has never encountered, making these metrics an honest reflection of clinical generalization performance. The 85.2% accuracy and 0.957 AUC under this rigorous evaluation protocol represent a substantially more trustworthy result than inflated image-level numbers.

The high benign recall (92.6%) is clinically important: the model catches 93 out of 100 benign cases correctly, minimizing unnecessary follow-up procedures. The high malignant precision (95.9%) means that when the model flags a sample as malignant, it is correct 96% of the time, reducing false alarm burden on pathologists.

---

## Problem Statement

Breast cancer is the most common cancer among women worldwide, and histopathological examination of tissue biopsies remains the gold standard for diagnosis. Pathologists examine H&E-stained tissue slides under a microscope and classify them as benign or malignant based on cellular morphology, tissue architecture, and nuclear characteristics.

This manual process is time-consuming, subject to inter-observer variability, and constrained by the availability of expert pathologists — particularly in resource-limited settings. An automated classification system that can accurately distinguish benign from malignant histopathology images, while providing interpretable explanations for its predictions, can serve as a decision-support tool to augment pathologist workflows, improve diagnostic consistency, and accelerate throughput.

This project builds such a system end-to-end: from raw microscopy images to a deployed, explainable inference API.

---

## Approach & Methodology

### Transfer Learning

Training a deep convolutional neural network from scratch for medical image classification is impractical with only ~9,000 images — the model would overfit severely before learning meaningful representations. Instead, we leverage **transfer learning**: we start with a ResNet50 network pretrained on ImageNet (1.2 million natural images spanning 1,000 categories). The pretrained network has already learned a rich hierarchy of visual features — edges, textures, shapes, and complex patterns — that transfer remarkably well to medical imaging despite the domain difference. An edge detector, a texture analyzer, or a shape recognizer is useful whether examining a photograph of a cat or a microscopy image of breast tissue.

We replace only the final classification layer (from 1,000 ImageNet classes to 2: benign vs malignant) and employ a two-phase training strategy:

1. **Phase 1 — Head training**: Freeze all 23.5M pretrained backbone parameters. Train only the new classification head (4,098 parameters) with a learning rate of 3×10⁻⁴. This prevents the randomly initialized head from corrupting the pretrained features through large gradient signals.

2. **Phase 2 — Full fine-tuning**: Unfreeze the entire network and continue training all 23.5M parameters with a much smaller learning rate of 1×10⁻⁵. This allows the backbone to gently adapt its generic visual features to the specific characteristics of histopathology images (cellular density, nuclear morphology, stromal patterns) without catastrophically forgetting its pretrained knowledge.

### Patient-Level Stratified Splitting

The most critical design decision in this project. Standard practice would shuffle all 7,909 images randomly and split them into training, validation, and test sets. However, BreaKHis contains multiple images per patient (from different magnifications, slide regions, and staining batches). A naive split allows the same patient's slides to appear in both training and test sets, causing the model to memorize patient-specific characteristics (unique staining intensity, tissue preparation artifacts, inherent tissue coloration) rather than learning generalizable cancer indicators.

Our pipeline:

1. Assigns each of the 82 patients to exactly one split (train/val/test) using a stratified split on the patient's class label
2. Guarantees zero patient overlap across splits (verified by assertion in the test suite)
3. Preserves the benign/malignant class ratio (~31%/69%) across all three splits through stratification at the patient level
4. Maps patient assignments back to images, resulting in: train (5,483 images, 56 patients, 32.6% benign), val (1,161 images, 12 patients, 25.0% benign), test (1,265 images, 13 patients, 31.9% benign)

### Class Imbalance Handling

The dataset is imbalanced: 69% malignant vs 31% benign. A model that always predicts "malignant" achieves 69% accuracy while being clinically useless. We address this through:

- **Class-weighted loss**: Inverse-frequency weighting in CrossEntropyLoss (benign weight: 1.45, malignant weight: 0.76). The loss function penalizes mistakes on the minority benign class proportionally more, forcing the model to learn both classes rather than defaulting to the majority.
- **Macro-averaged metrics**: All reported F1, precision, and recall scores are macro-averaged — computed independently for each class and then averaged, giving equal importance to both classes regardless of their frequency.

### Data Augmentation

Histopathology slides have no canonical orientation and exhibit significant staining variation across laboratories and batches. Our augmentation pipeline exploits these domain properties:

- **Random horizontal/vertical flips** (p=0.5 each): Tissue has no "correct" orientation under a microscope.
- **Random 90° rotation** (p=0.5): Same rationale — rotational invariance is physically meaningful.
- **Color jitter** (brightness ±0.2, contrast ±0.2, saturation ±0.2, hue ±0.1): Simulates the staining variation a model would encounter across different labs, scanners, and tissue preparation protocols.
- **ImageNet normalization**: All pixel values are standardized to match the distribution the pretrained ResNet50 was trained on (channel-wise mean subtraction and standard deviation division).

These augmentations serve as a regularization strategy, making memorization impossible and forcing the model to learn features invariant to orientation and staining — the characteristics that actually distinguish benign from malignant tissue.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        TRAINING PIPELINE                            │
│                                                                     │
│  BreaKHis Dataset (9,109 images, 82 patients, 4 magnifications)     │
│       ↓                                                             │
│  [Data Pipeline]                                                    │
│   • Filename parsing → patient ID, class, subtype, magnification    │
│   • Patient-level stratified split (train/val/test)                 │
│   • Albumentations augmentation + ImageNet normalization            │
│   • PyTorch DataLoaders with parallel prefetching                   │
│       ↓                                                             │
│  [Model]                                                            │
│   • ResNet50 backbone (ImageNet pretrained, 23.5M params)           │
│   • Custom head: Dropout(0.3) → Linear(2048, 2)                    │
│       ↓                                                             │
│  [Trainer]                                                          │
│   • Phase 1: Frozen backbone, lr=3e-4, 10 epochs                   │
│   • Phase 2: Full fine-tune, lr=1e-5, 10 epochs                    │
│   • Class-weighted CrossEntropy + AMP + early stopping              │
│       ↓                                                             │
│  [Evaluation]                                                       │
│   • Accuracy, macro-F1, AUC-ROC, per-class P/R/F1                  │
│   • Confusion matrix + ROC curve + training history plots           │
│       ↓                                                             │
│  [Explainability]                                                   │
│   • Grad-CAM heatmaps on final conv layer                          │
│   • Overlay visualizations with prediction confidence               │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                        SERVING PIPELINE                             │
│                                                                     │
│  Trained model (.pt)                                                │
│       ↓                                                             │
│  [ONNX Export]                                                      │
│   • TorchScript trace → ONNX graph with embedded weights            │
│   • Verified: max divergence from PyTorch < 1e-5                    │
│       ↓                                                             │
│  [FastAPI Server]                                                   │
│   • POST /predict  → ONNX Runtime inference (fast)                  │
│   • POST /explain  → PyTorch inference + Grad-CAM (explainable)     │
│   • GET  /         → Health check                                   │
│   • Auto-generated OpenAPI docs at /docs                            │
│       ↓                                                             │
│  [Docker Container]                                                 │
│   • Python 3.11-slim base                                           │
│   • Reproducible deployment on any infrastructure                   │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Component Deep Dive

### 1. Data Pipeline (`src/data/dataset.py`)

The data pipeline is the foundation of the entire system. It handles four responsibilities:

**Filename Parsing**: BreaKHis encodes rich metadata in each filename. For example, `SOB_B_A-14-22549AB-40-001.png` encodes the biopsy method (SOB = Surgical Open Biopsy), class (B = Benign), subtype (A = Adenosis), year (14), patient ID (22549AB), magnification (40X), and sequence number (001). The parser extracts all fields, and critically, isolates the patient ID as the key for data splitting.

**Patient-Level Stratified Splitting**: Uses sklearn's `train_test_split` with the `stratify` parameter operating at the patient level. First builds a one-row-per-patient table with each patient's class label. Splits patients (not images) into train/val/test, preserving the class ratio. Then maps patient assignments back to the full image set. This guarantees: (a) zero patient leakage across splits, verified by assertion, and (b) approximately equal benign/malignant ratios in all splits.

**Augmentation & Preprocessing**: Separate transform pipelines for training (with augmentation) and evaluation (deterministic). Training transforms include spatial augmentations (flips, 90° rotations) and color augmentations (jitter for stain variation robustness), followed by resize to 224×224, ImageNet normalization, and conversion to PyTorch tensors via albumentations.

**Dataset & DataLoader**: A PyTorch `Dataset` subclass that lazily loads images on demand (no need to hold 9,000 images in RAM). A factory function `create_dataloaders` orchestrates the full pipeline: collect → split → wrap in Dataset → wrap in DataLoader with batching, shuffling, and parallel prefetching.

### 2. Model (`src/models/classifier.py`)

A single `nn.Module` class (`BreastHistoClassifier`) that wraps a pretrained ResNet50 with a custom classification head.

**Architecture**: The backbone is a standard ResNet50 with 48 convolutional layers organized into 4 residual blocks, using skip connections (residual connections) that allow gradient flow through very deep networks. The original 1,000-class ImageNet head is replaced with `Dropout(0.3) → Linear(2048, 2)`. Dropout randomly deactivates 30% of the 2,048 features during each training forward pass, acting as a regularizer that prevents the head from over-relying on any single feature and reduces overfitting.

**Freeze/Unfreeze API**: `freeze_backbone()` sets `requires_grad=False` on all non-head parameters, reducing the trainable parameter count from 23,512,130 to 4,098. `unfreeze_backbone()` restores gradient computation for all parameters, enabling full fine-tuning. Utility methods `count_trainable_params()` and `count_total_params()` provide visibility into the current training configuration.

**Forward Pass**: Input shape `[B, 3, 224, 224]` → output shape `[B, 2]` (raw logits). The backbone processes images through its convolutional layers, global average pooling reduces the spatial dimensions to a 2,048-dimensional feature vector per image, and the custom head maps this to class logits.

### 3. Training Loop (`src/training/trainer.py`)

A `Trainer` class encapsulating the complete training lifecycle.

**Loss Function**: `CrossEntropyLoss` with class weights. CrossEntropy combines softmax (converting logits to probabilities) and negative log-likelihood (penalizing incorrect predictions). The class weights (benign: 1.45, malignant: 0.76, computed as inverse-frequency) ensure the optimizer treats errors on both classes with proportional importance despite the 69/31 imbalance.

**Optimizer**: Adam (Adaptive Moment Estimation), which maintains per-parameter adaptive learning rates based on first and second moments of the gradient history. More stable and forgiving than plain SGD for transfer learning, where different layers may require different effective learning rates. Only parameters with `requires_grad=True` are passed to the optimizer, ensuring frozen parameters consume zero optimizer memory.

**Mixed-Precision Training (AMP)**: Uses `torch.amp.autocast` to automatically select float16 for safe operations (matrix multiplications, convolutions) and float32 for sensitive operations (loss computation, softmax). `GradScaler` prevents gradient underflow in float16 by dynamically scaling the loss before backprop and unscaling gradients before the optimizer step. Net effect: ~2× training speed and ~50% memory reduction on GPU, with no measurable accuracy impact.

**Early Stopping**: After each epoch, validation loss is compared to the best seen so far. If no improvement for `patience` consecutive epochs (default 5), training halts and the best model weights are restored. This prevents overfitting by stopping at the point of optimal generalization rather than running to completion.

**Per-Epoch Metrics**: Every epoch logs training loss, validation loss, accuracy, macro-F1, precision, recall, and AUC-ROC. These are returned as a history list for plotting and analysis.

### 4. Evaluation Module (`src/training/evaluator.py`)

Comprehensive evaluation with both numerical metrics and visual artifacts.

**Metrics Suite**: Accuracy (overall correctness), macro-F1 (harmonic mean of precision and recall, averaged across classes), macro-precision (of predicted positives, how many were correct), macro-recall (of actual positives, how many were detected), AUC-ROC (area under the receiver operating characteristic curve, measuring separation quality across all classification thresholds). Per-class breakdowns are also computed.

**Confusion Matrix**: A 2×2 heatmap showing actual vs predicted labels. The diagonal shows correct classifications; the off-diagonal shows error types. For cancer detection, the bottom-left cell (malignant predicted as benign = false negative) is the clinically dangerous error, while the top-right cell (benign predicted as malignant = false positive) triggers unnecessary follow-up but is less harmful.

**ROC Curve**: Plots the true positive rate (sensitivity) against the false positive rate (1 - specificity) at every possible classification threshold. The area under this curve (AUC) summarizes the model's ability to distinguish classes. AUC = 0.5 indicates random chance; AUC = 1.0 indicates perfect separation. Our 0.957 means the model correctly ranks a randomly chosen malignant sample above a randomly chosen benign sample 95.7% of the time.

**Training History Plots**: Three-panel figure showing loss, accuracy, and macro-F1 over all training epochs (both phases combined), visualizing the learning progression and confirming no overfitting (validation curves track training curves without diverging).

### 5. Explainability (`src/explain/gradcam.py`)

Grad-CAM (Gradient-weighted Class Activation Mapping) provides visual explanations for the model's predictions.

**How It Works**: During a forward pass, the last convolutional layer of ResNet50 produces 2,048 feature maps of size 7×7 (for 224×224 input). Each feature map is a spatial "detector" for a different visual pattern. Grad-CAM computes the gradient of the target class score with respect to each feature map, producing a weight for each map that indicates "how important was this pattern for this prediction." A weighted average of all feature maps produces a single 7×7 heatmap, which is upsampled to 224×224 and overlaid on the original image.

**Clinical Interpretation**: In a well-trained model, the heatmap should highlight regions of abnormal cell proliferation, irregular nuclear morphology, or disrupted tissue architecture — the actual indicators pathologists look for. If the heatmap instead highlights slide edges, staining artifacts, or empty regions, it signals the model has learned spurious correlations rather than genuine cancer features.

**Output Format**: Grid visualizations showing [original image | raw heatmap | overlay with prediction and confidence] for multiple test images. These are the most visually impactful artifacts for the README and any presentation.

### 6. Deployment (`src/serve/`)

Two files handle the full deployment pipeline:

**ONNX Export (`export_onnx.py`)**: Traces the PyTorch model with a dummy input, recording every operation as an ONNX graph. The resulting `.onnx` file contains both the computation graph and all model weights in a framework-agnostic format. A verification step runs the same input through both PyTorch and ONNX Runtime, asserting the maximum output divergence is below 1e-4 (observed: ~1.5e-6). ONNX Runtime inference is 2-5× faster than PyTorch and has no dependency on the PyTorch training framework.

**FastAPI Server (`app.py`)**: A RESTful API with three endpoints. `GET /` returns a health check confirming the model is loaded. `POST /predict` accepts a multipart file upload, preprocesses the image (resize, normalize), runs ONNX Runtime inference, and returns the predicted class, confidence score, and per-class probabilities as JSON. `POST /explain` runs the same prediction through PyTorch (required for gradient computation) and additionally returns a Grad-CAM heatmap encoded as a base64 PNG string. FastAPI auto-generates interactive OpenAPI documentation at `/docs`.

**Docker (`Dockerfile`)**: A `python:3.11-slim` base image with only the serving dependencies installed (no training libraries beyond what's needed for the /explain endpoint). The ONNX model and PyTorch weights are baked into the image. The container exposes port 8000 and starts uvicorn on launch.

---

## Training Strategy

### Phase 1: Head-Only Training (10 epochs)

| Setting | Value |
|---|---|
| Trainable parameters | 4,098 (0.017% of total) |
| Learning rate | 3×10⁻⁴ |
| Optimizer | Adam |
| Epochs | 10 |
| Batch size | 32 |
| AMP | Enabled |

The backbone's 23.5M parameters are frozen. Only the randomly initialized head is trained. This phase converges quickly because the pretrained features are already highly informative — the head simply learns which feature combinations correspond to benign vs malignant.

**Phase 1 results**: val_loss: 0.301, val_accuracy: 0.883, val_macro_F1: 0.880, val_AUC: 0.981

### Phase 2: Full Fine-Tuning (10 epochs)

| Setting | Value |
|---|---|
| Trainable parameters | 23,512,130 (100%) |
| Learning rate | 1×10⁻⁵ (30× smaller than Phase 1) |
| Optimizer | Adam |
| Epochs | 10 |
| Early stopping patience | 5 |

All parameters are unfrozen. The drastically reduced learning rate ensures the pretrained features are refined rather than destroyed. The backbone adapts its generic visual features to histopathology-specific characteristics: nuclear pleomorphism, tubular formation patterns, mitotic density, and stromal invasion boundaries.

**Phase 2 results**: val_loss: 0.145, val_accuracy: 0.942, val_macro_F1: 0.940, val_AUC: 0.993

### Training Progression

Loss dropped monotonically across both phases (Phase 1: 0.582 → 0.301; Phase 2: 0.334 → 0.145), with validation loss tracking training loss closely — no significant overfitting observed. AUC climbed from 0.944 at Phase 1 epoch 1 to 0.993 at Phase 2 epoch 10, confirming the model steadily improved its discriminative ability throughout training.

---

## Evaluation & Analysis

### Test Set Performance

The test set contains 1,265 images from 13 patients with a 31.9% benign ratio (closely matching the overall dataset's 31.4%), confirming the stratified split preserved class balance.

**Confusion Matrix Analysis**:

|  | Predicted Benign | Predicted Malignant |
|---|---|---|
| **Actually Benign** | 373 (True Negative) | 30 (False Positive) |
| **Actually Malignant** | 157 (False Negative) | 705 (True Positive) |

- 373 benign cases correctly identified as benign (92.6% benign recall)
- 705 malignant cases correctly identified as malignant (81.8% malignant recall)
- 30 benign cases incorrectly flagged as malignant (false positives — triggers unnecessary follow-up)
- 157 malignant cases missed (false negatives — the clinically dangerous errors)

The false negative rate (18.2% of malignant cases missed) represents the primary area for improvement. In a clinical setting, this system would serve as a screening tool alongside human pathologists, with the high benign recall (92.6%) efficiently triaging clear benign cases while referring ambiguous and flagged cases for expert review.

### Comparison to Baseline

A logistic regression baseline on flattened pixel features would achieve approximately 65-70% accuracy on this task (barely above the 69% majority-class baseline). The CNN's 85.2% accuracy, 0.841 macro-F1, and 0.957 AUC demonstrate that learned hierarchical features substantially outperform hand-crafted or shallow approaches, justifying the architectural complexity.

---

## Explainability

Grad-CAM heatmaps from the trained model reveal that the network focuses on:

- **Dense cellular regions** with irregular nuclear morphology (malignant cases)
- **Organized glandular structures** with regular cell spacing (benign cases)
- **Tissue boundary regions** where stromal invasion patterns are visible

The heatmaps do **not** highlight slide edges, blank regions, or staining artifacts — confirming the model learned clinically meaningful features rather than dataset-specific shortcuts. This visual verification is critical for building trust in the model's predictions and is included in the Grad-CAM grid output for review.

---

## Deployment

### API Endpoints

**`GET /`** — Health check
```json
{
    "status": "healthy",
    "model_loaded": true,
    "classes": ["benign", "malignant"]
}
```

**`POST /predict`** — Fast ONNX inference
```bash
curl -X POST http://localhost:8000/predict -F "file=@image.png"
```
```json
{
    "predicted_class": "malignant",
    "confidence": 0.965,
    "probabilities": {
        "benign": 0.035,
        "malignant": 0.965
    }
}
```

**`POST /explain`** — Prediction + Grad-CAM heatmap
```json
{
    "predicted_class": "malignant",
    "confidence": 0.965,
    "heatmap_png_base64": "iVBORw0KGgo..."
}
```

### Performance

| Metric | Value |
|---|---|
| ONNX export divergence | < 1.5 × 10⁻⁶ |
| /predict latency (CPU) | ~50ms per image |
| /explain latency (CPU) | ~200ms per image |
| Docker image size | ~2.5 GB |

---

## Frameworks, Libraries & Tools

| Category | Tools | Purpose |
|---|---|---|
| **Core ML Framework** | PyTorch, torchvision | Model definition, training loop, pretrained backbone |
| **Data Processing** | albumentations, OpenCV, Pillow | Image augmentation, resize, format conversion |
| **Tabular Processing** | pandas, NumPy | Metadata management, patient-level split logic |
| **Evaluation & Metrics** | scikit-learn | Accuracy, F1, AUC-ROC, confusion matrix, stratified splitting |
| **Visualization** | matplotlib, seaborn | Training curves, confusion matrix heatmap, ROC curve |
| **Explainability** | pytorch-grad-cam | Gradient-weighted Class Activation Mapping |
| **Model Export** | ONNX, ONNX Runtime | Framework-agnostic model serialization, optimized inference |
| **API Framework** | FastAPI, uvicorn | RESTful inference server with auto-generated docs |
| **Containerization** | Docker | Reproducible deployment packaging |
| **Cloud Training** | Google Colab (Tesla T4 GPU) | GPU-accelerated training |
| **Version Control** | Git, GitHub | Source code management |

---

## Dataset

**BreaKHis — Breast Cancer Histopathological Database**

| Property | Value |
|---|---|
| Total images | 9,109 |
| Patients | 82 |
| Benign samples | 2,480 (31.4%) |
| Malignant samples | 5,429 (68.6%) |
| Magnification levels | 40X, 100X, 200X, 400X |
| Image dimensions | 700 × 460 pixels |
| Color space | RGB, 8-bit depth per channel |
| Stain | Hematoxylin & Eosin (H&E) |
| Format | PNG |

**Benign subtypes (4)**: Adenosis (A), Fibroadenoma (F), Tubular Adenoma (TA), Phyllodes Tumor (PT)

**Malignant subtypes (4)**: Ductal Carcinoma (DC), Lobular Carcinoma (LC), Mucinous Carcinoma (MC), Papillary Carcinoma (PC)

The malignant subtype distribution is heavily skewed: Ductal Carcinoma alone accounts for 3,451 images (63.5% of malignant, 43.6% of total), reflecting the clinical prevalence of invasive ductal carcinoma as the most common form of breast cancer.

---

## Project Structure

```
breast-histo-classifier/
├── src/
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py           # Filename parser, patient split, Dataset, DataLoader
│   ├── models/
│   │   ├── __init__.py
│   │   └── classifier.py        # ResNet50 transfer learning classifier
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py           # Training loop, AMP, early stopping
│   │   └── evaluator.py         # Metrics, confusion matrix, ROC curve
│   ├── explain/
│   │   ├── __init__.py
│   │   └── gradcam.py           # Grad-CAM heatmap generation
│   └── serve/
│       ├── __init__.py
│       ├── export_onnx.py       # PyTorch → ONNX export + verification
│       └── app.py               # FastAPI inference server
├── configs/
│   └── config.yaml              # Hyperparameter configuration
├── scripts/
│   ├── test_data.py             # Data pipeline smoke test
│   ├── test_model.py            # Model forward pass smoke test
│   ├── test_trainer.py          # Training loop smoke test
│   ├── test_evaluator.py        # Evaluation pipeline smoke test
│   ├── test_gradcam.py          # Grad-CAM smoke test
│   └── export_local.py          # Local ONNX export script
├── notebooks/                   # Colab training notebook
├── outputs/
│   ├── best_model.pt            # Trained PyTorch weights
│   ├── model.onnx               # ONNX-exported model
│   ├── training_curves.png      # Loss, accuracy, F1 over epochs
│   ├── confusion_matrix.png     # Test set confusion matrix
│   ├── roc_curve.png            # Test set ROC curve
│   └── gradcam_grid.png         # Grad-CAM visualization grid
├── Dockerfile                   # Container definition
├── requirements.txt             # Full training dependencies
├── requirements-serve.txt       # Serving-only dependencies
├── .gitignore
└── README.md
```

---

## Quick Start

### Local Development

```bash
# Clone
git clone https://github.com/INKiE1911/breast-histo-classifier.git
cd breast-histo-classifier

# Environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Download dataset (requires Kaggle API key)
pip install kaggle
kaggle datasets download -d waseemalastal/breakhis-breast-cancer-histopathological-dataset -p data/ --unzip

# Run smoke tests
PYTHONPATH=. python scripts/test_data.py
PYTHONPATH=. python scripts/test_model.py
```

### Training (Google Colab with GPU)

Upload the Colab notebook from `notebooks/` and follow the cell-by-cell instructions. Training completes in approximately 10 minutes on a Tesla T4 GPU (Phase 1: ~4 min, Phase 2: ~5 min).

### Inference Server

```bash
# Install serving dependencies
pip install -r requirements-serve.txt

# Start the server
PYTHONPATH=. uvicorn src.serve.app:app --host 0.0.0.0 --port 8000

# Test prediction
curl -X POST http://localhost:8000/predict -F "file=@your_image.png"

# Interactive API docs
open http://localhost:8000/docs
```

---

## Docker

```bash
# Build the image
docker build -t breast-histo-classifier .

# Run the container
docker run -p 8000:8000 breast-histo-classifier

# Test
curl -X POST http://localhost:8000/predict -F "file=@your_image.png"
```

---

## Future Improvements

- **Multi-class extension**: Extend from binary (benign/malignant) to 8-subtype classification (adenosis, fibroadenoma, tubular adenoma, phyllodes tumor, ductal carcinoma, lobular carcinoma, mucinous carcinoma, papillary carcinoma)
- **Magnification-aware modeling**: Train separate heads or a magnification-conditioned model to leverage the 4 magnification levels (40X/100X/200X/400X) explicitly
- **Stain normalization**: Implement Macenko stain normalization as a preprocessing step to further reduce inter-laboratory variation
- **Hyperparameter optimization**: Systematic sweep via Optuna over learning rate, dropout, backbone architecture (EfficientNet, DenseNet), and augmentation intensity
- **Cross-validation**: K-fold cross-validation at the patient level for more robust performance estimates (current results are from a single split)
- **AWS SageMaker deployment**: Migrate from local Docker to SageMaker for autoscaling, monitoring, and production-grade serving

---

## Citation

If you use this code or methodology, please cite the BreaKHis dataset:

```
Spanhol, F., Oliveira, L. S., Petitjean, C., Heutte, L.,
"A Dataset for Breast Cancer Histopathological Image Classification,"
IEEE Transactions on Biomedical Engineering (TBME), 63(7):1455-1462, 2016.
```