"""
FastAPI inference server.

Endpoints:
  GET  /           — health check
  POST /predict    — send an image, get prediction + confidence (fast, ONNX)
  POST /explain    — send an image, get prediction + confidence + Grad-CAM heatmap

Usage:
  uvicorn src.serve.app:app --host 0.0.0.0 --port 8000
  Then open http://localhost:8000/docs for interactive API docs.
"""

import io
import os
import base64
from pathlib import Path

import numpy as np
from PIL import Image

import onnxruntime as ort
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse

import albumentations as A
from albumentations.pytorch import ToTensorV2

# ── Config ───────────────────────────────────────────────────────────

MODEL_PATH = os.environ.get("MODEL_PATH", "outputs/model.onnx")
CLASS_NAMES = ["benign", "malignant"]
IMG_SIZE = 224

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# ── Preprocessing (same as eval transforms — no augmentation) ────────

transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ToTensorV2(),
])


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    Convert raw uploaded bytes → preprocessed numpy array ready for ONNX.

    Steps:
      1. Open as PIL image, convert to RGB
      2. Convert to numpy array (H, W, 3)
      3. Apply resize + normalize + to_tensor via albumentations
      4. Add batch dimension: (3, 224, 224) → (1, 3, 224, 224)
      5. Convert to float32 numpy (ONNX Runtime expects numpy, not torch tensors)
    """
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image_np = np.array(image)
    transformed = transform(image=image_np)["image"]  # torch tensor (3, 224, 224)
    # ONNX Runtime wants numpy, not torch
    input_array = transformed.numpy().astype(np.float32)
    input_array = np.expand_dims(input_array, axis=0)  # (1, 3, 224, 224)
    return input_array


# ── Load ONNX model at startup ──────────────────────────────────────

app = FastAPI(
    title="Breast Histopathology Classifier",
    description="Binary classification (benign vs malignant) on BreaKHis images",
    version="1.0.0",
)

session = None  # loaded on startup


@app.on_event("startup")
def load_model():
    """Load the ONNX model once when the server starts."""
    global session
    if not Path(MODEL_PATH).exists():
        print(f"WARNING: {MODEL_PATH} not found. /predict will fail.")
        return
    session = ort.InferenceSession(MODEL_PATH)
    print(f"ONNX model loaded from {MODEL_PATH}")


# ── Endpoints ────────────────────────────────────────────────────────

@app.get("/")
def health_check():
    """Simple health check — confirms the server is running and model is loaded."""
    return {
        "status": "healthy",
        "model_loaded": session is not None,
        "classes": CLASS_NAMES,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Send a histopathology image, get back the prediction.

    Returns:
        predicted_class: "benign" or "malignant"
        confidence: float 0-1 (how sure the model is)
        probabilities: {benign: float, malignant: float}
    """
    if session is None:
        return JSONResponse(status_code=503, content={"error": "Model not loaded"})

    # Read and preprocess the uploaded image
    image_bytes = await file.read()
    input_array = preprocess_image(image_bytes)

    # Run ONNX inference
    logits = session.run(None, {"image": input_array})[0]  # shape (1, 2)

    # Convert logits to probabilities (softmax)
    # We do this manually since we're in numpy, not PyTorch
    exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs = probs[0]  # remove batch dim

    predicted_idx = int(np.argmax(probs))

    return {
        "predicted_class": CLASS_NAMES[predicted_idx],
        "confidence": float(probs[predicted_idx]),
        "probabilities": {
            name: float(prob)
            for name, prob in zip(CLASS_NAMES, probs)
        },
    }


@app.post("/explain")
async def explain(file: UploadFile = File(...)):
    """
    Send a histopathology image, get prediction + Grad-CAM heatmap.

    The heatmap is returned as a base64-encoded PNG string.
    A frontend can decode it and display it directly.

    Note: This endpoint uses PyTorch (not ONNX) because Grad-CAM needs
    gradient computation. It's slower than /predict but gives explainability.
    """
    import torch
    from src.models.classifier import BreastHistoClassifier
    from src.explain.gradcam import generate_gradcam, denormalize
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend for server
    import matplotlib.pyplot as plt

    # Load PyTorch model (we could cache this, but keeping it simple)
    pt_model = BreastHistoClassifier(num_classes=2, pretrained=False)
    pt_weights = MODEL_PATH.replace(".onnx", ".pt")
    if os.path.exists(pt_weights):
        pt_model.load_state_dict(torch.load(pt_weights, map_location="cpu"))
    else:
        return JSONResponse(status_code=503, content={"error": f"{pt_weights} not found"})

    # Preprocess image into a torch tensor
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image_np = np.array(image)
    transformed = transform(image=image_np)["image"]  # torch tensor

    # Generate Grad-CAM
    heatmap, overlay, pred_class, confidence = generate_gradcam(
        pt_model, transformed, device="cpu"
    )

    # Encode the overlay as base64 PNG
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(overlay)
    ax.axis("off")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0, dpi=100)
    plt.close(fig)
    buf.seek(0)
    heatmap_b64 = base64.b64encode(buf.read()).decode("utf-8")

    return {
        "predicted_class": CLASS_NAMES[pred_class],
        "confidence": float(confidence),
        "heatmap_png_base64": heatmap_b64,
    }