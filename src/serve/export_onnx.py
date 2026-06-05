"""
Export a trained PyTorch model to ONNX format.

ONNX = Open Neural Network Exchange.
It captures the model's computation graph (every matrix multiply, every activation)
in a framework-agnostic format. The result is a single .onnx file that can be
loaded by ONNX Runtime, TensorRT, or any other inference engine — no PyTorch needed.
"""

import torch
import onnx
import onnxruntime as ort
import numpy as np


def export_to_onnx(model, save_path="outputs/model.onnx", img_size=224):
    """
    Export a trained BreastHistoClassifier to ONNX.

    Args:
        model: trained PyTorch model (already has .load_state_dict done)
        save_path: where to write the .onnx file
        img_size: input image size (224 for ResNet)

    The key step is torch.onnx.export, which:
      1. Feeds a dummy input through the model
      2. Traces every operation PyTorch performs
      3. Records that trace as an ONNX graph
      4. Saves the graph + weights to a file
    """
    model.eval()
    model.cpu()

    # Dummy input — same shape as a real batch of 1 image.
    # The values don't matter; PyTorch just traces the operations.
    dummy_input = torch.randn(1, 3, img_size, img_size)

    # Export
    torch.onnx.export(
        model,
        dummy_input,
        save_path,
        input_names=["image"],             # name the input node
        output_names=["logits"],           # name the output node
        dynamic_axes={
            "image": {0: "batch_size"},    # allow variable batch size
            "logits": {0: "batch_size"},
        },
        opset_version=17,                  # ONNX operator set version
    )

    print(f"ONNX model exported to {save_path}")

    # Verify: load it back and check the graph is valid
    onnx_model = onnx.load(save_path)
    onnx.checker.check_model(onnx_model)
    print("ONNX model validation passed.")

    return save_path


def verify_onnx(pytorch_model, onnx_path="outputs/model.onnx", img_size=224):
    """
    Verify that the ONNX model produces the same outputs as the PyTorch model.

    This catches export bugs — if the numbers don't match within tolerance,
    something went wrong in the trace.
    """
    pytorch_model.eval()
    pytorch_model.cpu()

    # Same input for both models
    test_input = torch.randn(1, 3, img_size, img_size)

    # PyTorch output
    with torch.no_grad():
        pt_output = pytorch_model(test_input).numpy()

    # ONNX Runtime output
    session = ort.InferenceSession(onnx_path)
    ort_output = session.run(None, {"image": test_input.numpy()})[0]

    # Compare — should be nearly identical (tiny float differences are normal)
    max_diff = np.max(np.abs(pt_output - ort_output))
    print(f"Max difference between PyTorch and ONNX: {max_diff:.8f}")

    assert max_diff < 1e-4, f"Outputs diverge! Max diff: {max_diff}"
    print("Verification passed — ONNX matches PyTorch output.")