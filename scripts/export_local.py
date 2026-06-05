import torch
import onnx
import onnxruntime as ort
import os

from src.models.classifier import BreastHistoClassifier

model = BreastHistoClassifier(num_classes=2, pretrained=False)
model.load_state_dict(torch.load("outputs/best_model.pt", map_location="cpu"))
model.eval()

dummy = torch.randn(1, 3, 224, 224)
torch.onnx.export(model, dummy, "outputs/model.onnx",
    input_names=["image"], output_names=["logits"],
    dynamic_axes={"image": {0: "batch_size"}, "logits": {0: "batch_size"}},
    opset_version=17)

m = onnx.load("outputs/model.onnx")
onnx.save_model(m, "outputs/model_internal.onnx", save_as_external_data=False)
os.replace("outputs/model_internal.onnx", "outputs/model.onnx")
if os.path.exists("outputs/model.onnx.data"):
    os.remove("outputs/model.onnx.data")

sess = ort.InferenceSession("outputs/model.onnx")
out = sess.run(None, {"image": dummy.numpy()})[0]
print(f"ONNX output shape: {out.shape}")
print("Export with internal weights — done.")
