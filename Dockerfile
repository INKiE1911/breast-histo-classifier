FROM python:3.11-slim

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

# Python deps — serving only, no torch training overhead
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

# Copy application code and model
COPY src/ src/
COPY outputs/model.onnx outputs/model.onnx
COPY outputs/best_model.pt outputs/best_model.pt

ENV MODEL_PATH=outputs/model.onnx
ENV PYTHONPATH=/app

EXPOSE 8000

CMD ["uvicorn", "src.serve.app:app", "--host", "0.0.0.0", "--port", "8000"]