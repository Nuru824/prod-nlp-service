# Production Multi-Label Emotion Classification Service

End-to-end ML engineering pipeline classifying text across 28 emotion categories (GoEmotions), built with modular Python, data validation, per-class threshold calibration, ONNX CPU inference, FastAPI, Docker, and GitHub Actions CI.

**Live Demo:** [Try the Multi-Label Emotion Classifier on render](https://prod-nlp-service.onrender.com/docs)

## Architecture
1. **Data Contracts & Splitting (`src/data/`):** Pandera schema enforcement + multi-label stratified train/val/test splits stored as typed Parquet files.
2. **Training & Calibration (`src/training/`):** Mixed-precision (`fp16`) DistilBERT fine-tuning with `BCEWithLogitsLoss`, followed by per-class F1 probability threshold optimization (`thresholds.json`) and ONNX graph export (`model.onnx`).
3. **CPU Inference & Telemetry (`src/serving/`):** Decoupled `EmotionPredictor` running on `onnxruntime` (~32 ms CPU latency) exposed via FastAPI (`/predict`, `/health`, `/metrics`).
4. **Automated Testing & CI (`tests/`, `.github/workflows/`):** Unit, gradient, single-batch overfit, and behavioral invariance tests enforced via `ruff` and `pytest` on every push.

## Quickstart
```bash
# Run test suite
pytest -v

# Start local inference server
uvicorn src.serving.app:app --reload

# Build and run production container
docker build -t prod-nlp-service .
docker run -p 8000:8000 prod-nlp-service
```
