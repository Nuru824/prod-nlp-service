import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.serving.predictor import GOEMOTIONS_LABELS, EmotionPredictor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
predictor: EmotionPredictor | None = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor
    predictor = EmotionPredictor(artifacts_dir=PROJECT_ROOT / "artifacts")
    yield
app = FastAPI(title="Multi-Label Emotion Classifier API", lifespan=lifespan)

class PredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=32)

class PredictionItem(BaseModel):
    text: str
    labels: list[str]
    scores: dict[str, float]

class PredictResponse(BaseModel):
    predictions: list[PredictionItem]
    latency_ms: float

@app.get("/health")
def health_check()-> dict[str, str]:
    return {"status": "ok"}

@app.post("/predict")
def predict(request: PredictRequest) -> PredictResponse:
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    start = time.perf_counter()
    
    # 1. Run ONNX inference once to get probabilities and apply per-class thresholds
    probs = predictor.predict_proba(request.texts)
    predictions = []
    
    for text, row_probs in zip(request.texts, probs):
        active_labels = [
            GOEMOTIONS_LABELS[i]
            for i, p in enumerate(row_probs)
            if p >= predictor.thresholds[i]
        ]
        
        scores = {
            label: round(float(p), 4)
            for label, p in zip(GOEMOTIONS_LABELS, row_probs)
        }
        predictions.append(
            PredictionItem(text=text, labels=active_labels, scores=scores)
        )
        
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return PredictResponse(predictions=predictions, latency_ms=latency_ms)