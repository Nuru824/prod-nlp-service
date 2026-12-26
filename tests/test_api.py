from collections import Counter

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.serving import app as app_module
from src.serving.predictor import GOEMOTIONS_LABELS


class DummyPredictor:
    """Fast mock predictor so API tests run in CI without ONNX artifacts."""
    
    def __init__(self) -> None:
        self.thresholds = np.full(len(GOEMOTIONS_LABELS), 0.5, dtype=np.float32)
        
    def predict_proba(self, texts: list[str]) ->  np.ndarray:
        probs = np.full((len(texts), len(GOEMOTIONS_LABELS)), 0.01, dtype=np.float32)
        love_idx = GOEMOTIONS_LABELS.index("love")
        probs[:, love_idx] = 0.95
        return probs
@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(app_module, "predictor", DummyPredictor())
    monkeypatch.setitem(app_module.telemetry, "total_requests", 0)
    monkeypatch.setitem(app_module.telemetry, "total_texts_scored", 0)
    monkeypatch.setitem(app_module.telemetry, "total_latency_ms", 0.0)
    monkeypatch.setitem(app_module.telemetry, "predicted_label_counts", Counter())
    return TestClient(app_module.app)

def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
def test_predict_and_telemetry_metrics(client: TestClient) -> None:
    payload = {"texts": ["i love you honey"]}
    response = client.post("/predict", json=payload)
    
    assert response.status_code == 200
    body = response.json()
    assert len(body["predictions"]) == 1
    assert body["predictions"][0]["labels"] == ["love"]
    assert body["predictions"][0]["scores"]["love"] == 0.95
    assert body["latency_ms"] >= 0.0
    
    # verify /metrics recorded the request and predicted emotion
    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    metrics = metrics_resp.json()
    assert metrics["total_requests"] == 1
    assert metrics["total_texts_scored"] == 1
    assert metrics["top_predicted_emotions"] == {"love": 1}

def test_predict_projects_empty_list(client: TestClient) -> None:
    response = client.post("/predict", json={"texts": []})
    assert response.status_code == 422