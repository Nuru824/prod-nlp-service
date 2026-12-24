import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

GOEMOTIONS_LABELS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral",
]
class EmotionPredictor:
    """Pure CPU ONNX inference engine decoupled from web frameworks."""
    def __init__(self, artifacts_dir: Path, max_length: int=128) -> None:
        self.max_length = max_length
        # 1. load self.session = ort.InferenceSession(str(artifacts_dir / "model.onnx"))
        self.session = ort.InferenceSession(str(artifacts_dir / "model.onnx"))
        # 2. load self.tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(artifacts_dir / "tokenizer")
        # 3. Load thresholds from artifacts_dir / "thresholds.json" as np.ndarray
        with open(artifacts_dir / "thresholds.json", "r") as f:
            self.thresholds = np.array(json.load(f), dtype=np.float32)
    def predict_proba(self, texts: list[str]) -> np.ndarray:
        # 4. tokenize texts with return_tensors="np", padding=True, truncation=True, max_length=self.max_length
        encoded = self.tokenizer(texts, return_tensors="np", padding=True, truncation=True, max_length=self.max_length)
        logits = self.session.run(
            ["logits"],
            {
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
            },
        )[0]
        return 1.0 / (1.0 + np.exp(-logits))      # return sigmoid logits

    def predict(self, texts: list[str]) -> list[list[str]]:
        probs = self.predict_proba(texts)
        results = []
        for row_probs in probs:
            active = [
                GOEMOTIONS_LABELS[i]
                for i, p in enumerate(row_probs)
                if p >= self.thresholds[i]
            ]
            results.append(active)
        return results
if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    predictor = EmotionPredictor(artifacts_dir=project_root / "artifacts")
    sample_texts = ["I am so grateful for your help!", "This is frustrating."]
    print("Probabilities shape: ", predictor.predict_proba(sample_texts))
    print("Predicted labels: ", predictor.predict(sample_texts))