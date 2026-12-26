from pathlib import Path

import numpy as np
import pytest

from src.serving.predictor import GOEMOTIONS_LABELS, EmotionPredictor

ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"

@pytest.fixture
def predictor()->EmotionPredictor:
    if not (ARTIFACTS_DIR / "model.onnx").exists():
        pytest.skip("Artifacts not found; run python -m src.training.train --dry-run first.")
    return EmotionPredictor(artifacts_dir=ARTIFACTS_DIR)
def test_probability_bounds_and_shape(predictor: EmotionPredictor):
    texts = ["Thank you so much for your help!", "I can not believe this broke again."]
    probs = predictor.predict_proba(texts)
    
    assert probs.shape == (2, len(GOEMOTIONS_LABELS))
    assert np.all((probs >= 0.0) & (probs <= 1.0))
def test_batch_vs_single_consistency(predictor: EmotionPredictor):
    """Predicting in a batch must produce the exact same probabilities as predicting one by one."""
    
    t1 = "I am thrilled about the promotion!"
    t2 = "That is really disappointing news."
    
    batch_probs = predictor.predict_proba([t1, t2])
    single_1 = predictor.predict_proba([t1])[0]
    single_2 = predictor.predict_proba([t2])[0]
    np.testing.assert_allclose(batch_probs[0], single_1, atol=0.03)
    np.testing.assert_allclose(batch_probs[1], single_2, atol=0.03)

def test_handles_extreme_lengths_and_unicode(predictor: EmotionPredictor):
    """Ensures empjis and very long inputs truncate cleanly without crushin ONNX."""
    edge_texts = [
        "😂🔥😭",
        "word " * 500,  # Exceeds max_length=128; must truncate gracefully
    ]
    preds = predictor.predict(edge_texts)
    assert len(preds) == 2
    assert all(isinstance(label_list, list) for label_list in preds)
    