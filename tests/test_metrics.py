import numpy as np

from src.training.metrics import compute_multilabel_metrics, find_optimal_thresholds


def test_find_optimal_thresholds_improves_f1():
    targets = np.array(
        [
            [1, 0],
            [0, 1],
            [1, 1],
            [0, 0],
        ]
    )
    
    # class 0 positives sit at 0.35 and 0.40 (missed by a standard 0.5 cutoff)
    probs = np.array(
        [
            [0.35, 0.20],
            [0.10, 0.80],
            [0.40, 0.75],
            [0.05, 0.15],
        ]
    )
    
    default_metrics = compute_multilabel_metrics(probs, targets, np.array([0.5, 0.5]))
    optimal_thresholds = find_optimal_thresholds(probs, targets)
    tuned_metrics = compute_multilabel_metrics(probs, targets, optimal_thresholds)
    
    assert optimal_thresholds[0] <= 0.35 
    assert optimal_thresholds[1] <= 0.75
    assert tuned_metrics["macro_f1"] > default_metrics["macro_f1"]
    assert tuned_metrics["macro_f1"] == 1.0
    assert tuned_metrics["micro_f1"] == 1.0
    
def test_zero_positive_class_does_not_crash():
    """Ensures a rare emotions with 0 positives in a small validation slice doesn't raise errors."""
    targets = np.zeros((4, 3), dtype=int)
    probs = np.random.uniform(0.0, 0.4, size=(4, 3))
    
    thresholds = find_optimal_thresholds(probs, targets)
    metrics = compute_multilabel_metrics(probs, targets, thresholds)
    
    assert thresholds.shape == (3,)
    assert metrics["macro_f1"] == 0.0
    assert metrics["micro_f1"] == 0.0