import numpy as np
from sklearn.metrics import f1_score


def find_optimal_thresholds(
        probs: np.ndarray,
        targets: np.ndarray,
        step: float = 0.05
    ) -> np.ndarray:
    """Finds the probability threshold (between 0.1 and 0.9) that maximizes F1 per class"""
    num_classes = targets.shape[1]
    candidate_thresholds = np.arange(0.10, 0.95, step)
    best_thresholds = np.full(num_classes, 0.5, dtype=np.float32)
    
    for c in range(num_classes):
        best_f1 = -1.0
        best_t = 0.5
        for t in candidate_thresholds:
            preds = probs[:, c] >= t
            score = f1_score(targets[:, c], preds, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_t = t
        best_thresholds[c] = best_t
    return best_thresholds

def compute_multilabel_metrics(
        probs: np.ndarray,
        targets: np.ndarray,
        thresholds: np.ndarray
    ) -> dict[str, float]:
    """Applies per-class thresholds and returns macro and micro f1 scores"""
    # convert probs (shape: N, 28) to binary predictions (0 or 1)
    preds = (probs >= thresholds).astype(int)
    macro_f1 = f1_score(targets, preds, average="macro", zero_division=0)
    micro_f1 = f1_score(targets, preds, average="micro", zero_division=0)
    
    return {"macro_f1": float(macro_f1), "micro_f1": float(micro_f1)}

# quick test
if __name__ == "__main__":
    targets = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
    probs = np.array([[0.35, 0.20], [0.10, 0.80], [0.40, 0.75], [0.05, 0.15]])
    thresholds = find_optimal_thresholds(probs, targets)
    print("Optimal thresholds:", thresholds)
    
    multilabel_metrics = compute_multilabel_metrics(probs, targets, thresholds)
    print("Multilabel metrics:", multilabel_metrics)