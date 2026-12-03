"""
Evaluation metrics module.

The paper reports five metrics:
    Accuracy (AC), Precision (PE), Recall (RE), Specificity (SP), F1 score
"""

from typing import Dict, List

import numpy as np


def compute_metrics_from_confusion(confusion: np.ndarray) -> Dict[str, float]:
    """
    Compute overall metrics from a confusion matrix.

    confusion[i, j]: number of samples with true class i predicted as class j.
    """
    confusion = np.asarray(confusion)
    total = confusion.sum()
    correct = np.trace(confusion)

    accuracy = correct / total if total > 0 else 0.0

    # Accumulate TP/FP/FN/TN for multiclass in a one-vs-rest manner
    tps = np.diag(confusion).astype(float)
    fps = confusion.sum(axis=0) - tps          # other true classes predicted as this class
    fns = confusion.sum(axis=1) - tps          # true class predicted as other classes
    tns = total - (tps + fps + fns)

    precision = np.divide(
        tps, tps + fps, out=np.zeros_like(tps), where=(tps + fps) != 0
    )
    recall = np.divide(
        tps, tps + fns, out=np.zeros_like(tps), where=(tps + fns) != 0
    )
    specificity = np.divide(
        tns, tns + fps, out=np.zeros_like(tns), where=(tns + fps) != 0
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0,
    )

    # Macro average as the overall metric
    return {
        "accuracy": 100.0 * accuracy,
        "precision": 100.0 * precision.mean(),
        "recall": 100.0 * recall.mean(),
        "specificity": 100.0 * specificity.mean(),
        "f1": 100.0 * f1.mean(),
    }


def per_class_accuracy(confusion: np.ndarray, class_names: List[str]) -> Dict[str, float]:
    """Compute per-class recognition accuracy (diagonal / row total)."""
    confusion = np.asarray(confusion, dtype=float)
    result = {}
    for i, name in enumerate(class_names):
        row_sum = confusion[i].sum()
        acc = confusion[i, i] / row_sum if row_sum > 0 else 0.0
        result[name] = 100.0 * acc
    return result


class ConfusionMatrix:
    """Accumulate predictions and compute the confusion matrix."""

    def __init__(self, num_classes: int):
        self.num_classes = num_classes
        self.mat = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, targets, predictions) -> None:
        targets = np.asarray(targets).astype(int).ravel()
        predictions = np.asarray(predictions).astype(int).ravel()
        mask = (targets >= 0) & (targets < self.num_classes)
        np.add.at(
            self.mat,
            (targets[mask], predictions[mask]),
            1,
        )

    def value(self) -> np.ndarray:
        return self.mat.copy()

    def reset(self) -> None:
        self.mat[:] = 0
