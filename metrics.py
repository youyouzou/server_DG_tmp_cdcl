from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


def compute_classification_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, Any]:
    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    return {
        "acc": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": cm,
    }


def save_confusion_matrix_figure(
    cm: np.ndarray,
    save_path: str,
    class_names: Optional[List[str]] = None,
    normalize: bool = False,
    title: str = "Confusion Matrix",
    cmap: str = "Blues",
) -> None:
    cm = np.asarray(cm, dtype=np.float64)

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        cm_to_show = cm / row_sums
    else:
        cm_to_show = cm

    num_classes = cm.shape[0]

    plt.figure(figsize=(8, 6))
    im = plt.imshow(cm_to_show, interpolation="nearest", cmap=cmap)
    plt.title(title, fontsize=14)
    plt.colorbar(im, fraction=0.046, pad=0.04)

    tick_marks = np.arange(num_classes)
    if class_names is not None and len(class_names) == num_classes:
        plt.xticks(tick_marks, class_names, rotation=45, ha="right", fontsize=10)
        plt.yticks(tick_marks, class_names, fontsize=10)
    else:
        plt.xticks(tick_marks, [str(i) for i in range(num_classes)], fontsize=10)
        plt.yticks(tick_marks, [str(i) for i in range(num_classes)], fontsize=10)

    fmt = ".2f" if normalize else "d"
    thresh = cm_to_show.max() / 2.0 if cm_to_show.size > 0 else 0.0

    for i in range(num_classes):
        for j in range(num_classes):
            value = cm_to_show[i, j]
            text_value = format(value, fmt) if normalize else str(int(cm[i, j]))
            plt.text(
                j,
                i,
                text_value,
                horizontalalignment="center",
                verticalalignment="center",
                color="white" if value > thresh else "black",
                fontsize=9,
            )

    plt.ylabel("True Label", fontsize=12)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
