import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def find_optimal_threshold(y_true, y_prob, beta=1.0, min_recall=0.92):
    """
    Select threshold by maximizing F-beta for the positive FAKE class.
    beta > 1 favors fake recall, which directly reduces FAKE->REAL errors.
    """
    y_true = np.array(y_true).astype(int).reshape(-1)
    y_prob = np.array(y_prob).astype(float).reshape(-1)

    if len(np.unique(y_true)) < 2:
        return 0.5

    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    thresholds = np.append(thresholds, 1.0)
    beta_sq = beta ** 2
    scores = ((1 + beta_sq) * precisions * recalls) / np.maximum(beta_sq * precisions + recalls, 1e-8)
    if min_recall is not None:
        recall_mask = recalls >= min_recall
        if np.any(recall_mask):
            masked_scores = np.where(recall_mask, scores, -1.0)
            best_idx = int(np.nanargmax(masked_scores))
            return float(np.clip(thresholds[best_idx], 0.02, 0.95))
    best_idx = int(np.nanargmax(scores))
    return float(np.clip(thresholds[best_idx], 0.02, 0.95))


def calculate_metrics(y_true, y_prob, threshold=0.5):
    y_true = np.array(y_true).astype(int).reshape(-1)
    y_prob = np.array(y_prob).astype(float).reshape(-1)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "fake_precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "fake_recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "fake_f1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "real_precision": precision_score(y_true, y_pred, pos_label=0, zero_division=0),
        "real_recall": recall_score(y_true, y_pred, pos_label=0, zero_division=0),
        "real_f1": f1_score(y_true, y_pred, pos_label=0, zero_division=0),
        "threshold_used": float(threshold),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "real_predicted_fake": int(fp),
        "fake_predicted_real": int(fn),
        "false_positive_rate": float(fp / max(fp + tn, 1)),
        "false_negative_rate": float(fn / max(fn + tp, 1)),
        "fake_miss_rate": float(fn / max(fn + tp, 1)),
        "specificity_real": float(tn / max(tn + fp, 1)),
    }
    metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    return metrics


def plot_confusion_matrix(y_true, y_prob, threshold=0.5, save_path=None):
    y_pred = (np.array(y_prob) >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Real", "Fake"], yticklabels=["Real", "Fake"])
    plt.xlabel(f"Predicted Label (Threshold: {threshold:.3f})")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_roc_curve(y_true, y_prob, save_path=None):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (area = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic")
    plt.legend(loc="lower right")

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    plt.close()
