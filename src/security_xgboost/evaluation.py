from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score


def evaluate_classifier(model, x, y_true, encoder, dangerous_keywords: tuple[str, ...]) -> dict:
    start = time.perf_counter()
    y_pred = model.predict(x)
    prediction_time = time.perf_counter() - start
    labels = list(range(len(encoder.classes_)))
    target_names = [str(name) for name in encoder.classes_]
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    benign_index = int(np.where(encoder.classes_ == "Benign")[0][0]) if "Benign" in encoder.classes_ else None
    attack_to_benign = 0
    attack_total = 0
    if benign_index is not None:
        y_true_arr = np.asarray(y_true)
        y_pred_arr = np.asarray(y_pred)
        attack_mask = y_true_arr != benign_index
        attack_total = int(attack_mask.sum())
        attack_to_benign = int(((y_pred_arr == benign_index) & attack_mask).sum())
    dangerous_recalls = {}
    for class_name in target_names:
        lowered = class_name.lower()
        if any(keyword in lowered for keyword in dangerous_keywords):
            dangerous_recalls[class_name] = float(report.get(class_name, {}).get("recall", 0.0))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": target_names,
        "prediction_time_seconds": float(prediction_time),
        "prediction_time_per_sample_ms": float((prediction_time / max(len(x), 1)) * 1000),
        "attack_to_benign_count": attack_to_benign,
        "attack_to_benign_rate": float(attack_to_benign / max(attack_total, 1)),
        "dangerous_class_recalls": dangerous_recalls,
    }


def validation_score(metrics: dict) -> float:
    dangerous_recalls = list(metrics.get("dangerous_class_recalls", {}).values())
    dangerous_mean = float(np.mean(dangerous_recalls)) if dangerous_recalls else metrics["recall_macro"]
    attack_penalty = metrics.get("attack_to_benign_rate", 0.0)
    speed_penalty = min(metrics.get("prediction_time_per_sample_ms", 0.0) / 10.0, 0.05)
    return (0.55 * metrics["macro_f1"]) + (0.3 * dangerous_mean) + (0.15 * (1.0 - attack_penalty)) - speed_penalty
