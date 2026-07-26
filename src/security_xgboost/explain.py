from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_benign_baseline(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def feature_importance_frame(model, feature_columns: list[str]) -> pd.DataFrame:
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    else:
        values = np.zeros(len(feature_columns), dtype=float)
    return pd.DataFrame({"feature": feature_columns, "importance": values}).sort_values("importance", ascending=False)


def abnormal_features(row: pd.Series, baseline: dict, top_n: int = 10) -> list[dict]:
    median = baseline.get("median", {})
    q1 = baseline.get("q1", {})
    q3 = baseline.get("q3", {})
    findings = []
    for feature, value in row.items():
        med = float(median.get(feature, 0.0))
        iqr = float(q3.get(feature, med) - q1.get(feature, med))
        denom = iqr if abs(iqr) > 1e-12 else 1.0
        robust_distance = abs(float(value) - med) / denom
        if robust_distance >= 3.0:
            findings.append(
                {
                    "feature": feature,
                    "value": float(value),
                    "benign_median": med,
                    "robust_distance": float(robust_distance),
                }
            )
    return sorted(findings, key=lambda item: item["robust_distance"], reverse=True)[:top_n]


def explain_prediction(
    model,
    row: pd.Series,
    feature_columns: list[str],
    baseline: dict,
    top_n: int = 10,
    use_shap: bool = True,
) -> dict:
    method = "feature_importance"
    importance = feature_importance_frame(model, feature_columns).head(top_n)
    if not use_shap:
        return {
            "explainability_method": method,
            "top_model_features": importance.to_dict(orient="records"),
            "abnormal_features_vs_benign": abnormal_features(row, baseline, top_n=top_n),
        }
    try:
        import shap

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(pd.DataFrame([row], columns=feature_columns))
        values = np.asarray(shap_values)
        if values.ndim == 3:
            values = values[0, :, :]
            class_scores = np.abs(values).sum(axis=0)
            values = values[:, int(np.argmax(class_scores))]
        elif values.ndim == 2:
            values = values[0]
        values = np.abs(np.asarray(values, dtype=float)).reshape(-1)
        importance = pd.DataFrame({"feature": feature_columns, "importance": values}).sort_values(
            "importance", ascending=False
        ).head(top_n)
        method = "shap"
    except Exception:
        importance = importance.head(top_n)
    return {
        "explainability_method": method,
        "top_model_features": importance.to_dict(orient="records"),
        "abnormal_features_vs_benign": abnormal_features(row, baseline, top_n=top_n),
    }
