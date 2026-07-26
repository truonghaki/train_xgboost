from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data_quality import dataset_profile
from .preprocessing import FittedPreprocessor


def analyze_features(x_train: pd.DataFrame, correlation_threshold: float = 0.95) -> dict:
    variances = x_train.var(numeric_only=True).sort_values()
    constant = variances[variances <= 0].index.tolist()
    near_constant = variances[(variances > 0) & (variances <= 1e-8)].index.tolist()
    corr = x_train.corr(numeric_only=True).abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    high_corr = []
    for col in upper.columns:
        matched = upper.index[upper[col] >= correlation_threshold].tolist()
        for row in matched:
            high_corr.append({"feature_a": str(row), "feature_b": str(col), "correlation": float(upper.loc[row, col])})
    return {
        "constant_features": constant,
        "near_constant_features": near_constant,
        "lowest_variance": {str(k): float(v) for k, v in variances.head(20).to_dict().items()},
        "highest_variance": {str(k): float(v) for k, v in variances.tail(20).to_dict().items()},
        "high_correlation_pairs": high_corr[:200],
    }


def save_benign_baseline(x_train: pd.DataFrame, y_train: pd.Series, reports_dir: Path, models_dir: Path) -> dict:
    benign_mask = y_train.astype(str).eq("Benign")
    benign = x_train.loc[benign_mask]
    if benign.empty:
        benign = x_train
    q1 = benign.quantile(0.25).to_dict()
    q3 = benign.quantile(0.75).to_dict()
    baseline = {
        "sample_count": int(len(benign)),
        "median": {str(k): float(v) for k, v in benign.median(numeric_only=True).to_dict().items()},
        "mean": {str(k): float(v) for k, v in benign.mean(numeric_only=True).to_dict().items()},
        "std": {str(k): float(v) for k, v in benign.std(numeric_only=True).fillna(0).to_dict().items()},
        "q1": {str(k): float(v) for k, v in q1.items()},
        "q3": {str(k): float(v) for k, v in q3.items()},
    }
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "benign_baseline.json").write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    (reports_dir / "benign_baseline.json").write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    return baseline


def write_eda_report(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
    preprocessor: FittedPreprocessor,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    reports_dir: Path,
) -> dict:
    reports_dir.mkdir(parents=True, exist_ok=True)
    profiles = {
        "train": dataset_profile(train_df, "train"),
        "validation": dataset_profile(validation_df, "validation"),
        "test": dataset_profile(test_df, "test"),
    }
    feature_report = analyze_features(x_train)
    report = {
        "datasets": profiles,
        "feature_columns": preprocessor.feature_columns,
        "label_column": preprocessor.label_column,
        "dropped_columns": preprocessor.dropped_columns,
        "train_class_counts": {str(k): int(v) for k, v in y_train.value_counts().to_dict().items()},
        "feature_analysis": feature_report,
    }
    (reports_dir / "eda_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = ["# CICIoT2023 EDA Report", ""]
    for split_name, profile in profiles.items():
        lines.extend(
            [
                f"## {split_name}",
                f"- Rows: {profile['rows']}",
                f"- Columns: {profile['columns']}",
                f"- Label column: {profile['label_column']}",
                f"- Missing values: {profile['missing_values_total']}",
                f"- Inf values: {profile['inf_values_total']}",
                f"- Duplicate rows: {profile['duplicate_rows']}",
                f"- Benign ratio: {profile['benign_ratio']:.6f}",
                f"- Attack ratio: {profile['attack_ratio']:.6f}",
                f"- Imbalance ratio max/min: {profile['imbalance_ratio_max_to_min']:.2f}",
                "",
            ]
        )
    lines.extend(
        [
            "## Feature Checks",
            f"- Feature count: {len(preprocessor.feature_columns)}",
            f"- Constant features: {', '.join(feature_report['constant_features']) or 'None'}",
            f"- Near-constant features: {', '.join(feature_report['near_constant_features']) or 'None'}",
            f"- High-correlation pairs recorded: {len(feature_report['high_correlation_pairs'])}",
        ]
    )
    (reports_dir / "eda_report.md").write_text("\n".join(lines), encoding="utf-8")
    return report
