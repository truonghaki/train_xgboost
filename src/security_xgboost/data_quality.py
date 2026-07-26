from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .preprocessing import find_label_column, normalize_attack_label


def load_csv(path: Path, nrows: int | None = None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, nrows=nrows, low_memory=False)


def dataset_profile(df: pd.DataFrame, name: str) -> dict:
    label_column = find_label_column(df)
    numeric = df.drop(columns=[label_column], errors="ignore").apply(pd.to_numeric, errors="coerce")
    inf_count = int(np.isinf(numeric.to_numpy(dtype=np.float64, copy=True)).sum())
    labels = df[label_column].map(normalize_attack_label)
    counts = labels.value_counts(dropna=False)
    benign = int(counts.get("Benign", 0))
    total = int(len(df))
    attack = total - benign
    return {
        "name": name,
        "rows": total,
        "columns": int(df.shape[1]),
        "label_column": label_column,
        "features": [col for col in df.columns if col != label_column],
        "missing_values_total": int(df.isna().sum().sum()),
        "inf_values_total": inf_count,
        "duplicate_rows": int(df.duplicated().sum()),
        "class_counts": {str(k): int(v) for k, v in counts.to_dict().items()},
        "benign_count": benign,
        "attack_count": attack,
        "benign_ratio": float(benign / total) if total else 0.0,
        "attack_ratio": float(attack / total) if total else 0.0,
        "imbalance_ratio_max_to_min": float(counts.max() / max(counts.min(), 1)) if len(counts) else 0.0,
    }
