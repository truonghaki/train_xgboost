from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from .config import BENIGN_ALIASES, DEFAULT_LABEL_CANDIDATES, DROP_COLUMNS


def find_label_column(df: pd.DataFrame) -> str:
    lowered = {col.lower(): col for col in df.columns}
    for candidate in DEFAULT_LABEL_CANDIDATES:
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]
    raise ValueError(f"Cannot find label column. Tried: {DEFAULT_LABEL_CANDIDATES}")


def normalize_attack_label(value: object) -> str:
    text = str(value).strip()
    text = re.sub(r"\s+", " ", text)
    canonical = text.lower().replace("_", " ").replace("-", " ").strip()
    if canonical.replace(" ", "") in BENIGN_ALIASES or canonical in BENIGN_ALIASES:
        return "Benign"
    return text.replace(" ", "_")


def detect_drop_columns(columns: list[str], label_column: str) -> list[str]:
    drops: list[str] = []
    for col in columns:
        normalized = col.strip().lower()
        if col == label_column:
            continue
        if normalized in DROP_COLUMNS:
            drops.append(col)
    return drops


@dataclass
class FittedPreprocessor:
    label_column: str
    feature_columns: list[str]
    feature_medians: dict[str, float]
    dropped_columns: list[str]

    def transform_features(self, df: pd.DataFrame) -> pd.DataFrame:
        data = df.drop(columns=[self.label_column], errors="ignore")
        data = data.drop(columns=self.dropped_columns, errors="ignore")
        data = data.reindex(columns=self.feature_columns)
        data = data.apply(pd.to_numeric, errors="coerce")
        data = data.replace([np.inf, -np.inf], np.nan)
        return data.fillna(self.feature_medians).astype(np.float32)

    def transform_labels(self, df: pd.DataFrame) -> pd.Series:
        return df[self.label_column].map(normalize_attack_label)

    def save(self, models_dir: Path) -> None:
        models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.feature_columns, models_dir / "feature_columns.pkl")
        joblib.dump(self.feature_medians, models_dir / "feature_medians.pkl")
        payload = {
            "label_column": self.label_column,
            "dropped_columns": self.dropped_columns,
            "feature_count": len(self.feature_columns),
        }
        (models_dir / "preprocessor_metadata.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def fit_preprocessor(train_df: pd.DataFrame, label_column: str | None = None) -> FittedPreprocessor:
    label = label_column or find_label_column(train_df)
    dropped = detect_drop_columns(list(train_df.columns), label)
    features = train_df.drop(columns=[label], errors="ignore").drop(columns=dropped, errors="ignore")
    features = features.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    medians = features.median(numeric_only=True).fillna(0.0).to_dict()
    feature_columns = list(features.columns)
    return FittedPreprocessor(
        label_column=label,
        feature_columns=feature_columns,
        feature_medians={str(k): float(v) for k, v in medians.items()},
        dropped_columns=dropped,
    )


def fit_label_encoder(labels: pd.Series, models_dir: Path) -> LabelEncoder:
    encoder = LabelEncoder()
    encoder.fit(labels.astype(str))
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(encoder, models_dir / "label_encoder_attack.pkl")
    return encoder


def filter_known_labels(labels: pd.Series, encoder: LabelEncoder) -> pd.Series:
    known = set(encoder.classes_)
    return labels.astype(str).isin(known)
