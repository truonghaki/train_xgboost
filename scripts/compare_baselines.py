from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

from security_xgboost.preprocessing import fit_preprocessor


def evaluate(model, x_test, y_test) -> dict:
    start = time.perf_counter()
    pred = model.predict(x_test)
    predict_time = time.perf_counter() - start
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision_macro": float(precision_score(y_test, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, pred, average="weighted", zero_division=0)),
        "prediction_time_seconds": float(predict_time),
        "prediction_time_per_sample_ms": float((predict_time / max(len(x_test), 1)) * 1000),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Random Forest and C4.5-style baselines.")
    parser.add_argument("--sample-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/baseline_comparison.json"))
    args = parser.parse_args()

    train_df = pd.read_csv(args.sample_dir / "train.csv", low_memory=False)
    validation_df = pd.read_csv(args.sample_dir / "validation.csv", low_memory=False)
    test_df = pd.read_csv(args.sample_dir / "test.csv", low_memory=False)

    preprocessor = fit_preprocessor(train_df)
    y_train_label = preprocessor.transform_labels(train_df)
    encoder = LabelEncoder().fit(y_train_label.astype(str))
    x_train = preprocessor.transform_features(train_df)
    y_train = encoder.transform(y_train_label.astype(str))
    x_test = preprocessor.transform_features(test_df)
    y_test = encoder.transform(preprocessor.transform_labels(test_df).astype(str))

    models = {
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
        "c4_5_style_decision_tree": DecisionTreeClassifier(
            criterion="entropy",
            class_weight="balanced",
            random_state=42,
        ),
    }

    results = {
        "sample_dir": str(args.sample_dir),
        "train_rows": int(len(train_df)),
        "validation_rows_unused": int(len(validation_df)),
        "test_rows": int(len(test_df)),
        "classes": [str(label) for label in encoder.classes_],
        "models": {},
        "note": "C4.5 is approximated with a single entropy-based decision tree because scikit-learn does not implement native C4.5 gain ratio/pruning.",
    }
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(x_train, y_train)
        training_time = time.perf_counter() - start
        metrics = evaluate(model, x_test, y_test)
        metrics["training_time_seconds"] = float(training_time)
        results["models"][name] = metrics

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
