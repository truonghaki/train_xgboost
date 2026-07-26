from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from .config import METADATA_PATH, MODEL_PATH, TrainConfig, XGB_CONFIGS
from .data_quality import load_csv
from .eda import save_benign_baseline, write_eda_report
from .evaluation import evaluate_classifier, validation_score
from .explain import feature_importance_frame
from .preprocessing import filter_known_labels, fit_label_encoder, fit_preprocessor
from .sampling import sample_all_splits


def _xgb_model(params: dict, num_classes: int, random_state: int) -> XGBClassifier:
    return XGBClassifier(
        objective="multi:softprob",
        num_class=num_classes,
        eval_metric="mlogloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=random_state,
        **params,
    )


def _prepare_split(df: pd.DataFrame, preprocessor, encoder, split_name: str):
    labels = preprocessor.transform_labels(df)
    known_mask = filter_known_labels(labels, encoder)
    if not bool(known_mask.all()):
        unknown = sorted(set(labels.loc[~known_mask].astype(str)))
        print(f"[WARN] {split_name}: dropped {int((~known_mask).sum())} rows with labels unseen in train: {unknown}")
    df = df.loc[known_mask].copy()
    labels = labels.loc[known_mask]
    return preprocessor.transform_features(df), encoder.transform(labels.astype(str))


def train_pipeline(config: TrainConfig) -> dict:
    config.models_dir.mkdir(parents=True, exist_ok=True)
    config.reports_dir.mkdir(parents=True, exist_ok=True)

    train_path = config.train_path
    validation_path = config.validation_path
    test_path = config.test_path
    sampling_report = None
    if config.max_rows_per_class:
        print(f"Sampling up to {config.max_rows_per_class} rows per class for each split...")
        train_path, validation_path, test_path, sampling_report = sample_all_splits(
            config.train_path,
            config.validation_path,
            config.test_path,
            max_rows_per_class=config.max_rows_per_class,
            random_state=config.random_state,
            chunksize=config.sample_chunksize,
            force=config.force_resample,
            min_train_rows_per_class=config.min_train_rows_per_class,
        )

    print("Loading train/validation/test without merging splits...")
    train_df = load_csv(train_path, nrows=config.nrows)
    validation_df = load_csv(validation_path, nrows=config.nrows)
    test_df = load_csv(test_path, nrows=config.nrows)

    preprocessor = fit_preprocessor(train_df)
    y_train_labels = preprocessor.transform_labels(train_df)
    encoder = fit_label_encoder(y_train_labels, config.models_dir)
    x_train = preprocessor.transform_features(train_df)
    y_train = encoder.transform(y_train_labels.astype(str))
    x_val, y_val = _prepare_split(validation_df, preprocessor, encoder, "validation")
    x_test, y_test = _prepare_split(test_df, preprocessor, encoder, "test")

    preprocessor.save(config.models_dir)
    write_eda_report(train_df, validation_df, test_df, preprocessor, x_train, y_train_labels, config.reports_dir)
    save_benign_baseline(x_train, y_train_labels, config.reports_dir, config.models_dir)

    sample_weight = None
    if config.use_class_weights:
        sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)

    results: list[dict] = []
    best_entry: dict | None = None
    best_model = None
    for model_config in XGB_CONFIGS:
        print(f"Training {model_config['name']}...")
        model = _xgb_model(model_config["params"], len(encoder.classes_), config.random_state)
        start = time.perf_counter()
        model.fit(x_train, y_train, sample_weight=sample_weight, eval_set=[(x_val, y_val)], verbose=False)
        training_time = time.perf_counter() - start
        val_metrics = evaluate_classifier(model, x_val, y_val, encoder, config.dangerous_attack_keywords)
        entry = {
            "name": model_config["name"],
            "params": model_config["params"],
            "training_time_seconds": float(training_time),
            "validation_metrics": val_metrics,
            "selection_score": validation_score(val_metrics),
        }
        results.append(entry)
        if best_entry is None or entry["selection_score"] > best_entry["selection_score"]:
            best_entry = entry
            best_model = model

    if config.top_k_features:
        importances = feature_importance_frame(best_model, preprocessor.feature_columns)
        selected_features = importances.head(config.top_k_features)["feature"].tolist()
        print(f"Retraining best config on top {len(selected_features)} selected features...")
        x_train_sel = x_train[selected_features]
        x_val_sel = x_val[selected_features]
        selected_weight = sample_weight
        selected_model = _xgb_model(best_entry["params"], len(encoder.classes_), config.random_state)
        start = time.perf_counter()
        selected_model.fit(x_train_sel, y_train, sample_weight=selected_weight, eval_set=[(x_val_sel, y_val)], verbose=False)
        training_time = time.perf_counter() - start
        val_metrics = evaluate_classifier(selected_model, x_val_sel, y_val, encoder, config.dangerous_attack_keywords)
        selected_entry = {
            "name": f"{best_entry['name']}_top_{len(selected_features)}_features",
            "params": best_entry["params"],
            "training_time_seconds": float(training_time),
            "validation_metrics": val_metrics,
            "selection_score": validation_score(val_metrics),
            "selected_features": selected_features,
        }
        results.append(selected_entry)
        if selected_entry["selection_score"] >= best_entry["selection_score"]:
            best_entry = selected_entry
            best_model = selected_model
            preprocessor.feature_columns = selected_features
            preprocessor.save(config.models_dir)
            x_test = x_test[selected_features]

    print(f"Best validation model: {best_entry['name']}")
    test_metrics = evaluate_classifier(best_model, x_test[preprocessor.feature_columns], y_test, encoder, config.dangerous_attack_keywords)
    joblib.dump(best_model, MODEL_PATH)

    importance_path = config.reports_dir / "feature_importance.csv"
    feature_importance_frame(best_model, preprocessor.feature_columns).to_csv(importance_path, index=False)
    metadata = {
        "model_name": best_entry["name"],
        "created_at_utc": pd.Timestamp.utcnow().isoformat(),
        "train_path": str(train_path),
        "validation_path": str(validation_path),
        "test_path": str(test_path),
        "source_train_path": str(config.train_path),
        "source_validation_path": str(config.validation_path),
        "source_test_path": str(config.test_path),
        "nrows_per_split": config.nrows,
        "max_rows_per_class": config.max_rows_per_class,
        "min_train_rows_per_class": config.min_train_rows_per_class,
        "sampling_report": sampling_report,
        "classes": [str(cls) for cls in encoder.classes_],
        "feature_count": len(preprocessor.feature_columns),
        "label_column": preprocessor.label_column,
        "selection_criteria": "validation Macro F1, dangerous attack recall, attack-to-benign penalty, predict speed",
        "validation_results": results,
        "final_test_metrics": test_metrics,
        "artifacts": {
            "model": str(MODEL_PATH),
            "label_encoder": str(config.models_dir / "label_encoder_attack.pkl"),
            "feature_columns": str(config.models_dir / "feature_columns.pkl"),
            "feature_medians": str(config.models_dir / "feature_medians.pkl"),
            "benign_baseline": str(config.models_dir / "benign_baseline.json"),
            "feature_importance": str(importance_path),
        },
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (config.reports_dir / "training_results.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train XGBoost attack type detector on CICIoT2023 splits.")
    parser.add_argument("--nrows", type=int, default=None, help="Optional rows per split for smoke tests.")
    parser.add_argument(
        "--max-rows-per-class",
        type=int,
        default=None,
        help="Create/use stratified sampled split CSVs with at most this many rows per label.",
    )
    parser.add_argument(
        "--min-train-rows-per-class",
        type=int,
        default=None,
        help="Oversample only the training split so every present class has at least this many rows.",
    )
    parser.add_argument("--sample-chunksize", type=int, default=250_000, help="Rows per chunk while sampling large CSVs.")
    parser.add_argument("--force-resample", action="store_true", help="Regenerate sampled CSVs even if they exist.")
    parser.add_argument("--top-k-features", type=int, default=None, help="Optional feature selection by importance.")
    parser.add_argument("--no-class-weights", action="store_true", help="Disable balanced sample weights.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = train_pipeline(
        TrainConfig(
            nrows=args.nrows,
            max_rows_per_class=args.max_rows_per_class,
            min_train_rows_per_class=args.min_train_rows_per_class,
            sample_chunksize=args.sample_chunksize,
            force_resample=args.force_resample,
            top_k_features=args.top_k_features,
            use_class_weights=not args.no_class_weights,
        )
    )
    print(json.dumps({"best_model": metadata["model_name"], "test_macro_f1": metadata["final_test_metrics"]["macro_f1"]}, indent=2))


if __name__ == "__main__":
    main()
