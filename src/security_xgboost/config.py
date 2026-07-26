from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data" / "archive" / "CICIoT23"
PROCESSED_DATA_DIR = ROOT_DIR / "data" / "processed"
TRAIN_PATH = DATA_DIR / "train" / "train.csv"
VALIDATION_PATH = DATA_DIR / "validation" / "validation.csv"
TEST_PATH = DATA_DIR / "test" / "test.csv"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
LOGS_DIR = ROOT_DIR / "logs"

MODEL_PATH = MODELS_DIR / "xgb_attack_type.pkl"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder_attack.pkl"
FEATURE_COLUMNS_PATH = MODELS_DIR / "feature_columns.pkl"
FEATURE_MEDIANS_PATH = MODELS_DIR / "feature_medians.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
BENIGN_BASELINE_PATH = MODELS_DIR / "benign_baseline.json"

RAW_REQUEST_LOG_PATH = LOGS_DIR / "raw_requests.jsonl"
EXTRACTED_FEATURES_PATH = LOGS_DIR / "extracted_features.csv"
PREDICTION_HISTORY_PATH = LOGS_DIR / "prediction_history.jsonl"
ALERTS_PATH = LOGS_DIR / "alerts.jsonl"
MONITOR_STATE_PATH = LOGS_DIR / "monitor_state.json"

DEFAULT_LABEL_CANDIDATES = ("label", "Attack Type", "attack_type", "attack", "class")

DROP_COLUMNS = {
    "flow_id",
    "flow id",
    "src_ip",
    "source ip",
    "source_ip",
    "dst_ip",
    "destination ip",
    "destination_ip",
    "timestamp",
    "time",
}

BENIGN_ALIASES = {
    "benign",
    "benigntraffic",
    "benign traffic",
    "normal",
}


@dataclass(frozen=True)
class TrainConfig:
    train_path: Path = TRAIN_PATH
    validation_path: Path = VALIDATION_PATH
    test_path: Path = TEST_PATH
    models_dir: Path = MODELS_DIR
    reports_dir: Path = REPORTS_DIR
    random_state: int = 42
    nrows: int | None = None
    max_rows_per_class: int | None = None
    min_train_rows_per_class: int | None = None
    sample_chunksize: int = 250_000
    force_resample: bool = False
    top_k_features: int | None = None
    use_class_weights: bool = True
    dangerous_attack_keywords: tuple[str, ...] = field(
        default_factory=lambda: ("ddos", "dos", "mirai", "spoofing", "bruteforce", "injection")
    )


XGB_CONFIGS = [
    {
        "name": "hist_balanced_baseline",
        "params": {
            "n_estimators": 350,
            "max_depth": 6,
            "learning_rate": 0.08,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "min_child_weight": 2,
            "reg_lambda": 1.0,
        },
    },
    {
        "name": "hist_regularized",
        "params": {
            "n_estimators": 500,
            "max_depth": 5,
            "learning_rate": 0.05,
            "subsample": 0.85,
            "colsample_bytree": 0.8,
            "min_child_weight": 4,
            "reg_alpha": 0.1,
            "reg_lambda": 2.0,
        },
    },
    {
        "name": "hist_deeper",
        "params": {
            "n_estimators": 450,
            "max_depth": 8,
            "learning_rate": 0.06,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "min_child_weight": 3,
            "reg_lambda": 1.5,
        },
    },
]
