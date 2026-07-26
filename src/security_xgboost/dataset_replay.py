from __future__ import annotations

import time
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import METADATA_PATH, TEST_PATH, TRAIN_PATH, VALIDATION_PATH
from .explain import abnormal_features, explain_prediction
from .preprocessing import find_label_column, normalize_attack_label
from .recommendations import recommendation_for, risk_description
from .runtime_features import align_runtime_features, utc_now_iso
from .runtime_monitor import compute_risk, load_runtime_artifacts


SPLIT_PATHS = {
    "test": TEST_PATH,
    "validation": VALIDATION_PATH,
    "train": TRAIN_PATH,
}


def replay_split_path(split: str) -> Path:
    if split == "test" and METADATA_PATH.exists():
        try:
            metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
            current_test_path = Path(str(metadata.get("test_path", "")))
            if current_test_path.exists():
                return current_test_path
        except Exception:
            pass
    return SPLIT_PATHS[split]


def replay_split_row_count(split: str, path: Path) -> int:
    if split == "test" and METADATA_PATH.exists():
        try:
            metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
            test_report = metadata.get("sampling_report", {}).get("test", {})
            if Path(str(test_report.get("output_path", ""))) == path and test_report.get("sampled_rows"):
                return int(test_report["sampled_rows"])
        except Exception:
            pass
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        return max(sum(1 for _ in handle) - 1, 0)


ATTACK_GROUPS = {
    "fragmentation": {
        "keywords": ("Fragmentation",),
        "name": "Tấn công phân mảnh",
        "demo_note": "Đây là tấn công packet-level. Demo chính xác nhất bằng flow thật từ CICIoT2023 hoặc lab Scapy/hping3, không thể tái tạo đầy đủ chỉ bằng HTTP request.",
    },
    "mirai": {
        "keywords": ("Mirai",),
        "name": "Mirai Botnet",
        "demo_note": "Đây là traffic botnet IoT/GRE/UDP packet-level. Flow replay từ CICIoT2023 cho kết quả bám sát model đã học.",
    },
    "spoofing": {
        "keywords": ("Spoofing", "MITM"),
        "name": "Spoofing / Man-in-the-Middle",
        "demo_note": "Đây là hành vi mạng LAN/DNS/ARP. Web app demo không sinh được ARP/DNS spoofing thật; dùng flow dataset hoặc lab mạng riêng.",
    },
    "recon": {
        "keywords": ("Recon", "VulnerabilityScan"),
        "name": "Reconnaissance / Scanning",
        "demo_note": "Có thể demo bằng request quét endpoint trên web, nhưng replay flow CICIoT cho feature packet-level đầy đủ hơn.",
    },
    "web": {
        "keywords": (
            "HTTP_Flood",
            "SlowLoris",
            "DictionaryBruteForce",
            "BrowserHijacking",
            "SqlInjection",
            "CommandInjection",
            "XSS",
            "Backdoor",
            "Uploading",
        ),
        "name": "Web & Exploitation",
        "demo_note": "Có thể demo trực tiếp bằng web runtime; flow replay dùng để đối chiếu model với feature CICIoT thật.",
    },
}


def attack_group(label: str) -> dict:
    for group in ATTACK_GROUPS.values():
        if any(keyword.lower() in label.lower() for keyword in group["keywords"]):
            return group
    if normalize_attack_label(label) == "Benign":
        return {
            "name": "Normal Traffic",
            "demo_note": "Lưu lượng hợp lệ dùng làm đối chứng để so sánh với traffic tấn công.",
        }
    return {
        "name": "Network Attack",
        "demo_note": "Flow được replay từ CICIoT2023 và đưa trực tiếp vào model XGBoost.",
    }


def available_model_labels(models_dir: Path | None = None) -> list[str]:
    artifacts = load_runtime_artifacts(models_dir)
    return [str(label) for label in artifacts["encoder"].classes_]


def find_dataset_row(
    attack_label: str,
    split: str = "test",
    max_chunks: int | None = None,
    chunksize: int = 100_000,
    random_state: int | None = None,
) -> tuple[pd.Series, str, int, Path]:
    path = replay_split_path(split)
    target = normalize_attack_label(attack_label)
    rng = np.random.default_rng(random_state)
    seen = 0
    chosen: pd.Series | None = None
    chosen_index = -1
    for chunk_id, chunk in enumerate(pd.read_csv(path, chunksize=chunksize, low_memory=False)):
        if max_chunks is not None and chunk_id >= max_chunks:
            break
        label_column = find_label_column(chunk)
        labels = chunk[label_column].map(normalize_attack_label)
        matches = chunk.loc[labels.eq(target)]
        if matches.empty:
            seen += len(chunk)
            continue
        local_pos = int(rng.integers(0, len(matches))) if random_state is not None else 0
        chosen = matches.iloc[local_pos].copy()
        chosen_index = seen + int(matches.index[local_pos])
        break
    if chosen is None:
        raise ValueError(f"Không tìm thấy nhãn {attack_label!r} trong split {split}: {path}")
    return chosen, target, chosen_index, path


def predict_dataset_row(
    row: pd.Series,
    true_label: str,
    row_index: int,
    source_path: Path,
    models_dir: Path | None = None,
    artifacts: dict | None = None,
    use_shap: bool = True,
) -> dict:
    artifacts = artifacts or load_runtime_artifacts(models_dir)
    label_column = find_label_column(pd.DataFrame([row]))
    feature_row = row.drop(labels=[label_column], errors="ignore").to_dict()
    x = align_runtime_features(feature_row, artifacts["feature_columns"], artifacts["feature_medians"])
    start = time.perf_counter()
    probabilities = artifacts["model"].predict_proba(x)[0]
    predict_time = time.perf_counter() - start
    pred_id = int(probabilities.argmax())
    attack_type = str(artifacts["encoder"].inverse_transform([pred_id])[0])
    confidence = float(probabilities[pred_id])
    abnormal = abnormal_features(x.iloc[0], artifacts["baseline"], top_n=10)
    explanation = explain_prediction(
        artifacts["model"],
        x.iloc[0],
        artifacts["feature_columns"],
        artifacts["baseline"],
        top_n=10,
        use_shap=use_shap,
    )
    top_indices = probabilities.argsort()[::-1][:5]
    top_predictions = [
        {
            "attack_type": str(artifacts["encoder"].inverse_transform([int(idx)])[0]),
            "confidence": float(probabilities[int(idx)]),
        }
        for idx in top_indices
    ]
    risk = compute_risk(
        attack_type=attack_type,
        confidence=confidence,
        abnormal_count=len(abnormal),
        hint="none",
        hint_count=0.0,
        suspicious_count=0.0,
        error_count=0.0,
    )
    correct = attack_type == true_label
    group = attack_group(true_label)
    warnings = [item for item in risk["warnings"] if item != "chưa có bằng chứng payload/log rõ ràng"]
    if not correct:
        warnings.append("model prediction khác ground truth dataset")
    return {
        "timestamp": utc_now_iso(),
        "source_mode": "CICIoT2023 Flow Replay",
        "source_path": str(source_path),
        "row_index": int(row_index),
        "dataset_ground_truth": true_label,
        "dataset_attack_group": group["name"],
        "dataset_demo_note": group["demo_note"],
        "attack_type": attack_type,
        "model_prediction": attack_type,
        "is_correct": bool(correct),
        "risk_level": risk["risk_level"],
        "risk_score": risk["risk_score"],
        "risk_warnings": warnings,
        "confidence": confidence,
        "model_confidence": confidence,
        "prediction_time_seconds": float(predict_time),
        "payload_attack_hint": "none",
        "request_count": 0,
        "suspicious_count": 0,
        "error_count": 0,
        "top_predictions": top_predictions,
        "abnormal_features": abnormal,
        "top_model_features": explanation["top_model_features"],
        "explainability_method": explanation.get("explainability_method", "feature_importance"),
        "risk_description": risk_description(attack_type, risk["risk_level"]),
        "runtime_problem": (
            f"Replay flow CICIoT2023 thuộc nhóm {group['name']}. Model XGBoost dự đoán {attack_type}; "
            f"ground truth dataset là {true_label}."
        ),
        "recommendation": recommendation_for(attack_type, risk["risk_level"], abnormal),
        "runtime_features": x.iloc[0].to_dict(),
    }


def replay_attack_label(
    attack_label: str,
    split: str = "test",
    random_state: int | None = None,
    models_dir: Path | None = None,
) -> dict:
    row, true_label, row_index, path = find_dataset_row(attack_label, split=split, random_state=random_state)
    return predict_dataset_row(row, true_label, row_index, path, models_dir=models_dir)


def replay_attack_labels_once(
    attack_labels: list[str],
    split: str = "test",
    models_dir: Path | None = None,
) -> list[dict]:
    artifacts = load_runtime_artifacts(models_dir)
    path = replay_split_path(split)
    targets = [normalize_attack_label(label) for label in attack_labels]
    remaining = set(targets)
    selected: dict[str, tuple[int, pd.Series]] = {}
    seen = 0

    for chunk in pd.read_csv(path, chunksize=100_000, low_memory=False):
        label_column = find_label_column(chunk)
        normalized_labels = chunk[label_column].map(normalize_attack_label)
        for target in list(remaining):
            matches = chunk.loc[normalized_labels.eq(target)]
            if matches.empty:
                continue
            selected[target] = (seen + int(matches.index[0]), matches.iloc[0].copy())
            remaining.remove(target)
        if not remaining:
            break
        seen += len(chunk)

    if remaining:
        raise ValueError(f"Khong tim thay nhan trong split {split}: {', '.join(sorted(remaining))}")
    return [
        predict_dataset_row(
            selected[target][1],
            target,
            selected[target][0],
            path,
            models_dir=models_dir,
            artifacts=artifacts,
            use_shap=False,
        )
        for target in targets
    ]


def replay_random_dataset_rows(
    split: str = "test",
    sample_size: int = 10,
    random_state: int | None = 42,
    models_dir: Path | None = None,
    chunksize: int = 100_000,
) -> list[dict]:
    """Replay random CICIoT2023 rows without using labels as model input."""
    path = replay_split_path(split)
    if sample_size <= 0:
        return []

    rng = np.random.default_rng(random_state)
    selected: list[tuple[int, pd.Series, str]] = []
    seen = 0

    for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
        label_column = find_label_column(chunk)
        for local_idx, (_, row) in enumerate(chunk.iterrows()):
            true_label = normalize_attack_label(row[label_column])
            global_idx = seen + int(local_idx)
            item = (global_idx, row.copy(), true_label)
            if len(selected) < sample_size:
                selected.append(item)
            else:
                replace_at = int(rng.integers(0, global_idx + 1))
                if replace_at < sample_size:
                    selected[replace_at] = item
        seen += len(chunk)

    selected.sort(key=lambda item: item[0])
    return [
        predict_dataset_row(row, true_label, row_index, path, models_dir=models_dir)
        for row_index, row, true_label in selected
    ]


def sample_random_dataset_rows(
    split: str = "test",
    sample_size: int = 10,
    random_state: int | None = 42,
    chunksize: int = 100_000,
) -> list[dict]:
    """Sample random CICIoT2023 rows and return features without exposing label in the feature table."""
    path = replay_split_path(split)
    if sample_size <= 0:
        return []

    total_rows = replay_split_row_count(split, path)
    if total_rows <= 0:
        return []
    rng = np.random.default_rng(random_state)
    selected_indices = sorted(rng.choice(total_rows, size=min(sample_size, total_rows), replace=False).tolist())
    selected_set = set(selected_indices)
    sampled_df = pd.read_csv(
        path,
        low_memory=False,
        skiprows=lambda line_no: line_no > 0 and (line_no - 1) not in selected_set,
    )
    label_column = find_label_column(sampled_df)
    samples = []
    for row_index, (_, row) in zip(selected_indices, sampled_df.iterrows()):
        true_label = normalize_attack_label(row[label_column])
        features = row.drop(labels=[label_column], errors="ignore").to_dict()
        samples.append(
            {
                "source_mode": "CICIoT2023 Flow Replay",
                "source_path": str(path),
                "row_index": int(row_index),
                "dataset_ground_truth": true_label,
                "features": features,
            }
        )
    return samples


def predict_sampled_dataset_rows(samples: list[dict], models_dir: Path | None = None) -> list[dict]:
    artifacts = load_runtime_artifacts(models_dir)
    results = []
    for sample in samples:
        row = pd.Series({**sample.get("features", {}), "label": sample.get("dataset_ground_truth")})
        results.append(
            predict_dataset_row(
                row,
                true_label=str(sample.get("dataset_ground_truth")),
                row_index=int(sample.get("row_index")),
                source_path=Path(str(sample.get("source_path"))),
                models_dir=models_dir,
                artifacts=artifacts,
                use_shap=False,
            )
        )
    return results
