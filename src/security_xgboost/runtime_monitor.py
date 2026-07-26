from __future__ import annotations

from pathlib import Path

import joblib

from .config import MODEL_PATH
from .explain import load_benign_baseline


def attack_category(attack_type: str) -> str:
    text = str(attack_type).lower()
    if attack_type == "Benign":
        return "benign"
    if "brute" in text or "dictionary" in text:
        return "bruteforce"
    if "mirai" in text:
        return "mirai"
    if "spoof" in text or "mitm" in text:
        return "spoofing"
    if "fragmentation" in text:
        return "fragmentation"
    if "recon" in text or "scan" in text:
        return "scan"
    if "ddos" in text or "dos" in text or "flood" in text:
        return "flood"
    return "other"


def risk_level_from_score(score: float) -> str:
    if score >= 0.82:
        return "Critical"
    if score >= 0.62:
        return "High"
    if score >= 0.42:
        return "Medium"
    if score >= 0.22:
        return "Low"
    return "Informational"


def base_severity(attack_type: str) -> float:
    return {
        "benign": 0.05,
        "scan": 0.45,
        "bruteforce": 0.62,
        "mirai": 0.88,
        "spoofing": 0.76,
        "fragmentation": 0.84,
        "flood": 0.78,
        "other": 0.50,
    }.get(attack_category(attack_type), 0.50)


def compute_risk(
    attack_type: str,
    confidence: float,
    abnormal_count: int,
    hint: str,
    hint_count: float,
    suspicious_count: float,
    error_count: float,
    runtime_profile: str = "",
) -> dict:
    hint_score = min(float(hint_count or 0) / 10.0, 1.0)
    abnormal_score = min(float(abnormal_count or 0) / 6.0, 1.0)
    suspicious_score = min(float(suspicious_count or 0) / 10.0, 1.0)
    error_score = min(float(error_count or 0) / 10.0, 1.0)
    score = min(
        1.0,
        (base_severity(attack_type) * float(confidence or 0) * 0.55)
        + (abnormal_score * 0.22)
        + (hint_score * 0.11)
        + (suspicious_score * 0.08)
        + (error_score * 0.04),
    )
    warnings: list[str] = []
    if confidence < 0.50:
        warnings.append("model confidence thấp")
    if runtime_profile == "clean_http_log" and hint in {"", "none"} and suspicious_count == 0 and error_count == 0:
        warnings.append("chưa có bằng chứng log rõ ràng")
        score = min(score, 0.21)
    return {"risk_score": float(score), "risk_level": risk_level_from_score(score), "warnings": warnings}


def load_runtime_artifacts(models_dir: Path | None = None) -> dict:
    base = models_dir or MODEL_PATH.parent
    return {
        "model": joblib.load(base / "xgb_attack_type.pkl"),
        "encoder": joblib.load(base / "label_encoder_attack.pkl"),
        "feature_columns": joblib.load(base / "feature_columns.pkl"),
        "feature_medians": joblib.load(base / "feature_medians.pkl"),
        "baseline": load_benign_baseline(base / "benign_baseline.json"),
    }
