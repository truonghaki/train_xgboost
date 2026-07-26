from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable
from urllib.parse import unquote_plus

import numpy as np
import pandas as pd

from .config import EXTRACTED_FEATURES_PATH, RAW_REQUEST_LOG_PATH


HTTP_METHOD_WEIGHTS = {
    "GET": 1.0,
    "POST": 2.0,
    "PUT": 2.2,
    "PATCH": 2.4,
    "DELETE": 2.8,
    "HEAD": 0.8,
    "OPTIONS": 0.8,
}


ATTACK_HINTS = {
    "sql": ["union", "select", "drop", "or 1=1", "'--", "information_schema", "sqlmap"],
    "xss": ["<script", "javascript:", "onerror=", "onload=", "alert("],
    "scan": [
        "../",
        "/admin",
        "/wp-admin",
        "/etc/passwd",
        ".env",
        ".git/config",
        "nmap",
        "nikto",
        "gobuster",
        "dirbuster",
        "server-status",
        "phpinfo",
        "backup",
        "recon",
        "vulnerabilityscan",
    ],
    "bruteforce": ["login", "password", "passwd", "hydra", "credential", "administrator"],
    "flood": ["flood", "ddos", "dos-", "slowloris", "mirai", "fragmentation"],
    "spoofing": ["spoofing", "mitm", "arp", "dns"],
}


@dataclass(frozen=True)
class RuntimeFlow:
    flow_id: str
    source_ip: str
    window_start: str
    window_end: str
    window_bucket: int
    logs: list[dict]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_ts(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        lines = handle.readlines()
    if limit is not None:
        lines = lines[-limit:]
    rows = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _contains_any(text: str, needles: Iterable[str]) -> bool:
    lowered = text.lower()
    return any(needle in lowered for needle in needles)


def detect_attack_hints(log: dict) -> list[str]:
    text = unquote_plus(" ".join(
        str(log.get(key, ""))
        for key in ("path", "query", "body_preview", "user_agent", "attack_tag")
    )).lower()
    return [name for name, patterns in ATTACK_HINTS.items() if _contains_any(text, patterns)]


def group_logs_into_flows(logs: list[dict], window_seconds: int = 10) -> list[RuntimeFlow]:
    buckets: dict[tuple[str, int], list[dict]] = {}
    for log in logs:
        try:
            ts = parse_ts(log["timestamp"])
        except Exception:
            continue
        source_ip = str(log.get("source_ip") or "unknown")
        bucket = int(ts.timestamp()) // window_seconds
        buckets.setdefault((source_ip, bucket), []).append(log)

    flows = []
    for (source_ip, bucket), bucket_logs in sorted(buckets.items(), key=lambda item: item[0][1]):
        timestamps = [parse_ts(row["timestamp"]) for row in bucket_logs]
        fingerprint = f"{source_ip}:{bucket}:{len(bucket_logs)}:{bucket_logs[0].get('timestamp', '')}"
        flow_id = hashlib.sha1(fingerprint.encode("utf-8")).hexdigest()[:16]
        flows.append(
            RuntimeFlow(
                flow_id=flow_id,
                source_ip=source_ip,
                window_start=min(timestamps).isoformat(),
                window_end=max(timestamps).isoformat(),
                window_bucket=bucket,
                logs=sorted(bucket_logs, key=lambda row: row["timestamp"]),
            )
        )
    return flows


def extract_ciciot_like_features(flow: RuntimeFlow) -> dict[str, float | str]:
    logs = flow.logs
    count = len(logs)
    timestamps = [parse_ts(row["timestamp"]) for row in logs]
    duration = max((max(timestamps) - min(timestamps)).total_seconds(), 0.001) if timestamps else 0.001
    body_lengths = [float(row.get("body_length", 0) or 0) for row in logs]
    header_lengths = [float(row.get("header_length", 0) or 0) for row in logs]
    status_codes = [int(row.get("status", 0) or 0) for row in logs]
    methods = Counter(str(row.get("method", "GET")).upper() for row in logs)
    paths = [str(row.get("path", "")) for row in logs]
    queries = [str(row.get("query", "")) for row in logs]
    hints = [hint for row in logs for hint in detect_attack_hints(row)]
    hint_counts = Counter(hints)
    request_sizes = [body + header for body, header in zip(body_lengths, header_lengths)]
    iats = [
        (timestamps[idx] - timestamps[idx - 1]).total_seconds()
        for idx in range(1, len(timestamps))
    ] or [duration]
    rate = count / duration
    avg_size = float(np.mean(request_sizes)) if request_sizes else 0.0
    std_size = float(np.std(request_sizes)) if request_sizes else 0.0
    min_size = float(np.min(request_sizes)) if request_sizes else 0.0
    max_size = float(np.max(request_sizes)) if request_sizes else 0.0
    total_size = float(np.sum(request_sizes)) if request_sizes else 0.0
    tcp_like = sum(1 for row in logs if str(row.get("scheme", "http")).startswith("http"))
    udp_like = hint_counts.get("flood", 0)
    post_like = methods.get("POST", 0) + methods.get("PUT", 0) + methods.get("PATCH", 0)
    suspicious_count = sum(1 for row in logs if row.get("is_suspicious") or detect_attack_hints(row))
    error_count = sum(1 for status in status_codes if status >= 400)
    method_weight = sum(HTTP_METHOD_WEIGHTS.get(method, 1.0) * value for method, value in methods.items())
    clean_http_window = suspicious_count == 0 and error_count == 0 and not hints
    scan_like = hint_counts.get("scan", 0) + max(len(set(paths)) - 8, 0)
    flood_like = hint_counts.get("flood", 0) + max(count - 30, 0)
    active_probe_count = float(max(scan_like, 0) + max(flood_like, 0) + suspicious_count + error_count)
    if clean_http_window:
        # Runtime input is HTTP request log, while CICIoT2023 is flow-level.
        # For clean web logs, avoid pretending every request is a TCP SYN/ACK.
        # Otherwise normal browsing with many valid requests looks like probing.
        model_count = float(min(count, 8))
        model_rate = float(min(rate, 4.0))
        duration_model = float(min(duration * 100.0, 150.0))
        header_metric = float(np.mean(header_lengths)) if header_lengths else 0.0
        total_size_metric = avg_size
        variance_metric = float(min(np.var(request_sizes), 2.0)) if request_sizes else 0.0
        covariance_metric = variance_metric * max(model_count, 1.0)
        ack_count_metric = 0.0
        syn_count_metric = 0.0
        weight_metric = float(min(method_weight + len(set(paths)) * 0.25 + len(set(queries)) * 0.1, 6.0))
    else:
        model_count = float(count)
        model_rate = float(rate)
        duration_model = float(duration * 1000.0)
        header_metric = float(np.sum(header_lengths))
        total_size_metric = total_size
        variance_metric = float(np.var(request_sizes)) if request_sizes else 0.0
        covariance_metric = variance_metric * max(count, 1)
        ack_count_metric = float(max(error_count, hint_counts.get("flood", 0), hint_counts.get("scan", 0)))
        syn_count_metric = float(max(active_probe_count, model_rate if hint_counts.get("flood", 0) else 0.0))
        weight_metric = float(method_weight + suspicious_count + len(set(paths)) + len(set(queries)))
    protocol_type = 6.0 if tcp_like >= udp_like else 17.0
    if any("icmp" in str(row.get("attack_tag", "")).lower() for row in logs):
        protocol_type = 1.0

    feature_row = {
        "flow_duration": duration,
        "Header_Length": header_metric,
        "Protocol Type": protocol_type,
        "Duration": duration_model,
        "Rate": model_rate,
        "Srate": model_rate,
        "Drate": error_count / duration,
        "fin_flag_number": float(methods.get("DELETE", 0) > 0),
        "syn_flag_number": float(active_probe_count > 0 or hint_counts.get("flood", 0) > 0),
        "rst_flag_number": float(error_count > 0),
        "psh_flag_number": float(post_like > 0),
        "ack_flag_number": float(count > 0),
        "ece_flag_number": float(suspicious_count > 2),
        "cwr_flag_number": float(error_count > 3),
        "ack_count": ack_count_metric,
        "syn_count": syn_count_metric,
        "fin_count": float(methods.get("DELETE", 0)),
        "urg_count": float(suspicious_count),
        "rst_count": float(error_count),
        "HTTP": 1.0,
        "HTTPS": float(any(str(row.get("scheme", "")).lower() == "https" for row in logs)),
        "DNS": 0.0,
        "Telnet": 0.0,
        "SMTP": 0.0,
        "SSH": 0.0,
        "IRC": 0.0,
        "TCP": float(tcp_like > 0),
        "UDP": float(protocol_type == 17.0),
        "DHCP": 0.0,
        "ARP": float("arp" in " ".join(paths).lower()),
        "ICMP": float(protocol_type == 1.0),
        "IPv": 1.0,
        "LLC": 1.0,
        "Tot sum": total_size_metric,
        "Min": min_size,
        "Max": max_size,
        "AVG": avg_size,
        "Std": std_size,
        "Tot size": total_size_metric,
        "IAT": float(np.mean(iats)) * 1_000_000.0,
        "Number": model_count,
        "Magnitue": math.sqrt(max(total_size, 0.0)),
        "Radius": std_size * math.sqrt(2.0),
        "Covariance": covariance_metric,
        "Variance": variance_metric,
        "Weight": weight_metric,
        "flow_id": flow.flow_id,
        "source_ip": flow.source_ip,
        "window_start": flow.window_start,
        "window_end": flow.window_end,
        "window_bucket": float(flow.window_bucket),
        "request_count": float(count),
        "suspicious_count": float(suspicious_count),
        "error_count": float(error_count),
        "unique_path_count": float(len(set(paths))),
        "attack_hint_count": float(len(hints)),
        "payload_attack_hint": hint_counts.most_common(1)[0][0] if hint_counts else "none",
        "payload_attack_hints": ";".join(f"{name}:{count}" for name, count in hint_counts.most_common()),
        "runtime_feature_profile": "clean_http_log" if clean_http_window else "suspicious_http_log",
        "runtime_feature_warning": (
            "HTTP request log sạch: các feature packet-level không quan sát được sẽ được impute bằng Benign baseline trước khi đưa vào XGBoost."
            if clean_http_window
            else ""
        ),
    }
    return feature_row


def align_runtime_features(feature_row: dict, feature_columns: list[str], feature_medians: dict[str, float]) -> pd.DataFrame:
    row = {feature: feature_row.get(feature, np.nan) for feature in feature_columns}
    df = pd.DataFrame([row])
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    return df.fillna(feature_medians).astype(np.float32)


def save_extracted_features(rows: list[dict], path: Path = EXTRACTED_FEATURES_PATH) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def load_raw_request_logs(path: Path = RAW_REQUEST_LOG_PATH, limit: int | None = None) -> list[dict]:
    return read_jsonl(path, limit=limit)
