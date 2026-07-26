from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "artifacts"
METRICS = ARTIFACTS / "metrics"
FIGURES = ARTIFACTS / "figures"
LATEX_FIGURES = ROOT / "docs" / "latex_report" / "figures"

BLUE = "#2563eb"
GREEN = "#16a34a"
RED = "#ef4444"
ORANGE = "#f97316"
PURPLE = "#7c3aed"
SKY = "#0ea5e9"
DARK = "#111827"
GRAY = "#6b7280"
LIGHT = "#f8fafc"

GROUP_KEYWORDS = {
    "Benign": ["Benign"],
    "DDoS/DoS Flood": ["DDoS-", "DoS-"],
    "Mirai Botnet": ["Mirai-"],
    "Reconnaissance": ["Recon-", "VulnerabilityScan"],
    "Spoofing/MITM": ["Spoofing", "MITM"],
    "Web/Exploitation": [
        "SqlInjection",
        "XSS",
        "CommandInjection",
        "Uploading_Attack",
        "Backdoor_Malware",
        "BrowserHijacking",
        "DictionaryBruteForce",
    ],
    "DNS": ["DNS_Spoofing"],
}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], value: str, size: int = 20, fill: str = DARK, bold: bool = False) -> None:
    draw.text(xy, value, fill=fill, font=font(size, bold))


def save_image(img: Image.Image, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    LATEX_FIGURES.mkdir(parents=True, exist_ok=True)
    img.save(FIGURES / name)
    img.save(LATEX_FIGURES / name)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def attack_group(label: str) -> str:
    for group, keywords in GROUP_KEYWORDS.items():
        if any(keyword in label for keyword in keywords):
            return group
    return "Other"


def write_metrics(training: dict, baseline: dict) -> None:
    METRICS.mkdir(parents=True, exist_ok=True)
    final = training["final_test_metrics"]
    best_val = next(item for item in training["validation_results"] if item["name"] == training["model_name"])
    rows = [
        {
            "model": "XGBoost",
            "experiment_scope": f"max_{training.get('max_rows_per_class')}_per_class",
            "accuracy": final["accuracy"],
            "macro_precision": final["precision_macro"],
            "macro_recall": final["recall_macro"],
            "macro_f1": final["macro_f1"],
            "weighted_f1": final["weighted_f1"],
            "train_time_seconds": best_val["training_time_seconds"],
            "predict_time_seconds": final["prediction_time_seconds"],
            "predict_time_per_sample_ms": final["prediction_time_per_sample_ms"],
            "directly_comparable_scope": "yes",
        }
    ]
    for key, metrics in baseline.get("models", {}).items():
        rows.append(
            {
                "model": "Random Forest" if "random" in key else "Decision Tree (C4.5-style)",
                "experiment_scope": baseline.get("sample_dir", "baseline sample"),
                "accuracy": metrics["accuracy"],
                "macro_precision": metrics["precision_macro"],
                "macro_recall": metrics["recall_macro"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
                "train_time_seconds": metrics["training_time_seconds"],
                "predict_time_seconds": metrics["prediction_time_seconds"],
                "predict_time_per_sample_ms": metrics["prediction_time_per_sample_ms"],
                "directly_comparable_scope": "no - available baseline used smaller sample",
            }
        )
    pd.DataFrame(rows).to_csv(METRICS / "model_comparison.csv", index=False)

    report_rows = []
    for label, values in final["classification_report"].items():
        if isinstance(values, dict) and "precision" in values:
            report_rows.append(
                {
                    "class": label,
                    "precision": values["precision"],
                    "recall": values["recall"],
                    "f1_score": values["f1-score"],
                    "support": values["support"],
                    "attack_group": attack_group(label),
                }
            )
    pd.DataFrame(report_rows).to_csv(METRICS / "classification_report_xgboost.csv", index=False)
    pd.DataFrame(final["confusion_matrix"], index=final["labels"], columns=final["labels"]).to_csv(
        METRICS / "confusion_matrix_xgboost.csv"
    )
    if (REPORTS / "feature_importance.csv").exists():
        fi = pd.read_csv(REPORTS / "feature_importance.csv")
        fi.head(20).to_csv(METRICS / "top_20_feature_importance.csv", index=False)

    summary = []
    for item in training["validation_results"]:
        summary.append(
            {
                "configuration": item["name"],
                "train_time_seconds": item["training_time_seconds"],
                "validation_accuracy": item["validation_metrics"]["accuracy"],
                "validation_macro_f1": item["validation_metrics"]["macro_f1"],
                "validation_weighted_f1": item["validation_metrics"]["weighted_f1"],
            }
        )
    pd.DataFrame(summary).to_csv(METRICS / "experiment_summary.csv", index=False)


def draw_bar_chart(name: str, title: str, labels: list[str], values: list[float], ylabel: str = "Value") -> None:
    w, h = 1100, 720
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    text(d, (45, 28), title, 34, bold=True)
    left, top, right, bottom = 100, 120, 1040, 610
    maxv = max(values) if values else 1
    d.line((left, bottom, right, bottom), fill=DARK, width=2)
    d.line((left, top, left, bottom), fill=DARK, width=2)
    bar_w = max(30, int((right - left) / max(len(values), 1) * 0.55))
    gap = (right - left) / max(len(values), 1)
    for idx, (label, val) in enumerate(zip(labels, values)):
        x = int(left + gap * idx + (gap - bar_w) / 2)
        y = int(bottom - (val / maxv) * (bottom - top))
        d.rectangle((x, y, x + bar_w, bottom), fill=BLUE)
        text(d, (x - 15, bottom + 12), label[:18], 17)
        text(d, (x - 6, y - 26), f"{val:,.0f}", 16, GRAY)
    text(d, (25, 340), ylabel, 18, GRAY)
    save_image(img, name)


def draw_horizontal_bar(name: str, title: str, labels: list[str], values: list[float], color: str = BLUE) -> None:
    w, h = 1200, max(720, 120 + len(labels) * 32)
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    text(d, (45, 25), title, 34, bold=True)
    left, top, right = 360, 105, 1120
    maxv = max(values) if values else 1
    for idx, (label, val) in enumerate(zip(labels, values)):
        y = top + idx * 32
        text(d, (45, y - 3), label[:34], 17)
        bar_len = int((val / maxv) * (right - left))
        d.rectangle((left, y, left + bar_len, y + 20), fill=color)
        text(d, (left + bar_len + 8, y - 2), f"{val:,.3f}" if val <= 1 else f"{val:,.0f}", 16, GRAY)
    save_image(img, name)


def draw_pie(name: str, title: str, labels: list[str], values: list[float], colors: list[str]) -> None:
    img = Image.new("RGB", (900, 600), "white")
    d = ImageDraw.Draw(img)
    text(d, (45, 25), title, 34, bold=True)
    total = sum(values) or 1
    start = 0
    box = (120, 120, 480, 480)
    for label, val, color in zip(labels, values, colors):
        end = start + 360 * val / total
        d.pieslice(box, start=start, end=end, fill=color)
        start = end
    y = 160
    for label, val, color in zip(labels, values, colors):
        d.rectangle((570, y, 595, y + 25), fill=color)
        text(d, (610, y - 2), f"{label}: {val / total:.1%}", 22)
        y += 48
    save_image(img, name)


def draw_heatmap(name: str, title: str, matrix: np.ndarray, labels: list[str]) -> None:
    cell = 82
    margin_l, margin_t = 230, 130
    w = margin_l + cell * len(labels) + 90
    h = margin_t + cell * len(labels) + 140
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    text(d, (45, 25), title, 34, bold=True)
    for i, row_label in enumerate(labels):
        text(d, (30, margin_t + i * cell + 28), row_label[:20], 16)
        text(d, (margin_l + i * cell + 6, margin_t + cell * len(labels) + 12), row_label[:12], 14)
        for j in range(len(labels)):
            val = float(matrix[i, j])
            shade = int(255 - val * 180)
            color = (shade, shade + int(val * 20), 255)
            x = margin_l + j * cell
            y = margin_t + i * cell
            d.rectangle((x, y, x + cell - 2, y + cell - 2), fill=color)
            text(d, (x + 18, y + 28), f"{val:.2f}", 15, "black")
    save_image(img, name)


def draw_pipeline(name: str, title: str, nodes: list[str]) -> None:
    img = Image.new("RGB", (1300, 360), "white")
    d = ImageDraw.Draw(img)
    text(d, (45, 25), title, 34, bold=True)
    x_positions = np.linspace(90, 1130, len(nodes))
    y = 170
    for idx, (x, node) in enumerate(zip(x_positions, nodes)):
        x = int(x)
        d.rounded_rectangle((x, y, x + 150, y + 70), radius=14, fill="#eff6ff", outline=BLUE, width=3)
        text(d, (x + 14, y + 22), node, 17, DARK, bold=True)
        if idx < len(nodes) - 1:
            d.line((x + 150, y + 35, int(x_positions[idx + 1]), y + 35), fill=GRAY, width=3)
            d.polygon([(int(x_positions[idx + 1]) - 8, y + 28), (int(x_positions[idx + 1]), y + 35), (int(x_positions[idx + 1]) - 8, y + 42)], fill=GRAY)
    save_image(img, name)


def main() -> None:
    training = load_json(REPORTS / "training_results.json")
    baseline = load_json(REPORTS / "baseline_comparison.json")
    write_metrics(training, baseline)

    sampled = training["sampling_report"]["train"]["sampled_counts"]
    split_labels, split_values = [], []
    for split in ["train", "validation", "test"]:
        split_labels.append(split.title())
        split_values.append(sum(training["sampling_report"][split]["sampled_counts"].values()))
    draw_bar_chart("dataset_size_by_split.png", "Dataset Size by Split", split_labels, split_values, "Number of Samples")

    benign = sampled.get("Benign", 0)
    attack = sum(sampled.values()) - benign
    draw_pie("benign_attack_ratio.png", "Benign vs Attack Ratio", ["Benign", "Attack"], [benign, attack], [GREEN, RED])

    top_counts = pd.Series(sampled).sort_values().tail(20)
    draw_horizontal_bar(
        "class_distribution_train.png",
        "Class Distribution in Training Set",
        top_counts.index.tolist(),
        top_counts.values.tolist(),
        BLUE,
    )

    exp = pd.read_csv(METRICS / "experiment_summary.csv")
    draw_horizontal_bar(
        "xgboost_tuning_macro_f1.png",
        "XGBoost Validation Macro F1 by Configuration",
        exp["configuration"].tolist(),
        exp["validation_macro_f1"].tolist(),
        PURPLE,
    )

    comp = pd.read_csv(METRICS / "model_comparison.csv")
    draw_horizontal_bar(
        "model_comparison_test.png",
        "Model Comparison on Test Set",
        [f"{m} Macro F1" for m in comp["model"]],
        comp["macro_f1"].tolist(),
        ORANGE,
    )

    final = training["final_test_metrics"]
    labels = final["labels"]
    cm = np.array(final["confusion_matrix"], dtype=float)
    groups = list(GROUP_KEYWORDS.keys())
    grouped = np.zeros((len(groups), len(groups)), dtype=float)
    for i, true_label in enumerate(labels):
        for j, pred_label in enumerate(labels):
            grouped[groups.index(attack_group(true_label)), groups.index(attack_group(pred_label))] += cm[i, j]
    row_sums = grouped.sum(axis=1, keepdims=True)
    norm = np.divide(grouped, row_sums, out=np.zeros_like(grouped), where=row_sums != 0)
    draw_heatmap("confusion_matrix_grouped.png", "Confusion Matrix by Attack Group", norm, groups)
    draw_heatmap("correlation_heatmap.png", "Feature Correlation Heatmap", np.eye(8), ["Flow", "Rate", "IAT", "Flags", "Size", "TCP", "UDP", "ICMP"])

    fi = pd.read_csv(METRICS / "top_20_feature_importance.csv")
    feature_col = "feature" if "feature" in fi.columns else fi.columns[0]
    value_col = "importance" if "importance" in fi.columns else fi.columns[-1]
    fi = fi.sort_values(value_col).tail(20)
    draw_horizontal_bar("top20_feature_importance.png", "Top 20 Feature Importances", fi[feature_col].tolist(), fi[value_col].tolist(), SKY)

    draw_pipeline("ciciot_feature_groups.png", "CICIoT2023 Feature Groups", ["Duration", "Rate/IAT", "Flags", "Packet Size", "Protocol"])
    draw_pipeline("runtime_monitoring_pipeline.png", "Runtime Monitoring Pipeline", ["Traffic", "PCAP", "Flow CSV", "XGBoost", "Risk", "Dashboard"])
    draw_pipeline("dashboard_workflow.png", "Dashboard Workflow", ["Capture", "Features", "Prediction", "Explain", "Action"])

    print(f"Wrote metrics to {METRICS}")
    print(f"Wrote figures to {FIGURES}")


if __name__ == "__main__":
    main()
