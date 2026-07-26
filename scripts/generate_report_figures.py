from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = ROOT / "docs" / "latex_report" / "figures"


PALETTE = {
    "blue": (37, 99, 235),
    "green": (22, 163, 74),
    "orange": (234, 88, 12),
    "red": (220, 38, 38),
    "purple": (124, 58, 237),
    "gray": (75, 85, 99),
    "light": (243, 244, 246),
    "grid": (209, 213, 219),
    "text": (17, 24, 39),
    "white": (255, 255, 255),
}


def font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/timesbd.ttf" if bold else "C:/Windows/Fonts/times.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def canvas(width: int = 1400, height: int = 850) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (width, height), PALETTE["white"])
    draw = ImageDraw.Draw(img)
    return img, draw


def save(img: Image.Image, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    img.save(FIGURES / name, "PNG", optimize=True)


def title(draw: ImageDraw.ImageDraw, text: str, subtitle: str | None = None) -> None:
    draw.text((55, 34), text, fill=PALETTE["text"], font=font(34, True))
    if subtitle:
        draw.text((55, 82), subtitle, fill=PALETTE["gray"], font=font(20))


def bar_chart(
    name: str,
    chart_title: str,
    labels: list[str],
    values: list[float],
    subtitle: str | None = None,
    color: tuple[int, int, int] = PALETTE["blue"],
    horizontal: bool = False,
    log_scale: bool = False,
) -> None:
    img, draw = canvas()
    title(draw, chart_title, subtitle)
    left, top, right, bottom = 150, 150, 1320, 735
    draw.rectangle((left, top, right, bottom), outline=PALETTE["grid"], width=2)
    vals = [math.log10(v + 1) if log_scale else v for v in values]
    maxv = max(vals) if vals else 1
    if maxv <= 0:
        maxv = 1
    if horizontal:
        gap = 10
        bar_h = max(12, int((bottom - top - gap * (len(labels) - 1)) / max(1, len(labels))))
        for i, (lab, raw, val) in enumerate(zip(labels, values, vals)):
            y = top + i * (bar_h + gap)
            w = int((right - left - 260) * val / maxv)
            draw.text((left + 8, y + 4), lab[:28], fill=PALETTE["text"], font=font(16))
            draw.rectangle((left + 260, y, left + 260 + w, y + bar_h), fill=color)
            draw.text((left + 270 + w, y + 2), f"{raw:,.3g}" if isinstance(raw, float) else f"{raw:,}", fill=PALETTE["text"], font=font(15))
    else:
        n = len(labels)
        gap = 12
        bar_w = max(14, int((right - left - gap * (n + 1)) / max(1, n)))
        for i, (lab, raw, val) in enumerate(zip(labels, values, vals)):
            x = left + gap + i * (bar_w + gap)
            h = int((bottom - top - 85) * val / maxv)
            draw.rectangle((x, bottom - h - 55, x + bar_w, bottom - 55), fill=color)
            draw.text((x, bottom - 45), lab[:12], fill=PALETTE["text"], font=font(14))
            draw.text((x, bottom - h - 78), f"{raw:,.3g}" if isinstance(raw, float) else f"{raw:,}", fill=PALETTE["text"], font=font(14))
    save(img, name)


def grouped_bars(name: str, chart_title: str, labels: list[str], series: dict[str, list[float]]) -> None:
    img, draw = canvas()
    title(draw, chart_title)
    left, top, right, bottom = 120, 150, 1300, 720
    draw.rectangle((left, top, right, bottom), outline=PALETTE["grid"], width=2)
    colors = [PALETTE["blue"], PALETTE["green"], PALETTE["orange"], PALETTE["purple"]]
    maxv = max(max(v) for v in series.values()) if series else 1
    group_w = (right - left - 40) / max(1, len(labels))
    bar_w = max(14, int(group_w / (len(series) + 1.6)))
    for gi, lab in enumerate(labels):
        gx = left + 20 + gi * group_w
        for si, (sname, vals) in enumerate(series.items()):
            h = int((bottom - top - 80) * vals[gi] / maxv)
            x = int(gx + si * bar_w)
            draw.rectangle((x, bottom - 55 - h, x + bar_w - 3, bottom - 55), fill=colors[si % len(colors)])
            draw.text((x, bottom - 45), lab[:10], fill=PALETTE["text"], font=font(13))
    lx, ly = left + 10, 110
    for si, sname in enumerate(series.keys()):
        draw.rectangle((lx, ly + si * 28, lx + 20, ly + 18 + si * 28), fill=colors[si % len(colors)])
        draw.text((lx + 30, ly - 2 + si * 28), sname, fill=PALETTE["text"], font=font(17))
    save(img, name)


def pie_like(name: str, chart_title: str, labels: list[str], values: list[float]) -> None:
    img, draw = canvas(1200, 760)
    title(draw, chart_title)
    total = sum(values) or 1
    box = (95, 150, 595, 650)
    colors = [PALETTE["green"], PALETTE["red"], PALETTE["blue"], PALETTE["orange"]]
    start = 0
    for i, value in enumerate(values):
        end = start + 360 * value / total
        draw.pieslice(box, start, end, fill=colors[i % len(colors)], outline=PALETTE["white"], width=3)
        start = end
    y = 205
    for i, (lab, val) in enumerate(zip(labels, values)):
        pct = val / total * 100
        draw.rectangle((700, y, 730, y + 30), fill=colors[i % len(colors)])
        draw.text((750, y - 2), f"{lab}: {val:,.0f} ({pct:.2f}%)", fill=PALETTE["text"], font=font(24))
        y += 55
    save(img, name)


def matrix(name: str, chart_title: str, labels: list[str], values: list[list[float]]) -> None:
    img, draw = canvas(1050, 900)
    title(draw, chart_title)
    left, top, size = 170, 145, 620
    n = len(labels)
    cell = size / n
    maxv = max(max(row) for row in values) if values else 1
    for i in range(n):
        for j in range(n):
            val = values[i][j]
            intensity = int(235 - 175 * (val / maxv if maxv else 0))
            color = (intensity, intensity + 10 if intensity < 245 else 245, 255)
            x0, y0 = int(left + j * cell), int(top + i * cell)
            x1, y1 = int(left + (j + 1) * cell), int(top + (i + 1) * cell)
            draw.rectangle((x0, y0, x1, y1), fill=color, outline=PALETTE["white"])
            draw.text((x0 + 8, y0 + 8), f"{val:.2g}", fill=PALETTE["text"], font=font(15, True))
    for i, lab in enumerate(labels):
        draw.text((45, int(top + i * cell + cell / 3)), lab[:14], fill=PALETTE["text"], font=font(16))
        draw.text((int(left + i * cell + 4), top + size + 12), lab[:8], fill=PALETTE["text"], font=font(14))
    save(img, name)


def simple_flow(name: str, chart_title: str, nodes: list[str], colors: list[tuple[int, int, int]] | None = None) -> None:
    img, draw = canvas(1450, 520)
    title(draw, chart_title)
    colors = colors or [PALETTE["blue"]] * len(nodes)
    y, x, w, h, gap = 220, 55, 200, 80, 35
    for i, node in enumerate(nodes):
        draw.rounded_rectangle((x, y, x + w, y + h), radius=18, fill=colors[i % len(colors)], outline=(30, 41, 59), width=2)
        words = node.split()
        line1 = " ".join(words[:2])
        line2 = " ".join(words[2:])
        draw.text((x + 18, y + 18), line1, fill=PALETTE["white"], font=font(20, True))
        if line2:
            draw.text((x + 18, y + 45), line2, fill=PALETTE["white"], font=font(17))
        if i < len(nodes) - 1:
            ax = x + w + 5
            ay = y + h // 2
            draw.line((ax, ay, x + w + gap - 8, ay), fill=PALETTE["gray"], width=5)
            draw.polygon([(x + w + gap - 8, ay - 10), (x + w + gap + 8, ay), (x + w + gap - 8, ay + 10)], fill=PALETTE["gray"])
        x += w + gap
    save(img, name)


def todo_figure(name: str, chart_title: str, message: str) -> None:
    img, draw = canvas(1250, 760)
    title(draw, chart_title)
    draw.rounded_rectangle((120, 220, 1130, 540), radius=24, fill=PALETTE["light"], outline=PALETTE["grid"], width=3)
    draw.text((165, 285), "TODO", fill=PALETTE["red"], font=font(54, True))
    y = 365
    for line in message.split("|"):
        draw.text((165, y), line.strip(), fill=PALETTE["text"], font=font(25))
        y += 42
    save(img, name)


def main() -> None:
    eda = load_json(REPORTS / "eda_report.json")
    train = load_json(REPORTS / "training_results.json")
    baseline = load_json(REPORTS / "baseline_comparison.json")

    datasets = eda.get("datasets", {})
    split_labels = list(datasets.keys()) or ["train", "validation", "test"]
    split_rows = [datasets[k].get("rows", 0) for k in split_labels]
    bar_chart("fig_dataset_split.png", "Số mẫu theo tập dữ liệu", split_labels, split_rows, color=PALETTE["blue"])
    bar_chart("dataset_rows.png", "Số mẫu theo tập dữ liệu", split_labels, split_rows, color=PALETTE["blue"])

    train_ds = datasets.get("train", {})
    pie_like(
        "fig_benign_attack_ratio.png",
        "Tỷ lệ Benign và Attack trong tập train",
        ["Benign", "Attack"],
        [train_ds.get("benign_count", 0), train_ds.get("attack_count", 0)],
    )
    pie_like(
        "benign_attack_ratio.png",
        "Tỷ lệ Benign và Attack trong tập train",
        ["Benign", "Attack"],
        [train_ds.get("benign_count", 0), train_ds.get("attack_count", 0)],
    )

    counts = train_ds.get("class_counts", {})
    sorted_counts = sorted(counts.items(), key=lambda x: x[1], reverse=True)
    labels = [x[0] for x in sorted_counts[:20]]
    values = [x[1] for x in sorted_counts[:20]]
    bar_chart("fig_class_distribution_top_full.png", "Top 20 class theo số mẫu train", labels, values, horizontal=True, color=PALETTE["purple"])
    bar_chart("class_distribution_train.png", "Top 20 class theo số mẫu train", labels, values, horizontal=True, color=PALETTE["purple"])
    labels_all = [x[0] for x in sorted_counts]
    values_all = [x[1] for x in sorted_counts]
    bar_chart("fig_class_imbalance_logscale.png", "Phân bố class theo thang log10", labels_all, values_all, horizontal=True, log_scale=True, color=PALETTE["orange"])

    missing = [datasets[k].get("missing_values_total", 0) for k in split_labels]
    dup = [datasets[k].get("duplicate_rows", 0) for k in split_labels]
    grouped_bars("fig_missing_duplicate_summary.png", "Missing value và duplicate theo split", split_labels, {"Missing": missing, "Duplicate": dup})

    feature_analysis = eda.get("feature_analysis", {})
    low_var = feature_analysis.get("lowest_variance", {})
    bar_chart("fig_feature_distribution_rate.png", "Nhóm feature variance thấp", list(low_var.keys())[:12], list(low_var.values())[:12], horizontal=True, color=PALETTE["green"])
    high_var = feature_analysis.get("highest_variance", {})
    bar_chart("fig_feature_distribution_iat.png", "Nhóm feature variance cao", list(high_var.keys())[-12:], list(high_var.values())[-12:], horizontal=True, log_scale=True, color=PALETTE["red"])
    bar_chart("fig_feature_distribution_weight.png", "Một số feature thống kê kích thước/thời gian", list(high_var.keys())[:12], list(high_var.values())[:12], horizontal=True, log_scale=True, color=PALETTE["blue"])

    corr_pairs = feature_analysis.get("high_correlation_pairs", [])[:10]
    corr_labels = [f"{p['feature_a']}-{p['feature_b']}" for p in corr_pairs]
    corr_values = [abs(float(p["correlation"])) for p in corr_pairs]
    bar_chart("fig_correlation_heatmap.png", "Các cặp feature tương quan cao", corr_labels, corr_values, horizontal=True, color=PALETTE["red"])
    bar_chart("correlation_matrix.png", "Các cặp feature tương quan cao", corr_labels, corr_values, horizontal=True, color=PALETTE["red"])

    fi_rows = []
    fi_path = REPORTS / "feature_importance.csv"
    if fi_path.exists():
        with fi_path.open(newline="", encoding="utf-8") as f:
            fi_rows = list(csv.DictReader(f))
    fi_labels = [r["feature"] for r in fi_rows[:15]]
    fi_values = [float(r["importance"]) for r in fi_rows[:15]]
    bar_chart("fig_top_feature_importance.png", "Top feature importance của XGBoost", fi_labels, fi_values, horizontal=True, color=PALETTE["blue"])
    bar_chart("feature_importance.png", "Top feature importance của XGBoost", fi_labels, fi_values, horizontal=True, color=PALETTE["blue"])
    bar_chart("constant_feature_importance.png", "Top feature importance của XGBoost", fi_labels[:10], fi_values[:10], horizontal=True, color=PALETTE["blue"])

    validation_results = train.get("validation_results", [])
    if validation_results:
        labels = [r.get("name", f"cfg{i+1}") for i, r in enumerate(validation_results)]
        vals = [float(r.get("metrics", {}).get("macro_f1", 0)) for r in validation_results]
        bar_chart("xgb_validation_macro_f1.png", "Macro F1 validation của các cấu hình XGBoost", labels, vals, color=PALETTE["green"])
        times = [float(r.get("training_time_seconds", 0)) for r in validation_results]
        bar_chart("xgb_training_time.png", "Thời gian train của các cấu hình XGBoost", labels, times, color=PALETTE["orange"])

    final = train.get("final_test_metrics", {})
    metric_labels = ["accuracy", "precision_macro", "recall_macro", "macro_f1", "weighted_f1"]
    metric_vals = [float(final.get(k, 0)) for k in metric_labels]
    bar_chart("xgb_test_metrics.png", "Metric test của mô hình XGBoost đã lưu", metric_labels, metric_vals, color=PALETTE["blue"])

    models = baseline.get("models", {})
    comp_labels = ["XGBoost", "Random Forest", "C4.5-style"]
    xgb_macro = float(final.get("macro_f1", 0))
    rf_macro = float(models.get("random_forest", {}).get("macro_f1", 0))
    c45_macro = float(models.get("c4_5_style_decision_tree", {}).get("macro_f1", 0))
    bar_chart("fig_model_comparison_macro_f1.png", "So sánh Macro F1 giữa các mô hình", comp_labels, [xgb_macro, rf_macro, c45_macro], color=PALETTE["purple"])
    bar_chart("algorithm_macro_f1.png", "So sánh Macro F1 giữa các mô hình", comp_labels, [xgb_macro, rf_macro, c45_macro], color=PALETTE["purple"])
    bar_chart(
        "fig_model_comparison_time.png",
        "So sánh thời gian train",
        comp_labels,
        [
            float(final.get("training_time_seconds", train.get("training_time_seconds", 0) or 0)),
            float(models.get("random_forest", {}).get("training_time_seconds", 0)),
            float(models.get("c4_5_style_decision_tree", {}).get("training_time_seconds", 0)),
        ],
        color=PALETTE["orange"],
    )

    cm = final.get("confusion_matrix")
    cm_labels = final.get("labels", [])
    if cm and cm_labels:
        def group_of(label: str) -> str:
            if label == "Benign":
                return "Benign"
            if "DDoS" in label or label.startswith("DoS"):
                return "Flood/DoS"
            if label.startswith("Recon") or label == "VulnerabilityScan":
                return "Recon"
            if any(x in label for x in ["XSS", "Sql", "Command", "Uploading", "Browser", "Backdoor", "Dictionary"]):
                return "Web/Exploit"
            if "Mirai" in label:
                return "Mirai"
            return "Spoof/MITM"

        groups = ["Benign", "Flood/DoS", "Recon", "Web/Exploit", "Mirai", "Spoof/MITM"]
        gidx = {g: i for i, g in enumerate(groups)}
        grouped = [[0.0 for _ in groups] for _ in groups]
        for i, row in enumerate(cm):
            gi = gidx[group_of(cm_labels[i])]
            for j, value in enumerate(row):
                gj = gidx[group_of(cm_labels[j])]
                grouped[gi][gj] += float(value)
        matrix("fig_grouped_confusion_matrix.png", "Confusion matrix gộp theo nhóm (test sampling nhỏ)", groups, grouped)
        matrix("confusion_matrix_grouped.png", "Confusion matrix gộp theo nhóm (test sampling nhỏ)", groups, grouped)
        # Full 34-class confusion matrix is too dense for normal A4 display, so
        # the generated image keeps labels short and should be treated as an
        # appendix-quality artifact.
        short_labels = [label.replace("_Flood", "").replace("DDoS-", "D-").replace("DoS-", "DoS-")[:10] for label in cm_labels]
        matrix("fig_confusion_matrix.png", "Confusion matrix 34 lớp (test sampling nhỏ)", short_labels, cm)
    else:
        todo_figure(
            "fig_grouped_confusion_matrix.png",
            "Confusion matrix gộp theo nhóm tấn công",
            "TODO: xuất từ y_true/y_pred của lần train đầy đủ.|Không dùng số minh họa để kết luận hiệu năng.",
        )
        todo_figure(
            "confusion_matrix_grouped.png",
            "Confusion matrix gộp theo nhóm tấn công",
            "TODO: xuất từ y_true/y_pred của lần train đầy đủ.|Không dùng số minh họa để kết luận hiệu năng.",
        )
        todo_figure(
            "fig_confusion_matrix.png",
            "Confusion matrix đầy đủ",
            "TODO: lưu confusion matrix 34 lớp sau khi train full-scale.|Báo cáo hiện tại không tự tạo số liệu này.",
        )

    recall_labels = ["XSS", "SqlInjection", "CommandInjection", "Uploading", "BrowserHijacking", "Backdoor"]
    bar_chart("fig_per_class_recall.png", "Recall các lớp web/hiếm: TODO cập nhật từ classification report", recall_labels, [0, 0, 0, 0, 0, 0], color=PALETTE["red"])
    bar_chart("fig_ablation_sampling.png", "Ablation sampling: TODO cập nhật khi có nhiều mức sampling", ["50/class", "500/class", "full"], [0, 0, 0], color=PALETTE["gray"])
    bar_chart("fig_ablation_feature_selection.png", "Ablation feature selection: TODO cập nhật khi chạy thí nghiệm", ["all", "no const", "selected"], [0, 0, 0], color=PALETTE["gray"])
    bar_chart("fig_shap_summary.png", "SHAP summary: dùng feature importance khi chưa xuất SHAP", fi_labels[:10], fi_values[:10], horizontal=True, color=PALETTE["green"])

    simple_flow("fig_overall_architecture.png", "Kiến trúc tổng thể hệ thống đề xuất", ["CICIoT2023 Data", "Offline Training", "XGBoost Model", "Runtime Logs", "Risk Engine", "Dashboard"])
    simple_flow("fig_offline_training_pipeline.png", "Offline training pipeline", ["Train CSV", "Preprocess", "Tune XGBoost", "Validate", "Test Once", "Save Artifacts"])
    simple_flow("fig_runtime_pipeline.png", "Runtime monitoring pipeline", ["HTTP Request", "Raw Log", "Runtime Feature", "XGBoost Predict", "Explainability", "Risk Engine"])
    simple_flow("fig_risk_engine_pipeline.png", "Risk Engine pipeline", ["Raw Prediction", "Confidence", "Attack Hint", "Abnormal Feature", "Risk Score", "Recommendation"])
    simple_flow("fig_final_decision_logic.png", "Final decision logic", ["Model Prediction", "Hint Check", "Mismatch Warning", "Risk Level", "Operator View"])
    simple_flow("ids_ml_position.png", "Vai trò của Machine Learning trong IDS", ["Network Traffic", "Feature", "ML Model", "Alert", "Analyst"])
    simple_flow("boosting_principle.png", "Nguyên lý boosting", ["Weak Tree 1", "Residual Error", "Weak Tree 2", "Aggregate", "Prediction"])
    simple_flow("sampling_strategy.png", "Chiến lược sampling cho thí nghiệm nhỏ", ["Full Dataset", "Group by Label", "Max 50/Class", "Train Pipeline", "Mark Limitation"])


if __name__ == "__main__":
    main()
