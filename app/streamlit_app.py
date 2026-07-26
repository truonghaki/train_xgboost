from __future__ import annotations

import socket
import sys
import threading
from datetime import datetime
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra_path in (ROOT / "src", ROOT / ".deps", ROOT):
    text = str(extra_path)
    if text not in sys.path:
        sys.path.insert(0, text)

import pandas as pd
import streamlit as st

from security_xgboost.dataset_replay import (
    available_model_labels,
    predict_sampled_dataset_rows,
    replay_attack_label,
    replay_attack_labels_once,
    sample_random_dataset_rows,
)
from security_xgboost.pcap_predict import (
    PCAP_CAPTURE_DIR,
    capture_packets,
    list_tshark_interfaces,
    predict_flow_csv,
    predict_pcap_file,
    save_uploaded_file,
)
from web_app.app import DemoRequestHandler


st.set_page_config(page_title="XGBoost IDS", layout="wide")

SERVER: ThreadingHTTPServer | None = None
SERVER_THREAD: threading.Thread | None = None

FEATURE_DESCRIPTIONS = {
    "flow_duration": "Thời gian tồn tại của flow.",
    "Header_Length": "Tổng độ dài header trong flow.",
    "Protocol Type": "Giao thức IP: TCP=6, UDP=17, ICMP=1.",
    "Duration": "Thời lượng flow theo đơn vị model.",
    "Rate": "Tốc độ packet/giây.",
    "Srate": "Tốc độ packet hướng gửi.",
    "Drate": "Tốc độ packet hướng phản hồi.",
    "syn_count": "Số packet SYN.",
    "ack_count": "Số packet ACK.",
    "rst_count": "Số packet RST.",
    "fin_count": "Số packet FIN.",
    "urg_count": "Số packet URG.",
    "Tot size": "Tổng kích thước packet.",
    "Tot sum": "Tổng kích thước packet.",
    "Min": "Kích thước packet nhỏ nhất.",
    "Max": "Kích thước packet lớn nhất.",
    "AVG": "Kích thước packet trung bình.",
    "Std": "Độ lệch chuẩn kích thước packet.",
    "IAT": "Thời gian trung bình giữa các packet.",
    "Number": "Số packet trong flow.",
    "Magnitue": "Độ lớn tổng quát của flow.",
    "Radius": "Độ phân tán kích thước packet.",
    "Covariance": "Độ đồng biến của kích thước packet.",
    "Variance": "Phương sai kích thước packet.",
    "Weight": "Trọng số tổng hợp của flow.",
    "HTTP": "Flow liên quan HTTP.",
    "HTTPS": "Flow liên quan HTTPS.",
    "DNS": "Flow liên quan DNS.",
    "TCP": "Flow dùng TCP.",
    "UDP": "Flow dùng UDP.",
    "ICMP": "Flow dùng ICMP.",
    "ARP": "Flow liên quan ARP.",
}


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.2rem; max-width: 1380px; }
        [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] { visibility: hidden; height: 0; }
        .app-title { font-size: 2.25rem; font-weight: 800; color: #0f172a; line-height: 1.15; margin-bottom: .25rem; }
        .app-subtitle { color: #475569; font-size: 1rem; margin-bottom: 1.1rem; }
        .panel { border: 1px solid #dbe3ef; background: #ffffff; border-radius: 8px; padding: 1rem; margin: .35rem 0 1rem 0; }
        div[data-testid="stMetric"] { background: #ffffff; border: 1px solid #dbe3ef; border-radius: 8px; padding: .85rem 1rem; }
        div[data-testid="stMetric"] label { color: #475569 !important; font-weight: 650; }
        div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: #0f172a !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_pct(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{float(value) * 100:.2f}%"


def short_label(value: object, limit: int = 34) -> str:
    text = str(value or "-")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def get_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def launcher_url(port: int) -> str:
    return f"http://{get_lan_ip()}:{int(port)}/attack-launcher"


def server_status() -> str:
    return "Đang chạy" if SERVER is not None else "Đã dừng"


def start_demo_server(port: int) -> None:
    global SERVER, SERVER_THREAD
    if SERVER is not None:
        return
    SERVER = ThreadingHTTPServer(("0.0.0.0", int(port)), DemoRequestHandler)
    SERVER_THREAD = threading.Thread(target=SERVER.serve_forever, daemon=True)
    SERVER_THREAD.start()
    st.session_state.demo_port = int(port)


def stop_demo_server() -> None:
    global SERVER, SERVER_THREAD
    if SERVER is not None:
        SERVER.shutdown()
        SERVER.server_close()
    SERVER = None
    SERVER_THREAD = None


def prediction_table(results: list[dict]) -> pd.DataFrame:
    rows = []
    for idx, item in enumerate(results, start=1):
        rows.append(
            {
                "flow_id": idx,
                "model_prediction": item.get("attack_type") or item.get("model_prediction"),
                "confidence": round(float(item.get("model_confidence") or item.get("confidence") or 0), 4),
                "risk_level": item.get("risk_level"),
                "risk_score": round(float(item.get("risk_score") or 0), 4),
                "matched_features": item.get("matched_feature_count", 46),
                "packets_or_number": item.get("request_count", 0),
                "ground_truth": item.get("dataset_ground_truth", "-"),
            }
        )
    return pd.DataFrame(rows)


def render_dataset_overall_dashboard(results: list[dict]) -> None:
    rows = []
    for item in results:
        ground_truth = item.get("dataset_ground_truth")
        if not ground_truth:
            continue
        prediction = item.get("attack_type") or item.get("model_prediction")
        rows.append(
            {
                "ground_truth": str(ground_truth),
                "prediction": str(prediction),
                "correct": bool(item.get("is_correct", prediction == ground_truth)),
                "confidence": float(item.get("model_confidence") or item.get("confidence") or 0),
                "risk_score": float(item.get("risk_score") or 0),
                "risk_level": str(item.get("risk_level") or "-"),
            }
        )
    if not rows:
        return

    df = pd.DataFrame(rows)
    total = int(len(df))
    correct = int(df["correct"].sum())
    wrong = total - correct
    accuracy = correct / total if total else 0.0
    mean_confidence = float(df["confidence"].mean()) if total else 0.0
    mean_risk = float(df["risk_score"].mean()) if total else 0.0

    st.subheader("Kết quả tổng thể trên mẫu random test.csv")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Tổng mẫu", total)
    c2.metric("Dự đoán đúng", correct)
    c3.metric("Dự đoán sai", wrong)
    c4.metric("Accuracy", format_pct(accuracy))
    c5.metric("Confidence TB", format_pct(mean_confidence))

    r1, r2 = st.columns([1, 2])
    risk_counts = (
        df["risk_level"]
        .value_counts()
        .rename_axis("risk_level")
        .reset_index(name="số lượng")
    )
    r1.metric("Risk Score TB", f"{mean_risk:.2f}")
    r1.dataframe(risk_counts, use_container_width=True, hide_index=True)

    label_summary = (
        df.groupby("ground_truth", as_index=False)
        .agg(
            total=("correct", "size"),
            correct=("correct", "sum"),
            confidence_tb=("confidence", "mean"),
            risk_score_tb=("risk_score", "mean"),
        )
    )
    label_summary["wrong"] = label_summary["total"] - label_summary["correct"]
    label_summary["accuracy"] = label_summary["correct"] / label_summary["total"]
    label_summary = label_summary[
        ["ground_truth", "total", "correct", "wrong", "accuracy", "confidence_tb", "risk_score_tb"]
    ].sort_values(["wrong", "total"], ascending=[False, False])
    r2.dataframe(
        label_summary,
        use_container_width=True,
        hide_index=True,
        column_config={
            "ground_truth": "Nhãn thật",
            "total": "Tổng",
            "correct": "Đúng",
            "wrong": "Sai",
            "accuracy": st.column_config.NumberColumn("Accuracy", format="%.2f"),
            "confidence_tb": st.column_config.NumberColumn("Confidence TB", format="%.4f"),
            "risk_score_tb": st.column_config.NumberColumn("Risk TB", format="%.4f"),
        },
    )

    mistakes = df.loc[~df["correct"], ["ground_truth", "prediction", "confidence", "risk_level", "risk_score"]]
    if mistakes.empty:
        st.success("Tất cả bản ghi random trong batch này đều được dự đoán đúng.")
    else:
        with st.expander("Các mẫu dự đoán sai", expanded=False):
            st.dataframe(mistakes, use_container_width=True, hide_index=True)


def render_prediction_cards(item: dict, *, show_truth: bool = False) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model Prediction", short_label(item.get("attack_type") or item.get("model_prediction")))
    c2.metric("Confidence", format_pct(item.get("model_confidence", item.get("confidence"))))
    c3.metric("Risk Level", item.get("risk_level", "-"))
    c4.metric("Risk Score", f"{float(item.get('risk_score') or 0):.2f}")
    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Final Category", short_label(item.get("final_category", item.get("attack_type", "-"))))
    c6.metric("Matched Features", item.get("matched_feature_count", 46))
    c7.metric("Packets / Number", int(float(item.get("request_count") or 0)))
    if show_truth:
        c8.metric("Ground Truth", short_label(item.get("dataset_ground_truth", "-")))
    else:
        c8.metric("Prediction Time", f"{float(item.get('prediction_time_seconds') or 0):.3f}s")


def render_selected_result(results: list[dict], *, show_truth: bool = False) -> None:
    if not results:
        st.info("Chưa có kết quả dự đoán.")
        return
    if show_truth:
        render_dataset_overall_dashboard(results)
    table = prediction_table(results)
    st.subheader("Kết quả dự đoán từng flow")
    st.dataframe(table, use_container_width=True, hide_index=True)
    selected = st.selectbox(
        "Chọn flow để xem chi tiết",
        options=list(range(len(results))),
        format_func=lambda idx: f"Flow {idx + 1} - {results[idx].get('attack_type', '-')}",
    )
    item = results[int(selected)]
    render_prediction_cards(item, show_truth=show_truth)
    warnings = item.get("risk_warnings") or []
    if warnings:
        st.warning(" | ".join(str(warning) for warning in warnings))
    render_abnormal_features(item)
    runtime_features = item.get("runtime_features") or {}
    if runtime_features:
        with st.expander("Toàn bộ 46 feature đưa vào XGBoost", expanded=False):
            st.dataframe(pd.DataFrame([runtime_features]), use_container_width=True, hide_index=True)




def render_abnormal_features(item: dict) -> None:
    attack_type = item.get("attack_type") or item.get("model_prediction") or "-"
    abnormal = pd.DataFrame(item.get("abnormal_features") or [])
    st.subheader("Feature nguy cơ nổi bật")
    if str(attack_type) == "Benign":
        st.success("Flow được kết luận Benign: không có feature nguy cơ cần cảnh báo.")
        return
    if abnormal.empty:
        st.info("Không có feature nguy cơ nổi bật sau khi lọc theo loại tấn công.")
        return
    if "feature" in abnormal.columns:
        abnormal["description"] = abnormal["feature"].map(lambda name: FEATURE_DESCRIPTIONS.get(str(name), "Feature flow-level dùng bởi model."))
    columns = [col for col in ["feature", "value", "benign_median", "robust_distance", "description"] if col in abnormal.columns]
    st.dataframe(abnormal[columns].head(12), use_container_width=True, hide_index=True)
def render_pcap_tab() -> None:
    with st.sidebar:
        st.header("PCAP")
        port = st.number_input("Web demo port", min_value=1000, max_value=65535, value=int(st.session_state.get("demo_port", 18080)))
        col_a, col_b = st.columns(2)
        if col_a.button("Start web", use_container_width=True):
            start_demo_server(int(port))
            st.rerun()
        if col_b.button("Stop web", use_container_width=True):
            stop_demo_server()
            st.rerun()
        status_text = server_status()
        st.caption(f"Web demo: {status_text}")
        if SERVER is None:
            st.warning("Web demo đang dừng. Bấm Start web trước khi mở launcher hoặc gửi Benign/attack.")
        st.caption(f"Launcher điện thoại: {launcher_url(int(port))}")
        st.divider()
        interfaces = list_tshark_interfaces()
        interface_options = [item["id"] for item in interfaces] or ["1"]
        default_idx = 0
        for idx, item in enumerate(interfaces):
            label = item["label"].lower()
            if "wi-fi" in label or "wireless" in label or "ethernet" in label:
                default_idx = idx
                break
        interface_id = st.selectbox(
            "Interface capture",
            options=interface_options,
            index=min(default_idx, len(interface_options) - 1),
            format_func=lambda value: next((item["label"] for item in interfaces if item["id"] == value), value),
        )
        selected_label = next((item["label"] for item in interfaces if item["id"] == interface_id), str(interface_id))
        if "loopback" not in selected_label.lower() and "127.0.0.1" in launcher_url(int(port)):
            st.info("Nếu demo client/server cùng máy, hãy chọn NPF_Loopback. Nếu dùng điện thoại cùng Wi-Fi thì chọn card Wi-Fi.")
        capture_filter = st.text_input("Capture filter", value="tcp port 18080")
        duration = st.slider("Thời gian capture", min_value=5, max_value=90, value=30)
        max_flows = st.number_input("Số flow tối đa", min_value=1, max_value=1000, value=100)
        capture_button = st.button("Bắt PCAP và dự đoán", type="primary", use_container_width=True)
        st.divider()
        uploaded_file = st.file_uploader("Upload PCAP/CSV flow", type=["pcap", "pcapng", "csv"])
        upload_button = st.button("Phân tích file upload", use_container_width=True)
    if capture_button:
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            capture_path = PCAP_CAPTURE_DIR / f"capture_{timestamp}.pcapng"
            with st.spinner("Đang bắt PCAP..."):
                capture_packets(str(interface_id), capture_path, int(duration), str(capture_filter))
            with st.spinner("Đang trích xuất feature và dự đoán bằng XGBoost..."):
                results, features, packets = predict_pcap_file(capture_path, max_flows=int(max_flows))
            st.session_state.pcap_results = results
            st.session_state.pcap_features = features
            st.session_state.pcap_packets = packets
            st.session_state.pcap_meta = {"File PCAP": str(capture_path), "Packet đọc được": len(packets), "Flow trích xuất": len(features)}
            if len(packets) == 0:
                st.error("Không bắt được packet nào. Kiểm tra: Start web đã bật chưa, chọn đúng interface chưa, và bấm Benign/attack trong lúc capture đang chạy chưa.")
            else:
                st.success(f"Đã phân tích {len(results)} flow từ PCAP.")
        except Exception as exc:
            st.error(f"Không bắt hoặc phân tích được PCAP: {exc}")
    if upload_button:
        if uploaded_file is None:
            st.warning("Hãy chọn file .pcap, .pcapng hoặc .csv.")
        else:
            try:
                saved_path = save_uploaded_file(uploaded_file)
                with st.spinner("Đang đọc file và dự đoán..."):
                    if saved_path.suffix.lower() == ".csv":
                        results, features = predict_flow_csv(saved_path, max_rows=int(max_flows))
                        packets = pd.DataFrame()
                    else:
                        results, features, packets = predict_pcap_file(saved_path, max_flows=int(max_flows))
                st.session_state.pcap_results = results
                st.session_state.pcap_features = features
                st.session_state.pcap_packets = packets
                st.session_state.pcap_meta = {"File": str(saved_path), "Packet đọc được": len(packets), "Flow trích xuất": len(features)}
                st.success(f"Đã phân tích {len(results)} flow/dòng.")
            except Exception as exc:
                st.error(f"Không phân tích được file: {exc}")
    meta = st.session_state.get("pcap_meta", {})
    features = st.session_state.get("pcap_features", pd.DataFrame())
    packets = st.session_state.get("pcap_packets", pd.DataFrame())
    results = st.session_state.get("pcap_results", [])
    stale_cicflow_result = (
        isinstance(features, pd.DataFrame)
        and not features.empty
        and {"Protocol Type", "Tot sum", "Min", "Max", "AVG"}.issubset(features.columns)
        and float(pd.to_numeric(features["Protocol Type"], errors="coerce").fillna(0).abs().sum()) == 0.0
        and float(pd.to_numeric(features["Tot sum"], errors="coerce").fillna(0).abs().sum()) == 0.0
        and float(pd.to_numeric(features["Max"], errors="coerce").fillna(0).abs().sum()) == 0.0
    )
    if stale_cicflow_result:
        st.error("Kết quả này là flow CICFlowMeter rỗng/cũ: Protocol Type, Tot sum, Min, Max, AVG đều bằng 0. Hãy phân tích lại PCAP bằng pipeline mới.")
    col_clear, col_reanalyze = st.columns([1, 2])
    if col_clear.button("Xóa kết quả cũ", use_container_width=True):
        for key in ("pcap_results", "pcap_features", "pcap_packets", "pcap_meta"):
            st.session_state.pop(key, None)
        st.rerun()
    pcap_for_reanalyze = meta.get("File PCAP") or meta.get("File")
    can_reanalyze = bool(pcap_for_reanalyze and str(pcap_for_reanalyze).lower().endswith((".pcap", ".pcapng")) and Path(str(pcap_for_reanalyze)).exists())
    if col_reanalyze.button("Phân tích lại PCAP hiện tại bằng pipeline mới", use_container_width=True, disabled=not can_reanalyze):
        try:
            with st.spinner("Đang phân tích lại PCAP bằng pipeline mới..."):
                results, features, packets = predict_pcap_file(Path(str(pcap_for_reanalyze)), max_flows=int(max_flows))
            st.session_state.pcap_results = results
            st.session_state.pcap_features = features
            st.session_state.pcap_packets = packets
            st.session_state.pcap_meta = {**meta, "Packet đọc được": len(packets), "Flow trích xuất": len(features)}
            st.success(f"Đã phân tích lại {len(results)} flow.")
            st.rerun()
        except Exception as exc:
            st.error(f"Không phân tích lại được PCAP: {exc}")
    flow_csv_path = "-"
    packet_csv_path = "-"
    if results:
        flow_csv_path = results[0].get("flow_csv_path") or results[0].get("source_path") or "-"
        packet_csv_path = results[0].get("packet_csv_path") or "-"
    if meta or flow_csv_path != "-" or packet_csv_path != "-":
        st.subheader("File CSV được trích xuất từ PCAP")
        rows = [
            {"thành phần": "CSV packet thô từ TShark", "giá trị": packet_csv_path},
            {"thành phần": "CSV 46 feature / flow", "giá trị": flow_csv_path},
        ]
        rows.extend({"thành phần": key, "giá trị": value} for key, value in meta.items())
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    if isinstance(packets, pd.DataFrame) and not packets.empty:
        st.subheader("Nội dung CSV packet thô từ TShark")
        st.dataframe(packets.head(200), use_container_width=True, hide_index=True)
    if isinstance(features, pd.DataFrame) and not features.empty:
        st.subheader("Nội dung CSV 46 feature / flow đưa vào model")
        st.dataframe(features.head(200), use_container_width=True, hide_index=True)
    render_selected_result(st.session_state.get("pcap_results", []))


def render_dataset_tab() -> None:
    st.markdown(
        """
        <div class="panel">
        <b>Dataset Replay</b> dùng flow thật từ test.csv của CICIoT2023. Cột nhãn được ẩn khỏi input,
        sau đó mới đối chiếu với ground truth để chứng minh chất lượng model.
        </div>
        """,
        unsafe_allow_html=True,
    )
    labels = available_model_labels()
    if not labels:
        st.error("Không tìm thấy danh sách label của model.")
        return
    c1, c2, c3 = st.columns([2, 1, 1])
    preferred = "DDoS-SlowLoris" if "DDoS-SlowLoris" in labels else labels[0]
    target_label = c1.selectbox("Chọn nhãn cần replay", options=labels, index=labels.index(preferred))
    seed = c2.number_input("Seed", min_value=0, max_value=999999, value=7)
    c3.write("")
    c3.write("")
    if c3.button("Replay nhãn này", type="primary", use_container_width=True):
        with st.spinner("Đang replay một flow từ test.csv..."):
            st.session_state.dataset_results = [replay_attack_label(str(target_label), split="test", random_state=int(seed))]
            st.session_state.dataset_samples = []
    defense_labels = ["Benign", "DoS-HTTP_Flood", "DoS-TCP_Flood"]
    if st.button("Chạy 3 kịch bản bảo vệ chuẩn", use_container_width=True):
        with st.spinner("Đang replay 3 flow chuẩn..."):
            st.session_state.dataset_results = replay_attack_labels_once(defense_labels, split="test")
            st.session_state.dataset_samples = []
    st.divider()
    s1, s2, s3 = st.columns([1, 1, 2])
    sample_count = s1.number_input("Số bản ghi random", min_value=1, max_value=300, value=20)
    random_seed = s2.number_input("Random seed", min_value=0, max_value=999999, value=42)
    s3.write("")
    s3.write("")
    if s3.button("Lấy mẫu random từ test.csv", use_container_width=True):
        with st.spinner("Đang lấy mẫu..."):
            st.session_state.dataset_samples = sample_random_dataset_rows(split="test", sample_size=int(sample_count), random_state=int(random_seed))
            st.session_state.dataset_results = []
    samples = st.session_state.get("dataset_samples", [])
    if samples:
        rows = []
        for sample in samples:
            row = {"row_index": sample.get("row_index")}
            row.update(sample.get("features", {}))
            rows.append(row)
        st.subheader("Feature test.csv đưa vào model")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        if st.button("Dự đoán các bản ghi đã chọn", type="primary", use_container_width=True):
            with st.spinner("Đang dự đoán bằng XGBoost..."):
                st.session_state.dataset_results = predict_sampled_dataset_rows(samples)
    render_selected_result(st.session_state.get("dataset_results", []), show_truth=True)


def main() -> None:
    inject_css()
    st.markdown('<div class="app-title">Hệ thống phát hiện tấn công mạng dùng XGBoost</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="app-subtitle">Giao diện tối giản: PCAP/CICFlowMeter, Dataset Replay, bảng CSV feature và kết quả dự đoán XGBoost.</div>',
        unsafe_allow_html=True,
    )
    pcap_tab, dataset_tab = st.tabs(["PCAP / CICFlowMeter", "Dataset Replay"])
    with pcap_tab:
        render_pcap_tab()
    with dataset_tab:
        render_dataset_tab()


if __name__ == "__main__":
    main()













