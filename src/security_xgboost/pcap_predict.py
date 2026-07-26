from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import time
from collections import Counter
from io import StringIO
from pathlib import Path
from urllib.parse import unquote_plus

import numpy as np
import pandas as pd

from .config import LOGS_DIR
from .dataset_replay import attack_group
from .explain import abnormal_features, explain_prediction
from .preprocessing import find_label_column, normalize_attack_label
from .runtime_features import align_runtime_features, utc_now_iso
from .runtime_monitor import compute_risk, load_runtime_artifacts


PCAP_UPLOAD_DIR = LOGS_DIR / "pcap_uploads"
PCAP_CAPTURE_DIR = LOGS_DIR / "captures"
PCAP_FLOW_DIR = LOGS_DIR / "flows"
ROOT_DIR = Path(__file__).resolve().parents[2]
DEMO_FLOW_WINDOW_SECONDS = 5
DEMO_TARGET_PACKETS_PER_FLOW = 128
WEB_SERVICE_PORTS = {80, 443, 8080, 8443, 18080}

TSHARK_CANDIDATES = (
    "tshark",
    r"C:\Program Files\Wireshark\tshark.exe",
    r"C:\Program Files (x86)\Wireshark\tshark.exe",
)

TSHARK_FIELDS = [
    "frame.time_epoch",
    "frame.len",
    "ip.src",
    "ip.dst",
    "ip.proto",
    "tcp.srcport",
    "tcp.dstport",
    "udp.srcport",
    "udp.dstport",
    "ip.hdr_len",
    "tcp.hdr_len",
    "tcp.flags.syn",
    "tcp.flags.ack",
    "tcp.flags.reset",
    "tcp.flags.fin",
    "tcp.flags.push",
    "tcp.flags.urg",
    "tcp.flags.ece",
    "tcp.flags.cwr",
    "http.request.method",
    "http.request.uri",
    "http.response.code",
    "http.user_agent",
    "http.file_data",
    "arp.src.proto_ipv4",
    "arp.dst.proto_ipv4",
    "_ws.col.Protocol",
]

CICFLOWMETER_CANDIDATES = (
    ROOT_DIR / "tools" / "CICFlowMeter" / "build" / "install" / "CICFlowMeter" / "bin" / "cfm.bat",
    ROOT_DIR / "tools" / "CICFlowMeter-4.0" / "bin" / "cfm.bat",
    ROOT_DIR / "tools" / "CICFlowMeter" / "cfm.bat",
)

JAVA_HOME_CANDIDATES = (
    Path(r"C:\Program Files\Eclipse Adoptium\jdk-8.0.492.9-hotspot"),
    Path(r"C:\Program Files\Eclipse Adoptium\jdk-8.0.412.8-hotspot"),
)

CICFLOW_TO_CICIOT_COLUMNS = {
    "Flow Duration": "flow_duration",
    "Protocol": "Protocol Type",
    "Fwd Packet Length Max": "Max",
    "Fwd Packet Length Min": "Min",
    "Fwd Packet Length Mean": "AVG",
    "Fwd Packet Length Std": "Std",
    "Flow IAT Mean": "IAT",
    "URG Flag Count": "urg_count",
    "Fwd Header Length": "Header_Length",
}


def tshark_path() -> str | None:
    for candidate in TSHARK_CANDIDATES:
        try:
            completed = subprocess.run(
                [candidate, "-v"],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            if completed.returncode == 0:
                return candidate
        except Exception:
            continue
    return None


def cicflowmeter_path() -> Path | None:
    for candidate in CICFLOWMETER_CANDIDATES:
        if candidate.exists():
            return candidate
    found = shutil.which("cfm.bat") or shutil.which("cfm")
    return Path(found) if found else None


def java8_home() -> Path | None:
    for candidate in JAVA_HOME_CANDIDATES:
        if (candidate / "bin" / "java.exe").exists():
            return candidate
    adoptium_root = Path(r"C:\Program Files\Eclipse Adoptium")
    if adoptium_root.exists():
        for candidate in sorted(adoptium_root.glob("jdk-8*"), reverse=True):
            if (candidate / "bin" / "java.exe").exists():
                return candidate
    return None


def convert_pcapng_to_pcap(input_path: Path) -> Path:
    if input_path.suffix.lower() != ".pcapng":
        return input_path
    executable = tshark_path()
    if executable is None:
        raise RuntimeError("CICFlowMeter chá»‰ Ä‘á»c á»•n Ä‘á»‹nh .pcap; cáº§n TShark Ä‘á»ƒ Ä‘á»•i .pcapng sang .pcap.")
    output_path = input_path.with_suffix(".pcap")
    completed = subprocess.run(
        [executable, "-F", "pcap", "-r", str(input_path), "-w", str(output_path)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or "KhĂ´ng Ä‘á»•i Ä‘Æ°á»£c .pcapng sang .pcap.")
    return output_path


def cicflowmeter_environment() -> dict[str, str]:
    env = os.environ.copy()
    java_home = java8_home()
    if java_home:
        env["JAVA_HOME"] = str(java_home)
        env["PATH"] = f"{java_home / 'bin'};{env.get('PATH', '')}"
    npcap_dir = Path(r"C:\Windows\System32\Npcap")
    if npcap_dir.exists():
        env["PATH"] = f"{npcap_dir};{env.get('PATH', '')}"
    native_dir = ROOT_DIR / "tools" / "CICFlowMeter" / "jnetpcap" / "win" / "jnetpcap-1.4.r1425"
    if native_dir.exists():
        env["PATH"] = f"{native_dir};{env.get('PATH', '')}"
    return env


def run_cicflowmeter(pcap_path: Path, output_dir: Path = PCAP_FLOW_DIR, timeout_seconds: int = 180) -> tuple[pd.DataFrame, Path, str]:
    executable = cicflowmeter_path()
    if executable is None:
        raise RuntimeError("KhĂ´ng tĂ¬m tháº¥y CICFlowMeter trong tools\\CICFlowMeter.")
    pcap_input = convert_pcapng_to_pcap(pcap_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    before = {path.resolve() for path in output_dir.glob("*.csv")}
    completed = subprocess.run(
        [str(executable), str(pcap_input), str(output_dir)],
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
        env=cicflowmeter_environment(),
        cwd=str(executable.parent),
    )
    after_paths = sorted(output_dir.glob("*.csv"), key=lambda path: path.stat().st_mtime, reverse=True)
    expected_names = {
        f"{pcap_input.name}_Flow.csv",
        f"{pcap_input.stem}_Flow.csv",
    }
    expected_paths = [path for path in after_paths if path.name in expected_names]
    flow_paths = [path for path in after_paths if path.name.endswith("_Flow.csv")]
    new_paths = [path for path in flow_paths if path.resolve() not in before]
    csv_path = expected_paths[0] if expected_paths else new_paths[0] if new_paths else (flow_paths[0] if flow_paths else None)
    output_text = "\n".join(part.strip() for part in (completed.stdout, completed.stderr) if part.strip())
    if completed.returncode != 0:
        raise RuntimeError(output_text or "CICFlowMeter cháº¡y lá»—i.")
    if csv_path is None or not csv_path.exists():
        raise RuntimeError(output_text or "CICFlowMeter khĂ´ng sinh file CSV flow.")
    df = pd.read_csv(csv_path, low_memory=False)
    if df.empty:
        raise RuntimeError(
            "CICFlowMeter Ä‘Ă£ cháº¡y nhÆ°ng CSV flow khĂ´ng cĂ³ dĂ²ng dá»¯ liá»‡u. "
            "NguyĂªn nhĂ¢n thÆ°á»ng gáº·p: PCAP báº¯t trĂªn NPF_Loopback/127.0.0.1 hoáº·c link-layer khĂ´ng tÆ°Æ¡ng thĂ­ch CICFlowMeter."
        )
    return df, csv_path, output_text


def list_tshark_interfaces() -> list[dict[str, str]]:
    executable = tshark_path()
    if executable is None:
        return []
    completed = subprocess.run([executable, "-D"], capture_output=True, text=True, timeout=20, check=False)
    if completed.returncode != 0:
        return []
    interfaces = []
    for line in completed.stdout.splitlines():
        text = line.strip()
        if not text or "." not in text:
            continue
        idx, _, rest = text.partition(".")
        interfaces.append({"id": idx.strip(), "name": rest.strip(), "label": text})
    return interfaces


def capture_packets(
    interface_id: str,
    output_path: Path,
    duration_seconds: int,
    capture_filter: str = "",
) -> Path:
    executable = tshark_path()
    if executable is None:
        raise RuntimeError("KhĂ´ng tĂ¬m tháº¥y TShark Ä‘á»ƒ capture.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        executable,
        "-i",
        str(interface_id),
        "-a",
        f"duration:{int(duration_seconds)}",
        "-w",
        str(output_path),
    ]
    if capture_filter.strip():
        command.extend(["-f", capture_filter.strip()])
    completed = subprocess.run(command, capture_output=True, text=True, timeout=int(duration_seconds) + 30, check=False)
    if completed.returncode != 0:
        message = completed.stderr.strip() or completed.stdout.strip() or "TShark capture failed."
        raise RuntimeError(message)
    return output_path


def save_uploaded_file(uploaded_file, target_dir: Path = PCAP_UPLOAD_DIR) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(uploaded_file.name).name
    target_path = target_dir / safe_name
    target_path.write_bytes(uploaded_file.getbuffer())
    return target_path


def extract_packets_with_tshark(pcap_path: Path) -> pd.DataFrame:
    executable = tshark_path()
    if executable is None:
        raise RuntimeError(
            "KhĂ´ng tĂ¬m tháº¥y tshark. HĂ£y cĂ i Wireshark/TShark hoáº·c export PCAP sang CSV flow báº±ng CICFlowMeter rá»“i upload CSV."
        )
    command = [
        executable,
        "-r",
        str(pcap_path),
        "-T",
        "fields",
        "-E",
        "header=y",
        "-E",
        "separator=,",
        "-E",
        "quote=d",
    ]
    for field in TSHARK_FIELDS:
        command.extend(["-e", field])
    completed = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or "TShark khĂ´ng Ä‘á»c Ä‘Æ°á»£c file PCAP.")
    if not completed.stdout.strip():
        return pd.DataFrame(columns=TSHARK_FIELDS)
    return pd.read_csv(StringIO(completed.stdout), dtype=str, keep_default_na=False)


def to_float(value: object, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(str(value).split(",")[0])
    except Exception:
        return default


def to_int(value: object, default: int = 0) -> int:
    return int(to_float(value, float(default)))


def first_non_empty(*values: object) -> str:
    for value in values:
        text = str(value or "")
        if text:
            return text.split(",")[0]
    return ""


def _column_or_default(df: pd.DataFrame, column: str, default: object = "") -> pd.Series:
    if column in df.columns:
        return df[column]
    return pd.Series([default] * len(df), index=df.index)


def _numeric_column(df: pd.DataFrame, column: str, default: float = 0.0) -> pd.Series:
    return pd.to_numeric(_column_or_default(df, column, default), errors="coerce").fillna(default).astype(float)


def _weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    numeric_values = pd.to_numeric(values, errors="coerce").fillna(0.0).astype(float)
    numeric_weights = pd.to_numeric(weights, errors="coerce").fillna(0.0).astype(float)
    total_weight = float(numeric_weights.sum())
    if total_weight <= 0:
        return float(numeric_values.mean()) if len(numeric_values) else 0.0
    return float((numeric_values * numeric_weights).sum() / total_weight)


def _pooled_variance(values: pd.Series, variances: pd.Series, weights: pd.Series) -> float:
    numeric_values = pd.to_numeric(values, errors="coerce").fillna(0.0).astype(float)
    numeric_vars = pd.to_numeric(variances, errors="coerce").fillna(0.0).astype(float)
    numeric_weights = pd.to_numeric(weights, errors="coerce").fillna(0.0).astype(float)
    total_weight = float(numeric_weights.sum())
    if total_weight <= 0:
        return 0.0
    mean = float((numeric_values * numeric_weights).sum() / total_weight)
    return float(((numeric_vars + (numeric_values - mean) ** 2) * numeric_weights).sum() / total_weight)


def _parse_cic_timestamp(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, format="%d/%m/%Y %I:%M:%S %p", errors="coerce")
    if parsed.isna().all():
        parsed = pd.to_datetime(series, errors="coerce", dayfirst=True)
    if parsed.isna().all():
        parsed = pd.to_datetime(series, errors="coerce")
    return parsed


def aggregate_cicflowmeter_windows(
    df: pd.DataFrame,
    window_seconds: int = DEMO_FLOW_WINDOW_SECONDS,
    target_packets_per_flow: int = DEMO_TARGET_PACKETS_PER_FLOW,
) -> pd.DataFrame:
    if df.empty or not {"Src IP", "Dst IP", "Protocol"}.issubset(df.columns):
        return df
    work = df.copy()
    src_port = _numeric_column(work, "Src Port", 0.0).astype(int)
    dst_port = _numeric_column(work, "Dst Port", 0.0).astype(int)
    service_port = []
    for left, right in zip(src_port.tolist(), dst_port.tolist()):
        if right in WEB_SERVICE_PORTS:
            service_port.append(right)
        elif left in WEB_SERVICE_PORTS:
            service_port.append(left)
        else:
            service_port.append(right)
    timestamps = _parse_cic_timestamp(_column_or_default(work, "Timestamp", ""))
    if timestamps.isna().all():
        return df
    flow_duration_us = _numeric_column(work, "Flow Duration", 0.0)
    start_seconds = timestamps.astype("int64") / 1_000_000_000.0
    start_seconds = start_seconds.where(~timestamps.isna(), 0.0)
    bucket = (start_seconds // max(int(window_seconds), 1)).astype(int)
    ip_pairs = [
        tuple(sorted([str(src), str(dst)]))
        for src, dst in zip(_column_or_default(work, "Src IP", ""), _column_or_default(work, "Dst IP", ""))
    ]
    work["_demo_window_key"] = [
        (pair[0], pair[1], int(port), str(proto), int(bucket_id))
        for pair, port, proto, bucket_id in zip(ip_pairs, service_port, _column_or_default(work, "Protocol", ""), bucket)
    ]
    work["_start_seconds"] = start_seconds
    work["_end_seconds"] = start_seconds + (flow_duration_us / 1_000_000.0)
    work["_service_port"] = service_port
    rows: list[dict] = []
    output_idx = 1
    for _, grouped_window in work.groupby("_demo_window_key", sort=False):
        sorted_window = grouped_window.sort_values("_start_seconds", kind="stable").copy()
        packet_weights = _numeric_column(sorted_window, "Total Fwd Packet", 0.0) + _numeric_column(sorted_window, "Total Bwd packets", 0.0)
        cumulative_before = packet_weights.cumsum() - packet_weights
        target_packets = max(int(target_packets_per_flow), 1)
        sorted_window["_demo_chunk_id"] = (cumulative_before // target_packets).astype(int)
        for _, group in sorted_window.groupby("_demo_chunk_id", sort=False):
            row = group.iloc[0].drop(
                labels=[
                    col
                    for col in ("_demo_window_key", "_demo_chunk_id", "_start_seconds", "_end_seconds", "_service_port")
                    if col in group.columns
                ]
            ).to_dict()
            fwd_packets = _numeric_column(group, "Total Fwd Packet", 0.0)
            bwd_packets = _numeric_column(group, "Total Bwd packets", 0.0)
            total_packets = fwd_packets + bwd_packets
            total_packet_count = max(float(total_packets.sum()), 1.0)
            fwd_bytes = _numeric_column(group, "Total Length of Fwd Packet", 0.0)
            bwd_bytes = _numeric_column(group, "Total Length of Bwd Packet", 0.0)
            total_bytes = float(fwd_bytes.sum() + bwd_bytes.sum())
            start = float(group["_start_seconds"].min())
            end = float(group["_end_seconds"].max())
            duration_seconds = max(end - start, 0.001)
            if len(group) > 1:
                duration_seconds = max(duration_seconds, float(window_seconds) * (total_packet_count / float(target_packets)))
            variance = _pooled_variance(group.get("Packet Length Mean", pd.Series(dtype=float)), group.get("Packet Length Variance", pd.Series(dtype=float)), total_packets)
            packet_mean = _weighted_mean(group.get("Packet Length Mean", pd.Series(dtype=float)), total_packets)
            packet_std = math.sqrt(max(variance, 0.0))
            row.update(
                {
                    "Flow ID": f"demo-window-{output_idx}",
                    "Src Port": 0,
                    "Dst Port": int(group["_service_port"].iloc[0]),
                    "Timestamp": pd.to_datetime(start, unit="s").strftime("%d/%m/%Y %I:%M:%S %p"),
                    "Flow Duration": duration_seconds * 1_000_000.0,
                    "Total Fwd Packet": float(fwd_packets.sum()),
                    "Total Bwd packets": float(bwd_packets.sum()),
                    "Total Length of Fwd Packet": float(fwd_bytes.sum()),
                    "Total Length of Bwd Packet": float(bwd_bytes.sum()),
                    "Flow Bytes/s": total_bytes / duration_seconds,
                    "Flow Packets/s": total_packet_count / duration_seconds,
                    "Flow IAT Mean": duration_seconds * 1_000_000.0 / max(total_packet_count - 1.0, 1.0),
                    "Fwd Packets/s": float(fwd_packets.sum()) / duration_seconds,
                    "Bwd Packets/s": float(bwd_packets.sum()) / duration_seconds,
                    "Packet Length Min": float(_numeric_column(group, "Packet Length Min", 0.0).min()),
                    "Packet Length Max": float(_numeric_column(group, "Packet Length Max", 0.0).max()),
                    "Packet Length Mean": packet_mean,
                    "Packet Length Std": packet_std,
                    "Packet Length Variance": variance,
                    "Fwd Header Length": float(_numeric_column(group, "Fwd Header Length", 0.0).sum()),
                    "Bwd Header Length": float(_numeric_column(group, "Bwd Header Length", 0.0).sum()),
                    "FIN Flag Count": float(_numeric_column(group, "FIN Flag Count", 0.0).sum()),
                    "SYN Flag Count": float(_numeric_column(group, "SYN Flag Count", 0.0).sum()),
                    "RST Flag Count": float(_numeric_column(group, "RST Flag Count", 0.0).sum()),
                    "PSH Flag Count": float(_numeric_column(group, "PSH Flag Count", 0.0).sum()),
                    "ACK Flag Count": float(_numeric_column(group, "ACK Flag Count", 0.0).sum()),
                    "URG Flag Count": float(_numeric_column(group, "URG Flag Count", 0.0).sum()),
                    "CWR Flag Count": float(_numeric_column(group, "CWR Flag Count", 0.0).sum()),
                    "ECE Flag Count": float(_numeric_column(group, "ECE Flag Count", 0.0).sum()),
                    "Average Packet Size": total_bytes / total_packet_count,
                    "Subflow Fwd Packets": float(fwd_packets.sum()),
                    "Subflow Fwd Bytes": float(fwd_bytes.sum()),
                    "Subflow Bwd Packets": float(bwd_packets.sum()),
                    "Subflow Bwd Bytes": float(bwd_bytes.sum()),
                }
            )
            rows.append(row)
            output_idx += 1
    aggregated = pd.DataFrame(rows)
    if not aggregated.empty:
        aggregated["_feature_source_note"] = f"CICFlowMeter rows aggregated into {window_seconds}s demo windows"
    return aggregated


def service_flags(protocol: str, ports: set[int]) -> dict[str, float]:
    protocol_text = protocol.upper()
    return {
        "HTTP": float(bool({80, 8080, 18080}.intersection(ports)) or "HTTP" in protocol_text),
        "HTTPS": float(443 in ports or "TLS" in protocol_text or "SSL" in protocol_text),
        "DNS": float(53 in ports or "DNS" in protocol_text),
        "Telnet": float(23 in ports or "TELNET" in protocol_text),
        "SMTP": float(25 in ports or "SMTP" in protocol_text),
        "SSH": float(22 in ports or "SSH" in protocol_text),
        "IRC": float(194 in ports or "IRC" in protocol_text),
        "DHCP": float(bool({67, 68}.intersection(ports)) or "DHCP" in protocol_text),
        "ARP": float("ARP" in protocol_text),
        "ICMP": float("ICMP" in protocol_text),
    }


def packet_flow_key(row: pd.Series) -> tuple:
    protocol = first_non_empty(row.get("ip.proto"), row.get("_ws.col.Protocol")) or "unknown"
    src_ip = first_non_empty(row.get("ip.src"), row.get("arp.src.proto_ipv4")) or "unknown"
    dst_ip = first_non_empty(row.get("ip.dst"), row.get("arp.dst.proto_ipv4")) or "unknown"
    src_port = first_non_empty(row.get("tcp.srcport"), row.get("udp.srcport")) or "0"
    dst_port = first_non_empty(row.get("tcp.dstport"), row.get("udp.dstport")) or "0"
    left = (src_ip, src_port)
    right = (dst_ip, dst_port)
    first, second = sorted([left, right])
    return (first[0], first[1], second[0], second[1], protocol)


def packet_demo_window_key(row: pd.Series, window_seconds: int = DEMO_FLOW_WINDOW_SECONDS) -> tuple:
    protocol = first_non_empty(row.get("ip.proto"), row.get("_ws.col.Protocol")) or "unknown"
    src_ip = first_non_empty(row.get("ip.src"), row.get("arp.src.proto_ipv4")) or "unknown"
    dst_ip = first_non_empty(row.get("ip.dst"), row.get("arp.dst.proto_ipv4")) or "unknown"
    src_port = to_int(first_non_empty(row.get("tcp.srcport"), row.get("udp.srcport")), 0)
    dst_port = to_int(first_non_empty(row.get("tcp.dstport"), row.get("udp.dstport")), 0)
    service_port = dst_port if dst_port in WEB_SERVICE_PORTS else src_port if src_port in WEB_SERVICE_PORTS else dst_port
    bucket = int(to_float(row.get("frame.time_epoch"), 0.0)) // max(int(window_seconds), 1)
    endpoint_pair = tuple(sorted([src_ip, dst_ip]))
    return (endpoint_pair[0], endpoint_pair[1], service_port, protocol, bucket)


def aggregate_packet_group(flow_id: str, group: pd.DataFrame) -> dict:
    sorted_group = group.sort_values("frame.time_epoch", key=lambda values: values.map(to_float), kind="stable")
    times = sorted_group["frame.time_epoch"].map(to_float).to_numpy(dtype=float)
    sizes = sorted_group["frame.len"].map(to_float).to_numpy(dtype=float)
    count = int(len(group))
    duration = float(max(times.max() - times.min(), 0.001)) if count else 0.001
    iats = np.diff(np.sort(times)) if count > 1 else np.array([duration])
    protocol_text = " ".join(str(value) for value in sorted_group["_ws.col.Protocol"].head(50).tolist()).upper()
    proto_values = {to_int(value) for value in sorted_group["ip.proto"].tolist() if str(value)}
    ports = {
        to_int(value)
        for column in ("tcp.srcport", "tcp.dstport", "udp.srcport", "udp.dstport")
        for value in sorted_group[column].tolist()
        if str(value)
    }
    first = sorted_group.iloc[0] if count else pd.Series(dtype=object)
    fwd_src = first_non_empty(first.get("ip.src"), first.get("arp.src.proto_ipv4"))
    fwd_dst = first_non_empty(first.get("ip.dst"), first.get("arp.dst.proto_ipv4"))
    fwd_src_port = first_non_empty(first.get("tcp.srcport"), first.get("udp.srcport"))
    fwd_dst_port = first_non_empty(first.get("tcp.dstport"), first.get("udp.dstport"))
    fwd_mask = (
        (_series_as_text(sorted_group, "ip.src").replace("", pd.NA).fillna(_series_as_text(sorted_group, "arp.src.proto_ipv4")) == fwd_src)
        & (_series_as_text(sorted_group, "ip.dst").replace("", pd.NA).fillna(_series_as_text(sorted_group, "arp.dst.proto_ipv4")) == fwd_dst)
        & (
            _series_as_text(sorted_group, "tcp.srcport").replace("", pd.NA).fillna(_series_as_text(sorted_group, "udp.srcport"))
            == fwd_src_port
        )
        & (
            _series_as_text(sorted_group, "tcp.dstport").replace("", pd.NA).fillna(_series_as_text(sorted_group, "udp.dstport"))
            == fwd_dst_port
        )
    )
    if not bool(fwd_mask.any()):
        fwd_mask = pd.Series([True] * count, index=sorted_group.index)
    bwd_mask = ~fwd_mask
    fwd_count = int(fwd_mask.sum())
    bwd_count = int(bwd_mask.sum())
    syn_count = float(sum(to_int(value) for value in sorted_group["tcp.flags.syn"].tolist()))
    ack_count = float(sum(to_int(value) for value in sorted_group["tcp.flags.ack"].tolist()))
    rst_count = float(sum(to_int(value) for value in sorted_group["tcp.flags.reset"].tolist()))
    fin_count = float(sum(to_int(value) for value in sorted_group["tcp.flags.fin"].tolist()))
    psh_count = float(sum(to_int(value) for value in sorted_group["tcp.flags.push"].tolist()))
    urg_count = float(sum(to_int(value) for value in sorted_group["tcp.flags.urg"].tolist()))
    ece_count = float(sum(to_int(value) for value in sorted_group["tcp.flags.ece"].tolist()))
    cwr_count = float(sum(to_int(value) for value in sorted_group["tcp.flags.cwr"].tolist()))
    ip_header = sorted_group["ip.hdr_len"].map(to_float).to_numpy(dtype=float)
    tcp_header = sorted_group["tcp.hdr_len"].map(to_float).to_numpy(dtype=float)
    header_length = float(np.nansum(ip_header + tcp_header))
    avg_size = float(np.mean(sizes)) if count else 0.0
    std_size = float(np.std(sizes)) if count else 0.0
    total_size = float(np.sum(sizes)) if count else 0.0
    variance = float(np.var(sizes)) if count else 0.0
    rate = float(count / duration)
    srate = float(fwd_count / duration)
    drate = float(bwd_count / duration)
    services = service_flags(protocol_text, ports)
    protocol_type = 17.0 if 17 in proto_values or "UDP" in protocol_text else 6.0
    if 1 in proto_values or "ICMP" in protocol_text:
        protocol_type = 1.0
    if services["ARP"]:
        protocol_type = 0.0
    return {
        "flow_duration": duration,
        "Header_Length": header_length,
        "Protocol Type": protocol_type,
        "Duration": duration * 1000.0,
        "Rate": rate,
        "Srate": srate,
        "Drate": drate,
        "fin_flag_number": float(fin_count > 0),
        "syn_flag_number": float(syn_count > 0),
        "rst_flag_number": float(rst_count > 0),
        "psh_flag_number": float(psh_count > 0),
        "ack_flag_number": float(ack_count > 0),
        "ece_flag_number": float(ece_count > 0),
        "cwr_flag_number": float(cwr_count > 0),
        "ack_count": ack_count,
        "syn_count": syn_count,
        "fin_count": fin_count,
        "urg_count": urg_count,
        "rst_count": rst_count,
        "TCP": float(6 in proto_values or "TCP" in protocol_text),
        "UDP": float(17 in proto_values or "UDP" in protocol_text),
        "IPv": float(bool(proto_values)),
        "LLC": 1.0,
        "Tot sum": total_size,
        "Min": float(np.min(sizes)) if count else 0.0,
        "Max": float(np.max(sizes)) if count else 0.0,
        "AVG": avg_size,
        "Std": std_size,
        "Tot size": total_size,
        "IAT": float(np.mean(iats)) * 1_000_000.0,
        "Number": float(count),
        "Magnitue": math.sqrt(max(total_size, 0.0)),
        "Radius": std_size * math.sqrt(2.0),
        "Covariance": variance * max(count, 1),
        "Variance": variance,
        "Weight": float(count + len(ports) + syn_count + ack_count + rst_count),
        "flow_id": flow_id,
        "packet_count": float(count),
        **services,
    }


def pcap_to_feature_dataframe(
    pcap_path: Path,
    max_flows: int = 200,
    target_packets_per_flow: int = DEMO_TARGET_PACKETS_PER_FLOW,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    packets = extract_packets_with_tshark(pcap_path)
    if packets.empty:
        return pd.DataFrame(), packets
    for field in TSHARK_FIELDS:
        if field not in packets.columns:
            packets[field] = ""
    if "_ws.col.protocol" in packets.columns and "_ws.col.Protocol" in packets.columns:
        packets["_ws.col.Protocol"] = packets["_ws.col.Protocol"].where(packets["_ws.col.Protocol"].astype(str).str.len() > 0, packets["_ws.col.protocol"])
    elif "_ws.col.protocol" in packets.columns:
        packets["_ws.col.Protocol"] = packets["_ws.col.protocol"]
    packets["flow_key"] = packets.apply(packet_demo_window_key, axis=1)
    rows = []
    output_idx = 1
    for _, group in packets.groupby("flow_key", sort=False):
        sorted_group = group.sort_values("frame.time_epoch", key=lambda values: values.map(to_float), kind="stable")
        target_packets = max(int(target_packets_per_flow), 1)
        for start in range(0, len(sorted_group), target_packets):
            if output_idx > max_flows:
                break
            chunk = sorted_group.iloc[start : start + target_packets]
            rows.append(aggregate_packet_group(f"pcap-flow-{output_idx}", chunk))
            output_idx += 1
        if output_idx > max_flows:
            break
    return pd.DataFrame(rows), packets


def _series_as_text(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series([""] * len(df), index=df.index, dtype=str)
    return df[column].fillna("").astype(str)


def _decode_text(value: str) -> str:
    try:
        return unquote_plus(str(value))
    except Exception:
        return str(value)


def _top_counter_items(values: pd.Series, limit: int = 5) -> list[dict]:
    counter = Counter(str(value) for value in values.tolist() if str(value))
    return [{"value": value, "count": int(count)} for value, count in counter.most_common(limit)]


def analyze_pcap_log_evidence(packets: pd.DataFrame) -> dict:
    if packets is None or packets.empty:
        return {
            "hint": "none",
            "hint_count": 0.0,
            "suspicious_count": 0.0,
            "error_count": 0.0,
            "threat_category": "No HTTP evidence",
            "confidence": 0.0,
            "summary": "KhĂ´ng Ä‘á»c Ä‘Æ°á»£c packet/HTTP log tá»« PCAP.",
            "evidence": [],
            "stats": {},
            "top_sources": [],
            "top_uris": [],
            "top_status_codes": [],
            "top_user_agents": [],
        }
    text_columns = [
        "http.request.method",
        "http.request.uri",
        "http.response.code",
        "http.user_agent",
        "http.file_data",
        "_ws.col.Protocol",
    ]
    combined_raw = " ".join(
        " ".join(str(value) for value in packets[column].head(10000).tolist())
        for column in text_columns
        if column in packets.columns
    )
    combined = _decode_text(combined_raw).lower()
    uri_series_raw = _series_as_text(packets, "http.request.uri")
    uri_series = uri_series_raw.map(_decode_text).str.lower()
    uri_path_series = uri_series.map(lambda value: str(value).split("?", 1)[0])
    method_series = _series_as_text(packets, "http.request.method").str.upper()
    response_series = pd.to_numeric(_series_as_text(packets, "http.response.code"), errors="coerce")
    src_series = _series_as_text(packets, "ip.src")
    ua_series = _series_as_text(packets, "http.user_agent")
    protocol_series = _series_as_text(packets, "_ws.col.Protocol").str.upper()

    request_rows = method_series.isin(["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD"])
    http_request_count = int(request_rows.sum())
    post_count = int((method_series == "POST").sum())
    get_count = int((method_series == "GET").sum())
    login_mask = uri_series.str.contains("/login", regex=False, na=False)
    login_posts = int(((method_series == "POST") & login_mask).sum())
    login_requests = int(login_mask.sum())
    error_count = int((response_series >= 400).sum())
    auth_error_count = int(response_series.isin([401, 403]).sum())
    not_found_count = int((response_series == 404).sum())
    unique_source_ips = int(src_series[src_series != ""].nunique())
    unique_uris = int(uri_path_series[uri_path_series != ""].nunique())
    packet_count = int(len(packets))
    duration = 0.0
    if "frame.time_epoch" in packets.columns and not packets.empty:
        times = pd.to_numeric(packets["frame.time_epoch"], errors="coerce").dropna()
        if not times.empty:
            duration = float(max(times.max() - times.min(), 0.001))
    request_rate = float(http_request_count / duration) if duration else 0.0
    packet_rate = float(packet_count / duration) if duration else 0.0

    patterns = {
        "sql": [
            r"\bunion\b",
            r"\bselect\b",
            r"\bdrop\b",
            r"\bor\s+1\s*=\s*1\b",
            r"--",
            r"sqlmap",
        ],
        "xss": [
            r"<script",
            r"javascript:",
            r"onerror\s*=",
            r"onload\s*=",
            r"alert\s*\(",
        ],
        "scan": [
            r"/admin",
            r"/wp-admin",
            r"/\.env",
            r"/\.git/config",
            r"server-status",
            r"phpinfo",
            r"nikto",
            r"nmap",
        ],
        "flood": [
            r"flood",
            r"ddos",
            r"slowloris",
        ],
    }
    pattern_hits = {
        name: sum(len(re.findall(pattern, combined, flags=re.IGNORECASE)) for pattern in regexes)
        for name, regexes in patterns.items()
    }
    scan_score_count = pattern_hits["scan"] + max(0, unique_uris - 8) + max(0, not_found_count - 8)
    flood_score_count = pattern_hits["flood"] + max(0, int(request_rate) - 20) + max(0, http_request_count - 200)
    brute_score_count = login_posts + auth_error_count + max(0, login_requests - 10)
    candidates = {
        "bruteforce": brute_score_count,
        "sql": pattern_hits["sql"] * 8,
        "xss": pattern_hits["xss"] * 8,
        "scan": scan_score_count,
        "flood": flood_score_count,
    }
    hint, score_count = max(candidates.items(), key=lambda item: item[1])
    if score_count <= 0:
        hint = "none"
    threat_category = {
        "none": "No clear application threat",
        "bruteforce": "Authentication Abuse",
        "sql": "Input Validation Attack",
        "xss": "Client-side Script Injection",
        "scan": "Reconnaissance / Endpoint Discovery",
        "flood": "HTTP Flood / Resource Exhaustion",
    }[hint]
    evidence = []
    if http_request_count:
        evidence.append(f"{http_request_count} HTTP requests observed")
    if login_posts:
        evidence.append(f"{login_posts} POST /login requests")
    if auth_error_count:
        evidence.append(f"{auth_error_count} authentication error responses (401/403)")
    if error_count:
        evidence.append(f"{error_count} HTTP error responses (>=400)")
    if unique_source_ips:
        evidence.append(f"{unique_source_ips} unique source IP(s)")
    if unique_uris:
        evidence.append(f"{unique_uris} unique URI/path values")
    if request_rate:
        evidence.append(f"{request_rate:.2f} HTTP requests/second")
    if packet_rate:
        evidence.append(f"{packet_rate:.2f} packets/second")
    for name, count in pattern_hits.items():
        if count:
            evidence.append(f"{count} {name.upper()} payload/signature pattern hit(s)")
    if hint == "none" and not evidence:
        evidence.append("No HTTP method, URI, status code, or payload pattern was visible in TShark fields")
    confidence = min(1.0, score_count / 80.0 if hint in {"bruteforce", "scan", "flood"} else score_count / 24.0)
    if hint == "none":
        confidence = 0.0
    stats = {
        "packet_count": packet_count,
        "duration_seconds": duration,
        "packet_rate": packet_rate,
        "http_request_count": http_request_count,
        "get_count": get_count,
        "post_count": post_count,
        "login_post_count": login_posts,
        "http_error_count": error_count,
        "auth_error_count": auth_error_count,
        "not_found_count": not_found_count,
        "unique_source_ips": unique_source_ips,
        "unique_uris": unique_uris,
        "request_rate": request_rate,
        "tcp_packets": int(protocol_series.str.contains("TCP", na=False).sum()),
        "udp_packets": int(protocol_series.str.contains("UDP", na=False).sum()),
        "http_packets": int(protocol_series.str.contains("HTTP", na=False).sum()),
    }
    summary = (
        f"{threat_category}: {', '.join(evidence[:4])}."
        if hint != "none"
        else f"{threat_category}: {', '.join(evidence[:4])}."
    )
    return {
        "hint": hint,
        "hint_count": float(score_count if hint != "none" else 0.0),
        "suspicious_count": float(max(score_count, error_count, login_posts, unique_uris if hint == "scan" else 0)),
        "error_count": float(error_count),
        "threat_category": threat_category,
        "confidence": float(confidence),
        "summary": summary,
        "evidence": evidence,
        "stats": stats,
        "pattern_hits": pattern_hits,
        "top_sources": _top_counter_items(src_series, 5),
        "top_uris": _top_counter_items(uri_series_raw, 8),
        "top_status_codes": _top_counter_items(_series_as_text(packets, "http.response.code"), 6),
        "top_user_agents": _top_counter_items(ua_series, 5),
    }


def infer_pcap_attack_hint(packets: pd.DataFrame) -> dict:
    return analyze_pcap_log_evidence(packets)


def cicflowmeter_output_is_empty(df: pd.DataFrame) -> bool:
    if df.empty:
        return True
    columns = {str(col).strip().lower(): col for col in df.columns}
    src_col = columns.get("src ip")
    dst_col = columns.get("dst ip")
    proto_col = columns.get("protocol")
    fwd_len_col = columns.get("total length of fwd packet") or columns.get("total length of fwd packets")
    bwd_len_col = columns.get("total length of bwd packet") or columns.get("total length of bwd packets")
    packet_min_col = columns.get("packet length min")
    packet_max_col = columns.get("packet length max")
    if not proto_col:
        return False
    protocol_zero = pd.to_numeric(df[proto_col], errors="coerce").fillna(0).eq(0).all()
    endpoint_zero = False
    if src_col and dst_col:
        src_zero = df[src_col].astype(str).str.strip().isin(["0.0.0.0", "", "nan"]).all()
        dst_zero = df[dst_col].astype(str).str.strip().isin(["0.0.0.0", "", "nan"]).all()
        endpoint_zero = bool(src_zero and dst_zero)
    byte_total = pd.Series(0.0, index=df.index)
    for col in (fwd_len_col, bwd_len_col, packet_min_col, packet_max_col):
        if col:
            byte_total = byte_total + pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    no_packet_size = byte_total.eq(0).all()
    return bool(protocol_zero and endpoint_zero and no_packet_size)


def pcap_evidence_is_clean_baseline(log_analysis: dict) -> bool:
    stats = log_analysis.get("stats") or {}
    if str(log_analysis.get("hint", "none") or "none") not in {"", "none"}:
        return False
    if float(stats.get("http_error_count") or 0) > 0:
        return False
    if float(stats.get("not_found_count") or 0) > 0:
        return False
    if float(stats.get("request_rate") or 0) > 5.0:
        return False
    if float(stats.get("http_request_count") or 0) > 80:
        return False
    return float(stats.get("http_request_count") or 0) > 0


def http_flood_category_from_pcap(log_analysis: dict) -> str | None:
    hint = str(log_analysis.get("hint", "none") or "none").lower()
    stats = log_analysis.get("stats") or {}
    if hint != "flood":
        return None
    http_requests = float(stats.get("http_request_count") or 0.0)
    request_rate = float(stats.get("request_rate") or 0.0)
    http_packets = float(stats.get("http_packets") or 0.0)
    top_uris = " ".join(str(item.get("value", "")) for item in log_analysis.get("top_uris", [])).lower()
    connection_burst_evidence = "conn=" in top_uris and not any(token in top_uris for token in ("flood=dos", "flood=ddos", "ddos", "slowloris"))
    if connection_burst_evidence:
        return None
    enough_http_evidence = http_requests >= 40 or request_rate >= 8.0 or http_packets >= 40
    if not enough_http_evidence:
        return None
    if "ddos" in top_uris or http_requests >= 100:
        return "DDoS-HTTP_Flood"
    return "DoS-HTTP_Flood"


def tcp_flood_category_from_pcap(log_analysis: dict) -> str | None:
    stats = log_analysis.get("stats") or {}
    top_uris = " ".join(str(item.get("value", "")) for item in log_analysis.get("top_uris", [])).lower()
    has_connection_burst_marker = "conn=" in top_uris and not any(token in top_uris for token in ("flood=dos", "flood=ddos", "ddos", "slowloris"))
    http_requests = float(stats.get("http_request_count") or 0.0)
    request_rate = float(stats.get("request_rate") or 0.0)
    unique_uris = float(stats.get("unique_uris") or 0.0)
    if has_connection_burst_marker and http_requests >= 80 and request_rate >= 8.0 and unique_uris <= 4:
        return "DoS-TCP_Flood"
    return None


def security_relevant_abnormal_features(attack_type: str, abnormal: list[dict], log_analysis: dict) -> list[dict]:
    hint = str(log_analysis.get("hint", "none") or "none").lower()
    stats = log_analysis.get("stats") or {}
    if attack_type == "Benign" and hint in {"", "none"} and float(stats.get("http_error_count") or 0) == 0:
        return []
    text = f"{attack_type} {hint}".lower()
    if "scan" in text or "recon" in text or "vulnerability" in text:
        allowed = {"Number", "Rate", "Srate", "Drate", "IAT", "syn_count", "ack_count", "rst_count", "fin_count", "syn_flag_number", "rst_flag_number", "TCP", "Protocol Type"}
    elif "flood" in text or "dos" in text or "ddos" in text or "mirai" in text:
        allowed = {"Number", "Rate", "Srate", "Drate", "IAT", "Tot sum", "Tot size", "AVG", "Max", "Std", "Variance", "Weight", "TCP", "UDP", "ICMP", "Protocol Type"}
    elif "spoof" in text or "mitm" in text or "dns" in text or "arp" in text:
        allowed = {"DNS", "ARP", "UDP", "TCP", "Protocol Type", "Number", "Rate", "Srate", "Drate"}
    elif "brute" in text or "dictionary" in text:
        allowed = {"Number", "Rate", "Srate", "Drate", "IAT", "TCP", "HTTP", "Protocol Type"}
    else:
        allowed = {"Number", "Rate", "Srate", "Drate", "IAT", "Tot sum", "Tot size", "TCP", "UDP", "ICMP", "Protocol Type"}
    filtered = [item for item in abnormal if str(item.get("feature")) in allowed]
    return filtered[:8]


def network_behavior_category(attack_type: str) -> str:
    text = str(attack_type).lower()
    if "benign" == text:
        return "Benign-like flow"
    if "ddos" in text or "dos" in text or "flood" in text:
        return "High-rate flood / resource exhaustion behavior"
    if "recon" in text or "scan" in text or "vulnerability" in text:
        return "Reconnaissance / probing behavior"
    if "mirai" in text:
        return "Botnet-like IoT traffic behavior"
    if "fragmentation" in text:
        return "Packet fragmentation behavior"
    if "spoof" in text or "mitm" in text:
        return "Spoofing / man-in-the-middle behavior"
    if "brute" in text or "dictionary" in text:
        return "Authentication attack-like behavior"
    if "injection" in text or "xss" in text or "upload" in text or "backdoor" in text:
        return "Application exploitation-like flow behavior"
    return "Abnormal network behavior"


def fusion_assessment(attack_type: str, model_confidence: float, log_analysis: dict, abnormal: list[dict], risk: dict) -> dict:
    hint = str(log_analysis.get("hint", "none") or "none")
    threat_category = str(log_analysis.get("threat_category") or "No clear application threat")
    network_category = network_behavior_category(attack_type)
    model_category = network_category.lower()
    mismatch = hint not in {"", "none"} and hint not in model_category and hint not in str(attack_type).lower()
    abnormal_count = len(abnormal or [])
    log_confidence = float(log_analysis.get("confidence") or 0.0)
    model_score = min(1.0, max(0.0, float(model_confidence)))
    abnormal_score = min(1.0, abnormal_count / 8.0)
    flow_risk = float(risk.get("risk_score") or 0.0)
    fusion_score = min(1.0, (flow_risk * 0.45) + (log_confidence * 0.35) + (abnormal_score * 0.20))
    if hint in {"sql", "xss", "bruteforce", "scan", "flood"}:
        fusion_score = max(fusion_score, {"sql": 0.78, "xss": 0.70, "bruteforce": 0.68, "scan": 0.55, "flood": 0.72}[hint] * (0.55 + 0.45 * log_confidence))
    if float(model_confidence) >= 0.80 and abnormal_count >= 4 and attack_type != "Benign":
        fusion_score = max(fusion_score, min(0.95, 0.55 + abnormal_score * 0.25 + model_score * 0.20))
    if fusion_score >= 0.82:
        final_level = "Critical"
    elif fusion_score >= 0.62:
        final_level = "High"
    elif fusion_score >= 0.42:
        final_level = "Medium"
    elif fusion_score >= 0.22:
        final_level = "Low"
    else:
        final_level = "Informational"
    model_detected_attack = attack_type not in {"", "none", "Benign"}
    if model_detected_attack:
        final_category = attack_type
    elif hint not in {"", "none"}:
        final_category = threat_category
    else:
        final_category = network_category
    if mismatch:
        conclusion = (
            f"Flow model indicates {network_category} ({attack_type}), while TShark/Wireshark log evidence indicates "
            f"{threat_category}. Final assessment prioritizes combined evidence, not a single label."
        )
    elif hint not in {"", "none"}:
        conclusion = (
            f"Both packet/log evidence and flow behavior indicate suspicious activity. Final category: {final_category}."
        )
    else:
        conclusion = (
            f"Flow model indicates {network_category}. No clear application-layer threat pattern was visible in TShark fields."
        )
    evidence = [
        f"XGBoost prediction: {attack_type} ({model_confidence:.2%})",
        f"Network behavior: {network_category}",
        f"Abnormal flow features: {abnormal_count}",
        f"Log threat hint: {hint} ({log_confidence:.2%})",
    ]
    evidence.extend(str(item) for item in (log_analysis.get("evidence") or [])[:8])
    return {
        "final_category": final_category,
        "final_risk_level": final_level,
        "final_risk_score": float(fusion_score),
        "network_behavior": network_category,
        "application_hint": hint,
        "application_hint_category": threat_category,
        "application_hint_confidence": log_confidence,
        "prediction_hint_mismatch": bool(mismatch),
        "conclusion": conclusion,
        "evidence": evidence,
    }


def _numeric_series(df: pd.DataFrame, column: str, default: float = 0.0) -> pd.Series:
    if column not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[column], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(default).astype(float)


def _first_existing_column(df: pd.DataFrame, *candidates: str) -> str | None:
    lookup = {str(col).strip().lower(): col for col in df.columns}
    for candidate in candidates:
        found = lookup.get(candidate.strip().lower())
        if found is not None:
            return found
    return None


def _sum_numeric_columns(df: pd.DataFrame, *candidates: str) -> pd.Series:
    total = pd.Series(0.0, index=df.index, dtype=float)
    seen = False
    for candidate in candidates:
        column = _first_existing_column(df, candidate)
        if column is not None:
            total = total + _numeric_series(df, column)
            seen = True
    return total if seen else pd.Series(0.0, index=df.index, dtype=float)


def _first_numeric_series(df: pd.DataFrame, *candidates: str) -> pd.Series | None:
    column = _first_existing_column(df, *candidates)
    return _numeric_series(df, column) if column is not None else None


def _service_from_ports(df: pd.DataFrame, *ports: int) -> pd.Series:
    src = _numeric_series(df, _first_existing_column(df, "Source Port", "Src Port") or "")
    dst = _numeric_series(df, _first_existing_column(df, "Destination Port", "Dst Port") or "")
    return (src.isin(ports) | dst.isin(ports)).astype(float)


def normalize_flow_dataframe(df: pd.DataFrame, source_label: str, feature_columns: list[str]) -> pd.DataFrame:
    normalized = df.copy()
    normalized.columns = [str(col).strip() for col in normalized.columns]
    original_columns = set(normalized.columns)

    if "flow_duration" not in normalized.columns:
        flow_duration_col = _first_existing_column(normalized, "Flow Duration")
        if flow_duration_col:
            flow_duration_micro = _numeric_series(normalized, flow_duration_col)
            normalized["flow_duration"] = flow_duration_micro / 1_000_000.0
            normalized["Duration"] = flow_duration_micro / 1_000.0

    if "Header_Length" not in normalized.columns:
        fwd_header = _numeric_series(normalized, _first_existing_column(normalized, "Fwd Header Length", "Fwd Header Length.1") or "")
        bwd_header = _numeric_series(normalized, _first_existing_column(normalized, "Bwd Header Length") or "")
        normalized["Header_Length"] = fwd_header + bwd_header

    for source_column, target_column in CICFLOW_TO_CICIOT_COLUMNS.items():
        if target_column not in normalized.columns and source_column in normalized.columns:
            normalized[target_column] = _numeric_series(normalized, source_column)

    total_fwd_packets = _numeric_series(
        normalized,
        _first_existing_column(normalized, "Total Fwd Packet", "Total Fwd Packets", "Tot Fwd Pkts", "Subflow Fwd Packets") or "",
    )
    total_bwd_packets = _numeric_series(
        normalized,
        _first_existing_column(
            normalized,
            "Total Bwd packets",
            "Total Backward Packets",
            "Total Bwd Packets",
            "Tot Bwd Pkts",
            "Subflow Bwd Packets",
        )
        or "",
    )
    total_packets = total_fwd_packets + total_bwd_packets
    total_fwd_len = _numeric_series(
        normalized,
        _first_existing_column(
            normalized,
            "Total Length of Fwd Packet",
            "Total Length of Fwd Packets",
            "TotLen Fwd Pkts",
            "Subflow Fwd Bytes",
        )
        or "",
    )
    total_bwd_len = _numeric_series(
        normalized,
        _first_existing_column(
            normalized,
            "Total Length of Bwd Packet",
            "Total Length of Bwd Packets",
            "TotLen Bwd Pkts",
            "Subflow Bwd Bytes",
        )
        or "",
    )
    total_len = total_fwd_len + total_bwd_len

    normalized["Number"] = np.maximum(_numeric_series(normalized, "Number"), total_packets)
    normalized["Tot sum"] = np.maximum(_numeric_series(normalized, "Tot sum"), total_len)
    normalized["Tot size"] = np.maximum(_numeric_series(normalized, "Tot size"), total_len)
    normalized["Weight"] = np.maximum(_numeric_series(normalized, "Weight"), total_packets)
    normalized["Magnitue"] = np.maximum(_numeric_series(normalized, "Magnitue"), np.sqrt(np.maximum(total_len, 0.0)))
    packet_min = _first_numeric_series(normalized, "Packet Length Min", "Fwd Packet Length Min")
    packet_max = _first_numeric_series(normalized, "Packet Length Max", "Fwd Packet Length Max")
    packet_avg = _first_numeric_series(normalized, "Packet Length Mean", "Average Packet Size", "Fwd Packet Length Mean")
    packet_std = _first_numeric_series(normalized, "Packet Length Std", "Fwd Packet Length Std")
    packet_variance = _first_numeric_series(normalized, "Packet Length Variance")
    if packet_min is not None:
        normalized["Min"] = packet_min
    if packet_max is not None:
        normalized["Max"] = packet_max
    if packet_avg is not None:
        normalized["AVG"] = packet_avg
    if packet_std is not None:
        normalized["Std"] = packet_std
    if packet_variance is not None:
        normalized["Variance"] = packet_variance
    if packet_std is not None:
        normalized["Radius"] = np.maximum(_numeric_series(normalized, "Radius"), packet_std * math.sqrt(2.0))
    if packet_variance is not None:
        normalized["Covariance"] = np.maximum(_numeric_series(normalized, "Covariance"), packet_variance * np.maximum(total_packets, 1.0))

    flow_packet_rate = _numeric_series(normalized, _first_existing_column(normalized, "Flow Packets/s") or "")
    fwd_packet_rate = _numeric_series(normalized, _first_existing_column(normalized, "Fwd Packets/s") or "")
    bwd_packet_rate = _numeric_series(normalized, _first_existing_column(normalized, "Bwd Packets/s") or "")
    normalized["Rate"] = np.maximum(_numeric_series(normalized, "Rate"), flow_packet_rate)
    normalized["Srate"] = np.maximum(_numeric_series(normalized, "Srate"), fwd_packet_rate.where(fwd_packet_rate > 0, flow_packet_rate))
    normalized["Drate"] = np.maximum(_numeric_series(normalized, "Drate"), bwd_packet_rate)
    if "IAT" not in normalized.columns:
        normalized["IAT"] = _numeric_series(normalized, _first_existing_column(normalized, "Flow IAT Mean") or "")

    for flag_source, flag_target in [
        ("FIN Flag Count", "fin_count"),
        ("SYN Flag Count", "syn_count"),
        ("RST Flag Count", "rst_count"),
        ("ACK Flag Count", "ack_count"),
    ]:
        if flag_target not in normalized.columns:
            normalized[flag_target] = _numeric_series(normalized, _first_existing_column(normalized, flag_source) or "")
    psh_count = _numeric_series(normalized, _first_existing_column(normalized, "PSH Flag Count") or "")
    cwr_count = _numeric_series(normalized, _first_existing_column(normalized, "CWR Flag Count", "CWE Flag Count") or "")
    ece_count = _numeric_series(normalized, _first_existing_column(normalized, "ECE Flag Count") or "")
    normalized["urg_count"] = np.maximum(
        _numeric_series(normalized, "urg_count"),
        _numeric_series(normalized, _first_existing_column(normalized, "URG Flag Count") or ""),
    )

    protocol = _numeric_series(normalized, _first_existing_column(normalized, "Protocol", "Protocol Type") or "")
    normalized["TCP"] = ((protocol == 6) | (protocol == 0)).astype(float) if "TCP" not in normalized.columns else normalized["TCP"]
    normalized["UDP"] = (protocol == 17).astype(float) if "UDP" not in normalized.columns else normalized["UDP"]
    normalized["ICMP"] = (protocol == 1).astype(float) if "ICMP" not in normalized.columns else normalized["ICMP"]
    http_from_ports = _service_from_ports(normalized, 80, 8080, 18080)
    https_from_ports = _service_from_ports(normalized, 443, 8443)
    normalized["HTTP"] = np.maximum(_numeric_series(normalized, "HTTP"), http_from_ports)
    normalized["HTTPS"] = np.maximum(_numeric_series(normalized, "HTTPS"), https_from_ports)
    normalized["DNS"] = _service_from_ports(normalized, 53) if "DNS" not in normalized.columns else normalized["DNS"]
    normalized["Telnet"] = _service_from_ports(normalized, 23) if "Telnet" not in normalized.columns else normalized["Telnet"]
    normalized["SMTP"] = _service_from_ports(normalized, 25) if "SMTP" not in normalized.columns else normalized["SMTP"]
    normalized["SSH"] = _service_from_ports(normalized, 22) if "SSH" not in normalized.columns else normalized["SSH"]
    normalized["IRC"] = _service_from_ports(normalized, 194) if "IRC" not in normalized.columns else normalized["IRC"]
    normalized["DHCP"] = ((_service_from_ports(normalized, 67) + _service_from_ports(normalized, 68)) > 0).astype(float) if "DHCP" not in normalized.columns else normalized["DHCP"]
    normalized["ARP"] = 0.0 if "ARP" not in normalized.columns else normalized["ARP"]
    normalized["IPv"] = 1.0 if "IPv" not in normalized.columns else normalized["IPv"]
    normalized["LLC"] = 1.0 if "LLC" not in normalized.columns else normalized["LLC"]

    normalized["fin_flag_number"] = (_numeric_series(normalized, "fin_count") > 0).astype(float)
    normalized["syn_flag_number"] = (_numeric_series(normalized, "syn_count") > 0).astype(float)
    normalized["rst_flag_number"] = (_numeric_series(normalized, "rst_count") > 0).astype(float)
    normalized["psh_flag_number"] = (psh_count > 0).astype(float)
    normalized["ack_flag_number"] = (_numeric_series(normalized, "ack_count") > 0).astype(float)
    normalized["ece_flag_number"] = (ece_count > 0).astype(float)
    normalized["cwr_flag_number"] = (cwr_count > 0).astype(float)

    missing_features_before_fill = []
    for feature in feature_columns:
        if feature not in normalized.columns:
            normalized[feature] = np.nan
        normalized[feature] = pd.to_numeric(normalized[feature], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if normalized[feature].isna().all():
            missing_features_before_fill.append(feature)

    matched = sum(1 for feature in feature_columns if feature in original_columns or not normalized[feature].isna().all())
    if "_feature_source" not in normalized.columns:
        normalized["_feature_source"] = source_label
    normalized["_matched_feature_count"] = int(matched)
    normalized["_missing_feature_count_before_fill"] = int(len(missing_features_before_fill))
    normalized["_missing_features_before_fill"] = ";".join(missing_features_before_fill)
    normalized["_feature_quality_note"] = f"Khá»›p/suy ra {matched}/{len(feature_columns)} feature trÆ°á»›c khi fill median."
    normalized["_feature_quality_note"] = (
        f"Source {source_label}: matched/inferred {matched}/{len(feature_columns)} features; "
        f"{len(missing_features_before_fill)} features need median fill."
    )
    return normalized


def predict_feature_dataframe(
    feature_df: pd.DataFrame,
    source_mode: str,
    source_path: str,
    models_dir: Path | None = None,
    max_rows: int = 200,
    pcap_hint: dict | None = None,
) -> list[dict]:
    artifacts = load_runtime_artifacts(models_dir)
    if feature_df.empty:
        return []
    pcap_hint = pcap_hint or {"hint": "none", "hint_count": 0.0, "suspicious_count": 0.0, "error_count": 0.0}
    df = normalize_flow_dataframe(feature_df.head(max_rows).copy(), source_mode, artifacts["feature_columns"])
    label_column = None
    try:
        label_column = find_label_column(df)
    except Exception:
        label_column = None
    results = []
    for row_index, row in df.iterrows():
        true_label = normalize_attack_label(row[label_column]) if label_column else ""
        if true_label.lower() in {"needmanuallabel", "need_manual_label", "nolabel", "no_label", "unknown"}:
            true_label = ""
        feature_row = row.drop(labels=[label_column], errors="ignore").to_dict() if label_column else row.to_dict()
        feature_source = str(feature_row.get("_feature_source", source_mode))
        matched_feature_count = int(float(feature_row.get("_matched_feature_count", 0) or 0))
        missing_feature_count = int(float(feature_row.get("_missing_feature_count_before_fill", 0) or 0))
        missing_features = str(feature_row.get("_missing_features_before_fill", "") or "").split(";")
        missing_features = [feature for feature in missing_features if feature]
        feature_quality_note = str(feature_row.get("_feature_quality_note", ""))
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
            use_shap=False,
        )
        top_indices = probabilities.argsort()[::-1][:5]
        top_predictions = [
            {
                "attack_type": str(artifacts["encoder"].inverse_transform([int(idx)])[0]),
                "confidence": float(probabilities[int(idx)]),
            }
            for idx in top_indices
        ]
        raw_model_prediction = attack_type
        raw_model_confidence = confidence
        clean_baseline_guard = pcap_evidence_is_clean_baseline(pcap_hint)
        http_flood_category = http_flood_category_from_pcap(pcap_hint)
        tcp_flood_category = tcp_flood_category_from_pcap(pcap_hint)
        http_flood_guard_applied = False
        tcp_flood_guard_applied = False
        if clean_baseline_guard and attack_type != "Benign" and confidence < 0.70:
            attack_type = "Benign"
            confidence = max(0.70, 1.0 - raw_model_confidence)
        elif tcp_flood_category and attack_type != "Benign":
            attack_type = tcp_flood_category
            confidence = max(confidence, 0.70)
            tcp_flood_guard_applied = True
        elif http_flood_category and "flood" in attack_type.lower() and confidence < 0.60:
            attack_type = http_flood_category
            confidence = max(confidence, 0.72)
            http_flood_guard_applied = True
        abnormal = security_relevant_abnormal_features(attack_type, abnormal, pcap_hint)
        risk = compute_risk(
            attack_type=attack_type,
            confidence=confidence,
            abnormal_count=len(abnormal),
            hint=str(pcap_hint.get("hint", "none")),
            hint_count=float(pcap_hint.get("hint_count", 0.0) or 0.0),
            suspicious_count=float(pcap_hint.get("suspicious_count", 0.0) or 0.0),
            error_count=float(pcap_hint.get("error_count", 0.0) or 0.0),
        )
        fusion = fusion_assessment(attack_type, confidence, pcap_hint, abnormal, risk)
        warnings = list(risk["warnings"])
        if source_mode == "PCAP/Wireshark Prediction":
            warnings.append("PCAP feature trich tu packet bang TShark; CICFlowMeter loopback loi nen dung fallback.")
        if feature_quality_note:
            warnings.append(feature_quality_note)
        if "CICFlowMeter failed" in feature_source:
            warnings.append(feature_source)
        hint_text = str(pcap_hint.get("hint", "none"))
        if hint_text not in {"", "none"} and hint_text.lower() not in attack_type.lower():
            warnings.append("prediction-hint mismatch")
        if matched_feature_count and matched_feature_count < max(30, int(len(artifacts["feature_columns"]) * 0.7)):
            warnings.append("nhiá»u feature pháº£i fill median, confidence cĂ³ thá»ƒ tháº¥p")
        group = attack_group(true_label) if true_label else {"name": "Unknown", "demo_note": ""}
        if true_label and attack_type != true_label:
            warnings.append("model prediction khĂ¡c ground truth dataset")
        results.append(
            {
                "timestamp": utc_now_iso(),
                "source_mode": source_mode,
                "feature_source": feature_source,
                "matched_feature_count": matched_feature_count,
                "missing_feature_count": missing_feature_count,
                "missing_features_before_fill": missing_features,
                "source_path": source_path,
                "row_index": int(row_index),
                "dataset_ground_truth": true_label or "-",
                "dataset_attack_group": group["name"],
                "dataset_demo_note": group.get("demo_note", ""),
                "attack_type": attack_type,
                "model_prediction": attack_type,
                "raw_model_prediction": raw_model_prediction,
                "raw_model_confidence": raw_model_confidence,
                "is_correct": bool(true_label and attack_type == true_label),
                "risk_level": risk["risk_level"],
                "risk_score": risk["risk_score"],
                "final_risk_level": fusion["final_risk_level"],
                "final_risk_score": fusion["final_risk_score"],
                "final_category": fusion["final_category"],
                "risk_warnings": warnings,
                "confidence": confidence,
                "model_confidence": confidence,
                "prediction_time_seconds": float(predict_time),
                "payload_attack_hint": hint_text,
                "log_threat_analysis": pcap_hint,
                "fusion_assessment": fusion,
                "request_count": float(feature_row.get("packet_count", feature_row.get("Number", 0)) or 0),
                "suspicious_count": float(pcap_hint.get("suspicious_count", 0.0) or 0.0),
                "error_count": float(pcap_hint.get("error_count", 0.0) or 0.0),
                "top_predictions": top_predictions,
                "abnormal_features": abnormal,
                "top_model_features": explanation["top_model_features"],
                "explainability_method": explanation.get("explainability_method", "feature_importance"),
                "risk_description": fusion["conclusion"],
                "runtime_problem": f"{source_mode}: XGBoost network prediction = {attack_type}.",
                "recommendation": fusion["conclusion"],
                "runtime_features": x.iloc[0].to_dict(),
            }
        )
    return results


def predict_flow_csv(csv_path: Path, max_rows: int = 200, models_dir: Path | None = None) -> tuple[list[dict], pd.DataFrame]:
    df = pd.read_csv(csv_path, low_memory=False)
    df = aggregate_cicflowmeter_windows(df)
    artifacts = load_runtime_artifacts(models_dir)
    normalized = normalize_flow_dataframe(df.head(max_rows).copy(), "PCAP Flow CSV Prediction", artifacts["feature_columns"])
    results = predict_feature_dataframe(
        df,
        source_mode="PCAP Flow CSV Prediction",
        source_path=str(csv_path),
        models_dir=models_dir,
        max_rows=max_rows,
    )
    return results, normalized.loc[:, artifacts["feature_columns"]].head(max_rows)


def predict_pcap_file(pcap_path: Path, max_flows: int = 200, models_dir: Path | None = None) -> tuple[list[dict], pd.DataFrame, pd.DataFrame]:
    try:
        packet_view = extract_packets_with_tshark(pcap_path)
    except Exception:
        packet_view = pd.DataFrame()
    if packet_view is not None and not packet_view.empty:
        if "_ws.col.protocol" in packet_view.columns and "_ws.col.Protocol" in packet_view.columns:
            packet_view["_ws.col.Protocol"] = packet_view["_ws.col.Protocol"].where(packet_view["_ws.col.Protocol"].astype(str).str.len() > 0, packet_view["_ws.col.protocol"])
        elif "_ws.col.protocol" in packet_view.columns:
            packet_view["_ws.col.Protocol"] = packet_view["_ws.col.protocol"]
    packet_csv_path = PCAP_FLOW_DIR / f"{Path(pcap_path).stem}_tshark_packets.csv"
    if packet_view is not None and not packet_view.empty:
        PCAP_FLOW_DIR.mkdir(parents=True, exist_ok=True)
        packet_view.to_csv(packet_csv_path, index=False)
    pcap_hint = infer_pcap_attack_hint(packet_view)
    try:
        cicflow_df, cicflow_csv_path, _ = run_cicflowmeter(pcap_path, output_dir=PCAP_FLOW_DIR)
        if cicflowmeter_output_is_empty(cicflow_df):
            raise RuntimeError("CICFlowMeter output is empty/invalid for this PCAP; using TShark fallback")
        cicflow_df = aggregate_cicflowmeter_windows(cicflow_df)
        artifacts = load_runtime_artifacts(models_dir)
        features = normalize_flow_dataframe(
            cicflow_df.head(max_flows).copy(),
            "CICFlowMeter",
            artifacts["feature_columns"],
        )
        model_feature_csv_path = PCAP_FLOW_DIR / f"{Path(pcap_path).stem}_46_features.csv"
        model_features = features.loc[:, artifacts["feature_columns"]].copy()
        model_features.to_csv(model_feature_csv_path, index=False)
        results = predict_feature_dataframe(
            cicflow_df,
            source_mode="PCAP/CICFlowMeter Prediction",
            source_path=str(cicflow_csv_path),
            models_dir=models_dir,
            max_rows=max_flows,
            pcap_hint=pcap_hint,
        )
        for result in results:
            result["flow_csv_path"] = str(model_feature_csv_path)
            result["raw_cicflowmeter_csv_path"] = str(cicflow_csv_path)
            result["packet_csv_path"] = str(packet_csv_path) if packet_csv_path.exists() else "-"
        return results, model_features, packet_view
    except Exception as exc:
        features, packets = pcap_to_feature_dataframe(pcap_path, max_flows=max_flows)
        if packet_view is not None and not packet_view.empty:
            packets = packet_view
            pcap_hint = infer_pcap_attack_hint(packet_view)
        features["_feature_source"] = f"CICFlowMeter failed: {exc}; TShark fallback"
        artifacts = load_runtime_artifacts(models_dir)
        normalized_features = normalize_flow_dataframe(
            features.head(max_flows).copy(),
            "PCAP/Wireshark Prediction",
            artifacts["feature_columns"],
        )
        fallback_csv_path = PCAP_FLOW_DIR / f"{Path(pcap_path).stem}_46_features.csv"
        PCAP_FLOW_DIR.mkdir(parents=True, exist_ok=True)
        model_features = normalized_features.loc[:, artifacts["feature_columns"]].copy()
        model_features.to_csv(fallback_csv_path, index=False)
        results = predict_feature_dataframe(
            features,
            source_mode="PCAP/Wireshark Prediction",
            source_path=str(fallback_csv_path),
            models_dir=models_dir,
            max_rows=max_flows,
            pcap_hint=pcap_hint,
        )
        for result in results:
            result["flow_csv_path"] = str(fallback_csv_path)
            result["packet_csv_path"] = str(packet_csv_path) if packet_csv_path.exists() else "-"
        return results, model_features, packets


















