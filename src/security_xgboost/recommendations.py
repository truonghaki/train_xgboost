from __future__ import annotations


def recommendation_for(attack_type: str, risk_level: str, abnormal_features: list[dict] | None = None) -> str:
    attack = attack_type.lower()
    if attack_type == "Benign":
        return "Traffic hiện tại giống hành vi bình thường. Tiếp tục ghi log và cập nhật baseline Benign."
    if "ddos" in attack or "dos" in attack or "flood" in attack:
        return "Áp dụng rate limiting, chặn IP tạo tải bất thường, bật CDN/WAF chống DDoS và theo dõi tài nguyên dịch vụ."
    if "injection" in attack or "sql" in attack or "xss" in attack or "command" in attack:
        return "Validate input, dùng parameterized query, encode output và thêm rule WAF cho payload injection."
    if "brute" in attack or "dictionary" in attack:
        return "Giới hạn số lần đăng nhập, bật MFA, khóa tạm tài khoản/IP lỗi nhiều và cảnh báo credential stuffing."
    if "recon" in attack or "scan" in attack:
        return "Ẩn endpoint nhạy cảm, trả lỗi chung, chặn scanner signature và cảnh báo khi có thăm dò lặp lại."
    if "spoof" in attack or "mitm" in attack:
        return "Kiểm tra network segmentation, ARP inspection, bắt buộc TLS và rà soát thay đổi gateway bất thường."
    if risk_level in {"High", "Critical"}:
        return "Điều tra ngay, cô lập nguồn nghi vấn, bảo toàn log và áp dụng rule chặn tạm thời."
    return "Tiếp tục theo dõi nguồn này, giữ sự kiện để tương quan và rà soát các feature runtime bất thường."


def risk_description(attack_type: str, risk_level: str) -> str:
    if attack_type == "Benign":
        return "Không phát hiện dấu hiệu tấn công rõ ràng trong window hiện tại."
    attack = attack_type.lower()
    if "ddos" in attack or "dos" in attack or "flood" in attack:
        return "Lưu lượng có dấu hiệu làm cạn tài nguyên dịch vụ hoặc gây gián đoạn truy cập."
    if "injection" in attack or "sql" in attack or "xss" in attack or "command" in attack:
        return "Payload có dấu hiệu khai thác đầu vào ứng dụng, có thể dẫn tới rò rỉ dữ liệu hoặc thực thi mã."
    if "brute" in attack or "dictionary" in attack:
        return "Có dấu hiệu dò mật khẩu hoặc thử thông tin đăng nhập lặp lại."
    if "recon" in attack or "scan" in attack:
        return "Có dấu hiệu thăm dò endpoint, tìm tài nguyên ẩn hoặc fingerprint hệ thống."
    if risk_level in {"High", "Critical"}:
        return "Rủi ro cao, cần điều tra ngay vì mô hình và rule runtime cùng chỉ ra bất thường."
    return "Có dấu hiệu bất thường cần theo dõi và tương quan thêm với log tiếp theo."
