from __future__ import annotations

import json
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote_plus, urlparse

ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "logs" / "raw_requests.jsonl"


ATTACK_LAUNCHER_HTML = r"""<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Security XGBoost Attack Launcher</title>
  <style>
    body { font-family: Arial, sans-serif; margin: 0; background: #0f172a; color: #f8fafc; }
    main { max-width: 920px; margin: 0 auto; padding: 20px; }
    h1 { font-size: 28px; margin-bottom: 8px; }
    h2 { margin: 22px 0 8px; font-size: 18px; color: #93c5fd; }
    p { color: #cbd5e1; line-height: 1.5; }
    button { width: 100%; margin: 6px 0; padding: 13px 14px; border: 0; border-radius: 8px; background: #ef4444; color: white; font-weight: 700; font-size: 15px; text-align: left; }
    button.secondary { background: #2563eb; }
    button.neutral { background: #334155; }
    button.good { background: #15803d; }
    button.warn { background: #b45309; }
    small { display: block; margin-top: 4px; color: #dbeafe; font-weight: 400; }
    pre { white-space: pre-wrap; background: #020617; border: 1px solid #334155; border-radius: 8px; padding: 12px; min-height: 120px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 10px; }
    .note { border: 1px solid #334155; border-radius: 8px; padding: 10px 12px; background: #111827; }
  </style>
</head>
<body>
<main>
  <h1>Attack Launcher - Security XGBoost Demo</h1>
  <p class="note">Mo tren dien thoai/may ngoai cung Wi-Fi. Chi giu 3 kich ban demo on dinh: Benign, DoS-HTTP_Flood va DoS-TCP_Flood.</p>
  <h2>Kich ban demo chinh</h2>
  <div class="grid">
    <button class="neutral" onclick="runBaseline()">Benign<small>24 request hop le, 1 worker, delay 700ms.</small></button>
    <button onclick="runDemoLabel('DoS-HTTP_Flood', 'dos_http')">DoS-HTTP_Flood<small>80 request HTTP, 4 worker, delay 35ms.</small></button>
    <button onclick="runDemoLabel('DoS-TCP_Flood', 'dos_tcp')">DoS-TCP_Flood<small>140 ket noi/request ngan, 6 worker, delay 15ms.</small></button>
  </div>
  <p id="status">San sang.</p>
  <pre id="log"></pre>
</main>
<script>
const logBox = document.getElementById("log");
const statusBox = document.getElementById("status");

function log(message) {
  logBox.textContent += message + "\n";
  logBox.scrollTop = logBox.scrollHeight;
}

async function send(path, options = {}) {
  try {
    const response = await fetch(path, {
      cache: "no-store",
      ...options,
      headers: {
        "X-Demo-Client": "mobile-attack-launcher",
        ...(options.headers || {})
      }
    });
    return response.status;
  } catch (error) {
    log("ERR " + path + " - " + error);
    return 0;
  }
}

function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

function withDemo(path, label, extra = "") {
  const joiner = path.includes("?") ? "&" : "?";
  return path + joiner + "scenario=traffic" + extra + "&ts=" + Date.now();
}

async function runBatch(name, count, workerCount, makeRequest, delayMs = 0) {
  logBox.textContent = "";
  statusBox.textContent = "Äang cháº¡y " + name + "...";
  let done = 0;
  const workers = Array.from({length: workerCount}, async (_, workerId) => {
    for (let i = workerId; i < count; i += workerCount) {
      const status = await makeRequest(i);
      if (delayMs > 0) {
        await sleep(delayMs);
      }
      done += 1;
      if (done % 25 === 0 || done === count) {
        statusBox.textContent = name + ": " + done + "/" + count + " request";
        log(name + " " + done + "/" + count + " status=" + status);
      }
    }
  });
  await Promise.all(workers);
  statusBox.textContent = "HoĂ n thĂ nh " + name + ": " + count + " request.";
  log("DONE " + name);
}

function runDemoLabel(label, profile) {
  if (profile === "dos_http") {
    const paths = ["/api/products", "/api/search?q=flood", "/health"];
    runBatch(label, 80, 4, (i) =>
      send(withDemo(paths[i % paths.length], label, "&flood=dos&seq=" + i))
    , 35);
    return;
  }
  if (profile === "dos_tcp") {
    const paths = ["/health", "/api/products", "/api/search?q=router"];
    runBatch(label, 140, 6, (i) =>
      send(paths[i % paths.length] + (paths[i % paths.length].includes("?") ? "&" : "?") + "conn=" + i + "&ts=" + Date.now())
    , 15);
    return;
  }
}


function runBaseline() {
  const paths = ["/health", "/api/products", "/api/search?q=router", "/api/search?q=sensor"];
  runBatch(
    "Baseline",
    24,
    1,
    (i) => send(paths[i % paths.length] + (paths[i % paths.length].includes("?") ? "&" : "?") + "normal=baseline"),
    700
  );
}
</script>
</body>
</html>"""


def utc_now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def suspicious_reason(path: str, query: str, body: str, headers: dict) -> list[str]:
    text = unquote_plus(f"{path} {query} {body} {headers.get('user-agent', '')}").lower()
    checks = {
        "sql_injection": ["union", "select", "drop", "or 1=1", "information_schema", "sqlmap", "--"],
        "xss": ["<script", "javascript:", "onerror=", "onload=", "alert("],
        "path_traversal": ["../", "/etc/passwd", ".env", ".git/config"],
        "scanner": ["wp-admin", "nmap", "nikto", "sqlmap", "gobuster", "dirbuster", "server-status", "phpinfo"],
        "bruteforce": ["login", "password", "passwd", "hydra", "credential", "administrator"],
        "flood": ["flood", "slowloris", "ddos", "dos-", "mirai", "fragmentation"],
        "spoofing": ["spoofing", "arp", "dns"],
    }
    return [name for name, needles in checks.items() if any(needle in text for needle in needles)]


def attack_tag_from_reasons(reasons: list[str]) -> str | None:
    if "sql_injection" in reasons:
        return "SqlInjection"
    if "xss" in reasons:
        return "XSS"
    if "bruteforce" in reasons:
        return "DictionaryBruteForce"
    if "flood" in reasons:
        return "DoS-HTTP_Flood"
    if "path_traversal" in reasons or "scanner" in reasons:
        return None
    return None


class DemoRequestHandler(BaseHTTPRequestHandler):
    server_version = "SecurityDemoHTTP/0.1"
    protocol_version = "HTTP/1.0"

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def _send_html(self, status: int, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", "0") or 0)
        return self.rfile.read(length) if length else b""

    def _route(self, method: str, body: bytes) -> tuple[int, dict | str, str | None]:
        parsed = urlparse(self.path)
        path = parsed.path
        params = parse_qs(parsed.query)
        body_text = body.decode("utf-8", errors="replace")
        headers = {k.lower(): v for k, v in self.headers.items()}
        reasons = suspicious_reason(path, parsed.query, body_text, headers)
        reason_tag = attack_tag_from_reasons(reasons)

        if path == "/":
            return (
                HTTPStatus.OK,
                "<h1>Security XGBoost Demo Web App</h1><p>Use /api/products, /api/search, /login, /admin, /upload, /health.</p><p><a href='/attack-launcher'>Open attack launcher</a></p>",
                None,
            )
        if path == "/attack-launcher":
            return HTTPStatus.OK, ATTACK_LAUNCHER_HTML, None
        if path == "/health":
            return HTTPStatus.OK, {"status": "ok", "service": "demo-web-app"}, None
        if path == "/api/products":
            return HTTPStatus.OK, {"items": [{"id": 1, "name": "router"}, {"id": 2, "name": "sensor"}]}, reason_tag
        if path == "/api/search":
            if reason_tag:
                return HTTPStatus.BAD_REQUEST, {"status": "blocked", "reasons": reasons}, reason_tag
            return HTTPStatus.OK, {"query": params.get("q", [""])[0], "results": ["alpha", "beta"]}, None
        if path == "/api/order" and method in {"POST", "PUT"}:
            if reason_tag:
                return HTTPStatus.BAD_REQUEST, {"status": "blocked", "reasons": reasons}, reason_tag
            return HTTPStatus.CREATED, {"status": "created", "bytes": len(body)}, None
        if path == "/login" and method == "POST":
            if "bruteforce" in reasons or "admin" in body_text.lower():
                return HTTPStatus.UNAUTHORIZED, {"status": "denied"}, "DictionaryBruteForce"
            return HTTPStatus.OK, {"status": "logged_in"}, None
        if path == "/admin":
            return HTTPStatus.FORBIDDEN, {"status": "forbidden"}, None
        if path == "/upload" and method == "POST":
            return HTTPStatus.ACCEPTED, {"status": "accepted", "bytes": len(body)}, None
        if reasons:
            return HTTPStatus.BAD_REQUEST, {"status": "blocked", "reasons": reasons}, reason_tag
        return HTTPStatus.NOT_FOUND, {"status": "not_found", "path": path}, None

    def _handle(self, method: str) -> None:
        start = time.perf_counter()
        body = self._read_body()
        status, payload, attack_tag = self._route(method, body)
        duration_ms = (time.perf_counter() - start) * 1000
        parsed = urlparse(self.path)
        headers = {k.lower(): v for k, v in self.headers.items()}
        body_preview = body[:500].decode("utf-8", errors="replace")
        reasons = suspicious_reason(parsed.path, parsed.query, body_preview, headers)
        log_row = {
            "timestamp": utc_now_iso(),
            "source_ip": self.client_address[0],
            "method": method,
            "scheme": "http",
            "path": parsed.path,
            "query": parsed.query,
            "status": int(status),
            "duration_ms": float(duration_ms),
            "header_length": int(sum(len(k) + len(v) + 4 for k, v in headers.items())),
            "body_length": int(len(body)),
            "user_agent": headers.get("user-agent", ""),
            "referer": headers.get("referer", ""),
            "content_type": headers.get("content-type", ""),
            "host": headers.get("host", ""),
            "body_preview": body_preview,
            "is_suspicious": bool(reasons or attack_tag),
            "suspicious_reasons": reasons,
            "attack_tag": attack_tag,
        }
        append_jsonl(LOG_PATH, log_row)
        if isinstance(payload, str):
            self._send_html(int(status), payload)
        else:
            self._send_json(int(status), payload)

    def do_GET(self) -> None:
        self._handle("GET")

    def do_POST(self) -> None:
        self._handle("POST")

    def do_PUT(self) -> None:
        self._handle("PUT")

    def do_DELETE(self) -> None:
        self._handle("DELETE")

    def log_message(self, format: str, *args) -> None:
        return


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run vulnerable demo web app for security monitoring.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), DemoRequestHandler)
    print(f"Demo web app listening on http://{args.host}:{args.port}")
    print(f"Writing raw request logs to {LOG_PATH}")
    server.serve_forever()


if __name__ == "__main__":
    main()





