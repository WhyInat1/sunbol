"""The demo Space's front door (space/proxy.py), against a fake Sunbol server."""
from __future__ import annotations

import http.client
import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("space_proxy", ROOT / "space/proxy.py")
proxy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proxy)

KEY = "backend-key-123"
SUNBOL_HEADERS = {
    "X-Sunbol-Synthetic": "true",
    "X-Sunbol-Language": "en",
    "X-Sunbol-Voice": "af_heart",
    "X-Sunbol-Warnings": "[]",
}


class Backend(BaseHTTPRequestHandler):
    seen: list = []

    def log_message(self, *a):
        pass

    def _reply(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else b""
        Backend.seen.append({"path": self.path, "auth": self.headers.get("Authorization"), "len": len(body)})
        if self.headers.get("Authorization") != f"Bearer {KEY}" and self.path != "/health":
            out, status = b'{"error":{"code":"UNAUTHORIZED","message":"no"}}', 401
        elif self.path == "/health":
            out, status = b'{"status":"ok"}', 200
        else:
            out, status = json.dumps({"text": "ok", "path": self.path}).encode(), 200
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        if status == 200 and self.path == "/v1/audio/speech":
            for k, v in SUNBOL_HEADERS.items():
                self.send_header(k, v)
            self.send_header("X-Other", "secret-internal")
            self.send_header("Server", "backend/1.0")
            self.send_header("Set-Cookie", "a=b")
        self.end_headers()
        self.wfile.write(out)

    do_GET = do_POST = _reply


def _serve(handler):
    s = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s


@pytest.fixture()
def front(monkeypatch):
    monkeypatch.setenv("SUNBOL_API_KEY", KEY)
    Backend.seen = []
    back = _serve(Backend)
    limits = proxy.Limits(per_minute=5, concurrent=1)
    f = _serve(proxy.make_handler(f"http://127.0.0.1:{back.server_address[1]}", limits, None))
    yield f.server_address[1], back
    f.shutdown()
    back.shutdown()


def _req(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request(method, path, body=body, headers=headers or {})
    r = c.getresponse()
    data = r.read()
    hdrs = dict(r.getheaders())
    c.close()
    return r.status, hdrs, data


def test_static_page_with_strict_headers(front):
    port, _ = front
    status, h, body = _req(port, "GET", "/")
    assert status == 200 and b"<h1>" in body
    assert "script-src 'self'" in h["Content-Security-Policy"]
    assert "unsafe-inline" not in h["Content-Security-Policy"]
    assert h["X-Content-Type-Options"] == "nosniff"
    assert h["Referrer-Policy"] == "no-referrer"
    status, h, _ = _req(port, "GET", "/app.js")
    assert status == 200 and h["Content-Type"].startswith("text/javascript")


def test_no_path_traversal(front):
    port, _ = front
    for p in ("/../proxy.py", "/%2e%2e/proxy.py", "/../../etc/passwd", "/vendor/../../start.sh"):
        status, _, body = _req(port, "GET", p)
        assert status == 404, p
        assert b"Sunbol demo front door" not in body


def test_api_calls_get_the_key_and_the_browser_never_does(front):
    port, _ = front
    status, h, body = _req(port, "POST", "/v1/audio/transcriptions", body=b"abc", headers={"Content-Type": "multipart/form-data; boundary=x"})
    assert status == 200 and json.loads(body)["text"] == "ok"
    assert Backend.seen[-1]["auth"] == f"Bearer {KEY}"
    assert KEY.encode() not in body and KEY not in json.dumps(h)
    status, _, body = _req(port, "GET", "/health")
    assert status == 200 and json.loads(body) == {"status": "ok"}


def test_unknown_api_routes_are_not_forwarded(front):
    port, _ = front
    n = len(Backend.seen)
    for method, path in (("GET", "/v1/admin"), ("POST", "/v1/models"), ("POST", "/health"), ("DELETE", "/v1/models")):
        status, _, _ = _req(port, method, path, body=b"" if method != "GET" else None)
        assert status in (404, 501), (method, path, status)
    assert len(Backend.seen) == n


def test_upload_over_25_mb_is_refused_without_reading_it(front):
    port, _ = front
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.putrequest("POST", "/v1/audio/transcriptions")
    c.putheader("Content-Length", str(25 * 1024 * 1024 + 1))
    c.endheaders()
    r = c.getresponse()
    body = json.loads(r.read())
    assert r.status == 413 and body["error"]["code"] == "TOO_LARGE" and body["error"]["param"] == "file"
    c.close()


def test_negative_content_length_is_refused_without_reading(front):
    port, _ = front
    n = len(Backend.seen)
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.putrequest("POST", "/v1/audio/transcriptions")
    c.putheader("Content-Length", "-1")
    c.endheaders(message_body=b"x" * 4096)
    r = c.getresponse()
    body = json.loads(r.read())
    assert r.status == 400 and body["error"]["code"] == "INVALID_ARGUMENT"
    c.close()
    assert len(Backend.seen) == n
    handler = proxy.make_handler("http://127.0.0.1:9", proxy.Limits(per_minute=5, concurrent=1), None)
    assert handler.timeout == 60


def test_rate_limit_per_visitor(front):
    port, _ = front
    codes = [_req(port, "POST", "/v1/audio/speech", body=b"{}", headers={"X-Forwarded-For": "203.0.113.9"})[0] for _ in range(7)]
    assert codes[:5] == [200] * 5 and codes[5:] == [429, 429]
    assert _req(port, "POST", "/v1/audio/speech", body=b"{}", headers={"X-Forwarded-For": "198.51.100.1"})[0] == 200


def test_backend_down_means_starting_for_health(monkeypatch):
    monkeypatch.setenv("SUNBOL_API_KEY", KEY)
    f = _serve(proxy.make_handler("http://127.0.0.1:9", proxy.Limits(5, 1), None))
    try:
        status, _, body = _req(f.server_address[1], "GET", "/health")
        assert status == 503 and json.loads(body) == {"status": "starting"}
        status, _, body = _req(f.server_address[1], "POST", "/v1/audio/speech", body=b"{}")
        assert status == 502 and json.loads(body)["error"]["code"] == "SERVER"
    finally:
        f.shutdown()


def test_key_is_reread_from_sunbol_home_after_a_401(monkeypatch, tmp_path):
    monkeypatch.delenv("SUNBOL_API_KEY", raising=False)
    (tmp_path / "server").mkdir()
    (tmp_path / "server" / "api_key").write_text(KEY + "\n")
    Backend.seen = []
    back = _serve(Backend)
    f = _serve(proxy.make_handler(f"http://127.0.0.1:{back.server_address[1]}", proxy.Limits(5, 1), str(tmp_path)))
    try:
        status, _, _ = _req(f.server_address[1], "GET", "/v1/models")
        assert status == 200 and Backend.seen[-1]["auth"] == f"Bearer {KEY}"
    finally:
        f.shutdown()
        back.shutdown()


# ---------------------------------------------------------------- legal round: headers, visitors, retention


def test_only_the_four_sunbol_headers_are_passed_on(front):
    port, _ = front
    status, h, _ = _req(port, "POST", "/v1/audio/speech", body=b"{}", headers={"Content-Type": "application/json"})
    assert status == 200
    for k, v in SUNBOL_HEADERS.items():
        assert h.get(k) == v, k
    for dropped in ("X-Other", "Set-Cookie"):
        assert dropped not in h
    assert h.get("Server", "").startswith("sunbol-space")


@pytest.mark.parametrize(
    "xff,peer,n,expected",
    [
        (None, "10.0.0.5", 1, "10.0.0.5"),
        ("198.51.100.7", "10.0.0.5", 1, "198.51.100.7"),
        ("6.6.6.6, 198.51.100.7", "10.0.0.5", 1, "198.51.100.7"),  # spoofed leftmost value ignored
        ("6.6.6.6, 198.51.100.7, 10.1.1.1", "10.0.0.5", 2, "198.51.100.7"),
        ("198.51.100.7", "10.0.0.5", 2, "10.0.0.5"),  # too few entries
        ("not-an-ip", "10.0.0.5", 1, "10.0.0.5"),
        ("6.6.6.6, ", "10.0.0.5", 1, "10.0.0.5"),
        ("6.6.6.6, 198.51.100.7", "10.0.0.5", 0, "10.0.0.5"),  # 0 = socket address only
        ("2001:db8:1:2:aaaa::1", "10.0.0.5", 1, "2001:db8:1:2::/64"),
        ("2001:db8:1:2:bbbb::9", "10.0.0.5", 1, "2001:db8:1:2::/64"),
        ("::ffff:198.51.100.7", "10.0.0.5", 1, "198.51.100.7"),
    ],
)
def test_visitor_address_trusts_only_the_proxy_entry(xff, peer, n, expected):
    assert proxy.visitor_address(xff, peer, n) == expected


def test_rotating_a_spoofed_leftmost_value_does_not_reset_the_budget(front):
    port, _ = front
    codes = [
        _req(port, "POST", "/v1/audio/speech", body=b"{}", headers={"X-Forwarded-For": f"10.9.9.{i}, 203.0.113.50"})[0]
        for i in range(7)
    ]
    assert codes[:5] == [200] * 5 and codes[5:] == [429, 429]


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_only_a_scrambled_address_is_kept_and_only_for_about_a_minute():
    clock = FakeClock()
    lim = proxy.Limits(per_minute=5, concurrent=1, clock=clock)
    assert lim.check("198.51.100.7") == "ok"
    assert len(lim.hits) == 1
    (k,) = lim.hits
    assert len(k) == 16 and "198" not in k and "100" not in k
    assert proxy.Limits(5, 1, clock=clock).scramble("198.51.100.7") != k, "per-process key"
    clock.t += 59
    lim.sweep_if_due()
    assert len(lim.hits) == 1
    clock.t += 11  # 70 s after the visit: the next sweep must have removed it
    lim.sweep_if_due()
    assert lim.hits == {}


def test_visitor_table_is_capped():
    clock = FakeClock()
    lim = proxy.Limits(per_minute=5, concurrent=1, clock=clock, max_visitors=3)
    assert [lim.check(f"198.51.100.{i}") for i in range(4)] == ["ok", "ok", "ok", "busy"]
    assert lim.check("198.51.100.0") == "ok", "known visitors still served"
    clock.t += 61
    assert lim.check("198.51.100.9") == "ok", "space comes back after the sweep"


def test_proxy_writes_nothing_per_request(front, capfd):
    port, _ = front
    capfd.readouterr()
    _req(port, "GET", "/")
    _req(port, "GET", "/nope")
    _req(port, "POST", "/v1/audio/speech", body=b"{}", headers={"X-Forwarded-For": "198.51.100.77"})
    _req(port, "GET", "/health")
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.putrequest("POST", "/v1/audio/transcriptions")
    c.putheader("Content-Length", "abc")
    c.endheaders()
    c.getresponse().read()
    c.close()
    out, err = capfd.readouterr()
    assert out == "" and err == ""
