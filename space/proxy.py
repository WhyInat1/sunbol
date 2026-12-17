#!/usr/bin/env python3
"""Front door for the Sunbol demo Space (standard library only).

The Sunbol server (`sunbol serve`) listens on loopback with its own key.
This proxy is the only thing the internet reaches. It:
  - serves the static demo page from ./static,
  - forwards /health, /v1/models, /v1/audio/transcriptions and /v1/audio/speech
    to the Sunbol server, adding the key so the browser never sees it,
  - caps uploads at 25 MB, limits each visitor to a few requests a minute and
    runs at most a couple of jobs at once (the free machine has 2 CPUs),
  - passes on only four Sunbol response headers (X-Sunbol-Synthetic and friends),
  - sets a strict Content-Security-Policy,
  - never stores or logs audio, text or results, and writes nothing per request.

Visitors are told apart by the address Hugging Face's proxy reports (the entry
--trusted-proxies places from the right of X-Forwarded-For), never by a value
the visitor can set. Only a scrambled form of it is kept (HMAC-SHA256 with a
random per-process key, never written anywhere), and only for about a minute:
entries older than 60 s are swept out at least every 10 s.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import http.client
import ipaddress
import json
import mimetypes
import os
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

STATIC = Path(__file__).resolve().parent / "static"
MAX_BODY = 25 * 1024 * 1024
FORWARD = {
    ("GET", "/health"),
    ("GET", "/v1/models"),
    ("POST", "/v1/audio/transcriptions"),
    ("POST", "/v1/audio/speech"),
}
# The only backend response headers passed on to the browser (besides Content-Type).
FORWARD_RESPONSE_HEADERS = ("X-Sunbol-Synthetic", "X-Sunbol-Language", "X-Sunbol-Voice", "X-Sunbol-Warnings")
CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "media-src 'self' blob:; connect-src 'self'; object-src 'none'; base-uri 'none'; "
    "form-action 'none'; frame-ancestors 'self' https://huggingface.co https://*.hf.space"
)
SECURITY_HEADERS = {
    "Content-Security-Policy": CSP,
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "microphone=(self), camera=(), geolocation=()",
    "Cross-Origin-Opener-Policy": "same-origin",
}
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("application/json", ".json")


class Limits:
    """Per-visitor request budget plus a cap on jobs running at once.

    Visitors are stored only as a 16-character HMAC of their address. Entries
    whose last request is older than WINDOW seconds are removed at least every
    SWEEP_EVERY seconds, so an address is held for about a minute at most.
    """

    WINDOW = 60.0
    SWEEP_EVERY = 10.0
    MAX_VISITORS = 50_000

    def __init__(self, per_minute: int, concurrent: int, *, clock=time.monotonic, max_visitors: int | None = None):
        self.per_minute = per_minute
        self.jobs = threading.BoundedSemaphore(concurrent)
        self.lock = threading.Lock()
        self.clock = clock
        self.max_visitors = max_visitors or self.MAX_VISITORS
        self.hits: dict[str, list[float]] = {}
        self._secret = secrets.token_bytes(32)  # made at start, never written anywhere
        self._last_sweep = clock()

    def scramble(self, addr: str) -> str:
        return hmac.new(self._secret, addr.encode("utf-8"), hashlib.sha256).hexdigest()[:16]

    def _sweep(self, now: float) -> None:
        stale = [k for k, v in self.hits.items() if not v or now - v[-1] >= self.WINDOW]
        for k in stale:
            del self.hits[k]
        self._last_sweep = now

    def sweep_if_due(self) -> None:
        with self.lock:
            now = self.clock()
            if now - self._last_sweep >= self.SWEEP_EVERY:
                self._sweep(now)

    def check(self, addr: str) -> str:
        """'ok', 'limited' (too many tries this minute) or 'busy' (visitor table full)."""
        key = self.scramble(addr)
        with self.lock:
            now = self.clock()
            if now - self._last_sweep >= self.SWEEP_EVERY:
                self._sweep(now)
            if key not in self.hits and len(self.hits) >= self.max_visitors:
                self._sweep(now)
                if len(self.hits) >= self.max_visitors:
                    return "busy"
            recent = [t for t in self.hits.get(key, []) if now - t < self.WINDOW]
            if len(recent) >= self.per_minute:
                self.hits[key] = recent
                return "limited"
            recent.append(now)
            self.hits[key] = recent
            return "ok"

    def allow(self, addr: str) -> bool:
        return self.check(addr) == "ok"

    def start_sweeper(self) -> threading.Thread:
        def run():
            while True:
                time.sleep(self.SWEEP_EVERY / 2)
                self.sweep_if_due()

        t = threading.Thread(target=run, name="visitor-sweeper", daemon=True)
        t.start()
        return t


def visitor_address(xff: str | None, peer: str, trusted_proxies: int) -> str:
    """The visitor's address as the trusted front proxy reported it.

    With N trusted proxies, the entry N places from the right of X-Forwarded-For
    is the one the outermost trusted proxy saw; anything to its left was sent by
    the visitor and is ignored. Too few entries, or a value that is not an IP
    address, falls back to the socket peer. IPv6 addresses are grouped by /64.
    """
    addr = peer
    if trusted_proxies > 0 and xff:
        parts = [p.strip() for p in xff.split(",")]
        if len(parts) >= trusted_proxies:
            addr = parts[-trusted_proxies]
    try:
        ip = ipaddress.ip_address(addr)
    except ValueError:
        try:
            ip = ipaddress.ip_address(peer)
        except ValueError:
            return peer[:64]
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped:
            return str(ip.ipv4_mapped)
        return str(ipaddress.ip_network(f"{ip}/64", strict=False))
    return str(ip)


def find_key(home: str | None) -> str | None:
    """The key `sunbol serve` uses: SUNBOL_API_KEY, else a key file it wrote under SUNBOL_HOME."""
    k = os.environ.get("SUNBOL_API_KEY")
    if k:
        return k.strip()
    if not home or not os.path.isdir(home):
        return None
    for root, _dirs, files in os.walk(home):
        if root.count(os.sep) - home.count(os.sep) > 3:
            continue
        for name in files:
            if "key" in name.lower():
                p = os.path.join(root, name)
                try:
                    if 8 < os.path.getsize(p) < 512:
                        return Path(p).read_text(encoding="utf-8").strip()
                except OSError:
                    continue
    return None


def make_handler(backend: str, limits: Limits, home: str | None, trusted_proxies: int = 1):
    target = urlsplit(backend)
    key_box = {"key": find_key(home)}

    class Handler(BaseHTTPRequestHandler):
        server_version = "sunbol-space"
        sys_version = ""
        protocol_version = "HTTP/1.1"
        timeout = 60  # seconds per socket read: a slow or endless body is cut off

        def log_message(self, fmt, *args):  # no request logging: paths only, never bodies
            pass

        # -- replies --
        def _send(self, status: int, body: bytes, ctype: str, extra: dict | None = None):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in SECURITY_HEADERS.items():
                self.send_header(k, v)
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _error(self, status: int, code: str, message: str, hint: str | None = None, param: str | None = None):
            body = {"error": {"code": code, "message": message, "hint": hint, "param": param, "type": "demo"}}
            self._send(status, json.dumps(body).encode(), "application/json")

        def _visitor(self) -> str:
            return visitor_address(self.headers.get("X-Forwarded-For"), self.client_address[0], trusted_proxies)

        # -- routes --
        def do_GET(self):
            self._route("GET")

        def do_HEAD(self):
            self._route("GET")

        def do_POST(self):
            self._route("POST")

        def _route(self, method: str):
            path = urlsplit(self.path).path
            if (method, path) in FORWARD:
                return self._forward(method, path)
            if method == "GET" and not path.startswith("/v1/"):
                return self._static(path)
            self._error(404, "NOT_FOUND", "There is nothing at this address.")

        def _static(self, path: str):
            rel = "index.html" if path in ("", "/") else path.lstrip("/")
            p = (STATIC / rel).resolve()
            if STATIC not in p.parents or not p.is_file():
                return self._error(404, "NOT_FOUND", "There is nothing at this address.")
            ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/json", "image/svg+xml"):
                ctype += "; charset=utf-8"
            self._send(200, p.read_bytes(), ctype)

        def _forward(self, method: str, path: str):
            body = b""
            if method == "POST":
                if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
                    return self._error(411, "INVALID_ARGUMENT", "Send the upload with a Content-Length.")
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    return self._error(400, "INVALID_ARGUMENT", "Bad Content-Length.")
                if length < 0:
                    self.close_connection = True
                    return self._error(400, "INVALID_ARGUMENT", "Bad Content-Length.")
                if length > MAX_BODY:
                    self.close_connection = True
                    return self._error(
                        413, "TOO_LARGE", "This upload is over 25 MB, the demo's limit.",
                        "Trim the audio, or run Sunbol on your own computer for long files.", "file",
                    )
                verdict = limits.check(self._visitor())
                if verdict != "ok":
                    self.rfile.read(length)
                    if verdict == "busy":
                        return self._error(503, "BUSY", "The demo is busy.", "Try again in a minute.")
                    return self._error(
                        429, "RATE_LIMITED", "Too many tries in a minute on this shared demo.",
                        "Wait a minute and try again.",
                    )
                body = self.rfile.read(length)
            if method == "POST" and not limits.jobs.acquire(timeout=120):
                return self._error(503, "BUSY", "The demo is busy with other people's audio.", "Try again in a minute.")
            try:
                self._relay(method, path, body, retry_key=True)
            finally:
                if method == "POST":
                    limits.jobs.release()

        def _relay(self, method: str, path: str, body: bytes, retry_key: bool):
            headers = {"Accept": self.headers.get("Accept", "application/json")}
            if self.headers.get("Content-Type"):
                headers["Content-Type"] = self.headers["Content-Type"]
            if key_box["key"]:
                headers["Authorization"] = f"Bearer {key_box['key']}"
            conn = http.client.HTTPConnection(target.hostname, target.port or 80, timeout=30 * 60)
            try:
                conn.request(method, path, body=body or None, headers=headers)
                resp = conn.getresponse()
                data = resp.read()
            except OSError:
                if path == "/health":
                    # Sunbol is still starting: tell the page to wait, not to fail.
                    return self._send(503, b'{"status":"starting"}', "application/json")
                return self._error(502, "SERVER", "The speech server isn't answering yet.", "Wait a moment and try again.")
            finally:
                conn.close()
            if resp.status == 401 and retry_key:
                key_box["key"] = find_key(home)
                return self._relay(method, path, body, retry_key=False)
            ctype = resp.getheader("Content-Type", "application/octet-stream")
            extra = {}
            for name in FORWARD_RESPONSE_HEADERS:
                v = resp.getheader(name)
                if v is not None and "\r" not in v and "\n" not in v:
                    extra[name] = v[:512]
            self._send(resp.status, data, ctype, extra)

    return Handler


class QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):  # no tracebacks or addresses in the logs
        pass


def main(argv=None):
    ap = argparse.ArgumentParser(description="Sunbol demo front door")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--backend", default="http://127.0.0.1:8000")
    ap.add_argument("--per-minute", type=int, default=20, help="requests per visitor per minute")
    ap.add_argument("--jobs", type=int, default=2, help="speech jobs at once")
    ap.add_argument(
        "--trusted-proxies", type=int, default=1,
        help="proxies in front of this one that append to X-Forwarded-For (Hugging Face: 1; 0 = use the socket address)",
    )
    args = ap.parse_args(argv)
    if args.trusted_proxies < 0:
        ap.error("--trusted-proxies must be 0 or more")
    limits = Limits(args.per_minute, args.jobs)
    limits.start_sweeper()
    handler = make_handler(args.backend, limits, os.environ.get("SUNBOL_HOME"), args.trusted_proxies)
    httpd = QuietServer((args.host, args.port), handler)
    print(f"sunbol space: serving on {args.host}:{args.port}, forwarding to {args.backend}", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
