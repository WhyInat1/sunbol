"""Shared fixtures: fake engines (no models), synthetic audio, a tiny ASGI client, model lookups."""

from __future__ import annotations

import asyncio
import io
import json
import math
import os
import shutil
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import sunbol  # noqa: E402
from sunbol.audio import write_wav_bytes  # noqa: E402
from sunbol.stt.indicconformer import CtcWord  # noqa: E402

SR = 16000

# Real-model support: tests that need models look in SUNBOL_TEST_HOME (or SUNBOL_HOME).
MODEL_HOME = os.environ.get("SUNBOL_TEST_HOME") or os.environ.get("SUNBOL_HOME")


def tone(seconds: float, freq: float = 220.0, amp: float = 0.3, sr: int = SR) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def speechlike(seconds: float, sr: int = SR, seed: int = 0) -> np.ndarray:
    """Amplitude-modulated harmonic signal (4 Hz syllable rate) - enough for the energy VAD."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    f0 = 140 + 20 * np.sin(2 * np.pi * 0.5 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    sig = sum(np.sin(k * phase) / k for k in range(1, 6))
    env = 0.5 * (1 + np.sin(2 * np.pi * 4 * t)) ** 2
    return (0.2 * sig * env + 0.002 * rng.standard_normal(len(t))).astype(np.float32)


def wav_bytes(x: np.ndarray, sr: int = SR) -> bytes:
    return write_wav_bytes(x, sr)


# --------------------------------------------------------------------------- fake engines


class FakeVad:
    """Marks windows as speech where |x| energy is above a threshold."""

    name = "fake"

    def __init__(self, thr: float = 0.01):
        self.thr = thr

    def probabilities(self, audio):
        n = int(math.ceil(len(audio) / 512)) if len(audio) else 0
        x = np.pad(np.asarray(audio, np.float32), (0, n * 512 - len(audio)))
        e = np.sqrt(np.mean(x.reshape(n, 512) ** 2, axis=1)) if n else np.zeros(0)
        return (e > self.thr).astype(np.float32) * 0.98


class FakeIndic:
    """Pretends to be IndicConformer. ``scores`` drives language detection; text is canned per language."""

    name = "indicconformer"
    max_chunk_s = 25.0
    frame_s = 0.04
    languages = sunbol.languages.INDIAN

    def __init__(self, texts: Optional[Dict[str, str]] = None, scores: Optional[Dict[str, float]] = None,
                 conf: float = 0.9):
        self.texts = texts or {"hi": "नमस्ते आप कैसे हैं", "kn": "ನಮಸ್ಕಾರ ಹೇಗಿದ್ದೀರಿ", "ta": "வணக்கம்", "mr": "नमस्कार"}
        self.scores = scores or {"hi": -0.05}
        self.conf = conf
        self.calls = {"logits": 0, "decode": 0}
        self.decoded_languages: List[str] = []

    def logits(self, audio):
        self.calls["logits"] += 1
        frames = max(1, int(len(audio) / SR / self.frame_s))
        return np.zeros((frames, 4), np.float32)

    def language_scores(self, logits):
        base = {l: -0.5 for l in self.languages}
        base.update(self.scores)
        return base, logits.shape[0]

    def decode(self, logits, language):
        self.calls["decode"] += 1
        self.decoded_languages.append(language)
        text = self.texts.get(language, "पाठ")
        words = []
        n = logits.shape[0]
        toks = text.split()
        for i, w in enumerate(toks):
            a = int(i * n / max(1, len(toks)))
            b = int((i + 1) * n / max(1, len(toks)))
            words.append(CtcWord(w, a, max(a + 1, b), self.conf))
        return text, words, self.conf


class _W:
    def __init__(self, text, start, end, p):
        self.text, self.start, self.end, self.confidence = text, start, end, p


class FakeWhisper:
    name = "whisper"
    max_chunk_s = 30.0

    def __init__(self, text: str = "hello there", p_en: float = 0.99, top: str = "en"):
        self.text = text
        self.p_en = p_en
        self.top = top
        self.calls = 0

    def detect(self, audio):
        rest = 1.0 - self.p_en
        probs = [("en", self.p_en), (self.top if self.top != "en" else "hi", rest)]
        return probs[0][0] if self.p_en >= rest else probs[1][0], max(self.p_en, rest), probs

    def transcribe_chunk(self, audio, language="en", timestamps=False, no_speech_max=None, min_word_prob=None,
                         min_avg_logprob=None):
        self.calls += 1
        self.guard = (no_speech_max, min_word_prob, min_avg_logprob)
        toks = self.text.split()
        dur = len(audio) / SR
        words = [_W(w, i * dur / len(toks), (i + 1) * dur / len(toks), 0.9) for i, w in enumerate(toks)]
        return self.text, words, 0.9, 0.01


class FakeLight:
    name = "kokoro"
    sample_rate = 24000

    def __init__(self):
        self.calls: List[Tuple[str, str, Optional[str]]] = []

    def synthesize(self, text, language, voice=None):
        self.calls.append((text, language, voice))
        n = max(2, int(0.05 * len(text) * self.sample_rate))
        return tone(n / self.sample_rate, 200, 0.2, self.sample_rate), {"unknown_symbols": 0, "truncated": False}


class FakeStudio(FakeLight):
    name = "parler"
    sample_rate = 44100


@pytest.fixture(autouse=True)
def _offline_empty_home(tmp_path_factory, monkeypatch):
    """Every test starts offline with an empty model cache, so nothing can download by accident.
    Real-model tests switch to the test model cache with use_model_home()."""
    monkeypatch.setenv("SUNBOL_HOME", str(tmp_path_factory.mktemp("sunbol-home")))
    monkeypatch.setenv("SUNBOL_OFFLINE", "1")
    monkeypatch.delenv("SUNBOL_ALLOW_DEV_MIRRORS", raising=False)
    monkeypatch.delenv("SUNBOL_API_KEY", raising=False)


@pytest.fixture
def fake_transcriber():
    def make(**kw):
        kw.setdefault("vad", FakeVad())
        kw.setdefault("indic", FakeIndic())
        kw.setdefault("english", FakeWhisper())
        kw.setdefault("lid", FakeWhisper(p_en=0.01))
        return sunbol.Transcriber(**kw)

    return make


@pytest.fixture
def fake_speaker():
    def make(**kw):
        kw.setdefault("light", FakeLight())
        kw.setdefault("studio", FakeStudio())
        return sunbol.Speaker(**kw)

    return make


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("SUNBOL_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("SUNBOL_ALLOW_DEV_MIRRORS", raising=False)
    monkeypatch.delenv("SUNBOL_OFFLINE", raising=False)
    monkeypatch.delenv("SUNBOL_API_KEY", raising=False)
    return tmp_path / "home"


@pytest.fixture
def no_network(monkeypatch):
    """Any socket connection attempt fails the test."""
    import socket

    attempts = []

    def guard(*a, **k):
        attempts.append(a)
        raise AssertionError("network connection attempted")

    monkeypatch.setattr(socket.socket, "connect", guard)
    monkeypatch.setattr(socket.socket, "connect_ex", guard)
    monkeypatch.setattr(socket, "create_connection", guard)
    return attempts


# --------------------------------------------------------------------------- ASGI client


class AsgiResponse:
    def __init__(self, status: int, headers: Dict[str, str], body: bytes):
        self.status_code = status
        self.headers = headers
        self.content = body

    def json(self):
        return json.loads(self.content.decode("utf-8"))

    @property
    def text(self):
        return self.content.decode("utf-8")


class AsgiClient:
    """Minimal in-process HTTP client for an ASGI app (no httpx needed)."""

    def __init__(self, app, host: str = "127.0.0.1:8000"):
        self.app = app
        self.host = host

    def request(self, method: str, path: str, *, headers: Optional[Dict[str, str]] = None, body: bytes = b"",
                chunk: int = 65536, declare_length: bool = True) -> AsgiResponse:
        hdrs = {"host": self.host}
        hdrs.update({k.lower(): v for k, v in (headers or {}).items()})
        if declare_length and "content-length" not in hdrs:
            hdrs["content-length"] = str(len(body))
        scope = {
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method,
            "scheme": "http", "path": path.split("?")[0], "raw_path": path.split("?")[0].encode(),
            "query_string": (path.split("?", 1)[1] if "?" in path else "").encode(), "root_path": "",
            "headers": [(k.encode("latin-1"), v.encode("latin-1")) for k, v in hdrs.items()],
            "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8000),
        }
        parts = [body[i:i + chunk] for i in range(0, len(body), chunk)] or [b""]
        msgs = [{"type": "http.request", "body": p, "more_body": i < len(parts) - 1} for i, p in enumerate(parts)]
        out = {"status": None, "headers": {}, "body": b""}

        async def receive():
            if msgs:
                return msgs.pop(0)
            await asyncio.sleep(0)
            return {"type": "http.disconnect"}

        async def send(m):
            if m["type"] == "http.response.start":
                out["status"] = m["status"]
                out["headers"] = {k.decode().lower(): v.decode() for k, v in m.get("headers", [])}
            elif m["type"] == "http.response.body":
                out["body"] += m.get("body", b"")

        asyncio.run(self.app(scope, receive, send))
        return AsgiResponse(out["status"], out["headers"], out["body"])

    def get(self, path, **kw):
        return self.request("GET", path, **kw)

    def post_json(self, path, obj, headers=None):
        h = {"content-type": "application/json"}
        h.update(headers or {})
        return self.request("POST", path, headers=h, body=json.dumps(obj).encode())

    def post_multipart(self, path, fields: Dict[str, str], file: Optional[Tuple[str, bytes]] = None,
                       headers=None, extra: Optional[List[Tuple[str, str]]] = None):
        boundary = "----sunboltestboundary"
        buf = io.BytesIO()
        items = list(fields.items()) + list(extra or [])
        for k, v in items:
            buf.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
        if file is not None:
            name, data = file
            buf.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{name}\"\r\n"
                      f"Content-Type: application/octet-stream\r\n\r\n".encode())
            buf.write(data)
            buf.write(b"\r\n")
        buf.write(f"--{boundary}--\r\n".encode())
        h = {"content-type": f"multipart/form-data; boundary={boundary}"}
        h.update(headers or {})
        return self.request("POST", path, headers=h, body=buf.getvalue())


# --------------------------------------------------------------------------- real models


def model_dir_if_present(model_id: str) -> Optional[Path]:
    """Path to a downloaded model in MODEL_HOME, or None."""
    if not MODEL_HOME:
        return None
    from sunbol import models

    old = os.environ.get("SUNBOL_HOME")
    os.environ["SUNBOL_HOME"] = MODEL_HOME
    try:
        if models.is_present(model_id):
            return models.model_dir(model_id)
        return None
    finally:
        if old is None:
            os.environ.pop("SUNBOL_HOME", None)
        else:
            os.environ["SUNBOL_HOME"] = old


def require_models(*ids: str):
    missing = [i for i in ids if model_dir_if_present(i) is None]
    return pytest.mark.skipif(bool(missing), reason=f"models not downloaded: {', '.join(missing)} "
                                                    f"(set SUNBOL_TEST_HOME to a cache with them)")


def data_clips(lang: str, n: int = 2) -> List[Path]:
    """Local evaluation clips if the eval stream has fetched any (never committed)."""
    roots = [os.environ.get("SUNBOL_TEST_DATA")]
    out: List[Path] = []
    for r in roots:
        if not r:
            continue
        for sub in ("fleurs", "kathbath"):
            d = Path(r) / sub / lang
            if d.is_dir():
                out += sorted(d.glob("*.wav"))[:n]
        if out:
            break
    return out[:n]


# --------------------------------------------------------------------------- scoring helpers (real-model tests)

DATA = os.environ.get("SUNBOL_TEST_DATA")


def fleurs_items(lang: str, n: int = 2):
    """[(path, reference_text)] from a local FLEURS copy (SUNBOL_TEST_DATA/fleurs/<lang>/meta.jsonl)."""
    if not DATA:
        return []
    meta = Path(DATA) / "fleurs" / lang / "meta.jsonl"
    if not meta.exists():
        return []
    out = []
    for line in meta.read_text("utf-8").splitlines():
        d = json.loads(line)
        p = Path(DATA) / d["path"]
        if p.exists():
            out.append((p, d["text"]))
        if len(out) >= n:
            break
    return out


def _norm_words(s: str):
    import unicodedata

    s = unicodedata.normalize("NFC", s.lower())
    s = "".join(" " if unicodedata.category(c).startswith("P") else c for c in s)
    return s.split()


def wer(ref: str, hyp: str) -> float:
    r, h = _norm_words(ref), _norm_words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(1, len(r))


def use_model_home(monkeypatch):
    """Point SUNBOL_HOME at the test model cache, offline, dev mirrors allowed (dev/test only)."""
    monkeypatch.setenv("SUNBOL_HOME", MODEL_HOME or "")
    monkeypatch.setenv("SUNBOL_OFFLINE", "1")
    monkeypatch.setenv("SUNBOL_ALLOW_DEV_MIRRORS", "1")
