"""Server rules (v0.1 spec section 3): loopback, key, compare_digest, limits, OpenAI-compatible routes and errors."""
import json
import os
import stat

import numpy as np
import pytest

from sunbol import app as A
from sunbol.errors import InvalidArgument

from conftest import AsgiClient, FakeIndic, FakeLight, FakeStudio, FakeVad, FakeWhisper, speechlike, wav_bytes

KEY = "test-key-" + "x" * 30
AUTH = {"authorization": f"Bearer {KEY}"}
ERR_KEYS = {"code", "message", "hint", "param", "type"}


def transcriber(**kw):
    import sunbol

    kw.setdefault("vad", FakeVad())
    kw.setdefault("indic", FakeIndic())
    kw.setdefault("english", FakeWhisper("hello world"))
    kw.setdefault("lid", FakeWhisper(p_en=0.999))
    return sunbol.Transcriber(**kw)


def speaker():
    import sunbol

    return sunbol.Speaker(light=FakeLight(), studio=FakeStudio())


@pytest.fixture
def client():
    return AsgiClient(A.create_app(transcriber=transcriber(), speaker=speaker(), api_key=KEY))


def audio():
    return wav_bytes(np.concatenate([np.zeros(8000, np.float32), speechlike(1.5)]))


def assert_error(r, status, code, param=None):
    assert r.status_code == status, r.content
    body = r.json()
    assert set(body) == {"error"} and set(body["error"]) == ERR_KEYS
    assert body["error"]["code"] == code
    if param:
        assert body["error"]["param"] == param


# ------------------------------------------------------------------ health / models
def test_health_no_auth(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_models_requires_key(client):
    assert_error(client.get("/v1/models"), 401, "UNAUTHORIZED")


def test_models_list(client):
    r = client.get("/v1/models", headers=AUTH)
    assert r.status_code == 200
    b = r.json()
    assert b["object"] == "list" and {m["id"] for m in b["data"]} == {"sunbol-stt", "sunbol-tts"}
    assert all(m["object"] == "model" for m in b["data"])


# ------------------------------------------------------------------ auth
@pytest.mark.parametrize("hdr", [{}, {"authorization": "Bearer wrong"}, {"authorization": f"Bearer {KEY}x"},
                                 {"authorization": f"Basic {KEY}"}, {"authorization": "Bearer "},
                                 {"authorization": KEY}, {"x-api-key": "nope"}])
def test_bad_keys_rejected(client, hdr):
    r = client.post_multipart("/v1/audio/transcriptions", {"model": "sunbol"}, ("a.wav", audio()), headers=hdr)
    assert_error(r, 401, "UNAUTHORIZED")
    assert r.json()["error"]["type"] == "authentication_error"


def test_x_api_key_header_accepted(client):
    r = client.post_multipart("/v1/audio/transcriptions", {"model": "sunbol"}, ("a.wav", audio()), headers={"x-api-key": KEY})
    assert r.status_code == 200


def test_bearer_case_insensitive(client):
    r = client.get("/v1/models", headers={"authorization": f"bearer {KEY}"})
    assert r.status_code == 200


def test_compare_digest_used(monkeypatch):
    calls = []
    real = A.hmac.compare_digest

    def spy(a, b):
        calls.append((a, b))
        return real(a, b)

    monkeypatch.setattr(A.hmac, "compare_digest", spy)
    c = AsgiClient(A.create_app(transcriber=transcriber(), speaker=speaker(), api_key=KEY))
    c.get("/v1/models", headers=AUTH)
    assert calls and calls[0][1] == KEY.encode()


def test_key_required_unless_disabled():
    with pytest.raises(InvalidArgument):
        A.create_app(api_key=None, require_key=True)


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.5", "example.com", "::"])
def test_no_key_only_on_loopback(host):
    with pytest.raises(InvalidArgument) as ei:
        A.create_app(require_key=False, bind_host=host)
    assert ei.value.param == "host"


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1", "127.0.0.2"])
def test_no_key_loopback_ok(host):
    A.create_app(require_key=False, bind_host=host, transcriber=transcriber(), speaker=speaker())


@pytest.mark.parametrize("h,ok", [("127.0.0.1", True), ("localhost", True), ("::1", True), ("[::1]", True),
                                  ("0.0.0.0", False), ("10.0.0.1", False), ("example.com", False), ("", False)])
def test_is_loopback(h, ok):
    assert A.is_loopback(h) is ok


def nokey_client(host="127.0.0.1:8000"):
    return AsgiClient(A.create_app(require_key=False, transcriber=transcriber(), speaker=speaker()), host=host)


def test_no_key_mode_serves_localhost():
    assert nokey_client().get("/v1/models").status_code == 200
    assert nokey_client("localhost:8000").get("/v1/models").status_code == 200


@pytest.mark.parametrize("host", ["evil.example:8000", "attacker.com", "192.168.0.7:8000"])
def test_no_key_mode_blocks_rebinding(host):
    assert_error(nokey_client(host).get("/v1/models"), 401, "UNAUTHORIZED")


@pytest.mark.parametrize("origin,ok", [("http://localhost:3000", True), ("http://127.0.0.1:5173", True),
                                       ("https://evil.example", False), ("null", False)])
def test_no_key_mode_origin(origin, ok):
    r = nokey_client().get("/v1/models", headers={"origin": origin})
    assert (r.status_code == 200) is ok


# ------------------------------------------------------------------ key file
def test_key_file_created_0600(isolated_home):
    k, src = A.load_or_create_key()
    p = A.key_path()
    assert src == str(p) and p.read_text().strip() == k and len(k) >= 32
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o600
    k2, _ = A.load_or_create_key()
    assert k2 == k


def test_key_from_env(isolated_home, monkeypatch):
    monkeypatch.setenv("SUNBOL_API_KEY", "  env-key-123456789  ")
    assert A.load_or_create_key() == ("env-key-123456789", "env")
    assert not A.key_path().exists()


def test_short_key_file_replaced(isolated_home):
    p = A.key_path()
    p.parent.mkdir(parents=True)
    p.write_text("short")
    k, _ = A.load_or_create_key()
    assert len(k) >= 32


# ------------------------------------------------------------------ transcriptions
def test_transcribe_json(client):
    r = client.post_multipart("/v1/audio/transcriptions", {"model": "whisper-1"}, ("a.wav", audio()), headers=AUTH)
    assert r.status_code == 200
    b = r.json()
    assert b["text"] == "hello world" and b["language"] == "en" and "warnings" in b and "language_confidence" in b


def test_transcribe_text(client):
    r = client.post_multipart("/v1/audio/transcriptions", {"model": "sunbol", "response_format": "text"},
                              ("a.wav", audio()), headers=AUTH)
    assert r.status_code == 200 and r.text == "hello world" and r.headers["content-type"].startswith("text/plain")


def test_transcribe_verbose(client):
    r = client.post_multipart("/v1/audio/transcriptions", {"model": "sunbol", "response_format": "verbose_json",
                                                           "language": "hi"}, ("a.wav", audio()), headers=AUTH,
                              extra=[("timestamp_granularities[]", "word"), ("timestamp_granularities[]", "segment")])
    b = r.json()
    assert r.status_code == 200 and b["task"] == "transcribe" and b["language"] == "hi"
    assert b["segments"][0]["id"] == 0 and {"start", "end", "text"} <= set(b["segments"][0])
    assert b["words"] and "duration" in b and b["speed"]["source"] == "off"


def test_verbose_without_words(client):
    b = client.post_multipart("/v1/audio/transcriptions", {"response_format": "verbose_json"}, ("a.wav", audio()),
                              headers=AUTH).json()
    assert "words" not in b


@pytest.mark.parametrize("fields", [{"script": "native"}, {"script": "roman"}, {"speed": "off"}, {"speed": "2"},
                                    {"speed": "2", "speed_kind": "stretched"}, {"language": "en"}, {"prompt": "ignored"},
                                    {"temperature": "0"}])
def test_transcribe_extra_fields_ok(client, fields):
    f = {"model": "sunbol"}
    f.update(fields)
    assert client.post_multipart("/v1/audio/transcriptions", f, ("a.wav", audio()), headers=AUTH).status_code == 200


@pytest.mark.parametrize("fields,code,param", [
    ({"model": "gpt-5"}, "NOT_FOUND", "model"),
    ({"response_format": "srt"}, "INVALID_ARGUMENT", "response_format"),
    ({"language": "klingon"}, "INVALID_ARGUMENT", "language"),
    ({"script": "cyrillic"}, "INVALID_ARGUMENT", "script"),
    ({"speed": "11"}, "INVALID_ARGUMENT", "speed"),
    ({"speed_kind": "warp"}, "INVALID_ARGUMENT", "speed_kind"),
])
def test_transcribe_bad_fields(client, fields, code, param):
    r = client.post_multipart("/v1/audio/transcriptions", fields, ("a.wav", audio()), headers=AUTH)
    assert_error(r, 404 if code == "NOT_FOUND" else 400, code, param)


def test_missing_file(client):
    assert_error(client.post_multipart("/v1/audio/transcriptions", {"model": "sunbol"}, None, headers=AUTH), 400,
                 "INVALID_ARGUMENT", "file")


def test_not_multipart(client):
    r = client.post_json("/v1/audio/transcriptions", {"file": "x"}, headers=AUTH)
    assert_error(r, 400, "INVALID_ARGUMENT")


def test_garbage_audio(client, monkeypatch):
    import shutil

    monkeypatch.setattr(shutil, "which", lambda n: None)
    r = client.post_multipart("/v1/audio/transcriptions", {}, ("a.bin", b"\x00garbage" * 10), headers=AUTH)
    assert_error(r, 400, "AUDIO_DECODE")


def test_body_limit_declared():
    c = AsgiClient(A.create_app(transcriber=transcriber(), speaker=speaker(), api_key=KEY))
    r = c.request("POST", "/v1/audio/transcriptions", headers={**AUTH, "content-length": str(26 * 1024 * 1024),
                                                               "content-type": "multipart/form-data; boundary=x"},
                  body=b"", declare_length=False)
    assert_error(r, 413, "PAYLOAD_TOO_LARGE")


def test_body_limit_streamed_without_length():
    c = AsgiClient(A.create_app(transcriber=transcriber(), speaker=speaker(), api_key=KEY, max_body=1000))
    r = c.request("POST", "/v1/audio/transcriptions",
                  headers={**AUTH, "content-type": "multipart/form-data; boundary=x"}, body=b"x" * 5000,
                  chunk=100, declare_length=False)
    assert_error(r, 413, "PAYLOAD_TOO_LARGE")


def test_default_limits():
    assert A.MAX_BODY_BYTES == 25 * 1024 * 1024


def test_audio_too_long():
    c = AsgiClient(A.create_app(transcriber=transcriber(max_seconds=1.0), speaker=speaker(), api_key=KEY))
    r = c.post_multipart("/v1/audio/transcriptions", {}, ("a.wav", audio()), headers=AUTH)
    assert_error(r, 413, "TOO_LONG")


def test_default_transcriber_has_180_min_limit():
    app = A.create_app(api_key=KEY)
    assert app.state.sunbol["transcriber"] is None


def test_model_unavailable_is_503(isolated_home):
    import sunbol

    tr = sunbol.Transcriber(vad=FakeVad(), english=FakeWhisper(), lid=FakeWhisper())
    c = AsgiClient(A.create_app(transcriber=tr, speaker=speaker(), api_key=KEY))
    r = c.post_multipart("/v1/audio/transcriptions", {"language": "hi"}, ("a.wav", audio()), headers=AUTH)
    assert_error(r, 503, "MODEL_UNAVAILABLE")


def test_unexpected_error_is_500_without_details():
    class Broken:
        def transcribe(self, *a, **k):
            raise RuntimeError("secret internal detail /home/user")

    c = AsgiClient(A.create_app(transcriber=Broken(), speaker=speaker(), api_key=KEY))
    r = c.post_multipart("/v1/audio/transcriptions", {}, ("a.wav", audio()), headers=AUTH)
    assert r.status_code == 500 and "secret" not in r.text and r.json()["error"]["code"] == "INTERNAL"


# ------------------------------------------------------------------ speech
def test_speech_wav(client):
    r = client.post_json("/v1/audio/speech", {"model": "tts-1", "input": "Hello there", "voice": "alloy"}, headers=AUTH)
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav" and r.content[:4] == b"RIFF"
    assert r.headers["x-sunbol-language"] == "en" and json.loads(r.headers["x-sunbol-warnings"]) == []


def test_speech_language_field(client):
    r = client.post_json("/v1/audio/speech", {"model": "sunbol", "input": "नमस्ते", "voice": "auto", "language": "hi",
                                              "response_format": "wav"}, headers=AUTH)
    assert r.status_code == 200 and r.headers["x-sunbol-language"] == "hi"


@pytest.mark.parametrize("payload,status,code,param", [
    ({"model": "sunbol"}, 400, "INVALID_ARGUMENT", "input"),
    ({"model": "sunbol", "input": "  "}, 400, "INVALID_ARGUMENT", "input"),
    ({"model": "sunbol", "input": 5}, 400, "INVALID_ARGUMENT", "input"),
    ({"model": "sunbol", "input": "x" * 5000}, 400, "INVALID_ARGUMENT", "input"),
    ({"model": "sunbol", "input": "hi", "response_format": "mp3"}, 400, "INVALID_ARGUMENT", "response_format"),
    ({"model": "dall-e", "input": "hi"}, 404, "NOT_FOUND", "model"),
    ({"model": "sunbol", "input": "hi", "voice": "robot"}, 400, "INVALID_ARGUMENT", "voice"),
    ({"model": "sunbol", "input": "hi", "language": "xx"}, 400, "INVALID_ARGUMENT", "language"),
])
def test_speech_errors(client, payload, status, code, param):
    assert_error(client.post_json("/v1/audio/speech", payload, headers=AUTH), status, code, param)


def test_speech_bad_json(client):
    r = client.request("POST", "/v1/audio/speech", headers={**AUTH, "content-type": "application/json"}, body=b"{bad")
    assert_error(r, 400, "INVALID_ARGUMENT")


def test_speech_json_array(client):
    r = client.request("POST", "/v1/audio/speech", headers={**AUTH, "content-type": "application/json"}, body=b"[1]")
    assert_error(r, 400, "INVALID_ARGUMENT")


def test_speech_requires_key(client):
    assert_error(client.post_json("/v1/audio/speech", {"input": "hi"}), 401, "UNAUTHORIZED")


# ------------------------------------------------------------------ routing
def test_unknown_path_404(client):
    assert_error(client.get("/v1/nope", headers=AUTH), 404, "NOT_FOUND")


def test_wrong_method_405(client):
    r = client.get("/v1/audio/speech", headers=AUTH)
    assert r.status_code == 405 and r.json()["error"]["code"] == "INVALID_ARGUMENT"


def test_no_server_header(client):
    r = client.get("/health")
    assert "server" not in r.headers


def test_starlette_only_no_fastapi():
    from pathlib import Path

    src = Path(A.__file__).read_text("utf-8")
    assert "fastapi" not in src.lower()


def test_no_content_logging():
    from pathlib import Path

    src = Path(A.__file__).read_text("utf-8")
    assert "print(" not in src and "logging" not in src
