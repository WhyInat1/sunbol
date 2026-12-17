"""F30: thirty named fault cases. Each must end in a named error code or a named warning, never a crash,
an empty success or a silent wrong answer. Audio cases run with fake engines and, when the models are
downloaded, again with the real ones."""
import hashlib
import json
import struct

import numpy as np
import pytest

import sunbol
from sunbol import models
from sunbol.errors import SunbolError

from conftest import (MODEL_HOME, FakeIndic, FakeLight, FakeStudio, FakeVad, FakeWhisper, model_dir_if_present,
                      speechlike, wav_bytes)

W = "auto"
REAL = all(model_dir_if_present(m) for m in ("silero-vad", "indicconformer-600m", "whisper-tiny",
                                             "whisper-large-v3-turbo"))


def fake_tr(**kw):
    kw.setdefault("vad", FakeVad())
    kw.setdefault("indic", FakeIndic())
    kw.setdefault("english", FakeWhisper())
    kw.setdefault("lid", FakeWhisper(p_en=0.0))
    return sunbol.Transcriber(**kw)


_REAL_TR = {}


def real_tr(monkeypatch):
    monkeypatch.setenv("SUNBOL_HOME", MODEL_HOME)
    monkeypatch.setenv("SUNBOL_OFFLINE", "1")
    monkeypatch.setenv("SUNBOL_ALLOW_DEV_MIRRORS", "1")
    if "t" not in _REAL_TR:
        _REAL_TR["t"] = sunbol.Transcriber()
    return _REAL_TR["t"]


@pytest.fixture(params=["fake", pytest.param("real", marks=pytest.mark.skipif(not REAL, reason="models not downloaded"))])
def tr(request, monkeypatch):
    return fake_tr() if request.param == "fake" else real_tr(monkeypatch)


def float_wav_with_nan():
    x = speechlike(1.0)
    x[100] = np.nan
    data = x.astype("<f4").tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, 16000, 64000, 4, 32)
    body = b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


def wav_header_only(rate=16000, tag=1):
    fmt = struct.pack("<HHIIHH", tag, 1, rate, rate * 2, 2, 16)
    body = b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", 200) + b"\x00" * 200
    return b"RIFF" + struct.pack("<I", len(body)) + body


ERROR_CASES = [
    ("F01 empty upload", lambda: b"", {}, "AUDIO_DECODE"),
    ("F02 garbage bytes", lambda: b"\x13\x37not audio" * 50, {}, "AUDIO_DECODE"),
    ("F03 truncated WAV", lambda: b"RIFF\x00\x00\x00\x00WAVEfmt ", {}, "AUDIO_DECODE"),
    ("F04 zero sample rate", lambda: wav_header_only(rate=0), {}, "AUDIO_DECODE"),
    ("F05 unsupported WAV encoding", lambda: wav_header_only(tag=85), {}, "AUDIO_DECODE"),
    ("F06 missing file", lambda: "/no/such/file.wav", {}, "INVALID_ARGUMENT"),
    ("F07 folder instead of file", lambda: "/tmp", {}, "INVALID_ARGUMENT"),
    ("F08 a link instead of a file", lambda: "https://example.com/a.wav", {}, "INVALID_ARGUMENT"),
    ("F09 NaN samples in an array", lambda: np.array([0.1, np.nan] * 8000, np.float32), {}, "AUDIO_DECODE"),
    ("F10 3-D array", lambda: np.zeros((2, 2, 2), np.float32), {}, "INVALID_ARGUMENT"),
    ("F11 unknown language", lambda: speechlike(1.0), {"language": "xx"}, "INVALID_ARGUMENT"),
    ("F12 unknown script", lambda: speechlike(1.0), {"script": "latin"}, "INVALID_ARGUMENT"),
    ("F13 speed auto (withdrawn)", lambda: speechlike(1.0), {"speed": W}, "INVALID_ARGUMENT"),
    ("F14 speed out of range", lambda: speechlike(1.0), {"speed": 12}, "INVALID_ARGUMENT"),
    ("F15 unknown speed kind", lambda: speechlike(1.0), {"speed": 2, "speed_kind": "warp"}, "INVALID_ARGUMENT"),
]


@pytest.mark.parametrize("name,make,kw,code", ERROR_CASES, ids=[c[0][:3] for c in ERROR_CASES])
def test_error_cases(tr, name, make, kw, code, monkeypatch):
    import shutil

    monkeypatch.setattr(shutil, "which", lambda n: None)  # keep decode failures deterministic
    with pytest.raises(SunbolError) as ei:
        tr.transcribe(make(), **kw)
    assert ei.value.code == code, name
    assert ei.value.message


def test_f16_too_long(monkeypatch):
    t = fake_tr(max_seconds=0.5)
    with pytest.raises(SunbolError) as ei:
        t.transcribe(speechlike(1.0))
    assert ei.value.code == "TOO_LONG"


WARNING_CASES = [
    ("F17 digital silence", lambda: np.zeros(16000 * 2, np.float32), "silence"),
    ("F18 shorter than 20 ms", lambda: np.ones(200, np.float32) * 0.2, "too_short"),
    ("F19 background noise only", lambda: (np.random.default_rng(1).standard_normal(16000 * 3) * 0.003).astype(np.float32),
     "no_speech"),
    ("F20 damaged samples in a float WAV", float_wav_with_nan, "corrupt_samples"),
]


@pytest.mark.parametrize("name,make,code", WARNING_CASES, ids=[c[0][:3] for c in WARNING_CASES])
def test_warning_cases(tr, name, make, code):
    r = tr.transcribe(make(), language="hi")
    assert any(w["code"] == code for w in r.warnings), (name, r.warnings)
    if code != "corrupt_samples":
        assert r.text == ""


def test_f21_indian_model_gated(isolated_home):
    with pytest.raises(SunbolError) as ei:
        sunbol.Transcriber(vad=FakeVad(), english=FakeWhisper(), lid=FakeWhisper()).transcribe(speechlike(1.0), language="hi")
    assert ei.value.code == "MODEL_UNAVAILABLE" and ei.value.hint


def test_f22_offline_missing_model(isolated_home, monkeypatch):
    monkeypatch.setenv("SUNBOL_OFFLINE", "1")
    with pytest.raises(SunbolError) as ei:
        models.ensure("kokoro-82m")
    assert ei.value.code == "OFFLINE"


def test_f23_corrupt_model_download(isolated_home, monkeypatch, tmp_path):
    from pathlib import Path

    good = b"weights"
    data = {"schema": 1, "models": {"toy": {"version": "1", "licence": "MIT", "dev_mirror": False, "files": [
        {"name": "w.bin", "url": "https://example.invalid/w.bin", "size": len(good), "sha256": hashlib.sha256(good).hexdigest()}]}}}
    p = tmp_path / "m.json"
    p.write_text(json.dumps(data))
    monkeypatch.setattr(models, "_MANIFEST", models.load_manifest(p))
    monkeypatch.setattr(models, "_download", lambda url, target, size, progress: Path(target).write_bytes(b"badbad!"))
    with pytest.raises(SunbolError) as ei:
        models.ensure("toy")
    assert ei.value.code == "CORRUPT_MODEL"


def test_f24_decoder_loop():
    t = fake_tr(indic=FakeIndic(texts={"hi": " ".join(["ठीक"] * 20)}))
    r = t.transcribe(speechlike(4.0), language="hi")
    assert any(w["code"] == "repetition_trimmed" for w in r.warnings)


def test_f25_impossible_word_count():
    t = fake_tr(indic=FakeIndic(texts={"hi": " ".join(f"क{i}" for i in range(300))}))
    r = t.transcribe(speechlike(1.0), language="hi", script="native")
    assert any(w["code"] == "max_length" for w in r.warnings)


def sp():
    return sunbol.Speaker(light=FakeLight(), studio=FakeStudio())


@pytest.mark.parametrize("name,kw,code", [
    ("F26 empty text to speak", {"text": "  ", "language": "en"}, "INVALID_ARGUMENT"),
    ("F27 unknown voice", {"text": "hi", "language": "en", "voice": "robot"}, "INVALID_ARGUMENT"),
    ("F28 no light voice for Tamil", {"text": "வணக்கம்", "language": "ta", "voice": "light"}, "INVALID_ARGUMENT"),
])
def test_tts_errors(name, kw, code):
    text = kw.pop("text")
    with pytest.raises(SunbolError) as ei:
        sp().synthesize(text, **kw)
    assert ei.value.code == code


def test_f29_number_words_unavailable():
    r = sp().synthesize("₹500", language="pa")
    assert any(w["code"] == "number_words_unavailable" for w in r.warnings)


def test_f30_voice_produced_nothing():
    class Dead(FakeLight):
        def synthesize(self, text, language, voice=None):
            return np.zeros(1, np.float32), {}

    with pytest.raises(SunbolError) as ei:
        sunbol.Speaker(light=Dead()).synthesize("Hello", language="en")
    assert ei.value.code == "ENGINE_ERROR"


def test_every_case_is_named():
    names = [c[0] for c in ERROR_CASES] + [c[0] for c in WARNING_CASES]
    nums = {n.split()[0] for n in names} | {"F16", "F21", "F22", "F23", "F24", "F25", "F26", "F27", "F28", "F29", "F30"}
    assert nums == {f"F{i:02d}" for i in range(1, 31)}
