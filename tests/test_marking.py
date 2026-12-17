"""L06: every generated WAV says it is AI-generated (RIFF LIST/INFO), the API flags it, the server sends a header."""
import io
import json
import os
import subprocess
import sys
import wave

import numpy as np
import pytest

import sunbol
from sunbol import __version__
from sunbol.audio import read_wav_bytes, read_wav_info, write_wav_bytes
from sunbol.tts import SYNTHETIC_COMMENT, synthetic_mark

from conftest import MODEL_HOME, ROOT, AsgiClient, FakeLight, FakeStudio, require_models, use_model_home

MARK = {"ISFT": f"Sunbol {__version__}", "ICMT": "AI-generated synthetic speech (Sunbol)"}


def sp():
    return sunbol.Speaker(light=FakeLight(), studio=FakeStudio())


# (a) speak() with a fake engine
@pytest.mark.parametrize("lang,voice", [("en", "light"), ("hi", "studio"), ("kn", "auto")])
def test_a_fake_engine_marked(lang, voice, monkeypatch):
    import sunbol.tts as T

    monkeypatch.setattr(T, "_DEFAULT", sp())
    data = sunbol.speak("text", language=lang, voice=voice)
    assert read_wav_info(data) == MARK


def test_mark_constants():
    assert synthetic_mark() == MARK and SYNTHETIC_COMMENT == MARK["ICMT"]


def test_speech_result_flag():
    r = sp().synthesize("Hello", language="en")
    assert r.synthetic is True and r.as_dict()["synthetic"] is True
    assert json.loads(json.dumps(r.as_dict()))["synthetic"] is True


# (b) real tiers
@require_models("kokoro-82m")
@pytest.mark.parametrize("lang", ["en", "hi"])
def test_b_light_tier_marked(lang, monkeypatch):
    use_model_home(monkeypatch)
    data = sunbol.Speaker().synthesize("Hello" if lang == "en" else "नमस्ते", language=lang, voice="light").wav
    assert read_wav_info(data) == MARK


@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("SUNBOL_TTS_PYTHON"), reason="SUNBOL_TTS_PYTHON not set")
@require_models("indic-parler-tts", "flan-t5-large-tokenizer")
def test_b_studio_tier_marked(tmp_path):
    out = tmp_path / "s.wav"
    env = {"PATH": "/usr/bin:/bin", "HOME": "/tmp", "PYTHONPATH": str(ROOT / "python"), "SUNBOL_HOME": MODEL_HOME,
           "SUNBOL_OFFLINE": "1", "SUNBOL_ALLOW_DEV_MIRRORS": "1", "SUNBOL_TTS_PYTHON": os.environ["SUNBOL_TTS_PYTHON"]}
    p = subprocess.run([sys.executable, "-c", f"import sunbol; sunbol.speak('नमस्ते', language='hi', voice='studio', out={str(out)!r})"],
                       env=env, capture_output=True, text=True, timeout=3000)
    assert p.returncode == 0, p.stderr[-2000:]
    assert read_wav_info(out.read_bytes()) == MARK


# (c) sample-identical decode across readers
def _marked(x, rate=24000):
    return write_wav_bytes(x, rate, info=MARK)


@pytest.mark.parametrize("rate", [16000, 24000, 44100])
def test_c_decodes_identically(rate):
    x = (np.sin(np.arange(rate) / 7.0) * 0.5).astype(np.float32)
    plain, marked = write_wav_bytes(x, rate), _marked(x, rate)
    a, r1, _ = read_wav_bytes(plain)
    b, r2, _ = read_wav_bytes(marked)
    assert r1 == r2 == rate and np.array_equal(a, b)
    with wave.open(io.BytesIO(marked)) as w:
        assert w.getframerate() == rate and w.getnchannels() == 1
        frames = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    with wave.open(io.BytesIO(plain)) as w:
        frames_plain = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    assert np.array_equal(frames, frames_plain)
    sf = pytest.importorskip("soundfile")
    s1, _ = sf.read(io.BytesIO(marked), dtype="int16")
    assert np.array_equal(s1, frames)


def test_c_list_chunk_between_fmt_and_data():
    data = _marked(np.zeros(10, np.float32))
    assert data.index(b"fmt ") < data.index(b"LIST") < data.index(b"data")
    import struct

    assert struct.unpack("<I", data[4:8])[0] == len(data) - 8


def test_c_odd_and_unicode_values_padded():
    data = write_wav_bytes(np.zeros(4, np.float32), info={"ICMT": "ab", "INAM": "नमस्ते"})
    assert read_wav_info(data) == {"ICMT": "ab", "INAM": "नमस्ते"}
    assert len(data) % 2 == 0


def test_c_bad_info_id():
    with pytest.raises(ValueError):
        write_wav_bytes(np.zeros(4, np.float32), info={"TOOLONG": "x"})


# (d) unmarked output unchanged (byte-identical to the classic 44-byte header layout)
def test_d_unmarked_identical():
    import struct

    x = (np.arange(100) / 100).astype(np.float32)
    pcm = (np.clip(x, -1, 1) * 32767).round().astype("<i2").tobytes()
    old = b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVE" + b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16) \
        + b"data" + struct.pack("<I", len(pcm)) + pcm
    assert write_wav_bytes(x) == old
    assert read_wav_info(old) == {}


@pytest.mark.parametrize("bad", [b"", b"RIFF", b"not a wav at all", b"RIFF\x00\x00\x00\x00WAVE"])
def test_read_info_garbage(bad):
    assert read_wav_info(bad) == {}


def test_read_info_exported():
    import sunbol.audio as A

    assert "read_wav_info" in A.__all__


# (e) HTTP header on success only
def _client():
    from sunbol.app import create_app

    return AsgiClient(create_app(speaker=sp(), api_key="k" * 32))


def test_e_header_on_200():
    r = _client().post_json("/v1/audio/speech", {"input": "Hello", "voice": "alloy"}, headers={"authorization": "Bearer " + "k" * 32})
    assert r.status_code == 200 and r.headers["x-sunbol-synthetic"] == "true"
    assert read_wav_info(r.content) == MARK


@pytest.mark.parametrize("payload,auth", [({"input": ""}, True), ({"input": "hi", "model": "x"}, True), ({"input": "hi"}, False)])
def test_e_no_header_on_errors(payload, auth):
    h = {"authorization": "Bearer " + "k" * 32} if auth else {}
    r = _client().post_json("/v1/audio/speech", payload, headers=h)
    assert r.status_code >= 400 and "x-sunbol-synthetic" not in r.headers


# (i) the CLI writes a marked file
def test_i_cli_file_marked(tmp_path, monkeypatch, capsys):
    import sunbol.tts as T
    from sunbol import cli

    monkeypatch.setattr(T, "_DEFAULT", sp())
    out = tmp_path / "o.wav"
    assert cli.main(["speak", "Hello", "-l", "en", "-o", str(out)]) == 0
    assert read_wav_info(out.read_bytes()) == MARK
    assert "AI-generated voice" in capsys.readouterr().err
