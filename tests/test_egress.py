"""Privacy: no network connections while transcribing or speaking local data (v0.1 spec section 3).

Model-free: sockets are blocked in-process. Real models: the whole run is traced with strace and must
show zero AF_INET/AF_INET6 connect() calls (covers STT, the Kokoro light voice and, when available, the
Parler studio voice in its worker process).
"""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import sunbol

from conftest import (MODEL_HOME, ROOT, FakeIndic, FakeLight, FakeStudio, FakeVad, FakeWhisper, model_dir_if_present,
                      require_models, speechlike, wav_bytes)


def test_local_transcription_opens_no_socket(no_network, tmp_path):
    p = tmp_path / "a.wav"
    p.write_bytes(wav_bytes(speechlike(2.0)))
    t = sunbol.Transcriber(vad=FakeVad(), indic=FakeIndic(), english=FakeWhisper(), lid=FakeWhisper(p_en=0.0))
    for lang in ("auto", "hi", "en"):
        assert t.transcribe(str(p), language=lang).text
    assert no_network == []


def test_local_speech_opens_no_socket(no_network):
    sp = sunbol.Speaker(light=FakeLight(), studio=FakeStudio())
    sp.synthesize("Hello ₹2,50,000", language="en")
    sp.synthesize("नमस्ते", language="hi")
    assert no_network == []


def test_offline_missing_model_opens_no_socket(no_network, isolated_home, monkeypatch):
    monkeypatch.setenv("SUNBOL_OFFLINE", "1")
    t = sunbol.Transcriber(indic=FakeIndic(), english=FakeWhisper(), lid=FakeWhisper(p_en=0.0))
    r = t.transcribe(speechlike(1.0), language="hi")  # Silero missing -> energy VAD, still no network
    assert r.text and no_network == []
    assert any(w["code"] == "vad_fallback" for w in r.warnings), r.warnings  # this test runs on the fallback on purpose


def test_url_input_never_fetched(no_network):
    with pytest.raises(sunbol.InvalidArgument):
        sunbol.transcribe("https://example.com/a.wav")
    assert no_network == []


def test_no_telemetry_code():
    root = ROOT / "python" / "sunbol"
    for p in root.rglob("*.py"):
        src = p.read_text("utf-8").lower()
        for word in ("telemetry.send", "analytics", "sentry", "posthog", "mixpanel", "segment.io"):
            assert word not in src, f"{p.name}: {word}"


# ------------------------------------------------------------------ strace, real models

STRACE = shutil.which("strace")


def _strace_run(script: str, tmp_path: Path, extra_env=None):
    log = tmp_path / "trace.txt"
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(tmp_path), "PYTHONPATH": str(ROOT / "python"),
        "SUNBOL_HOME": MODEL_HOME or "", "SUNBOL_OFFLINE": "1", "SUNBOL_ALLOW_DEV_MIRRORS": "1",
        # a proxy variable must not make anything try to connect either
        "HTTPS_PROXY": "http://127.0.0.1:9", "HTTP_PROXY": "http://127.0.0.1:9",
    }
    env.update(extra_env or {})
    p = subprocess.run([STRACE, "-f", "-qq", "-e", "trace=connect", "-o", str(log), sys.executable, "-c", script],
                       capture_output=True, text=True, env=env, timeout=1800)
    assert p.returncode == 0, p.stderr[-2000:]
    trace = log.read_text() if log.exists() else ""
    inet = [l for l in trace.splitlines() if re.search(r"AF_INET6?\b", l)]
    return p.stdout, inet


def _warning_codes(out: str) -> list:
    """The transcribe warning codes the child printed on its WARNINGS line (exactly one such line)."""
    lines = [l for l in out.splitlines() if l.startswith("WARNINGS ")]
    assert len(lines) == 1, out[-2000:]
    return json.loads(lines[0][len("WARNINGS "):])


needs_strace = pytest.mark.skipif(STRACE is None, reason="strace not installed")


@needs_strace
@require_models("silero-vad", "indicconformer-600m", "whisper-tiny", "kokoro-82m")
def test_strace_stt_and_light_voice_zero_connections(tmp_path):
    script = (
        "import sunbol, sys\n"
        "w = sunbol.speak('नमस्ते, आज मौसम अच्छा है।', language='hi', voice='light')\n"
        "open(sys.argv[0] if False else 'x.wav','wb').write(w)\n"
        "r = sunbol.transcribe('x.wav', language='auto')\n"
        "print('TEXT', r.language, r.text)\n"
        "import json; print('WARNINGS', json.dumps([w['code'] for w in r.warnings]))\n"
        "e = sunbol.speak('Hello, your OTP is 4829.', language='en', voice='light')\n"
        "print('EN', len(e))\n"
    )
    os.chdir(tmp_path)
    out, inet = _strace_run(script, tmp_path)
    assert "TEXT" in out and "EN" in out
    assert inet == [], inet[:5]
    assert "vad_fallback" not in _warning_codes(out)  # the full pipeline ran on the Silero VAD


@needs_strace
@require_models("silero-vad", "whisper-tiny", "whisper-large-v3-turbo", "kokoro-82m")
def test_strace_english_whisper_zero_connections(tmp_path):
    script = (
        "import sunbol\n"
        "open('e.wav','wb').write(sunbol.speak('The weather is nice today.', language='en', voice='light'))\n"
        "r = sunbol.transcribe('e.wav', language='en')\n"
        "print('TEXT', r.text)\n"
        "import json; print('WARNINGS', json.dumps([w['code'] for w in r.warnings]))\n"
    )
    os.chdir(tmp_path)
    out, inet = _strace_run(script, tmp_path)
    assert "TEXT" in out and inet == [], inet[:5]
    assert "vad_fallback" not in _warning_codes(out)  # the full pipeline ran on the Silero VAD


STUDIO_PY = os.environ.get("SUNBOL_TTS_PYTHON")


@needs_strace
@pytest.mark.slow
@pytest.mark.skipif(not STUDIO_PY, reason="SUNBOL_TTS_PYTHON (a Python with parler-tts) not set")
@require_models("indic-parler-tts", "flan-t5-large-tokenizer")
def test_strace_studio_voice_zero_connections(tmp_path):
    script = (
        "import sunbol\n"
        "r = sunbol.synthesize('नमस्ते।', language='hi', voice='studio')\n"
        "print('STUDIO', r.sample_rate, round(r.duration, 2), [w['code'] for w in r.warnings])\n"
    )
    out, inet = _strace_run(script, tmp_path, {"SUNBOL_TTS_PYTHON": STUDIO_PY})
    assert "STUDIO 44100" in out and inet == [], inet[:5]


def _py(code, env_extra=None):
    env = {"PATH": "/usr/bin:/bin", "HOME": "/tmp", "PYTHONPATH": str(ROOT / "python")}
    env.update(env_extra or {})
    return subprocess.run([sys.executable, "-W", "always", "-c", code], capture_output=True, text=True, env=env, timeout=120)


def test_import_sets_onnxruntime_telemetry_off():
    p = _py("import os, sunbol; print(os.environ['ORT_DISABLE_TELEMETRY'])")
    assert p.returncode == 0 and p.stdout.strip() == "1"


def test_import_overrides_user_value():
    p = _py("import os, sunbol; print(os.environ['ORT_DISABLE_TELEMETRY'])", {"ORT_DISABLE_TELEMETRY": "0"})
    assert p.stdout.strip() == "1"


def test_warns_when_onnxruntime_imported_first():
    p = _py("import onnxruntime, sunbol")
    assert "ORT_DISABLE_TELEMETRY" in p.stderr


def test_no_warning_in_right_order():
    p = _py("import sunbol, onnxruntime")
    assert "ORT_DISABLE_TELEMETRY" not in p.stderr


def test_no_warning_when_env_already_set():
    p = _py("import onnxruntime, sunbol", {"ORT_DISABLE_TELEMETRY": "1"})
    assert "ORT_DISABLE_TELEMETRY" not in p.stderr


def test_cli_and_server_import_sunbol_before_onnxruntime():
    for name in ("cli.py", "app.py", "__main__.py"):
        src = (ROOT / "python" / "sunbol" / name).read_text("utf-8")
        assert "import onnxruntime" not in src


def test_parler_worker_env_has_telemetry_off(monkeypatch, tmp_path):
    import sunbol.tts.parler as P

    seen = {}

    class FakeProc:
        def __init__(self, cmd, **kw):
            seen.update(kw.get("env") or {})
            self.stdin = open(tmp_path / "in", "w")
            self.stdout = __import__("io").StringIO('{"ok": true, "ready": true, "sample_rate": 44100}\n')

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    monkeypatch.setattr(P, "studio_python", lambda: sys.executable)
    monkeypatch.setattr(P.subprocess, "Popen", FakeProc)
    eng = P.ParlerEngine(tmp_path, tmp_path)
    assert seen["ORT_DISABLE_TELEMETRY"] == "1" and seen["HF_HUB_OFFLINE"] == "1" and seen["TRANSFORMERS_OFFLINE"] == "1"
    assert eng.sample_rate == 44100


@pytest.mark.parametrize("entry", [["-m", "sunbol", "--version"],
                                   ["-c", "from sunbol.cli import main; import os, sys; print(os.environ['ORT_DISABLE_TELEMETRY'])"]])
def test_entry_points_set_telemetry_off_first(entry):
    env = {"PATH": "/usr/bin:/bin", "HOME": "/tmp", "PYTHONPATH": str(ROOT / "python")}
    p = subprocess.run([sys.executable, "-X", "importtime", *entry], capture_output=True, text=True, env=env, timeout=120)
    assert p.returncode == 0
    order = [l.split("|")[-1].strip() for l in p.stderr.splitlines() if "|" in l]
    if "onnxruntime" in order:
        assert order.index("sunbol._version") < order.index("onnxruntime") or "sunbol" in order[: order.index("onnxruntime")]
