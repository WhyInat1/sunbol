"""Studio voice (Indic Parler-TTS, development only in v0.1): speak -> transcribe round trips.

Split out of tests/test_tts_models.py (RC-1 ruling F4) so the Parler model never shares a pytest process with
Kokoro and the speech-to-text engines. Generation and transcription also run as separate child processes, so the
two large models are never in memory together.
"""
import json
import os
import subprocess
import sys

import pytest

from conftest import MODEL_HOME, ROOT, require_models, use_model_home, wer

pytestmark = pytest.mark.models
STUDIO_PY = os.environ.get("SUNBOL_TTS_PYTHON")
needs_studio = pytest.mark.skipif(not STUDIO_PY, reason="SUNBOL_TTS_PYTHON (a Python with parler-tts) not set")


@pytest.fixture(autouse=True)
def _home(monkeypatch):
    if MODEL_HOME:
        use_model_home(monkeypatch)


def _run(code, extra_env=None, timeout=3000):
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": "/tmp", "PYTHONPATH": str(ROOT / "python"),
           "SUNBOL_HOME": MODEL_HOME, "SUNBOL_OFFLINE": "1", "SUNBOL_ALLOW_DEV_MIRRORS": "1"}
    env.update(extra_env or {})
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=timeout)
    assert p.returncode == 0, p.stderr[-3000:]
    return p.stdout


@needs_studio
@pytest.mark.slow
@require_models("indic-parler-tts", "flan-t5-large-tokenizer", "silero-vad", "indicconformer-600m")
@pytest.mark.parametrize("lang,text", [("hi", "आज मौसम बहुत अच्छा है।"), ("kn", "ನಾನು ಮನೆಗೆ ಹೋಗುತ್ತೇನೆ.")])
def test_studio_round_trip_sequential(tmp_path, lang, text):
    out = tmp_path / f"{lang}.wav"
    gen = _run(
        "import sunbol, json\n"
        f"r = sunbol.synthesize({text!r}, language={lang!r}, voice='studio')\n"
        f"open({str(out)!r}, 'wb').write(r.wav)\n"
        "print(json.dumps({'sr': r.sample_rate, 'dur': r.duration, 'w': [w['code'] for w in r.warnings]}))\n",
        {"SUNBOL_TTS_PYTHON": STUDIO_PY},
    )
    info = json.loads(gen.strip().splitlines()[-1])
    assert info["sr"] == 44100 and info["dur"] > 0.5 and "tokenizer_fallback" not in info["w"]
    back = _run(
        "import sunbol\n"
        f"print(sunbol.transcribe({str(out)!r}, language={lang!r}, script='native').text)\n"
    )
    assert wer(text, back.strip()) <= 0.5, back
