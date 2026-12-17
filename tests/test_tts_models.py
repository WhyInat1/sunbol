"""Real voices (skipped when models are absent): Kokoro light voices, the prompt tokenizer check (tokenizers
only, no speech model), and light-voice speak -> transcribe round trips. Studio-voice generation lives in
tests/test_tts_studio_models.py, a separate file run in its own guarded process (RC-1 ruling F4)."""
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

import sunbol
from sunbol.audio import read_wav_bytes

from conftest import MODEL_HOME, model_dir_if_present, require_models, use_model_home, wer

pytestmark = pytest.mark.models
TTS_PY = os.environ.get("SUNBOL_TTS_PYTHON")
PROBES = Path(__file__).with_name("data") / "tokenizer_probes.txt"


@pytest.fixture(autouse=True)
def _home(monkeypatch):
    if MODEL_HOME:
        use_model_home(monkeypatch)


@require_models("kokoro-82m")
@pytest.mark.parametrize("voice", ["heart", "michael", "emma"])
def test_kokoro_english(voice):
    r = sunbol.Speaker().synthesize("Hello! Your OTP is 4829.", language="en", voice=voice)
    assert r.sample_rate == 24000 and 1.0 < r.duration < 15 and r.tier == "light"
    assert np.max(np.abs(r.audio)) <= 1.0 and not any(w["code"] == "unknown_symbols" for w in r.warnings)


@require_models("kokoro-82m")
@pytest.mark.parametrize("voice", ["alpha", "beta", "omega", "psi"])
def test_kokoro_hindi_experimental(voice):
    r = sunbol.Speaker().synthesize("नमस्ते, आज मौसम अच्छा है।", language="hi", voice=voice)
    assert r.tier == "light" and 1.0 < r.duration < 10


@require_models("kokoro-82m")
def test_kokoro_wav_bytes():
    data = sunbol.Speaker().synthesize("Test.", language="en", voice="light").wav
    s, rate, ch = read_wav_bytes(data)
    assert rate == 24000 and ch == 1 and len(s) > 1000


@require_models("kokoro-82m", "silero-vad", "whisper-large-v3-turbo")
def test_round_trip_english_light():
    text = "The weather is nice today, and the train leaves at seven."
    wav = sunbol.Speaker().synthesize(text, language="en", voice="light").wav
    r = sunbol.Transcriber().transcribe(wav, language="en")
    assert wer(text, r.text) <= 0.2, r.text


@require_models("kokoro-82m", "silero-vad", "indicconformer-600m")
def test_round_trip_hindi_light_experimental():
    text = "आज मौसम बहुत अच्छा है"
    wav = sunbol.Speaker().synthesize(text, language="hi", voice="light").wav
    r = sunbol.Transcriber().transcribe(wav, language="hi", script="native")
    assert wer(text, r.text) <= 0.5, r.text


# ------------------------------------------------------------------ prompt tokenizer (separate Python with transformers)
needs_tts_python = pytest.mark.skipif(not TTS_PY, reason="SUNBOL_TTS_PYTHON (a Python with parler-tts) not set")


@needs_tts_python
@require_models("indic-parler-tts")
def test_prompt_tokenizer_default_equals_tokenizer_json():
    """Tokenizer ruling: the model-card loader and the saved tokenizer.json must give identical ids on all probes."""
    code = (
        "import sys, json\n"
        "from transformers import AutoTokenizer\n"
        "p = sys.argv[1]\n"
        "a = AutoTokenizer.from_pretrained(p, local_files_only=True)\n"
        "b = AutoTokenizer.from_pretrained(p, local_files_only=True, add_prefix_space=None)\n"
        "probes = [l.rstrip('\\n') for l in open(sys.argv[2], encoding='utf-8')]\n"
        "bad = [s for s in probes if a(s).input_ids != b(s).input_ids]\n"
        "print(json.dumps({'n': len(probes), 'bad': bad}))\n"
    )
    env = {"PATH": "/usr/bin:/bin", "HOME": "/tmp", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "HF_HUB_DISABLE_TELEMETRY": "1"}
    p = subprocess.run([TTS_PY, "-I", "-c", code, str(model_dir_if_present("indic-parler-tts")), str(PROBES)],
                       capture_output=True, text=True, env=env, timeout=600, cwd="/tmp")
    assert p.returncode == 0, p.stderr[-2000:]
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out["n"] == 59 and out["bad"] == []
