"""The eval adapter against the real sunbol.Transcriber (v0.1 spec §8), with
fake model engines injected: no model files, no network. Skipped until the
core package is importable (python/sunbol in this repo, or on PYTHONPATH)."""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / "python"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

sunbol = pytest.importorskip("sunbol")
pytest.importorskip("sunbol.stt.indicconformer")

from sunbol.stt.indicconformer import CtcWord  # noqa: E402

from eval import _io, score  # noqa: E402
from eval._engine import EVAL_AUTO_SPEED_NAME, Engine, normalise_result  # noqa: E402

SR = 16000


class Vad:
    name = "fake"

    def probabilities(self, audio):
        n = int(math.ceil(len(audio) / 512)) if len(audio) else 0
        x = np.pad(np.asarray(audio, np.float32), (0, n * 512 - len(audio)))
        e = np.sqrt(np.mean(x.reshape(n, 512) ** 2, axis=1)) if n else np.zeros(0)
        return (e > 0.01).astype(np.float32) * 0.98


class Indic:
    name = "indicconformer"
    max_chunk_s = 25.0
    frame_s = 0.04
    languages = sunbol.languages.INDIAN

    def logits(self, audio):
        return np.zeros((max(1, int(len(audio) / SR / self.frame_s)), 4), np.float32)

    def language_scores(self, logits):
        base = {lang: -0.5 for lang in self.languages}
        base["hi"] = -0.05
        return base, logits.shape[0]

    def decode(self, logits, language):
        toks = "नमस्ते आप कैसे हैं".split()
        n = logits.shape[0]
        words = [CtcWord(w, int(i * n / len(toks)), max(int(i * n / len(toks)) + 1, int((i + 1) * n / len(toks))),
                         0.9) for i, w in enumerate(toks)]
        return " ".join(toks), words, 0.9


def speechlike(seconds):
    t = np.arange(int(seconds * SR)) / SR
    phase = 2 * np.pi * np.cumsum(140 + 20 * np.sin(2 * np.pi * 0.5 * t)) / SR
    sig = sum(np.sin(k * phase) / k for k in range(1, 6))
    env = 0.5 * (1 + np.sin(2 * np.pi * 4 * t)) ** 2
    return (0.2 * sig * env).astype(np.float32)


@pytest.fixture
def engine():
    tr = sunbol.Transcriber(vad=Vad(), indic=Indic())
    return tr, Engine(tr.transcribe)


def test_adapter_reads_core_result(engine, tmp_path):
    _, eng = engine
    x = np.concatenate([np.zeros(3 * SR, np.float32), speechlike(2.0), np.zeros(3 * SR, np.float32)])
    _io.write_wav(tmp_path / "a.wav", x)
    out = eng.transcribe(str(tmp_path / "a.wav"), language="hi", timestamps=True)
    assert out["error"] is None, out
    assert out["hyp"] and out["language"] == "hi"
    assert all(isinstance(w, str) for w in out["warnings"])
    assert not score.is_restoration(out) and not score.speed_warnings(out)
    w = score.window_words(out, 3.0, 5.0)
    assert w["exact_times"] and w["untimed"] == 0


def test_adapter_records_core_errors(engine, tmp_path):
    _, eng = engine
    (tmp_path / "bad.wav").write_bytes(b"not audio")
    out = eng.transcribe(str(tmp_path / "bad.wav"), language="hi", audio_sec=1.0)
    assert out["error"] and not out["error"].startswith("EXCEPTION:")  # a named SunbolError code


def test_withdrawn_speed_mode_only_with_eval_switch(engine, tmp_path):
    tr, _ = engine
    _io.write_wav(tmp_path / "a.wav", speechlike(2.0))
    locked = Engine(tr.transcribe, allow_eval_speed=True)  # adapter allows it, core switch still off
    out = locked.transcribe(str(tmp_path / "a.wav"), language="hi", speed=EVAL_AUTO_SPEED_NAME, audio_sec=2.0)
    assert out["error"] == "INVALID_ARGUMENT"
    tr._speed_auto_eval = True
    out = locked.transcribe(str(tmp_path / "a.wav"), language="hi", speed=EVAL_AUTO_SPEED_NAME, audio_sec=2.0)
    assert out["error"] is None


def test_normalise_result_on_core_result_type():
    r = sunbol.transcriber.Result(text="x", language="hi", warnings=[{"code": "low_confidence", "message": "m"}],
                                  speed={"value": None, "kind": "auto", "source": "off"}, segments=[])
    n = normalise_result(r)
    assert n["warnings"] == ["low_confidence"] and not score.is_restoration(n)
