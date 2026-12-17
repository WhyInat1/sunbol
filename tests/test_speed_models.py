"""Given-speed decoding with real models: undoing a known speed-up helps; speed off never adds speed warnings."""
import shutil
import subprocess

import numpy as np
import pytest

import sunbol
from sunbol.audio import load_audio, write_wav_bytes
from sunbol.resample import resample

from conftest import fleurs_items, require_models, use_model_home, wer

pytestmark = [pytest.mark.models, require_models("silero-vad", "indicconformer-600m")]


@pytest.fixture(scope="module")
def tr():
    mp = pytest.MonkeyPatch()
    use_model_home(mp)
    t = sunbol.Transcriber()
    yield t
    mp.undo()


@pytest.fixture(autouse=True)
def _home(monkeypatch):
    use_model_home(monkeypatch)


def clip():
    it = fleurs_items("hi", 1)
    if not it:
        pytest.skip("no local FLEURS Hindi clips")
    p, ref = it[0]
    return load_audio(str(p)).samples, ref


def tape_speedup(x, factor):
    """Play faster like a tape: resample to 16000/factor and read it back at 16 kHz."""
    return resample(x, 16000, 16000 / factor)


def atempo(x, factor):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    p = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "wav", "-i", "pipe:0",
                        "-filter:a", f"atempo={factor}", "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1"],
                       input=write_wav_bytes(x), capture_output=True)
    return np.frombuffer(p.stdout, dtype="<f4").copy()


@pytest.mark.parametrize("factor", [2.0, 3.0])
def test_resampled_given_speed_recovers(tr, factor):
    x, ref = clip()
    fast = tape_speedup(x, factor)
    base = wer(ref, tr.transcribe(x, language="hi", script="native").text)
    off = wer(ref, tr.transcribe(fast, language="hi", script="native").text)
    given = tr.transcribe(fast, language="hi", script="native", speed=factor, speed_kind="resampled")
    assert given.speed == {"value": factor, "kind": "resampled", "source": "caller"}
    assert wer(ref, given.text) <= base + 0.15
    assert wer(ref, given.text) < off


def test_stretched_given_speed_2x(tr):
    x, ref = clip()
    fast = atempo(x, 2.0)
    given = tr.transcribe(fast, language="hi", script="native", speed=2, speed_kind="stretched")
    assert given.speed["kind"] == "stretched"
    assert wer(ref, given.text) < 0.5


def test_auto_kind_picks_stretched_for_normal_voice(tr):
    x, _ = clip()
    r = tr.transcribe(atempo(x, 2.0), language="hi", script="native", speed=2)
    assert r.speed["kind"] == "stretched" and r.speed["source"] == "caller"


def test_speed_off_has_no_speed_warnings(tr):
    x, _ = clip()
    r = tr.transcribe(x, language="hi")
    assert r.speed["source"] == "off" and not any(w["code"].startswith("speed") for w in r.warnings)


def test_timestamps_on_original_timeline(tr):
    x, _ = clip()
    fast = tape_speedup(x, 2.0)
    r = tr.transcribe(fast, language="hi", script="native", speed=2, speed_kind="resampled", timestamps=True)
    assert r.words and r.words[-1]["end"] <= len(fast) / 16000 + 0.1
