"""Real models end to end (skipped cleanly when models or local clips are absent).

Run with: SUNBOL_TEST_HOME=<model cache> SUNBOL_TEST_DATA=<eval data> pytest tests/test_pipeline.py
"""
import numpy as np
import pytest

import sunbol
from sunbol.audio import load_audio

from conftest import fleurs_items, model_dir_if_present, require_models, use_model_home, wer

STT = ("silero-vad", "indicconformer-600m", "whisper-tiny", "whisper-large-v3-turbo")
pytestmark = [pytest.mark.models, require_models(*STT)]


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


def items(lang, n=2):
    it = fleurs_items(lang, n)
    if not it:
        pytest.skip(f"no local FLEURS {lang} clips (set SUNBOL_TEST_DATA)")
    return it


@pytest.mark.parametrize("i", [0, 1])
def test_hindi_pinned(tr, i):
    path, ref = items("hi")[i]
    r = tr.transcribe(str(path), language="hi", script="native")
    assert r.language == "hi" and r.engine == "indicconformer"
    assert wer(ref, r.text) < 0.30, (ref, r.text)
    assert not any(w["code"] == "dev_mirror_model" for w in r.warnings)


@pytest.mark.parametrize("i", [0, 1])
def test_english_pinned(tr, i):
    path, ref = items("en")[i]
    r = tr.transcribe(str(path), language="en")
    assert r.language == "en" and r.engine == "whisper"
    assert wer(ref, r.text) < 0.30, (ref, r.text)
    assert not any(w["code"] == "dev_mirror_model" for w in r.warnings)


def test_hindi_auto(tr):
    path, _ = items("hi")[0]
    r = tr.transcribe(str(path), script="native")
    assert r.language == "hi" and r.language_confidence > 0.5


def test_english_auto(tr):
    path, _ = items("en")[0]
    r = tr.transcribe(str(path))
    assert r.language == "en" and r.language_confidence >= 0.95


@pytest.mark.parametrize("lang", ["as", "bn", "gu", "kn", "ml", "mr", "ne", "or", "pa", "ta", "te"])
def test_auto_language_other_measured(tr, lang):
    path, _ = items(lang, 1)[0]
    r = tr.transcribe(str(path), script="native")
    assert r.language == lang, (r.language, r.language_confidence)


def test_urdu_auto_is_hindi_or_urdu_and_pin_gives_urdu_script(tr):
    """Known limit: spoken Urdu and Hindi sound the same, so auto-detect may answer "hi" (Devanagari).
    Pinning language="ur" writes Urdu script."""
    path, ref = items("ur", 1)[0]
    r = tr.transcribe(str(path), script="native")
    assert r.language in ("hi", "ur")
    p = tr.transcribe(str(path), language="ur")
    assert p.language == "ur" and any("\u0600" <= c <= "\u06ff" for c in p.text)
    assert wer(ref, p.text) < 0.40


def test_word_timestamps_real(tr):
    path, _ = items("hi")[0]
    r = tr.transcribe(str(path), language="hi", script="native", timestamps=True)
    assert r.words and all(0 <= w["start"] <= w["end"] <= r.duration + 0.05 for w in r.words)
    assert all(0 <= w["confidence"] <= 1 for w in r.words)


def test_noise_gives_no_words(tr):
    rng = np.random.default_rng(3)
    noise = (rng.standard_normal(16000 * 5) * 0.05).astype(np.float32)
    for lang in ("hi", "auto"):
        r = tr.transcribe(noise, language=lang)
        assert r.text == "" and any(w["code"] == "no_speech" for w in r.warnings)


def test_silence_real(tr):
    r = tr.transcribe(np.zeros(16000 * 2, np.float32))
    assert r.text == "" and r.warnings[0]["code"] == "silence"


def test_front_end_constants_match_computed():
    from sunbol.stt.indicconformer import FrontEnd

    d = model_dir_if_present("indicconformer-600m")
    a = FrontEnd.from_torchscript_bytes(d / "assets" / "preprocessor.ts")
    b = FrontEnd()
    assert np.max(np.abs(a.window - b.window)) < 1e-6
    assert np.max(np.abs(a.fbank - b.fbank)) < 1e-6


def test_concatenated_long_audio(tr):
    clips = [load_audio(str(p)).samples for p, _ in items("hi", 2)]
    gap = np.zeros(16000, np.float32)
    x = np.concatenate([clips[0], gap, clips[1], gap, clips[0]])
    r = tr.transcribe(x, language="hi", script="native")
    assert len(r.segments) >= 2 and r.segments[-1]["end"] <= r.duration + 0.01


def test_server_end_to_end(tr):
    from sunbol.app import create_app

    from conftest import AsgiClient

    path, ref = items("hi")[0]
    c = AsgiClient(create_app(transcriber=tr, api_key="k" * 32))
    r = c.post_multipart("/v1/audio/transcriptions", {"model": "whisper-1", "language": "hi", "script": "native",
                                                      "response_format": "verbose_json"}, ("a.wav", path.read_bytes()),
                         headers={"authorization": "Bearer " + "k" * 32})
    assert r.status_code == 200 and wer(ref, r.json()["text"]) < 0.30
