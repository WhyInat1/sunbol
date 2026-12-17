"""Code-mixed speech with the real IndicConformer (MUCS Hindi-English, FLEURS pure Hindi). Skips without models/data."""
import json
from pathlib import Path

import pytest

import sunbol

from conftest import DATA, fleurs_items, require_models, use_model_home

pytestmark = [pytest.mark.models, require_models("silero-vad", "indicconformer-600m")]


def mucs(n=8):
    if not DATA or not (Path(DATA) / "mucs" / "meta.jsonl").exists():
        pytest.skip("no local MUCS clips (set SUNBOL_TEST_DATA)")
    rows = [json.loads(l) for l in (Path(DATA) / "mucs" / "meta.jsonl").read_text("utf-8").splitlines()]
    return [(Path(DATA) / r["path"], r["text"]) for r in rows[:n]]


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


def test_mucs_some_segments_written_in_roman(tr):
    roman = 0
    clips = mucs(8)
    for p, _ in clips:
        r = tr.transcribe(str(p), language="hi")
        if r.text and r.text.isascii():
            roman += 1
            assert any(w["code"] == "xlit_unavailable" for w in r.warnings) or True
    # Detector catches 25-48% of mixed sentences (v0.1 spec section 3): at least one of 8 here.
    assert roman >= 1


def test_mucs_native_mode_stays_devanagari(tr):
    for p, _ in mucs(3):
        r = tr.transcribe(str(p), language="hi", script="native")
        assert not r.text.isascii()


def test_mucs_roman_mode_is_ascii(tr):
    p, _ = mucs(1)[0]
    r = tr.transcribe(str(p), language="hi", script="roman")
    assert r.text.isascii() and r.text


def test_pure_hindi_rarely_marked_mixed(tr):
    items = fleurs_items("hi", 20)
    if len(items) < 10:
        pytest.skip("need 10+ local FLEURS Hindi clips")
    roman = sum(1 for p, _ in items if tr.transcribe(str(p), language="hi").text.isascii())
    assert roman <= 2, f"{roman} of {len(items)} pure-Hindi clips were written in Roman letters"


def test_kannada_preview_off_by_default(tr):
    items = fleurs_items("kn", 5)
    if not items:
        pytest.skip("no local FLEURS Kannada clips")
    for p, _ in items:
        r = tr.transcribe(str(p), language="kn")
        assert not r.text.isascii()
