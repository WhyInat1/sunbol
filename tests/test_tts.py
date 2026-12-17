"""Text-to-speech front door with fake engines: voice choice, normalisation, joins, guards, catalogue."""
import numpy as np
import pytest

import sunbol
from sunbol.audio import read_wav_bytes
from sunbol.errors import EngineError, InvalidArgument, ModelUnavailable
from sunbol.tts import MAX_TEXT_CHARS, join_audio
from sunbol.tts.parler import PARLER_LANGUAGES, PARLER_SPEAKERS, description_for

from conftest import FakeLight, FakeStudio


def SP(**kw):
    kw.setdefault("light", FakeLight())
    kw.setdefault("studio", FakeStudio())
    return sunbol.Speaker(**kw)


def test_english_auto_is_light():
    lt = FakeLight()
    r = SP(light=lt).synthesize("Hello there.", language="en")
    assert r.tier == "light" and r.sample_rate == 24000 and lt.calls


def test_hindi_auto_prefers_studio():
    st = FakeStudio()
    r = SP(studio=st).synthesize("नमस्ते", language="hi")
    assert r.tier == "studio" and r.sample_rate == 44100 and st.calls


@pytest.mark.parametrize("lang", ["kn", "ta", "te", "ml", "bn", "mr", "gu", "pa", "or", "as", "ur", "ne", "sa"])
def test_other_languages_studio(lang):
    r = SP().synthesize("text", language=lang)
    assert r.tier == "studio" and r.language == lang


def test_hindi_light_when_asked():
    r = SP().synthesize("नमस्ते", language="hi", voice="light")
    assert r.tier == "light"


@pytest.mark.parametrize("v", ["light", "basic"])
def test_no_light_voice_for_kannada(v):
    with pytest.raises(InvalidArgument) as ei:
        SP().synthesize("ನಮಸ್ಕಾರ", language="kn", voice=v)
    assert "studio" in ei.value.hint


@pytest.mark.parametrize("voice,tier", [("heart", "light"), ("michael", "light"), ("emma", "light")])
def test_named_light_voice(voice, tier):
    lt = FakeLight()
    r = SP(light=lt).synthesize("Hi.", language="en", voice=voice)
    assert r.tier == tier and lt.calls[0][2] == voice and r.voice == voice


@pytest.mark.parametrize("lang,names", sorted(PARLER_SPEAKERS.items()))
def test_named_studio_voice(lang, names):
    st = FakeStudio()
    r = SP(studio=st).synthesize("x", language=lang, voice=names[0])
    assert r.tier == "studio" and st.calls[0][2] == names[0]


def test_voice_language_mismatch():
    with pytest.raises(InvalidArgument):
        SP().synthesize("Hello", language="en", voice="Rohit")
    with pytest.raises(InvalidArgument):
        SP().synthesize("नमस्ते", language="hi", voice="heart")


@pytest.mark.parametrize("v", ["alloy", "echo", "fable", "onyx", "nova", "shimmer"])
def test_openai_voice_names_mean_auto(v):
    assert SP().synthesize("Hello.", language="en", voice=v).tier == "light"


def test_unknown_voice():
    with pytest.raises(InvalidArgument) as ei:
        SP().synthesize("Hello", language="en", voice="robot9000")
    assert ei.value.param == "voice"


@pytest.mark.parametrize("text", ["", "   ", "\n"])
def test_empty_text(text):
    with pytest.raises(InvalidArgument) as ei:
        SP().synthesize(text, language="en")
    assert ei.value.param == "input"


def test_non_string_text():
    with pytest.raises(InvalidArgument):
        SP().synthesize(123, language="en")


def test_too_long_text():
    with pytest.raises(InvalidArgument):
        SP().synthesize("a" * (MAX_TEXT_CHARS + 1), language="en")


def test_bad_language():
    with pytest.raises(InvalidArgument):
        SP().synthesize("x", language="xx")


@pytest.mark.parametrize("text,lang", [("नमस्ते", "hi"), ("ನಮಸ್ಕಾರ", "kn"), ("வணக்கம்", "ta"), ("Hello", "en"),
                                       ("నమస్కారం", "te"), ("ਸਤ ਸ੍ਰੀ", "pa"), ("سلام", "ur")])
def test_language_auto_from_script(text, lang):
    assert SP().synthesize(text).language == lang


def test_script_mismatch_warning():
    r = SP().synthesize("ನಮಸ್ಕಾರ", language="hi")
    assert any(w["code"] == "script_mismatch" for w in r.warnings)


def test_latin_text_in_indian_language_no_mismatch_warning():
    r = SP().synthesize("Namaste", language="hi")
    assert not any(w["code"] == "script_mismatch" for w in r.warnings)


def test_normaliser_applied():
    lt = FakeLight()
    SP(light=lt).synthesize("Pay ₹2,50,000 now.", language="en")
    assert "two lakh fifty thousand rupees" in lt.calls[0][0]


def test_number_words_warning_passed_through():
    r = SP().synthesize("₹500", language="gu")
    assert any(w["code"] == "number_words_unavailable" for w in r.warnings)


def test_long_text_chunked():
    lt = FakeLight()
    SP(light=lt).synthesize(" ".join(["This is sentence number one."] * 30), language="en")
    assert len(lt.calls) > 1 and all(len(c[0]) <= 300 for c in lt.calls)


def test_wav_output():
    r = SP().synthesize("Hello.", language="en")
    s, rate, ch = read_wav_bytes(r.wav)
    assert rate == 24000 and ch == 1 and len(s) == len(r.audio) and r.duration > 0


def test_speak_returns_and_writes(tmp_path, monkeypatch):
    import sunbol.tts as T

    monkeypatch.setattr(T, "_DEFAULT", SP())
    out = tmp_path / "o.wav"
    data = sunbol.speak("Hello.", language="en", out=out)
    assert data[:4] == b"RIFF" and out.read_bytes() == data


class EmptyEngine(FakeLight):
    def synthesize(self, text, language, voice=None):
        return np.zeros(1, np.float32), {}


class NanEngine(FakeLight):
    def synthesize(self, text, language, voice=None):
        a = np.ones(100, np.float32) * 0.1
        a[3] = np.nan
        return a, {}


class TruncEngine(FakeLight):
    def synthesize(self, text, language, voice=None):
        return np.ones(100, np.float32) * 0.1, {"truncated": True, "unknown_symbols": 2}


def test_one_sample_output_is_error():
    with pytest.raises(EngineError):
        SP(light=EmptyEngine()).synthesize("Hello.", language="en")


def test_nan_output_repaired_with_warning():
    r = SP(light=NanEngine()).synthesize("Hello.", language="en")
    assert np.all(np.isfinite(r.audio)) and any(w["code"] == "audio_repaired" for w in r.warnings)


def test_truncation_and_unknown_symbols_warn():
    r = SP(light=TruncEngine()).synthesize("Hello.", language="en")
    codes = [w["code"] for w in r.warnings]
    assert "truncated" in codes and "unknown_symbols" in codes


class WarnEngine(FakeStudio):
    def synthesize(self, text, language, voice=None):
        a, info = super().synthesize(text, language, voice)
        info["warnings"] = [{"code": "tokenizer_fallback", "message": "m"}]
        return a, info


def test_engine_warnings_passed_through():
    r = SP(studio=WarnEngine()).synthesize("नमस्ते", language="hi")
    assert [w["code"] for w in r.warnings].count("tokenizer_fallback") == 1


def test_studio_blocked_without_dev_mirrors(isolated_home):
    sp = sunbol.Speaker(light=FakeLight())
    with pytest.raises(ModelUnavailable) as ei:
        sp.synthesize("ನಮಸ್ಕಾರ", language="kn", voice="studio")
    assert "SUNBOL_ALLOW_DEV_MIRRORS" in ei.value.hint


def test_hindi_auto_falls_back_to_light_without_studio(isolated_home):
    sp = sunbol.Speaker(light=FakeLight())
    assert sp.synthesize("नमस्ते", language="hi").tier == "light"


def test_studio_missing_python_explains(isolated_home, monkeypatch):
    monkeypatch.setenv("SUNBOL_ALLOW_DEV_MIRRORS", "1")
    monkeypatch.setenv("SUNBOL_OFFLINE", "1")
    sp = sunbol.Speaker(light=FakeLight())
    with pytest.raises(ModelUnavailable):
        sp.synthesize("ನಮಸ್ಕಾರ", language="kn", voice="studio")


# ------------------------------------------------------------------ joins


def test_join_empty():
    assert len(join_audio([], 24000)) == 0


def test_join_pauses_and_loudness():
    parts = [np.ones(24000, np.float32) * 0.9, np.ones(24000, np.float32) * 0.001]
    y = join_audio(parts, 24000)
    assert len(y) == 48000 + int(0.12 * 24000)
    assert np.max(np.abs(y)) <= 10 ** (-1 / 20) + 1e-6


def test_join_single_part_target_rms():
    t = np.arange(24000) / 24000
    y = join_audio([(0.01 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)], 24000)
    rms_db = 20 * np.log10(np.sqrt(np.mean(y ** 2)))
    assert abs(rms_db + 20) < 0.5


def test_join_crossfade_edges():
    parts = [np.ones(24000, np.float32) * 0.1] * 2
    y = join_audio(parts, 24000)
    assert abs(y[0]) > 0 and abs(y[23999]) < abs(y[12000])


# ------------------------------------------------------------------ catalogue


def test_catalogue_rows():
    rows = sunbol.voices.catalogue()
    assert rows and all(set(r) == {"language", "name", "tier", "quality", "engine", "description"} for r in rows)
    assert {r["tier"] for r in rows} == {"light", "studio"}


def test_catalogue_covers_22_plus_english_studio():
    langs = {r["language"] for r in sunbol.voices.catalogue() if r["tier"] == "studio"}
    assert langs == set(sunbol.languages.INDIAN) | {"en"}


def test_catalogue_quality_honest():
    rows = sunbol.voices.catalogue()
    good = {r["language"] for r in rows if r["tier"] == "studio" and r["quality"] == "good"}
    # Development-only studio voice: at most Hindi and Kannada, and only once re-measured.
    assert good == set(sunbol.voices.STUDIO_GOOD) and good <= {"hi", "kn"}
    assert all(r["quality"] == "unmeasured" for r in rows if r["tier"] == "studio" and r["language"] not in good)
    # RC-2 ruling 3.3 / 5: the Hindi light voice failed the round-trip rule (CER above 8), so it is "experimental".
    hi_light = [r for r in rows if r["tier"] == "light" and r["language"] == "hi"]
    assert hi_light and all(r["quality"] == "experimental" for r in hi_light)
    assert all("experimental" in r["description"] and "basic" not in r["description"].lower() for r in hi_light)
    assert all(r["quality"] == "good" for r in rows if r["tier"] == "light" and r["language"] == "en")
    assert not any(r["quality"] == "basic" for r in rows)


def test_catalogue_filter():
    rows = sunbol.voices.catalogue("Kannada")
    assert rows and all(r["language"] == "kn" for r in rows)


def test_description_template():
    assert "Rohit" in description_for("hi") and "Divya" in description_for("hi", "Divya")
    assert "speaker" in description_for("sat")


def test_parler_language_list():
    assert set(PARLER_LANGUAGES) == set(sunbol.languages.INDIAN) | {"en"}
