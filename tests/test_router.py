"""Transcriber routing with fake engines: language detection, engine choice, warnings, results."""
import numpy as np
import pytest

import sunbol
from sunbol import models
from sunbol.errors import InvalidArgument, ModelUnavailable
from sunbol.transcriber import ENGLISH_GATE, LID_PRIORS, Result

from conftest import FakeIndic, FakeVad, FakeWhisper, speechlike, tone, wav_bytes


def clip(seconds=2.0, lead=0.5):
    return np.concatenate([np.zeros(int(lead * 16000), np.float32), speechlike(seconds), np.zeros(8000, np.float32)])


def T(**kw):
    kw.setdefault("vad", FakeVad())
    kw.setdefault("indic", FakeIndic())
    kw.setdefault("english", FakeWhisper())
    kw.setdefault("lid", FakeWhisper(p_en=0.01))
    return sunbol.Transcriber(**kw)


def test_result_shape():
    r = T().transcribe(clip(), language="hi")
    assert isinstance(r, Result) and isinstance(r, dict)
    for k in ("text", "language", "language_confidence", "segments", "words", "warnings", "speed", "duration", "engine"):
        assert k in r
    assert r.text == r["text"] and r.language == "hi" and r.engine == "indicconformer"
    assert r.words is None
    assert r.segments and set(r.segments[0]) == {"start", "end", "text"}


def test_result_attribute_errors():
    r = Result(text="x")
    with pytest.raises(AttributeError):
        r.nope
    r.extra = 1
    assert r["extra"] == 1 and "x" in repr(r)


def test_timestamps_words():
    r = T().transcribe(clip(), language="hi", timestamps=True)
    assert r.words and set(r.words[0]) == {"word", "start", "end", "confidence"}
    starts = [w["start"] for w in r.words]
    assert starts == sorted(starts) and starts[0] >= 0.0
    assert all(w["end"] >= w["start"] for w in r.words)


def test_pinned_english_uses_whisper():
    en = FakeWhisper("good morning")
    ind = FakeIndic()
    r = T(english=en, indic=ind).transcribe(clip(), language="en")
    assert r.text == "good morning" and r.engine == "whisper" and en.calls >= 1 and ind.calls["decode"] == 0


@pytest.mark.parametrize("lang", ["hi", "kn", "ta", "mr", "bn", "te", "sat"])
def test_pinned_indian_uses_indicconformer(lang):
    ind = FakeIndic()
    r = T(indic=ind).transcribe(clip(), language=lang, script="native")
    assert r.language == lang and ind.decoded_languages[0] == lang and r.language_confidence == 1.0


def test_auto_english_gate():
    r = T(lid=FakeWhisper(p_en=ENGLISH_GATE + 0.01)).transcribe(clip())
    assert r.language == "en" and r.engine == "whisper" and r.language_confidence >= ENGLISH_GATE


def test_auto_below_gate_goes_indian():
    r = T(lid=FakeWhisper(p_en=0.9)).transcribe(clip())
    assert r.language == "hi"


@pytest.mark.parametrize("best", ["hi", "kn", "ta", "te", "bn", "mr"])
def test_auto_picks_best_scoring_language(best):
    scores = {l: -0.4 for l in sunbol.languages.INDIAN}
    scores[best] = -0.02
    ind = FakeIndic(scores=scores)
    r = T(indic=ind).transcribe(clip(), script="native")
    assert r.language == best and r.language_confidence > 0.6


def test_priors_prefer_hindi_over_close_rivals():
    scores = {l: -0.5 for l in sunbol.languages.INDIAN}
    scores.update({"hi": -0.070, "sa": -0.065, "mai": -0.064, "ur": -0.066})
    r = T(indic=FakeIndic(scores=scores)).transcribe(clip(), script="native")
    assert r.language == "hi"


def test_prior_values():
    assert LID_PRIORS["hi"] == 0.0 and LID_PRIORS["ur"] == -0.06
    assert LID_PRIORS["kn"] == -0.03 and LID_PRIORS["sat"] == -0.08


def test_low_confidence_warning():
    scores = {l: -0.5 for l in sunbol.languages.INDIAN}
    scores.update({"kn": -0.100, "te": -0.101})
    r = T(indic=FakeIndic(scores=scores)).transcribe(clip(), script="native")
    assert any(w["code"] == "low_confidence" for w in r.warnings)
    assert r.language_confidence < 0.6


def test_logits_reused_for_lid_chunks():
    ind = FakeIndic()
    T(indic=ind).transcribe(clip(3.0))
    assert ind.calls["logits"] == ind.calls["decode"]


def test_hinglish_auto_roman():
    ind = FakeIndic(texts={"hi": "कल मेरी मीटिंग है ऑफिस में"})
    r = T(indic=ind, xlit=None).transcribe(clip(), language="hi")
    assert "meeting" in r.text and r.text.isascii()
    assert any(w["code"] == "xlit_unavailable" for w in r.warnings)


def test_hinglish_native():
    ind = FakeIndic(texts={"hi": "कल मेरी मीटिंग है ऑफिस में"})
    r = T(indic=ind).transcribe(clip(), language="hi", script="native")
    assert r.text == "कल मेरी मीटिंग है ऑफिस में"


def test_hinglish_words_romanised_with_timestamps():
    ind = FakeIndic(texts={"hi": "कल मेरी मीटिंग है ऑफिस में"})
    r = T(indic=ind).transcribe(clip(), language="hi", timestamps=True)
    assert [w["word"] for w in r.words][2] == "meeting"


def test_kanglish_preview_off_warning():
    ind = FakeIndic(texts={"kn": "ನಾಳೆ ಮೀಟಿಂಗ್ ಇದೆ ಆಫೀಸ್ ಅಲ್ಲಿ"})
    r = T(indic=ind).transcribe(clip(), language="kn")
    assert any(w["code"] == "codemix_preview_off" for w in r.warnings) and not r.text.isascii()


def test_kanglish_preview_on():
    ind = FakeIndic(texts={"kn": "ನಾಳೆ ಮೀಟಿಂಗ್ ಇದೆ ಆಫೀಸ್ ಅಲ್ಲಿ"})
    r = T(indic=ind, codemix_preview=True).transcribe(clip(), language="kn")
    assert "meeting" in r.text


def test_silence():
    r = T().transcribe(np.zeros(16000, np.float32))
    assert r.text == "" and [w["code"] for w in r.warnings] == ["silence"]


def test_too_short():
    r = T().transcribe(np.ones(100, np.float32) * 0.1)
    assert r.text == "" and r.warnings[0]["code"] == "too_short"


def test_no_speech():
    x = (np.random.default_rng(0).standard_normal(16000) * 0.001).astype(np.float32)
    r = T().transcribe(x)
    assert r.text == "" and r.warnings[-1]["code"] == "no_speech"


def test_empty_text_from_engine():
    r = T(indic=FakeIndic(texts={"hi": ""})).transcribe(clip(), language="hi")
    assert r.text == "" and any(w["code"] == "no_speech" for w in r.warnings)


def test_control_tokens_stripped():
    r = T(indic=FakeIndic(texts={"hi": "नमस्ते </s> <unk>"})).transcribe(clip(), language="hi")
    assert r.text == "नमस्ते"


def test_loop_trimmed():
    r = T(indic=FakeIndic(texts={"hi": " ".join(["हाँ"] * 12)})).transcribe(clip(4.0), language="hi", script="native")
    assert r.text.split() == ["हाँ"] * 3 and any(w["code"] == "repetition_trimmed" for w in r.warnings)


def test_word_cap():
    r = T(indic=FakeIndic(texts={"hi": " ".join(f"शब्द{i}" for i in range(200))})).transcribe(clip(1.0), language="hi",
                                                                                           script="native")
    assert len(r.text.split()) < 200 and any(w["code"] == "max_length" for w in r.warnings)


def test_long_audio_chunks():
    x = np.concatenate([speechlike(20.0), np.zeros(8000, np.float32), speechlike(20.0)])
    ind = FakeIndic()
    r = T(indic=ind).transcribe(x, language="hi")
    assert len(r.segments) >= 2
    assert all(s["end"] - s["start"] <= 25.0 + 1e-6 for s in r.segments)


def test_segments_sorted_and_within_duration():
    x = np.concatenate([clip(2.0), np.zeros(16000 * 4, np.float32), clip(2.0)])
    r = T().transcribe(x, language="hi")
    assert len(r.segments) == 2 and r.segments[0]["end"] <= r.segments[1]["start"]
    assert r.segments[-1]["end"] <= r.duration + 0.01


@pytest.mark.parametrize("src", ["path", "bytes", "array", "tuple"])
def test_input_kinds(src, tmp_path):
    x = clip()
    if src == "path":
        p = tmp_path / "a.wav"
        p.write_bytes(wav_bytes(x))
        a = str(p)
    elif src == "bytes":
        a = wav_bytes(x)
    elif src == "array":
        a = x
    else:
        a = (x, 16000)
    assert T().transcribe(a, language="hi").text


def test_defaults_from_constructor():
    r = T(language="kn", script="native").transcribe(clip())
    assert r.language == "kn"


@pytest.mark.parametrize("kw", [{"language": "xx"}, {"script": "latin"}, {"speed": 0}, {"speed_kind": "x"},
                                {"script": 5}])
def test_bad_arguments(kw):
    with pytest.raises(InvalidArgument):
        T().transcribe(clip(), **kw)


@pytest.mark.parametrize("kw", [{"language": "xx"}, {"script": "bad"}, {"speed": 11}])
def test_bad_constructor_arguments(kw):
    with pytest.raises(InvalidArgument):
        sunbol.Transcriber(**kw)


def test_check_args_does_not_touch_audio():
    t = T()
    assert t.check_args(language="Hindi", script="ROMAN", speed="2x", speed_kind="atempo")[:2] == ("hi", "roman")


def test_vad_fallback_warning(isolated_home, monkeypatch):
    monkeypatch.setenv("SUNBOL_OFFLINE", "1")
    t = sunbol.Transcriber(indic=FakeIndic(), english=FakeWhisper(), lid=FakeWhisper(p_en=0.0))
    r = t.transcribe(clip(), language="hi")
    assert any(w["code"] == "vad_fallback" for w in r.warnings) and r.text


@pytest.fixture
def gated_indic(monkeypatch):
    """IndicConformer marked as a development mirror again, so the gate itself stays tested after U1."""
    import dataclasses

    man = dict(models.manifest())
    man["indicconformer-600m"] = dataclasses.replace(man["indicconformer-600m"], dev_mirror=True)
    monkeypatch.setattr(models, "_MANIFEST", man)


def test_indian_blocked_without_dev_mirrors(isolated_home, gated_indic):
    t = sunbol.Transcriber(vad=FakeVad(), english=FakeWhisper(), lid=FakeWhisper())
    with pytest.raises(ModelUnavailable) as ei:
        t.transcribe(clip(), language="hi")
    assert "SUNBOL_ALLOW_DEV_MIRRORS" in ei.value.hint and ei.value.code == "MODEL_UNAVAILABLE"


def test_indian_blocked_before_audio_read(isolated_home, gated_indic, monkeypatch):
    import sunbol.transcriber as tr

    monkeypatch.setattr(tr, "load_audio", lambda *a, **k: (_ for _ in ()).throw(AssertionError("read")))
    t = sunbol.Transcriber(vad=FakeVad(), english=FakeWhisper(), lid=FakeWhisper())
    with pytest.raises(ModelUnavailable):
        t.transcribe("x.wav", language="kn")


def test_offline_with_dev_mirrors_gives_offline_error(isolated_home, monkeypatch):
    monkeypatch.setenv("SUNBOL_ALLOW_DEV_MIRRORS", "1")
    monkeypatch.setenv("SUNBOL_OFFLINE", "1")
    t = sunbol.Transcriber(vad=FakeVad(), english=FakeWhisper(), lid=FakeWhisper())
    with pytest.raises(sunbol.Offline) as ei:
        t.transcribe(clip(), language="hi")
    assert ei.value.code == "OFFLINE" and "sunbol models --download" in ei.value.hint


def test_offline_plain_install_gives_offline_error(isolated_home, monkeypatch):
    monkeypatch.setenv("SUNBOL_OFFLINE", "1")
    t = sunbol.Transcriber(vad=FakeVad(), english=FakeWhisper(), lid=FakeWhisper())
    with pytest.raises(sunbol.Offline) as ei:
        t.transcribe(clip(), language="hi")
    assert ei.value.code == "OFFLINE" and "SUNBOL_ALLOW_DEV_MIRRORS" not in (ei.value.hint or "")


def test_english_only_install_auto_english(isolated_home, monkeypatch):
    monkeypatch.setenv("SUNBOL_OFFLINE", "1")  # the Indian-language model is not downloaded and cannot be fetched
    t = sunbol.Transcriber(vad=FakeVad(), english=FakeWhisper("hi there"), lid=FakeWhisper(p_en=0.8))
    r = t.transcribe(clip())
    assert r.language == "en" and r.text == "hi there"


def test_english_only_install_refuses_indian_audio(isolated_home, monkeypatch):
    monkeypatch.setenv("SUNBOL_OFFLINE", "1")
    t = sunbol.Transcriber(vad=FakeVad(), english=FakeWhisper(), lid=FakeWhisper(p_en=0.1))
    with pytest.raises(ModelUnavailable) as ei:
        t.transcribe(clip())
    assert "English" in ei.value.message


def test_dev_mirror_warning_when_real_indic_used(monkeypatch, isolated_home, gated_indic):
    monkeypatch.setenv("SUNBOL_ALLOW_DEV_MIRRORS", "1")
    t = sunbol.Transcriber(vad=FakeVad(), english=FakeWhisper(), lid=FakeWhisper(p_en=0.0))
    t._indic = FakeIndic()  # loaded "for real" (not injected)
    r = t.transcribe(clip(), language="hi")
    assert any(w["code"] == "dev_mirror_model" for w in r.warnings)


def test_no_dev_mirror_warning_for_indian_in_plain_install(isolated_home):
    t = sunbol.Transcriber(vad=FakeVad(), english=FakeWhisper(), lid=FakeWhisper(p_en=0.0))
    t._indic = FakeIndic()  # loaded "for real" (not injected)
    r = t.transcribe(clip(), language="hi")
    assert r.text and not any(w["code"] == "dev_mirror_model" for w in r.warnings)


def test_no_dev_mirror_warning_for_english():
    r = T(lid=FakeWhisper(p_en=0.999)).transcribe(clip())
    assert not any(w["code"] == "dev_mirror_model" for w in r.warnings)


def test_warnings_deduplicated():
    ind = FakeIndic(texts={"hi": "प्लीज मुझे कॉल करो"})
    x = np.concatenate([clip(2.0), np.zeros(16000 * 4, np.float32), clip(2.0)])
    r = T(indic=ind).transcribe(x, language="hi")
    codes = [w["code"] for w in r.warnings]
    assert codes.count("xlit_unavailable") == 1


def test_transcriber_reusable_threadsafe():
    import threading

    t = T()
    out = []
    th = [threading.Thread(target=lambda: out.append(t.transcribe(clip(), language="hi").text)) for _ in range(4)]
    [x.start() for x in th]
    [x.join() for x in th]
    assert len(out) == 4 and len(set(out)) == 1


def test_module_level_transcribe_uses_default(monkeypatch):
    import sunbol.transcriber as tr

    monkeypatch.setattr(tr, "_DEFAULT", T())
    assert sunbol.transcribe(clip(), language="hi").language == "hi"


def test_duration_reported():
    r = T().transcribe(clip(2.0, lead=0.5), language="hi")
    assert abs(r.duration - 3.0) < 0.01
