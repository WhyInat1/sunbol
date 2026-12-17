"""Whisper no-speech guard plumbing (RC-1 ruling F7; RC-2 ruling F11). Model-free: fake segment lists, fake model."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import sunbol
from sunbol import transcriber as T
from sunbol.stt import whisper as W

from conftest import FakeVad, FakeWhisper, speechlike

ROOT = Path(__file__).resolve().parent.parent
DEV_COMMENT = "# chosen on dev data (eval/data/dev_nospeech.json + FLEURS en validation 1-50), see the RC-1 ruling"
F11_COMMENT = ("# chosen on dev data (eval/data/dev_nospeech.json selection set + FLEURS en validation 1-50, clean and "
               "10 dB), see the RC-2 ruling F11")


def seg(text, nsp, probs, logp=-0.3, start=0.0):
    words = [[f" w{i}", start + i * 0.3, start + i * 0.3 + 0.25, p] for i, p in enumerate(probs)]
    return {"text": " " + text, "avg_logprob": logp, "no_speech_prob": nsp, "words": words}


RECS = [seg("You", 0.85, [0.071]), seg("hello there", 0.02, [0.9, 0.8], start=1.0)]


def test_guard_off_keeps_everything():
    text, words, conf, ns = W.assemble_segments(RECS, timestamps=True)
    assert text == "You hello there" and len(words) == 3 and ns == 0.85


@pytest.mark.parametrize("nsm,mwp,expect,n_words", [
    (0.8, None, "hello there", 2),      # no_speech_prob 0.85 >= 0.8: the whole segment is dropped
    (0.85, None, "hello there", 2),     # the bound is inclusive
    (0.9, None, "You hello there", 3),
    (None, 0.10, "hello there", 2),     # every word of "You" is below 0.10
    (None, 0.05, "You hello there", 3),
    (None, 0.85, "hello there", 2),     # "hello there" has a word at 0.9, so it stays
    (0.5, 0.95, "", 0),                 # both rules together
])
def test_guard_drops_whole_segments(nsm, mwp, expect, n_words):
    text, words, conf, ns = W.assemble_segments(RECS, timestamps=True, no_speech_max=nsm, min_word_prob=mwp)
    assert text == expect and len(words) == n_words
    assert ns == 0.85  # reported over every segment, dropped ones included
    assert (conf == 0.0) == (n_words == 0)


def test_every_word_rule_needs_all_words_low():
    assert W.keep_segment(seg("a b", 0.0, [0.05, 0.5]), min_word_prob=0.3)
    assert not W.keep_segment(seg("a b", 0.0, [0.05, 0.2]), min_word_prob=0.3)
    assert W.keep_segment(seg("", 0.0, []), min_word_prob=0.3)  # no words: nothing to judge


def test_words_only_with_timestamps():
    text, words, _c, _n = W.assemble_segments(RECS, timestamps=False, min_word_prob=0.1)
    assert text == "hello there" and words == []


class _FakeModel:
    def __init__(self, segs):
        self.segs = segs
        self.kw = None

    def transcribe(self, audio, **kw):
        self.kw = kw
        out = []
        for r in self.segs:
            ws = [SimpleNamespace(word=w[0], start=w[1], end=w[2], probability=w[3]) for w in r["words"]]
            out.append(SimpleNamespace(text=r["text"], avg_logprob=r["avg_logprob"],
                                       no_speech_prob=r["no_speech_prob"], words=ws if kw["word_timestamps"] else None))
        return iter(out), None


def _engine(segs):
    eng = W.WhisperEngine.__new__(W.WhisperEngine)
    eng.model = _FakeModel(segs)
    return eng


# The decode arguments at 0311e5e, other than word_timestamps and without_timestamps (RC-1 ruling Addendum 4 2.1).
OLD_DECODE_ARGS = {"language": "en", "task": "transcribe", "beam_size": 5, "best_of": 5,
                   "temperature": [0.0, 0.2, 0.4, 0.6], "condition_on_previous_text": False, "vad_filter": False,
                   "compression_ratio_threshold": 2.4, "log_prob_threshold": -1.0, "no_speech_threshold": 0.6}
FLAGS = ("word_timestamps", "without_timestamps")


def test_timestamps_off_without_guard_has_no_word_alignment():
    """(i) The default path: one decode without timestamps and without word alignment."""
    eng = _engine(RECS)
    text, words, conf, ns = eng.transcribe_chunk(np.zeros(16000, np.float32), "en", False)
    assert text == "You hello there" and words == []
    assert eng.model.kw["word_timestamps"] is False and eng.model.kw["without_timestamps"] is True
    eng.transcribe_chunk(np.zeros(16000, np.float32), "en", False, no_speech_max=0.8)  # the other guard is allowed
    assert eng.model.kw["word_timestamps"] is False and eng.model.kw["without_timestamps"] is True


def test_min_word_prob_with_timestamps_off_is_refused_before_any_decode():
    """(ii) Word alignment without timestamps decodes the audio after the last word into made-up text."""
    eng = _engine(RECS)
    with pytest.raises(ValueError) as e:
        eng.transcribe_chunk(np.zeros(16000, np.float32), "en", False, min_word_prob=0.1)
    assert str(e.value) == ("min_word_prob needs timestamps=True: word probabilities come from word alignment, and "
                            "word alignment without timestamps makes Whisper decode the audio after the last word "
                            "into made-up text")
    assert eng.model.kw is None  # the model was never called


def test_min_word_prob_with_timestamps_on_aligns_words_and_drops_the_unsure_segment():
    """(iii) With timestamps on, the guard drops the segment whose every word is below the threshold."""
    eng = _engine(RECS)
    text, words, conf, ns = eng.transcribe_chunk(np.zeros(16000, np.float32), "en", True, min_word_prob=0.1)
    assert eng.model.kw["word_timestamps"] is True and eng.model.kw["without_timestamps"] is False
    assert text == "hello there" and [w.text for w in words] == ["w0", "w1"] and eng.last_dropped == 1
    assert [r["no_speech_prob"] for r in eng.last_segments] == [0.85, 0.02]  # raw segments, dropped one included
    assert eng.last_segments[0]["words"][0][3] == 0.071


def test_transcriber_min_word_prob_is_fixed_off():
    """(iv) RC-1 ruling Addendum 4: the min_word_prob guard is off for v0.1."""
    assert T.WHISPER_MIN_WORD_PROB is None


@pytest.mark.parametrize("ts,flags", [(True, (True, False)), (False, (False, True))])
def test_default_settings_match_the_old_decode_arguments(ts, flags):
    """(v) Every decode argument other than the two flags is unchanged, with timestamps on and off."""
    eng = _engine(RECS)
    eng.transcribe_chunk(np.zeros(16000, np.float32), "en", ts)
    kw = dict(eng.model.kw)
    assert tuple(kw.pop(f) for f in FLAGS) == flags
    assert kw == OLD_DECODE_ARGS
    assert all(type(kw[k]) is type(v) for k, v in OLD_DECODE_ARGS.items())


def test_transcriber_passes_the_module_constants(monkeypatch):
    en = FakeWhisper()
    tr = sunbol.Transcriber(vad=FakeVad(), english=en)
    tr.transcribe(speechlike(2.0), language="en")
    assert en.guard == (None, None, None)
    monkeypatch.setattr(T, "WHISPER_NO_SPEECH_MAX", 0.7)
    monkeypatch.setattr(T, "WHISPER_MIN_WORD_PROB", 0.2)
    monkeypatch.setattr(T, "WHISPER_MIN_AVG_LOGPROB", -0.8)
    tr.transcribe(speechlike(2.0), language="en")
    assert en.guard == (0.7, 0.2, -0.8)


@pytest.mark.parametrize("name,comment", [("WHISPER_NO_SPEECH_MAX", DEV_COMMENT), ("WHISPER_MIN_WORD_PROB", DEV_COMMENT),
                                          ("WHISPER_MIN_AVG_LOGPROB", F11_COMMENT)])
def test_guard_values_come_only_from_the_dev_procedure(name, comment):
    src = (ROOT / "python" / "sunbol" / "transcriber.py").read_text("utf-8")
    line = [l for l in src.splitlines() if l.startswith(name)][0]
    if getattr(T, name) is not None:
        assert comment in line or comment in src.split(line)[0].splitlines()[-1], line
    else:
        assert line.split("=", 1)[1].strip() == "None"


# ---------------------------------------------------------------- F11: segment avg_logprob guard (RC-2 ruling 3.2)
# Segments: an unsure one (avg_logprob -1.2), one exactly at -1.0 and a sure one (-0.1).
LOGP_RECS = [seg("You", 0.0, [0.5], logp=-1.2), seg("so", 0.0, [0.6], logp=-1.0, start=0.5),
             seg("hello there", 0.0, [0.9, 0.8], logp=-0.1, start=1.0)]


def test_f11_constant_is_off_until_the_dev_sweep():
    """Y1 is plumbing only: the value comes from the development sweep, so the constant stays None here."""
    assert T.WHISPER_MIN_AVG_LOGPROB is None


@pytest.mark.parametrize("ts", [True, False])
@pytest.mark.parametrize("malp,expect", [
    (None, "You so hello there"),     # off: nothing changes
    (-1.5, "You so hello there"),
    (-1.0, "so hello there"),         # -1.2 < -1.0: dropped; -1.0 is not below -1.0: kept (the bound keeps)
    (-0.99, "hello there"),
    (-0.1, "hello there"),            # at the value: kept
    (-0.05, ""),
])
def test_f11_drops_a_segment_below_and_keeps_one_at_or_above(ts, malp, expect):
    text, words, conf, ns = W.assemble_segments(LOGP_RECS, timestamps=ts, min_avg_logprob=malp)
    assert text == expect
    assert (len(words) == len(expect.split())) if ts else words == []
    assert (conf == 0.0) == (expect == "")
    assert W.keep_segment(LOGP_RECS[1], min_avg_logprob=-1.0) and not W.keep_segment(LOGP_RECS[0], min_avg_logprob=-1.0)


def test_f11_off_is_byte_identical_to_no_guard_argument():
    for ts in (True, False):
        assert W.assemble_segments(LOGP_RECS, timestamps=ts) == W.assemble_segments(LOGP_RECS, timestamps=ts,
                                                                                    min_avg_logprob=None)
    assert all(W.keep_segment(r) == W.keep_segment(r, None, None, None) for r in LOGP_RECS)


@pytest.mark.parametrize("ts,flags", [(True, (True, False)), (False, (False, True))])
def test_f11_never_changes_the_decode_arguments(ts, flags):
    """(v), extended: with min_avg_logprob set, every decode argument is the same as with the guard off, with timestamps
    on and off; it never switches on word alignment."""
    eng = _engine(LOGP_RECS)
    text, words, conf, ns = eng.transcribe_chunk(np.zeros(16000, np.float32), "en", ts, min_avg_logprob=-1.0)
    kw = dict(eng.model.kw)
    assert tuple(kw.pop(f) for f in FLAGS) == flags
    assert kw == OLD_DECODE_ARGS
    assert all(type(kw[k]) is type(v) for k, v in OLD_DECODE_ARGS.items())
    assert text == "so hello there" and eng.last_dropped == 1
    assert [r["avg_logprob"] for r in eng.last_segments] == [-1.2, -1.0, -0.1]  # raw segments, dropped one included
    assert (len(words) == 3) if ts else words == []


@pytest.mark.parametrize("ts", [True, False])
def test_f11_drop_reaches_the_user_as_unsure_output_dropped(ts, monkeypatch):
    eng = _engine(LOGP_RECS)
    eng.name, eng.max_chunk_s = "whisper", 30.0
    tr = sunbol.Transcriber(vad=FakeVad(), english=eng)
    r = tr.transcribe(speechlike(2.0), language="en", timestamps=ts)
    assert r.text == "You so hello there" and not [w for w in r.warnings if w["code"] == T.UNSURE_DROPPED]
    monkeypatch.setattr(T, "WHISPER_MIN_AVG_LOGPROB", -1.0)
    r = tr.transcribe(speechlike(2.0), language="en", timestamps=ts)
    assert r.text == "so hello there"
    w = [x for x in r.warnings if x["code"] == T.UNSURE_DROPPED]
    assert w and w[0]["dropped"] == 1
    assert w[0]["message"] == ("1 stretch(es) of output were left out because the engine judged them unlikely to be "
                               "real speech")
    assert eng.model.kw["word_timestamps"] is bool(ts) and eng.model.kw["without_timestamps"] is (not ts)
