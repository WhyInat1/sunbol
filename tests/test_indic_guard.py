"""IndicConformer low-confidence chunk guard plumbing (RC-1 ruling Addendum 1 F10). Model-free: fake CtcWord lists."""
from pathlib import Path

import numpy as np
import pytest

import sunbol
from sunbol import transcriber as T
from sunbol.stt.indicconformer import CtcWord

from conftest import FakeIndic, FakeVad, FakeWhisper, speechlike

ROOT = Path(__file__).resolve().parent.parent
DEV_COMMENT = ("# chosen on dev data (eval/data/dev_nospeech.json selection set + FLEURS validation rows 1-10 of hi kn "
               "ta te bn mr), see RC-1 ruling Addendum 1 F10")


class ConfIndic(FakeIndic):
    """Each decode call returns the given words with the given confidences."""

    def __init__(self, confs, text="मीटिंग ऑफिस कॉल आज"):
        super().__init__()
        self.confs, self.text = list(confs), text

    def decode(self, logits, language):
        self.calls["decode"] += 1
        toks = self.text.split()[:len(self.confs)]
        words = [CtcWord(w, i, i + 1, c) for i, (w, c) in enumerate(zip(toks, self.confs))]
        return " ".join(toks), words, float(np.mean(self.confs))


class CountingXlit:
    def __init__(self):
        self.calls = 0

    def to_roman(self, words, language):
        self.calls += 1
        return list(words)


def run(confs, thr, monkeypatch, **kw):
    monkeypatch.setattr(T, "INDIC_MIN_WORD_CONF", thr)
    xl = CountingXlit()
    eng = ConfIndic(confs)
    r = sunbol.Transcriber(vad=FakeVad(), indic=eng, xlit=xl).transcribe(speechlike(2.0), language="hi",
                                                                         timestamps=True, **kw)
    return r, xl


def test_all_words_below_the_threshold_drop_the_call(monkeypatch):
    r, xl = run([0.2, 0.3, 0.1], 0.5, monkeypatch)
    assert r.text == "" and r.words == [] and r.segments == []
    codes = [w["code"] for w in r.warnings]
    assert T.UNSURE_DROPPED in codes and "no_speech" in codes
    assert [w for w in r.warnings if w["code"] == T.UNSURE_DROPPED][0]["dropped"] == 1
    assert xl.calls == 0  # dropped before script conversion / code-mix routing


@pytest.mark.parametrize("confs", [[0.2, 0.5, 0.1], [0.9, 0.1, 0.1], [0.6, 0.7, 0.8]])
def test_one_word_at_or_above_keeps_the_call(confs, monkeypatch):
    r, _ = run(confs, 0.5, monkeypatch, script="native")
    assert len(r.text.split()) == 3 and len(r.words) == 3
    assert T.UNSURE_DROPPED not in [w["code"] for w in r.warnings]


def test_off_changes_nothing(monkeypatch):
    r, _ = run([0.01, 0.02, 0.03], None, monkeypatch, script="native")
    assert len(r.text.split()) == 3 and T.UNSURE_DROPPED not in [w["code"] for w in r.warnings]


def test_shipped_default_is_off_and_any_value_carries_the_dev_comment():
    src = (ROOT / "python" / "sunbol" / "transcriber.py").read_text("utf-8")
    line = [l for l in src.splitlines() if l.startswith("INDIC_MIN_WORD_CONF")][0]
    if T.INDIC_MIN_WORD_CONF is None:
        assert line.split("=", 1)[1].strip() == "None"
    else:
        assert DEV_COMMENT in line or DEV_COMMENT in src.split(line)[0].splitlines()[-1], line


def test_whisper_guard_drops_are_counted_the_same_way(monkeypatch):
    class Dropping(FakeWhisper):
        def transcribe_chunk(self, audio, language="en", timestamps=False, no_speech_max=None, min_word_prob=None,
                             min_avg_logprob=None):
            self.last_dropped = 2
            return "", [], 0.0, 0.9

    r = sunbol.Transcriber(vad=FakeVad(), english=Dropping()).transcribe(speechlike(2.0), language="en")
    w = [x for x in r.warnings if x["code"] == T.UNSURE_DROPPED]
    assert w and w[0]["dropped"] == 2 and r.text == ""


def test_dropped_message_is_true_for_both_guard_kinds(monkeypatch):
    r, _ = run([0.2, 0.3, 0.1], 0.5, monkeypatch)
    w = [x for x in r.warnings if x["code"] == T.UNSURE_DROPPED][0]
    assert w["message"] == ("1 stretch(es) of output were left out because the engine judged them unlikely to be "
                            "real speech")
