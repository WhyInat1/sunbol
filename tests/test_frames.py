"""IndicConformer encoder frame length (word timestamps): measured from the model, never a numeric default.

Model-free (T1 of the RC-1 ruling). The real-model checks (graph strides, runtime lengths, word times on a
synthetic Hindi sentence) are in tests/test_frames_models.py.
"""
from pathlib import Path

import numpy as np
import pytest

import sunbol
from sunbol.errors import CorruptModel
from sunbol.stt import indicconformer as ic
from sunbol.stt.indicconformer import IndicConformer, encoded_length, subsampling_factor

from conftest import FakeIndic, FakeVad, speechlike

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("T,f,n", [(101, 8, 13), (1001, 8, 126), (2501, 8, 313), (101, 4, 26), (1, 8, 1)])
def test_encoded_length_nemo_formula(T, f, n):
    assert encoded_length(T, f) == n


@pytest.mark.parametrize("f", [0, 3, 6, -2])
def test_encoded_length_rejects_non_power_of_two(f):
    with pytest.raises(ValueError):
        encoded_length(101, f)


def test_factor_from_probe_length():
    assert subsampling_factor(13) == 8
    assert subsampling_factor(26) == 4


@pytest.mark.parametrize("bad", [0, 12, 14, 25, 51, 101])
def test_unexpected_probe_length_is_corrupt_model(bad):
    with pytest.raises(CorruptModel, match="unexpected time subsampling"):
        subsampling_factor(bad)


class _FakeEncoder:
    """Stands in for the onnxruntime encoder session: reports a chosen encoded length."""

    def __init__(self, fn):
        self.fn = fn
        self.calls = []

    def run(self, names, feeds):
        T = int(feeds["length"][0])
        self.calls.append(T)
        n = self.fn(T)
        return np.zeros((1, 4, max(n, 1)), np.float32), np.array([n], np.int64)


class _FakeCtc:
    def run(self, names, feeds):
        enc = feeds["encoder_output"]
        return [np.zeros((1, enc.shape[2], 5), np.float32)]


def _engine(fn):
    eng = IndicConformer.__new__(IndicConformer)  # no model files: only the time-scale logic is under test
    eng.encoder = _FakeEncoder(fn)
    eng.ctc = _FakeCtc()
    eng.front = ic.FrontEnd()
    return eng


@pytest.mark.parametrize("f", [4, 8])
def test_time_scale_measured_from_encoder(f):
    eng = _engine(lambda T: encoded_length(T, f))
    eng._measure_time_scale()
    assert eng.encoder.calls == [101]
    assert eng.subsampling == f
    assert eng.frame_s == pytest.approx(0.01 * f)


def test_time_scale_neither_factor_raises():
    eng = _engine(lambda T: 20)
    with pytest.raises(CorruptModel, match="unexpected time subsampling"):
        eng._measure_time_scale()


def test_logits_checks_every_call():
    state = {"f": 8}
    eng = _engine(lambda T: encoded_length(T, state["f"]))
    eng._measure_time_scale()
    assert eng.logits(np.zeros(16000 * 3, np.float32)).shape[0] == encoded_length(301, 8)
    state["f"] = 4  # the model changes its time scale under us
    with pytest.raises(CorruptModel, match="does not match its time subsampling"):
        eng.logits(np.zeros(16000 * 3, np.float32))


def test_no_stale_frame_constant():
    assert not hasattr(ic, "FRAME_S")
    assert "FRAME_S" not in ic.__all__
    assert ic.HOP_S == pytest.approx(0.01)


def test_transcriber_has_no_frame_default():
    src = (ROOT / "python" / "sunbol" / "transcriber.py").read_text("utf-8")
    assert 'getattr(eng, "frame_s"' not in src
    assert "getattr(eng, 'frame_s'" not in src


def test_engine_without_frame_s_fails_loudly():
    class NoFrame(FakeIndic):
        frame_s = property(lambda self: (_ for _ in ()).throw(AttributeError("frame_s")))

        def logits(self, audio):  # sized without frame_s, so only the transcriber reads it
            self.calls["logits"] += 1
            return np.zeros((max(1, int(len(audio) / 16000 / 0.08)), 4), np.float32)

    eng = NoFrame()
    tr = sunbol.Transcriber(vad=FakeVad(), indic=eng)
    with pytest.raises(AttributeError, match="frame_s"):
        tr.transcribe(speechlike(2.0), language="hi", script="native", timestamps=True)
    assert eng.calls["logits"] == 1 and eng.calls["decode"] == 1


@pytest.mark.parametrize("frame_s", [0.04, 0.08])
def test_word_times_scale_with_engine_frame(frame_s):
    class Eng(FakeIndic):
        pass

    Eng.frame_s = frame_s
    tr = sunbol.Transcriber(vad=FakeVad(), indic=Eng())
    x = np.concatenate([np.zeros(16000, np.float32), speechlike(2.0)])
    r = tr.transcribe(x, language="hi", script="native", timestamps=True)
    assert r.words
    seg = r.segments[-1]
    # the fake spreads words over all its frames, which it sizes with its own frame_s: the last word must end
    # at the chunk end whatever frame_s is (a time scale mismatch would put it at a fraction of the span)
    assert r.words[-1]["end"] == pytest.approx(seg["end"], abs=frame_s + 0.001)
