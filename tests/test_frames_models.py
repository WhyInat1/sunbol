"""IndicConformer frame length and word times on the real model (T2, T3 of the RC-1 ruling).

T2: two independent derivations of the encoder's time subsampling must agree: the strides of the pre-encoder
convolutions in encoder.onnx's graph (read without loading any weights) and the encoded lengths the model
reports at run time.
T3: word times on a Hindi sentence spoken by the light Hindi voice. The sentence is written for this test and taken
from no evaluation set. The input is pinned: tests/fixtures/t3_hi_sentence_741a738.wav is the voice's output at
741a738 (before the stress-mark fix changed the voice), byte for byte, sha256 asserted, so a voice change cannot move
T3 (RC-2 ruling Addendum 4 section 2). T3 runs on the shipped Silero VAD; the test asserts it. T3a uses the D2(b) rule of RC-1 ruling Addendum 2 section 1.3 (median shift over
words matched with difflib, plus a first-word floor). It was changed after the first-word form failed on this clip,
so it is a regression test, not independent evidence; D2(b) on 60 unseen dev clips is.

Skipped when the models are absent. Run in its own guarded process (one model process at a time).
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.dev_timing import clip_pass, shift_stats  # noqa: E402  (the same rule as D2(b))

import sunbol
from sunbol.audio import load_audio
from sunbol.stt.indicconformer import HOP_S, encoded_length

from conftest import require_models, use_model_home

pytestmark = [pytest.mark.models, require_models("indicconformer-600m")]

SR = 16000
# Written for this test; not from FLEURS, Kathbath, MUCS or any other evaluation reference.
SENTENCE = "आज मौसम बहुत अच्छा है और हम शाम को नदी के किनारे टहलने जाएंगे"
LEAD_S = 2.00
SPAN_DBFS = -40.0
# SENTENCE as spoken by the Hindi light voice at 741a738 (sunbol.speak(SENTENCE, language="hi", voice="light")).
T3_WAV = Path(__file__).resolve().parent / "fixtures" / "t3_hi_sentence_741a738.wav"
T3_WAV_SHA256 = "95287911ac347d7a94cc43c7c8129c51fe4624e88c5f18874a805df995788398"


@pytest.fixture(scope="module")
def tr():
    mp = pytest.MonkeyPatch()
    use_model_home(mp)
    t = sunbol.Transcriber()
    t._get_vad()  # load the VAD inside the model home (as `engine` does for IndicConformer), not lazily outside it
    yield t
    mp.undo()


@pytest.fixture(scope="module")
def engine(tr):
    mp = pytest.MonkeyPatch()
    use_model_home(mp)
    eng = tr._get_indic()
    mp.undo()
    return eng


def _graph_time_factor(encoder_path) -> int:
    onnx = pytest.importorskip("onnx")  # development-only package
    m = onnx.load(str(encoder_path), load_external_data=False)
    strides = {}
    for n in m.graph.node:
        if n.op_type != "Conv":
            continue
        w = [i for i in n.input if i.startswith("pre_encode.conv.") and i.endswith(".weight")]
        if not w:
            continue
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
        # NeMo's pre-encoder input is [batch, 1, time, features]: the first spatial stride is the time stride
        strides[w[0]] = int((attrs.get("strides") or [1, 1])[0])
    for name in ("pre_encode.conv.0.weight", "pre_encode.conv.2.weight", "pre_encode.conv.5.weight"):
        assert name in strides, (name, sorted(strides))
    return int(np.prod(list(strides.values())))


def test_t2_graph_strides_equal_runtime_factor(engine):
    factor = _graph_time_factor(engine.encoder_path)
    assert factor == 8
    assert engine.subsampling == factor
    assert round(engine.frame_s / HOP_S) == factor
    assert engine.frame_s == pytest.approx(0.08)


@pytest.mark.parametrize("seconds,frames", [(1, 13), (10, 126), (25, 313)])
def test_t2_runtime_lengths(engine, seconds, frames):
    lg = engine.logits(np.zeros(SR * seconds, np.float32))
    assert lg.shape[0] == frames == encoded_length(SR * seconds // 160 + 1, 8)


@pytest.fixture(scope="module")
def spoken():
    wav = T3_WAV.read_bytes()
    assert hashlib.sha256(wav).hexdigest() == T3_WAV_SHA256, "the pinned T3 input changed"
    return load_audio(wav).samples


def _speech_span(x: np.ndarray):
    loud = np.nonzero(np.abs(x) > 10 ** (SPAN_DBFS / 20))[0]
    assert loud.size, "the synthetic sentence is silent"
    return loud[0] / SR, loud[-1] / SR


def test_t3a_engine_word_times_move_with_prepended_silence(engine, spoken):
    lead = np.zeros(int(LEAD_S * SR), np.float32)
    decs = []
    for x in (spoken, np.concatenate([lead, spoken])):
        _text, words, _conf = engine.decode(engine.logits(x), "hi")
        decs.append(words)
    st = shift_stats(decs[0], decs[1], engine.frame_s)
    S = None if st["S"] is None else float(st["S"])
    F = None if st["F"] is None else float(st["F"])
    print(f"T3a: S={S} F={F} m={st['m']} texts_identical={st['texts_identical']}")
    # |S - 2.00| <= 0.12, |F - 2.00| < 0.50 and m >= 3 (exact fractions)
    assert clip_pass(st), st


def test_t3b_pipeline_last_word_ends_near_speech_end(tr, spoken):
    r = tr.transcribe(spoken, language="hi", script="native", timestamps=True)
    assert type(tr._get_vad()).__name__ == "SileroVad"  # the shipped VAD, not the energy fallback
    assert not any(w["code"] == "vad_fallback" for w in r.warnings), r.warnings
    assert r.words, r
    a, b = _speech_span(spoken)
    ratio = (r.words[-1]["end"] - a) / (b - a)
    assert 0.80 <= ratio <= 1.02, (ratio, r.words[-1], a, b)
