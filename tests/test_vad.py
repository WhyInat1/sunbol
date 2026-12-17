"""VAD segmentation, long-segment splitting and chunk packing (model-free), plus Silero on real audio."""
import numpy as np
import pytest

from sunbol import vad as V

from conftest import model_dir_if_present, require_models, speechlike

W = V.WINDOW
SR = 16000


def probs_from(pattern):
    """pattern: list of (seconds, prob)."""
    out = []
    for sec, p in pattern:
        out += [p] * int(round(sec * SR / W))
    return np.array(out, np.float32)


def test_constants():
    s = V.VadSettings()
    assert (s.threshold, s.neg_threshold, s.min_speech_s, s.min_silence_s, s.pad_s, s.split_pause_s) == \
        (0.5, 0.35, 0.25, 0.3, 0.2, 0.098)


def test_no_speech():
    p = probs_from([(5, 0.1)])
    assert V.speech_segments(p, len(p) * W) == []


def test_single_segment_padded():
    p = probs_from([(1, 0.0), (2, 0.9), (1, 0.0)])
    segs = V.speech_segments(p, len(p) * W)
    assert len(segs) == 1
    s = segs[0]
    assert abs(s.start / SR - 0.8) < 0.05 and abs(s.end / SR - 3.2) < 0.05


def test_short_blip_ignored():
    p = probs_from([(1, 0.0), (0.1, 0.9), (1, 0.0)])
    assert V.speech_segments(p, len(p) * W) == []


def test_short_pause_does_not_split():
    p = probs_from([(1, 0.9), (0.2, 0.1), (1, 0.9)])
    assert len(V.speech_segments(p, len(p) * W)) == 1


def test_long_pause_splits():
    p = probs_from([(1, 0.9), (1.0, 0.1), (1, 0.9)])
    assert len(V.speech_segments(p, len(p) * W)) == 2


def test_hysteresis_holds_between_thresholds():
    p = probs_from([(1, 0.9), (1.0, 0.4), (1, 0.9)])  # 0.4 is above the 0.35 release
    assert len(V.speech_segments(p, len(p) * W)) == 1


def test_speech_until_end():
    p = probs_from([(1, 0.0), (2, 0.9)])
    segs = V.speech_segments(p, len(p) * W)
    assert segs and segs[-1].end == len(p) * W


def test_padding_merges_close_segments():
    p = probs_from([(1, 0.9), (0.35, 0.1), (1, 0.9)])
    segs = V.speech_segments(p, len(p) * W)
    assert len(segs) == 1


def test_split_long_at_longest_pause():
    p = probs_from([(10, 0.9), (0.15, 0.1), (5, 0.9), (0.6, 0.1), (14, 0.9)])
    seg = V.Segment(0, len(p) * W)
    parts, forced = V.split_long(seg, p, 25.0)
    assert not forced and len(parts) == 2
    assert abs(parts[0].end / SR - (10 + 0.15 + 5 + 0.3)) < 0.1
    assert all(x.duration <= 25.0 for x in parts)


def test_split_long_forced_without_pauses():
    p = probs_from([(60, 0.9)])
    p[int(30 * SR / W)] = 0.6
    parts, forced = V.split_long(V.Segment(0, len(p) * W), p, 25.0)
    assert forced and all(x.duration <= 25.0 for x in parts)
    assert parts[0].start == 0 and parts[-1].end == len(p) * W
    for a, b in zip(parts, parts[1:]):
        assert a.end == b.start  # nothing dropped


def test_split_short_untouched():
    p = probs_from([(5, 0.9)])
    parts, forced = V.split_long(V.Segment(0, len(p) * W), p, 25.0)
    assert len(parts) == 1 and not forced


@pytest.mark.parametrize("limit", [10.0, 25.0, 30.0])
def test_pack_respects_limit(limit):
    pat = []
    for i in range(20):
        pat += [(3.0, 0.9), (0.5, 0.0)]
    p = probs_from(pat)
    segs = V.speech_segments(p, len(p) * W)
    chunks = V.pack_chunks(segs, p, limit)
    assert all(c.duration <= limit + 1e-6 for c in chunks)
    assert sum(len(c.segments) for c in chunks) >= len(segs)


def test_pack_breaks_on_long_gap():
    p = probs_from([(2, 0.9), (5, 0.0), (2, 0.9)])
    segs = V.speech_segments(p, len(p) * W)
    chunks = V.pack_chunks(segs, p, 25.0)
    assert len(chunks) == 2


def test_pack_merges_close_segments():
    p = probs_from([(2, 0.9), (1, 0.0), (2, 0.9)])
    segs = V.speech_segments(p, len(p) * W)
    assert len(segs) == 2
    assert len(V.pack_chunks(segs, p, 25.0)) == 1


def test_chunk_offset():
    c = V.Chunk(16000, 32000, [V.Segment(16000, 32000)])
    assert c.offset_s == 1.0 and c.duration == 1.0


def test_energy_vad_finds_speech():
    x = np.concatenate([np.zeros(16000, np.float32), speechlike(2.0), np.zeros(16000, np.float32)])
    p = V.EnergyVad().probabilities(x)
    segs = V.speech_segments(p, len(x))
    assert segs and segs[0].start / SR > 0.5 and segs[-1].end / SR < 3.5


def test_energy_vad_silence():
    assert V.EnergyVad().probabilities(np.zeros(16000, np.float32)).max() == 0


def test_energy_vad_empty():
    assert len(V.EnergyVad().probabilities(np.zeros(0, np.float32))) == 0


# ------------------------------------------------------------------ real model


@require_models("silero-vad")
def test_silero_silence_and_noise():
    vad = V.SileroVad(str(model_dir_if_present("silero-vad") / "silero_vad.onnx"))
    assert vad.probabilities(np.zeros(16000 * 3, np.float32)).max() < 0.5
    noise = (np.random.default_rng(0).standard_normal(16000 * 3) * 0.05).astype(np.float32)
    segs = V.speech_segments(vad.probabilities(noise), len(noise))
    assert segs == []


@require_models("silero-vad")
def test_silero_window_count():
    vad = V.SileroVad(str(model_dir_if_present("silero-vad") / "silero_vad.onnx"))
    assert len(vad.probabilities(np.zeros(1000, np.float32))) == 2
    assert len(vad.probabilities(np.zeros(0, np.float32))) == 0


@require_models("silero-vad", "kokoro-82m")
def test_silero_finds_synthetic_speech(tmp_path):
    import os

    os.environ["SUNBOL_HOME"] = str(model_dir_if_present("silero-vad").parents[2])
    import sunbol
    from sunbol.audio import load_audio

    sp = sunbol.Speaker()
    res = sp.synthesize("This is a short test of the voice detector.", language="en", voice="light")
    x = load_audio((res.audio, res.sample_rate)).samples
    x = np.concatenate([np.zeros(16000, np.float32), x, np.zeros(16000, np.float32)])
    vad = V.SileroVad(str(model_dir_if_present("silero-vad") / "silero_vad.onnx"))
    segs = V.speech_segments(vad.probabilities(x), len(x))
    assert segs and segs[0].start / SR >= 0.6 and segs[-1].end / SR <= len(x) / SR - 0.6
