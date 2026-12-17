"""The one resampler: accuracy, anti-aliasing, chunked == whole, sample counts."""
import numpy as np
import pytest

from sunbol.resample import StreamResampler, ratio, resample


@pytest.mark.parametrize("src,dst,up,down", [(48000, 16000, 1, 3), (44100, 16000, 160, 441), (8000, 16000, 2, 1),
                                             (22050, 16000, 320, 441), (16000, 16000, 1, 1), (32000, 16000, 1, 2)])
def test_ratio(src, dst, up, down):
    assert ratio(src, dst) == (up, down)


@pytest.mark.parametrize("src", [8000, 11025, 22050, 24000, 32000, 44100, 48000])
def test_output_count(src):
    x = np.random.default_rng(1).standard_normal(src * 2).astype(np.float32)
    y = resample(x, src, 16000)
    assert abs(len(y) - 32000) <= 1


@pytest.mark.parametrize("src", [22050, 44100, 48000])
def test_tone_accuracy(src):
    t = np.arange(src) / src
    x = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    y = resample(x, src, 16000)
    ref = np.sin(2 * np.pi * 440 * np.arange(len(y)) / 16000)
    assert np.max(np.abs(y[300:-300] - ref[300:-300])) < 1e-3


def test_alias_rejection_60db():
    sr = 48000
    t = np.arange(sr) / sr
    x = np.sin(2 * np.pi * 12000 * t).astype(np.float32)
    y = resample(x, sr, 16000)
    db = 20 * np.log10(np.sqrt(np.mean(y[300:-300] ** 2)) / np.sqrt(0.5) + 1e-12)
    assert db <= -60


@pytest.mark.parametrize("src", [44100, 48000, 8000])
def test_chunked_equals_whole(src):
    rng = np.random.default_rng(src)
    x = rng.standard_normal(src * 2).astype(np.float32)
    whole = resample(x, src, 16000)
    r = StreamResampler(src, 16000)
    parts, i = [], 0
    while i < len(x):
        n = int(rng.integers(1, 7000))
        parts.append(r.process(x[i:i + n]))
        i += n
    parts.append(r.process(np.zeros(0), final=True))
    c = np.concatenate(parts)[: len(whole)]
    assert len(c) >= len(whole) - 1
    assert np.max(np.abs(c - whole[: len(c)])) < 1e-6


def test_identity():
    x = np.random.default_rng(0).standard_normal(1000).astype(np.float32)
    y = resample(x, 16000, 16000)
    assert np.array_equal(x, y) and y is not x


def test_empty():
    assert len(resample(np.zeros(0, np.float32), 44100, 16000)) == 0


def test_rejects_stereo():
    with pytest.raises(ValueError):
        resample(np.zeros((10, 2), np.float32), 44100, 16000)


def test_dc_gain_unity():
    x = np.ones(48000, np.float32)
    y = resample(x, 48000, 16000)
    assert np.allclose(y[200:-200], 1.0, atol=1e-3)
