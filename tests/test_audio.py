"""Audio intake: decoders, formats, limits, guards."""
import io
import shutil
import struct

import numpy as np
import pytest

from sunbol import audio as A
from sunbol.errors import AudioDecodeError, InvalidArgument, TooLong

from conftest import speechlike, tone


def wav_header(fmt_tag, ch, rate, bits, data: bytes, extensible=False):
    align = ch * bits // 8
    if extensible:
        fmt = struct.pack("<HHIIHH", 0xFFFE, ch, rate, rate * align, align, bits) + struct.pack("<HHIH", 22, bits, 0, fmt_tag) + b"\x00" * 14
    else:
        fmt = struct.pack("<HHIIHH", fmt_tag, ch, rate, rate * align, align, bits)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


@pytest.mark.parametrize("rate", [8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000])
def test_wav16_rates(rate):
    x = tone(1.0, 300, 0.5, rate)
    a = A.decode_bytes(A.write_wav_bytes(x, rate))
    assert a.source_rate == rate and abs(len(a.samples) - 16000) <= 1 and a.samples.dtype == np.float32


@pytest.mark.parametrize("bits", [8, 16, 24, 32])
def test_pcm_widths(bits):
    x = tone(0.5, 300, 0.5)
    if bits == 8:
        data = ((x * 127) + 128).astype(np.uint8).tobytes()
    elif bits == 16:
        data = (x * 32767).astype("<i2").tobytes()
    elif bits == 24:
        v = (x * 8388607).astype(np.int32)
        data = b"".join(int(s).to_bytes(3, "little", signed=True) for s in v)
    else:
        data = (x * 2147483647).astype("<i4").tobytes()
    a = A.decode_bytes(wav_header(1, 1, 16000, bits, data))
    assert np.max(np.abs(a.samples - x)) < 0.02


@pytest.mark.parametrize("bits,dt", [(32, "<f4"), (64, "<f8")])
def test_float_wav(bits, dt):
    x = tone(0.5, 300, 0.5)
    a = A.decode_bytes(wav_header(3, 1, 16000, bits, x.astype(dt).tobytes()))
    assert np.allclose(a.samples, x, atol=1e-6)


def test_extensible_wav():
    x = tone(0.5)
    a = A.decode_bytes(wav_header(1, 1, 16000, 16, (x * 32767).astype("<i2").tobytes(), extensible=True))
    assert len(a.samples) == 8000


@pytest.mark.parametrize("ch", [2, 3, 6])
def test_multichannel_downmix(ch):
    x = tone(0.5)
    inter = np.repeat(x[:, None], ch, axis=1)
    inter[:, 0] = 0  # one silent channel: mean is (ch-1)/ch * x
    a = A.decode_bytes(wav_header(1, ch, 16000, 16, (inter * 32767).astype("<i2").tobytes()))
    assert a.channels == ch
    assert np.allclose(a.samples, x * (ch - 1) / ch, atol=1e-3)


def test_wav_with_extra_chunks():
    x = tone(0.2)
    fmt = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
    data = (x * 32767).astype("<i2").tobytes()
    body = b"WAVE" + b"LIST" + struct.pack("<I", 5) + b"abcde" + b"\x00" + b"fmt " + struct.pack("<I", 16) + fmt \
        + b"data" + struct.pack("<I", len(data)) + data
    a = A.decode_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    assert len(a.samples) == len(x)


def test_truncated_data_chunk_is_tolerated():
    x = tone(0.2)
    w = A.write_wav_bytes(x)
    a = A.decode_bytes(w[:-101])
    assert 0 < len(a.samples) < len(x)


@pytest.mark.parametrize("bad", [b"", b"RIFF", b"RIFF\x00\x00\x00\x00WAVE", b"\x00" * 100, b"hello world"])
def test_garbage_raises_decode_error(bad, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda n: None)
    with pytest.raises(AudioDecodeError) as ei:
        A.decode_bytes(bad)
    assert ei.value.code == "AUDIO_DECODE"


def test_wav_zero_rate_rejected():
    with pytest.raises(AudioDecodeError):
        A.read_wav_bytes(wav_header(1, 1, 0, 16, b"\x00\x00" * 10))


def test_wav_bad_channels_rejected():
    with pytest.raises(AudioDecodeError):
        A.read_wav_bytes(wav_header(1, 0, 16000, 16, b"\x00\x00" * 10))


def test_wav_unsupported_encoding():
    with pytest.raises(AudioDecodeError):
        A.read_wav_bytes(wav_header(85, 1, 16000, 16, b"\x00\x00" * 10))


def test_wav_too_long_from_header():
    data = b"\x00\x00" * (16000 * 3)
    with pytest.raises(TooLong) as ei:
        A.decode_bytes(wav_header(1, 1, 16000, 16, data), max_seconds=2)
    assert ei.value.code == "TOO_LONG" and ei.value.http_status == 413


def test_default_limit_is_180_minutes():
    assert A.MAX_AUDIO_SECONDS == 180 * 60


def test_array_too_long():
    with pytest.raises(TooLong):
        A.load_audio(np.zeros(16000 * 5, np.float32), max_seconds=4)


def test_array_float32_passthrough():
    x = speechlike(1.0)
    a = A.load_audio(x)
    assert np.array_equal(a.samples, x)


@pytest.mark.parametrize("dt,scale", [(np.int16, 32768), (np.int32, 2 ** 31), (np.float64, 1)])
def test_array_dtypes(dt, scale):
    x = tone(0.2, amp=0.5)
    a = A.load_audio((x * (scale - 1 if scale > 1 else 1)).astype(dt))
    assert np.max(np.abs(a.samples - x)) < 1e-3


def test_array_uint8():
    x = tone(0.2, amp=0.5)
    a = A.load_audio(((x * 127) + 128).astype(np.uint8))
    assert np.max(np.abs(a.samples - x)) < 0.02


def test_array_with_rate_tuple():
    x = tone(1.0, 300, 0.5, 8000)
    a = A.load_audio((x, 8000))
    assert abs(len(a.samples) - 16000) <= 1


def test_array_2d_channels_last_and_first():
    x = tone(0.5)
    st = np.stack([x, x], axis=1)
    assert np.allclose(A.load_audio(st).samples, x)
    assert np.allclose(A.load_audio(st.T).samples, x)


def test_array_3d_rejected():
    with pytest.raises(InvalidArgument):
        A.load_audio(np.zeros((2, 2, 2), np.float32))


def test_array_nan_rejected():
    x = np.zeros(100, np.float32)
    x[5] = np.nan
    with pytest.raises(AudioDecodeError):
        A.load_audio(x)


def test_array_complex_rejected():
    with pytest.raises(InvalidArgument):
        A.load_audio(np.zeros(10, np.complex64))


def test_empty_array_ok():
    assert len(A.load_audio(np.zeros(0, np.float32)).samples) == 0


def test_path_and_bytes_and_fileobj(tmp_path):
    x = tone(0.3)
    w = A.write_wav_bytes(x)
    p = tmp_path / "a.wav"
    p.write_bytes(w)
    for src in (str(p), p, w, bytearray(w), memoryview(w), io.BytesIO(w)):
        assert len(A.load_audio(src).samples) == len(x)


def test_text_mode_file_rejected(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("hi")
    with open(p, "r") as f, pytest.raises(InvalidArgument):
        A.load_audio(f)


@pytest.mark.parametrize("url", ["http://example.com/a.wav", "https://x/a.mp3", "ftp://x/a", "HTTPS://X/A.WAV",
                                 "rtsp://cam", "s3://b/k", "data:audio/wav;base64,AAAA", "file:///etc/passwd"])
def test_urls_refused_without_network(url, no_network):
    with pytest.raises(InvalidArgument) as ei:
        A.load_audio(url)
    assert "links" in ei.value.message
    assert not no_network


def test_missing_file():
    with pytest.raises(InvalidArgument) as ei:
        A.load_audio("/no/such/file.wav")
    assert ei.value.param == "audio"


def test_directory_rejected(tmp_path):
    with pytest.raises(InvalidArgument):
        A.load_audio(tmp_path)


def test_unsupported_type():
    with pytest.raises(InvalidArgument):
        A.load_audio(12345)


def test_write_wav_roundtrip():
    x = tone(0.25, 440, 0.5)
    s, rate, ch = A.read_wav_bytes(A.write_wav_bytes(x, 22050))
    assert rate == 22050 and ch == 1 and np.max(np.abs(s - x)) < 1e-3


def test_write_wav_clips_and_cleans():
    s, _, _ = A.read_wav_bytes(A.write_wav_bytes(np.array([2.0, -3.0, np.nan], np.float32)))
    assert s[0] > 0.99 and s[1] < -0.99 and s[2] == 0


def test_digital_silence():
    assert A.is_digital_silence(np.zeros(100, np.float32))
    assert A.is_digital_silence(np.zeros(0, np.float32))
    assert not A.is_digital_silence(tone(0.1))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_ffmpeg_decoder_pipe_only(monkeypatch):
    import subprocess

    x = tone(0.5)
    wav = A.write_wav_bytes(x)
    flac = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "wav", "-i", "pipe:0", "-f", "flac", "pipe:1"],
                          input=wav, capture_output=True).stdout
    seen = []
    real = subprocess.run

    def spy(cmd, *a, **k):
        seen.append(cmd)
        return real(cmd, *a, **k)

    monkeypatch.setattr(A.subprocess, "run", spy)
    s, rate, ch = A._decode_ffmpeg(flac, 60)
    assert abs(len(s) - len(x)) < 200
    assert "-protocol_whitelist" in seen[0] and seen[0][seen[0].index("-protocol_whitelist") + 1] == "pipe"
    assert "pipe:0" in seen[0]


def test_soundfile_decoder_if_present():
    sf = pytest.importorskip("soundfile")
    x = tone(0.5)
    buf = io.BytesIO()
    sf.write(buf, x, 16000, format="FLAC")
    a = A.decode_bytes(buf.getvalue())
    assert a.decoder == "soundfile" and abs(len(a.samples) - len(x)) <= 1
