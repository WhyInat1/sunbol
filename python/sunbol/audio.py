"""Audio intake: decode anything to 16 kHz mono float32, with limits.

Decoders, in order: our own WAV reader (PCM 8/16/24/32-bit and float), then
soundfile (WAV, FLAC, OGG Vorbis/Opus, MP3), then PyAV if it is installed (it
comes with ``sunbol[whisper]``; reads M4A/AAC and WebM), then the ``ffmpeg``
program only if the user already has it on PATH (Sunbol never installs or
bundles it). Input is always handed to soundfile/PyAV/ffmpeg as bytes from
memory (never as a URL or path), and ffmpeg is restricted to its ``pipe``
protocol, so decoding can never open a network connection or another file.

``write_wav_bytes(..., info=...)`` can add a RIFF LIST/INFO chunk; text-to-speech
uses it to mark every file as AI-generated, and ``read_wav_info`` reads it back.
"""

from __future__ import annotations

import io
import os
import shutil
import struct
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .errors import AudioDecodeError, InvalidArgument, TooLong
from .resample import resample

__all__ = [
    "SAMPLE_RATE",
    "MAX_AUDIO_SECONDS",
    "MIN_AUDIO_SECONDS",
    "Audio",
    "load_audio",
    "decode_bytes",
    "read_wav_bytes",
    "write_wav_bytes",
    "read_wav_info",
    "is_digital_silence",
    "container_kind",
    "check_audio_reference",
]

SAMPLE_RATE = 16000
MAX_AUDIO_SECONDS = 180 * 60  # 180 minutes
MIN_AUDIO_SECONDS = 0.020  # shorter than 20 ms is returned empty with a reason
_URL_PREFIXES = ("http://", "https://", "ftp://", "rtsp://", "rtmp://", "s3://", "gs://", "data:", "file:")


@dataclass
class Audio:
    samples: np.ndarray  # float32, 16 kHz, mono
    source_rate: int
    channels: int
    decoder: str
    warnings: List[dict] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return len(self.samples) / SAMPLE_RATE


def _too_long(seconds: float, limit: float) -> TooLong:
    return TooLong(
        f"audio is {seconds / 60:.1f} minutes long; the limit is {limit / 60:.0f} minutes",
        hint="split the recording into shorter files",
        param="file",
    )


def check_audio_reference(audio: Any) -> None:
    """Cheap checks on a path argument before anything heavy happens (no file IO): links are refused."""
    if isinstance(audio, (str, os.PathLike)):
        s = os.fspath(audio)
        if isinstance(s, bytes):
            s = s.decode("utf-8", "replace")
        if s.strip().lower().startswith(_URL_PREFIXES):
            raise InvalidArgument(
                "Sunbol reads local audio only; it does not download from links",
                hint="download the file first, then pass its path",
                param="audio",
            )


def load_audio(audio: Any, *, max_seconds: float = MAX_AUDIO_SECONDS, sample_rate: Optional[int] = None) -> Audio:
    """Decode ``audio`` (path, bytes, file object, numpy array or (array, rate)) to 16 kHz mono."""
    if isinstance(audio, tuple) and len(audio) == 2 and isinstance(audio[0], np.ndarray):
        return _from_array(audio[0], int(audio[1]), max_seconds)
    if isinstance(audio, np.ndarray):
        return _from_array(audio, int(sample_rate or SAMPLE_RATE), max_seconds)
    if isinstance(audio, (bytes, bytearray, memoryview)):
        return decode_bytes(bytes(audio), max_seconds=max_seconds)
    if isinstance(audio, (str, os.PathLike)):
        s = os.fspath(audio)
        if isinstance(s, bytes):
            s = s.decode("utf-8", "replace")
        if s.strip().lower().startswith(_URL_PREFIXES):
            raise InvalidArgument(
                "Sunbol reads local audio only; it does not download from links",
                hint="download the file first, then pass its path",
                param="audio",
            )
        p = Path(s)
        if not p.exists():
            raise InvalidArgument(f"audio file not found: {s}", hint="check the path", param="audio")
        if p.is_dir():
            raise InvalidArgument(f"{s} is a folder, not an audio file", param="audio")
        size = p.stat().st_size
        # 180 min of 48 kHz stereo 32-bit float is about 4 GB; refuse anything larger outright.
        if size > 4_200_000_000:
            raise _too_long(max_seconds + 1, max_seconds)
        with open(p, "rb") as f:
            data = f.read()
        return decode_bytes(data, max_seconds=max_seconds)
    if hasattr(audio, "read"):
        data = audio.read()
        if isinstance(data, str):
            raise InvalidArgument("open the audio file in binary mode ('rb')", param="audio")
        return decode_bytes(bytes(data), max_seconds=max_seconds)
    raise InvalidArgument(
        f"audio must be a file path, bytes or a numpy array, not {type(audio).__name__}", param="audio"
    )


def _from_array(arr: np.ndarray, rate: int, max_seconds: float) -> Audio:
    a = np.asarray(arr)
    if a.size == 0:
        return Audio(np.zeros(0, np.float32), rate, 1, "array")
    if a.dtype.kind == "c":
        raise InvalidArgument("audio array must be real numbers", param="audio")
    if a.ndim == 2:
        # (n, channels) or (channels, n): channels is the small axis
        if a.shape[0] <= 8 and a.shape[1] > a.shape[0]:
            a = a.T
        channels = a.shape[1]
        a = _to_float(a).mean(axis=1)
    elif a.ndim == 1:
        channels = 1
        a = _to_float(a)
    else:
        raise InvalidArgument("audio array must be 1-D (mono) or 2-D (samples x channels)", param="audio")
    if not np.all(np.isfinite(a)):
        raise AudioDecodeError("audio array contains NaN or infinite values", param="audio")
    if rate <= 0:
        raise InvalidArgument("sample rate must be positive", param="sample_rate")
    if len(a) / rate > max_seconds:
        raise _too_long(len(a) / rate, max_seconds)
    out = a.astype(np.float32, copy=False)
    if rate != SAMPLE_RATE:
        out = resample(out, rate, SAMPLE_RATE)
    return Audio(np.ascontiguousarray(out, dtype=np.float32), rate, channels, "array")


def _to_float(a: np.ndarray) -> np.ndarray:
    if a.dtype.kind == "f":
        return a.astype(np.float32, copy=False)
    if a.dtype.kind == "i":
        return (a.astype(np.float32) / float(2 ** (8 * a.dtype.itemsize - 1))).astype(np.float32)
    if a.dtype.kind == "u":
        half = float(2 ** (8 * a.dtype.itemsize - 1))
        return ((a.astype(np.float32) - half) / half).astype(np.float32)
    if a.dtype.kind == "b":
        return a.astype(np.float32)
    raise InvalidArgument(f"unsupported audio array type {a.dtype}", param="audio")


# --------------------------------------------------------------------------- bytes


def decode_bytes(data: bytes, *, max_seconds: float = MAX_AUDIO_SECONDS) -> Audio:
    if not data:
        raise AudioDecodeError("the audio file is empty", hint="check the upload", param="file")
    errors = []
    if data[:4] in (b"RIFF", b"RF64") and data[8:12] == b"WAVE":
        try:
            samples, rate, ch = read_wav_bytes(data, max_seconds=max_seconds)
            return _finish(samples, rate, ch, "wav", max_seconds)
        except (TooLong, InvalidArgument):
            raise
        except AudioDecodeError as e:
            errors.append(str(e))
    for name, fn in (("soundfile", _decode_soundfile), ("pyav", _decode_av), ("ffmpeg", _decode_ffmpeg)):
        try:
            res = fn(data, max_seconds)
        except TooLong:
            raise
        except _Unavailable:
            continue
        except Exception as e:  # decoder-specific failures
            errors.append(f"{name}: {type(e).__name__}")
            continue
        if res is not None:
            samples, rate, ch = res
            return _finish(samples, rate, ch, name, max_seconds)
    kind = container_kind(data)
    if kind and not _have_av() and not shutil.which("ffmpeg"):
        raise AudioDecodeError(
            f"this looks like an {kind} file, which needs PyAV or ffmpeg to read",
            hint="install sunbol[whisper] (adds PyAV) or the ffmpeg program, or save it as WAV, MP3, FLAC or OGG",
            param="file",
        )
    if errors:
        raise AudioDecodeError(
            "could not read this audio (" + "; ".join(errors[:3]) + ")",
            hint="convert it to WAV, MP3, FLAC or OGG and try again",
            param="file",
        )
    raise AudioDecodeError(
        "could not read this audio format",
        hint="send WAV, MP3, FLAC or OGG audio",
        param="file",
    )


def container_kind(data: bytes) -> Optional[str]:
    """Name of a container soundfile cannot read (M4A/AAC, WebM), from its first bytes; else None."""
    if len(data) >= 8 and data[4:8] == b"ftyp":
        return "M4A/AAC (MP4)"
    if data[:4] == b"\x1a\x45\xdf\xa3":
        return "WebM/Matroska"
    if len(data) >= 2 and data[0] == 0xFF and data[1] in (0xF1, 0xF9):
        return "AAC (ADTS)"
    return None


def _have_av() -> bool:
    import importlib.util
    import sys

    mod = sys.modules.get("av")
    if mod is not None:
        return not getattr(mod, "__sunbol_placeholder__", False)
    return importlib.util.find_spec("av") is not None


def _finish(samples: np.ndarray, rate: int, channels: int, decoder: str, max_seconds: float) -> Audio:
    if rate <= 0:
        raise AudioDecodeError("audio header has a sample rate of 0", param="file")
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    samples = np.asarray(samples, dtype=np.float32)
    dur = len(samples) / rate
    if dur > max_seconds:
        raise _too_long(dur, max_seconds)
    warnings = []
    bad = ~np.isfinite(samples)
    if bad.any():
        n = int(bad.sum())
        samples = np.where(bad, 0.0, samples).astype(np.float32)
        warnings.append({"code": "corrupt_samples", "message": f"{n} damaged samples were replaced with silence"})
    if rate != SAMPLE_RATE:
        samples = resample(samples, rate, SAMPLE_RATE)
    return Audio(np.ascontiguousarray(samples, dtype=np.float32), int(rate), int(channels), decoder, warnings)


class _Unavailable(Exception):
    pass


def read_wav_bytes(data: bytes, *, max_seconds: float = MAX_AUDIO_SECONDS) -> Tuple[np.ndarray, int, int]:
    """Parse a RIFF/WAVE file: PCM 8/16/24/32 and IEEE float 32/64, any channel count."""
    if len(data) < 12:
        raise AudioDecodeError("WAV file is truncated", param="file")
    pos = 12
    fmt = None
    pcm = None
    while pos + 8 <= len(data):
        cid = data[pos:pos + 4]
        (size,) = struct.unpack("<I", data[pos + 4:pos + 8])
        body_start = pos + 8
        if cid == b"fmt ":
            if size < 16 or body_start + 16 > len(data):
                raise AudioDecodeError("WAV format block is damaged", param="file")
            tag, ch, rate, _br, align, bits = struct.unpack("<HHIIHH", data[body_start:body_start + 16])
            if tag == 0xFFFE and size >= 40:  # WAVE_FORMAT_EXTENSIBLE
                tag = struct.unpack("<H", data[body_start + 24:body_start + 26])[0]
            fmt = (tag, ch, rate, align, bits)
        elif cid == b"data":
            end = len(data) if size in (0, 0xFFFFFFFF) else min(len(data), body_start + size)
            pcm = data[body_start:end]
            if fmt is not None:
                break
        pos = body_start + size + (size & 1)
        if size == 0xFFFFFFFF:
            break
    if fmt is None or pcm is None:
        raise AudioDecodeError("WAV file has no audio data", param="file")
    tag, ch, rate, align, bits = fmt
    if ch < 1 or ch > 64:
        raise AudioDecodeError(f"WAV file says it has {ch} channels", param="file")
    if rate < 1000 or rate > 768000:
        raise AudioDecodeError(f"WAV sample rate {rate} Hz is not supported", param="file")
    width = bits // 8
    if width < 1 or bits % 8:
        raise AudioDecodeError(f"{bits}-bit WAV is not supported", param="file")
    frame = width * ch
    n_frames = len(pcm) // frame
    if n_frames / rate > max_seconds:
        raise _too_long(n_frames / rate, max_seconds)
    pcm = pcm[: n_frames * frame]
    if tag == 3:
        if width == 4:
            a = np.frombuffer(pcm, dtype="<f4").astype(np.float32)
        elif width == 8:
            a = np.frombuffer(pcm, dtype="<f8").astype(np.float32)
        else:
            raise AudioDecodeError(f"{bits}-bit float WAV is not supported", param="file")
    elif tag == 1:
        if width == 1:
            a = (np.frombuffer(pcm, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif width == 2:
            a = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        elif width == 3:
            b = np.frombuffer(pcm, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
            v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
            v = np.where(v >= 1 << 23, v - (1 << 24), v)
            a = v.astype(np.float32) / float(1 << 23)
        elif width == 4:
            a = np.frombuffer(pcm, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise AudioDecodeError(f"{bits}-bit WAV is not supported", param="file")
    else:
        raise AudioDecodeError(f"WAV encoding {tag} is not supported", hint="send PCM WAV", param="file")
    if ch > 1:
        a = a.reshape(-1, ch)
    return a, int(rate), int(ch)


def _decode_soundfile(data: bytes, max_seconds: float):
    try:
        import soundfile as sf  # type: ignore
    except Exception:
        raise _Unavailable()
    with sf.SoundFile(io.BytesIO(data)) as f:
        if f.frames > 0 and f.frames / f.samplerate > max_seconds:
            raise _too_long(f.frames / f.samplerate, max_seconds)
        a = f.read(dtype="float32", always_2d=True)
        return a, int(f.samplerate), int(f.channels)


def _decode_av(data: bytes, max_seconds: float):
    if not _have_av():
        raise _Unavailable()
    try:
        import av  # type: ignore
    except Exception:
        raise _Unavailable()
    chunks = []
    total = 0
    rate = None
    channels = 1
    with av.open(io.BytesIO(data), mode="r") as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise AudioDecodeError("this file has no audio track", param="file")
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
        channels = stream.channels or 1
        rate = SAMPLE_RATE
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                arr = out.to_ndarray().reshape(-1)
                chunks.append(arr)
                total += arr.size
                if total / SAMPLE_RATE > max_seconds:
                    raise _too_long(total / SAMPLE_RATE, max_seconds)
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
    a = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
    return a.astype(np.float32), int(rate), int(channels)


def _decode_ffmpeg(data: bytes, max_seconds: float):
    exe = shutil.which("ffmpeg")
    if not exe:
        raise _Unavailable()
    cmd = [
        exe, "-nostdin", "-hide_banner", "-loglevel", "error",
        "-protocol_whitelist", "pipe",
        "-i", "pipe:0",
        "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1",
    ]
    limit_bytes = int((max_seconds + 1) * SAMPLE_RATE * 4)
    try:
        proc = subprocess.run(cmd, input=data, capture_output=True, timeout=600, check=False)
    except subprocess.TimeoutExpired:
        raise AudioDecodeError("decoding took too long", param="file")
    if proc.returncode != 0 or not proc.stdout:
        raise AudioDecodeError("ffmpeg could not read this audio", param="file")
    if len(proc.stdout) > limit_bytes:
        raise _too_long(len(proc.stdout) / 4 / SAMPLE_RATE, max_seconds)
    a = np.frombuffer(proc.stdout[: len(proc.stdout) // 4 * 4], dtype="<f4").astype(np.float32)
    return a, SAMPLE_RATE, 1


def write_wav_bytes(samples: np.ndarray, rate: int = SAMPLE_RATE, *, info: Optional[Dict[str, str]] = None) -> bytes:
    """16-bit PCM mono WAV. ``info`` adds a RIFF LIST/INFO chunk between ``fmt `` and ``data``
    (4-letter ids such as ISFT, ICMT; values UTF-8, NUL-terminated, padded to even length)."""
    x = np.asarray(samples, dtype=np.float32).ravel()
    x = np.clip(np.nan_to_num(x), -1.0, 1.0)
    pcm = (x * 32767.0).round().astype("<i2").tobytes()
    fmt = b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, int(rate), int(rate) * 2, 2, 16)
    lst = b""
    if info:
        body = b"INFO"
        for key, value in info.items():
            k = str(key).encode("ascii")
            if len(k) != 4:
                raise ValueError(f"RIFF INFO ids are 4 letters, not {key!r}")
            v = str(value).encode("utf-8") + b"\x00"
            body += k + struct.pack("<I", len(v)) + v + (b"\x00" if len(v) % 2 else b"")
        lst = b"LIST" + struct.pack("<I", len(body)) + body
    data = b"data" + struct.pack("<I", len(pcm)) + pcm
    riff_body = b"WAVE" + fmt + lst + data
    return b"RIFF" + struct.pack("<I", len(riff_body)) + riff_body


def read_wav_info(data: bytes) -> Dict[str, str]:
    """Read the RIFF LIST/INFO entries of a WAV file (for example the AI-generated mark Sunbol writes:
    ``{"ISFT": "Sunbol <version>", "ICMT": "AI-generated synthetic speech (Sunbol)"}``). Empty if none."""
    out: Dict[str, str] = {}
    if len(data) < 12 or data[:4] not in (b"RIFF", b"RF64") or data[8:12] != b"WAVE":
        return out
    pos = 12
    while pos + 8 <= len(data):
        cid = data[pos:pos + 4]
        (size,) = struct.unpack("<I", data[pos + 4:pos + 8])
        body = data[pos + 8:pos + 8 + size]
        if cid == b"LIST" and body[:4] == b"INFO":
            q = 4
            while q + 8 <= len(body):
                sid = body[q:q + 4]
                (n,) = struct.unpack("<I", body[q + 4:q + 8])
                val = body[q + 8:q + 8 + n]
                try:
                    out[sid.decode("ascii")] = val.split(b"\x00", 1)[0].decode("utf-8")
                except UnicodeDecodeError:
                    pass
                q += 8 + n + (n & 1)
        if cid == b"data" or size == 0xFFFFFFFF:
            break
        pos += 8 + size + (size & 1)
    return out


def is_digital_silence(samples: np.ndarray, threshold: float = 1e-4) -> bool:
    if samples.size == 0:
        return True
    return float(np.max(np.abs(samples))) < threshold
