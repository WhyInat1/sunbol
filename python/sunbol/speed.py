"""Sped-up audio: argument checks and undoing a known speed-up.

``speed`` says how much the recording was sped up: "off" (the default) or a
number from 1 to 10 (2 means the audio was saved at 2x). ``speed_kind`` says
how it was sped up:

* ``"stretched"``: tempo change that keeps the pitch (for example ffmpeg atempo,
  or a phone's 2x playback saved to a file). Undone with a pitch-keeping
  time stretch.
* ``"resampled"``: played faster like a tape, which also raises the pitch.
  Undone exactly by reading the samples at a lower rate.
* ``"auto"``: guess between the two from the voice pitch. A naturally
  high-pitched (cartoon-like) voice can be mistaken for a resampled one; pass
  ``"resampled"`` or ``"stretched"`` when you know.

Letting Sunbol find the speed by itself is withdrawn in v0.1 (see M1 below).
The check runs before any audio is read, any model is loaded or downloaded,
and before anything is queued.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple, Union

import numpy as np

from .errors import InvalidArgument

__all__ = [
    "SPEED_AUTO_MESSAGE",
    "SPEED_AUTO_HINT",
    "SPEED_KINDS",
    "SpeedSetting",
    "parse_speed",
    "parse_speed_kind",
    "is_withdrawn_auto",
    "undo_speed",
    "time_stretch",
    "resample_slowdown",
    "estimate_pitch_hz",
]

# Exact public wording (v0.1 spec section 3). Do not edit without a maintainer decision.
SPEED_AUTO_MESSAGE = (
    'speed "auto" (Sunbol finding the speed by itself) is not in this version, because it is not yet '
    "reliable on noisy recordings. If you know how much the audio was sped up, pass that number "
    "instead, from 1 to 10: for example 2 for a recording saved at 2x"
)
SPEED_AUTO_HINT = "pass a number such as 2, or leave speed off"

SPEED_KINDS = ("auto", "stretched", "resampled")
_WITHDRAWN = "auto"
MIN_SPEED = 1.0
MAX_SPEED = 10.0

# Above this median pitch a voice is treated as "resampled" by speed_kind auto.
_RESAMPLED_PITCH_HZ = 290.0


@dataclass(frozen=True)
class SpeedSetting:
    value: Optional[float]  # None when off
    kind: str  # auto | stretched | resampled (what the caller asked for)
    source: str  # "caller" | "off" | "estimate" (evaluation only)

    @property
    def active(self) -> bool:
        return self.value is not None and self.value > 1.0 + 1e-9

    def as_dict(self, resolved_kind: Optional[str] = None) -> dict:
        return {
            "value": self.value,
            "kind": resolved_kind or self.kind,
            "source": self.source,
        }


def is_withdrawn_auto(value: object) -> bool:
    """True for "auto" in any case and with any spaces ("AUTO", " Auto ", "a u t o")."""
    if isinstance(value, (bytes, bytearray)):
        try:
            value = value.decode("utf-8", "replace")
        except Exception:  # pragma: no cover
            return False
    if not isinstance(value, str):
        return False
    return "".join(value.split()).lower() == _WITHDRAWN


def withdrawn_error() -> InvalidArgument:
    return InvalidArgument(SPEED_AUTO_MESSAGE, hint=SPEED_AUTO_HINT, param="speed")


def parse_speed(value: object, *, allow_auto: bool = False) -> Union[None, float, str]:
    """Validate ``speed``. Returns None for off, a float in [1, 10], or "auto" (eval only).

    Raises InvalidArgument with the exact M1/H1 text for "auto" unless
    ``allow_auto`` (the private evaluation switch) is set.
    """
    if is_withdrawn_auto(value):
        if allow_auto:
            return _WITHDRAWN
        raise withdrawn_error()
    if value is None:
        return None
    if isinstance(value, bool):
        raise _bad_speed(value)
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8", "replace")
    if isinstance(value, str):
        s = value.strip().lower()
        if s in ("", "off", "none", "1x"):
            return None if s != "1x" else 1.0
        if s.endswith("x"):
            s = s[:-1].strip()
        try:
            num = float(s)
        except ValueError:
            raise _bad_speed(value) from None
    elif isinstance(value, (int, float, np.integer, np.floating)):
        num = float(value)
    else:
        raise _bad_speed(value)
    if not math.isfinite(num) or num < MIN_SPEED or num > MAX_SPEED:
        raise _bad_speed(value)
    return num


def _bad_speed(value: object) -> InvalidArgument:
    return InvalidArgument(
        f"speed must be \"off\" or a number from 1 to 10, not {value!r}",
        hint=SPEED_AUTO_HINT,
        param="speed",
    )


def parse_speed_kind(value: object) -> str:
    if value is None:
        return "auto"
    if not isinstance(value, str):
        raise InvalidArgument(
            f"speed_kind must be one of auto, stretched, resampled, not {value!r}", param="speed_kind"
        )
    s = value.strip().lower()
    aliases = {"atempo": "stretched", "tempo": "stretched", "stretch": "stretched", "resample": "resampled",
               "pitch": "resampled", "": "auto"}
    s = aliases.get(s, s)
    if s not in SPEED_KINDS:
        raise InvalidArgument(
            f"speed_kind must be one of auto, stretched, resampled, not {value!r}",
            hint="use \"resampled\" if the voice also sounds higher, else \"stretched\"",
            param="speed_kind",
        )
    return s


def make_setting(speed: object, speed_kind: object, *, allow_auto: bool = False) -> Tuple[SpeedSetting, Union[None, float, str]]:
    parsed = parse_speed(speed, allow_auto=allow_auto)
    kind = parse_speed_kind(speed_kind)
    if parsed is None:
        return SpeedSetting(None, kind, "off"), None
    if parsed == _WITHDRAWN:
        return SpeedSetting(None, kind, "estimate"), parsed
    return SpeedSetting(float(parsed), kind, "caller"), parsed


# --------------------------------------------------------------------------- DSP


def resample_slowdown(audio: np.ndarray, factor: float) -> np.ndarray:
    """Undo a tape-style (resampled) speed-up by ``factor``: output is factor x longer."""
    from .resample import resample

    if factor <= 1.0 + 1e-9:
        return audio.astype(np.float32, copy=False)
    # The samples were produced at 16 kHz from audio that ran ``factor`` times too fast:
    # treat them as recorded at 16000/factor Hz and convert back to 16000 Hz.
    src = 16000.0 / factor
    return resample(audio, src, 16000)


def time_stretch(audio: np.ndarray, factor: float, sr: int = 16000) -> np.ndarray:
    """Pitch-keeping slow-down by ``factor`` (WSOLA). Output length ~= len * factor."""
    x = np.asarray(audio, dtype=np.float32)
    if factor <= 1.0 + 1e-9 or x.size == 0:
        return x.copy()
    win = int(0.040 * sr)  # 40 ms frames
    hop_out = win // 2
    hop_in = hop_out / factor
    tol = int(0.012 * sr)  # search +-12 ms for the best overlap
    window = np.hanning(win).astype(np.float32)
    n_out = int(math.ceil(len(x) * factor)) + win
    out = np.zeros(n_out + win, dtype=np.float32)
    norm = np.zeros(n_out + win, dtype=np.float32)
    xp = np.concatenate([np.zeros(tol, np.float32), x, np.zeros(win + tol * 2, np.float32)])
    prev = None
    pos_out = 0
    k = 0
    while True:
        nominal = int(round(k * hop_in)) + tol
        if nominal - tol >= len(x):
            break
        if prev is None:
            start = nominal
        else:
            lo = max(0, nominal - tol)
            hi = min(len(xp) - win, nominal + tol)
            if hi <= lo:
                start = nominal
            else:
                seg = xp[lo:hi + win]
                # cross-correlate the natural continuation with candidate frames
                ref = prev
                corr = np.correlate(seg, ref, mode="valid")[: hi - lo + 1]
                start = lo + int(np.argmax(corr)) if corr.size else nominal
        frame = xp[start:start + win]
        if frame.size < win:
            frame = np.pad(frame, (0, win - frame.size))
        if pos_out + win > out.size:
            break
        out[pos_out:pos_out + win] += frame * window
        norm[pos_out:pos_out + win] += window
        prev = xp[start + hop_out:start + hop_out + win]
        if prev.size < win:
            prev = np.pad(prev, (0, win - prev.size))
        pos_out += hop_out
        k += 1
    nz = norm > 1e-3
    out[nz] /= norm[nz]
    target = int(round(len(x) * factor))
    return out[:target].astype(np.float32)


def estimate_pitch_hz(audio: np.ndarray, sr: int = 16000) -> Optional[float]:
    """Median F0 of voiced frames by autocorrelation. None when nothing is voiced."""
    x = np.asarray(audio, dtype=np.float32)
    if x.size < sr // 10:
        return None
    frame = int(0.04 * sr)
    hop = int(0.02 * sr)
    fmin, fmax = 60.0, 1000.0
    lag_min, lag_max = int(sr / fmax), int(sr / fmin)
    energies = []
    f0s = []
    n = 1 + (len(x) - frame) // hop
    if n <= 0:
        return None
    rms_all = float(np.sqrt(np.mean(x * x)) + 1e-9)
    for i in range(n):
        f = x[i * hop:i * hop + frame]
        f = f - f.mean()
        e = float(np.sqrt(np.mean(f * f)))
        energies.append(e)
        if e < 0.5 * rms_all:
            continue
        ac = np.correlate(f, f, mode="full")[frame - 1:]
        if ac[0] <= 0:
            continue
        seg = ac[lag_min:min(lag_max, len(ac) - 1)]
        if seg.size == 0:
            continue
        lag = int(np.argmax(seg)) + lag_min
        if ac[lag] / ac[0] < 0.45:
            continue
        f0s.append(sr / lag)
    if len(f0s) < 3:
        return None
    return float(np.median(f0s))


def resolve_kind(audio: np.ndarray, setting: SpeedSetting) -> str:
    if setting.kind != "auto":
        return setting.kind
    pitch = estimate_pitch_hz(audio)
    if pitch is not None and pitch >= _RESAMPLED_PITCH_HZ:
        return "resampled"
    return "stretched"


def undo_speed(audio: np.ndarray, setting: SpeedSetting) -> Tuple[np.ndarray, Optional[str]]:
    """Slow the audio back to natural speed. Returns (audio, resolved kind)."""
    if not setting.active:
        return audio, None
    kind = resolve_kind(audio, setting)
    if kind == "resampled":
        return resample_slowdown(audio, float(setting.value)), kind
    return time_stretch(audio, float(setting.value)), kind


def estimate_speed(audio: np.ndarray, sr: int = 16000) -> float:
    """Evaluation-only rough speed estimate from the syllable rate (not public in v0.1).

    Counts peaks of the 2-8 Hz band of the energy envelope and divides by a typical
    natural rate of 4.5 syllables per second. Clamped to [1, 10].
    """
    x = np.asarray(audio, dtype=np.float32)
    if x.size < sr // 2:
        return 1.0
    hop = sr // 100
    n = len(x) // hop
    env = np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    env = env - env.mean()
    spec = np.fft.rfft(env * np.hanning(len(env)))
    freqs = np.fft.rfftfreq(len(env), d=1 / 100.0)
    band = (freqs >= 2.0) & (freqs <= 40.0)
    if not band.any():
        return 1.0
    peak = float(freqs[band][int(np.argmax(np.abs(spec[band])))])
    return float(min(MAX_SPEED, max(MIN_SPEED, peak / 4.5)))
