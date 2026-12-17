"""Derived audio for the speed and edge-jitter runs (cached in the data folder,
hashes recorded in a manifest so a rebuild can be compared)."""
from __future__ import annotations

import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import List

import numpy as np

from ._io import SR, ffmpeg_decode, resample, write_wav


def atempo_chain(factor: float) -> str:
    """ffmpeg atempo filters (each stage kept within 0.5..2.0 for old ffmpeg builds)."""
    if factor <= 0:
        raise ValueError("factor must be > 0")
    stages: List[float] = []
    f = float(factor)
    while f > 2.0:
        stages.append(2.0)
        f /= 2.0
    while f < 0.5:
        stages.append(0.5)
        f /= 0.5
    stages.append(f)
    return ",".join(f"atempo={s:.6g}" for s in stages)


def stretched(src: Path, factor: float) -> np.ndarray:
    """Faster, same pitch (ffmpeg atempo)."""
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg is needed for atempo")
    out = subprocess.run([exe, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(src), "-filter:a",
                          atempo_chain(factor), "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                         check=True, stdout=subprocess.PIPE).stdout
    return np.frombuffer(out, dtype="<i2").astype(np.float32) / 32768.0


def resampled(x: np.ndarray, factor: float) -> np.ndarray:
    """Faster and higher-pitched, like a recording played back at `factor` x."""
    fr = Fraction(factor).limit_denominator(100)
    # treat the samples as recorded at SR*factor and bring them back to SR
    return resample(x, int(SR * fr.numerator), int(SR * fr.denominator)) if fr != 1 else x.copy()


def pad_trim(x: np.ndarray, lead_pad: float = 0.0, tail_pad: float = 0.0, cut_lead: float = 0.0,
             cut_tail: float = 0.0) -> np.ndarray:
    a = int(round(cut_lead * SR))
    b = len(x) - int(round(cut_tail * SR))
    y = x[a:max(a, b)]
    return np.concatenate([np.zeros(int(round(lead_pad * SR)), np.float32), y,
                           np.zeros(int(round(tail_pad * SR)), np.float32)]).astype(np.float32)


def ffmpeg_version() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        return "none"
    out = subprocess.run([exe, "-version"], stdout=subprocess.PIPE, text=True).stdout
    return out.splitlines()[0] if out else "?"


__all__ = ["atempo_chain", "stretched", "resampled", "pad_trim", "ffmpeg_version", "write_wav", "ffmpeg_decode"]
