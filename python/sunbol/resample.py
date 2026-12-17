"""One resampler for the whole engine: polyphase windowed-sinc (Kaiser), numpy only.

Rational ratios (48k->16k, 44.1k->16k, 8k->16k ...) use an exact polyphase filter;
any other ratio is approximated by the nearest rational with a denominator
<= 1000. ``StreamResampler`` keeps the filter history and fractional phase so
chunked output equals whole-buffer output.
"""

from __future__ import annotations

import math
from fractions import Fraction
from functools import lru_cache
from typing import Tuple

import numpy as np

__all__ = ["resample", "StreamResampler", "ratio"]

_HALF_TAPS = 16  # zero crossings on each side of the sinc, at the lower rate
_BETA = 8.6  # Kaiser beta: about 80 dB stop band


def ratio(src_rate: float, dst_rate: float) -> Tuple[int, int]:
    fr = Fraction(float(dst_rate) / float(src_rate)).limit_denominator(1000)
    if fr.numerator == 0:
        raise ValueError("bad resampling ratio")
    return fr.numerator, fr.denominator  # up, down


@lru_cache(maxsize=16)
def _design(up: int, down: int) -> Tuple[np.ndarray, int, int]:
    """Prototype low-pass at rate src*up, cut-off at the lower Nyquist. Returns (h, taps_per_phase)."""
    cutoff = 0.5 / max(up, down)  # cycles per sample at the up-sampled rate
    cutoff *= 0.94  # leave a transition band below Nyquist
    half = _HALF_TAPS * max(up, down)
    n = np.arange(-half, half + 1, dtype=np.float64)
    h = 2 * cutoff * np.sinc(2 * cutoff * n)
    h *= np.kaiser(len(n), _BETA)
    h *= up / h.sum()
    # pad so that the length is a multiple of up
    pad = (-len(h)) % up
    h = np.concatenate([h, np.zeros(pad)])
    taps = len(h) // up
    return h.astype(np.float64), taps, half


def resample(x: np.ndarray, src_rate: float, dst_rate: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 1:
        raise ValueError("resample expects mono audio")
    if abs(float(src_rate) - float(dst_rate)) < 1e-9 or x.size == 0:
        return x.copy()
    r = StreamResampler(src_rate, dst_rate)
    out = r.process(x, final=True)
    expected = int(round(len(x) * r.up / r.down))
    if len(out) > expected:
        out = out[:expected]
    elif len(out) < expected:
        out = np.pad(out, (0, expected - len(out)))
    return out


class StreamResampler:
    """Stateful resampler: feed chunks of any size, get the same samples as one call."""

    def __init__(self, src_rate: float, dst_rate: float) -> None:
        self.up, self.down = ratio(src_rate, dst_rate)
        self.h, self.taps, center = _design(self.up, self.down)
        # phase-major filter bank: bank[p, j] = h[p + j*up]
        self.bank = self.h.reshape(self.taps, self.up).T[:, ::-1].copy()
        self.delay = int(center)  # group delay at the up-sampled rate
        self._buf = np.zeros(0, dtype=np.float64)
        self._consumed = 0  # absolute index of _buf[0]
        self._m = 0  # next output index
        self._n_in = 0
        self._started = False

    def _out_position(self, m: int) -> float:
        # position of output m on the up-sampled grid, delay compensated
        return m * self.down + self.delay

    def process(self, chunk: np.ndarray, final: bool = False) -> np.ndarray:
        chunk = np.asarray(chunk, dtype=np.float64).ravel()
        self._buf = np.concatenate([self._buf, chunk])
        self._n_in += chunk.size
        total_out = int(math.floor(self._n_in * self.up / self.down)) if final else None
        outs = []
        # output m needs input samples up to index floor(pos/up) (inclusive) where
        # pos = m*down + delay; and taps back to floor(pos/up) - taps + 1.
        while True:
            m = self._m
            if total_out is not None and m >= total_out:
                break
            # compute how many outputs are possible in a block
            if final:
                last_m = total_out - 1
            else:
                # largest m with ceil-index available: idx = floor((m*down+delay)/up) < n_in
                last_m = int(math.floor(((self._n_in - 1) * self.up - self.delay) / self.down))
            if last_m < m:
                break
            last_m = min(last_m, m + 65536)
            ms = np.arange(m, last_m + 1, dtype=np.int64)
            pos = ms * self.down + self.delay
            base = pos // self.up  # newest input index used
            phase = pos % self.up
            j = np.arange(self.taps, dtype=np.int64)
            idx = base[:, None] - (self.taps - 1) + j[None, :] - self._consumed
            valid = (idx >= 0) & (idx < self._buf.size)
            vals = np.where(valid, self._buf[np.clip(idx, 0, max(self._buf.size - 1, 0))] if self._buf.size else 0.0, 0.0)
            coeffs = self.bank[phase]
            outs.append(np.sum(vals * coeffs, axis=1))
            self._m = last_m + 1
        # drop input no longer needed
        if not final:
            next_pos = self._m * self.down + self.delay
            keep_from = next_pos // self.up - (self.taps - 1)
            drop = keep_from - self._consumed
            if drop > 0:
                drop = min(drop, self._buf.size)
                self._buf = self._buf[drop:]
                self._consumed += drop
        if not outs:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(outs).astype(np.float32)
