"""Voice activity detection (Silero VAD, ONNX) and chunking.

Constants (PLAN section 4.3): threshold 0.5, hysteresis release 0.35, minimum
speech 250 ms, minimum silence 300 ms, padding 200 ms. A segment longer than the
engine limit is cut at its longest pause over 98 ms (or, if it has none, at its
least speech-like moment, with a ``forced_split`` warning). Segments are then
packed into chunks up to the engine limit. Audio is never dropped or truncated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "VadSettings",
    "Segment",
    "Chunk",
    "SileroVad",
    "EnergyVad",
    "speech_segments",
    "split_long",
    "pack_chunks",
]

SR = 16000
WINDOW = 512  # 32 ms at 16 kHz
FRAME_S = WINDOW / SR


@dataclass(frozen=True)
class VadSettings:
    threshold: float = 0.5
    neg_threshold: float = 0.35
    min_speech_s: float = 0.250
    min_silence_s: float = 0.300
    pad_s: float = 0.200
    split_pause_s: float = 0.098
    max_gap_in_chunk_s: float = 3.0


@dataclass
class Segment:
    start: int  # samples
    end: int

    @property
    def duration(self) -> float:
        return (self.end - self.start) / SR


@dataclass
class Chunk:
    start: int
    end: int
    segments: List[Segment]
    forced: bool = False

    @property
    def duration(self) -> float:
        return (self.end - self.start) / SR

    @property
    def offset_s(self) -> float:
        return self.start / SR


class SileroVad:
    """Silero VAD v5/v6 ONNX runner (512-sample windows with 64 samples of context)."""

    name = "silero"

    def __init__(self, model_path: str, threads: int = 1) -> None:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.inputs = [i.name for i in self.sess.get_inputs()]

    def probabilities(self, audio: np.ndarray) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float32)
        n = int(np.ceil(len(x) / WINDOW)) if len(x) else 0
        if n == 0:
            return np.zeros(0, np.float32)
        x = np.pad(x, (0, n * WINDOW - len(x)))
        state = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros((1, 64), dtype=np.float32)
        sr = np.array(SR, dtype=np.int64)
        probs = np.empty(n, dtype=np.float32)
        for i in range(n):
            w = x[i * WINDOW:(i + 1) * WINDOW][None, :]
            inp = np.concatenate([context, w], axis=1)
            out, state = self.sess.run(None, {"input": inp, "state": state, "sr": sr})
            probs[i] = float(out.reshape(-1)[0])
            context = w[:, -64:]
        return probs


class EnergyVad:
    """Fallback when the Silero model cannot be loaded: adaptive energy gate (less accurate)."""

    name = "energy"

    def probabilities(self, audio: np.ndarray) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float32)
        n = int(np.ceil(len(x) / WINDOW)) if len(x) else 0
        if n == 0:
            return np.zeros(0, np.float32)
        x = np.pad(x, (0, n * WINDOW - len(x)))
        frames = x.reshape(n, WINDOW)
        e = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-10)
        floor = np.percentile(e, 10)
        p = 1.0 / (1.0 + np.exp(-(e - (max(floor, -70) + 12)) / 2.0))
        p[e < -55] = 0.0
        return p.astype(np.float32)


def speech_segments(probs: np.ndarray, n_samples: int, s: VadSettings = VadSettings()) -> List[Segment]:
    """Hysteresis segmentation of per-window probabilities (Silero-style), padded and merged."""
    min_speech = int(s.min_speech_s * SR)
    min_silence = int(s.min_silence_s * SR)
    pad = int(s.pad_s * SR)
    segs: List[Segment] = []
    triggered = False
    start = 0
    temp_end = 0
    for i, p in enumerate(probs):
        pos = i * WINDOW
        if p >= s.threshold and temp_end:
            temp_end = 0
        if p >= s.threshold and not triggered:
            triggered = True
            start = pos
            continue
        if p < s.neg_threshold and triggered:
            if not temp_end:
                temp_end = pos
            if pos - temp_end < min_silence:
                continue
            if temp_end - start > min_speech:
                segs.append(Segment(start, temp_end))
            triggered = False
            temp_end = 0
    if triggered and n_samples - start > min_speech:
        segs.append(Segment(start, n_samples))
    # pad, clip, merge overlaps
    out: List[Segment] = []
    for sg in segs:
        a = max(0, sg.start - pad)
        b = min(n_samples, sg.end + pad)
        if out and a <= out[-1].end:
            out[-1].end = max(out[-1].end, b)
        else:
            out.append(Segment(a, b))
    return out


def _pauses(probs: np.ndarray, a: int, b: int, s: VadSettings) -> List[Tuple[int, int]]:
    """(start, end) in samples of runs of windows below the release threshold within [a, b)."""
    wa, wb = a // WINDOW, min(len(probs), (b + WINDOW - 1) // WINDOW)
    res = []
    run = None
    for w in range(wa, wb):
        if probs[w] < s.neg_threshold:
            if run is None:
                run = w
        else:
            if run is not None:
                res.append((run * WINDOW, w * WINDOW))
                run = None
    if run is not None:
        res.append((run * WINDOW, wb * WINDOW))
    return res


def split_long(seg: Segment, probs: np.ndarray, limit_s: float, s: VadSettings = VadSettings()) -> Tuple[List[Segment], bool]:
    """Recursively cut a segment longer than ``limit_s`` at its longest pause (>98 ms)."""
    limit = int(limit_s * SR)
    if seg.end - seg.start <= limit:
        return [seg], False
    min_pause = int(s.split_pause_s * SR)
    margin = int(0.5 * SR)
    candidates = [
        (pe - ps, ps, pe) for ps, pe in _pauses(probs, seg.start + margin, seg.end - margin, s) if pe - ps >= min_pause
    ]
    forced = False
    if candidates:
        # prefer the longest pause; ties go to the one nearest the middle
        mid = (seg.start + seg.end) // 2
        candidates.sort(key=lambda c: (-c[0], abs((c[1] + c[2]) // 2 - mid)))
        _, ps, pe = candidates[0]
        cut = (ps + pe) // 2
    else:
        forced = True
        wa, wb = (seg.start + margin) // WINDOW, max((seg.start + margin) // WINDOW + 1, (seg.end - margin) // WINDOW)
        window = probs[wa:wb] if wb <= len(probs) else probs[wa:]
        cut = (wa + int(np.argmin(window))) * WINDOW + WINDOW // 2 if window.size else (seg.start + seg.end) // 2
    cut = min(max(cut, seg.start + 1), seg.end - 1)
    left, f1 = split_long(Segment(seg.start, cut), probs, limit_s, s)
    right, f2 = split_long(Segment(cut, seg.end), probs, limit_s, s)
    return left + right, forced or f1 or f2


def pack_chunks(segments: Sequence[Segment], probs: np.ndarray, limit_s: float, s: VadSettings = VadSettings()) -> List[Chunk]:
    """Split over-long segments, then pack neighbours into chunks no longer than ``limit_s``."""
    pieces: List[Tuple[Segment, bool]] = []
    for sg in segments:
        parts, forced = split_long(sg, probs, limit_s, s)
        pieces.extend((p, forced) for p in parts)
    limit = int(limit_s * SR)
    max_gap = int(s.max_gap_in_chunk_s * SR)
    chunks: List[Chunk] = []
    for sg, forced in pieces:
        if chunks:
            c = chunks[-1]
            if sg.start - c.end <= max_gap and sg.end - c.start <= limit:
                c.end = sg.end
                c.segments.append(sg)
                c.forced = c.forced or forced
                continue
        chunks.append(Chunk(sg.start, sg.end, [sg], forced))
    return chunks
