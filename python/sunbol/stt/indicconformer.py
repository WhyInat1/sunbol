"""IndicConformer-600M multilingual (CTC) on onnxruntime with a numpy front end.

The front end reproduces the model's NeMo preprocessor exactly: its window and
mel filterbank are read as raw float32 bytes out of ``assets/preprocessor.ts``
with ``zipfile`` (the TorchScript file is never loaded or executed). If those
bytes are missing, equivalent constants are computed (Hann window, Slaney mel).

Language identification: one CTC pass over the full 22-language vocabulary;
each speech frame votes for the language whose token wins it. Decoding then
uses that language's 257-entry slice (256 tokens + blank).
"""

from __future__ import annotations

import json
import os
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..errors import CorruptModel, InvalidArgument

__all__ = ["FrontEnd", "IndicConformer", "ctc_greedy", "language_votes", "encoded_length", "subsampling_factor", "HOP_S"]

SR = 16000
HOP = 160
WIN = 400
NFFT = 512
NMELS = 80
PREEMPH = 0.97
LOG_GUARD = 5.960464477539063e-08
STD_EPS = 1e-05
HOP_S = HOP / SR  # one feature frame: 10 ms
# Encoder time subsampling factors Sunbol accepts. The factor is never assumed: it is measured from the
# model's own reported output length when the model loads (see subsampling_factor), and checked on every call.
SUBSAMPLING_CANDIDATES = (4, 8)
PROBE_FRAMES = SR // HOP + 1  # 1.00 s of audio = 101 feature frames


def encoded_length(T: int, factor: int) -> int:
    """Encoder output length for ``T`` feature frames (NeMo striding pre-encoder).

    Each stride-2 stage (kernel 3, padding 1) maps L to (L + 2 - 3) // 2 + 1; a factor of 2**k has k stages.
    """
    if factor < 1 or factor & (factor - 1):
        raise ValueError(f"subsampling factor must be a power of 2, not {factor}")
    L = int(T)
    for _ in range(factor.bit_length() - 1):
        L = (L + 2 - 3) // 2 + 1
    return L


def subsampling_factor(probe_length: int, T: int = PROBE_FRAMES) -> int:
    """The factor f in SUBSAMPLING_CANDIDATES whose encoded_length(T, f) equals the model's reported length."""
    for f in SUBSAMPLING_CANDIDATES:
        if encoded_length(T, f) == int(probe_length):
            return f
    raise CorruptModel("IndicConformer encoder has an unexpected time subsampling")


class FrontEnd:
    def __init__(self, window: Optional[np.ndarray] = None, fbank: Optional[np.ndarray] = None) -> None:
        if window is None:
            n = np.arange(WIN)
            window = (0.5 - 0.5 * np.cos(2 * np.pi * n / (WIN - 1))).astype(np.float32)  # periodic=False
        if fbank is None:
            fbank = slaney_mel(NFFT, NMELS, SR)
        self.window = np.asarray(window, np.float64).reshape(WIN)
        self.fbank = np.asarray(fbank, np.float64).reshape(NFFT // 2 + 1, NMELS)
        left = (NFFT - WIN) // 2
        self.win512 = np.zeros(NFFT)
        self.win512[left:left + WIN] = self.window

    @classmethod
    def from_torchscript_bytes(cls, path: Path) -> "FrontEnd":
        """Read constants 3 (window, 400 floats) and 4 (filterbank 257x80) as raw bytes."""
        with zipfile.ZipFile(path) as z:
            names = {n.rsplit("/", 1)[-1]: n for n in z.namelist() if "/constants/" in n}
            w = np.frombuffer(z.read(names["3"]), dtype="<f4")
            fb = np.frombuffer(z.read(names["4"]), dtype="<f4")
        if w.size != WIN or fb.size != (NFFT // 2 + 1) * NMELS:
            raise CorruptModel("IndicConformer preprocessor constants have unexpected sizes")
        return cls(w.copy(), fb.reshape(NFFT // 2 + 1, NMELS).copy())

    def __call__(self, audio: np.ndarray) -> Tuple[np.ndarray, int]:
        """Return (features [80, T] float32, T)."""
        x = np.asarray(audio, dtype=np.float64)
        n = len(x)
        T = n // HOP + 1
        y = np.empty_like(x)
        if n:
            y[0] = x[0]
            y[1:] = x[1:] - PREEMPH * x[:-1]
        pad = NFFT // 2
        if n > pad:
            yp = np.pad(y, (pad, pad), mode="reflect")
        else:  # torch reflect needs n > pad; fall back to constant for tiny inputs
            yp = np.pad(y, (pad, pad))
        frames = np.lib.stride_tricks.sliding_window_view(yp, NFFT)[::HOP][:T]
        spec = np.fft.rfft(frames * self.win512, n=NFFT, axis=1)
        power = spec.real ** 2 + spec.imag ** 2
        mel = power @ self.fbank  # [T, 80]
        feats = np.log(mel + LOG_GUARD).T  # [80, T]
        mean = feats.mean(axis=1, keepdims=True)
        diff = feats - mean
        denom = max(T - 1, 1)
        var = np.maximum((diff ** 2).sum(axis=1, keepdims=True) / denom, LOG_GUARD)
        out = diff / (np.sqrt(var) + STD_EPS)
        return out.astype(np.float32), T


def slaney_mel(n_fft: int, n_mels: int, sr: int, fmin: float = 0.0, fmax: Optional[float] = None) -> np.ndarray:
    """librosa.filters.mel(htk=False, norm='slaney') re-implemented. Returns [n_fft//2+1, n_mels]."""
    fmax = fmax or sr / 2

    def hz_to_mel(f):
        f = np.asarray(f, dtype=np.float64)
        f_sp = 200.0 / 3
        mels = f / f_sp
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = np.log(6.4) / 27.0
        return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) / logstep, mels)

    def mel_to_hz(m):
        m = np.asarray(m, dtype=np.float64)
        f_sp = 200.0 / 3
        freqs = f_sp * m
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = np.log(6.4) / 27.0
        return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), freqs)

    fftfreqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    mel_f = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fftfreqs[None, :]
    weights = np.zeros((n_mels, len(fftfreqs)))
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0, np.minimum(lower, upper))
    enorm = 2.0 / (mel_f[2:n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, None]
    return weights.T.astype(np.float32)


def log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = x.max(axis=axis, keepdims=True)
    y = x - m
    return y - np.log(np.exp(y).sum(axis=axis, keepdims=True))


@dataclass
class CtcWord:
    text: str
    start_frame: int
    end_frame: int
    confidence: float


def ctc_greedy(logp: np.ndarray, vocab: Sequence[str], blank: int) -> Tuple[str, List[CtcWord], float]:
    """Greedy CTC with word timings (frames) and confidences (mean max prob of tokens)."""
    ids = logp.argmax(axis=1)
    probs = np.exp(logp.max(axis=1))
    words: List[CtcWord] = []
    cur = None
    prev = -1
    token_probs: List[float] = []
    for t, i in enumerate(ids):
        i = int(i)
        if i == prev:
            if i != blank and cur is not None:
                cur.end_frame = t + 1
            continue
        prev = i
        if i == blank:
            continue
        piece = vocab[i] if i < len(vocab) else ""
        if piece in ("<unk>", "<pad>", "<s>", "</s>", "|"):
            continue
        token_probs.append(float(probs[t]))
        starts = piece.startswith("▁")
        piece = piece.replace("▁", "")
        if starts or cur is None:
            if cur is not None and cur.text:
                words.append(cur)
            cur = CtcWord(piece, t, t + 1, float(probs[t]))
            cur._n = 1  # type: ignore[attr-defined]
        else:
            cur.text += piece
            cur.end_frame = t + 1
            n = getattr(cur, "_n", 1)
            cur.confidence = (cur.confidence * n + float(probs[t])) / (n + 1)
            cur._n = n + 1  # type: ignore[attr-defined]
    if cur is not None and cur.text:
        words.append(cur)
    text = " ".join(w.text for w in words)
    conf = float(np.mean(token_probs)) if token_probs else 0.0
    return text, words, conf


def language_votes(logits: np.ndarray, token_lang: np.ndarray, blank: int, n_langs: int) -> np.ndarray:
    """Count, per language, the frames whose best non-blank token belongs to it."""
    best = logits.argmax(axis=1)
    keep = best != blank
    if not keep.any():
        return np.zeros(n_langs)
    langs = token_lang[best[keep]]
    langs = langs[langs >= 0]
    return np.bincount(langs, minlength=n_langs).astype(np.float64)


class IndicConformer:
    name = "indicconformer"
    max_chunk_s = 25.0

    def __init__(self, model_dir: Path, threads: Optional[int] = None) -> None:
        import onnxruntime as ort

        assets = Path(model_dir) / "assets"
        try:
            self.vocab: Dict[str, List[str]] = json.loads((assets / "vocab.json").read_text("utf-8"))
            masks = json.loads((assets / "language_masks.json").read_text("utf-8"))
        except (OSError, ValueError) as e:
            raise CorruptModel(f"IndicConformer files are unreadable: {e}") from None
        self.languages = list(masks.keys())
        self.masks = {k: np.asarray(v, dtype=bool) for k, v in masks.items()}
        self.n_vocab = len(next(iter(self.masks.values())))
        self.global_blank = self.n_vocab - 1
        self.token_lang = np.full(self.n_vocab, -1, dtype=np.int64)
        self.mask_index: Dict[str, np.ndarray] = {}
        for li, lang in enumerate(self.languages):
            idx = np.nonzero(self.masks[lang])[0]
            self.mask_index[lang] = idx
            for j in idx:
                if j != self.global_blank:
                    self.token_lang[j] = li
        self.blank = 256  # blank inside each 257-entry language slice
        pre = assets / "preprocessor.ts"
        self.front = FrontEnd.from_torchscript_bytes(pre) if pre.exists() else FrontEnd()
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads or max(1, min(4, os.cpu_count() or 1))
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Only files pinned by size and SHA-256 in data/models.json are loaded here.
        enc = assets / "encoder.onnx"
        providers = ["CPUExecutionProvider"]
        self.encoder = ort.InferenceSession(str(enc), sess_options=so, providers=providers)
        self.ctc = ort.InferenceSession(str(assets / "ctc_decoder.onnx"), sess_options=so, providers=providers)
        self.encoder_path = enc
        self._measure_time_scale()

    def _measure_time_scale(self) -> None:
        """Word times need the encoder frame length. Measure it from the model (1.00 s of zeros), never assume it."""
        self.subsampling = subsampling_factor(self._encoded_frames(np.zeros((NMELS, PROBE_FRAMES), np.float32)))
        self.frame_s = HOP_S * self.subsampling

    def _encoded_frames(self, feats: np.ndarray) -> int:
        _out, lens = self.encoder.run(
            ["outputs", "encoded_lengths"],
            {"audio_signal": feats[None, :, :], "length": np.array([feats.shape[1]], dtype=np.int64)},
        )
        return int(lens[0])

    # -- core passes
    def logits(self, audio: np.ndarray) -> np.ndarray:
        """Full-vocabulary CTC log-probs [T', 5633] for one chunk."""
        feats, T = self.front(audio)
        out, lens = self.encoder.run(
            ["outputs", "encoded_lengths"],
            {"audio_signal": feats[None, :, :], "length": np.array([T], dtype=np.int64)},
        )
        n = int(lens[0])
        if n != encoded_length(T, self.subsampling):
            # a swapped model must never silently change the time scale of word timestamps
            raise CorruptModel("IndicConformer encoder output length does not match its time subsampling")
        lp = self.ctc.run(["logprobs"], {"encoder_output": out})[0][0]
        return lp[:n]

    def decode(self, logits: np.ndarray, language: str) -> Tuple[str, List[CtcWord], float]:
        if language not in self.mask_index:
            raise InvalidArgument(f"IndicConformer does not support \"{language}\"", param="language")
        sl = logits[:, self.mask_index[language]]
        lp = log_softmax(sl, axis=1)
        return ctc_greedy(lp, self.vocab[language], self.blank)

    def language_scores(self, logits: np.ndarray) -> Tuple[Dict[str, float], int]:
        """Mean best-token log-probability over speech frames, per language slice; and the frame count."""
        best = logits.argmax(axis=1)
        speech = best != self.global_blank
        n = int(speech.sum())
        if n == 0:
            return {lang: -9.0 for lang in self.languages}, 0
        sel = logits[speech]
        out = {}
        for lang in self.languages:
            lp = log_softmax(sel[:, self.mask_index[lang]], axis=1)
            out[lang] = float(lp.max(axis=1).mean())
        return out, n

    def votes(self, logits: np.ndarray, allowed: Optional[Sequence[str]] = None) -> Dict[str, float]:
        v = language_votes(logits, self.token_lang, self.global_blank, len(self.languages))
        out = {lang: float(v[i]) for i, lang in enumerate(self.languages)}
        if allowed:
            out = {k: c for k, c in out.items() if k in allowed}
        return out
