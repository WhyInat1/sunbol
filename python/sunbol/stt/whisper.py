"""English speech-to-text and the English-vs-Indian check, with faster-whisper (CTranslate2).

Models are always loaded from a hash-checked local folder (never by name, so
faster-whisper's own download path never runs).
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..errors import ModelUnavailable

__all__ = ["WhisperEngine", "whisper_available", "INDIC_WHISPER_CODES", "english_probability", "keep_segment",
           "assemble_segments"]

# Languages Whisper knows that matter for the English-vs-Indian gate.
INDIC_WHISPER_CODES = ("hi", "bn", "ta", "te", "mr", "gu", "kn", "ml", "pa", "ur", "ne", "as", "sa", "sd")


class _AvPlaceholder(types.ModuleType):
    """Stand-in for PyAV while faster-whisper is imported (it runs ``import av`` at module level).

    Sunbol always passes decoded numpy audio to Whisper, so faster-whisper never calls PyAV. Used only
    when PyAV is not installed, and removed from ``sys.modules`` right after the import.
    """

    __sunbol_placeholder__ = True

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        raise RuntimeError("PyAV is not installed; Sunbol passes decoded audio to Whisper")


def _import_faster_whisper():
    """Import faster_whisper; works without PyAV (Sunbol's own images leave PyAV out)."""
    if "faster_whisper" in sys.modules:
        return sys.modules["faster_whisper"]
    placed = False
    if "av" not in sys.modules and importlib.util.find_spec("av") is None:
        sys.modules["av"] = _AvPlaceholder("av")
        placed = True
    try:
        import faster_whisper

        return faster_whisper
    finally:
        if placed and getattr(sys.modules.get("av"), "__sunbol_placeholder__", False):
            del sys.modules["av"]


def whisper_available() -> bool:
    try:
        if importlib.util.find_spec("faster_whisper") is None:
            return False
        _import_faster_whisper()
        return True
    except Exception:
        return False


def english_probability(all_probs: Sequence[Tuple[str, float]], candidates: Sequence[str] = INDIC_WHISPER_CODES) -> float:
    """P(en) renormalised over English plus the Indian candidates."""
    probs = dict(all_probs)
    pool = {"en": probs.get("en", 0.0)}
    for c in candidates:
        pool[c] = probs.get(c, 0.0)
    tot = sum(pool.values())
    if tot <= 0:
        return 0.0
    return pool["en"] / tot


@dataclass
class WhisperWord:
    text: str
    start: float
    end: float
    confidence: float


class WhisperEngine:
    name = "whisper"
    max_chunk_s = 30.0

    def __init__(self, model_dir: Path, threads: Optional[int] = None, compute_type: str = "int8") -> None:
        try:
            WhisperModel = _import_faster_whisper().WhisperModel
        except Exception as e:  # pragma: no cover - depends on the install
            raise ModelUnavailable(
                "English speech-to-text needs the Whisper engine",
                hint="pip install \"sunbol[whisper]\"",
                param="language",
            ) from e
        if not Path(model_dir).is_dir():
            raise ModelUnavailable(f"Whisper model folder not found: {model_dir}", param="model")
        self.model = WhisperModel(
            str(model_dir),
            device="cpu",
            compute_type=compute_type,
            cpu_threads=threads or max(1, min(4, os.cpu_count() or 1)),
            num_workers=1,
            local_files_only=True,
        )

    def detect(self, audio: np.ndarray) -> Tuple[str, float, List[Tuple[str, float]]]:
        seg = np.asarray(audio[: 30 * 16000], dtype=np.float32)
        lang, prob, all_probs = self.model.detect_language(audio=seg)
        return lang, float(prob), list(all_probs or [])

    def transcribe_chunk(self, audio: np.ndarray, language: str = "en", timestamps: bool = False, *,
                         no_speech_max: Optional[float] = None, min_word_prob: Optional[float] = None,
                         min_avg_logprob: Optional[float] = None):
        """Decode one chunk. Returns (text, words, confidence, highest segment no_speech_prob).

        No-speech guard (all off by default): with ``no_speech_max`` set, a whole Whisper segment is dropped when
        its ``no_speech_prob`` is at least that value; with ``min_word_prob`` set, a segment is dropped when every
        word in it has probability below that value; with ``min_avg_logprob`` set, a segment is dropped when its
        ``avg_logprob`` (the average log-probability of its tokens) is below that value. ``min_avg_logprob`` works
        with timestamps on and off and never switches on word alignment: the decode call is the same as with the
        guard off. ``min_word_prob`` works only with ``timestamps=True``: word
        probabilities come from word alignment, which runs only with timestamps on (with timestamps off it would
        make Whisper decode the audio after the last word into made-up text), so ``min_word_prob`` with timestamps
        off raises ``ValueError`` before any decode. ``self.last_segments`` keeps the raw per-segment values of the
        last call (text, avg_logprob, no_speech_prob, words with probabilities) and ``self.last_dropped`` how many
        segments the guard dropped.
        """
        if min_word_prob is not None and not timestamps:
            raise ValueError("min_word_prob needs timestamps=True: word probabilities come from word alignment, and "
                             "word alignment without timestamps makes Whisper decode the audio after the last word "
                             "into made-up text")
        segments, _info = self.model.transcribe(
            np.asarray(audio, dtype=np.float32),
            language=language,
            task="transcribe",
            beam_size=5,
            best_of=5,
            temperature=[0.0, 0.2, 0.4, 0.6],
            condition_on_previous_text=False,
            vad_filter=False,
            word_timestamps=bool(timestamps),
            without_timestamps=not timestamps,
            compression_ratio_threshold=2.4,
            log_prob_threshold=-1.0,
            no_speech_threshold=0.6,
        )
        records = [segment_record(s) for s in segments]
        self.last_segments = records
        self.last_dropped = sum(1 for r in records
                                if not keep_segment(r, no_speech_max, min_word_prob, min_avg_logprob))
        return assemble_segments(records, timestamps=bool(timestamps), no_speech_max=no_speech_max,
                                 min_word_prob=min_word_prob, min_avg_logprob=min_avg_logprob)


def segment_record(s) -> Dict[str, object]:
    """Plain per-segment values from a faster-whisper Segment."""
    return {
        "text": s.text,
        "avg_logprob": float(s.avg_logprob),
        "no_speech_prob": float(s.no_speech_prob),
        "words": [[w.word, float(w.start), float(w.end), float(w.probability)] for w in (s.words or [])],
    }


def keep_segment(rec: Dict[str, object], no_speech_max: Optional[float] = None,
                 min_word_prob: Optional[float] = None, min_avg_logprob: Optional[float] = None) -> bool:
    """The no-speech guard for one segment (every threshold None = off, keep everything)."""
    if no_speech_max is not None and float(rec["no_speech_prob"]) >= no_speech_max:
        return False
    if min_avg_logprob is not None and float(rec["avg_logprob"]) < min_avg_logprob:
        return False
    if min_word_prob is not None:
        probs = [float(w[3]) for w in rec.get("words") or []]
        if probs and all(p < min_word_prob for p in probs):
            return False
    return True


def assemble_segments(records: Sequence[Dict[str, object]], *, timestamps: bool = False,
                      no_speech_max: Optional[float] = None, min_word_prob: Optional[float] = None,
                      min_avg_logprob: Optional[float] = None):
    """(text, words, confidence, highest no_speech_prob) from segment records after the guard.

    The returned no_speech_prob is taken over all segments, including dropped ones.
    """
    texts: List[str] = []
    words: List[WhisperWord] = []
    logps: List[float] = []
    no_speech = [float(r["no_speech_prob"]) for r in records]
    for r in records:
        if not keep_segment(r, no_speech_max, min_word_prob, min_avg_logprob):
            continue
        texts.append(str(r["text"]).strip())
        logps.append(float(r["avg_logprob"]))
        if timestamps:
            for w in r.get("words") or []:
                words.append(WhisperWord(str(w[0]).strip(), float(w[1]), float(w[2]), float(w[3])))
    conf = float(np.exp(np.mean(logps))) if logps else 0.0
    return " ".join(t for t in texts if t), words, conf, (max(no_speech) if no_speech else 0.0)
