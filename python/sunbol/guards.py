"""Output guards that work for any script: control tokens, loops, impossible lengths."""

from __future__ import annotations

import re
from typing import List, Tuple

__all__ = ["strip_control_tokens", "trim_repetition", "cap_words", "MAX_WORDS_PER_SECOND", "CONTROL_TOKENS"]

# Known control tokens only; never a generic tag regex (that would eat real text such as "<3").
CONTROL_TOKENS = (
    "</s>", "<s>", "<unk>", "<pad>", "<blank>", "<sos/eos>", "<eos>", "<bos>",
    "<|endoftext|>", "<|startoftranscript|>", "<|startofprev|>", "<|startoflm|>", "<|nospeech|>",
    "<|nocaptions|>", "<|notimestamps|>", "<|transcribe|>", "<|translate|>",
)
_WHISPER_LANG = re.compile(r"<\|(?:[a-z]{2,3}|haw|yue)\|>")
_WHISPER_TS = re.compile(r"<\|\d+\.\d{2}\|>")

# Per-second word cap: 8 words/s is beyond fast natural speech in every language we support
# (measured p99.9 is about 5 words/s on FLEURS; floor 10 tokens/s per PLAN 4.3 for tokens).
MAX_WORDS_PER_SECOND = 8.0


def strip_control_tokens(text: str) -> str:
    t = text
    for tok in CONTROL_TOKENS:
        t = t.replace(tok, " ")
    t = _WHISPER_LANG.sub(" ", t)
    t = _WHISPER_TS.sub(" ", t)
    t = t.replace("▁", " ")
    return re.sub(r"\s+", " ", t).strip()


def trim_repetition(words: List[str], max_repeats: int = 3, max_ngram: int = 8) -> Tuple[List[str], bool]:
    """Collapse an n-gram repeated more than ``max_repeats`` times in a row (decoder loops)."""
    out = list(words)
    changed = False
    n = 1
    while n <= max_ngram:
        i = 0
        while i + n * (max_repeats + 1) <= len(out):
            gram = out[i:i + n]
            j = i + n
            reps = 1
            while out[j:j + n] == gram:
                reps += 1
                j += n
            if reps > max_repeats:
                out = out[: i + n * max_repeats] + out[j:]
                changed = True
            i += 1
        n += 1
    return out, changed


def cap_words(words: List[str], seconds: float, max_wps: float = MAX_WORDS_PER_SECOND) -> Tuple[List[str], bool]:
    limit = max(4, int(max_wps * max(seconds, 0.0)) + 1)
    if len(words) > limit:
        return words[:limit], True
    return words, False
