"""Script detection and digit folding for Indian scripts."""

from __future__ import annotations

import unicodedata
from typing import Dict, List, Optional, Tuple

__all__ = ["script_of_char", "dominant_script", "script_runs", "fold_digits", "LANGUAGE_FOR_SCRIPT", "nfc"]

_RANGES: List[Tuple[int, int, str]] = [
    (0x0900, 0x097F, "Deva"), (0xA8E0, 0xA8FF, "Deva"),
    (0x0980, 0x09FF, "Beng"),
    (0x0A00, 0x0A7F, "Guru"),
    (0x0A80, 0x0AFF, "Gujr"),
    (0x0B00, 0x0B7F, "Orya"),
    (0x0B80, 0x0BFF, "Taml"),
    (0x0C00, 0x0C7F, "Telu"),
    (0x0C80, 0x0CFF, "Knda"),
    (0x0D00, 0x0D7F, "Mlym"),
    (0x0600, 0x06FF, "Arab"), (0x0750, 0x077F, "Arab"), (0xFB50, 0xFDFF, "Arab"), (0xFE70, 0xFEFF, "Arab"),
    (0x1C50, 0x1C7F, "Olck"),
    (0xABC0, 0xABFF, "Mtei"), (0xAAE0, 0xAAFF, "Mtei"),
    (0x0D80, 0x0DFF, "Sinh"),
]

# Most likely language for text in a script (used when the caller gives none).
LANGUAGE_FOR_SCRIPT: Dict[str, str] = {
    "Deva": "hi", "Beng": "bn", "Guru": "pa", "Gujr": "gu", "Orya": "or", "Taml": "ta", "Telu": "te",
    "Knda": "kn", "Mlym": "ml", "Arab": "ur", "Olck": "sat", "Mtei": "mni", "Latn": "en",
}

# Indian digit blocks: zero code point for each script
_DIGIT_ZEROS = [0x0966, 0x09E6, 0x0A66, 0x0AE6, 0x0B66, 0x0BE6, 0x0C66, 0x0CE6, 0x0D66, 0x0660, 0x06F0, 0x1C50, 0xABF0]


def script_of_char(ch: str) -> Optional[str]:
    o = ord(ch)
    if (0x41 <= o <= 0x5A) or (0x61 <= o <= 0x7A) or (0xC0 <= o <= 0x24F):
        return "Latn"
    for a, b, name in _RANGES:
        if a <= o <= b:
            return name
    return None


def dominant_script(text: str) -> Optional[str]:
    counts: Dict[str, int] = {}
    for ch in text:
        s = script_of_char(ch)
        if s:
            counts[s] = counts.get(s, 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: kv[1])[0]


def script_runs(text: str) -> List[Tuple[Optional[str], str]]:
    """Split text into runs of one script; neutral characters join the current run."""
    runs: List[Tuple[Optional[str], str]] = []
    cur: Optional[str] = None
    buf: List[str] = []
    for ch in text:
        s = script_of_char(ch)
        if s is None or s == cur or cur is None:
            if s is not None and cur is None:
                cur = s
            buf.append(ch)
            continue
        runs.append((cur, "".join(buf)))
        cur, buf = s, [ch]
    if buf:
        runs.append((cur, "".join(buf)))
    return runs


def fold_digits(text: str) -> str:
    """Convert Indian-script digits to ASCII 0-9."""
    out = []
    for ch in text:
        o = ord(ch)
        for z in _DIGIT_ZEROS:
            if z <= o <= z + 9:
                ch = chr(0x30 + o - z)
                break
        out.append(ch)
    return "".join(out)


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)
