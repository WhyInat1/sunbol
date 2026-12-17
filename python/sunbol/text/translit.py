"""Sunbol's Roman spelling rules for Indian scripts (IndicXlit checks them; used alone when it is missing).

Writes the "chat" style people type (मेरा -> mera, काम -> kaam, समझना -> samajhna).
Hindi-belt languages get schwa deletion; Dravidian languages keep every vowel.
All Brahmic blocks are mapped onto Devanagari by their fixed Unicode offsets.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List, Optional, Tuple

__all__ = ["romanize", "romanize_word", "to_devanagari"]

_BLOCK_OFFSETS = {  # script block start -> offset to Devanagari
    0x0980: 0x80, 0x0A00: 0x100, 0x0A80: 0x180, 0x0B00: 0x200, 0x0B80: 0x280,
    0x0C00: 0x300, 0x0C80: 0x380, 0x0D00: 0x400,
}

_CONS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n", "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n", "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "ऩ": "n", "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m", "य": "y", "र": "r", "ऱ": "r", "ल": "l",
    "ळ": "l", "ऴ": "zh", "व": "v", "श": "sh", "ष": "sh", "स": "s", "ह": "h",
    "क़": "q", "ख़": "kh", "ग़": "gh", "ज़": "z", "ड़": "d", "ढ़": "dh", "फ़": "f", "य़": "y",
}
_NUKTA_FORMS = {"क": "क़", "ख": "ख़", "ग": "ग़", "ज": "ज़", "ड": "ड़", "ढ": "ढ़", "फ": "फ़", "य": "य़"}
_VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo", "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o",
    "औ": "au", "ऑ": "o", "ऎ": "e", "ऒ": "o", "ॠ": "ri", "ऌ": "li",
}
_MATRAS = {
    "ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo", "ृ": "ri", "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
    "ॉ": "o", "ॆ": "e", "ॊ": "o", "ॄ": "ri", "ॅ": "e",
}
_FINAL_SHORT = {"aa": "a", "ee": "i", "oo": "u"}
_SCHWA_DELETING = {"hi", "mr", "pa", "gu", "ur", "ne", "mai", "doi", "brx", "kok", "bn", "as"}


def to_devanagari(text: str) -> str:
    out = []
    for ch in text:
        o = ord(ch)
        base = o & ~0x7F
        off = _BLOCK_OFFSETS.get(base)
        out.append(chr(o - off) if off else ch)
    return "".join(out)


def _units(word: str) -> List[Tuple[str, Optional[str], bool, str]]:
    """(consonant-or-empty, vowel sound, inherent?, nasal/visarga suffix) per syllable."""
    w = unicodedata.normalize("NFC", word)
    units: List[List] = []
    i = 0
    while i < len(w):
        ch = w[i]
        nxt = w[i + 1] if i + 1 < len(w) else ""
        if ch in _NUKTA_FORMS and nxt == "़":
            ch = _NUKTA_FORMS[ch]
            i += 1
            nxt = w[i + 1] if i + 1 < len(w) else ""
        if ch in _CONS:
            units.append([_CONS[ch], "a", True, ""])
        elif ch in _VOWELS:
            units.append(["", _VOWELS[ch], False, ""])
        elif ch in _MATRAS and units:
            units[-1][1] = _MATRAS[ch]
            units[-1][2] = False
        elif ch == "्" and units:
            units[-1][1] = None
            units[-1][2] = False
        elif ch in "ंँ" and units:
            units[-1][3] += "N"
        elif ch == "ः" and units:
            units[-1][3] += "h"
        elif ch == "़":
            pass
        elif ch in "‌‍":
            pass
        else:
            units.append(["", None, False, ch])  # foreign character passes through
        i += 1
    return [tuple(u) for u in units]


def romanize_word(word: str, lang: str = "hi") -> str:
    dev = to_devanagari(word).replace("\u091c\u094d\u091e", "\u0917\u094d\u092f")  # ज्ञ is said "gy"
    units = _units(dev)
    if not units:
        return word
    vowels = [u[1] for u in units]
    inherent = [u[2] for u in units]
    if lang in _SCHWA_DELETING and len(units) > 1:
        # final schwa
        if inherent[-1] and not units[-1][3]:
            vowels[-1] = None
        # medial: V C a C V  (right to left, never two deletions in a row)
        k = len(units) - 2
        while k >= 1:
            if (inherent[k] and not units[k][3] and vowels[k - 1] is not None and units[k + 1][0]
                    and vowels[k + 1] is not None and units[k][0]):
                vowels[k] = None
                k -= 2
                continue
            k -= 1
    parts = []
    for idx, (cons, _v, _inh, suffix) in enumerate(units):
        v = vowels[idx]
        if v and idx == len(units) - 1 and v in _FINAL_SHORT:
            v = _FINAL_SHORT[v]
        nasal = ""
        rest = ""
        for s in suffix:
            if s == "N":
                nxt = units[idx + 1][0] if idx + 1 < len(units) else ""
                nasal = "m" if nxt[:1] in ("p", "b", "m") and nxt else "n"
            elif s == "h":
                rest += "h"
            else:
                rest += s
        parts.append(cons + (v or "") + nasal + rest)
    return "".join(parts)


_WORD = re.compile("[\u0900-\u0963\u0966-\u0D7F\u200c\u200d]+")


def romanize(text: str, lang: str = "hi") -> str:
    out = _WORD.sub(lambda m: romanize_word(m.group(0), lang), text)
    out = out.replace("।", ".").replace("॥", ".")
    return out
