"""Grapheme-to-phoneme for the light voices (Kokoro symbol set). No espeak (GPL) anywhere.

* English: misaki's US lexicons (Apache-2.0, ``us_gold.json`` + ``us_silver.json``,
  downloaded with the Kokoro model) with suffix handling and a small
  letter-to-sound fallback for unknown words.
* Hindi: our own Devanagari rules (schwa deletion, nasal assimilation).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .translit import _units, to_devanagari  # shared syllable parser

__all__ = ["EnglishG2P", "hindi_to_phonemes", "letters_to_sound"]

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]*|[0-9]+|[.,!?;:—…\"()]")


class EnglishG2P:
    def __init__(self, lexicon_dir: Optional[Path] = None, lexicon: Optional[Dict[str, object]] = None) -> None:
        self.lex: Dict[str, object] = {}
        if lexicon is not None:
            self.lex.update(lexicon)
        if lexicon_dir is not None:
            for name in ("us_silver.json", "us_gold.json"):  # gold overrides silver
                p = Path(lexicon_dir) / name
                if p.exists():
                    self.lex.update(json.loads(p.read_text("utf-8")))
        self.unknown: List[str] = []

    def _lookup(self, w: str) -> Optional[str]:
        for cand in (w, w.lower(), w.capitalize()):
            v = self.lex.get(cand)
            if v is None:
                continue
            if isinstance(v, dict):
                v = v.get("DEFAULT") or next((x for x in v.values() if isinstance(x, str)), None)
            if isinstance(v, str):
                return v
        return None

    def word(self, w: str) -> str:
        p = self._lookup(w)
        if p is not None:
            return p
        lw = w.lower()
        for suf, add in (("'s", "z"), ("s", "z"), ("es", "ᵻz"), ("ed", "d"), ("ing", "ɪŋ"), ("ly", "li")):
            if lw.endswith(suf) and len(lw) > len(suf) + 2:
                stem = self._lookup(lw[: -len(suf)])
                if stem is not None:
                    return stem + add
        if "-" in w:
            parts = [self.word(x) for x in w.split("-") if x]
            return " ".join(parts)
        self.unknown.append(w)
        return letters_to_sound(lw)

    def __call__(self, text: str) -> str:
        out: List[str] = []
        for tok in _WORD_RE.findall(text):
            if tok[0].isalpha():
                out.append(self.word(tok))
            elif tok.isdigit():
                out.append(" ".join(letters_to_sound(c) for c in tok))
            else:
                if out:
                    out[-1] = out[-1] + tok
                else:
                    out.append(tok)
        return " ".join(out)


_LTS = [
    ("tion", "ʃən"), ("sion", "ʒən"), ("ough", "ʌf"), ("igh", "I"), ("ph", "f"), ("sh", "ʃ"), ("ch", "ʧ"),
    ("th", "θ"), ("ng", "ŋ"), ("ck", "k"), ("qu", "kw"), ("ee", "i"), ("ea", "i"), ("oo", "u"), ("ou", "W"),
    ("ow", "O"), ("ai", "A"), ("ay", "A"), ("oi", "Y"), ("oy", "Y"), ("au", "ɔ"), ("aw", "ɔ"),
    ("a", "æ"), ("b", "b"), ("c", "k"), ("d", "d"), ("e", "ɛ"), ("f", "f"), ("g", "ɡ"), ("h", "h"), ("i", "ɪ"),
    ("j", "ʤ"), ("k", "k"), ("l", "l"), ("m", "m"), ("n", "n"), ("o", "ɑ"), ("p", "p"), ("q", "k"), ("r", "ɹ"),
    ("s", "s"), ("t", "t"), ("u", "ʌ"), ("v", "v"), ("w", "w"), ("x", "ks"), ("y", "j"), ("z", "z"),
    ("0", "zˈɪɹO"), ("1", "wˈʌn"), ("2", "tˈu"), ("3", "θɹˈi"), ("4", "fˈɔɹ"), ("5", "fˈIv"), ("6", "sˈɪks"),
    ("7", "sˈɛvən"), ("8", "ˈAt"), ("9", "nˈIn"),
]


def letters_to_sound(word: str) -> str:
    w = word.lower().strip("'")
    if w.endswith("e") and len(w) > 3:
        w = w[:-1]
    out = []
    i = 0
    while i < len(w):
        for g, p in _LTS:
            if w.startswith(g, i):
                out.append(p)
                i += len(g)
                break
        else:
            i += 1
    s = "".join(out)
    # put primary stress before the first vowel symbol
    m = re.search(r"[æɛɪɑʌiuAIOWYɔ]", s)
    if m:
        s = s[: m.start()] + "ˈ" + s[m.start():]
    return s


# ----------------------------------------------------------------------------- Hindi

_HI_CONS = {
    "k": "k", "kh": "kʰ", "g": "ɡ", "gh": "ɡʰ", "ch": "ʧ", "chh": "ʧʰ", "j": "ʤ", "jh": "ʤʰ",
    "t": "t", "th": "tʰ", "d": "d", "dh": "dʰ", "n": "n", "p": "p", "ph": "pʰ", "b": "b", "bh": "bʰ", "m": "m",
    "y": "j", "r": "ɾ", "l": "l", "v": "ʋ", "sh": "ʃ", "s": "s", "h": "h", "q": "q", "z": "z", "f": "f", "zh": "ʒ",
}
_HI_RETRO = {"ट": "ʈ", "ठ": "ʈʰ", "ड": "ɖ", "ढ": "ɖʰ", "ण": "ɳ", "ड़": "ɽ", "ढ़": "ɽʰ", "ष": "ʂ", "ख़": "x", "ग़": "ɣ"}
_HI_VOW = {"a": "ə", "aa": "aː", "i": "ɪ", "ee": "iː", "u": "ʊ", "oo": "uː", "e": "eː", "ai": "ɛː", "o": "oː",
           "au": "ɔː", "ri": "ɾɪ"}
_HI_VOWEL_CHARS = frozenset("əaɪiʊueɛoɔ")  # first characters of the _HI_VOW symbols (ɾ of "ɾɪ" is not a vowel)


def _hi_cons_symbol(dev_char: str, roman: str) -> str:
    return _HI_RETRO.get(dev_char) or _HI_CONS.get(roman, roman)


def hindi_word(word: str) -> str:
    from .translit import _CONS, _NUKTA_FORMS

    dev = to_devanagari(word)
    units = _units(dev)
    # recover the Devanagari consonant for each unit (to keep retroflex distinctions)
    letters: List[str] = []
    i = 0
    while i < len(dev):
        ch = dev[i]
        if ch in _NUKTA_FORMS and i + 1 < len(dev) and dev[i + 1] == "़":
            letters.append(_NUKTA_FORMS[ch])
            i += 2
            continue
        if ch in _CONS:
            letters.append(ch)
        i += 1
    vowels = [u[1] for u in units]
    inherent = [u[2] for u in units]
    if len(units) > 1:
        if inherent[-1] and not units[-1][3]:
            vowels[-1] = None
        k = len(units) - 2
        while k >= 1:
            if (inherent[k] and not units[k][3] and vowels[k - 1] is not None and units[k + 1][0]
                    and vowels[k + 1] is not None and units[k][0]):
                vowels[k] = None
                k -= 2
                continue
            k -= 1
    out: List[str] = []
    li = 0
    first_vowel_done = False
    for idx, (cons, _v, _inh, suffix) in enumerate(units):
        seg = ""
        if cons:
            dch = letters[li] if li < len(letters) else ""
            li += 1
            seg += _hi_cons_symbol(dch, cons)
        v = vowels[idx]
        if v:
            sym = _HI_VOW.get(v, "ə")
            if not first_vowel_done:
                # Primary stress goes immediately before the first vowel symbol, after any onset consonants (the
                # convention of the Kokoro lexicons and letters_to_sound: मेरी -> mˈeːɾiː). ऋ ("ɾɪ") is marked
                # before its vowel: कृपया -> kɾˈɪ...
                k = next(i for i, c in enumerate(sym) if c in _HI_VOWEL_CHARS)
                sym = sym[:k] + "ˈ" + sym[k:]
                first_vowel_done = True
            seg += sym
        for s in suffix:
            if s == "N":
                nxt = units[idx + 1][0] if idx + 1 < len(units) else ""
                if not nxt:
                    seg += "̃"
                elif nxt[:1] in ("p", "b", "m"):
                    seg += "m"
                elif nxt[:1] in ("k", "g"):
                    seg += "ŋ"
                else:
                    seg += "n"
            elif s == "h":
                seg += "h"
        out.append(seg)
    return "".join(out)


def hindi_to_phonemes(text: str) -> str:
    toks = re.findall("[\u0900-\u0963\u0966-\u097F]+|[A-Za-z]+|[.,!?;:\u2014\u2026\u0964]", text)
    out = []
    for t in toks:
        if t in "।":
            t = "."
        if re.match("[\u0900-\u097F]", t):
            out.append(hindi_word(t))
        elif t.isalpha():
            out.append(letters_to_sound(t))
        else:
            if out:
                out[-1] += t
    return " ".join(out)
