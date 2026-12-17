"""Code-mixed speech: Hinglish written in Roman letters, the way people type it in chat.

IndicConformer writes English words that appear in Hindi speech in Devanagari
("मीटिंग"). When enough of a segment is English, Sunbol writes the whole
segment in Roman letters: known English words get their English spelling, and
the Hindi words get Sunbol's own chat-style spelling rules, which AI4Bharat's
IndicXlit checks word by word (it replaces a spelling only when it finds it
clearly wrong). If IndicXlit is missing, the rule spelling is used without a
check, and the result carries the ``xlit_unavailable`` warning.

Kanglish and Tanglish use the same method but are a preview, OFF by default
(they missed the v0.1 quality gate); when one is detected while the preview is
off, the result carries ``codemix_preview_off``.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

from .text.translit import romanize_word

__all__ = ["Transliterator", "english_words", "is_code_mixed", "code_mix_trace", "apply_script", "PREVIEW_LANGUAGES",
           "SCRIPT_MODES"]

SCRIPT_MODES = ("auto", "native", "roman")
PREVIEW_LANGUAGES = {"kn": "Kanglish", "ta": "Tanglish"}
_SUPPORTED = {"hi": "Hinglish"}

_TOKEN = re.compile(r"[^\s]+")
_PUNCT = "।॥,.!?;:\"'()[]{}…-–—"


class Transliterator(Protocol):
    def to_roman(self, words: Sequence[str], language: str) -> List[str]: ...


@lru_cache(maxsize=1)
def _lexicon() -> Dict[str, Dict[str, str]]:
    data = json.loads((Path(__file__).with_name("data") / "codemix.json").read_text("utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


def english_words(language: str) -> Dict[str, str]:
    return _lexicon().get(language, {})


def _clean(tok: str) -> str:
    return tok.strip(_PUNCT)


def _english_reason(tok: str, lex: Dict[str, str], language: str) -> Optional[str]:
    """Why a token counts as English: "lexicon" (data/codemix.json), "o-vowel" (ॉ/ऑ rule), or None."""
    w = _clean(tok)
    if not w:
        return None
    if w in lex:
        return "lexicon"
    if language == "hi" and ("ॉ" in w or "ऑ" in w):  # this vowel occurs almost only in English loanwords
        return "o-vowel"
    return None


def _is_english_token(tok: str, lex: Dict[str, str], language: str) -> bool:
    return _english_reason(tok, lex, language) is not None


def code_mix_trace(text: str, language: str) -> Dict[str, object]:
    """Everything the code-mix rule looked at: the tokens, each English token with its reason, the counts and
    which branch of the rule fired. is_code_mixed() is computed from this, so the trace is the rule itself."""
    lex = english_words(language)
    toks = [t for t in _TOKEN.findall(text) if _clean(t)]
    counted = []
    if toks and lex:
        for i, t in enumerate(toks):
            why = _english_reason(t, lex, language)
            if why:
                counted.append({"index": i, "token": t, "clean": _clean(t), "reason": why})
    eng = len(counted)
    by_count = eng >= 3
    by_share = eng >= 2 and bool(toks) and eng / len(toks) >= 0.20
    branch = ("eng >= 3" if by_count else "") + (" and " if by_count and by_share else "") + \
        ("eng >= 2 and >= 20%" if by_share else "")
    return {"tokens": len(toks), "english": eng, "counted": counted, "mixed": by_count or by_share,
            "branch": branch or None, "share": round(eng / len(toks), 4) if toks else 0.0}


def is_code_mixed(text: str, language: str) -> Tuple[bool, int, int]:
    """(mixed?, english word count, word count). Rule: >=2 English words and >=20% of words, or >=3."""
    t = code_mix_trace(text, language)
    return bool(t["mixed"]), int(t["english"]), int(t["tokens"])


def _romanize_text(text: str, language: str, xlit: Optional[Transliterator]) -> Tuple[str, bool]:
    """Returns (roman text, used_fallback)."""
    lex = english_words(language)
    toks = text.split(" ")
    out: List[Optional[str]] = []
    to_xlit: List[Tuple[int, str, str, str]] = []
    for i, t in enumerate(toks):
        core = _clean(t)
        if not core:
            out.append(t)
            continue
        lead = t[: len(t) - len(t.lstrip(_PUNCT))]
        trail = t[len(t.rstrip(_PUNCT)):]
        if core in lex:
            out.append(lead + lex[core] + trail.replace("।", "."))
        elif re.search(r"[ऀ-ൿ]", core):
            out.append(None)
            to_xlit.append((i, lead, core, trail.replace("।", ".").replace("॥", ".")))
        else:
            out.append(t)
    used_fallback = False
    if to_xlit:
        words = [w for _, _, w, _ in to_xlit]
        roman: Optional[List[str]] = None
        if xlit is not None:
            try:
                roman = xlit.to_roman(words, language)
                if len(roman) != len(words):
                    roman = None
            except Exception:
                roman = None
        if roman is None:
            used_fallback = True
            roman = [romanize_word(w, language) for w in words]
        for (i, lead, _w, trail), r in zip(to_xlit, roman):
            out[i] = lead + r + trail
    return " ".join(o for o in out if o is not None), used_fallback


def apply_script(
    text: str,
    language: str,
    script: str = "auto",
    *,
    xlit: Optional[Transliterator] = None,
    preview: bool = False,
) -> Tuple[str, List[dict], bool]:
    """Apply the script mode to one segment. Returns (text, warnings, written_in_roman)."""
    warnings: List[dict] = []
    if script == "native" or not text.strip() or language == "en":
        return text, warnings, False
    roman = False
    if script == "roman":
        roman = True
    elif script == "auto":
        if language in _SUPPORTED:
            roman = is_code_mixed(text, language)[0]
        elif language in PREVIEW_LANGUAGES:
            mixed = is_code_mixed(text, language)[0]
            if mixed and preview:
                roman = True
            elif mixed:
                name = PREVIEW_LANGUAGES[language]
                warnings.append({
                    "code": "codemix_preview_off",
                    "message": f"this sounds like {name}; {name} in Roman letters is a preview and is off "
                               f"(pass codemix_preview=True to try it)",
                })
    if not roman:
        return text, warnings, False
    out, fallback = _romanize_text(text, language, xlit)
    if fallback:
        warnings.append({
            "code": "xlit_unavailable",
            "message": "the IndicXlit transliterator is not available, so Roman spelling uses Sunbol's rules only, without a check",
        })
    return out, warnings, True
