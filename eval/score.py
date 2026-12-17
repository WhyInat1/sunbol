"""Scoring for the Sunbol eval: WER/CER with Indic normalisation, pooled and
per-language totals, increase over clean, invented words in the noise-only
lead-in/tail windows (B4.2), and background-speaker (BSL) metrics.

Normalisation (same for reference and hypothesis; never Whisper's English
normaliser on Indic text):
  1. Unicode NFC. NFC keeps the composition-excluded nukta letters
     (e.g. U+0958 क़) decomposed as base + U+093C, so both spellings match.
  2. Remove zero-width joiner/non-joiner, soft hyphen, BOM, Arabic tatweel.
  3. Arabic-script languages (ur, sd, ks): drop harakat; Urdu maps Arabic
     yeh/kaf/heh to the Urdu letters.
  4. Every Unicode punctuation character (category P*, includes danda U+0964,
     double danda, Arabic full stop) becomes a space; an apostrophe inside a
     Latin word is kept ("don't").
  5. Latin letters lower-cased; whitespace collapsed.
WER = word edits / reference words. CER = character edits / reference
characters, on the normalised text with single spaces between words.
Pooled numbers are micro-averages: total edits / total reference units.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

INDIAN = ("as", "bn", "gu", "hi", "kn", "ml", "mr", "ne", "or", "pa", "sd", "ta", "te", "ur")
# The pooled Indian number (N2) covers the 13 measured Indian languages; Sindhi is experimental (wrong-script
# output) and is pooled only in the separately printed "with Sindhi" figure.
EXPERIMENTAL = ("sd",)
INDIAN_POOLED = tuple(l for l in INDIAN if l not in EXPERIMENTAL)
ARABIC_SCRIPT = ("ur", "sd", "ks")
_ZW = dict.fromkeys(map(ord, "​‌‍­﻿ـ"), None)
_HARAKAT = re.compile("[ً-ٰٟۖ-ۭ]")
_URDU_MAP = str.maketrans({"ي": "ی", "ك": "ک", "ه": "ہ", "ى": "ی"})
_APOS = "'’"


def normalize(text: str, lang: str = "") -> str:
    if not text:
        return ""
    t = unicodedata.normalize("NFC", text).translate(_ZW)
    base = (lang or "").split("-")[0].lower()
    if base in ARABIC_SCRIPT:
        t = _HARAKAT.sub("", t)
        if base == "ur":
            t = t.translate(_URDU_MAP)
    out = []
    n = len(t)
    for i, ch in enumerate(t):
        if unicodedata.category(ch).startswith("P"):
            if (ch in _APOS and 0 < i < n - 1 and t[i - 1].isascii() and t[i - 1].isalpha()
                    and t[i + 1].isascii() and t[i + 1].isalpha()):
                out.append("'")
            else:
                out.append(" ")
        else:
            out.append(ch)
    t = "".join(out).lower()
    return " ".join(t.split())


def words(text: str, lang: str = "") -> List[str]:
    return normalize(text, lang).split()


# ---------------------------------------------------------------- edit distance
@dataclass
class Counts:
    sub: int = 0
    dele: int = 0
    ins: int = 0
    ref: int = 0

    @property
    def edits(self) -> int:
        return self.sub + self.dele + self.ins

    @property
    def rate(self) -> float:
        """Error rate in percent. Empty reference: 0 if no insertions, else inf."""
        if self.ref == 0:
            return 0.0 if self.ins == 0 else math.inf
        return 100.0 * self.edits / self.ref

    def __add__(self, o: "Counts") -> "Counts":
        return Counts(self.sub + o.sub, self.dele + o.dele, self.ins + o.ins, self.ref + o.ref)

    def as_dict(self) -> Dict[str, int]:
        return {"sub": self.sub, "del": self.dele, "ins": self.ins, "ref": self.ref}


def align_counts(ref: Sequence, hyp: Sequence) -> Counts:
    """Levenshtein alignment with S/D/I breakdown (ties prefer substitution)."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return Counts(0, 0, m, 0)
    if m == 0:
        return Counts(0, n, 0, n)
    # rows of (cost, sub, del, ins)
    prev = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        cur = [(i, 0, i, 0)]
        ri = ref[i - 1]
        for j in range(1, m + 1):
            d = prev[j - 1]
            if ri == hyp[j - 1]:
                best = d
            else:
                best = (d[0] + 1, d[1] + 1, d[2], d[3])
            u = prev[j]
            if u[0] + 1 < best[0]:
                best = (u[0] + 1, u[1], u[2] + 1, u[3])
            lft = cur[j - 1]
            if lft[0] + 1 < best[0]:
                best = (lft[0] + 1, lft[1], lft[2], lft[3] + 1)
            cur.append(best)
        prev = cur
    c = prev[m]
    return Counts(c[1], c[2], c[3], n)


def wer_counts(ref: str, hyp: str, lang: str = "") -> Counts:
    return align_counts(words(ref, lang), words(hyp, lang))


def cer_counts(ref: str, hyp: str, lang: str = "") -> Counts:
    return align_counts(list(normalize(ref, lang)), list(normalize(hyp, lang)))


def wer(ref: str, hyp: str, lang: str = "") -> float:
    return wer_counts(ref, hyp, lang).rate


def cer(ref: str, hyp: str, lang: str = "") -> float:
    return cer_counts(ref, hyp, lang).rate


# ---------------------------------------------------------------- aggregation
@dataclass
class Tally:
    w: Counts = field(default_factory=Counts)
    c: Counts = field(default_factory=Counts)
    n: int = 0
    errors: int = 0  # decodes that raised

    def add(self, ref: str, hyp: str, lang: str) -> None:
        self.w = self.w + wer_counts(ref, hyp, lang)
        self.c = self.c + cer_counts(ref, hyp, lang)
        self.n += 1

    def merge(self, o: "Tally") -> "Tally":
        return Tally(self.w + o.w, self.c + o.c, self.n + o.n, self.errors + o.errors)

    def summary(self) -> Dict[str, Any]:
        return {"wer": _r(self.w.rate), "cer": _r(self.c.rate), "n": self.n, "errors": self.errors,
                "words": self.w.as_dict(), "chars": self.c.as_dict()}


def _r(x: float) -> Optional[float]:
    return None if (x is None or math.isinf(x) or math.isnan(x)) else round(x, 2)


def score_rows(rows: Iterable[Dict[str, Any]], group: Sequence[str] = ("lang",)) -> Dict[str, Any]:
    """rows need ref, hyp (or error), lang. Returns per-group, pooled-all and pooled-Indian summaries.

    `pooled_indian` covers INDIAN_POOLED (the measured Indian languages, Sindhi excluded);
    `pooled_indian_with_sd` adds Sindhi and is printed for information only.
    A decode that raised counts as an empty hypothesis (every word deleted),
    so failures cannot make numbers look better.
    """
    groups: Dict[Tuple, Tally] = defaultdict(Tally)
    for r in rows:
        key = tuple(r.get(g) for g in group)
        hyp = r.get("hyp") or ""
        t = groups[key]
        t.add(r.get("ref") or "", hyp, r.get("lang") or "")
        if r.get("error"):
            t.errors += 1
    out: Dict[str, Any] = {"groups": {}}
    pooled, pooled_ind, pooled_all_ind = Tally(), Tally(), Tally()
    for key, t in sorted(groups.items(), key=lambda kv: tuple(str(k) for k in kv[0])):
        out["groups"]["/".join(str(k) for k in key)] = t.summary()
        pooled = pooled.merge(t)
        lang = key[group.index("lang")] if "lang" in group else None
        if lang in INDIAN_POOLED:
            pooled_ind = pooled_ind.merge(t)
        if lang in INDIAN:
            pooled_all_ind = pooled_all_ind.merge(t)
    out["pooled"] = pooled.summary()
    out["pooled_indian"] = pooled_ind.summary()
    out["pooled_indian_with_sd"] = pooled_all_ind.summary()
    return out


# ---------------------------------------------------------------- digits (report-only secondary numbers)
def has_digit(text: str) -> bool:
    """True when the text holds any decimal digit: Unicode category Nd, so ASCII and every Indic digit block."""
    return any(unicodedata.category(ch) == "Nd" for ch in (text or ""))


def digit_free(rows: Iterable[Dict[str, Any]], group: Sequence[str] = ("lang",),
               ids: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Secondary, report-only score: only the clips whose REFERENCE contains no digit.

    The subset is decided by the reference text alone, never by the output. With `ids` (the list fixed in the
    baseline), exactly those clip ids are scored instead, so a baseline and every later run use the same clips.
    Returns score_rows() output plus `ids` (sorted) and `clips_by_group`.
    """
    rows = list(rows)
    if ids is None:
        keep = [r for r in rows if not has_digit(r.get("ref") or "")]
    else:
        want = set(ids)
        keep = [r for r in rows if r.get("id") in want]
    out = score_rows(keep, group)
    out["ids"] = sorted(str(r.get("id")) for r in keep)
    totals: Dict[str, int] = defaultdict(int)
    for r in rows:
        totals["/".join(str(r.get(g)) for g in group)] += 1
    out["clips_by_group"] = {k: {"digit_free": v["n"], "all": totals.get(k, 0)} for k, v in out["groups"].items()}
    return out


def delta(new: Optional[float], base: Optional[float]) -> Optional[float]:
    if new is None or base is None:
        return None
    return round(new - base, 2)


# ---------------------------------------------------------------- windows (B4.2)
def is_punct_token(tok: str, lang: str = "") -> bool:
    """An engine word with no letters or digits after normalisation (e.g. Whisper's separate "%"). Such a
    token is not a word anywhere in the scorer; it is reported as a punctuation token."""
    return not normalize(str(tok), lang)


def word_times(result: Dict[str, Any], lang: Optional[str] = None
               ) -> Tuple[List[Tuple[str, Optional[float], Optional[float]]], bool, int]:
    """(word, start, end) list from a result, whether times are exact, and the punctuation-only tokens skipped.

    Uses `words` when present; otherwise spreads each segment's words evenly
    over the segment (approximate). A result with text but no timing at all
    gives words with start=end=None. Tokens that normalise to nothing
    (punctuation only) are never words: they are skipped and counted.
    """
    lang = (result.get("lang") or "") if lang is None else lang
    punct = 0
    ws = result.get("words") or []
    if ws:
        out = []
        for w in ws:
            t = w.get("word", w.get("text", ""))
            for tok in str(t).split():
                if is_punct_token(tok, lang):
                    punct += 1
                    continue
                out.append((tok, float(w.get("start", 0.0)), float(w.get("end", w.get("start", 0.0)))))
        return out, True, punct
    segs = result.get("segments") or []
    out = []
    for s in segs:
        toks = str(s.get("text", "")).split()
        kept = [t for t in toks if not is_punct_token(t, lang)]
        punct += len(toks) - len(kept)
        if not kept:
            continue
        a, b = float(s.get("start", 0.0)), float(s.get("end", 0.0))
        step = (b - a) / len(kept) if b > a else 0.0
        for k, tok in enumerate(kept):
            out.append((tok, a + k * step, a + (k + 1) * step))
    if out:
        return out, False, punct
    toks = str(result.get("hyp") or result.get("text") or "").split()
    kept = [t for t in toks if not is_punct_token(t, lang)]
    return [(tok, None, None) for tok in kept], False, punct + len(toks) - len(kept)


def window_words(result: Dict[str, Any], speech_start: float, speech_end: float,
                 tol: float = 0.15, lang: Optional[str] = None) -> Dict[str, Any]:
    """Count hypothesis words that fall in the noise-only windows.

    Windows: [0, speech_start - tol) and (speech_end + tol, end). A word is in
    a window when its midpoint is. Words without times are counted as
    `untimed` (reported, not silently dropped). Punctuation-only tokens are not
    words; they are reported as `punct_tokens`.
    """
    ws, exact, punct = word_times(result, lang)
    lead = tail = untimed = 0
    lead_w, tail_w, mids = [], [], []
    for tok, a, b in ws:
        if a is None:
            untimed += 1
            continue
        mid = (a + b) / 2.0
        if mid < speech_start - tol:
            lead += 1
            lead_w.append(tok)
            mids.append(mid)
        elif mid > speech_end + tol:
            tail += 1
            tail_w.append(tok)
            mids.append(mid)
    return {"lead": lead, "tail": tail, "invented": lead + tail, "untimed": untimed,
            "exact_times": exact, "lead_words": lead_w, "tail_words": tail_w, "punct_tokens": punct,
            "window_mids": mids}


def b42_limit(snr_db: int, clips: int) -> Optional[int]:
    """B4.2 bar: 0 invented words at 20 and 10 dB, <= floor(clips/10) at 5 dB, none at 0 dB."""
    if snr_db >= 10:
        return 0
    if snr_db == 5:
        return clips // 10
    return None


# ---------------------------------------------------------------- background speaker (BSL)
def bsl_leak(ref: str, hyp: str, background: str, lang: str = "") -> Dict[str, Any]:
    """How much of a known background talker (e.g. the TV voice) leaks into the text.

    Background words that are also in the main reference are not counted
    (they could be the main speaker). leaked = hypothesis words that match the
    remaining background words (multiset), so a word is counted once per
    occurrence in the background script.
    """
    r = Counter(words(ref, lang))
    b = Counter(words(background, lang))
    h = Counter(words(hyp, lang))
    bg_only = b - r
    extra_hyp = h - r
    leaked = sum((extra_hyp & bg_only).values())
    total = sum(bg_only.values())
    return {"leaked": leaked, "background_words": total,
            "leak_rate": _r(100.0 * leaked / total) if total else None}


def insertion_excess(noisy: Counts, clean: Counts) -> Optional[float]:
    """Extra inserted words per 100 reference words versus the clean decode."""
    if noisy.ref == 0:
        return None
    return _r(100.0 * (noisy.ins - clean.ins) / noisy.ref)


def is_restoration(result: Dict[str, Any]) -> bool:
    """True when the engine changed the speed although the caller passed speed off."""
    sp = result.get("speed") or {}
    if not isinstance(sp, dict):
        return False
    src = sp.get("source")
    val = sp.get("value")
    if src not in (None, "off"):
        return True
    return val not in (None, 1, 1.0, "off")


def speed_warnings(result: Dict[str, Any]) -> List[str]:
    return [w for w in (result.get("warnings") or []) if str(w).lower().startswith("speed")]
