"""Indian text normaliser for text-to-speech: write numbers the way people say them.

Ordered matchers: rupee amounts (lakh/crore, paise), OTP/PIN/code digits,
phone numbers, dates (DD/MM/YYYY), percentages, decimals, grouped numbers,
long digit runs, then plain numbers. A language without number words keeps
its digits and gets a ``number_words_unavailable`` warning.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from . import numwords as nw
from .script import fold_digits, nfc

__all__ = ["normalize", "Normalised"]


@dataclass
class Normalised:
    text: str
    warnings: List[dict] = field(default_factory=list)


_CTX_DIGITWISE = r"(?:otp|o\.t\.p\.?|pin|pin\s*code|code|passcode|ओटीपी|पिन|कोड|ಒಟಿಪಿ|ஓடிபி|ఓటీపీ|ഒടിപി)"
_RE_CURRENCY = re.compile(
    r"(?:₹|\brs\.?|\binr)\s*(\d[\d,]*)(?:\.(\d{1,2}))?(?!\d)", re.IGNORECASE
)
_RE_CURRENCY_SUFFIX = re.compile(r"(?<![\d.])(\d[\d,]*)(?:\.(\d{1,2}))?\s*(?:rupees|rupee|रुपये|रुपए|रुपया)\b", re.IGNORECASE)
_RE_DIGITWISE = re.compile(_CTX_DIGITWISE + r"(\W{0,6}(?:is|hai|है|:|-)?\W{0,4})(\d{3,8})\b", re.IGNORECASE)
_RE_PHONE = re.compile(r"(?<!\d)(\+?91[\s-]?)?([6-9]\d{4})[\s-]?(\d{5})(?!\d)")
_RE_DATE = re.compile(r"(?<!\d)(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})(?!\d)")
_RE_PERCENT = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*%")
_RE_DECIMAL = re.compile(r"(?<![\d.,])(\d+)\.(\d+)(?![\d.])")
_RE_GROUPED = re.compile(r"(?<![\d,])(\d{1,3}(?:,\d{2,3})+)(?![\d,])")
_RE_LONG = re.compile(r"(?<!\d)(\d{7,})(?!\d)")
_RE_INT = re.compile(r"(?<!\d)(\d+)(?!\d)")


def _warn_once(ws: List[dict], code: str, message: str) -> None:
    if not any(w["code"] == code for w in ws):
        ws.append({"code": code, "message": message})


def normalize(text: str, language: str) -> Normalised:
    ws: List[dict] = []
    t = nfc(fold_digits(text or ""))
    lang = language
    has_words = nw.supported(lang)

    def card(n: int) -> Optional[str]:
        return nw.cardinal(n, lang)

    def no_words(m: re.Match) -> str:
        _warn_once(ws, "number_words_unavailable",
                   f"numbers are left as digits: number words for \"{lang}\" are not available yet")
        return m.group(0)

    def money(m: re.Match) -> str:
        whole = int(m.group(1).replace(",", "") or "0")
        paise = m.group(2)
        if not has_words or lang not in nw.CURRENCY:
            return no_words(m)
        one, many, p_one, p_many = nw.CURRENCY[lang]
        parts = [card(whole), one if whole == 1 else many]
        if paise:
            p = int(paise.ljust(2, "0"))
            if p:
                joiner = {"en": "and", "hi": "और", "mr": "आणि"}.get(lang)
                if joiner:
                    parts.append(joiner)
                parts += [card(p), p_one if p == 1 else p_many]
        return " " + " ".join(parts) + " "

    t = _RE_CURRENCY.sub(money, t)
    t = _RE_CURRENCY_SUFFIX.sub(money, t)

    def digitwise(m: re.Match) -> str:
        d = nw.digits(m.group(2), lang)
        if d is None:
            return no_words(m)
        return m.group(0)[: m.start(2) - m.start(0)] + d

    t = _RE_DIGITWISE.sub(digitwise, t)

    def phone(m: re.Match) -> str:
        d = nw.digits(m.group(2) + m.group(3), lang)
        if d is None:
            return no_words(m)
        prefix = ""
        if m.group(1):
            pre = nw.digits("91", lang)
            plus = {"en": "plus", "hi": "प्लस"}.get(lang, "+")
            prefix = (plus + " " if "+" in m.group(1) else "") + pre + ", "
        return prefix + d

    t = _RE_PHONE.sub(phone, t)

    def date(m: re.Match) -> str:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if not (1 <= d <= 31 and 1 <= mo <= 12) or lang not in nw.MONTHS:
            return m.group(0) if lang in nw.MONTHS else no_words(m)
        month = nw.MONTHS[lang][mo - 1]
        if lang == "en":
            return f"{nw.ordinal_en(d)} {month} {nw.year(y, 'en')}"
        return f"{card(d)} {month} {nw.year(y, lang)}"

    t = _RE_DATE.sub(date, t)

    def percent(m: re.Match) -> str:
        if not has_words:
            return no_words(m)
        num = _num_words(m.group(1), lang)
        word = nw.PERCENT[lang]
        return f"{word} {num}" if lang == "kn" else f"{num} {word}"

    t = _RE_PERCENT.sub(percent, t)

    def decimal(m: re.Match) -> str:
        if not has_words:
            return no_words(m)
        return _num_words(m.group(0), lang)

    t = _RE_DECIMAL.sub(decimal, t)

    def grouped(m: re.Match) -> str:
        if not has_words:
            return no_words(m)
        return card(int(m.group(1).replace(",", "")))

    t = _RE_GROUPED.sub(grouped, t)

    def long_run(m: re.Match) -> str:
        d = nw.digits(m.group(1), lang)
        return d if d is not None else no_words(m)

    t = _RE_LONG.sub(long_run, t)

    def integer(m: re.Match) -> str:
        if not has_words:
            return no_words(m)
        return card(int(m.group(1)))

    t = _RE_INT.sub(integer, t)
    t = re.sub(r"[ \t]{2,}", " ", t).strip()
    t = re.sub(r"\s+([,.!?।॥])", r"\1", t)
    return Normalised(t, ws)


def _num_words(s: str, lang: str) -> str:
    if "." in s:
        a, b = s.split(".", 1)
        return f"{nw.cardinal(int(a or '0'), lang)} {nw.POINT[lang]} {nw.digits(b, lang)}"
    return nw.cardinal(int(s), lang)
