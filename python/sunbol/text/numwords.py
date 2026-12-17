"""Number words in the Indian system (thousand, lakh, crore) per language.

Cardinals: en, hi, mr, kn, ta, te, ml. Digit words (for OTPs and phone
numbers) also for gu, bn, pa, ur, or, as, ne, sa. Other languages return None so
the caller can keep the digits and add a ``number_words_unavailable`` warning.
Not yet reviewed by native speakers (see the known-limits list).
"""

from __future__ import annotations

from typing import Dict, List, Optional

__all__ = ["cardinal", "digits", "supported", "digit_languages", "CURRENCY", "MONTHS", "ordinal_en", "POINT",
           "PERCENT", "year"]

_EN_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
            "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_EN_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]

_HI_0_99 = (
    "शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस बीस "
    "इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस "
    "सैंतीस अड़तीस उनतालीस चालीस इकतालीस बयालीस तैंतालीस चवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास पचास "
    "इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ "
    "अड़सठ उनहत्तर सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उन्यासी अस्सी इक्यासी "
    "बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी नब्बे इक्यानबे बानबे तिरानबे चौरानबे पंचानबे "
    "छियानबे सत्तानबे अट्ठानबे निन्यानबे"
).split()

_MR_0_99 = (
    "शून्य एक दोन तीन चार पाच सहा सात आठ नऊ दहा अकरा बारा तेरा चौदा पंधरा सोळा सतरा अठरा एकोणीस वीस "
    "एकवीस बावीस तेवीस चोवीस पंचवीस सव्वीस सत्तावीस अठ्ठावीस एकोणतीस तीस एकतीस बत्तीस तेहतीस चौतीस पस्तीस "
    "छत्तीस सदतीस अडतीस एकोणचाळीस चाळीस एक्केचाळीस बेचाळीस त्रेचाळीस चव्वेचाळीस पंचेचाळीस सेहेचाळीस "
    "सत्तेचाळीस अठ्ठेचाळीस एकोणपन्नास पन्नास एक्कावन्न बावन्न त्रेपन्न चोपन्न पंचावन्न छप्पन्न सत्तावन्न "
    "अठ्ठावन्न एकोणसाठ साठ एकसष्ट बासष्ट त्रेसष्ट चौसष्ट पासष्ट सहासष्ट सदुसष्ट अडुसष्ट एकोणसत्तर सत्तर "
    "एकाहत्तर बाहत्तर त्र्याहत्तर चौऱ्याहत्तर पंचाहत्तर शहात्तर सत्त्याहत्तर अठ्ठ्याहत्तर एकोणऐंशी ऐंशी "
    "एक्याऐंशी ब्याऐंशी त्र्याऐंशी चौऱ्याऐंशी पंच्याऐंशी शहाऐंशी सत्त्याऐंशी अठ्ठ्याऐंशी एकोणनव्वद नव्वद "
    "एक्याण्णव ब्याण्णव त्र्याण्णव चौऱ्याण्णव पंचाण्णव शहाण्णव सत्त्याण्णव अठ्ठ्याण्णव नव्याण्णव"
).split()

assert len(_HI_0_99) == 100 and len(_MR_0_99) == 100

# Compositional Dravidian tables: 0-19, tens, and how a tens word joins a unit
_KN_0_19 = ("ಸೊನ್ನೆ ಒಂದು ಎರಡು ಮೂರು ನಾಲ್ಕು ಐದು ಆರು ಏಳು ಎಂಟು ಒಂಬತ್ತು ಹತ್ತು ಹನ್ನೊಂದು ಹನ್ನೆರಡು ಹದಿಮೂರು "
            "ಹದಿನಾಲ್ಕು ಹದಿನೈದು ಹದಿನಾರು ಹದಿನೇಳು ಹದಿನೆಂಟು ಹತ್ತೊಂಬತ್ತು").split()
_KN_TENS = ["", "", "ಇಪ್ಪತ್ತು", "ಮೂವತ್ತು", "ನಲವತ್ತು", "ಐವತ್ತು", "ಅರವತ್ತು", "ಎಪ್ಪತ್ತು", "ಎಂಬತ್ತು", "ತೊಂಬತ್ತು"]
_KN_HUNDREDS = ["", "ನೂರು", "ಇನ್ನೂರು", "ಮುನ್ನೂರು", "ನಾನ್ನೂರು", "ಐನೂರು", "ಆರುನೂರು", "ಏಳುನೂರು", "ಎಂಟುನೂರು", "ಒಂಬೈನೂರು"]
_KN_VOWEL_SIGN = {"ಒ": "ೊ", "ಎ": "ೆ", "ಐ": "ೈ", "ಆ": "ಾ", "ಏ": "ೇ", "ಅ": "", "ಇ": "ಿ", "ಉ": "ು"}

_TA_0_19 = ("பூஜ்ஜியம் ஒன்று இரண்டு மூன்று நான்கு ஐந்து ஆறு ஏழு எட்டு ஒன்பது பத்து பதினொன்று பன்னிரண்டு "
            "பதின்மூன்று பதினான்கு பதினைந்து பதினாறு பதினேழு பதினெட்டு பத்தொன்பது").split()
_TA_TENS = ["", "", "இருபது", "முப்பது", "நாற்பது", "ஐம்பது", "அறுபது", "எழுபது", "எண்பது", "தொண்ணூறு"]
_TA_HUNDREDS = ["", "நூறு", "இருநூறு", "முந்நூறு", "நானூறு", "ஐநூறு", "அறுநூறு", "எழுநூறு", "எண்ணூறு", "தொள்ளாயிரம்"]

_TE_0_19 = ("సున్నా ఒకటి రెండు మూడు నాలుగు ఐదు ఆరు ఏడు ఎనిమిది తొమ్మిది పది పదకొండు పన్నెండు పదమూడు "
            "పద్నాలుగు పదిహేను పదహారు పదిహేడు పద్దెనిమిది పందొమ్మిది").split()
_TE_TENS = ["", "", "ఇరవై", "ముప్పై", "నలభై", "యాభై", "అరవై", "డెబ్బై", "ఎనభై", "తొంభై"]

_ML_0_19 = ("പൂജ്യം ഒന്ന് രണ്ട് മൂന്ന് നാല് അഞ്ച് ആറ് ഏഴ് എട്ട് ഒമ്പത് പത്ത് പതിനൊന്ന് പന്ത്രണ്ട് പതിമൂന്ന് "
            "പതിനാല് പതിനഞ്ച് പതിനാറ് പതിനേഴ് പതിനെട്ട് പത്തൊമ്പത്").split()
_ML_TENS = ["", "", "ഇരുപത്", "മുപ്പത്", "നാൽപത്", "അമ്പത്", "അറുപത്", "എഴുപത്", "എൺപത്", "തൊണ്ണൂറ്"]
_ML_HUNDREDS = ["", "നൂറ്", "ഇരുനൂറ്", "മുന്നൂറ്", "നാനൂറ്", "അഞ്ഞൂറ്", "അറുനൂറ്", "എഴുനൂറ്", "എണ്ണൂറ്", "തൊള്ളായിരം"]

_DIGITS: Dict[str, List[str]] = {
    "en": _EN_ONES[:10],
    "hi": _HI_0_99[:10],
    "mr": _MR_0_99[:10],
    "kn": _KN_0_19[:10],
    "ta": _TA_0_19[:10],
    "te": _TE_0_19[:10],
    "ml": _ML_0_19[:10],
    "gu": "શૂન્ય એક બે ત્રણ ચાર પાંચ છ સાત આઠ નવ".split(),
    "bn": "শূন্য এক দুই তিন চার পাঁচ ছয় সাত আট নয়".split(),
    "as": "শূন্য এক দুই তিনি চাৰি পাঁচ ছয় সাত আঠ ন".split(),
    "pa": "ਸਿਫ਼ਰ ਇੱਕ ਦੋ ਤਿੰਨ ਚਾਰ ਪੰਜ ਛੇ ਸੱਤ ਅੱਠ ਨੌਂ".split(),
    "ur": "صفر ایک دو تین چار پانچ چھ سات آٹھ نو".split(),
    "or": "ଶୂନ୍ୟ ଏକ ଦୁଇ ତିନି ଚାରି ପାଞ୍ଚ ଛଅ ସାତ ଆଠ ନଅ".split(),
    "ne": "शून्य एक दुई तीन चार पाँच छ सात आठ नौ".split(),
    "sa": "शून्यम् एकम् द्वे त्रीणि चत्वारि पञ्च षट् सप्त अष्ट नव".split(),
}
for _k, _v in _DIGITS.items():
    assert len(_v) == 10, _k

CURRENCY = {
    # language: (one rupee, rupees, one paisa, paise)
    "en": ("rupee", "rupees", "paisa", "paise"),
    "hi": ("रुपया", "रुपये", "पैसा", "पैसे"),
    "mr": ("रुपया", "रुपये", "पैसा", "पैसे"),
    "kn": ("ರೂಪಾಯಿ", "ರೂಪಾಯಿ", "ಪೈಸೆ", "ಪೈಸೆ"),
    "ta": ("ரூபாய்", "ரூபாய்", "பைசா", "பைசா"),
    "te": ("రూపాయి", "రూపాయలు", "పైసా", "పైసలు"),
    "ml": ("രൂപ", "രൂപ", "പൈസ", "പൈസ"),
}
POINT = {"en": "point", "hi": "दशमलव", "mr": "पूर्णांक", "kn": "ಪಾಯಿಂಟ್", "ta": "புள்ளி", "te": "పాయింట్", "ml": "പോയിന്റ്"}
PERCENT = {"en": "percent", "hi": "प्रतिशत", "mr": "टक्के", "kn": "ಶೇಕಡಾ", "ta": "சதவீதம்", "te": "శాతం", "ml": "ശതമാനം"}

MONTHS = {
    "en": "January February March April May June July August September October November December".split(),
    "hi": "जनवरी फ़रवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर अक्टूबर नवंबर दिसंबर".split(),
    "mr": "जानेवारी फेब्रुवारी मार्च एप्रिल मे जून जुलै ऑगस्ट सप्टेंबर ऑक्टोबर नोव्हेंबर डिसेंबर".split(),
    "kn": "ಜನವರಿ ಫೆಬ್ರವರಿ ಮಾರ್ಚ್ ಏಪ್ರಿಲ್ ಮೇ ಜೂನ್ ಜುಲೈ ಆಗಸ್ಟ್ ಸೆಪ್ಟೆಂಬರ್ ಅಕ್ಟೋಬರ್ ನವೆಂಬರ್ ಡಿಸೆಂಬರ್".split(),
    "ta": "ஜனவரி பிப்ரவரி மார்ச் ஏப்ரல் மே ஜூன் ஜூலை ஆகஸ்ட் செப்டம்பர் அக்டோபர் நவம்பர் டிசம்பர்".split(),
    "te": "జనవరి ఫిబ్రవరి మార్చి ఏప్రిల్ మే జూన్ జూలై ఆగస్టు సెప్టెంబర్ అక్టోబర్ నవంబర్ డిసెంబర్".split(),
    "ml": "ജനുവരി ഫെബ്രുവരി മാർച്ച് ഏപ്രിൽ മേയ് ജൂൺ ജൂലൈ ഓഗസ്റ്റ് സെപ്റ്റംബർ ഒക്ടോബർ നവംബർ ഡിസംബർ".split(),
}

_CARDINAL_LANGS = ("en", "hi", "mr", "kn", "ta", "te", "ml")


def supported(lang: str) -> bool:
    return lang in _CARDINAL_LANGS


def digit_languages() -> List[str]:
    return sorted(_DIGITS)


def digits(s: str, lang: str) -> Optional[str]:
    """Read a string of digits one by one ("4829" -> "four eight two nine")."""
    table = _DIGITS.get(lang)
    if table is None:
        return None
    return " ".join(table[int(c)] for c in s if c.isdigit())


# --------------------------------------------------------------------------- 0..99


def _en_99(n: int) -> str:
    if n < 20:
        return _EN_ONES[n]
    t, u = divmod(n, 10)
    return _EN_TENS[t] + ("-" + _EN_ONES[u] if u else "")


def _kn_join(tens_word: str, unit_word: str) -> str:
    stem = tens_word[:-1]  # drop the final vowel sign "ು" -> ends in "ತ್ತ" (inherent a)
    first = unit_word[0]
    if first in _KN_VOWEL_SIGN:
        return stem + _KN_VOWEL_SIGN[first] + unit_word[1:]
    # consonant-initial units (ಮೂರು, ನಾಲ್ಕು): ಇಪ್ಪತ್ + ಮೂರು
    return stem[:-1] + unit_word if stem.endswith("ತ್ತ") else stem + unit_word


def _kn_99(n: int) -> str:
    if n < 20:
        return _KN_0_19[n]
    t, u = divmod(n, 10)
    return _KN_TENS[t] if u == 0 else _kn_join(_KN_TENS[t], _KN_0_19[u])


def _ta_join_form(word: str) -> str:
    # spoken joining form: இருபது -> இருபத்தி, தொண்ணூறு -> தொண்ணூற்றி, ஆயிரம் -> ஆயிரத்தி
    if word.endswith("து"):
        return word[:-2] + "த்தி"
    if word.endswith("று"):
        return word[:-2] + "ற்றி"
    if word.endswith("ம்"):
        return word[:-2] + "த்தி"
    return word


def _ta_99(n: int) -> str:
    if n < 20:
        return _TA_0_19[n]
    t, u = divmod(n, 10)
    return _TA_TENS[t] if u == 0 else _ta_join_form(_TA_TENS[t]) + " " + _TA_0_19[u]


def _te_99(n: int) -> str:
    if n < 20:
        return _TE_0_19[n]
    t, u = divmod(n, 10)
    return _TE_TENS[t] if u == 0 else _TE_TENS[t] + " " + _TE_0_19[u]


def _ml_join_form(word: str) -> str:
    if word.endswith("ത്"):
        return word[:-2] + "ത്തി"
    if word.endswith("റ്"):
        return word[:-2] + "റ്റി"
    if word.endswith("ം"):
        return word[:-1] + "ത്തി"
    return word


def _ml_99(n: int) -> str:
    if n < 20:
        return _ML_0_19[n]
    t, u = divmod(n, 10)
    return _ML_TENS[t] if u == 0 else _ml_join_form(_ML_TENS[t]) + " " + _ML_0_19[u]


_UNDER_100 = {
    "en": _en_99,
    "hi": lambda n: _HI_0_99[n],
    "mr": lambda n: _MR_0_99[n],
    "kn": _kn_99,
    "ta": _ta_99,
    "te": _te_99,
    "ml": _ml_99,
}


def _hundreds(h: int, rest: int, lang: str) -> List[str]:
    if h == 0:
        return []
    if lang == "en":
        return [_EN_ONES[h], "hundred"]
    if lang == "hi":
        return [_HI_0_99[h], "सौ"]
    if lang == "mr":
        return ["शंभर"] if h == 1 else [_MR_0_99[h] + "शे"]
    if lang == "kn":
        return [_KN_HUNDREDS[h]]
    if lang == "ta":
        w = _TA_HUNDREDS[h]
        return [_ta_join_form(w) if rest else w]
    if lang == "te":
        if h == 1:
            return ["వంద"]
        return [_TE_0_19[h], "వందల" if rest else "వందలు"]
    if lang == "ml":
        w = _ML_HUNDREDS[h]
        return [_ml_join_form(w) if rest and w.endswith("ം") else w]
    raise KeyError(lang)


_SCALE = {
    # lang: (thousand, lakh, crore); Telugu uses plural/oblique forms below
    "en": ("thousand", "lakh", "crore"),
    "hi": ("हज़ार", "लाख", "करोड़"),
    "mr": ("हजार", "लाख", "कोटी"),
    "kn": ("ಸಾವಿರ", "ಲಕ್ಷ", "ಕೋಟಿ"),
    "ta": ("ஆயிரம்", "லட்சம்", "கோடி"),
    "ml": ("ആയിരം", "ലക്ഷം", "കോടി"),
}
_TE_SCALE = {
    # (one, plural, joined to a following number)
    "thousand": ("వెయ్యి", "వేలు", "వేల"),
    "lakh": ("లక్ష", "లక్షలు", "లక్షల"),
    "crore": ("కోటి", "కోట్లు", "కోట్ల"),
}


def _scale_words(count: int, scale_idx: int, rest: int, lang: str) -> List[str]:
    if count == 0:
        return []
    if lang == "te":
        name = ("thousand", "lakh", "crore")[scale_idx]
        one, plural, joined = _TE_SCALE[name]
        if count == 1:
            return [one]
        return cardinal(count, lang).split() + [joined if rest else plural]
    word = _SCALE[lang][scale_idx]
    if lang == "ta" and rest and scale_idx == 0:
        word = _ta_join_form(word)
    if lang == "ml" and rest and scale_idx == 0:
        word = _ml_join_form(word)
    if count == 1 and lang in ("ta", "ml") and scale_idx == 0:
        return [word]  # ஆயிரம் / ആയിരം alone means one thousand
    if count == 1 and lang == "kn" and scale_idx == 0:
        return [_KN_0_19[1], word]
    return cardinal(count, lang).split() + [word]


def cardinal(n: int, lang: str) -> Optional[str]:
    """Cardinal number words with Indian grouping, or None if the language has no table."""
    if lang not in _UNDER_100:
        return None
    n = int(n)
    if n < 0:
        neg = {"en": "minus", "hi": "माइनस", "mr": "उणे", "kn": "ಮೈನಸ್", "ta": "மைனஸ்", "te": "మైనస్", "ml": "മൈനസ്"}
        return neg[lang] + " " + cardinal(-n, lang)
    if n < 100:
        return _UNDER_100[lang](n)
    crore, r = divmod(n, 10 ** 7)
    lakh, r = divmod(r, 10 ** 5)
    thousand, r = divmod(r, 1000)
    hundred, rest = divmod(r, 100)
    parts: List[str] = []
    parts += _scale_words(crore, 2, lakh or thousand or hundred or rest, lang)
    parts += _scale_words(lakh, 1, thousand or hundred or rest, lang)
    parts += _scale_words(thousand, 0, hundred or rest, lang)
    parts += _hundreds(hundred, rest, lang)
    if rest:
        if lang == "en" and parts:
            parts.append("and")
        parts.append(_UNDER_100[lang](rest))
    return " ".join(parts)


_EN_ORD = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth",
           "twelve": "twelfth"}


def ordinal_en(n: int) -> str:
    words = cardinal(n, "en") or str(n)
    head, sep, last = words.rpartition("-") if "-" in words.split()[-1] else words.rpartition(" ")
    if last in _EN_ORD:
        last = _EN_ORD[last]
    elif last.endswith("y"):
        last = last[:-1] + "ieth"
    else:
        last = last + "th"
    return head + sep + last


def year(n: int, lang: str) -> Optional[str]:
    if lang == "en" and 1100 <= n <= 1999 and n % 100 != 0:
        hi_, lo = divmod(n, 100)
        return _en_99(hi_) + " " + (("oh " + _EN_ONES[lo]) if lo < 10 else _en_99(lo))
    if lang == "en" and 2000 <= n <= 2099:
        return "two thousand" + (" " + _en_99(n - 2000) if n > 2000 else "")
    return cardinal(n, lang)
