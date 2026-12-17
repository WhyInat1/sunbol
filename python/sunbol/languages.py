"""Language registry: the 22 scheduled Indian languages plus English.

``measured`` marks the languages measured in the v0.1 evaluation (13 Indian
languages plus English). Quality labels are honest: languages that were not
measured are "unmeasured", never "good".
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

from .errors import InvalidArgument

__all__ = ["Language", "LANGUAGES", "INDIAN", "get", "normalise_code", "names", "script_of_language"]


@dataclass(frozen=True)
class Language:
    code: str
    name: str
    native: str
    script: str  # ISO 15924 of the text Sunbol writes for this language
    stt_engine: str  # "indicconformer" | "whisper"
    measured: bool
    stt_quality: str  # "good" | "fair" | "unmeasured" | "experimental"
    note: str = ""

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)


_L = Language
_LIST: List[Language] = [
    _L("as", "Assamese", "অসমীয়া", "Beng", "indicconformer", True, "good"),
    _L("bn", "Bengali", "বাংলা", "Beng", "indicconformer", True, "good"),
    _L("brx", "Bodo", "बड़ो", "Deva", "indicconformer", False, "unmeasured"),
    _L("doi", "Dogri", "डोगरी", "Deva", "indicconformer", False, "unmeasured"),
    _L("gu", "Gujarati", "ગુજરાતી", "Gujr", "indicconformer", True, "good"),
    _L("hi", "Hindi", "हिन्दी", "Deva", "indicconformer", True, "good"),
    _L("kn", "Kannada", "ಕನ್ನಡ", "Knda", "indicconformer", True, "good"),
    _L("kok", "Konkani", "कोंकणी", "Deva", "indicconformer", False, "unmeasured"),
    _L("ks", "Kashmiri", "کٲشُر", "Arab", "indicconformer", False, "unmeasured"),
    _L("mai", "Maithili", "मैथिली", "Deva", "indicconformer", False, "unmeasured"),
    _L("ml", "Malayalam", "മലയാളം", "Mlym", "indicconformer", True, "good"),
    _L("mni", "Manipuri", "ꯃꯤꯇꯩꯂꯣꯟ", "Mtei", "indicconformer", False, "unmeasured"),
    _L("mr", "Marathi", "मराठी", "Deva", "indicconformer", True, "good"),
    _L("ne", "Nepali", "नेपाली", "Deva", "indicconformer", True, "fair"),
    _L("or", "Odia", "ଓଡ଼ିଆ", "Orya", "indicconformer", True, "good"),
    _L("pa", "Punjabi", "ਪੰਜਾਬੀ", "Guru", "indicconformer", True, "good"),
    _L("sa", "Sanskrit", "संस्कृतम्", "Deva", "indicconformer", False, "unmeasured"),
    _L("sat", "Santali", "ᱥᱟᱱᱛᱟᱲᱤ", "Olck", "indicconformer", False, "unmeasured"),
    _L("sd", "Sindhi", "सिन्धी", "Deva", "indicconformer", False, "experimental",
       "Output is in Devanagari; most Sindhi text online uses Arabic script (experimental)."),
    _L("ta", "Tamil", "தமிழ்", "Taml", "indicconformer", True, "fair"),
    _L("te", "Telugu", "తెలుగు", "Telu", "indicconformer", True, "good"),
    _L("ur", "Urdu", "اردو", "Arab", "indicconformer", True, "good"),
    _L("en", "English", "English", "Latn", "whisper", True, "good"),
]

LANGUAGES: Dict[str, Language] = {l.code: l for l in _LIST}
INDIAN: List[str] = [l.code for l in _LIST if l.code != "en"]

_ALIASES = {
    "hin": "hi", "hindi": "hi", "eng": "en", "english": "en", "en-in": "en", "en-us": "en", "en-gb": "en",
    "hi-in": "hi", "kan": "kn", "kannada": "kn", "tam": "ta", "tamil": "ta", "tel": "te", "telugu": "te",
    "mal": "ml", "malayalam": "ml", "mar": "mr", "marathi": "mr", "guj": "gu", "gujarati": "gu",
    "ben": "bn", "bengali": "bn", "bangla": "bn", "pan": "pa", "punjabi": "pa", "urd": "ur", "urdu": "ur",
    "asm": "as", "assamese": "as", "ori": "or", "ory": "or", "odia": "or", "oriya": "or", "nep": "ne",
    "nepali": "ne", "san": "sa", "sanskrit": "sa", "snd": "sd", "sindhi": "sd", "kas": "ks",
    "kashmiri": "ks", "mai": "mai", "maithili": "mai", "mni": "mni", "manipuri": "mni", "meitei": "mni",
    "sat": "sat", "santali": "sat", "brx": "brx", "bodo": "brx", "doi": "doi", "dogri": "doi",
    "kok": "kok", "konkani": "kok", "gom": "kok",
}


def normalise_code(code: Optional[str], *, allow_auto: bool = True, param: str = "language") -> str:
    """Return the canonical code ("hi", "en", ...) or "auto". Raises InvalidArgument."""
    if code is None:
        return "auto" if allow_auto else _bad(code, param)
    if not isinstance(code, str):
        raise InvalidArgument(
            f"language must be a text code such as \"hi\" or \"en\", not {type(code).__name__}",
            hint="see `sunbol models` or the language table for codes",
            param=param,
        )
    c = code.strip().lower().replace("_", "-")
    if c in ("", "auto"):
        if allow_auto:
            return "auto"
        return _bad(code, param)
    if c in LANGUAGES:
        return c
    if c in _ALIASES:
        return _ALIASES[c]
    base = c.split("-")[0]
    if base in LANGUAGES:
        return base
    return _bad(code, param)


def _bad(code, param):
    import difflib

    choices = sorted(LANGUAGES)
    near = difflib.get_close_matches(str(code).lower(), choices + sorted(_ALIASES), n=1)
    hint = "use one of: " + ", ".join(choices)
    if near:
        hint = f"did you mean \"{_ALIASES.get(near[0], near[0])}\"? " + hint
    raise InvalidArgument(f"unsupported language \"{code}\"", hint=hint, param=param)


def get(code: str) -> Language:
    return LANGUAGES[normalise_code(code, allow_auto=False)]


def names() -> Dict[str, str]:
    return {l.code: l.name for l in _LIST}


def script_of_language(code: str) -> str:
    return LANGUAGES[code].script
