"""Voice catalogue: which voices exist, per language, with an honest quality label.

Quality labels: "good" = rated Good in the v0.1 round-trip test (synthesised
speech transcribed back by Sunbol); "experimental" = did not pass the round-trip
test; may be hard to understand; "unmeasured" = not tested on the current code yet.

The studio voice (Indic Parler-TTS) is development only in this version.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from .languages import LANGUAGES

__all__ = ["catalogue", "STUDIO_GOOD"]

# Studio-voice languages rated Good by a round trip on the current code (WER <= 25 or CER <= 8).
# Only Hindi and Kannada were re-measured in this version (3 Dec 2026, 6 fixed sentences each: Hindi WER 6.06 /
# CER 1.28, Kannada WER 0 / CER 0). Every other studio row reports "unmeasured": earlier ratings were made on code
# that has since changed.
STUDIO_GOOD: tuple = ("hi", "kn")


def catalogue(language: Optional[str] = None) -> List[Dict[str, str]]:
    """List of {language, name, tier, quality, engine, description}."""
    from .tts.kokoro import KOKORO_VOICES
    from .tts.parler import PARLER_LANGUAGES, PARLER_SPEAKERS

    rows: List[Dict[str, str]] = []
    for name, (lang, _stem, label) in KOKORO_VOICES.items():
        rows.append({
            "language": lang, "name": name, "tier": "light",
            "quality": "good" if lang == "en" else "experimental",
            "engine": "kokoro", "description": label,
        })
    for lang in PARLER_LANGUAGES:
        quality = "good" if lang in STUDIO_GOOD else "unmeasured"
        speakers = PARLER_SPEAKERS.get(lang) or ("studio",)
        for spk in speakers:
            rows.append({
                "language": lang, "name": spk, "tier": "studio", "quality": quality, "engine": "indic-parler-tts",
                "description": f"{LANGUAGES[lang].name} studio voice" + ("" if spk == "studio" else f" ({spk})"),
            })
    if language:
        from .languages import normalise_code

        code = normalise_code(language, allow_auto=False)
        rows = [r for r in rows if r["language"] == code]
    rows.sort(key=lambda r: (r["language"], r["tier"] != "light", r["name"]))
    return rows
