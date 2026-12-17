"""Text-to-speech: ``speak(text, language=...) -> WAV bytes``.

Voices: "light" (Kokoro on CPU: English, and an experimental Hindi voice) and "studio"
(Indic Parler-TTS: 22 Indian languages and English; slow on CPU). "auto" picks
the light voice for English, the studio voice for other languages, and the
experimental Hindi light voice when the studio voice is not available.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from .. import models
from ..audio import write_wav_bytes
from ..errors import EngineError, InvalidArgument, ModelUnavailable, SunbolError
from ..languages import LANGUAGES, normalise_code
from ..text.chunk import chunks as split_chunks
from ..text.normalize import normalize
from ..text.script import LANGUAGE_FOR_SCRIPT, dominant_script

__all__ = ["speak", "synthesize", "Speaker", "SpeechResult", "MAX_TEXT_CHARS", "VOICE_TIERS", "synthetic_mark",
           "SYNTHETIC_COMMENT"]

MAX_TEXT_CHARS = 20000
VOICE_TIERS = ("auto", "studio", "light")
_LIGHT_LANGS = ("en", "hi")
PAUSE_S = 0.12
CROSSFADE_S = 0.025
TARGET_RMS_DB = -20.0
PEAK_DB = -1.0


@dataclass
class SpeechResult:
    audio: np.ndarray
    sample_rate: int
    voice: str
    tier: str
    language: str
    warnings: List[dict] = field(default_factory=list)
    synthetic: bool = True  # always: this is AI-generated speech

    @property
    def wav(self) -> bytes:
        """WAV bytes, marked as AI-generated in a RIFF LIST/INFO chunk (read it with sunbol.audio.read_wav_info)."""
        return write_wav_bytes(self.audio, self.sample_rate, info=synthetic_mark())

    def as_dict(self) -> Dict[str, Any]:
        return {"sample_rate": self.sample_rate, "voice": self.voice, "tier": self.tier, "language": self.language,
                "duration": round(self.duration, 3), "warnings": list(self.warnings), "synthetic": True}

    @property
    def duration(self) -> float:
        return len(self.audio) / float(self.sample_rate)


SYNTHETIC_COMMENT = "AI-generated synthetic speech (Sunbol)"


def synthetic_mark() -> Dict[str, str]:
    from .._version import __version__

    return {"ISFT": f"Sunbol {__version__}", "ICMT": SYNTHETIC_COMMENT}


def _warn(ws: List[dict], code: str, message: str) -> None:
    if not any(w["code"] == code for w in ws):
        ws.append({"code": code, "message": message})


def join_audio(parts: List[np.ndarray], sr: int) -> np.ndarray:
    """Join with short pauses and a crossfade at each edge, then one loudness target and a peak limit."""
    parts = [np.asarray(p, np.float32) for p in parts if p is not None and len(p)]
    if not parts:
        return np.zeros(0, np.float32)
    fade = int(CROSSFADE_S * sr)
    pause = np.zeros(int(PAUSE_S * sr), np.float32)
    out: List[np.ndarray] = []
    for i, p in enumerate(parts):
        p = p.copy()
        if len(p) > 2 * fade and fade > 0:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            if i > 0:
                p[:fade] *= ramp
            if i < len(parts) - 1:
                p[-fade:] *= ramp[::-1]
        out.append(p)
        if i < len(parts) - 1:
            out.append(pause)
    y = np.concatenate(out)
    rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
    if rms > 1e-6:
        y = y * (10 ** (TARGET_RMS_DB / 20) / rms)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    limit = 10 ** (PEAK_DB / 20)
    if peak > limit:
        y = y * (limit / peak)
    return y.astype(np.float32)


class Speaker:
    """Reusable text-to-speech front door. Engines load lazily; they can be injected for tests."""

    def __init__(self, *, light: Any = None, studio: Any = None, threads: Optional[int] = None) -> None:
        self._light = light
        self._studio = studio
        self._injected = {"light": light is not None, "studio": studio is not None}
        self.threads = threads
        self._lock = threading.RLock()

    # -- engines
    def studio_ready(self, language: str) -> bool:
        from .parler import PARLER_LANGUAGES, studio_python

        if language not in PARLER_LANGUAGES:
            return False
        if self._injected["studio"] or self._studio is not None:
            return True
        return bool(studio_python()) and models.usable("indic-parler-tts") and models.usable("flan-t5-large-tokenizer")

    def light_ready(self, language: str) -> bool:
        if language not in _LIGHT_LANGS:
            return False
        if self._injected["light"] or self._light is not None:
            return True
        return models.usable("kokoro-82m")

    def _get_light(self):
        with self._lock:
            if self._light is None:
                from .kokoro import KokoroEngine

                self._light = KokoroEngine(models.ensure("kokoro-82m"), threads=self.threads)
            return self._light

    def _get_studio(self):
        with self._lock:
            if self._studio is None:
                from .parler import ParlerEngine

                model_dir = models.ensure("indic-parler-tts")
                tok_dir = models.ensure("flan-t5-large-tokenizer")
                self._studio = ParlerEngine(model_dir, tok_dir, threads=self.threads)
            return self._studio

    def resolve(self, language: str, voice: str) -> tuple:
        """(tier, voice name or None). Raises a clear error when nothing fits."""
        from .kokoro import KOKORO_VOICES
        from .parler import PARLER_LANGUAGES, PARLER_SPEAKERS

        v = (voice or "auto").strip()
        lv = v.lower()
        if lv in KOKORO_VOICES:
            if KOKORO_VOICES[lv][0] != language:
                raise InvalidArgument(f"the voice \"{v}\" speaks {LANGUAGES[KOKORO_VOICES[lv][0]].name}, not {LANGUAGES[language].name}",
                                      hint="see sunbol.voices.catalogue()", param="voice")
            return "light", lv
        for n in PARLER_SPEAKERS.get(language, ()):
            if n.lower() == lv:
                return "studio", n
        for lang, names in PARLER_SPEAKERS.items():
            for n in names:
                if n.lower() == lv:
                    raise InvalidArgument(f"the voice \"{n}\" is a {LANGUAGES[lang].name} voice", param="voice",
                                          hint="see sunbol.voices.catalogue()")
        if lv in ("light", "basic"):
            if language not in _LIGHT_LANGS:
                raise InvalidArgument(f"there is no light voice for {LANGUAGES[language].name} yet",
                                      hint="use voice=\"studio\"", param="voice")
            return "light", None
        if lv == "studio":
            if language not in PARLER_LANGUAGES:  # pragma: no cover - all 22 + en are covered
                raise InvalidArgument(f"there is no studio voice for {language}", param="voice")
            return "studio", None
        if lv in ("auto", "default", "alloy", "echo", "fable", "onyx", "nova", "shimmer", "ash", "coral", "sage",
                  "ballad", "verse"):
            if language == "en":
                return ("light", None) if self.light_ready("en") else ("studio", None)
            if self.studio_ready(language):
                return "studio", None
            if language == "hi" and self.light_ready("hi"):
                return "light", None
            return "studio", None  # will raise the precise reason on load
        raise InvalidArgument(f"unknown voice \"{v}\"", hint="use auto, studio, light or a name from sunbol.voices.catalogue()",
                              param="voice")

    def synthesize(self, text: str, *, language: str = "auto", voice: str = "auto") -> SpeechResult:
        if not isinstance(text, str):
            raise InvalidArgument("text must be a string", param="input")
        if not text.strip():
            raise InvalidArgument("text is empty", hint="pass the words to read aloud", param="input")
        if len(text) > MAX_TEXT_CHARS:
            raise InvalidArgument(f"text is {len(text)} characters; the limit is {MAX_TEXT_CHARS}",
                                  hint="split it into parts", param="input")
        if voice is not None and not isinstance(voice, str):
            raise InvalidArgument("voice must be a string", param="voice")
        lang = normalise_code(language)
        warnings: List[dict] = []
        if lang == "auto":
            sc = dominant_script(text) or "Latn"
            lang = LANGUAGE_FOR_SCRIPT.get(sc, "en")
        else:
            sc = dominant_script(text)
            want = LANGUAGES[lang].script
            if sc and sc != want and sc != "Latn":
                _warn(warnings, "script_mismatch", f"the text is in {sc} script but the language is {LANGUAGES[lang].name}")
        tier, name = self.resolve(lang, voice or "auto")
        if tier == "studio":
            if not self._injected["studio"] and self._studio is None:
                s = models.spec("indic-parler-tts")
                if s.dev_mirror and not models.dev_mirrors_allowed():
                    raise ModelUnavailable(
                        "the studio voice model is only available from a development mirror in this version",
                        hint="use voice=\"light\" for English or Hindi; for development and testing only, set "
                             "SUNBOL_ALLOW_DEV_MIRRORS=1",
                        param="voice",
                    )
            engine = self._get_studio()
            if not self._injected["studio"] and models.spec("indic-parler-tts").dev_mirror:
                warnings.append(dict(models.DEV_MIRROR_WARNING))
        else:
            engine = self._get_light()
        norm = normalize(text, lang)
        for w in norm.warnings:
            _warn(warnings, w["code"], w["message"])
        pieces = split_chunks(norm.text, max_chars=240 if tier == "studio" else 300)
        parts: List[np.ndarray] = []
        unknown = 0
        for piece in pieces:
            if tier == "studio":
                audio, info = engine.synthesize(piece, lang, name)
            else:
                audio, info = engine.synthesize(piece, lang, name)
            for w in info.get("warnings") or []:
                _warn(warnings, w["code"], w["message"])
            if info.get("truncated"):
                _warn(warnings, "truncated", "part of the text was too long for one pass and was cut short")
            unknown += int(info.get("unknown_symbols", 0))
            if audio is None or len(audio) < 2:
                raise EngineError("the voice produced no audio for part of the text",
                                  hint="try shorter sentences or another voice", param="input")
            if not np.all(np.isfinite(audio)):
                audio = np.nan_to_num(audio).astype(np.float32)
                _warn(warnings, "audio_repaired", "damaged samples in the generated audio were silenced")
            parts.append(audio)
        if unknown:
            _warn(warnings, "unknown_symbols", f"{unknown} sounds could not be voiced and were skipped")
        sr = int(getattr(engine, "sample_rate", 24000))
        y = join_audio(parts, sr)
        label = name or tier
        return SpeechResult(y, sr, label, tier, lang, warnings)


_DEFAULT: Optional[Speaker] = None
_DEFAULT_LOCK = threading.Lock()


def _default() -> Speaker:
    global _DEFAULT
    with _DEFAULT_LOCK:
        if _DEFAULT is None:
            _DEFAULT = Speaker()
        return _DEFAULT


def synthesize(text: str, *, language: str = "auto", voice: str = "auto") -> SpeechResult:
    return _default().synthesize(text, language=language, voice=voice)


def speak(text: str, *, language: str = "auto", voice: str = "auto", out: Union[None, str, Path] = None) -> bytes:
    """Read ``text`` aloud. Returns WAV bytes; also writes them to ``out`` if given."""
    res = synthesize(text, language=language, voice=voice)
    data = res.wav
    if out is not None:
        Path(out).write_bytes(data)
    return data
