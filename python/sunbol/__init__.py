"""Sunbol: listen and speak. Speech-to-text and text-to-speech for Indian languages and English.

    >>> import sunbol
    >>> r = sunbol.transcribe("clip.wav")            # language auto-detected
    >>> r.text, r.language, r.language_confidence, r.warnings
    >>> wav = sunbol.speak("नमस्ते", language="hi")   # WAV bytes
"""

from __future__ import annotations

import os as _os
import sys as _sys

if "onnxruntime" in _sys.modules and _os.environ.get("ORT_DISABLE_TELEMETRY") != "1":  # pragma: no cover - order dependent
    import warnings as _warnings

    _warnings.warn(
        "onnxruntime was imported before sunbol without ORT_DISABLE_TELEMETRY=1, so its telemetry client may "
        "already be running; import sunbol first or set ORT_DISABLE_TELEMETRY=1 in the environment",
        RuntimeWarning,
        stacklevel=2,
    )

# No telemetry. onnxruntime's Linux build carries Microsoft's 1DS telemetry client, which was seen opening
# a network connection during transcription unless ORT_DISABLE_TELEMETRY=1 is set before it starts.
_os.environ["ORT_DISABLE_TELEMETRY"] = "1"
for _k in ("HF_HUB_DISABLE_TELEMETRY", "HF_HUB_DISABLE_IMPLICIT_TOKEN", "DO_NOT_TRACK"):
    _os.environ.setdefault(_k, "1")

from ._version import __version__
from . import errors, voices
from .errors import (
    AudioDecodeError,
    InvalidArgument,
    ModelUnavailable,
    NotFound,
    Offline,
    SunbolError,
    TooLong,
)
from .models import set_runtime_env as _set_runtime_env
from .transcriber import Result, Transcriber, transcribe
from .tts import Speaker, SpeechResult, speak, synthesize

_set_runtime_env()

__all__ = [
    "__version__",
    "transcribe",
    "Transcriber",
    "Result",
    "speak",
    "synthesize",
    "Speaker",
    "SpeechResult",
    "voices",
    "errors",
    "SunbolError",
    "InvalidArgument",
    "ModelUnavailable",
    "Offline",
    "AudioDecodeError",
    "TooLong",
    "NotFound",
]
