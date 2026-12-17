"""Thin adapter between the eval runners and the Sunbol library (v0.1 spec §8).

Runners never import `sunbol` directly; they call `Engine.transcribe()` and get
a plain dict back, so they keep working whatever shape the core result takes
(attribute or dict access) and can be tested with a fake engine.

Returned dict:
  hyp, language, language_confidence, segments, words, warnings (list of codes),
  speed (dict or None), error (None or an error code), error_message, elapsed, audio_sec, rtf
"""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional

from ._io import SR, load_audio

# The evaluation-only speed mode name. It is never passed unless a runner is
# asked for the "speed_auto" mode explicitly with --modes (v0.1 spec §3).
EVAL_AUTO_SPEED_NAME = "auto"


class EngineUnavailable(RuntimeError):
    pass


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    try:
        return obj[name]
    except (TypeError, KeyError, IndexError):
        return getattr(obj, name, default)


def _plain(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if hasattr(x, "__dict__") and not isinstance(x, type):
        return {k: _plain(v) for k, v in vars(x).items() if not k.startswith("_")}
    return x


def normalise_result(res: Any) -> Dict[str, Any]:
    warnings = []
    for w in _get(res, "warnings", None) or []:
        code = _get(w, "code", None) if not isinstance(w, str) else w
        warnings.append(str(code if code is not None else w))
    return {
        "hyp": _get(res, "text", "") or "",
        "language": _get(res, "language", None),
        "language_confidence": _get(res, "language_confidence", None),
        "segments": _plain(_get(res, "segments", None) or []),
        "words": _plain(_get(res, "words", None) or []),
        "warnings": warnings,
        "speed": _plain(_get(res, "speed", None)),
    }


class Engine:
    """Wraps a `transcribe(audio, **opts)` callable (default: sunbol.Transcriber)."""

    def __init__(self, transcribe_fn: Optional[Callable[..., Any]] = None, *, allow_eval_speed: bool = False,
                 name: str = "sunbol"):
        self.name = name
        self.allow_eval_speed = allow_eval_speed
        self._fn = transcribe_fn
        if self._fn is None:
            self._fn = self._load_sunbol()

    def _load_sunbol(self) -> Callable[..., Any]:
        try:
            import sunbol  # noqa: F401
        except ImportError as e:
            raise EngineUnavailable("the sunbol package is not importable (core stream not landed?)") from e
        tr = sunbol.Transcriber()
        if self.allow_eval_speed:
            # evaluation only; mirrors the private switch in the core (v0.1 spec §3)
            setattr(tr, "_speed_auto_eval", True)
        self.version = getattr(sunbol, "__version__", "?")
        return tr.transcribe

    def transcribe(self, path: str, *, language: str = "auto", script: str = "auto", speed: Any = "off",
                   speed_kind: str = "auto", timestamps: bool = False, audio_sec: Optional[float] = None,
                   ) -> Dict[str, Any]:
        if isinstance(speed, str) and speed.strip().lower() == EVAL_AUTO_SPEED_NAME and not self.allow_eval_speed:
            raise ValueError("speed auto is evaluation-only; start the engine with allow_eval_speed=True")
        if audio_sec is None:
            try:
                audio_sec = len(load_audio(path)) / SR
            except Exception:
                audio_sec = None
        t0 = time.perf_counter()
        out: Dict[str, Any]
        try:
            res = self._fn(str(path), language=language, script=script, speed=speed,
                           speed_kind=speed_kind, timestamps=timestamps)
            out = normalise_result(res)
            out["error"] = None
            out["error_message"] = None
        except Exception as e:  # recorded, never hidden
            code = getattr(e, "code", None)  # SunbolError and subclasses carry a named code
            if not (isinstance(code, str) and code):
                code = "EXCEPTION:" + type(e).__name__
            out = {"hyp": "", "language": None, "language_confidence": None, "segments": [], "words": [],
                   "warnings": [], "speed": None, "error": str(code), "error_message": str(e)[:300]}
        el = time.perf_counter() - t0
        out["elapsed"] = round(el, 3)
        out["audio_sec"] = None if audio_sec is None else round(audio_sec, 3)
        out["rtf"] = round(el / audio_sec, 4) if audio_sec else None
        return out


def load_engine(spec: Optional[str] = None, *, allow_eval_speed: bool = False) -> Engine:
    """`spec` = None for Sunbol, or 'module:callable' returning a transcribe function (tests, baselines)."""
    if not spec:
        return Engine(allow_eval_speed=allow_eval_speed)
    import importlib

    mod, _, attr = spec.partition(":")
    fn = getattr(importlib.import_module(mod), attr or "transcribe")
    return Engine(fn() if getattr(fn, "_factory", False) else fn, allow_eval_speed=allow_eval_speed, name=spec)
