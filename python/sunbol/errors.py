"""Typed errors. Every failure in Sunbol reaches the caller as one of these.

Each error carries a stable ``code`` (machine readable), a plain ``message``,
an optional ``hint`` (what to do next) and an optional ``param`` (which
argument was wrong). The CLI prints ``error [CODE]: message (hint)``; the
server returns ``{"error": {"code", "message", "hint", "param", "type"}}``.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

__all__ = [
    "SunbolError",
    "InvalidArgument",
    "ModelUnavailable",
    "Offline",
    "AudioDecodeError",
    "TooLong",
    "NotFound",
    "Unauthorized",
    "PayloadTooLarge",
    "CorruptModel",
    "EngineError",
    "http_status_for",
]


class SunbolError(Exception):
    """Base class. ``code`` is stable across versions."""

    code: str = "SUNBOL_ERROR"
    http_status: int = 500
    error_type: str = "server_error"

    def __init__(
        self,
        code: Optional[str] = None,
        message: Optional[str] = None,
        hint: Optional[str] = None,
        param: Optional[str] = None,
    ) -> None:
        # Allow both SunbolError(code, message, ...) and Subclass(message, ...).
        if message is None and code is not None and type(self) is not SunbolError:
            message, code = code, None
        if code is not None:
            self.code = code
        self.message = message or self.code
        self.hint = hint
        self.param = param
        super().__init__(self.message)

    def __str__(self) -> str:  # "message (hint)"
        if self.hint:
            return f"{self.message} ({self.hint})"
        return self.message

    def cli_line(self) -> str:
        return f"error [{self.code}]: {self}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "message": str(self),
            "hint": self.hint,
            "param": self.param,
            "type": self.error_type,
        }

    def __reduce__(self):  # picklable across processes
        return (_rebuild, (type(self), self.code, self.message, self.hint, self.param))


def _rebuild(cls, code, message, hint, param):
    err = cls.__new__(cls)
    SunbolError.__init__(err, code, message, hint, param)
    return err


class InvalidArgument(SunbolError, ValueError):
    code = "INVALID_ARGUMENT"
    http_status = 400
    error_type = "invalid_request_error"


class ModelUnavailable(SunbolError):
    code = "MODEL_UNAVAILABLE"
    http_status = 503
    error_type = "server_error"


class Offline(ModelUnavailable):
    code = "OFFLINE"
    http_status = 503
    error_type = "server_error"


class AudioDecodeError(SunbolError, ValueError):
    code = "AUDIO_DECODE"
    http_status = 400
    error_type = "invalid_request_error"


class TooLong(SunbolError, ValueError):
    code = "TOO_LONG"
    http_status = 413
    error_type = "invalid_request_error"


class PayloadTooLarge(TooLong):
    code = "PAYLOAD_TOO_LARGE"
    http_status = 413


class NotFound(SunbolError, LookupError):
    code = "NOT_FOUND"
    http_status = 404
    error_type = "invalid_request_error"


class Unauthorized(SunbolError):
    code = "UNAUTHORIZED"
    http_status = 401
    error_type = "authentication_error"


class CorruptModel(ModelUnavailable):
    code = "CORRUPT_MODEL"
    http_status = 503


class EngineError(SunbolError):
    code = "ENGINE_ERROR"
    http_status = 500
    error_type = "server_error"


def http_status_for(err: BaseException) -> int:
    if isinstance(err, SunbolError):
        return err.http_status
    return 500
