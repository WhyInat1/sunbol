"""Local OpenAI-compatible server (``sunbol serve``), built on Starlette.

Security defaults: binds 127.0.0.1; a local API key is required (from
``SUNBOL_API_KEY`` or a key file under SUNBOL_HOME, created on first start and
printed only on a terminal); keys are compared with ``hmac.compare_digest``; a
server without a key may listen only on loopback and then also checks the Host
header (DNS rebinding) and refuses cross-site browser requests. Request bodies
are capped at 25 MB and audio at 180 minutes. No request content is logged.

Routes: POST /v1/audio/transcriptions, POST /v1/audio/speech, GET /v1/models,
GET /health. Errors: ``{"error": {"code", "message", "hint", "param", "type"}}``.
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import os
import secrets
import stat
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from .audio import MAX_AUDIO_SECONDS
from .errors import InvalidArgument, NotFound, PayloadTooLarge, SunbolError, Unauthorized
from .languages import normalise_code
from .speed import make_setting

__all__ = ["create_app", "load_or_create_key", "key_path", "is_loopback", "MAX_BODY_BYTES", "STT_MODELS", "TTS_MODELS"]

MAX_BODY_BYTES = 25 * 1024 * 1024
MAX_SPEECH_INPUT = 4096
STT_MODELS = ("sunbol", "sunbol-stt", "whisper-1", "gpt-4o-transcribe", "gpt-4o-mini-transcribe")
TTS_MODELS = ("sunbol", "sunbol-tts", "tts-1", "tts-1-hd", "gpt-4o-mini-tts")
_FORMATS_STT = ("json", "text", "verbose_json")
_LOOPBACK_NAMES = ("localhost", "127.0.0.1", "::1", "[::1]")


def is_loopback(host: str) -> bool:
    h = (host or "").strip().strip("[]")
    if h == "localhost":
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def key_path(home: Optional[Path] = None) -> Path:
    from .models import home as sunbol_home

    return Path(home or sunbol_home()) / "server.key"


def load_or_create_key(home: Optional[Path] = None) -> tuple:
    """(key, source) where source is "env" or the key file path. Creates a 0600 key file if needed."""
    env = os.environ.get("SUNBOL_API_KEY")
    if env and env.strip():
        return env.strip(), "env"
    p = key_path(home)
    if p.exists():
        k = p.read_text("utf-8").strip()
        if len(k) >= 16:
            return k, str(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    k = secrets.token_urlsafe(32)
    fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(k + "\n")
    try:
        os.chmod(p, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:  # pragma: no cover
        pass
    return k, str(p)


def _error_body(err: SunbolError) -> Dict[str, Any]:
    return {"error": err.to_dict()}


def create_app(
    *,
    transcriber: Any = None,
    speaker: Any = None,
    api_key: Optional[str] = None,
    require_key: bool = True,
    max_body: int = MAX_BODY_BYTES,
    max_seconds: float = MAX_AUDIO_SECONDS,
    bind_host: str = "127.0.0.1",
    allowed_hosts: Optional[Iterable[str]] = None,
):
    from starlette.applications import Starlette
    from starlette.concurrency import run_in_threadpool
    from starlette.exceptions import HTTPException as StarletteHTTPException
    from starlette.requests import Request
    from starlette.responses import JSONResponse, PlainTextResponse, Response
    from starlette.routing import Route

    if require_key and not api_key:
        raise InvalidArgument("the server needs an API key", hint="pass api_key or require_key=False", param="api_key")
    if not require_key and not is_loopback(bind_host):
        raise InvalidArgument(
            "a server without a key may listen only on this computer (127.0.0.1)",
            hint="drop --no-key, or use --host 127.0.0.1",
            param="host",
        )
    key_bytes = api_key.encode("utf-8") if api_key else None
    hosts = set(allowed_hosts or ()) | set(_LOOPBACK_NAMES)
    state: Dict[str, Any] = {"transcriber": transcriber, "speaker": speaker, "status": "ok"}
    job_lock = threading.Semaphore(1)

    def get_transcriber():
        if state["transcriber"] is None:
            from .transcriber import Transcriber

            state["transcriber"] = Transcriber(max_seconds=max_seconds)
        return state["transcriber"]

    def get_speaker():
        if state["speaker"] is None:
            from .tts import Speaker

            state["speaker"] = Speaker()
        return state["speaker"]

    def err(e: SunbolError) -> JSONResponse:
        return JSONResponse(_error_body(e), status_code=e.http_status)

    def internal(exc: Optional[BaseException] = None) -> JSONResponse:
        # the error type only: never the request content or the message (it may quote user data)
        sys.stderr.write(f"sunbol: unexpected server error ({type(exc).__name__ if exc else 'unknown'})\n")
        e = SunbolError("INTERNAL", "the server hit an unexpected error", hint="see the server console")
        return JSONResponse(_error_body(e), status_code=500)

    def check_access(request: Request) -> Optional[JSONResponse]:
        if key_bytes is not None:
            auth = request.headers.get("authorization", "")
            given = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
            if not given:
                given = request.headers.get("x-api-key", "").strip()
            if not hmac.compare_digest(given.encode("utf-8"), key_bytes):
                return err(Unauthorized("missing or wrong API key",
                                        hint="send Authorization: Bearer <key>; the key is printed by `sunbol serve`"))
            return None
        # no-key mode: loopback only, so guard against DNS rebinding and cross-site pages
        host = request.headers.get("host", "").rsplit(":", 1)[0] if not request.headers.get("host", "").startswith("[") \
            else request.headers.get("host", "").split("]")[0] + "]"
        if host not in hosts:
            return err(Unauthorized("this server only answers requests addressed to localhost", param="host"))
        origin = request.headers.get("origin")
        if origin:
            from urllib.parse import urlparse

            oh = urlparse(origin).hostname or ""
            if not is_loopback(oh):
                return err(Unauthorized("cross-site requests are not allowed", param="origin"))
        return None

    async def read_body(request: Request) -> bytes:
        cl = request.headers.get("content-length")
        if cl is not None:
            try:
                declared = int(cl)
            except ValueError:
                raise InvalidArgument("bad Content-Length header") from None
            if declared > max_body:
                raise PayloadTooLarge(f"the request is larger than {max_body // (1024 * 1024)} MB",
                                      hint="send a shorter or compressed recording", param="file")
        chunks = []
        total = 0
        async for part in request.stream():
            total += len(part)
            if total > max_body:
                raise PayloadTooLarge(f"the request is larger than {max_body // (1024 * 1024)} MB",
                                      hint="send a shorter or compressed recording", param="file")
            chunks.append(part)
        body = b"".join(chunks)
        request._body = body  # let form()/json() reuse it
        return body

    async def health(request: Request):
        return JSONResponse({"status": state["status"]})

    async def list_models(request: Request):
        denied = check_access(request)
        if denied:
            return denied
        data = [{"id": m, "object": "model", "created": 0, "owned_by": "sunbol"} for m in ("sunbol-stt", "sunbol-tts")]
        return JSONResponse({"object": "list", "data": data})

    async def transcriptions(request: Request):
        denied = check_access(request)
        if denied:
            return denied
        try:
            await read_body(request)
            ctype = request.headers.get("content-type", "")
            if "multipart/form-data" not in ctype:
                raise InvalidArgument("send the audio as multipart/form-data with a 'file' field", param="file")
            form = await request.form(max_files=1, max_fields=32, max_part_size=1024 * 1024)
            fields = {k: v for k, v in form.items() if isinstance(v, str)}
            # 1) speed first: refused before any audio is read; "auto" is refused here even if the
            #    library's evaluation switch is on.
            setting, _raw = make_setting(fields.get("speed", "off"), fields.get("speed_kind", "auto"), allow_auto=False)
            model = (fields.get("model") or "sunbol").strip()
            if model not in STT_MODELS:
                raise NotFound(f"unknown model \"{model}\"", hint="use \"sunbol\" (see GET /v1/models)", param="model")
            fmt = (fields.get("response_format") or "json").strip()
            if fmt not in _FORMATS_STT:
                raise InvalidArgument(f"response_format \"{fmt}\" is not supported",
                                      hint="use json, text or verbose_json", param="response_format")
            language = normalise_code(fields.get("language") or "auto")
            script = (fields.get("script") or "auto").strip()
            grans = [v for k, v in form.multi_items() if k.startswith("timestamp_granularities") and isinstance(v, str)]
            words = "word" in grans
            upload = form.get("file")
            if upload is None or isinstance(upload, str):
                raise InvalidArgument("the 'file' field with the audio is missing", param="file")
            data = await upload.read()
            await form.close()
            tr = get_transcriber()

            def job():
                with job_lock:
                    return tr.transcribe(data, language=language, script=script,
                                         speed=setting.value if setting.value is not None else "off",
                                         speed_kind=setting.kind, timestamps=words)

            res = await run_in_threadpool(job)
        except SunbolError as e:
            return err(e)
        except Exception as exc:
            return internal(exc)
        if fmt == "text":
            return PlainTextResponse(res["text"])
        if fmt == "json":
            return JSONResponse({
                "text": res["text"], "language": res["language"], "language_confidence": res["language_confidence"],
                "warnings": res["warnings"],
            })
        body = {
            "task": "transcribe",
            "language": res["language"],
            "language_confidence": res["language_confidence"],
            "duration": res["duration"],
            "text": res["text"],
            "segments": [dict(id=i, **s) for i, s in enumerate(res["segments"])],
            "warnings": res["warnings"],
            "speed": res["speed"],
        }
        if res.get("words") is not None:
            body["words"] = res["words"]
        return JSONResponse(body)

    async def speech(request: Request):
        denied = check_access(request)
        if denied:
            return denied
        try:
            raw = await read_body(request)
            try:
                payload = json.loads(raw.decode("utf-8") or "{}")
            except (UnicodeDecodeError, ValueError):
                raise InvalidArgument("the body must be JSON", param="input") from None
            if not isinstance(payload, dict):
                raise InvalidArgument("the body must be a JSON object", param="input")
            model = str(payload.get("model") or "sunbol").strip()
            if model not in TTS_MODELS:
                raise NotFound(f"unknown model \"{model}\"", hint="use \"sunbol\" (see GET /v1/models)", param="model")
            text = payload.get("input")
            if not isinstance(text, str) or not text.strip():
                raise InvalidArgument("'input' (the text to read aloud) is missing", param="input")
            if len(text) > MAX_SPEECH_INPUT:
                raise InvalidArgument(f"'input' is longer than {MAX_SPEECH_INPUT} characters", param="input")
            fmt = str(payload.get("response_format") or "wav").lower()
            if fmt != "wav":
                raise InvalidArgument(f"response_format \"{fmt}\" is not supported in this version",
                                      hint="use \"wav\"", param="response_format")
            voice = str(payload.get("voice") or "auto")
            language = normalise_code(payload.get("language") or "auto")
            sp = get_speaker()

            def job():
                with job_lock:
                    return sp.synthesize(text, language=language, voice=voice)

            res = await run_in_threadpool(job)
        except SunbolError as e:
            return err(e)
        except Exception as exc:
            return internal(exc)
        headers = {
            "X-Sunbol-Language": res.language,
            "X-Sunbol-Voice": res.voice.encode("ascii", "replace").decode(),
            "X-Sunbol-Warnings": json.dumps([w["code"] for w in res.warnings]),
            "X-Sunbol-Synthetic": "true",
        }
        return Response(res.wav, media_type="audio/wav", headers=headers)

    async def not_found(request: Request, exc: Exception):
        code = getattr(exc, "status_code", 404)
        if code == 400:
            e = InvalidArgument(f"bad request: {getattr(exc, 'detail', '')}".strip())
            return JSONResponse(_error_body(e), status_code=400)
        if code == 413:
            e = PayloadTooLarge("the request is too large", param="file")
            return JSONResponse(_error_body(e), status_code=413)
        if code == 405:
            e = InvalidArgument("method not allowed on this path")
            return JSONResponse(_error_body(e), status_code=405)
        e = NotFound(f"no such endpoint: {request.url.path}", hint="see /v1/models, /v1/audio/transcriptions, /v1/audio/speech")
        return JSONResponse(_error_body(e), status_code=404)

    async def server_error(request: Request, exc: Exception):
        e = SunbolError("INTERNAL", "the server hit an unexpected error", hint="see the server console")
        e.error_type = "server_error"
        return JSONResponse(_error_body(e), status_code=500)

    routes = [
        Route("/health", health, methods=["GET"]),
        Route("/v1/models", list_models, methods=["GET"]),
        Route("/v1/audio/transcriptions", transcriptions, methods=["POST"]),
        Route("/v1/audio/speech", speech, methods=["POST"]),
    ]
    app = Starlette(
        routes=routes,
        exception_handlers={StarletteHTTPException: not_found, 404: not_found, 405: not_found, Exception: server_error},
    )
    app.state.sunbol = state
    return app
