"""Command line: ``sunbol transcribe | speak | serve | models | download``.

Errors print ``error [CODE]: message (hint)`` to stderr. Exit codes: 0 ok,
2 invalid argument, 1 any other error.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional, Sequence

from . import __version__
from .errors import InvalidArgument, SunbolError

__all__ = ["main", "models_for", "build_parser"]

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_INVALID = 2


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # argparse errors use our format and exit 2
        self.print_usage(sys.stderr)
        sys.stderr.write(f"error [INVALID_ARGUMENT]: {message}\n")
        raise SystemExit(EXIT_INVALID)


def build_parser() -> argparse.ArgumentParser:
    p = _Parser(prog="sunbol", description="Listen and speak: speech-to-text and text-to-speech for Indian languages "
                                           "and English, on your own computer.")
    p.add_argument("--version", action="version", version=f"sunbol {__version__}")
    sub = p.add_subparsers(dest="command", metavar="COMMAND", parser_class=_Parser)

    t = sub.add_parser("transcribe", help="turn speech in an audio file into text")
    t.add_argument("file", help="audio file (wav, mp3, m4a, ogg, flac ...)")
    t.add_argument("-l", "--language", default="auto", help="language code such as hi, kn, en (default: auto-detect)")
    t.add_argument("--script", default="auto", help="auto | native | roman (auto writes Hinglish in Roman letters)")
    t.add_argument("--speed", default="off", help="off, or how much the audio was sped up: a number from 1 to 10")
    t.add_argument("--speed-kind", default="auto", help="auto | stretched | resampled")
    t.add_argument("--timestamps", action="store_true", help="include word timings")
    t.add_argument("--json", action="store_true", help="print the full result as JSON")

    s = sub.add_parser("speak", help="read text aloud into a WAV file")
    s.add_argument("text", help="the text to read")
    s.add_argument("-l", "--language", default="auto", help="language code (default: from the text's script)")
    s.add_argument("-o", "--out", required=True, help="output WAV file")
    s.add_argument("--voice", default="auto", help="auto | studio | light | a voice name (see `sunbol voices`)")

    v = sub.add_parser("serve", help="run the local OpenAI-compatible server")
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8000)
    v.add_argument("--no-key", action="store_true", help="no API key (allowed only on 127.0.0.1)")

    m = sub.add_parser("models", help="list models and whether they are downloaded")
    m.add_argument("--download", nargs="+", metavar="MODEL", help="download these model ids")
    m.add_argument("--json", action="store_true")

    d = sub.add_parser("download", help="download the models for a language (or all) once, for offline use")
    d.add_argument("target", nargs="+", help="language code(s) such as en, hi, or 'all'")
    d.add_argument("--studio", action="store_true", help="also download the large studio voice model (development only in this version)")

    vo = sub.add_parser("voices", help="list voices")
    vo.add_argument("-l", "--language", default=None)
    vo.add_argument("--json", action="store_true")
    return p


def models_for(target: str, studio: bool = False) -> List[str]:
    """Model ids needed for a language ("en", "hi", ...) or "all"."""
    from .languages import INDIAN, normalise_code

    if target.strip().lower() == "all":
        ids = ["silero-vad", "whisper-tiny", "whisper-large-v3-turbo", "indicconformer-600m", "kokoro-82m"]
        if studio:
            ids += ["indic-parler-tts", "flan-t5-large-tokenizer"]
        return ids
    lang = normalise_code(target, allow_auto=False)
    ids = ["silero-vad", "whisper-tiny"]
    if lang == "en":
        ids += ["whisper-large-v3-turbo", "kokoro-82m"]
    else:
        ids += ["indicconformer-600m"]
        if lang == "hi":
            ids += ["kokoro-82m"]
    if studio:
        ids += ["indic-parler-tts", "flan-t5-large-tokenizer"]
    return ids


def _progress(label: str):
    last = [-1]

    def cb(p: float) -> None:
        pct = int(p * 100)
        if pct // 5 != last[0] // 5 and sys.stderr.isatty():
            sys.stderr.write(f"\r{label}: {pct}%")
            sys.stderr.flush()
        last[0] = pct

    return cb


def _cmd_transcribe(a) -> int:
    from .speed import make_setting
    from .transcriber import Transcriber

    # argument checks come first: speed "auto" is refused before the file is even looked at
    make_setting(a.speed, a.speed_kind, allow_auto=False)
    tr = Transcriber()
    tr.check_args(language=a.language, script=a.script, speed=a.speed, speed_kind=a.speed_kind)
    res = tr.transcribe(a.file, language=a.language, script=a.script, speed=a.speed, speed_kind=a.speed_kind,
                        timestamps=a.timestamps)
    if a.json:
        print(json.dumps(dict(res), ensure_ascii=False, indent=2))
    else:
        print(res["text"])
        for w in res["warnings"]:
            sys.stderr.write(f"warning [{w['code']}]: {w['message']}\n")
    return EXIT_OK


def _cmd_speak(a) -> int:
    from .tts import synthesize

    res = synthesize(a.text, language=a.language, voice=a.voice)
    with open(a.out, "wb") as f:
        f.write(res.wav)
    for w in res.warnings:
        sys.stderr.write(f"warning [{w['code']}]: {w['message']}\n")
    sys.stderr.write(f"saved {a.out} ({res.duration:.1f} s, {res.tier} voice {res.voice}; AI-generated voice, "
                     f"marked in the file)\n")
    return EXIT_OK


def _cmd_serve(a) -> int:
    from .app import create_app, is_loopback, load_or_create_key

    if a.no_key and not is_loopback(a.host):
        raise InvalidArgument("a server without a key may listen only on this computer (127.0.0.1)",
                              hint="drop --no-key, or use --host 127.0.0.1", param="host")
    key = None
    if not a.no_key:
        key, source = load_or_create_key()
        if source == "env":
            sys.stderr.write("sunbol: using the API key from SUNBOL_API_KEY\n")
        elif sys.stdout.isatty():
            sys.stdout.write(f"API key: {key}\n(saved in {source})\n")
        else:
            sys.stdout.write(f"API key saved in {source}; read it from that file\n")
        sys.stdout.flush()
    if not is_loopback(a.host):
        sys.stderr.write("sunbol: warning: listening beyond this computer; anyone with the key can use it\n")
    try:
        import uvicorn
    except Exception:
        from .errors import ModelUnavailable

        raise ModelUnavailable("the server needs extra packages", hint="pip install \"sunbol[server]\"")
    app = create_app(api_key=key, require_key=not a.no_key, bind_host=a.host)
    sys.stderr.write(f"sunbol: serving on http://{a.host}:{a.port} (OpenAI-compatible /v1)\n")
    uvicorn.run(app, host=a.host, port=a.port, server_header=False, proxy_headers=False, access_log=False,
                log_level="warning")
    return EXIT_OK


def _cmd_models(a) -> int:
    from . import models

    if a.download:
        for mid in a.download:
            models.ensure(mid, progress=_progress(mid))
            sys.stderr.write(f"\n{mid}: ready\n" if sys.stderr.isatty() else f"{mid}: ready\n")
    rows = models.status()
    if a.json:
        print(json.dumps(rows, indent=2))
        return EXIT_OK
    for r in rows:
        flag = "downloaded" if r["downloaded"] else "not downloaded"
        extra = "" if r["allowed"] else "  (development mirror: needs SUNBOL_ALLOW_DEV_MIRRORS=1)"
        print(f"{r['id']:<26} {r['size_mb']:>8.1f} MB  {r['licence']:<11} {flag}{extra}")
    return EXIT_OK


def _cmd_download(a) -> int:
    from . import models

    ids: List[str] = []
    for t in a.target:
        for mid in models_for(t, a.studio):
            if mid not in ids:
                ids.append(mid)
    skipped = []
    for mid in ids:
        if not models.is_allowed(mid):
            skipped.append(mid)
            continue
        models.ensure(mid, progress=_progress(mid))
        sys.stderr.write(f"{mid}: ready\n")
    for mid in skipped:
        sys.stderr.write(f"{mid}: skipped (development mirror only; set SUNBOL_ALLOW_DEV_MIRRORS=1 for development "
                         f"and testing)\n")
    if skipped and len(skipped) == len(ids):
        return EXIT_ERROR
    return EXIT_OK


def _cmd_voices(a) -> int:
    from .voices import catalogue

    rows = catalogue(a.language)
    if a.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return EXIT_OK
    for r in rows:
        print(f"{r['language']:<4} {r['tier']:<7} {r['name']:<10} {r['quality']:<13} {r['description']}")
    return EXIT_OK


def main(argv: Optional[Sequence[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass
    parser = build_parser()
    try:
        a = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as e:
        return int(e.code or 0)
    if not a.command:
        parser.print_help()
        return EXIT_INVALID
    handlers = {
        "transcribe": _cmd_transcribe, "speak": _cmd_speak, "serve": _cmd_serve, "models": _cmd_models,
        "download": _cmd_download, "voices": _cmd_voices,
    }
    try:
        return handlers[a.command](a)
    except SunbolError as e:
        sys.stderr.write(e.cli_line() + "\n")
        return EXIT_INVALID if e.code == "INVALID_ARGUMENT" else EXIT_ERROR
    except KeyboardInterrupt:
        sys.stderr.write("error [CANCELLED]: stopped\n")
        return EXIT_ERROR


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
