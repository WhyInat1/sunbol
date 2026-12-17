"""Indic Parler-TTS "studio voice": high quality, slow on CPU (about 11x slower than real time on 2 CPU cores).

Runs in a worker process. The worker uses the interpreter named by
``SUNBOL_TTS_PYTHON`` (a separate environment with PyTorch and parler-tts), or this
Python if it already has them. Development only in this version.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from ..errors import EngineError, ModelUnavailable

__all__ = ["ParlerEngine", "PARLER_SPEAKERS", "PARLER_LANGUAGES", "description_for", "studio_python"]

# Speakers recommended on the Indic Parler-TTS model card, per language.
PARLER_SPEAKERS: Dict[str, Tuple[str, ...]] = {
    "as": ("Amit", "Sita"), "bn": ("Arjun", "Aditi"), "brx": ("Bikram", "Maya"), "doi": ("Karan",),
    "en": ("Thoma", "Mary"), "gu": ("Yash", "Neha"), "hi": ("Rohit", "Divya"), "kn": ("Suresh", "Anu"),
    "ml": ("Anjali", "Harish"), "mni": ("Laishram", "Ranjit"), "mr": ("Sanjay", "Sunita"), "ne": ("Amrita",),
    "or": ("Manas", "Debjani"), "pa": ("Divjot", "Gurpreet"), "sa": ("Aryan",), "ta": ("Jaya", "Kavitha"),
    "te": ("Prakash", "Lalitha"), "mai": ("Aditi",),
}
PARLER_LANGUAGES = ("as", "bn", "brx", "doi", "en", "gu", "hi", "kn", "kok", "ks", "mai", "ml", "mni", "mr", "ne",
                    "or", "pa", "sa", "sat", "sd", "ta", "te", "ur")
FRAME_RATE = 86.13  # DAC codec frames per second at 44.1 kHz
SECONDS_PER_CHAR = 0.075


def description_for(language: str, speaker: Optional[str] = None) -> str:
    names = PARLER_SPEAKERS.get(language, ())
    name = speaker or (names[0] if names else None)
    if name:
        return (f"{name}'s voice is clear and expressive, speaking at a moderate pace with a very close "
                f"recording that has almost no background noise.")
    return ("A speaker delivers clear, expressive speech at a moderate pace with a very close recording "
            "that has almost no background noise.")


def studio_python() -> Optional[str]:
    env = os.environ.get("SUNBOL_TTS_PYTHON")
    if env:
        return env
    try:
        import parler_tts  # noqa: F401
        import torch  # noqa: F401

        return sys.executable
    except Exception:
        return None


class ParlerEngine:
    name = "parler"

    def __init__(self, model_dir: Path, tokenizer_dir: Path, threads: Optional[int] = None) -> None:
        py = studio_python()
        if not py:
            raise ModelUnavailable(
                "the studio voice needs PyTorch and parler-tts, which are not installed",
                hint="the studio voice is for development only in this version; use voice=\"light\" for English or Hindi",
                param="voice",
            )
        worker = Path(__file__).with_name("parler_worker.py")
        env = dict(os.environ)
        env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1",
                    "ORT_DISABLE_TELEMETRY": "1"})
        self.proc = subprocess.Popen(
            [py, "-I", str(worker)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None,
            text=True, env=env,
        )
        self._lock = threading.Lock()
        self._send({"model_dir": str(model_dir), "tokenizer_dir": str(tokenizer_dir),
                    "threads": threads or max(1, min(4, os.cpu_count() or 1))})
        ready = self._recv()
        if not ready.get("ok"):
            raise ModelUnavailable(f"the studio voice could not start: {ready.get('error')}", param="voice")
        self.sample_rate = int(ready["sample_rate"])
        self.load_warnings = list(ready.get("warnings") or [])
        self._tmp = tempfile.mkdtemp(prefix="sunbol-tts-")

    def _send(self, obj) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(obj) + "\n")
        self.proc.stdin.flush()

    def _recv(self) -> dict:
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline()
        if not line:
            raise EngineError("the studio voice worker stopped unexpectedly", hint="check memory (it needs about 4 GB)")
        return json.loads(line)

    def synthesize(self, text: str, language: str, speaker: Optional[str] = None, seed: int = 0) -> Tuple[np.ndarray, Dict]:
        expected = max(1.0, len(text) * SECONDS_PER_CHAR)
        cap_s = 2.2 * expected + 1.2
        out = os.path.join(self._tmp, "out.f32")
        with self._lock:
            self._send({"text": text, "description": description_for(language, speaker), "seed": seed, "out": out,
                        "max_new_tokens": int(cap_s * FRAME_RATE)})
            resp = self._recv()
        if not resp.get("ok"):
            raise EngineError(f"the studio voice failed: {resp.get('error')}")
        audio = np.fromfile(out, dtype="<f4")
        info = {"truncated": len(audio) / self.sample_rate >= cap_s - 0.05, "unknown_symbols": 0,
                "warnings": list(self.load_warnings)}
        return audio, info

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()

    def __del__(self):  # pragma: no cover
        try:
            self.close()
        except Exception:
            pass
