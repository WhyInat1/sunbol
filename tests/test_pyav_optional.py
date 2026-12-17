"""L01: Sunbol works without PyAV (its images leave PyAV and ffmpeg out)."""
import io
import subprocess
import sys

import numpy as np
import pytest

from sunbol import audio as A
from sunbol.errors import AudioDecodeError

from conftest import ROOT, tone

BLOCK_AV = (
    "import sys, importlib.abc, importlib.machinery\n"
    "class Block(importlib.abc.MetaPathFinder):\n"
    "    def find_spec(self, name, path, target=None):\n"
    "        if name == 'av' or name.startswith('av.'):\n"
    "            raise ImportError('blocked for the test')\n"
    "        return None\n"
    "sys.meta_path.insert(0, Block())\n"
    "import importlib.util\n"
    "_orig = importlib.util.find_spec\n"
    "importlib.util.find_spec = lambda n, *a, **k: None if n == 'av' else _orig(n, *a, **k)\n"
)


def _run(code):
    env = {"PATH": "/usr/bin:/bin", "HOME": "/tmp", "PYTHONPATH": str(ROOT / "python")}
    return subprocess.run([sys.executable, "-c", BLOCK_AV + code], capture_output=True, text=True, env=env, timeout=300)


def test_faster_whisper_imports_without_av():
    pytest.importorskip("faster_whisper")
    p = _run(
        "from sunbol.stt.whisper import whisper_available, _import_faster_whisper\n"
        "assert whisper_available()\n"
        "fw = _import_faster_whisper()\n"
        "assert 'av' not in sys.modules, 'placeholder must be removed'\n"
        "try:\n"
        "    import av\n"
        "    raise SystemExit('av importable')\n"
        "except ImportError:\n"
        "    pass\n"
        "print('OK', fw.WhisperModel.__name__)\n"
    )
    assert p.returncode == 0 and "OK WhisperModel" in p.stdout, p.stderr[-2000:]


def test_placeholder_raises_on_use():
    from sunbol.stt.whisper import _AvPlaceholder

    m = _AvPlaceholder("av")
    with pytest.raises(RuntimeError) as ei:
        m.open
    assert "PyAV is not installed" in str(ei.value)


def test_real_av_untouched_when_installed():
    pytest.importorskip("av")
    from sunbol.stt.whisper import _import_faster_whisper

    pytest.importorskip("faster_whisper")
    _import_faster_whisper()
    import av

    assert not getattr(av, "__sunbol_placeholder__", False)


def _encode(fmt, subtype=None):
    sf = pytest.importorskip("soundfile")
    buf = io.BytesIO()
    sf.write(buf, tone(1.0, 300, 0.4), 16000, format=fmt, subtype=subtype)
    return buf.getvalue()


@pytest.mark.parametrize("fmt,subtype", [("FLAC", None), ("OGG", "VORBIS"), ("OGG", "OPUS"), ("MP3", None)])
def test_common_formats_without_pyav_or_ffmpeg(fmt, subtype, monkeypatch):
    try:
        data = _encode(fmt, subtype)
    except Exception as e:  # libsndfile build without that encoder
        pytest.skip(f"cannot encode {fmt}/{subtype}: {e}")
    monkeypatch.setattr(A, "_have_av", lambda: False)
    monkeypatch.setattr(A.shutil, "which", lambda n: None)
    a = A.decode_bytes(data)
    assert a.decoder == "soundfile" and abs(a.duration - 1.0) < 0.1


@pytest.mark.parametrize("head,kind", [(b"\x00\x00\x00\x20ftypM4A " + b"\x00" * 40, "M4A"),
                                       (b"\x1a\x45\xdf\xa3" + b"\x00" * 40, "WebM"),
                                       (b"\xff\xf1\x50\x80" + b"\x00" * 40, "AAC")])
def test_m4a_webm_aac_named_error_without_decoders(head, kind, monkeypatch):
    monkeypatch.setattr(A, "_have_av", lambda: False)
    monkeypatch.setattr(A.shutil, "which", lambda n: None)
    with pytest.raises(AudioDecodeError) as ei:
        A.decode_bytes(head)
    e = ei.value
    assert kind in e.message and "PyAV or ffmpeg" in e.message
    assert e.hint == "install sunbol[whisper] (adds PyAV) or the ffmpeg program, or save it as WAV, MP3, FLAC or OGG"


def test_container_kind():
    assert A.container_kind(b"\x00\x00\x00\x18ftypisom") == "M4A/AAC (MP4)"
    assert A.container_kind(b"RIFF....WAVE") is None


def test_stale_soundfile_hint_gone():
    src = (ROOT / "python" / "sunbol" / "audio.py").read_text("utf-8")
    assert "pip install soundfile" not in src


def test_whisper_extra_keeps_av_for_pip_users():
    import tomllib

    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    assert any(d.startswith("av") for d in extras["whisper"]) and any(d.startswith("faster-whisper") for d in extras["whisper"])
