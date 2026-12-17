"""Command line: exit codes, error format, subcommands (model-free; engines faked in-process)."""
import json
import subprocess
import sys

import pytest

import sunbol
from sunbol import cli

from conftest import ROOT, FakeIndic, FakeLight, FakeStudio, FakeVad, FakeWhisper, speechlike, wav_bytes


@pytest.fixture
def fakes(monkeypatch):
    import sunbol.transcriber as T
    import sunbol.tts as TT

    real_t = T.Transcriber

    class FT(real_t):
        def __init__(self, **kw):
            kw.setdefault("vad", FakeVad())
            kw.setdefault("indic", FakeIndic())
            kw.setdefault("english", FakeWhisper("hello cli"))
            kw.setdefault("lid", FakeWhisper(p_en=0.999))
            super().__init__(**kw)

    monkeypatch.setattr(T, "Transcriber", FT)
    monkeypatch.setattr(TT, "_DEFAULT", sunbol.Speaker(light=FakeLight(), studio=FakeStudio()))


@pytest.fixture
def wav(tmp_path):
    p = tmp_path / "a.wav"
    p.write_bytes(wav_bytes(speechlike(1.5)))
    return p


def run(argv, capsys):
    code = cli.main(argv)
    out = capsys.readouterr()
    return code, out.out, out.err


def test_transcribe_text(fakes, wav, capsys):
    code, out, err = run(["transcribe", str(wav)], capsys)
    assert code == 0 and out.strip() == "hello cli"


def test_transcribe_json(fakes, wav, capsys):
    code, out, err = run(["transcribe", str(wav), "--json", "--timestamps"], capsys)
    d = json.loads(out)
    assert code == 0 and d["text"] == "hello cli" and d["words"]


def test_transcribe_language_pin(fakes, wav, capsys):
    code, out, err = run(["transcribe", str(wav), "-l", "kn", "--script", "native", "--json"], capsys)
    assert code == 0 and json.loads(out)["language"] == "kn"


def test_transcribe_warnings_to_stderr(fakes, tmp_path, capsys):
    import numpy as np

    p = tmp_path / "s.wav"
    p.write_bytes(wav_bytes(np.zeros(16000, np.float32)))
    code, out, err = run(["transcribe", str(p)], capsys)
    assert code == 0 and "warning [silence]" in err


@pytest.mark.parametrize("args", [["transcribe", "X", "-l", "xx"], ["transcribe", "X", "--script", "bad"],
                                  ["transcribe", "X", "--speed", "0"], ["transcribe", "X", "--speed-kind", "warp"],
                                  ["transcribe", "/no/such.wav"]])
def test_invalid_exit_2(fakes, args, capsys):
    code, out, err = run(args, capsys)
    assert code == 2 and err.startswith("error [INVALID_ARGUMENT]: ")


def test_decode_error_exit_1(fakes, tmp_path, capsys, monkeypatch):
    import shutil

    monkeypatch.setattr(shutil, "which", lambda n: None)
    p = tmp_path / "bad.wav"
    p.write_bytes(b"not audio at all")
    code, out, err = run(["transcribe", str(p)], capsys)
    assert code == 1 and err.startswith("error [AUDIO_DECODE]: ")


def test_model_unavailable_exit_1(isolated_home, wav, capsys):
    code, out, err = run(["transcribe", str(wav), "-l", "hi"], capsys)
    assert code == 1 and "error [MODEL_UNAVAILABLE]" in err and "(" in err


def test_speak(fakes, tmp_path, capsys):
    out = tmp_path / "o.wav"
    code, so, err = run(["speak", "Hello", "-l", "en", "-o", str(out)], capsys)
    assert code == 0 and out.read_bytes()[:4] == b"RIFF" and "saved" in err


def test_speak_bad_voice(fakes, tmp_path, capsys):
    code, so, err = run(["speak", "Hello", "-l", "en", "-o", str(tmp_path / "o.wav"), "--voice", "zzz"], capsys)
    assert code == 2 and "error [INVALID_ARGUMENT]" in err


def test_speak_requires_out(capsys):
    code, so, err = run(["speak", "Hello"], capsys)
    assert code == 2


def test_no_command(capsys):
    assert cli.main([]) == 2


def test_unknown_command(capsys):
    code, out, err = run(["dance"], capsys)
    assert code == 2 and "error [INVALID_ARGUMENT]" in err


def test_version(capsys):
    code, out, err = run(["--version"], capsys)
    assert code == 0 and "0.1.0a1" in out


def test_models_list(isolated_home, capsys):
    code, out, err = run(["models"], capsys)
    assert code == 0 and "indicconformer-600m" in out and "development mirror" in out


def test_models_json(isolated_home, capsys):
    code, out, err = run(["models", "--json"], capsys)
    assert code == 0 and len(json.loads(out)) == 8


def test_models_download_offline(isolated_home, monkeypatch, capsys):
    monkeypatch.setenv("SUNBOL_OFFLINE", "1")
    code, out, err = run(["models", "--download", "silero-vad"], capsys)
    assert code == 1 and "error [OFFLINE]" in err


def test_voices(capsys):
    code, out, err = run(["voices", "-l", "hi"], capsys)
    assert code == 0 and "studio" in out and "light" in out
    light = [l for l in out.splitlines() if " light " in l]
    # the Hindi light voice is labelled experimental (RC-2 ruling 5), and the columns stay aligned
    assert light and all(l.split()[3] == "experimental" for l in light)
    assert len({l.index("Hindi experimental") for l in light}) == 1
    assert len({l.index(" Hindi ") for l in out.splitlines()}) == 1


def test_voices_json(capsys):
    code, out, err = run(["voices", "--json"], capsys)
    assert code == 0 and json.loads(out)


@pytest.mark.parametrize("target,expect,absent", [
    ("en", {"silero-vad", "whisper-tiny", "whisper-large-v3-turbo", "kokoro-82m"}, {"indicconformer-600m"}),
    ("hi", {"silero-vad", "indicconformer-600m", "kokoro-82m"}, {"whisper-large-v3-turbo"}),
    ("kn", {"silero-vad", "indicconformer-600m"}, {"kokoro-82m"}),
    ("all", {"indicconformer-600m", "whisper-large-v3-turbo", "kokoro-82m"}, {"indic-parler-tts"}),
])
def test_models_for(target, expect, absent):
    ids = set(cli.models_for(target))
    assert expect <= ids and not (absent & ids)


def test_models_for_studio():
    assert {"indic-parler-tts", "flan-t5-large-tokenizer"} <= set(cli.models_for("hi", studio=True))


def test_models_for_bad_language():
    with pytest.raises(sunbol.InvalidArgument):
        cli.models_for("xx")


def test_download_en(isolated_home, monkeypatch, capsys):
    got = []
    monkeypatch.setattr(sunbol.models, "ensure", lambda mid, progress=None: got.append(mid))
    code, out, err = run(["download", "en"], capsys)
    assert code == 0 and set(got) == {"silero-vad", "whisper-tiny", "whisper-large-v3-turbo", "kokoro-82m"}


def test_download_hi_plain_install(isolated_home, monkeypatch, capsys):
    got = []
    monkeypatch.setattr(sunbol.models, "ensure", lambda mid, progress=None: got.append(mid))
    code, out, err = run(["download", "hi"], capsys)
    assert code == 0 and set(got) == {"silero-vad", "whisper-tiny", "indicconformer-600m", "kokoro-82m"}
    assert "skipped" not in err


def test_download_skips_dev_mirror(isolated_home, monkeypatch, capsys):
    got = []
    monkeypatch.setattr(sunbol.models, "ensure", lambda mid, progress=None: got.append(mid))
    code, out, err = run(["download", "--studio", "hi"], capsys)
    assert code == 0 and "indic-parler-tts" not in got and "indicconformer-600m" in got and "skipped" in err


def test_download_dev_mirror_allowed(isolated_home, monkeypatch, capsys):
    monkeypatch.setenv("SUNBOL_ALLOW_DEV_MIRRORS", "1")
    got = []
    monkeypatch.setattr(sunbol.models, "ensure", lambda mid, progress=None: got.append(mid))
    code, out, err = run(["download", "kn"], capsys)
    assert code == 0 and "indicconformer-600m" in got


def test_download_bad_target(capsys):
    code, out, err = run(["download", "xx"], capsys)
    assert code == 2


def test_serve_no_key_non_loopback_refused(capsys):
    code, out, err = run(["serve", "--host", "0.0.0.0", "--no-key"], capsys)
    assert code == 2 and "error [INVALID_ARGUMENT]" in err


def test_serve_prints_key_file_hint_when_not_tty(isolated_home, monkeypatch, capsys):
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: None)
    code, out, err = run(["serve"], capsys)
    assert code == 0 and "read it from that file" in out and "server.key" in out
    key = (isolated_home / "server.key").read_text().strip()
    assert key not in out  # never printed when stdout is not a terminal


def test_serve_prints_key_on_tty(isolated_home, monkeypatch, capsys):
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: None)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    code, out, err = run(["serve"], capsys)
    key = (isolated_home / "server.key").read_text().strip()
    assert code == 0 and f"API key: {key}" in out


def test_serve_uses_env_key(isolated_home, monkeypatch, capsys):
    import uvicorn

    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: seen.update(kw, app=app))
    monkeypatch.setenv("SUNBOL_API_KEY", "env-key-abcdefghijklmnop")
    code, out, err = run(["serve", "--port", "9123"], capsys)
    assert code == 0 and "SUNBOL_API_KEY" in err and not (isolated_home / "server.key").exists()
    assert seen["port"] == 9123 and seen["host"] == "127.0.0.1"
    assert seen["server_header"] is False and seen["proxy_headers"] is False and seen["access_log"] is False


def test_serve_no_key_loopback_ok(isolated_home, monkeypatch, capsys):
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: None)
    code, out, err = run(["serve", "--no-key"], capsys)
    assert code == 0 and not (isolated_home / "server.key").exists()


def test_python_dash_m():
    env = {"PYTHONPATH": str(ROOT / "python"), "PATH": "/usr/bin:/bin", "HOME": "/tmp"}
    p = subprocess.run([sys.executable, "-m", "sunbol", "--version"], capture_output=True, text=True, env=env, timeout=60)
    assert p.returncode == 0 and "sunbol 0.1.0a1" in p.stdout


def test_console_script_declared():
    import tomllib

    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert meta["project"]["scripts"]["sunbol"] == "sunbol.cli:main"
