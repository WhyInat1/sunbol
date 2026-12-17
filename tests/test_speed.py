"""Speed contract (v0.1 spec section 3): off | 1..10, speed_kind, and the withdrawn "auto"."""
import json
import subprocess
import sys

import numpy as np
import pytest

import sunbol
from sunbol import speed as S
from sunbol.errors import InvalidArgument

from conftest import ROOT, AsgiClient, FakeIndic, FakeVad, FakeWhisper, speechlike, wav_bytes

M1 = ('speed "auto" (Sunbol finding the speed by itself) is not in this version, because it is not yet reliable on '
      'noisy recordings. If you know how much the audio was sped up, pass that number instead, from 1 to 10: for '
      'example 2 for a recording saved at 2x')
H1 = "pass a number such as 2, or leave speed off"
W = "auto"  # the withdrawn value, kept in a variable on purpose
VARIANTS = [W, "AUTO", "Auto", " auto ", "aUtO", "\tauto\n", "au to", b"auto", "A U T O"]


def test_exact_texts():
    assert S.SPEED_AUTO_MESSAGE == M1
    assert S.SPEED_AUTO_HINT == H1


@pytest.mark.parametrize("v", VARIANTS)
def test_parse_refuses_auto(v):
    with pytest.raises(InvalidArgument) as ei:
        S.parse_speed(v)
    e = ei.value
    assert e.code == "INVALID_ARGUMENT" and e.message == M1 and e.hint == H1 and e.param == "speed"
    assert str(e) == f"{M1} ({H1})"


@pytest.mark.parametrize("v", VARIANTS)
def test_is_withdrawn(v):
    assert S.is_withdrawn_auto(v)


@pytest.mark.parametrize("v", ["off", "2", 2, None, "autox", "automatic", 3.5, "", "auto2"])
def test_not_withdrawn(v):
    assert not S.is_withdrawn_auto(v)


@pytest.mark.parametrize("v,exp", [
    ("off", None), (None, None), ("", None), ("OFF", None), (" off ", None), ("none", None),
    (1, 1.0), (2, 2.0), ("2", 2.0), ("2x", 2.0), ("2.5", 2.5), (10, 10.0), ("10", 10.0), (1.0, 1.0),
    (np.float32(3), 3.0), (np.int64(4), 4.0), ("1x", 1.0), ("3X", 3.0),
])
def test_parse_valid(v, exp):
    assert S.parse_speed(v) == exp


@pytest.mark.parametrize("v", [0, 0.5, -1, 10.01, 11, 100, "fast", "nan", "inf", float("nan"), float("inf"), True,
                               False, [2], {"x": 1}, "2..5", "x2"])
def test_parse_invalid(v):
    with pytest.raises(InvalidArgument) as ei:
        S.parse_speed(v)
    assert ei.value.param == "speed"


def test_parse_auto_allowed_only_with_flag():
    assert S.parse_speed(W, allow_auto=True) == "auto"


@pytest.mark.parametrize("k,exp", [(None, "auto"), ("auto", "auto"), ("stretched", "stretched"),
                                   ("resampled", "resampled"), ("STRETCHED", "stretched"), ("atempo", "stretched"),
                                   ("resample", "resampled"), (" Resampled ", "resampled"), ("", "auto")])
def test_speed_kind(k, exp):
    assert S.parse_speed_kind(k) == exp


@pytest.mark.parametrize("k", ["fast", "slow", 1, "both"])
def test_speed_kind_invalid(k):
    with pytest.raises(InvalidArgument) as ei:
        S.parse_speed_kind(k)
    assert ei.value.param == "speed_kind"


def test_setting_off():
    st, raw = S.make_setting("off", "auto")
    assert raw is None and not st.active and st.as_dict() == {"value": None, "kind": "auto", "source": "off"}


def test_setting_caller():
    st, raw = S.make_setting(2, "resampled")
    assert st.active and st.as_dict() == {"value": 2.0, "kind": "resampled", "source": "caller"}


def test_setting_one_is_not_active():
    st, _ = S.make_setting(1, "auto")
    assert not st.active and st.source == "caller"


# ------------------------------------------------------------------ DSP


def test_resample_slowdown_length():
    x = np.random.default_rng(0).standard_normal(16000).astype(np.float32)
    y = S.resample_slowdown(x, 2.0)
    assert abs(len(y) - 32000) <= 1


def test_resample_slowdown_restores_pitch():
    t = np.arange(16000) / 16000
    x = np.sin(2 * np.pi * 800 * t).astype(np.float32)  # a 400 Hz tone sped up 2x by resampling
    y = S.resample_slowdown(x, 2.0)
    spec = np.abs(np.fft.rfft(y))
    f = np.fft.rfftfreq(len(y), 1 / 16000)
    assert abs(f[np.argmax(spec)] - 400) < 5


@pytest.mark.parametrize("factor", [1.5, 2.0, 2.5, 3.0, 4.0])
def test_time_stretch_length(factor):
    x = speechlike(2.0)
    y = S.time_stretch(x, factor)
    assert abs(len(y) - len(x) * factor) <= 2


def test_time_stretch_keeps_pitch():
    t = np.arange(32000) / 16000
    x = np.sin(2 * np.pi * 300 * t).astype(np.float32)
    y = S.time_stretch(x, 2.0)
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    f = np.fft.rfftfreq(len(y), 1 / 16000)
    assert abs(f[np.argmax(spec)] - 300) < 10


def test_time_stretch_factor_one_is_copy():
    x = speechlike(0.5)
    y = S.time_stretch(x, 1.0)
    assert np.array_equal(x, y) and y is not x


def test_pitch_estimate():
    t = np.arange(16000) / 16000
    x = (np.sign(np.sin(2 * np.pi * 150 * t)) * 0.3).astype(np.float32)
    p = S.estimate_pitch_hz(x)
    assert p is not None and abs(p - 150) < 10


def test_pitch_none_on_silence():
    assert S.estimate_pitch_hz(np.zeros(16000, np.float32)) is None


def test_resolve_kind_auto_high_pitch_is_resampled():
    t = np.arange(16000) / 16000
    x = (np.sign(np.sin(2 * np.pi * 400 * t)) * 0.3).astype(np.float32)
    st, _ = S.make_setting(2, "auto")
    assert S.resolve_kind(x, st) == "resampled"


def test_resolve_kind_auto_low_pitch_is_stretched():
    t = np.arange(16000) / 16000
    x = (np.sign(np.sin(2 * np.pi * 130 * t)) * 0.3).astype(np.float32)
    st, _ = S.make_setting(2, "auto")
    assert S.resolve_kind(x, st) == "stretched"


@pytest.mark.parametrize("kind", ["stretched", "resampled"])
def test_resolve_kind_explicit(kind):
    st, _ = S.make_setting(2, kind)
    assert S.resolve_kind(np.zeros(100, np.float32), st) == kind


def test_undo_speed_off_returns_input():
    x = speechlike(0.5)
    st, _ = S.make_setting("off", "auto")
    y, k = S.undo_speed(x, st)
    assert y is x and k is None


def test_estimate_speed_clamped():
    v = S.estimate_speed(speechlike(3.0))
    assert 1.0 <= v <= 10.0
    assert S.estimate_speed(np.zeros(10, np.float32)) == 1.0


# ------------------------------------------------------------------ API: refused before any audio read / model load


class Boom:
    """An engine that fails the test if it is touched."""

    def __getattr__(self, name):
        raise AssertionError(f"engine touched: {name}")


def _boom_transcriber():
    return sunbol.Transcriber(vad=Boom(), indic=Boom(), english=Boom(), lid=Boom())


@pytest.mark.parametrize("v", VARIANTS)
def test_api_refuses_before_audio(v, monkeypatch):
    import sunbol.transcriber as T

    def no_load(*a, **k):
        raise AssertionError("audio was read")

    monkeypatch.setattr(T, "load_audio", no_load)
    with pytest.raises(InvalidArgument) as ei:
        _boom_transcriber().transcribe("does-not-exist.wav", speed=v)
    assert ei.value.message == M1 and ei.value.hint == H1


def test_api_refuses_even_for_missing_file():
    with pytest.raises(InvalidArgument) as ei:
        _boom_transcriber().transcribe("/no/such/file.wav", speed=W)
    assert ei.value.message == M1


def test_module_function_refuses(monkeypatch):
    import sunbol.models as models

    def no_ensure(*a, **k):
        raise AssertionError("model load or download attempted")

    monkeypatch.setattr(models, "ensure", no_ensure)
    with pytest.raises(InvalidArgument) as ei:
        sunbol.transcribe(b"not audio", speed=W)
    assert ei.value.message == M1


def test_constructor_refuses_auto_default():
    with pytest.raises(InvalidArgument) as ei:
        sunbol.Transcriber(speed=W)
    assert ei.value.message == M1


def test_eval_switch_private_and_off_by_default():
    t = sunbol.Transcriber(vad=FakeVad(), indic=FakeIndic(), english=FakeWhisper(), lid=FakeWhisper(p_en=0.0))
    assert t._speed_auto_eval is False


def test_eval_switch_comment_is_exact():
    src = (ROOT / "python/sunbol/transcriber.py").read_text("utf-8")
    assert ('        # evaluation only: allows speed="auto"; never set by the CLI or server\n'
            '        self._speed_auto_eval = False\n') in src


def test_eval_switch_allows_auto():
    t = sunbol.Transcriber(vad=FakeVad(), indic=FakeIndic(), english=FakeWhisper(), lid=FakeWhisper(p_en=0.0))
    t._speed_auto_eval = True
    r = t.transcribe(speechlike(2.0), speed=W, language="hi")
    assert r.speed["source"] == "estimate"
    assert any(w["code"] == "speed_detected" for w in r.warnings)


def test_cli_and_server_never_set_eval_switch():
    for f in ("cli.py", "app.py"):
        src = (ROOT / "python/sunbol" / f).read_text("utf-8")
        assert "_speed_auto_eval" not in src


def test_given_speed_reported(fake_transcriber):
    r = fake_transcriber().transcribe(speechlike(2.0), speed=2, speed_kind="resampled", language="hi")
    assert r.speed == {"value": 2.0, "kind": "resampled", "source": "caller"}


def test_given_speed_stretched_reported(fake_transcriber):
    r = fake_transcriber().transcribe(speechlike(2.0), speed="2x", speed_kind="stretched", language="hi")
    assert r.speed == {"value": 2.0, "kind": "stretched", "source": "caller"}


def test_speed_off_reported(fake_transcriber):
    r = fake_transcriber().transcribe(speechlike(1.0), language="hi")
    assert r.speed == {"value": None, "kind": "auto", "source": "off"}
    assert not any(w["code"].startswith("speed") for w in r.warnings)


def test_timestamps_mapped_back_to_original_timeline(fake_transcriber):
    x = np.concatenate([np.zeros(8000, np.float32), speechlike(2.0)])
    r = fake_transcriber().transcribe(x, speed=2, speed_kind="resampled", language="hi", timestamps=True)
    assert r.segments and r.segments[-1]["end"] <= len(x) / 16000 + 0.05


# ------------------------------------------------------------------ CLI


def _cli(*args):
    env = {"PYTHONPATH": str(ROOT / "python"), "PATH": "/usr/bin:/bin", "SUNBOL_OFFLINE": "1", "HOME": "/tmp"}
    return subprocess.run([sys.executable, "-m", "sunbol", *args], capture_output=True, text=True, env=env, timeout=120)


@pytest.mark.parametrize("v", [W, "AUTO", " Auto "])
def test_cli_refuses_auto(v, tmp_path):
    p = _cli("transcribe", str(tmp_path / "missing.wav"), "--speed", v)
    assert p.returncode == 2
    assert p.stderr.strip() == f"error [INVALID_ARGUMENT]: {M1} ({H1})"
    assert p.stdout == ""


def test_cli_refuses_auto_equals_form(tmp_path):
    p = _cli("transcribe", str(tmp_path / "missing.wav"), "--speed=" + W)
    assert p.returncode == 2 and M1 in p.stderr


def test_cli_bad_speed_exit_2(tmp_path):
    p = _cli("transcribe", str(tmp_path / "x.wav"), "--speed", "11")
    assert p.returncode == 2 and "error [INVALID_ARGUMENT]" in p.stderr


# ------------------------------------------------------------------ HTTP


def _client(transcriber):
    from sunbol.app import create_app

    return AsgiClient(create_app(transcriber=transcriber, api_key="k" * 32))


AUTH = {"authorization": "Bearer " + "k" * 32}


@pytest.mark.parametrize("v", [W, "AUTO", " auto "])
def test_http_refuses_auto(v):
    tr = _boom_transcriber()
    c = _client(tr)
    r = c.post_multipart("/v1/audio/transcriptions", {"model": "sunbol", "speed": v}, ("a.wav", b"RIFFjunk"), headers=AUTH)
    assert r.status_code == 400
    assert r.json() == {"error": {"code": "INVALID_ARGUMENT", "message": f"{M1} ({H1})", "hint": H1, "param": "speed",
                                  "type": "invalid_request_error"}}


def test_http_refuses_auto_even_with_eval_switch_on(fake_transcriber):
    tr = fake_transcriber()
    tr._speed_auto_eval = True
    r = _client(tr).post_multipart("/v1/audio/transcriptions", {"speed": W}, ("a.wav", wav_bytes(speechlike(1))),
                                   headers=AUTH)
    assert r.status_code == 400 and r.json()["error"]["message"] == f"{M1} ({H1})"


def test_http_given_speed_ok(fake_transcriber):
    r = _client(fake_transcriber()).post_multipart(
        "/v1/audio/transcriptions", {"speed": "2", "speed_kind": "resampled", "language": "hi",
                                     "response_format": "verbose_json"},
        ("a.wav", wav_bytes(speechlike(1.5))), headers=AUTH)
    assert r.status_code == 200
    assert r.json()["speed"] == {"value": 2.0, "kind": "resampled", "source": "caller"}
