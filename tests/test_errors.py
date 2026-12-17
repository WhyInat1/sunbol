"""Typed errors: codes, messages, hints, params, HTTP mapping, pickling (v0.1 spec section 8)."""
import pickle

import pytest

from sunbol import errors as E

CLASSES = [
    (E.InvalidArgument, "INVALID_ARGUMENT", 400),
    (E.ModelUnavailable, "MODEL_UNAVAILABLE", 503),
    (E.Offline, "OFFLINE", 503),
    (E.AudioDecodeError, "AUDIO_DECODE", 400),
    (E.TooLong, "TOO_LONG", 413),
    (E.NotFound, "NOT_FOUND", 404),
    (E.Unauthorized, "UNAUTHORIZED", 401),
    (E.PayloadTooLarge, "PAYLOAD_TOO_LARGE", 413),
    (E.CorruptModel, "CORRUPT_MODEL", 503),
    (E.EngineError, "ENGINE_ERROR", 500),
]


@pytest.mark.parametrize("cls,code,status", CLASSES)
def test_codes_and_status(cls, code, status):
    e = cls("something went wrong", hint="do this", param="x")
    assert e.code == code
    assert e.http_status == status
    assert E.http_status_for(e) == status
    assert isinstance(e, E.SunbolError)
    assert e.message == "something went wrong"
    assert e.hint == "do this" and e.param == "x"


@pytest.mark.parametrize("cls,code,status", CLASSES)
def test_str_includes_hint(cls, code, status):
    assert str(cls("m", hint="h")) == "m (h)"
    assert str(cls("m")) == "m"


@pytest.mark.parametrize("cls,code,status", CLASSES)
def test_cli_line(cls, code, status):
    assert cls("m", hint="h").cli_line() == f"error [{code}]: m (h)"


@pytest.mark.parametrize("cls,code,status", CLASSES)
def test_to_dict_shape(cls, code, status):
    d = cls("m", hint="h", param="p").to_dict()
    assert set(d) == {"code", "message", "hint", "param", "type"}
    assert d["code"] == code and d["message"] == "m (h)" and d["hint"] == "h" and d["param"] == "p"
    assert isinstance(d["type"], str) and d["type"]


@pytest.mark.parametrize("cls,code,status", CLASSES)
def test_pickle_roundtrip(cls, code, status):
    e = pickle.loads(pickle.dumps(cls("m", hint="h", param="p")))
    assert type(e) is cls and e.code == code and e.message == "m" and e.hint == "h" and e.param == "p"


def test_base_takes_code_first():
    e = E.SunbolError("MY_CODE", "msg", hint="h", param="p")
    assert e.code == "MY_CODE" and e.message == "msg" and str(e) == "msg (h)"


def test_base_code_only():
    e = E.SunbolError("ONLY")
    assert e.code == "ONLY" and e.message == "ONLY"


def test_subclass_explicit_code_and_message():
    e = E.InvalidArgument("INVALID_ARGUMENT", "msg")
    assert e.code == "INVALID_ARGUMENT" and e.message == "msg"


def test_invalid_argument_is_value_error():
    assert issubclass(E.InvalidArgument, ValueError)
    assert issubclass(E.AudioDecodeError, ValueError)
    assert issubclass(E.NotFound, LookupError)


def test_offline_is_model_unavailable():
    assert issubclass(E.Offline, E.ModelUnavailable)
    assert issubclass(E.CorruptModel, E.ModelUnavailable)


def test_non_sunbol_error_is_500():
    assert E.http_status_for(RuntimeError("x")) == 500


def test_unauthorized_type():
    assert E.Unauthorized("x").to_dict()["type"] == "authentication_error"


def test_invalid_type():
    assert E.InvalidArgument("x").to_dict()["type"] == "invalid_request_error"


def test_exported_from_package():
    import sunbol

    for name in ("SunbolError", "InvalidArgument", "ModelUnavailable", "Offline", "AudioDecodeError", "TooLong", "NotFound"):
        assert getattr(sunbol, name) is getattr(E, name)
