"""IndicXlit conversion (restricted unpickler, numpy only) and the numpy transformer."""
import argparse
import collections
import io
import pickle
import zipfile

import numpy as np
import pytest

from sunbol import xlit_convert as XC
from sunbol.xlit_model import LANG_ORDER, XLIT_LANG, _lev, _sinusoidal

from conftest import model_dir_if_present, require_models, use_model_home


def _pickle_global(module, name):
    return f"c{module}\n{name}\n".encode()


def test_restricted_unpickler_never_runs_unknown_globals(tmp_path):
    # Build a raw pickle that calls os.system; the restricted unpickler must stub it.
    data = b"\x80\x02" + _pickle_global("os", "system") + b"X\x0b\x00\x00\x00echo pwned!\x85R."
    up = XC._Restricted(io.BytesIO(data), None, "archive")
    obj = up.load()
    assert isinstance(obj, XC._InertStub) and up.stubbed == ["os.system"]


@pytest.mark.parametrize("mod,name", [("builtins", "eval"), ("subprocess", "Popen"), ("posix", "system"),
                                      ("torch", "load"), ("numpy", "load")])
def test_any_other_global_is_inert(mod, name):
    data = b"\x80\x02" + _pickle_global(mod, name) + b")R."
    up = XC._Restricted(io.BytesIO(data), None, "archive")
    assert isinstance(up.load(), XC._InertStub)


@pytest.mark.parametrize("mod,name,ok", [("collections", "OrderedDict", collections.OrderedDict),
                                         ("argparse", "Namespace", argparse.Namespace)])
def test_allowed_globals(mod, name, ok):
    up = XC._Restricted(io.BytesIO(b""), None, "a")
    assert up.find_class(mod, name) is ok


def test_rebuild_tensor_strides():
    st = np.arange(12, dtype="<f4")
    t = XC._rebuild_tensor_v2(st, 2, (2, 3), (3, 1), False)
    assert np.array_equal(t, np.arange(2, 8).reshape(2, 3))
    tt = XC._rebuild_tensor_v2(st, 0, (3, 2), (1, 3), False)
    assert np.array_equal(tt, np.arange(6).reshape(2, 3).T)


def test_sinusoidal_matches_fairseq_layout():
    t = _sinusoidal(10, 8)
    assert t.shape == (10, 8) and np.all(t[1] == 0)
    assert np.isclose(t[2, 0], np.sin(2.0)) and np.isclose(t[2, 4], np.cos(2.0))


def test_lang_order():
    assert len(LANG_ORDER) == 22 and LANG_ORDER == sorted(LANG_ORDER) and "en" in LANG_ORDER
    assert XLIT_LANG["kok"] == "gom"


@pytest.mark.parametrize("a,b,d", [("kal", "kal", 0), ("kal", "kall", 1), ("", "abc", 3), ("cull", "kal", 3)])
def test_lev(a, b, d):
    assert _lev(a, b) == d


@require_models("indicxlit-source")
def test_converted_checkpoint_has_only_allowed_globals(tmp_path):
    src = model_dir_if_present("indicxlit-source") / "indicxlit-indic-en-v1.0"
    w, args, stubbed = XC.load_checkpoint(src / "transformer" / "indicxlit.pt")
    assert stubbed == []
    assert w["encoder.embed_tokens.weight"].shape == (806, 256) and w["decoder.embed_tokens.weight"].shape == (54, 256)


@require_models("indicxlit-source")
@pytest.mark.parametrize("word,lang,exp", [("नमस्ते", "hi", "namaste"), ("दिल्ली", "hi", "dilli"), ("वणक्कम", "hi", None),
                                           ("வணக்கம்", "ta", "vanakkam"), ("ಬೆಂಗಳೂರು", "kn", None)])
def test_model_transliterates(word, lang, exp, monkeypatch):
    use_model_home(monkeypatch)
    from sunbol.xlit_model import IndicXlitModel, converted_path

    m = IndicXlitModel(converted_path())
    out = m.transliterate(word, lang)
    assert out.isascii() and out
    if exp:
        assert out == exp


@require_models("indicxlit-source")
def test_hinglish_sentence_chat_style(monkeypatch):
    use_model_home(monkeypatch)
    from sunbol.codemix import apply_script
    from sunbol.xlit import load_default

    out, ws, roman = apply_script("कल मेरी मीटिंग है ऑफिस में", "hi", "auto", xlit=load_default())
    assert roman and ws == [] and out == "kal meri meeting hai office men"


def test_derived_archive_is_checked_on_every_load(tmp_path, monkeypatch):
    """The converted archive is not pinned in models.json, so a sha256 sidecar guards it: a tampered archive,
    a missing sidecar or an old converter format all mean delete and convert again."""
    import json as _json

    import numpy as _np
    from sunbol import models as M
    from sunbol import xlit_model as XM

    src = tmp_path / "indicxlit-indic-en-v1.0"
    (src / "corpus-bin").mkdir(parents=True)
    (src / "corpus-bin" / "dict.hi.txt").write_text("क 5\n", "utf-8")
    (src / "corpus-bin" / "dict.en.txt").write_text("k 5\n", "utf-8")
    calls = []

    def fake_checkpoint(path):
        calls.append(path)
        return {"w": _np.arange(4, dtype=_np.float32)}, {"arch": "x"}, []

    monkeypatch.setattr(XC, "load_checkpoint", fake_checkpoint)
    monkeypatch.setattr(M, "usable", lambda mid: True)
    monkeypatch.setattr(M, "ensure", lambda mid, progress=None: tmp_path)
    out = tmp_path / XC.CONVERTED_NAME
    side = XC.sidecar_path(out)

    assert XM.converted_path() == out and len(calls) == 1
    info = _json.loads(side.read_text("utf-8"))
    assert info["format"] == XC.CONVERTER_FORMAT and info["file"] == out.name and XC.is_verified(out)
    assert XM.converted_path() == out and len(calls) == 1, "a verified archive is reused"

    good = out.read_bytes()
    out.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))  # tampered: same size, one bit flipped
    assert not XC.is_verified(out)
    assert XM.converted_path() == out and len(calls) == 2 and out.read_bytes() == good

    side.unlink()  # an archive without its sidecar is never trusted
    assert XM.converted_path() == out and len(calls) == 3 and side.exists()

    side.write_text(_json.dumps(dict(info, format=XC.CONVERTER_FORMAT - 1)), "utf-8")
    assert XM.converted_path() == out and len(calls) == 4
    assert _np.load(out)["w"].tolist() == [0.0, 1.0, 2.0, 3.0]
