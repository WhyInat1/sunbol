"""Language registry and code normalisation."""
import pytest

from sunbol import languages as L
from sunbol.errors import InvalidArgument

SCHEDULED = ["as", "bn", "brx", "doi", "gu", "hi", "kn", "kok", "ks", "mai", "ml", "mni", "mr", "ne", "or", "pa", "sa",
             "sat", "sd", "ta", "te", "ur"]


def test_22_plus_english():
    assert sorted(L.INDIAN) == sorted(SCHEDULED)
    assert set(L.LANGUAGES) == set(SCHEDULED) | {"en"}


def test_13_indian_measured():
    measured = [c for c in L.INDIAN if L.LANGUAGES[c].measured]
    assert len(measured) == 13


def test_quality_tier_counts():
    q = [L.LANGUAGES[c].stt_quality for c in L.INDIAN if L.LANGUAGES[c].measured]
    assert q.count("good") == 11 and q.count("fair") == 2
    assert L.LANGUAGES["ta"].stt_quality == "fair" and L.LANGUAGES["ne"].stt_quality == "fair"


def test_sindhi_experimental_note():
    assert L.LANGUAGES["sd"].stt_quality == "experimental" and "script" in L.LANGUAGES["sd"].note


def test_unmeasured_never_good():
    for c, l in L.LANGUAGES.items():
        if not l.measured:
            assert l.stt_quality in ("unmeasured", "experimental")


@pytest.mark.parametrize("code", SCHEDULED + ["en"])
def test_canonical(code):
    assert L.normalise_code(code) == code
    assert L.normalise_code(code.upper()) == code


@pytest.mark.parametrize("alias,code", [("Hindi", "hi"), ("hin", "hi"), ("en-IN", "en"), ("en_US", "en"), ("hi-IN", "hi"),
                                        ("odia", "or"), ("oriya", "or"), ("gom", "kok"), ("bangla", "bn"), ("kan", "kn"),
                                        ("Tamil", "ta"), ("urdu", "ur"), ("meitei", "mni"), ("kn-IN", "kn")])
def test_aliases(alias, code):
    assert L.normalise_code(alias) == code


@pytest.mark.parametrize("v", [None, "", "auto", "AUTO", " auto "])
def test_auto(v):
    assert L.normalise_code(v) == "auto"


@pytest.mark.parametrize("v", ["xx", "klingon", "fr", "zz-ZZ", "hindy"])
def test_unknown(v):
    with pytest.raises(InvalidArgument) as ei:
        L.normalise_code(v)
    assert ei.value.param == "language" and "use one of" in ei.value.hint


def test_did_you_mean():
    with pytest.raises(InvalidArgument) as ei:
        L.normalise_code("hindy")
    assert "did you mean" in ei.value.hint


def test_non_string():
    with pytest.raises(InvalidArgument):
        L.normalise_code(5)


def test_auto_not_allowed():
    with pytest.raises(InvalidArgument):
        L.normalise_code("auto", allow_auto=False)


def test_get_and_names():
    assert L.get("Hindi").name == "Hindi"
    assert L.names()["kn"] == "Kannada"
    assert L.script_of_language("ta") == "Taml"
    assert L.LANGUAGES["hi"].as_dict()["code"] == "hi"


def test_engines():
    assert L.LANGUAGES["en"].stt_engine == "whisper"
    assert all(L.LANGUAGES[c].stt_engine == "indicconformer" for c in L.INDIAN)
