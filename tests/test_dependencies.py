"""Dependency guards (L17, L21, security review): no num2words, no refused packages, licence files travel with the wheel."""
import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
META = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
REFUSED = {"num2words", "kokoro", "kokoro-onnx", "phonemizer", "phonemizer-fork", "espeakng-loader", "openai-whisper",
           "ai4bharat-transliteration", "fairseq", "piper-tts", "fastapi", "httpx", "misaki", "spacy"}


def _names():
    deps = list(META.get("dependencies", [])) + [d for v in META.get("optional-dependencies", {}).values() for d in v]
    return {re.split(r"[\s\[<>=!~;]", d, maxsplit=1)[0].lower() for d in deps}


def test_no_refused_dependencies():
    assert not (_names() & REFUSED), _names() & REFUSED


def test_no_module_imports_num2words():
    for p in (ROOT / "python" / "sunbol").rglob("*.py"):
        assert not re.search(r"^\s*(import|from)\s+num2words", p.read_text("utf-8"), re.M), p


def test_no_module_imports_refused_packages():
    pat = re.compile(r"^\s*(?:import|from)\s+(kokoro_onnx|kokoro|phonemizer|espeakng_loader|whisper|fairseq|ai4bharat|fastapi|httpx)\b", re.M)
    for p in (ROOT / "python" / "sunbol").rglob("*.py"):
        assert not pat.search(p.read_text("utf-8")), p


def test_license_files_declared():
    assert META["license-files"] == ["LICENSE", "NOTICE", "MODEL_LICENSES.md"]
    assert META["license"] == "MIT"


def test_extras():
    extras = META["optional-dependencies"]
    assert set(extras) == {"whisper", "server"}
    assert not any("torch" in d for d in META["dependencies"])


def test_core_dependencies_light():
    core = {re.split(r"[\s\[<>=!~;]", d, maxsplit=1)[0].lower() for d in META["dependencies"]}
    assert core == {"numpy", "onnxruntime", "soundfile"}


def test_package_data_listed():
    assert (ROOT / "python" / "sunbol" / "data" / "models.json").exists()
    assert (ROOT / "python" / "sunbol" / "data" / "codemix.json").exists()


def test_venv_stubs_never_shipped():
    for p in (ROOT / "python").rglob("*"):
        assert "sunbol_venv_stubs" not in p.name and not p.name.endswith(".pth")
