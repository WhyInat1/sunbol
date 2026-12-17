"""Model manager: manifest integrity, cache layout, sha256 checks, dev-mirror gate, offline mode."""
import hashlib
import io
import json
import os
import zipfile
from pathlib import Path

import pytest

from sunbol import models as M
from sunbol.errors import CorruptModel, InvalidArgument, ModelUnavailable, NotFound, Offline

CLEARED = {
    "silero-vad", "indicconformer-600m", "whisper-tiny", "whisper-large-v3-turbo", "kokoro-82m", "indic-parler-tts",
    "flan-t5-large-tokenizer", "indicxlit-source",
}
CLEARED_SOURCES = (
    "files.pythonhosted.org/packages/84/ef/9099037ed6f180ea33220178df4107112c0ce2bf5fb4d6f6ab19db2844ed/silero_vad-6.2.3",
    "huggingface.co/WhyInat1/indic-conformer-600m-onnx/resolve/d8537a5f7968cb21acd868be3a52489bde622717/",
    "huggingface.co/Systran/faster-whisper-tiny/resolve/d90ca5fe260221311c53c58e660288d3deb8d356/",
    "huggingface.co/dropbox-dash/faster-whisper-large-v3-turbo/resolve/0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf/",
    "huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/",
    "files.pythonhosted.org/packages/82/ec/0ee4110ddb54278b8f21c40a140370ae8f687036c4edf578316602697c56/misaki-0.9.4",
    "huggingface.co/naklitechie/indic-parler-tts/resolve/dd37df3cadd8b7ec06c3ca5cc7c85fc5ea02b399/",
    "huggingface.co/google/flan-t5-large/resolve/0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a/",
    "huggingface.co/ai4bharat/IndicXlit/resolve/e7049fe725b11c0a187d42edeb2f56aa1ffee5fd/",
)


def test_manifest_models():
    assert set(M.manifest()) == CLEARED


@pytest.mark.parametrize("mid", sorted(CLEARED))
def test_manifest_entries_valid(mid):
    s = M.spec(mid)
    assert s.files and s.version and s.licence in ("MIT", "Apache-2.0")
    for f in s.files:
        assert f.url.startswith("https://")
        assert any(src in f.url for src in CLEARED_SOURCES), f.url
        assert len(f.sha256) == 64 and int(f.sha256, 16) >= 0
        assert f.size > 0
        assert ".." not in f.name and not f.name.startswith("/")
        assert not f.name.endswith((".py", ".pyc", ".pt", ".pth", ".pkl", ".bin")) or f.name.endswith(("model.bin", ".bin")) and "voices/" in f.name or f.name == "model.bin" or f.name.endswith("indicxlit.pt")


@pytest.mark.parametrize("mid", sorted(CLEARED))
def test_no_code_files_in_manifest(mid):
    for f in M.spec(mid).files:
        assert not f.name.endswith((".py", ".pyc", ".so", ".dll", ".exe", ".sh"))


def test_indicconformer_ctc_only():
    names = [f.name for f in M.spec("indicconformer-600m").files]
    assert "assets/encoder.onnx" in names and "assets/ctc_decoder.onnx" in names
    assert not any("rnnt" in n or "joint" in n for n in names)
    assert "assets/preprocessor.ts" in names  # read as raw bytes only


def test_pinned_hashes_match_cso_review():
    files = {f.name: f.sha256 for m in M.manifest().values() for f in m.files}
    assert files["silero_vad.onnx"] == "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"
    assert files["onnx/model_quantized.onnx"].startswith("fbae9257")
    assert files["model.safetensors"].startswith("c68daecb")
    assert files["indicxlit-indic-en-v1.0/transformer/indicxlit.pt"].startswith("45ffecef")
    turbo = {f.name: f.sha256 for f in M.spec("whisper-large-v3-turbo").files}
    assert turbo["model.bin"].startswith("e76620f8")
    tiny = {f.name: f.sha256 for f in M.spec("whisper-tiny").files}
    assert tiny["model.bin"].startswith("dcb76c65")


@pytest.mark.parametrize("mid,dev", [("indicconformer-600m", False), ("indic-parler-tts", True), ("silero-vad", False),
                                     ("whisper-tiny", False), ("whisper-large-v3-turbo", False), ("kokoro-82m", False),
                                     ("flan-t5-large-tokenizer", False), ("indicxlit-source", False)])
def test_dev_mirror_flags(mid, dev):
    assert M.spec(mid).dev_mirror is dev


def test_unknown_model():
    with pytest.raises(NotFound):
        M.spec("nope")
    assert not M.is_present("nope")
    assert not M.usable("nope")


def test_home_env(isolated_home):
    assert M.home() == isolated_home


def test_home_default(monkeypatch):
    monkeypatch.delenv("SUNBOL_HOME", raising=False)
    assert "sunbol" in str(M.home())


def test_model_dir_layout(isolated_home):
    d = M.model_dir("silero-vad")
    assert d == isolated_home / "models" / "silero-vad" / M.spec("silero-vad").version


def test_status_rows(isolated_home):
    rows = M.status()
    assert {r["id"] for r in rows} == CLEARED
    for r in rows:
        assert set(r) >= {"id", "version", "licence", "size_mb", "downloaded", "dev_mirror", "allowed", "path"}
        assert r["downloaded"] is False


def test_dev_mirror_blocked(isolated_home):
    with pytest.raises(ModelUnavailable) as ei:
        M.ensure("indic-parler-tts")
    assert "SUNBOL_ALLOW_DEV_MIRRORS=1" in ei.value.hint and "gated" in ei.value.message
    assert not M.is_allowed("indic-parler-tts") and not M.usable("indic-parler-tts")


def test_indicconformer_allowed_in_plain_install(isolated_home):
    assert M.is_allowed("indicconformer-600m") and M.usable("indicconformer-600m")


@pytest.mark.parametrize("val,allowed", [("1", True), ("true", True), ("yes", True), ("0", False), ("", False), ("no", False)])
def test_dev_mirror_env_values(isolated_home, monkeypatch, val, allowed):
    monkeypatch.setenv("SUNBOL_ALLOW_DEV_MIRRORS", val)
    assert M.dev_mirrors_allowed() is allowed


def test_offline_missing_model(isolated_home, monkeypatch, no_network):
    monkeypatch.setenv("SUNBOL_OFFLINE", "1")
    with pytest.raises(Offline) as ei:
        M.ensure("silero-vad")
    assert ei.value.code == "OFFLINE" and "SUNBOL_OFFLINE" in ei.value.message
    assert not no_network
    assert not M.usable("silero-vad")


def test_dev_mirror_check_comes_before_offline(isolated_home, monkeypatch):
    monkeypatch.setenv("SUNBOL_OFFLINE", "1")
    with pytest.raises(ModelUnavailable) as ei:
        M.ensure("indic-parler-tts")
    assert ei.value.code == "MODEL_UNAVAILABLE"


def test_safe_names():
    for bad in ("../x", "/etc/passwd", "a/../../b", "C:\\x", "~/.ssh/id", "a\\b"):
        with pytest.raises(CorruptModel):
            M._safe_name(bad)
    assert M._safe_name("assets/encoder.onnx") == "assets/encoder.onnx"


def _write_manifest(tmp_path, files, dev=False):
    data = {"schema": 1, "models": {"toy": {"version": "1", "licence": "MIT", "purpose": "toy", "dev_mirror": dev,
                                            "upstream": "u", "source": "s", "files": files}}}
    p = tmp_path / "models.json"
    p.write_text(json.dumps(data))
    return M.load_manifest(p)


def test_load_manifest_rejects_unsafe(tmp_path):
    with pytest.raises(CorruptModel):
        _write_manifest(tmp_path, [{"name": "../evil", "url": "https://x/y", "size": 1, "sha256": "0" * 64}])


@pytest.fixture
def toy(tmp_path, isolated_home, monkeypatch):
    payload = b"hello model" * 100
    other = b"second file"
    files = [
        {"name": "a.bin", "url": "https://example.invalid/a.bin", "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()},
        {"name": "sub/b.json", "url": "https://example.invalid/b.json", "size": len(other), "sha256": hashlib.sha256(other).hexdigest()},
    ]
    man = _write_manifest(tmp_path, files)
    monkeypatch.setattr(M, "_MANIFEST", man)
    served = {"https://example.invalid/a.bin": payload, "https://example.invalid/b.json": other}
    calls = []

    def fake_download(url, target, size, progress):
        calls.append(url)
        data = served[url]
        Path(target).write_bytes(data)
        progress(len(data))

    monkeypatch.setattr(M, "_download", fake_download)
    return {"served": served, "calls": calls, "payload": payload}


def test_ensure_downloads_and_stamps(toy, isolated_home):
    seen = []
    d = M.ensure("toy", progress=seen.append)
    assert (d / "a.bin").read_bytes() == toy["payload"] and (d / "sub/b.json").exists()
    assert (d / ".verified").exists() and M.is_present("toy")
    assert seen and seen[-1] == pytest.approx(1.0)
    assert M.verify("toy") == []


def test_ensure_is_idempotent(toy):
    M.ensure("toy")
    n = len(toy["calls"])
    M.ensure("toy")
    assert len(toy["calls"]) == n


def test_present_but_offline_ok(toy, monkeypatch):
    M.ensure("toy")
    monkeypatch.setenv("SUNBOL_OFFLINE", "1")
    assert M.ensure("toy").exists() and M.usable("toy")


def test_bad_hash_retried_then_corrupt(toy):
    toy["served"]["https://example.invalid/a.bin"] = b"x" * len(toy["payload"])
    with pytest.raises(CorruptModel) as ei:
        M.ensure("toy")
    assert ei.value.code == "CORRUPT_MODEL"
    assert toy["calls"].count("https://example.invalid/a.bin") == 2
    assert not M.is_present("toy")


def test_tampered_file_not_present(toy, isolated_home):
    d = M.ensure("toy")
    (d / "a.bin").write_bytes(b"short")
    assert not M.is_present("toy")
    assert M.verify("toy") == ["a.bin"]


def test_stale_stamp_not_present(toy):
    d = M.ensure("toy")
    (d / ".verified").write_text("old")
    assert not M.is_present("toy")


def test_existing_good_file_reused(toy, isolated_home):
    d = M.model_dir("toy")
    d.mkdir(parents=True)
    (d / "a.bin").write_bytes(toy["payload"])
    M.ensure("toy")
    assert "https://example.invalid/a.bin" not in toy["calls"]


def test_http_url_refused():
    with pytest.raises(InvalidArgument):
        M._check_url("http://insecure/x")


def test_download_resume_with_range(tmp_path, monkeypatch):
    data = bytes(range(256)) * 40
    target = tmp_path / "f.bin"
    (tmp_path / "f.bin.part").write_bytes(data[:1000])
    seen = {}

    class Resp(io.BytesIO):
        status = 206

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        seen["range"] = req.get_header("Range")
        seen["timeout"] = timeout
        return Resp(data[1000:])

    monkeypatch.setattr(M.urllib.request, "urlopen", fake_urlopen)
    M._download("https://example.invalid/f.bin", target, len(data), lambda n: None)
    assert target.read_bytes() == data and seen["range"] == "bytes=1000-" and seen["timeout"] == 30


def test_download_larger_than_expected_is_corrupt(tmp_path, monkeypatch):
    class Resp(io.BytesIO):
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(M.urllib.request, "urlopen", lambda req, timeout=None: Resp(b"x" * 100))
    with pytest.raises(CorruptModel):
        M._download("https://example.invalid/f.bin", tmp_path / "f.bin", 10, lambda n: None)
    assert not (tmp_path / "f.bin.part").exists()


def test_download_network_failure(tmp_path, monkeypatch):
    def boom(req, timeout=None):
        raise M.urllib.error.URLError("no route")

    monkeypatch.setattr(M.urllib.request, "urlopen", boom)
    monkeypatch.setattr(M.time, "sleep", lambda s: None)
    with pytest.raises(ModelUnavailable) as ei:
        M._download("https://example.invalid/f.bin", tmp_path / "f.bin", 10, lambda n: None)
    assert "resume" in ei.value.hint


def test_member_extraction(tmp_path, monkeypatch):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("pkg/data/model.onnx", b"ONNXDATA")
        z.writestr("pkg/evil.py", b"import os")
    arch = buf.getvalue()

    def fake_download(url, target, size, progress):
        Path(target).write_bytes(arch)

    monkeypatch.setattr(M, "_download", fake_download)
    f = M.FileSpec("model.onnx", "https://x/w.whl", 8, hashlib.sha256(b"ONNXDATA").hexdigest(), "pkg/data/model.onnx",
                   hashlib.sha256(arch).hexdigest(), len(arch))
    target = tmp_path / "model.onnx"
    M._fetch_member(f, target)
    assert target.read_bytes() == b"ONNXDATA"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model.onnx"]


def test_member_archive_hash_checked(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "_download", lambda url, target, size, progress: Path(target).write_bytes(b"zip?"))
    f = M.FileSpec("m", "https://x/w.whl", 1, "0" * 64, "a", "f" * 64, 4)
    with pytest.raises(CorruptModel):
        M._fetch_member(f, tmp_path / "m")


def test_base_url_override(monkeypatch):
    monkeypatch.setenv("SUNBOL_MODEL_BASE_URL", "https://mirror.example/sunbol/")
    assert M._base_override("https://orig/x", "toy/1/a.bin") == "https://mirror.example/sunbol/toy/1/a.bin"


def test_runtime_env_switches(monkeypatch):
    for k in ("HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "TRANSFORMERS_OFFLINE", "DO_NOT_TRACK", "HF_HUB_DISABLE_IMPLICIT_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    M.set_runtime_env()
    for k in ("HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "TRANSFORMERS_OFFLINE", "DO_NOT_TRACK", "HF_HUB_DISABLE_IMPLICIT_TOKEN"):
        assert os.environ[k] == "1"


def test_onnxruntime_telemetry_disabled_at_import(monkeypatch):
    import importlib
    import onnxruntime

    called = []
    monkeypatch.setattr(onnxruntime, "disable_telemetry_events", lambda: called.append(1), raising=False)
    M.set_runtime_env()
    assert called


def test_dev_mirror_warning_text():
    assert M.DEV_MIRROR_WARNING["code"] == "dev_mirror_model"
    assert "development" in M.DEV_MIRROR_WARNING["message"]


def test_only_models_module_opens_connections():
    """No other module may import network libraries."""
    root = Path(M.__file__).parent
    for p in root.rglob("*.py"):
        if p.name in ("models.py",):
            continue
        src = p.read_text("utf-8")
        for bad in ("urllib.request", "import requests", "import httpx", "http.client", "socket.socket", "urlopen("):
            assert bad not in src, f"{p.name} uses {bad}"


def test_indicconformer_loads_only_listed_files(tmp_path, monkeypatch):
    """A file in the cache that data/models.json does not list (and so never hash-checks) is never loaded,
    even when named like a faster variant of a listed one (for example a left-over encoder.int8.onnx)."""
    import numpy as np
    import onnxruntime as ort
    from sunbol.stt import indicconformer as IC

    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "vocab.json").write_text(json.dumps({"hi": ["a", "b"]}), "utf-8")
    (assets / "language_masks.json").write_text(json.dumps({"hi": [True, True, True]}), "utf-8")
    for name in ("encoder.onnx", "ctc_decoder.onnx", "encoder.int8.onnx", "encoder.fp16.onnx"):
        (assets / name).write_bytes(b"stand-in")
    opened = []

    class Session:
        def __init__(self, path, sess_options=None, providers=None):
            opened.append(Path(path).relative_to(tmp_path).as_posix())

        def run(self, names, feeds):  # the load-time time-scale probe (an 8x encoder)
            n = IC.encoded_length(int(feeds["length"][0]), 8)
            return np.zeros((1, 4, n), np.float32), np.array([n], np.int64)

    monkeypatch.setattr(ort, "InferenceSession", Session)
    eng = IC.IndicConformer(tmp_path, threads=1)
    listed = {f.name for f in M.spec("indicconformer-600m").files}
    assert opened == ["assets/encoder.onnx", "assets/ctc_decoder.onnx"]
    assert set(opened) <= listed
    assert eng.encoder_path == assets / "encoder.onnx"
    assert eng.subsampling == 8 and eng.frame_s == 0.08


def test_engine_model_file_names_are_listed():
    """Every model file name written into the engine sources is a file that models.json pins by sha256."""
    import re

    root = Path(M.__file__).parent
    listed = {f.name.rsplit("/", 1)[-1] for s in M.manifest().values() for f in s.files}
    for p in sorted(root.rglob("*.py")):
        src = p.read_text("utf-8")
        assert ".int8.onnx" not in src, p
        for name in re.findall(r"[\"']([\w./-]+\.onnx)[\"']", src):
            assert name.rsplit("/", 1)[-1] in listed, (p, name)
