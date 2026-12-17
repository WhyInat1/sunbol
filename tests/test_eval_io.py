"""Manifests, hashes, WAV handling and resumable results (no models, no network)."""
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from eval import _io  # noqa: E402
from eval._io import HashMismatch, Manifest, Results, sha256_bytes  # noqa: E402


def test_manifest_pins_on_first_use_and_rejects_changes(tmp_path):
    root = tmp_path / "data"
    m = Manifest(tmp_path / "m.json", "t", licence="CC0")
    assert m.created
    assert _io.store_verified(m, root, "a/x.bin", b"hello", kind="clip")
    m.save()
    m2 = Manifest(tmp_path / "m.json", "t")
    assert not m2.created and m2.doc["licence"] == "CC0" and m2.doc["n_files"] == 1
    assert m2.pinned("a/x.bin") == sha256_bytes(b"hello")
    assert m2.verify_file(root, "a/x.bin")
    # a different payload for the same path is refused and not written
    assert not _io.store_verified(m2, root, "a/x.bin", b"evil")
    assert (root / "a/x.bin").read_bytes() == b"hello"
    with pytest.raises(HashMismatch):
        m2.record("a/x.bin", sha256_bytes(b"evil"), 4)


def test_manifest_verify_all_reports_bad_and_missing(tmp_path):
    root = tmp_path
    m = Manifest(tmp_path / "m.json", "t")
    for name in ("ok", "bad", "gone"):
        _io.store_verified(m, root, name, name.encode())
    (root / "bad").write_bytes(b"tampered")
    (root / "gone").unlink()
    res = m.verify_all(root)
    assert res == {"ok": ["ok"], "bad": ["bad"], "missing": ["gone"]}
    assert m.total_bytes() == 2 + 3 + 4


def test_results_resume_skips_done_and_drops_broken_last_line(tmp_path):
    p = tmp_path / "r.jsonl"
    r = Results(p)
    r.add({"key": "a", "hyp": "x"})
    r.add({"key": "b", "hyp": "y"})
    with open(p, "a") as f:
        f.write('{"key": "c", "hyp": "trunc')  # a kill mid-write
    r2 = Results(p)
    assert r2.done("a") and r2.done("b") and not r2.done("c")
    assert r2.broken_lines == 1
    r2.add({"key": "c", "hyp": "z"})
    lines = p.read_text().splitlines()
    assert [json.loads(x)["key"] for x in lines] == ["a", "b", "c"]
    with pytest.raises(ValueError):
        r2.add({"hyp": "no key"})


def test_wav_roundtrip_pcm16(tmp_path):
    x = (np.sin(np.arange(1600) / 5) * 0.5).astype(np.float32)
    sha = _io.write_wav(tmp_path / "a.wav", x)
    assert sha == _io.sha256_file(tmp_path / "a.wav")
    y, sr = _io.read_wav(tmp_path / "a.wav")
    assert sr == 16000 and len(y) == len(x)
    assert np.max(np.abs(y - x)) < 1e-4
    # deterministic bytes
    assert _io.wav_bytes(x) == _io.wav_bytes(x.copy())


def _wav(fmt_tag, bits, n_ch, sr, payload, extensible=False):
    block = n_ch * bits // 8
    if extensible:
        fmt = struct.pack("<HHIIHH", 0xFFFE, n_ch, sr, sr * block, block, bits)
        fmt += struct.pack("<HHI", 22, bits, 0) + struct.pack("<H", fmt_tag) + b"\x00" * 14
    else:
        fmt = struct.pack("<HHIIHH", fmt_tag, n_ch, sr, sr * block, block, bits)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"LIST" + struct.pack("<I", 4) + b"abcd"
    body += b"data" + struct.pack("<I", len(payload)) + payload
    return b"RIFF" + struct.pack("<I", len(body)) + body


def test_read_wav_float32_stereo_extensible_and_24bit():
    f = np.array([[0.5, -0.5], [0.25, 0.0]], dtype="<f4")
    x, sr = _io.read_wav_bytes(_wav(3, 32, 2, 44100, f.tobytes()))
    assert sr == 44100 and np.allclose(x, [0.5, 0.25])
    x, _ = _io.read_wav_bytes(_wav(3, 32, 2, 44100, f.tobytes(), extensible=True))
    assert np.allclose(x, [0.5, 0.25])
    v = (1 << 22).to_bytes(3, "little", signed=True) + (-(1 << 22)).to_bytes(3, "little", signed=True)
    x, _ = _io.read_wav_bytes(_wav(1, 24, 1, 16000, v))
    assert np.allclose(x, [0.5, -0.5])
    with pytest.raises(_io.WavError):
        _io.read_wav_bytes(b"not a wav file at all")


def test_resample_length():
    x = np.zeros(44100, np.float32)
    assert len(_io.resample(x, 44100, 16000)) == 16000


def test_data_dir_never_inside_repo(tmp_path, monkeypatch):
    monkeypatch.setenv("SUNBOL_DATA", str(_io.REPO_ROOT / "eval" / "data"))
    with pytest.raises(SystemExit):
        _io.data_dir()
    monkeypatch.setenv("SUNBOL_DATA", str(tmp_path))
    assert _io.data_dir() == tmp_path.resolve()


def test_check_disk_floor(tmp_path):
    _io.check_disk(tmp_path, 0, floor=0)
    with pytest.raises(_io.DiskLow):
        _io.check_disk(tmp_path, 0, floor=1 << 62)


def test_stable_seed_is_deterministic_and_distinct():
    assert _io.stable_seed("grid", "cafe", "hi", 51) == _io.stable_seed("grid", "cafe", "hi", 51)
    assert _io.stable_seed("grid", "cafe", "hi", 51) != _io.stable_seed("grid", "cafe", "hi", 52)
