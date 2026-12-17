"""Noise-suite construction with synthetic audio (no models, no network)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from eval import _io, _refs, make_noise_set as mns  # noqa: E402
from eval._io import SR, Manifest  # noqa: E402


def tone(sec, f, amp=0.3, pad=0.2, seed=0):
    t = np.arange(int(sec * SR)) / SR
    x = (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)
    z = np.zeros(int(pad * SR), np.float32)
    return np.concatenate([z, x, z])


@pytest.fixture
def world(tmp_path):
    root = tmp_path / "data"
    rng = np.random.default_rng(1)
    for lang in _refs.NOISE_LANGS + ("en",):
        rows = []
        for row, st in ((1, "tv"), (2, "tv"), (51, "natural"), (52, "natural"), (61, "natural"), (62, "natural")):
            rel = f"fleurs/{lang}/{lang}{row}.wav"
            _io.write_wav(root / rel, tone(0.6 + row / 100, 200 + row))
            rows.append({"row": row, "path": rel, "set": st, "text": f"{lang} words {row}", "file": f"{lang}{row}.wav"})
        _io.write_jsonl(root / f"fleurs/{lang}/meta.jsonl", rows)
    files = {}

    def add(source, pool, rel, x, sr=SR):
        b = _io.wav_bytes(x, sr)
        _io.atomic_write_bytes(root / rel, b)
        files[rel] = {"source": source, "pool": pool, "sha256": _io.sha256_bytes(b), "bytes": len(b)}

    for env, pool in (("PCAFETER", "cafe"), ("STRAFFIC", "street"), ("PSTATION", "station"), ("NRIVER", "nospeech")):
        add("demand", pool, f"noise/demand/{env}_ch01.wav", (rng.standard_normal(SR * 5) * 0.05).astype(np.float32))
    for prefix, pool in (("Babble", "babble"), ("AirConditioner", "fan"), ("NeighborSpeaking", "neighbour"),
                         ("Typing", "nospeech")):
        add("ms_snsd", pool, f"noise/ms_snsd/noise_test/{prefix}_1.wav",
            (rng.standard_normal(SR * 2) * 0.05).astype(np.float32))  # shorter than a clip: must loop
    for fid, pool in (("101", "tv_music"), ("102", "fan"), ("103", "nospeech")):
        add("fsd50k", pool, f"noise/fsd50k/{fid}.wav", tone(3.0, 330, 0.2, pad=0.0), 44100)
    rir = np.zeros(800, np.float32)
    rir[10] = 1.0
    rir[11:] = (np.exp(-np.arange(789) / 100) * 0.3 * rng.standard_normal(789)).astype(np.float32)
    add("openslr28", "rir", "noise/openslr28/rir/R_rir_room1.wav", rir)
    _refs.clear_cache()
    yield root, {"files": files}
    _refs.clear_cache()


def build(root, sources, mpath, **kw):
    m = Manifest(mpath, "noise_set")
    b = mns.Builder(root, m, sources, langs=kw.get("langs", ["hi"]), rows=kw.get("rows", [51, 52]),
                    en_rows=kw.get("en_rows", []), check_only=kw.get("check_only", False))
    return m, b


def test_grid_layout_snr_windows_and_rir(world, tmp_path):
    root, sources = world
    m, b = build(root, sources, tmp_path / "ns.json")
    b.build_grid()
    m.save()
    grid = {k: e for k, e in m.files.items() if e["part"] == "grid"}
    clean = {k: e for k, e in m.files.items() if e["part"] == "clean"}
    assert len(grid) == 7 * 4 * 2 and len(clean) == 2
    for rel, e in grid.items():
        x, _ = _io.read_wav(root / rel)
        speech = _io.load_audio(root / e["ref"])
        lead = int(e["speech_start"] * SR)
        assert e["speech_start"] == 3.0
        assert abs(e["duration"] - (6.0 + len(speech) / SR)) < 1e-3
        assert len(x) == lead + len(speech) + int(3.0 * SR)
        # the 3 s windows hold noise only and are not silent
        assert mns.rms(x[:lead]) > 0 and mns.rms(x[-int(3 * SR):]) > 0
        snr = mns.measured_snr(x, speech, lead, e["scale"])
        assert abs(snr - e["snr"]) < 0.3, (rel, snr)  # 16-bit rounding only
        assert ("rir" in e) == (e["category"] == "tv_music")
    tv = [e for e in grid.values() if e["category"] == "tv_music"]
    assert all(e["tv_voice"]["clips"] and e["tv_voice"]["lang"] == "hi" for e in tv)
    assert all(e["noise"]["looped"] for e in grid.values() if e["category"] == "babble")


def test_same_noise_segment_at_every_snr(world, tmp_path):
    root, sources = world
    m, b = build(root, sources, tmp_path / "ns.json", rows=[51])
    b.build_grid(categories=["cafe"])
    e20 = m.files["noise_set/grid/cafe/20dB/hi_051.wav"]
    e0 = m.files["noise_set/grid/cafe/00dB/hi_051.wav"]
    assert e20["noise"] == e0["noise"] and e20["seed"] == e0["seed"]
    x20, _ = _io.read_wav(root / "noise_set/grid/cafe/20dB/hi_051.wav")
    x0, _ = _io.read_wav(root / "noise_set/grid/cafe/00dB/hi_051.wav")
    lead = int(3 * SR)
    ratio = (mns.rms(x0[:lead]) / e0["scale"]) / (mns.rms(x20[:lead]) / e20["scale"])
    assert ratio == pytest.approx(10.0, rel=0.02)  # 20 dB apart, same waveform


def test_build_is_deterministic_and_check_mode_detects_drift(world, tmp_path):
    root, sources = world
    m1, b1 = build(root, sources, tmp_path / "a.json")
    b1.build_grid(categories=["street", "tv_music"])
    b1.build_noise_only(categories=["street"], per_cat=1, seconds=4.0)
    m1.save()
    hashes = {k: e["sha256"] for k, e in m1.files.items()}
    # a second build with the same pins rewrites nothing
    m2, b2 = build(root, sources, tmp_path / "a.json")
    b2.build_grid(categories=["street", "tv_music"])
    b2.build_noise_only(categories=["street"], per_cat=1, seconds=4.0)
    assert b2.written == 0 and b2.skipped == len(hashes) and not b2.mismatched
    # a fresh build elsewhere produces identical bytes
    other = tmp_path / "copy"
    import shutil
    shutil.copytree(root, other, ignore=shutil.ignore_patterns("noise_set"))
    _refs.clear_cache()
    m3, b3 = build(other, sources, tmp_path / "b.json")
    b3.build_grid(categories=["street", "tv_music"])
    b3.build_noise_only(categories=["street"], per_cat=1, seconds=4.0)
    assert {k: e["sha256"] for k, e in m3.files.items()} == hashes
    # check mode flags a pin that no longer matches
    k = next(iter(hashes))
    doc = json.loads((tmp_path / "a.json").read_text())
    doc["files"][k]["sha256"] = "0" * 64
    (tmp_path / "a.json").write_text(json.dumps(doc))
    _refs.clear_cache()
    m4, b4 = build(root, sources, tmp_path / "a.json", check_only=True)
    b4.build_grid(categories=["street", "tv_music"])
    assert b4.mismatched == [k]


def test_noise_only_marks_twelve_nonspeech_files(world, tmp_path):
    root, sources = world
    m, b = build(root, sources, tmp_path / "ns.json")
    b.build_noise_only(seconds=2.0)
    files = [e for e in m.files.values() if e["part"] == "noise_only"]
    assert len(files) == 21
    assert sum(e["nonspeech"] for e in files) == 12
    assert {e["category"] for e in files if e["nonspeech"]} == set(mns.NONSPEECH_CATEGORIES)
    for rel, e in m.files.items():
        x, _ = _io.read_wav(root / rel)
        assert 20 * np.log10(mns.rms(x)) == pytest.approx(-26, abs=0.5)


def test_nospeech_set_has_50_clips_and_no_speech_sources(world, tmp_path):
    root, sources = world
    m, b = build(root, sources, tmp_path / "ns.json")
    b.build_nospeech(seconds=1.0)
    ns = [e for e in m.files.values() if e["part"] == "nospeech"]
    assert len(ns) == 50
    assert sum(e["category"] == "synthetic" for e in ns) == 10
    real = [e for e in ns if e["category"] == "real"]
    allowed = {rel for rel, e in sources["files"].items() if e["pool"] == "nospeech"}
    assert {e["source"] for e in real} <= allowed
    silence = root / "noise_set/nospeech/01_synthetic_silence.wav"
    assert mns.rms(_io.read_wav(silence)[0]) == 0.0


def test_reversed_clips(world, tmp_path):
    root, sources = world
    m, b = build(root, sources, tmp_path / "ns.json")
    b.build_reversed()
    rev = [e for e in m.files.values() if e["part"] == "reversed"]
    assert len(rev) == 10
    x, _ = _io.read_wav(root / "noise_set/reversed/hi_061.wav")
    y = _io.load_audio(root / "fleurs/hi/hi61.wav")
    assert np.allclose(x, y[::-1], atol=1e-4)


def test_mix_helpers():
    sp = tone(1.0, 440, 0.5)
    nz = np.random.default_rng(0).standard_normal(len(sp) + 2 * SR).astype(np.float32)
    x, g = mns.mix(sp, nz, 0.0, SR)
    assert g["scale"] < 1.0  # loud mix gets scaled to avoid clipping, SNR kept
    assert np.max(np.abs(x)) <= 0.99 + 1e-6
    assert mns.measured_snr(x, sp, SR, g["scale"]) == pytest.approx(0.0, abs=0.05)
    with pytest.raises(ValueError):
        mns.mix(sp, nz[:10], 0.0, 0)
    y, looped = mns.loop_to(np.ones(100, np.float32), 350)
    assert looped and len(y) == 350
    # a start offset near the end of a short source must still loop cleanly
    src = np.arange(SR, dtype=np.float32) / SR
    for start in (0, SR - 401, SR - 1):
        y, looped = mns.loop_to(src, 3 * SR, start)
        assert looped and len(y) == 3 * SR and np.all(np.isfinite(y))


def test_synthetic_kinds_levels():
    rng = np.random.default_rng(0)
    for kind in mns.SYNTHETIC_KINDS:
        x = mns.synthetic(kind, 5 * SR, rng)
        assert len(x) == 5 * SR and np.all(np.isfinite(x))
        if kind not in ("silence", "dither"):
            assert 20 * np.log10(mns.rms(x)) == pytest.approx(-30, abs=0.5)
