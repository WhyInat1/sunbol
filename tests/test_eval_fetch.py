"""Fetcher logic with tiny synthetic archives (no network)."""
import io
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from eval import _io, fetch_fleurs, fetch_kathbath, fetch_mucs, fetch_noise  # noqa: E402
from eval._fetch import safe_basename, safe_member  # noqa: E402
from eval._io import Manifest  # noqa: E402
from eval._net import FetchError  # noqa: E402


def float_wav(n=1600, sr=16000, val=0.1):
    import struct
    data = (np.full(n, val, dtype="<f4")).tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, sr, sr * 4, 4, 32)
    body = b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


def targz(members):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in members.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


@pytest.mark.parametrize("name,ok", [("a/b.wav", True), ("/etc/passwd", False), ("../x", False),
                                     ("a/../../x", False), ("C:/x", False), ("a\\b", False)])
def test_safe_member(name, ok):
    assert safe_member(name) is ok


def test_safe_basename_rejects_dots():
    assert safe_basename("dir/x.wav") == "x.wav"
    with pytest.raises(ValueError):
        safe_basename("dir/..")


# ---------------------------------------------------------------- FLEURS
TSV = "".join(f"{100 + i}\tf{i}.wav\tRaw {i}.\ttext {i}\tt e x t\t{1600}\tMALE\n" for i in range(1, 6))


def test_fleurs_tsv_parse_and_select():
    rows = fetch_fleurs.parse_tsv(TSV)
    assert rows[0]["row"] == 1 and rows[0]["file"] == "f1.wav" and rows[0]["text"] == "text 1"
    sel = fetch_fleurs.select_rows(rows, {"natural": [4, 5], "tv": [1]})
    assert [(r["row"], r["set"]) for r in sel] == [(4, "natural"), (5, "natural"), (1, "tv")]
    with pytest.raises(FetchError):
        fetch_fleurs.select_rows(rows, {"natural": [9]})


def test_fleurs_fetch_lang_pins_skips_and_refetches(tmp_path):
    root = tmp_path / "data"
    arch = targz({f"test/f{i}.wav": float_wav(val=i / 10) for i in range(1, 6)})
    calls = []

    def get_archive(code, dest):
        calls.append(code)
        dest.write_bytes(arch)

    m = Manifest(tmp_path / "fleurs.json", "fleurs")
    want = {"natural": [4, 5], "tv": [1]}
    r = fetch_fleurs.fetch_lang("hi", root, m, get_tsv=lambda c: TSV.encode(), get_archive=get_archive, wanted=want)
    assert r["clips"] == 3 and calls == ["hi_in"]
    assert not (root / "_tmp" / "fleurs_hi_in_test.tar.gz").exists()  # archive deleted
    meta = _io.read_jsonl(root / "fleurs/hi/meta.jsonl")
    assert [x["row"] for x in meta] == [4, 5, 1] and meta[0]["text"] == "text 4"
    assert m.pinned("fleurs/hi/f4.wav") == _io.sha256_file(root / "fleurs/hi/f4.wav")
    # second run: everything verified, archive not downloaded again
    fetch_fleurs.fetch_lang("hi", root, m, get_tsv=lambda c: TSV.encode(), get_archive=get_archive, wanted=want)
    assert calls == ["hi_in"]
    # a damaged clip is fetched again
    (root / "fleurs/hi/f5.wav").write_bytes(b"broken")
    fetch_fleurs.fetch_lang("hi", root, m, get_tsv=lambda c: TSV.encode(), get_archive=get_archive, wanted=want)
    assert len(calls) == 2 and m.verify_file(root, "fleurs/hi/f5.wav")


def test_fleurs_changed_upstream_clip_is_refused(tmp_path):
    root = tmp_path / "data"
    m = Manifest(tmp_path / "fleurs.json", "fleurs")
    good = targz({"test/f1.wav": float_wav(val=0.1)})
    bad = targz({"test/f1.wav": float_wav(val=0.2)})
    fetch_fleurs.fetch_lang("hi", root, m, get_tsv=lambda c: TSV.encode(),
                            get_archive=lambda c, d: d.write_bytes(good), wanted={"natural": [1]})
    (root / "fleurs/hi/f1.wav").unlink()
    with pytest.raises(FetchError):
        fetch_fleurs.fetch_lang("hi", root, m, get_tsv=lambda c: TSV.encode(),
                                get_archive=lambda c, d: d.write_bytes(bad), wanted={"natural": [1]})


def test_fleurs_missing_member_is_an_error(tmp_path):
    m = Manifest(tmp_path / "fleurs.json", "fleurs")
    with pytest.raises(FetchError):
        fetch_fleurs.fetch_lang("hi", tmp_path / "d", m, get_tsv=lambda c: TSV.encode(),
                                get_archive=lambda c, d: d.write_bytes(targz({"test/zzz.wav": float_wav()})),
                                wanted={"natural": [1]})


# ---------------------------------------------------------------- Kathbath
def test_kathbath_transcript_parsing():
    rows = fetch_kathbath.parse_transcripts("a.m4a\tएक दो\nb.m4a तीन\n\n")
    assert rows == [{"file": "a.m4a", "text": "एक दो"}, {"file": "b.m4a", "text": "तीन"}]


def _m4a(tmp_path, i):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not available")
    p = tmp_path / f"src{i}.m4a"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i",
                    f"sine=frequency={300 + 50 * i}:duration=0.3", "-ac", "1", "-ar", "16000", "-c:a", "aac",
                    str(p)], check=True)
    return p.read_bytes()


def test_kathbath_fetch_keeps_text_out_of_manifest(tmp_path):
    root = tmp_path / "data"
    base = fetch_kathbath.ROOT_DIR
    trans = {f"{base}/hindi/test/transcription_n2w.txt":
             "".join(f"c{i}.m4a\tवाक्य {i}\n" for i in range(4)).encode()}
    audio = {f"{base}/hindi/test/audio/c{i}.m4a": _m4a(tmp_path, i) for i in range(4)}

    def tar(members):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for n, d in members.items():
                ti = tarfile.TarInfo(n)
                ti.size = len(d)
                tf.addfile(ti, io.BytesIO(d))
        return buf.getvalue()

    blobs = {fetch_kathbath.TRANSCRIPTS: tar(trans), fetch_kathbath.SPLITS["test"]: tar(audio)}
    got = []

    def get(url, dest, key):
        got.append(key)
        dest.write_bytes(blobs[key])

    m = Manifest(tmp_path / "kathbath.json", "kathbath")
    fetch_kathbath.fetch(root, m, split="test", langs=["hi"], per_lang=3, get=get)
    m.save()
    meta = _io.read_jsonl(root / "kathbath/hi/meta.jsonl")
    assert [r["file"] for r in meta] == ["c0.m4a", "c1.m4a", "c2.m4a"]
    assert (root / meta[0]["wav"]).is_file()
    text = (tmp_path / "kathbath.json").read_text(encoding="utf-8")
    assert "वाक्य" not in text  # scores-only rule: no transcript text in the git manifest
    assert not any((root / "_tmp" / "kathbath").iterdir())  # archives deleted
    got.clear()
    fetch_kathbath.fetch(root, m, split="test", langs=["hi"], per_lang=3, get=get)
    assert got == [fetch_kathbath.TRANSCRIPTS]  # audio archive not needed again


# ---------------------------------------------------------------- FSD50K selection and credits
CC0 = "http://creativecommons.org/publicdomain/zero/1.0/"
BY = "http://creativecommons.org/licenses/by/3.0/"
NC = "http://creativecommons.org/licenses/by-nc/3.0/"


def test_fsd_selection_rules():
    info, labels, secs = {}, {}, {}

    def add(fid, lic, labs, s=10.0):
        info[fid] = {"license": lic, "title": f"t{fid}", "uploader": f"u{fid}"}
        labels[fid] = labs
        secs[fid] = s

    add("10", NC, ["Music"])                         # non-commercial: never
    add("11", CC0, ["Music", "Singing"])             # voice: never
    add("12", BY, ["Music", "Guitar"])               # ok tv_music
    add("13", CC0, ["Musical_instrument"], 3.0)      # too short for tv_music
    add("14", CC0, ["Mechanical_fan"])               # fan
    add("15", BY, ["Rain"])                          # nospeech
    add("16", CC0, ["Rain", "Speech"])               # voice: never
    add("9", CC0, ["Music", "Piano"])                # ok tv_music, lower id first
    pools = {"tv_music": {"any": ["Music", "Musical_instrument"], "min_s": 8.0, "n": 5},
             "fan": {"any": ["Mechanical_fan"], "min_s": 3.0, "n": 5}}
    sel = fetch_noise.fsd_select(info, labels, secs, pools, nospeech_classes=["Rain"], per_class=5)
    got = {(e["id"], e["pool"]) for e in sel}
    assert got == {("9", "tv_music"), ("12", "tv_music"), ("14", "fan"), ("15", "nospeech")}
    assert [e["id"] for e in sel if e["pool"] == "tv_music"] == ["9", "12"]
    assert all(e["licence"] in ("CC0", "CC BY 3.0") for e in sel)


def test_licence_short_accepts_https_and_missing_slash():
    assert fetch_noise.licence_short("https://creativecommons.org/licenses/by/3.0") == "CC BY 3.0"
    assert fetch_noise.licence_short(NC) is None


def test_credit_list_has_every_cc_by_clip(tmp_path):
    m = Manifest(tmp_path / "n.json", "noise_sources")
    for fid, lic in (("5", "CC BY 3.0"), ("7", "CC0"), ("3", "CC BY 4.0")):
        m.files[f"noise/fsd50k/{fid}.wav"] = {"source": "fsd50k", "id": fid, "licence": lic, "title": f"T{fid}",
                                               "uploader": f"U{fid}", "url": f"https://freesound.org/s/{fid}/"}
    m.doc["sources"] = {"fsd50k": {"credit": "FSD50K", "licence": "per clip"}}
    n = fetch_noise.write_credits(m, tmp_path / "credits.txt")
    txt = (tmp_path / "credits.txt").read_text()
    assert n == 2
    assert '"T3" by U3 (https://freesound.org/s/3/), CC BY 4.0' in txt
    assert '"T5" by U5' in txt and "CC0 (1)" in txt


def test_slr28_select_spreads_over_rooms():
    names = [f"RIRS_NOISES/real_rirs_isotropic_noises/R_type1_rir_room{i}.wav" for i in range(30)]
    names += [f"RIRS_NOISES/real_rirs_isotropic_noises/R_type1_noise_room{i}.wav" for i in range(10)]
    names += ["RIRS_NOISES/simulated_rirs/x.wav"]
    rirs, noises = fetch_noise.slr28_select(names, n_rir=5, n_noise=3)
    assert len(rirs) == 5 and len(set(rirs)) == 5 and all("_rir_" in r for r in rirs)
    assert len(noises) == 3 and all("_noise_" in r for r in noises)


def test_ms_snsd_probe_stops_after_two_misses(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_noise, "MSSNSD_POOLS", {"babble": [("noise_test", "Babble")]})
    have = {"Babble_1.wav", "Babble_2.wav", "Babble_4.wav", "Babble_9.wav"}
    wav = _io.wav_bytes(np.zeros(160, np.float32))
    asked = []

    def exists(url):
        asked.append(url.rsplit("/", 1)[-1])
        return url.rsplit("/", 1)[-1] in have

    m = Manifest(tmp_path / "n.json", "noise_sources")
    fetch_noise.fetch_ms_snsd(tmp_path / "d", m, exists=exists, get=lambda u: wav)
    got = sorted(k.rsplit("/", 1)[-1] for k in m.files)
    assert got == ["Babble_1.wav", "Babble_2.wav", "Babble_4.wav"]  # 5 and 6 missing -> stop
    assert "Babble_7.wav" not in asked
    assert all(e["pool"] == "babble" for e in m.files.values())


# ---------------------------------------------------------------- MUCS
def test_mucs_parse_select_and_cut(tmp_path):
    rec = np.arange(16000 * 4, dtype=np.float32) / (16000 * 4)
    members = {
        "test/transcripts/text": "u2 दूसरा video\nu1 पहला word\nu3 \n".encode(),
        "test/transcripts/segments": b"u1 recA 0.5 1.0\nu2 recA 2.0 3.5\nu3 recA 3.6 3.9\n",
        "test/recA.wav": _io.wav_bytes(rec),
        "test/other.wav": _io.wav_bytes(np.zeros(10, np.float32)),
    }
    arch = tmp_path / "t.tar.gz"
    arch.write_bytes(targz(members))
    texts = fetch_mucs.parse_kaldi(members["test/transcripts/text"].decode())
    assert fetch_mucs.select(texts, 5) == ["u1", "u2"]  # empty reference dropped, sorted ids
    m = Manifest(tmp_path / "mucs.json", "mucs")
    fetch_mucs.cut_all(arch, tmp_path / "d", m, n=2)
    meta = _io.read_jsonl(tmp_path / "d/mucs/meta.jsonl")
    assert [r["utt"] for r in meta] == ["u1", "u2"]
    x, _ = _io.read_wav(tmp_path / "d/mucs/u2.wav")
    assert len(x) == int(1.5 * 16000)
    assert "दूसरा" not in (json.dumps(m.doc, ensure_ascii=False))


def test_fsd_selector_rejects_nc_and_sampling_plus_and_records_exact_licence():
    info = {"1": {"license": "http://creativecommons.org/licenses/sampling+/1.0/"},
            "2": {"license": "http://creativecommons.org/licenses/by-nc/4.0/"},
            "3": {"license": "https://creativecommons.org/licenses/by/4.0/"},
            "4": {"license": "http://creativecommons.org/publicdomain/zero/1.0/"}}
    labels = {k: ["Mechanical_fan"] for k in info}
    secs = {k: 10.0 for k in info}
    sel = fetch_noise.fsd_select(info, labels, secs, {"fan": {"any": ["Mechanical_fan"], "min_s": 1, "n": 10}},
                                 nospeech_classes=[])
    assert [e["id"] for e in sel] == ["3", "4"]
    assert {e["licence_spdx"] for e in sel} == {"CC-BY-4.0", "CC0-1.0"} <= fetch_noise.ALLOWED_SPDX
    assert sel[0]["licence_url"] == "https://creativecommons.org/licenses/by/4.0/"


def test_credit_writer_refuses_a_licence_outside_the_allowed_set(tmp_path):
    m = Manifest(tmp_path / "n.json", "noise_sources")
    m.files["noise/fsd50k/9.wav"] = {"source": "fsd50k", "id": "9", "licence": "CC BY-NC 3.0", "title": "t",
                                     "uploader": "u", "url": "x"}
    with pytest.raises(FetchError):
        fetch_noise.write_credits(m, tmp_path / "c.txt")


def test_licence_fields_in_committed_manifests():
    from eval._io import MANIFEST_DIR
    src = json.loads((MANIFEST_DIR / "noise_sources.json").read_text())
    if src.get("sources", {}).get("demand"):
        d = src["sources"]["demand"]
        assert d["applied"] == "CC-BY-SA-3.0" and len(d["licence_statements"]) == 2
    if src.get("sources", {}).get("ms_snsd"):
        assert "selection is by noise type" in src["sources"]["ms_snsd"]["selection_basis"]
    for e in src.get("files", {}).values():
        if e.get("source") == "fsd50k" and e.get("licence"):
            assert e["licence_spdx"] in fetch_noise.ALLOWED_SPDX and e["licence_url"]
    kb = MANIFEST_DIR / "kathbath.json"
    if kb.exists():
        assert json.loads(kb.read_text())["licence"] == \
            "licence statements differ: eval only, scores only, strictest treatment"
    mu = MANIFEST_DIR / "mucs.json"
    if mu.exists():
        d = json.loads(mu.read_text())
        assert d["licence"] == "CC BY-SA 4.0" and "OpenSLR 104" in d["dataset"]


# ---------------------------------------------------------------- development splits (RC-1 ruling D2, F2, F7)
def test_fleurs_validation_split_goes_to_its_own_folder_and_manifest(tmp_path):
    root = tmp_path / "d"
    m = _io.Manifest(tmp_path / "fleurs_validation.json", "fleurs_validation")
    clips = {f"dev/{i}.wav": float_wav() for i in range(1, 6)}

    def get_archive(code, dest):
        dest.write_bytes(targz(clips))
    tsv = "".join(f"{i}\t{i}.wav\traw {i}\ttext {i}\tx\t16000\tF\n" for i in range(1, 6))
    r = fetch_fleurs.fetch_lang("en", root, m, get_tsv=lambda c: tsv.encode(), get_archive=get_archive,
                                wanted={"validation": range(1, 4)}, split="validation")
    assert r["clips"] == 3
    meta = _io.read_jsonl(root / "fleurs_val/en/meta.jsonl")
    assert [x["row"] for x in meta] == [1, 2, 3] and all(x["set"] == "validation" for x in meta)
    assert all(x["path"].startswith("fleurs_val/en/") for x in meta)
    assert (root / "fleurs_val/en/dev.tsv").exists() and not (root / "fleurs").exists()


def test_fleurs_text_only_reads_no_audio(tmp_path):
    root = tmp_path / "d"
    m = _io.Manifest(tmp_path / "fleurs_train.json", "fleurs_train")

    def no_audio(code, dest):
        raise AssertionError("text-only fetch must not download audio")
    tsv = "1\ta.wav\tr\tपहला\n2\tb.wav\tr\tदूसरा\n"
    r = fetch_fleurs.fetch_lang("hi", root, m, get_tsv=lambda c: tsv.encode(), get_archive=no_audio,
                                split="train", text_only=True)
    assert r["rows"] == 2
    assert [x["text"] for x in _io.read_jsonl(root / "fleurs_train/hi/text.jsonl")] == ["पहला", "दूसरा"]


def test_fleurs_cli_refuses_row_changes_on_the_test_split():
    with pytest.raises(SystemExit):
        fetch_fleurs.main(["--split", "test", "--rows", "1-5", "--dry-run"])
    with pytest.raises(SystemExit):
        fetch_fleurs.main(["--split", "train", "--dry-run"])


def test_fleurs_split_mapping(monkeypatch):
    import inspect

    import eval.fetch_fleurs as F
    assert F.SPLITS["validation"][:2] == ("dev.tsv", "dev.tar.gz")
    assert F.SPLITS["test"] == ("test.tsv", "test.tar.gz", "fleurs", "fleurs")
    assert inspect.signature(F.fetch_lang).parameters["split"].default == "test"
    calls = []

    def stop(*a, **k):
        raise RuntimeError("stop before any download")
    monkeypatch.setattr(F, "hf_lfs_info", lambda path: calls.append(path) or {"sha256": "0" * 64, "size": 1})
    monkeypatch.setattr(F, "check_disk", stop)
    monkeypatch.setattr(F, "download", stop)
    for split, arch in (("validation", "dev.tar.gz"), ("test", "test.tar.gz")):
        with pytest.raises(RuntimeError, match="stop"):
            F._http_archive(_io.Manifest(Path("/nonexistent/m.json"), "x"), split)("hi_in", Path("/x/a.tar.gz"))
    assert calls == ["data/hi_in/audio/dev.tar.gz", "data/hi_in/audio/test.tar.gz"]
