"""Runners, engine adapter, resume, tables and the scores-only rule, with a fake
engine (no models, no network)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from eval import _io, _refs, gates, noise_tables, run_noise, run_noise_real  # noqa: E402
from eval._engine import EVAL_AUTO_SPEED_NAME, Engine, EngineUnavailable, normalise_result  # noqa: E402
from eval._runner import DEFAULT_MODES, MODES, parse_modes, run_items  # noqa: E402

SECRET = "गोपनीय वाक्य"  # stands in for Kathbath reference text


# ---------------------------------------------------------------- adapter
class W:
    def __init__(self, code):
        self.code = code


class Res:
    def __init__(self):
        self.text = "नमस्ते दुनिया"
        self.language = "hi"
        self.language_confidence = 0.9
        self.segments = [{"start": 3.0, "end": 4.0, "text": "नमस्ते दुनिया"}]
        self.words = []
        self.warnings = [W("low_confidence")]
        self.speed = {"value": 1, "kind": None, "source": "off"}


def test_normalise_attribute_style_result():
    r = normalise_result(Res())
    assert r["hyp"] == "नमस्ते दुनिया" and r["warnings"] == ["low_confidence"]
    assert r["speed"]["source"] == "off" and r["segments"][0]["end"] == 4.0
    assert normalise_result({"text": "x", "warnings": [{"code": "no_speech"}]})["warnings"] == ["no_speech"]


def test_engine_records_errors_instead_of_raising():
    def boom(path, **kw):
        raise RuntimeError("model missing")
    out = Engine(boom).transcribe("x.wav", audio_sec=2.0)
    assert out["error"] == "EXCEPTION:RuntimeError" and out["hyp"] == "" and out["audio_sec"] == 2.0


def test_engine_refuses_eval_speed_unless_allowed():
    calls = []
    eng = Engine(lambda p, **kw: calls.append(kw) or {"text": ""})
    with pytest.raises(ValueError):
        eng.transcribe("x.wav", speed=EVAL_AUTO_SPEED_NAME, audio_sec=1.0)
    Engine(lambda p, **kw: calls.append(kw) or {"text": ""}, allow_eval_speed=True).transcribe(
        "x.wav", speed=EVAL_AUTO_SPEED_NAME, audio_sec=1.0)
    assert calls[-1]["speed"] == EVAL_AUTO_SPEED_NAME


def test_engine_unavailable_without_core(monkeypatch):
    monkeypatch.setitem(sys.modules, "sunbol", None)
    with pytest.raises(EngineUnavailable):
        Engine()


def test_default_modes_exclude_eval_speed():
    assert parse_modes(None) == ["pinned", "auto"] == list(DEFAULT_MODES)
    assert "speed_auto" in MODES and "speed_auto" not in parse_modes(None)
    assert parse_modes("pinned,speed_auto") == ["pinned", "speed_auto"]
    with pytest.raises(SystemExit):
        parse_modes("pinned,turbo")


# ---------------------------------------------------------------- a small world
@pytest.fixture
def world(tmp_path):
    root = tmp_path / "data"
    for lang in ("hi", "kn"):
        _io.write_jsonl(root / f"fleurs/{lang}/meta.jsonl", [
            {"row": 1, "path": f"fleurs/{lang}/a.wav", "set": "tv", "text": "समाचार आज रात"},
            {"row": 51, "path": f"fleurs/{lang}/b.wav", "set": "natural", "text": "एक दो तीन चार"},
            {"row": 52, "path": f"fleurs/{lang}/c.wav", "set": "natural", "text": "पांच छह सात आठ"}])
    _io.write_jsonl(root / "kathbath/hi/meta.jsonl",
                    [{"idx": 1, "file": "k.m4a", "path": "kathbath/hi/k.m4a", "wav": "kathbath/hi/k.wav",
                      "text": SECRET, "lang": "hi"}])
    files = {}
    for lang in ("hi", "kn"):
        for row in (51, 52):
            base = {"lang": lang, "row": row, "speech_start": 3.0, "speech_end": 5.0, "duration": 8.0,
                    "ref": f"fleurs/{lang}/x.wav", "sha256": "0" * 64, "bytes": 1}
            files[f"noise_set/clean/{lang}_{row:03d}.wav"] = dict(base, part="clean", category="clean")
            for cat in ("cafe", "tv_music"):
                for snr in (20, 10, 5, 0):
                    e = dict(base, part="grid", category=cat, snr=snr)
                    if cat == "tv_music":
                        e["tv_voice"] = {"lang": lang, "clips": [{"row": 1}]}
                    files[f"noise_set/grid/{cat}/{snr:02d}dB/{lang}_{row:03d}.wav"] = e
    for cat in ("cafe", "street", "station", "fan", "babble", "neighbour", "tv_music"):
        for k in (1, 2, 3):
            files[f"noise_set/noise_only/{cat}_{k}.wav"] = {
                "part": "noise_only", "category": cat, "nonspeech": cat in ("cafe", "street", "station", "fan"),
                "duration": 30.0, "sha256": "0" * 64, "bytes": 1}
    for i in range(50):
        files[f"noise_set/nospeech/{i:02d}.wav"] = {"part": "nospeech", "category": "real", "duration": 60.0}
    for i in range(10):
        files[f"noise_set/reversed/r{i}.wav"] = {"part": "reversed", "category": "reversed", "duration": 5.0}
    _refs.clear_cache()
    yield root, {"files": files}
    _refs.clear_cache()


def fake_engine(*, invent_at=None, leak=False, speak_on_noise=False, restore=False):
    """Echo the reference with word times inside the speech window."""
    refs = {}

    def fn(path, language, script, speed, speed_kind, timestamps):
        p = str(path)
        info = refs.get(p, {})
        ref = info.get("ref", "")
        ws = [{"word": w, "start": 3.1 + 0.3 * i, "end": 3.3 + 0.3 * i} for i, w in enumerate(ref.split())]
        cat, snr = info.get("category"), info.get("snr")
        if invent_at and (cat, snr) == invent_at:
            ws.append({"word": "भूत", "start": 6.5, "end": 6.8})
        if leak and cat == "tv_music":
            ws.append({"word": "समाचार", "start": 4.0, "end": 4.2})
        if speak_on_noise and info.get("part") == "noise_only" and info.get("nonspeech"):
            ws.append({"word": "हम्म", "start": 1.0, "end": 1.2})
        text = " ".join(w["word"] for w in ws)
        sp = {"value": 2.0, "kind": "stretched", "source": "detected"} if restore else \
            {"value": 1, "kind": None, "source": "off"}
        return {"text": text, "language": language, "words": ws if timestamps else [], "warnings": [], "speed": sp}

    def register(items):
        for it in items:
            refs[it["path"]] = it
    return fn, register


def run_world(root, manifest, tmp_path, run="current", **kw):
    fn, register = fake_engine(**kw)
    items = run_noise_real.items_for(root, manifest, run_noise_real.PARTS)
    register(items)
    rd = tmp_path / "results"
    res = _io.Results(rd / "noise_real" / f"{run}.jsonl")
    s = run_items(Engine(fn), items, res, ["pinned", "auto"], timestamps=True)
    ns_items = run_noise.nospeech_items(root, manifest)
    register(ns_items)
    run_items(Engine(fn), ns_items, _io.Results(rd / "noise" / f"{run}.jsonl"), ["pinned", "auto"], timestamps=True)
    return rd, s, items


def test_items_and_pins(world):
    root, manifest = world
    items = run_noise_real.items_for(root, manifest, run_noise_real.PARTS)
    by = {}
    for it in items:
        by.setdefault(it["part"], []).append(it)
    assert len(by["main"]) == 2 * 2 * 2 * 4 and len(by["clean"]) == 4
    assert len(by["noise_only"]) == 21 and all(it["lang"] == "hi" for it in by["noise_only"])
    assert by["kathbath"][0]["ref"] == SECRET
    tv = [it for it in by["main"] if it["category"] == "tv_music"][0]
    assert tv["background"] == "समाचार आज रात"
    assert len(run_noise.nospeech_items(root, manifest)) == 60


def test_resume_after_interruption(world, tmp_path):
    root, manifest = world
    fn, register = fake_engine()
    items = run_noise_real.items_for(root, manifest, ["clean"])
    register(items)
    res_path = tmp_path / "r.jsonl"
    s1 = run_items(Engine(fn), items, _io.Results(res_path), ["pinned", "auto"], limit=3)
    assert s1["new"] == 3 and s1["stopped"]
    seen = []
    s2 = run_items(Engine(lambda p, **kw: seen.append(p) or fn(p, **kw)), items, _io.Results(res_path),
                   ["pinned", "auto"])
    assert s2["new"] == 5 and s2["skipped"] == 3 and len(seen) == 5
    keys = [json.loads(x)["key"] for x in res_path.read_text().splitlines()]
    assert len(keys) == len(set(keys)) == 8
    rec = json.loads(res_path.read_text().splitlines()[0])
    assert rec["call"]["speed"] == "off" and rec["call"]["language"] in ("hi", "kn", "auto")


def test_clean_run_passes_noise_gates(world, tmp_path):
    root, manifest = world
    rd, s, _ = run_world(root, manifest, tmp_path)
    assert s["errors"] == 0
    summ = noise_tables.summarise(rd)
    cell = summ["noise"]["pinned"]["cells"]["cafe/20"]
    assert cell["indian_wer"] == 0.0 and cell["increase"] == 0.0 and cell["invented"] == 0
    g = gates.evaluate(summ, {})
    st = {b: s for b, s, _ in g.rows}
    assert st["B4.1 noise-only (pinned)"] == "PASS" and st["B4.1 no-speech (auto)"] == "PASS"
    assert st["B4.2-N windows (pinned)"] == "PASS" and st["B4.4 speed off"] == "PASS"
    assert st["N1 natural per language"] == "NOT RUN" and g.overall == "INCOMPLETE" and g.exit_code() == 2


def test_invented_words_fail_b42_and_leak_is_measured(world, tmp_path):
    root, manifest = world
    rd, _, _ = run_world(root, manifest, tmp_path, invent_at=("cafe", 10), leak=True)
    summ = noise_tables.summarise(rd)
    cells = summ["noise"]["pinned"]["cells"]
    assert cells["cafe/10"]["invented"] == 4 and cells["cafe/10"]["b42_pass"] is False
    assert cells["tv_music/20"]["bsl_leaked"] == 4 and cells["tv_music/20"]["bsl_background_words"] == 12
    assert cells["tv_music/20"]["bsl_leak_rate"] == pytest.approx(33.33, abs=0.01)
    g = gates.evaluate(summ, {})
    row = [r for r in g.rows if r[0] == "B4.2-N windows (pinned)"][0]
    assert row[1] == "FAIL" and "cafe@10dB: 4 > 0" in row[2]


def test_words_on_noise_and_restorations_fail(world, tmp_path):
    root, manifest = world
    rd, _, _ = run_world(root, manifest, tmp_path, speak_on_noise=True, restore=True)
    g = gates.evaluate(noise_tables.summarise(rd), {})
    st = {b: s for b, s, _ in g.rows}
    assert st["B4.1 noise-only (pinned)"] == "FAIL" and st["B4.4 speed off"] == "FAIL"
    assert st["B4.1 no-speech (pinned)"] == "FAIL"  # restorations count there too
    assert g.exit_code() == 1


def test_tables_and_summary_never_contain_reference_text(world, tmp_path):
    root, manifest = world
    rd, _, _ = run_world(root, manifest, tmp_path)
    summ = noise_tables.summarise(rd)
    md = noise_tables.render(summ)
    blob = json.dumps(summ, ensure_ascii=False) + md
    assert SECRET not in blob and "एक दो" not in blob
    assert "Kathbath noisy" in md and summ["kathbath"]["pinned"]["pooled"]["n"] == 1


def test_noise_tables_cli_writes_files(world, tmp_path):
    root, manifest = world
    rd, _, _ = run_world(root, manifest, tmp_path)
    md, js = tmp_path / "out.md", tmp_path / "out.json"
    assert noise_tables.main(["--results-dir", str(rd), "--md", str(md), "--json", str(js)]) == 0
    assert md.read_text().startswith("# Sunbol evaluation tables")
    assert gates.main(["--summary", str(js), "--baseline", str(tmp_path / "none.json")]) == 2


def echo_engine(path, language, script, speed, speed_kind, timestamps):
    """Module-level fake used through --engine (returns the clip's file stem)."""
    return {"text": Path(path).stem, "language": language, "warnings": [], "speed": {"value": None, "source": "off"}}


def test_cli_natural_and_gates_end_to_end(tmp_path):
    from eval import run_natural
    root = tmp_path / "data"
    rows = [{"row": 51, "path": "fleurs/hi/एक.wav", "set": "natural", "text": "एक"},
            {"row": 52, "path": "fleurs/hi/दो.wav", "set": "natural", "text": "तीन"}]
    _io.write_jsonl(root / "fleurs/hi/meta.jsonl", rows)
    _refs.clear_cache()
    out = tmp_path / "res" / "natural" / "current.jsonl"
    rc = run_natural.main(["--data-dir", str(root), "--engine", f"{__name__}:echo_engine", "--out", str(out),
                           "--langs", "hi"])
    assert rc == 0 and len(_io.read_jsonl(out)) == 2
    summ = noise_tables.summarise(tmp_path / "res")
    assert summ["natural"]["groups"]["hi"]["wer"] == 50.0
    base = {"natural": {"hi": {"wer": 49.5, "cer": 60.0}}, "natural_pooled_indian": {"wer": 50.0}}
    g = gates.evaluate(summ, base)
    assert {b: s for b, s, _ in g.rows}["N1 natural per language"] == "PASS"
    assert {b: s for b, s, _ in g.rows}["N2 natural pooled Indian"] == "PASS"
    _refs.clear_cache()


SEEN_TS = []


def ts_engine(path, language, script, speed, speed_kind, timestamps):
    """Module-level fake used through --engine: records the timestamps argument."""
    SEEN_TS.append(timestamps)
    return {"text": "", "language": language, "warnings": [], "speed": {"value": None, "source": "off"}}


@pytest.mark.parametrize("flag,expect", [([], True), (["--no-timestamps"], False)])
def test_run_noise_real_timestamps_switch(world, tmp_path, flag, expect):
    from eval import run_noise_real as R
    root, manifest = world
    mp = tmp_path / "m.json"
    mp.write_text(json.dumps(manifest))
    out = tmp_path / "res.jsonl"
    SEEN_TS.clear()
    rc = R.main(["--data-dir", str(root), "--engine", f"{__name__}:ts_engine", "--parts", "noise_only",
                 "--modes", "pinned", "--manifest", str(mp), "--out", str(out)] + flag)
    assert rc == 0 and len(SEEN_TS) == 21 and set(SEEN_TS) == {expect}
    recs = _io.read_jsonl(out)
    assert all(r["call"]["timestamps"] is expect for r in recs)


@pytest.mark.parametrize("flag,expect", [([], True), (["--no-timestamps"], False)])
def test_run_noise_timestamps_switch(world, tmp_path, flag, expect):
    root, manifest = world
    mp = tmp_path / "m.json"
    mp.write_text(json.dumps(manifest))
    out = tmp_path / "res.jsonl"
    SEEN_TS.clear()
    rc = run_noise.main(["--data-dir", str(root), "--engine", f"{__name__}:ts_engine", "--modes", "pinned,auto",
                         "--manifest", str(mp), "--out", str(out)] + flag)
    assert rc == 0 and len(SEEN_TS) == 120 and set(SEEN_TS) == {expect}  # 50 no-speech + 10 reversed, two modes
    recs = _io.read_jsonl(out)
    assert len(recs) == 120 and all(r["call"]["timestamps"] is expect for r in recs)
