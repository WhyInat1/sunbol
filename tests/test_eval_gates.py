"""Gate evaluation for the v0.1 hard bars, on hand-made summaries (no models)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from eval import gates, noise_tables  # noqa: E402
from eval._io import MANIFEST_DIR  # noqa: E402


def nat(groups, pooled):
    return {"natural": {"groups": {k: {"wer": w, "cer": c, "n": 25, "errors": 0} for k, (w, c) in groups.items()},
                        "pooled_indian": {"wer": pooled, "cer": 1.0, "n": 50}, "mode": "native", "n": 50},
            "natural_speed": {"decodes_speed_off": 50, "restorations": 0, "speed_warnings": 0, "errors": 0}}


def status(g, bar):
    return {b: s for b, s, _ in g.rows}[bar]


BASE = {"natural": {"hi": {"wer": 10.0, "cer": 5.0}, "kn": {"wer": 20.0, "cer": 4.0}},
        "natural_pooled_indian": {"wer": 15.0}, "mucs": {"native": {"wer": 60.0}}}


@pytest.mark.parametrize("hi,kn,pooled,n1,n2", [
    ((10.5, 5.5), (20.0, 4.0), 15.1, "PASS", "PASS"),     # exactly on the bars
    ((10.51, 5.0), (20.0, 4.0), 15.0, "FAIL", "PASS"),    # dWER just over +0.5
    ((10.0, 5.6), (20.0, 4.0), 15.0, "FAIL", "PASS"),     # dCER over
    ((10.0, 5.0), (19.0, 4.0), 15.11, "PASS", "FAIL"),    # pooled over +0.1
])
def test_natural_bars(hi, kn, pooled, n1, n2):
    g = gates.evaluate(nat({"hi": hi, "kn": kn}, pooled), BASE)
    assert status(g, "N1 natural per language") == n1
    assert status(g, "N2 natural pooled Indian") == n2


def test_natural_without_pooled_baseline_is_not_a_pass():
    base = dict(BASE, natural_pooled_indian=None)
    g = gates.evaluate(nat({"hi": (10, 5), "kn": (20, 4)}, 15.0), base)
    assert status(g, "N2 natural pooled Indian") == "NO BASELINE"
    base2 = {"natural": {"hi": {"wer": 10, "cer": 5}}}
    g = gates.evaluate(nat({"hi": (10, 5), "kn": (20, 4)}, 15.0), base2)
    assert status(g, "N1 natural per language") == "NO BASELINE"


@pytest.mark.parametrize("wer,expect", [(60.5, "PASS"), (60.51, "FAIL")])
def test_mucs_bar(wer, expect):
    s = {"mucs": {"native": {"wer": wer, "cer": 30.0, "n": 64}, "pinned": {"wer": 99.0, "cer": 50.0, "n": 64}}}
    assert status(gates.evaluate(s, BASE), "M1 MUCS") == expect


def test_everything_missing_is_incomplete_not_pass():
    g = gates.evaluate({}, BASE)
    assert g.overall == "INCOMPLETE" and g.exit_code() == 2
    assert all(s in ("NOT RUN", "NO BASELINE") for _, s, _ in g.rows)


def test_nospeech_needs_exactly_50_clips():
    s = {"nospeech": {m: {"clips": 49, "words": 0, "clips_with_words": 0, "worst": [], "reversed_clips": 10,
                          "reversed_words": 7, "speed": {"restorations": 0, "speed_warnings": 0,
                                                         "decodes_speed_off": 49, "errors": 0}}
                      for m in ("pinned", "auto")}}
    g = gates.evaluate(s, BASE)
    assert status(g, "B4.1 no-speech (pinned)") == "FAIL"
    assert any("reversed" in b for b, _ in g.info)  # reversed speech is information only


def test_b42_untimed_words_fail():
    cell = {"category": "cafe", "snr": 20, "invented": 0, "untimed": 2, "b42_limit": 0, "b42_pass": False,
            "b43_bar": 3.0, "increase": 1.0, "b43_over": False}
    s = {"noise": {"pinned": {"cells": {"cafe/20": cell}, "noise_only": {"files": 0},
                              "speed": {"restorations": 0, "speed_warnings": 0, "decodes_speed_off": 1, "errors": 0}}}}
    g = gates.evaluate(s, BASE, noise_modes=("pinned",))
    row = [r for r in g.rows if r[0] == "B4.2-N windows (pinned)"][0]
    assert row[1] == "FAIL" and "untimed" in row[2]


def test_b43_is_report_only():
    cell = {"category": "street", "snr": 20, "invented": 0, "untimed": 0, "b42_limit": 0, "b42_pass": True,
            "b43_bar": 3.0, "increase": 4.5, "b43_over": True}
    s = {"noise": {"pinned": {"cells": {"street/20": cell}, "noise_only": {"files": 0},
                              "speed": {"restorations": 0, "speed_warnings": 0, "decodes_speed_off": 1, "errors": 0}}}}
    g = gates.evaluate(s, BASE, noise_modes=("pinned",))
    assert status(g, "B4.2-N windows (pinned)") == "PASS"
    assert any("OVER" in d for _, d in g.info)


def test_baseline_from_summary_and_default_file():
    bs = nat({"hi": (10, 5)}, 12.0)
    bs["mucs"] = {"native": {"wer": 61.0, "cer": 1, "n": 64}}
    b = gates.baseline_from_summary(bs)
    assert b["natural_pooled_indian"]["wer"] == 12.0 and b["mucs"]["native"]["wer"] == 61.0
    ref = json.loads((MANIFEST_DIR / "baseline_first_build.json").read_text())
    assert len(ref["natural"]) == 15 and ref["mucs"]["native"]["wer"] == 63.79


def test_render_and_exit_codes():
    g = gates.Gate()
    g.add("X", "PASS", "ok")
    assert g.exit_code() == 0 and "OVERALL: PASS" in g.render()
    g.add("Y", "FAIL", "bad")
    assert g.exit_code() == 1 and "OVERALL: FAIL" in g.render()


def test_jitter_and_speed_summaries():
    recs = []
    for v, hyp in (("orig", "a b c d"), ("lead+0.1", "b c d"), ("tail+0.1", "a b c")):
        recs.append({"part": "edge_jitter", "lang": "hi", "variant": v, "clip": "hi/051", "ref": "a b c d",
                     "hyp": hyp})
    j = noise_tables.jitter_summary(recs)
    assert j["variants"]["lead+0.1"]["first_word_lost"] == 1 and j["variants"]["tail+0.1"]["last_word_lost"] == 1
    assert j["max_wer_spread"] == 25.0
    sp = noise_tables.speed_summary([{"part": "speed_given", "kind": "atempo", "factor": 2.0, "lang": "hi",
                                      "ref": "a b", "hyp": "a"}])
    assert sp["groups"]["atempo/2x"]["wer"] == 50.0


# ---------------------------------------------------------------- RC baseline rules

def _cell(cat, snr, invented, limit, ok):
    return {"category": cat, "snr": snr, "invented": invented, "untimed": 0, "b42_limit": limit, "b42_pass": ok,
            "b43_bar": None, "increase": 0.0, "b43_over": False}


SPEED_OK = {"restorations": 0, "speed_warnings": 0, "decodes_speed_off": 1, "errors": 0}


def test_b42_is_hard_on_the_pinned_grid_only():
    s = {"noise": {"pinned": {"cells": {"cafe/20": _cell("cafe", 20, 0, 0, True)}, "noise_only": {"files": 0},
                              "speed": SPEED_OK},
                   "auto": {"cells": {"cafe/20": _cell("cafe", 20, 3, 0, False)}, "noise_only": {"files": 0},
                            "speed": SPEED_OK}}}
    g = gates.evaluate(s, BASE)
    bars = {b for b, _, _ in g.rows}
    assert status(g, "B4.2-N windows (pinned)") == "PASS" and "B4.2-N windows (auto)" not in bars
    assert any(b == "B4.2-N windows (auto, report only)" and "would fail" in d for b, d in g.info)
    assert g.overall != "FAIL"


def test_b42_pinned_grid_missing_is_not_run():
    g = gates.evaluate({}, BASE)
    assert status(g, "B4.2-N windows (pinned)") == "NOT RUN" and "B4.2-N windows (auto)" not in {b for b, _, _ in g.rows}


def _counts(sub, dele, ins, ref):
    return {"sub": sub, "del": dele, "ins": ins, "ref": ref}


def test_n2_uses_counts_when_both_sides_have_them():
    s = nat({"hi": (10, 5)}, 15.0)
    s["natural"]["pooled_indian"]["words"] = _counts(10, 5, 0, 100)    # 15.0000
    base = {"natural": {"hi": {"wer": 10, "cer": 5}},
            "natural_pooled_indian": {"wer": 14.9, "words": _counts(10, 4, 0, 94)}}  # 14.8936 -> d 0.1064
    row = [r for r in gates.evaluate(s, base).rows if r[0] == "N2 natural pooled Indian"][0]
    assert row[1] == "FAIL" and "from counts" in row[2]  # the rounded rates (15.0 - 14.9 = 0.1) would have passed


def test_set_baseline_marks_n1_n2_m1():
    s = nat({"hi": (30, 9)}, 99.0)
    s["mucs"] = {"native": {"wer": 70.0, "cer": 30.0, "n": 64}}
    g = gates.evaluate(s, {}, set_baseline=True)
    for bar in ("N1 natural per language", "N2 natural pooled Indian", "M1 MUCS"):
        assert status(g, bar) == "BASELINE SET"


FB = json.loads((MANIFEST_DIR / "baseline_first_build.json").read_text())


@pytest.mark.parametrize("hi,flag", [((11.43, 8.91), False), ((14.44, 8.91), True), ((8.42, 8.91), True),
                                     ((11.43, 10.42), True), ((11.43, 7.40), True), ((14.43, 10.41), False)])
def test_sanity_flags_both_directions(hi, flag):
    g = gates.evaluate(nat({"hi": hi}, 10.0), {}, first_build=FB)
    row = [r for r in g.sanity if r["name"] == "natural hi"][0]
    assert row["flag"] is flag
    if flag:
        assert "SANITY FLAG" in g.render() and g.exit_code() == 2


def test_sindhi_is_reported_never_flagged():
    g = gates.evaluate(nat({"sd": (50.0, 40.0)}, 10.0), {}, first_build=FB)
    row = [r for r in g.sanity if r["name"] == "natural sd"][0]
    assert row["flag"] is False and "never flagged" in g.render()


def test_sanity_covers_mucs_clean_and_kathbath():
    s = {"mucs": {"native": {"wer": 67.0, "cer": 1.0, "n": 64}},
         "noise": {"pinned": {"cells": {}, "noise_only": {"files": 0}, "speed": SPEED_OK,
                              "clean": {"pooled_indian": {"wer": 14.0, "cer": 6.0}}}},
         "kathbath": {"native": {"groups": {}, "n": 180, "pooled": {"wer": 20.0, "cer": 5.0}}}}
    rows = {r["name"]: r["flag"] for r in gates.evaluate(s, {}, first_build=FB).sanity}
    assert rows == {"MUCS native": True, "clean pooled Indian": True, "Kathbath all (native)": False}


def test_kathbath_native_is_compared_with_the_first_build_native_figure():
    """RC-1 ruling: Kathbath runs with script native and is compared with 19.4 / 4.3, not the 20.7 / 5.5 that
    included Roman-letter rows."""
    assert FB["kathbath_all_native"] == {"wer": 19.4, "cer": 4.3}
    s = {"kathbath": {"native": {"groups": {}, "n": 180, "pooled": {"wer": 18.35, "cer": 3.74}},
                      "pinned": {"groups": {}, "n": 180, "pooled": {"wer": 99.0, "cer": 99.0}}}}
    row = [r for r in gates.evaluate(s, {}, first_build=FB).sanity if r["name"].startswith("Kathbath")]
    assert len(row) == 1 and row[0]["name"] == "Kathbath all (native)"
    assert (row[0]["dwer"], row[0]["dcer"], row[0]["flag"]) == (-1.05, -0.56, False)


def _all_pass_summary():
    s = nat({"hi": (11.43, 8.91), "en": (5.35, 2.53)}, 10.0)
    s["natural"]["groups"]["hi"].update(words=_counts(40, 10, 7, 500), chars=_counts(80, 20, 9, 1200))
    s["natural"]["pooled_indian"].update(words=_counts(40, 10, 7, 500), chars=_counts(80, 20, 9, 1200), errors=0)
    s["mucs"] = {"native": {"wer": 63.79, "cer": 30.0, "n": 64, "words": _counts(1, 1, 1, 10)}}
    cells = {f"{c}/{snr}": _cell(c, snr, 0, 0, True) for c in ("cafe", "tv_music") for snr in (20, 10)}
    no = {"files": 21, "nonspeech_files": 12, "nonspeech_words": 0}
    s["noise"] = {m: {"cells": cells, "noise_only": no, "speed": SPEED_OK,
                      "clean": {"pooled_indian": {"wer": 14.89, "cer": 4.32, "n": 60}}} for m in ("pinned", "auto")}
    s["nospeech"] = {m: {"clips": 50, "words": 0, "clips_with_words": 0, "worst": [], "reversed_clips": 10,
                         "reversed_words": 0, "speed": SPEED_OK} for m in ("pinned", "auto")}
    return s


def test_set_baseline_writes_counts_and_provenance_without_text(tmp_path):
    js = tmp_path / "summary.json"
    js.write_text(json.dumps(_all_pass_summary()))
    res = tmp_path / "res" / "natural"
    res.mkdir(parents=True)
    (res / "current.jsonl").write_text('{"hyp": "secret hypothesis text"}\n')
    out, dec = tmp_path / "baseline_rc.json", tmp_path / "decodes"
    rc = gates.main(["--summary", str(js), "--results-dir", str(tmp_path / "res"), "--set-baseline",
                     "--baseline-out", str(out), "--decodes-out", str(dec), "--command", "python -m eval.run_natural"])
    assert rc == 0 and out.exists()
    b = json.loads(out.read_text())
    hi = b["natural"]["hi"]
    assert (hi["reference_words"], hi["word_errors"], hi["reference_characters"], hi["character_errors"]) == (500, 57, 1200, 109)
    assert b["natural_pooled_indian"]["word_errors"] == 57 and b["mucs"]["native"]["wer"] == 63.79
    assert b["commands"] == ["python -m eval.run_natural"] and b["created"]
    assert b["engine"]["whisper_beam_size"] == 5 and b["engine"]["RULE_MARGIN"] == 1.2
    assert "assets/encoder.onnx" in b["models"]["indicconformer-600m"]["files"]
    assert set(b["decode_files"]) == {"natural/current.jsonl"} and (dec / "natural/current.jsonl").exists()
    assert "secret" not in out.read_text()
    # gating a later run against it
    g = gates.evaluate(_all_pass_summary(), b)
    assert status(g, "N1 natural per language") == "PASS" and status(g, "N2 natural pooled Indian") == "PASS"
    assert status(g, "M1 MUCS") == "PASS"


def test_set_baseline_refuses_when_a_hard_bar_fails(tmp_path):
    s = _all_pass_summary()
    s["nospeech"]["auto"]["words"] = 2
    js = tmp_path / "summary.json"
    js.write_text(json.dumps(s))
    out = tmp_path / "baseline_rc.json"
    assert gates.main(["--summary", str(js), "--set-baseline", "--baseline-out", str(out)]) == 1
    assert not out.exists()


def test_open_flag_exits_2_until_accepted(tmp_path):
    s = _all_pass_summary()
    s["natural"]["groups"]["hi"]["wer"] = 20.0
    js, acc = tmp_path / "summary.json", tmp_path / "accepted.json"
    js.write_text(json.dumps(s))
    base = tmp_path / "base.json"
    base.write_text(json.dumps(gates.baseline_from_summary(s)))
    assert gates.main(["--summary", str(js), "--baseline", str(base)]) == 2
    acc.write_text(json.dumps({"natural hi": "cause note accepted in writing"}))
    assert gates.main(["--summary", str(js), "--baseline", str(base), "--accepted-flags", str(acc)]) == 0


def test_report_header_discloses_the_language_detection_tuning():
    md = noise_tables.render({"mucs": {"native": {"wer": 60.0, "cer": 30.0, "n": 64},
                                       "pinned": {"wer": 70.0, "cer": 35.0, "n": 64}}})
    assert noise_tables.LID_NOTE in md.split("## ", 1)[0]
    assert noise_tables.LID_NOTE.startswith("Language detection note: Sunbol's language-detection settings")
    assert "72 clips from the Kathbath test set" in noise_tables.LID_NOTE
    assert noise_tables.LID_NOTE.endswith(
        "Hindi and Urdu detection was also checked, not adjusted, on 12 FLEURS test clips (rows 51-56) in this "
        "report's natural-375 set. No setting changed afterwards, and auto-mode results on those clips back no claim.")
    assert noise_tables.RULE_MARGIN_NOTE == (
        "RULE_MARGIN = 1.2 was set by hand; no record exists of the data it was chosen on. MUCS Roman-script results "
        "are report only and back no claim.")
    assert noise_tables.RULE_MARGIN_NOTE in md.split("## ", 1)[0]
    sys.path.insert(0, str(MANIFEST_DIR.parents[1] / "python"))
    from sunbol import xlit_model
    src = (MANIFEST_DIR.parents[1] / "python/sunbol/xlit_model.py").read_text("utf-8")
    assert xlit_model.RULE_MARGIN == 1.2
    assert ("# RULE_MARGIN = 1.2 was set by hand; no record exists of the data it was chosen on. MUCS Roman-script "
            "results are\n# report only and back no claim.") in src
    pinned_row = [l for l in md.splitlines() if l.startswith("| pinned")][0]
    assert noise_tables.MUCS_ROMAN_NOTE in pinned_row
    native_row = [l for l in md.splitlines() if l.startswith("| native")][0]
    assert noise_tables.MUCS_ROMAN_NOTE not in native_row
    bench = (MANIFEST_DIR.parents[1] / "reports" / "BENCHMARK.md").read_text("utf-8")
    assert noise_tables.LID_NOTE in bench.split("## ", 1)[0]
    assert noise_tables.RULE_MARGIN_NOTE in bench.split("## ", 1)[0]
