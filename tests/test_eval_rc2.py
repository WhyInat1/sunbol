"""Eval changes for the second release candidate (RC-1 ruling F3, F5, F8 and the section 3 bars). No models."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from eval import gates, noise_tables  # noqa: E402
from eval.score import INDIAN_POOLED, score_rows  # noqa: E402

SPEED_OK = {"restorations": 0, "speed_warnings": 0, "decodes_speed_off": 1, "errors": 0}


def status(g, bar):
    return {b: s for b, s, _ in g.rows}.get(bar)


def _write(rd: Path, name: str, recs):
    p = rd / name / "current.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")


# ---------------------------------------------------------------- F5: "not run", never 0.00
def test_only_auto_noise_only_rows_print_not_run_and_no_zeroes(tmp_path):
    rd = tmp_path / "results"
    recs = [{"part": "noise_only", "mode": "auto", "id": f"noise_only/{c}_{k}.wav", "category": c, "lang": "hi",
             "nonspeech": c in ("cafe", "street", "station", "fan"), "ref": "",
             "hyp": "You" if (c, k) == ("cafe", 1) else "", "speed": {"value": 1, "source": "off"},
             "call": {"speed": "off"}}
            for c in ("cafe", "street", "station", "fan", "babble") for k in (1, 2, 3)]
    _write(rd, "noise_real", recs)
    s = noise_tables.summarise(rd)
    md = noise_tables.render(s)
    assert "0.00" not in md
    grid = md.split("## Noise grid (mode auto)", 1)[1].split("##", 1)[0]
    assert noise_tables.NOT_RUN_TEXT in grid and "|" not in grid
    nos = md.split("### Noise-only and speed-off (mode auto)", 1)[1].split("##", 1)[0]
    assert "words on the 12 non-speech files: 1." in nos
    for title in ("## Noise grid (mode pinned)", "### Clean grid clips (mode auto)", "## Kathbath noisy (mode native",
                  "## FLEURS natural set", "## No-speech set (B4.1)", "## MUCS Hindi-English",
                  "## Given speed, oracle arm (report only)", "## Edge jitter B5.1 (report only)"):
        sect = md.split(title, 1)[1].split("\n#", 1)[0]
        assert noise_tables.NOT_RUN_TEXT in sect, title
    g = gates.evaluate(s, {})
    assert status(g, "B4.1 noise-only (auto)") == "FAIL"
    assert status(g, "B4.1 noise-only (pinned)") == "NOT RUN"
    assert status(g, "B4.2-N windows (pinned)") == "NOT RUN"
    assert status(g, "N1 natural per language") == "NOT RUN" and status(g, "M1 MUCS") == "NOT RUN"


def test_zero_row_inputs_are_not_run_never_pass(tmp_path):
    s = {"natural": {"groups": {}, "pooled_indian": {"wer": None, "cer": None, "n": 0}, "mode": "native", "n": 0},
         "nospeech": {"pinned": {"clips": 0, "words": 0, "clips_with_words": 0, "worst": [], "reversed_clips": 10,
                                 "reversed_words": 0, "speed": dict(SPEED_OK, decodes_speed_off=0)}},
         "mucs": {"native": {"wer": None, "cer": None, "n": 0}},
         "natural_speed": dict(SPEED_OK, decodes_speed_off=0)}
    g = gates.evaluate(s, {"natural": {"hi": {"wer": 1, "cer": 1}}, "mucs": {"native": {"wer": 1}}})
    for bar in ("N1 natural per language", "N2 natural pooled Indian", "B4.1 no-speech (pinned)", "M1 MUCS",
                "B4.4 speed off"):
        assert status(g, bar) == "NOT RUN", bar
    assert g.overall == "INCOMPLETE" and g.exit_code() == 2


def test_empty_kathbath_section_is_not_run():
    md = noise_tables.render({"kathbath": {"native": {"groups": {}, "n": 0, "pooled": {}}}})
    sect = md.split("## Kathbath noisy (mode native", 1)[1].split("\n#", 1)[0]
    assert noise_tables.NOT_RUN_TEXT in sect and "| all" not in sect


def test_natural_in_the_wrong_mode_is_not_gated():
    s = {"natural": {"groups": {"hi": {"wer": 1, "cer": 1, "n": 25, "errors": 0}}, "mode": "pinned", "n": 25,
                     "pooled_indian": {"wer": 1, "cer": 1, "n": 25}}}
    assert status(gates.evaluate(s, {}), "N1 natural per language") == "NOT RUN"


# ---------------------------------------------------------------- N2 without Sindhi
def test_pooled_indian_excludes_sindhi_and_with_sindhi_is_printed():
    assert "sd" not in INDIAN_POOLED and len(INDIAN_POOLED) == 13
    rows = [{"lang": "hi", "ref": "a b", "hyp": "a b"}, {"lang": "sd", "ref": "a b", "hyp": "x y"},
            {"lang": "en", "ref": "a", "hyp": "a"}]
    s = score_rows(rows)
    assert s["pooled_indian"]["wer"] == 0.0 and s["pooled_indian_with_sd"]["wer"] == 50.0
    nat = noise_tables.natural_summary([dict(r, part="natural", mode="native", id=f"{r['lang']}/051")
                                        for r in rows])
    md = noise_tables.render({"natural": nat})
    assert "pooled Indian (13 measured, no Sindhi) | 0.00" in md and "with Sindhi (information) | 50.00" in md


# ---------------------------------------------------------------- B4.2-N / B4.2-S
def _grid_rec(cat, snr, words, lang="hi", row=51, rid=None):
    return {"part": "main", "mode": "pinned", "category": cat, "snr": snr, "lang": lang, "row": row,
            "id": rid or f"grid/{cat}/{snr:02d}dB/{lang}_{row:03d}.wav", "ref": "a b", "hyp": " ".join(w for w, _ in words),
            "speech_start": 3.0, "speech_end": 6.0,
            "words": [{"word": w, "start": t, "end": t + 0.2} for w, t in words]}


def test_speech_bearing_categories_report_background_words_not_invented(tmp_path):
    rd = tmp_path / "r"
    recs = [_grid_rec("tv_music", 20, [("x", 0.5), ("a", 3.5), ("b", 4.0), ("y", 7.0)]),
            _grid_rec("cafe", 20, [("a", 3.5), ("b", 4.0)])]
    _write(rd, "noise_real", recs)
    s = noise_tables.summarise(rd)
    tv, cafe = s["noise"]["pinned"]["cells"]["tv_music/20"], s["noise"]["pinned"]["cells"]["cafe/20"]
    assert tv["speech_bearing"] and tv["invented"] is None and tv["b42_limit"] is None
    assert tv["background_words"] == 2 and tv["background_per_window"] == 1.0
    assert cafe["b42_pass"] is True and cafe["invented"] == 0
    g = gates.evaluate(s, {})
    assert status(g, "B4.2-N windows (pinned)") == "PASS"
    assert status(g, "B4.2-S background (pinned)") is None  # report only before a baseline holds the counts
    assert any(b.startswith("B4.2-S background words per window (pinned") and "tv_music@20dB 2" in d
               for b, d in g.info)


@pytest.mark.parametrize("now,base,ok", [(13, 10, True), (14, 10, False), (110, 100, True), (111, 100, False),
                                         (3, 0, True), (4, 0, False)])
def test_b42s_regression_guard_after_the_baseline(now, base, ok):
    cell = {"category": "neighbour", "snr": 20, "speech_bearing": True, "invented": None, "background_words": now,
            "background_per_window": None, "untimed": 0, "b42_limit": None, "b42_pass": None, "b43_bar": None}
    s = {"noise": {"pinned": {"cells": {"neighbour/20": cell}, "noise_only": {"files": 0}, "speed": SPEED_OK}}}
    g = gates.evaluate(s, {"b42_speech_bearing": {"neighbour/20": base}})
    assert status(g, "B4.2-S background (pinned)") == ("PASS" if ok else "FAIL")


SPANS = {"spans": [{"source": "noise/demand/TMETRO_ch01.wav", "start_s": 211.5, "end_s": 214.5,
                    "reason": "E1 and E2 agree (test fixture)"}],
         "noise_only_speech_bearing": {"noise_only/station_1.wav": "E1 and E2 agree (test fixture)"}}


def test_station_words_count_as_background_only_inside_an_established_span(tmp_path):
    rd = tmp_path / "r"
    man = {"files": {
        "noise_set/grid/station/20dB/hi_051.wav": {"noise": {"source": "noise/demand/TMETRO_ch01.wav",
                                                             "offset_s": 210.0, "looped": False}},
        "noise_set/grid/station/20dB/hi_052.wav": {"noise": {"source": "noise/demand/TMETRO_ch01.wav",
                                                             "offset_s": 100.0, "looped": False}}}}
    mp, sp = tmp_path / "man.json", tmp_path / "spans.json"
    mp.write_text(json.dumps(man))
    sp.write_text(json.dumps(SPANS))
    # clip 51: word at 2.0-2.2 s -> source 212.1 s, inside the span; clip 52: same clip time, source 102.1 s
    recs = [_grid_rec("station", 20, [("w", 2.0), ("a", 3.5)], row=51),
            _grid_rec("station", 20, [("w", 2.0), ("a", 3.5)], row=52)]
    _write(rd, "noise_real", recs)
    s = noise_tables.summarise(rd, speech_spans=sp, manifest=mp)
    c = s["noise"]["pinned"]["cells"]["station/20"]
    assert c["invented"] == 1 and c["span_background_words"] == 1 and c["b42_pass"] is False
    s0 = noise_tables.summarise(rd)  # without the evidence file every window word counts
    assert s0["noise"]["pinned"]["cells"]["station/20"]["invented"] == 2


def test_spans_need_a_written_reason(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"spans": [{"source": "x", "start_s": 1, "end_s": 2}]}))
    with pytest.raises(SystemExit):
        noise_tables.load_speech_spans(p)


def test_relabelled_noise_only_file_changes_the_denominator_with_its_reason(tmp_path):
    rd = tmp_path / "r"
    recs = [{"part": "noise_only", "mode": "pinned", "id": f"noise_only/{c}_{k}.wav", "category": c, "lang": "hi",
             "nonspeech": True, "ref": "", "hyp": "उत्तेज्य प्रकाकाश" if (c, k) == ("station", 1) else "",
             "call": {"speed": "off"}, "speed": {"value": 1, "source": "off"}}
            for c in ("cafe", "street", "station", "fan") for k in (1, 2, 3)]
    _write(rd, "noise_real", recs)
    sp = tmp_path / "spans.json"
    sp.write_text(json.dumps(SPANS))
    g0 = gates.evaluate(noise_tables.summarise(rd), {})
    assert status(g0, "B4.1 noise-only (pinned)") == "FAIL"
    s = noise_tables.summarise(rd, speech_spans=sp)
    g = gates.evaluate(s, {})
    row = [r for r in g.rows if r[0] == "B4.1 noise-only (pinned)"][0]
    assert row[1] == "PASS" and "0 words on 11/11" in row[2] and "station_1.wav relabelled" in row[2]
    assert "Relabelled speech-bearing" in noise_tables.render(s)


# ---------------------------------------------------------------- F3: digit-free numbers in the baseline
def test_digit_free_ids_and_both_totals_go_to_the_baseline(tmp_path):
    rd = tmp_path / "results"
    nat = [{"part": "natural", "mode": "native", "id": "gu/051", "lang": "gu", "ref": "વર્ષ 1989", "hyp": "વર્ષ"},
           {"part": "natural", "mode": "native", "id": "hi/052", "lang": "hi", "ref": "साल १९८९", "hyp": "साल"},
           {"part": "natural", "mode": "native", "id": "hi/053", "lang": "hi", "ref": "आज मौसम", "hyp": "आज मौसम"}]
    _write(rd, "natural", nat)
    s = noise_tables.summarise(rd)
    assert s["natural"]["digit_free"]["ids"] == ["hi/053"]
    md = noise_tables.render(s)
    assert "no digit" in md and "hi 0.00 / 0.00 on 1 of 2 clips" in md
    b = gates.build_baseline(s, None, "current", [], None)
    assert b["digit_free_ids"]["natural"] == ["hi/053"]
    assert b["natural"]["hi"]["clips"] == 2 and b["digit_free"]["natural"]["hi"]["clips"] == 1
    assert b["natural"]["hi"]["word_errors"] == 1 and b["digit_free"]["natural"]["hi"]["word_errors"] == 0
    # a later run scores exactly the baseline's ids
    nat2 = nat + [{"part": "natural", "mode": "native", "id": "hi/054", "lang": "hi", "ref": "नया", "hyp": "नया"}]
    _write(rd, "natural", nat2)
    s2 = noise_tables.summarise(rd, baseline=b)
    assert s2["natural"]["digit_free"]["ids"] == ["hi/053"]
    g = gates.evaluate(s2, b)
    assert any(name == "natural digit-free" and "same clip ids as the baseline" in d for name, d in g.info)


def test_baseline_holds_the_b42s_counts(tmp_path):
    rd = tmp_path / "r"
    _write(rd, "noise_real", [_grid_rec("neighbour", 10, [("x", 0.5), ("y", 1.0), ("a", 3.5)])])
    s = noise_tables.summarise(rd)
    b = gates.build_baseline(s, None, "current", [], None)
    assert b["b42_speech_bearing"] == {"neighbour/10": 2}
    assert gates.baseline_from_summary(s)["b42_speech_bearing"] == {"neighbour/10": 2}


# ---------------------------------------------------------------- F8: 1x reference column
def test_given_speed_prints_the_1x_reference_next_to_the_arms():
    recs = [{"part": "speed_given", "kind": k, "factor": f, "lang": "hi", "ref": "a b c d", "hyp": h}
            for k, f, h in (("atempo", 2.0, "a b"), ("resampled", 2.0, "a b c"), ("source", 1.0, "a b c d"))]
    sp = noise_tables.speed_summary(recs)
    assert sp["groups"]["source/1x"]["wer"] == 0.0
    md = noise_tables.render({"speed_given": sp})
    sect = md.split("## Given speed", 1)[1]
    assert "| kind | 1x (source) | 2x |" in sect
    assert "| atempo | 0.00 | 50.00 |" in sect and "| resampled | 0.00 | 25.00 |" in sect


def test_given_speed_runner_adds_the_source_clips_at_1x(tmp_path):
    from eval import _io, _refs, run_speed_given

    root = tmp_path / "data"
    _io.write_jsonl(root / "fleurs/hi/meta.jsonl", [
        {"row": 51, "path": "fleurs/hi/a.wav", "set": "natural", "text": "एक"},
        {"row": 52, "path": "fleurs/hi/b.wav", "set": "natural", "text": "दो"}])
    _refs.clear_cache()
    try:
        m = _io.Manifest(tmp_path / "m.json", "speed_given")
        items = run_speed_given.build_items(root, m, ["hi"], 2, kinds=())
    finally:
        _refs.clear_cache()
    assert [it["id"] for it in items] == ["source/1x/hi/051", "source/1x/hi/052"]
    assert all(it["opts"] == {"speed": "off"} and it["path"].endswith(("a.wav", "b.wav")) for it in items)
