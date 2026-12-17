"""Development-data tools for the second release candidate (RC-1 ruling D2, F2, F7). No models, no network."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from eval import dev_timing, hinglish_check, indic_guard_dev, whisper_guard_dev, xbench  # noqa: E402
from eval._io import write_wav  # noqa: E402

from conftest import speechlike  # noqa: E402


# ---------------------------------------------------------------- F2: code-mix trace and false-mix rate
def test_code_mix_trace_names_each_counted_token_and_the_branch():
    from sunbol.codemix import code_mix_trace, is_code_mixed

    text = "आज की मीटिंग में बेस्ट कॉस्ट्यूम पर बात हुई"  # written for this test
    t = code_mix_trace(text, "hi")
    reasons = {c["clean"]: c["reason"] for c in t["counted"]}
    assert reasons.get("कॉस्ट्यूम") == "o-vowel"
    assert t["english"] == len(t["counted"]) and t["mixed"] == is_code_mixed(text, "hi")[0]
    assert t["branch"] in (None, "eng >= 3", "eng >= 2 and >= 20%", "eng >= 3 and eng >= 2 and >= 20%")


def test_false_mix_rate_counts_and_ranks():
    texts = [("a", "आज मौसम अच्छा है"), ("b", "मीटिंग ऑफिस कॉल"), ("c", "घर चलो")]
    r = hinglish_check.false_mix_rate(texts, "hi", top=2)
    assert r["total"] == 3 and r["top"][0]["id"] == "b"
    assert r["mixed"] == 1 and r["top"][0]["mixed"] and r["rate"] == pytest.approx(1 / 3)
    assert r["above_disclosure_threshold"] is True


# ---------------------------------------------------------------- D2: dev word-timing checks
def test_pipeline_check_ratio_and_overrun():
    good = {"segments": [{"start": 1.0, "end": 5.0}], "words": [{"start": 1.2, "end": 1.5}, {"start": 4.0, "end": 4.8}]}
    half = {"segments": [{"start": 1.0, "end": 5.0}], "words": [{"start": 1.1, "end": 1.4}, {"start": 2.5, "end": 3.0}]}
    r = dev_timing.pipeline_check({"hi/01": good, "en/01": good}, {"hi/01": "hi", "en/01": "en"})
    assert r["pass"] and r["median_ratio"] == {"indian": 0.95, "en": 0.95} and r["single_segment_clips"] == 2
    r = dev_timing.pipeline_check({"hi/01": half, "en/01": good}, {"hi/01": "hi", "en/01": "en"})
    assert not r["pass"] and r["median_ratio"]["indian"] == 0.5
    over = {"segments": [{"start": 1.0, "end": 5.0}], "words": [{"start": 4.5, "end": 5.2}]}
    r = dev_timing.pipeline_check({"hi/01": over, "en/01": good}, {"hi/01": "hi", "en/01": "en"})
    assert not r["pass"] and r["overruns"]
    multi = {"segments": [{"start": 0, "end": 1}, {"start": 2, "end": 3}], "words": [{"start": 0.1, "end": 0.9}]}
    r = dev_timing.pipeline_check({"hi/01": good, "hi/02": multi, "en/01": good},
                                  {"hi/01": "hi", "hi/02": "hi", "en/01": "en"})
    assert r["multi_segment_clips"] == 1 and r["n"]["indian"] == 1


def _w(text, start, end=None):
    return (text, start, start + 3 if end is None else end)


T3_A = [_w("आज", 3, 6), _w("मौसम", 9), _w("बहुत", 18), _w("अच्छा", 26), _w("है", 35, 85)]
# the Addendum 2 table at a 2 s (25-frame) lead: first word 2 frames early, next two 1 frame, the rest exact
T3_B = [_w("आज", 26, 29), _w("मौसम", 33), _w("बहुत", 42), _w("अच्छा", 51), _w("है", 60, 110)]


def test_shift_stats_median_over_matched_words_and_first_word():
    st = dev_timing.shift_stats(T3_A, T3_B, 0.08)
    assert st["m"] == 5 and st["texts_identical"] and st["measurable"]
    assert float(st["F"]) == pytest.approx(1.84) and float(st["S"]) == pytest.approx(1.92)
    assert float(st["last_end_shift"]) == pytest.approx(2.00)
    assert dev_timing.clip_pass(st)


def test_shift_stats_matches_with_difflib_equal_blocks_only():
    b = [_w("उम", 2), _w("आज", 26), _w("मोसम", 33), _w("बहुत", 43), _w("अच्छा", 51), _w("है", 60)]
    st = dev_timing.shift_stats(T3_A, b, 0.08)
    assert st["m"] == 4 and not st["texts_identical"]  # "मौसम" vs "मोसम" is not an equal block; the extra word is not matched
    assert float(st["F"]) == pytest.approx(1.84) and float(st["S"]) == pytest.approx((2.00 + 2.00) / 2)


def test_fewer_than_three_matched_words_is_not_measurable():
    st = dev_timing.shift_stats([_w("क", 1), _w("ख", 5)], [_w("क", 26), _w("ख", 30)], 0.08)
    assert st["m"] == 2 and not st["measurable"] and not dev_timing.clip_pass(st)
    assert not dev_timing.clip_pass(None)


def test_bars_use_exact_fractions_at_the_edges():
    # median of 23 and 24 frames = 23.5 frames = 1.88 s: exactly 0.12 s off, which is inside (<=)
    st = dev_timing.shift_stats([_w("a", 0), _w("b", 10), _w("c", 20), _w("d", 30)],
                                [_w("a", 23), _w("b", 33), _w("c", 44), _w("d", 54)], 0.08)
    assert st["S"] == pytest.approx(1.88) and dev_timing.clip_pass(st)
    a = [_w("a", 10), _w("b", 20), _w("c", 30)]
    b = [_w("a", 10 + 19), _w("b", 45), _w("c", 55)]  # 19 frames = 1.52 s: |F - 2| = 0.48 < 0.50
    assert dev_timing.clip_pass(dev_timing.shift_stats(a, b, 0.08))
    b = [_w("a", 10 + 18), _w("b", 45), _w("c", 55)]  # 18 frames = 1.44 s: 0.56 off
    assert not dev_timing.clip_pass(dev_timing.shift_stats(a, b, 0.08))
    st = dev_timing.shift_stats([_w("a", 0), _w("b", 10), _w("c", 20)], [_w("a", 25), _w("b", 35), _w("c", 45)], 0.1)
    assert abs(st["F"] - 2) == pytest.approx(0.5) and not dev_timing.clip_pass(st)  # exactly 0.50 off: outside


def test_shift_check_over_sixty_clips():
    good = dev_timing.shift_stats(T3_A, T3_B, 0.08)
    clips = {f"hi/{i:02d}": good for i in range(60)}
    r = dev_timing.shift_check(clips)
    assert r["pass"] and r["median_abs_S_error_s"] == pytest.approx(0.08)
    assert r["report_only"]["F_minus_lead_worst_s"] == pytest.approx(-0.16)
    assert not dev_timing.shift_check(dict(clips, **{"hi/00": None}))["pass"]          # not measurable: fail closed
    assert not dev_timing.shift_check({k: v for k, v in list(clips.items())[:59]})["pass"]  # 59 of 60
    far = dev_timing.shift_stats(T3_A, [_w(t, s + 13, e + 13) for t, s, e in T3_A], 0.08)  # 1.04 s: the 2x bug
    r = dev_timing.shift_check(dict(clips, **{"hi/01": far}))
    assert not r["pass"] and r["S_outside"] == ["hi/01"] and r["F_outside"] == ["hi/01"]
    # every clip at S = 2.08: inside 0.12 and the median error is exactly 0.08 -> pass
    off = dev_timing.shift_stats(T3_A, [_w(t, s + 26, e + 26) for t, s, e in T3_A], 0.08)
    assert dev_timing.shift_check({f"x/{i}": off for i in range(60)})["pass"]
    # every clip at S = 2.10 (frame 0.1 s, 21 frames): inside 0.12 per clip, but the median error 0.10 > 0.08 fails
    off = dev_timing.shift_stats(T3_A, [_w(t, s + 21, e + 21) for t, s, e in T3_A], 0.1)
    r = dev_timing.shift_check({f"x/{i}": off for i in range(60)})
    assert not r["S_outside"] and not r["pass"]


# ---------------------------------------------------------------- F7 / F10: the dev non-speech set (v2, roles)
def test_nonspeech_items_need_v2_roles(tmp_path):
    p = tmp_path / "set.json"
    p.write_text(json.dumps({"files": {"prepared/a.wav": {"role": "selection"}, "prepared/b.wav": {"role": "report_only"}}}))
    its = whisper_guard_dev.nonspeech_items(tmp_path, p)
    assert [(i["id"], i["role"]) for i in its] == [("prepared/a.wav", "selection"), ("prepared/b.wav", "report_only")]
    p.write_text(json.dumps({"files": {"prepared/a.wav": {"sha256": "x"}}}))  # v1: no role
    with pytest.raises(SystemExit, match="role"):
        whisper_guard_dev.nonspeech_items(tmp_path, p)
    with pytest.raises(SystemExit, match="missing"):
        whisper_guard_dev.nonspeech_items(tmp_path, tmp_path / "none.json")


def test_dev_set_is_never_an_eval_manifest():
    from eval._io import MANIFEST_DIR

    for name in ("noise_set.json", "noise_sources.json"):
        doc = json.loads((MANIFEST_DIR / name).read_text())
        assert not any("prepared/nospeech_" in k for k in doc.get("files", {}))
    assert whisper_guard_dev.SET_FILE.name == "dev_nospeech.json"


# ---------------------------------------------------------------- F7: guard sweep (offline replay)
def _seg(text, nsp, probs):
    return {"text": " " + text, "avg_logprob": -0.3, "no_speech_prob": nsp,
            "words": [[f" {w}", 0.1 * i, 0.1 * i + 0.1, p] for i, (w, p) in enumerate(zip(text.split(), probs))]}


# (timestamps, word alignment) per recorded pass; C = the first decode's timestamps-off + alignment pass, which
# decode files from before Addendum 4 still hold and which selfcheck and sweep must ignore.
_PASS_CFG = {"A": (True, True), "B": (False, False), "C": (False, True)}


def _wrecs(wav, vad, items, runs=("A", "B", "C")):
    """items: (id, set, role, ref, {run: segments}); one record per pass x mode, as the decode pass writes them."""
    lid = [["en", 0.99, [["en", 0.99], ["hi", 0.01]]]]
    out = []
    for run in runs:
        ts, aligned = _PASS_CFG[run]
        for mode in ("pinned", "auto"):
            for iid, set_, role, ref, segs in items:
                sg = segs[run]
                if not aligned:
                    sg = [dict(x, words=[]) for x in sg]  # pass B: no word alignment, no word probabilities
                rec = {"key": f"{run}|{mode}|{iid}", "id": iid, "run": run, "mode": mode,
                       "timestamps": ts, "set": set_, "role": role, "path": str(wav),
                       "ref": ref, "engine": "whisper", "language": "en", "vad": vad,
                       "lid": lid if mode == "auto" else [], "chunks": [sg]}
                r = whisper_guard_dev.replay_result(rec, None, None)
                rec.update(hyp=r.text, words=r.words)
                out.append(rec)
    return out


def _world(tmp_path, secs=4.0):
    x = speechlike(secs)
    wav = tmp_path / "a.wav"
    write_wav(wav, x)
    return wav, [[0.98] * math.ceil(len(x) / 512)]


def test_sweep_replays_all_four_combinations_and_applies_the_rule(tmp_path):
    wav, vad = _world(tmp_path)
    you = [_seg("You", 0.85, [0.07])]
    speech = [_seg("hello there friend", 0.02, [0.9, 0.8, 0.15])]
    recs = _wrecs(wav, vad, [("noise", "nonspeech", "selection", "", {"A": you, "B": you, "C": you}),
                             ("speech", "speech", "speech", "hello there friend",
                              {"A": speech, "B": speech, "C": speech})])
    s = whisper_guard_dev.sweep(recs)
    by = {(r["no_speech_max"], r["min_word_prob"]): r for r in s["rows"]}
    assert set(by[(None, None)]["combos"]) == {"pinned/ts_on", "auto/ts_on", "pinned/ts_off", "auto/ts_off"}
    assert by[(None, None)]["selection_whisper_words"] == 4 and by[(0.9, None)]["selection_whisper_words"] == 4
    assert by[(0.8, None)]["selection_whisper_words"] == 0
    # timestamps off replays pass B, timestamps on pass A; pass C is never used (Addendum 4)
    assert by[(0.8, None)]["combos"]["pinned/ts_off"]["source_pass"] == "B"
    assert by[(0.8, None)]["combos"]["pinned/ts_on"]["source_pass"] == "A"
    assert s["decodes"] == {"A": 4, "B": 4} and s["pass_c_records_not_used"] == 4
    # the grid is no_speech_max only: 6 rows, min_word_prob always off
    assert sorted(by, key=lambda k: whisper_guard_dev._strength(*k)) == [
        (None, None), (0.9, None), (0.8, None), (0.7, None), (0.6, None), (0.5, None)]
    # equal (zero) increases are exact ties: the less aggressive setting wins
    assert (s["chosen"]["no_speech_max"], s["chosen"]["min_word_prob"]) == (0.8, None) and s["accepted"]
    assert s["result"] == {"WHISPER_NO_SPEECH_MAX": 0.8, "WHISPER_MIN_WORD_PROB": None}
    assert "ACCEPTED" in whisper_guard_dev.render(s)
    json.dumps(whisper_guard_dev._jsonable(s))


def test_a_setting_must_reach_zero_in_every_combination(tmp_path):
    """Pass B (timestamps off) has its own no_speech_prob: here only the timestamps-on decode is caught by 0.8."""
    wav, vad = _world(tmp_path)
    on, off = [_seg("You", 0.85, [0.07])], [_seg("You", 0.55, [0.07])]
    recs = _wrecs(wav, vad, [("noise", "nonspeech", "selection", "", {"A": on, "B": off, "C": off}),
                             ("speech", "speech", "speech", "hello there",
                              {r: [_seg("hello there", 0.02, [0.9, 0.8])] for r in "ABC"})])
    s = whisper_guard_dev.sweep(recs)
    by = {(r["no_speech_max"], r["min_word_prob"]): r for r in s["rows"]}
    c = by[(0.8, None)]["combos"]
    assert c["pinned/ts_on"]["selection_whisper_words"] == 0 and c["pinned/ts_off"]["selection_whisper_words"] == 1
    # (0.8, off) .. (0.6, off) do not qualify; 0.5 catches 0.55 too
    assert (s["chosen"]["no_speech_max"], s["chosen"]["min_word_prob"]) == (0.5, None) and s["accepted"]


def test_increase_is_the_largest_of_four_exact_fractions(tmp_path):
    from fractions import Fraction

    wav, vad = _world(tmp_path)
    noise = [_seg("You", 0.95, [0.97])]  # confident word: only no_speech_max can catch it
    sp_on = [_seg("hello there friend", 0.02, [0.9, 0.8, 0.6])]
    sp_off = [_seg("hello", 0.02, [0.9]), _seg("there friend", 0.75, [0.8, 0.6])]  # 0.7 drops a real segment, ts off
    recs = _wrecs(wav, vad, [("noise", "nonspeech", "selection", "", {"A": noise, "B": noise, "C": noise}),
                             ("speech", "speech", "speech", "hello there friend", {"A": sp_on, "B": sp_off, "C": sp_off})])
    s = whisper_guard_dev.sweep(recs)
    by = {(r["no_speech_max"], r["min_word_prob"]): r for r in s["rows"]}
    r = by[(0.7, None)]
    assert r["combos"]["pinned/ts_on"]["increase"] == 0
    assert r["combos"]["pinned/ts_off"]["increase"] == Fraction(200, 3)  # 2 of 3 words deleted: +66 2/3 points
    assert r["max_increase"] == Fraction(200, 3)
    # 0.9 removes the noise word everywhere and keeps the speech: chosen and accepted
    assert (s["chosen"]["no_speech_max"], s["chosen"]["min_word_prob"]) == (0.9, None) and s["accepted"]


def test_sweep_fails_closed_when_nothing_reaches_zero(tmp_path):
    wav, vad = _world(tmp_path)
    okay = [_seg("Okay", 0.1, [0.95])]
    busy = [_seg("Hello", 0.9, [0.05])]
    recs = _wrecs(wav, vad, [("noise", "nonspeech", "selection", "", {"A": okay, "B": okay, "C": okay}),
                             ("busy", "nonspeech", "report_only", "", {"A": busy, "B": busy, "C": busy})])
    s = whisper_guard_dev.sweep(recs)
    assert s["chosen"] is None and not s["accepted"]
    assert s["result"] == {"WHISPER_NO_SPEECH_MAX": None, "WHISPER_MIN_WORD_PROB": None}
    by = {(r["no_speech_max"], r["min_word_prob"]): r for r in s["rows"]}
    assert by[(None, None)]["combos"]["pinned/ts_on"]["report_only_whisper_words"] == 1
    assert by[(0.5, None)]["combos"]["pinned/ts_on"]["report_only_whisper_words"] == 0  # reported, never decides


def test_replay_fidelity_is_checked(tmp_path):
    wav, vad = _world(tmp_path, 2.0)
    recs = _wrecs(wav, vad, [("noise", "nonspeech", "selection", "", {r: [_seg("Okay", 0.1, [0.95])] for r in "ABC"})])
    recs[0]["hyp"] = "something else"
    with pytest.raises(SystemExit, match="does not reproduce"):
        whisper_guard_dev.sweep(recs)


def test_selfcheck_compares_live_and_replay_byte_for_byte(tmp_path):
    wav, vad = _world(tmp_path)
    items = [(f"n{i}", "nonspeech", "selection", "", {r: [_seg("You", 0.85, [0.07])] for r in "ABC"}) for i in range(7)]
    items += [(f"s{i}", "speech", "speech", "hello there", {r: [_seg("hello there", 0.02, [0.9, 0.8])] for r in "ABC"})
              for i in range(7)]
    recs = _wrecs(wav, vad, items)  # passes A, B and C, as in the first decode file
    chosen = whisper_guard_dev.selfcheck_items(recs)
    assert len(chosen) == 10 and sum(c.startswith("n") for c in chosen) == 5
    S2 = whisper_guard_dev.S2_SETTINGS
    assert S2 == ((0.5, None), (0.7, None)) and whisper_guard_dev.S2_CHECKS == 80

    def honest(rec, nsm, mwp):  # what a live guarded transcriber gives when the replay is faithful
        r = whisper_guard_dev.replay_result(rec, nsm, mwp)
        return r.text, r.words, whisper_guard_dev._dropped(r)
    res = whisper_guard_dev.selfcheck(recs, honest, S2)
    assert res["pass"] and res["checked"] == 2 * 4 * 10 == len(res["comparisons"])
    assert res["settings"] == [[0.5, None], [0.7, None]]
    assert not any(c["key"].startswith("C|") for c in res["comparisons"])  # pass C is never used
    # per comparison, how many segments the guard dropped (report only): the noise segment (0.85) at both settings
    drops = {(c["key"], tuple(c["setting"])): (c["live_dropped"], c["replay_dropped"]) for c in res["comparisons"]}
    assert drops[("B|pinned|n0", (0.5, None))] == (1, 1) and drops[("A|auto|n0", (0.7, None))] == (1, 1)
    assert drops[("B|pinned|s0", (0.5, None))] == (0, 0)

    def drifted(rec, nsm, mwp):
        t, w, d = honest(rec, nsm, mwp)
        return (t + " x" if rec["id"] == "s0" and rec["timestamps"] is False else t), w, d
    res = whisper_guard_dev.selfcheck(recs, drifted, S2)
    assert not res["pass"] and res["mismatches"] and all(m["key"].startswith("B|") for m in res["mismatches"])
    # settings outside the restricted grid are refused (min_word_prob is fixed off)
    for bad in (((None, 0.20),), ((0.7, 0.10),), ((0.55, None),), ((0.5, None), (0.5, None)), ()):
        with pytest.raises(SystemExit):
            whisper_guard_dev.selfcheck(recs, honest, bad)


def test_record_wrapper_keeps_the_guard_off_and_never_asks_for_word_alignment():
    calls = []

    class Inner:
        last_segments = []

        def transcribe_chunk(self, audio, language="en", timestamps=False, no_speech_max=None, min_word_prob=None):
            calls.append((timestamps, no_speech_max, min_word_prob))
            return "", [], 0.0, 0.0
    for ts in (True, False):
        whisper_guard_dev.RecWhisper(Inner(), []).transcribe_chunk(np.zeros(10), "en", ts,
                                                                    no_speech_max=0.5, min_word_prob=0.3)
    assert calls == [(True, None, None), (False, None, None)]  # guard always off; no pass C call
    assert set(whisper_guard_dev.PASSES) == {"A", "B"}  # the decode records passes A and B only
    with pytest.raises(ValueError):
        whisper_guard_dev.source_pass(False, 0.10)


def test_restricted_grid_never_considers_a_min_word_prob_setting(tmp_path):
    """A noise word that only min_word_prob could remove: the old grid would have chosen (off, 0.10) at +0; the
    restricted grid (Addendum 4) must not consider it, and nothing qualifies, so no guard ships."""
    wav, vad = _world(tmp_path)
    noise = [_seg("You", 0.30, [0.05])]  # no_speech_prob below every no_speech_max value; one unsure word
    speech = [_seg("hello there", 0.02, [0.9, 0.8])]
    recs = _wrecs(wav, vad, [("noise", "nonspeech", "selection", "", {r: noise for r in "ABC"}),
                             ("speech", "speech", "speech", "hello there", {r: speech for r in "ABC"})])
    # a min_word_prob setting would have reached 0 words and kept the speech: it would have scored better
    for r in recs:
        if r["run"] in ("A", "C"):
            assert whisper_guard_dev.replay(r, None, 0.10) == ("" if r["id"] == "noise" else "hello there")
    assert whisper_guard_dev.MIN_WORD_PROB == (None,)
    s = whisper_guard_dev.sweep(recs)
    assert len(s["rows"]) == 6 and all(r["min_word_prob"] is None for r in s["rows"])
    assert all(v["source_pass"] in ("A", "B") for r in s["rows"] for v in r["combos"].values())
    assert s["chosen"] is None and not s["accepted"] and not s["no_guard_needed"]
    assert s["result"] == {"WHISPER_NO_SPEECH_MAX": None, "WHISPER_MIN_WORD_PROB": None}
    assert "Result: no guard." in whisper_guard_dev.render(s)


def _first_and_s2(sha, items, first_bad=("C|pinned|en_validation/21", "C|auto|en_validation/21")):
    first = {"checked": 120, "pass": not first_bad, "decodes_sha256": sha, "items": list(items),
             "mismatches": [{"key": k, "setting": [None, 0.2]} for k in first_bad]}
    s2 = {"settings": [[0.5, None], [0.7, None]], "checked": 80, "mismatches": [], "pass": True,
          "items": list(items), "decodes_sha256": sha, "comparisons": []}
    return first, s2


def test_sweep_preconditions_first_selfcheck_pass_c_only_and_s2_80_of_80():
    its, sha = [f"i{k}" for k in range(10)], "ab" * 32
    first, s2 = _first_and_s2(sha, its)
    whisper_guard_dev.sweep_preconditions(first, s2, sha)  # the state after the first self-check: allowed
    whisper_guard_dev.sweep_preconditions(dict(first, mismatches=[], **{"pass": True}), s2, sha)

    def refused(f, t, match):
        with pytest.raises(SystemExit, match=match):
            whisper_guard_dev.sweep_preconditions(f, t, sha)
    refused(None, s2, "first self-check")
    refused(dict(first, decodes_sha256="cd" * 32), s2, "first self-check")
    refused(dict(first, mismatches=first["mismatches"] + [{"key": "B|auto|en_validation/21"}]), s2, "outside pass C")
    refused(dict(first, mismatches=[{"key": "A|pinned|prepared/x.wav"}]), s2, "outside pass C")
    refused(first, None, "S2")
    refused(first, dict(s2, decodes_sha256="cd" * 32), "S2")
    refused(first, dict(s2, settings=[[0.9, None]]), "exactly")
    refused(first, dict(s2, settings=[[0.5, None], [0.7, 0.1]]), "exactly")
    refused(first, dict(s2, checked=79), "80/80")
    refused(first, dict(s2, checked=120), "80/80")
    refused(first, dict(s2, mismatches=[{"key": "A|auto|x"}], **{"pass": False}), "80/80")
    refused(first, dict(s2, **{"pass": False}), "80/80")
    refused(first, dict(s2, items=its[:9] + ["other"]), "same items")


def _cli_world(tmp_path, monkeypatch, runs=("A", "B", "C")):
    """A tiny dev world for main(): 2 non-speech files and 2 speech rows (SPEECH_ROWS patched), every pass x mode."""
    p = tmp_path / "set.json"
    p.write_text(json.dumps({"files": {"prepared/n.wav": {"role": "selection"},
                                       "prepared/r.wav": {"role": "report_only"}}}))
    monkeypatch.setattr(whisper_guard_dev, "SET_FILE", p)
    monkeypatch.setattr(whisper_guard_dev, "SPEECH_ROWS", range(1, 3))
    d = tmp_path / "fleurs_val" / "en"
    d.mkdir(parents=True)
    (d / "meta.jsonl").write_text("".join(json.dumps({"row": k, "path": f"fleurs_val/en/{k}.wav", "text": "hello there"})
                                          + "\n" for k in (1, 2)))
    wav, vad = _world(tmp_path)
    you, speech = [_seg("You", 0.85, [0.07])], [_seg("hello there", 0.02, [0.9, 0.8])]
    its = [("prepared/n.wav", "nonspeech", "selection", "", {r: you for r in "ABC"}),
           ("prepared/r.wav", "nonspeech", "report_only", "", {r: you for r in "ABC"})]
    its += [(f"en_validation/{k:02d}", "speech", "speech", "hello there", {r: speech for r in "ABC"}) for k in (1, 2)]
    recs = _wrecs(wav, vad, its, runs)
    dec = tmp_path / "guard_dev.jsonl"
    dec.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs))
    first, s2 = _first_and_s2(whisper_guard_dev._sha(dec), [i[0] for i in its])
    (tmp_path / "first.json").write_text(json.dumps(first))
    (tmp_path / "s2.json").write_text(json.dumps(s2))
    return dec


@pytest.mark.parametrize("runs", [("A", "B", "C"), ("A", "B")])
def test_cli_sweep_reads_a_decode_file_with_or_without_pass_c(tmp_path, monkeypatch, runs):
    dec = _cli_world(tmp_path, monkeypatch, runs)
    args = ["sweep", "--data-dir", str(tmp_path), "--decodes", str(dec), "--selfcheck", str(tmp_path / "first.json"),
            "--selfcheck-s2", str(tmp_path / "s2.json"), "--md", str(tmp_path / "o.md"), "--json", str(tmp_path / "o.json")]
    assert whisper_guard_dev.main(args) == 0
    out = json.loads((tmp_path / "o.json").read_text())
    assert out["decodes"] == {"A": 8, "B": 8} and out["pass_c_records_not_used"] == (8 if "C" in runs else 0)
    assert out["result"] == {"WHISPER_NO_SPEECH_MAX": 0.8, "WHISPER_MIN_WORD_PROB": None}
    # without the S2 file the sweep refuses
    with pytest.raises(SystemExit, match="S2"):
        whisper_guard_dev.main(args[:7] + args[9:])


def test_cli_refuses_a_partial_pass_c_and_selfcheck_needs_grid_settings(tmp_path, monkeypatch):
    dec = _cli_world(tmp_path, monkeypatch)
    lines = dec.read_text().splitlines(keepends=True)
    part = tmp_path / "part.jsonl"
    part.write_text("".join(l for l in lines if not l.startswith('{"key": "C|auto|')))
    base = ["--data-dir", str(tmp_path), "--out", str(tmp_path / "sc.json")]
    with pytest.raises(SystemExit, match="passes A and B"):
        whisper_guard_dev.main(["selfcheck", "--decodes", str(part), "--settings", "0.5,off"] + base)
    with pytest.raises(SystemExit) as e:  # --settings is required
        whisper_guard_dev.main(["selfcheck", "--decodes", str(dec)] + base)
    assert e.value.code == 2
    for bad in ("off,0.20", "0.7,0.10", "0.55,off"):
        with pytest.raises(SystemExit, match="outside the grid"):
            whisper_guard_dev.main(["selfcheck", "--decodes", str(dec), "--settings", bad] + base)
    with pytest.raises(SystemExit):
        whisper_guard_dev.main(["selfcheck", "--decodes", str(dec), "--settings", "0.5"] + base)
    assert whisper_guard_dev.parse_setting("0.5,off") == (0.5, None)
    assert whisper_guard_dev.parse_setting("off,off") == (None, None)


def _indic_rec(key, set_, role, mode, wav, vad, words, ref="", lang="hi", hyp=None):
    calls = [{"call": "logits", "frames": 25},
             {"call": "decode", "text": " ".join(w for w, _ in words), "conf": 0.5,
              "words": [[w, i, i + 1, c] for i, (w, c) in enumerate(words)]}]
    return {"key": key, "set": set_, "role": role, "mode": mode, "path": str(wav), "ref": ref, "lang": lang,
            "language_arg": "hi" if mode == "pinned" else "auto", "script": "native", "engine": "indicconformer",
            "language": "hi", "hyp": hyp if hyp is not None else " ".join(w for w, _ in words), "vad": vad, "lid": [],
            "indic": calls, "frame_s": 0.08, "english_ready": False, "lid_ready": False}


def test_indic_sweep_replays_and_applies_the_addendum_rule(tmp_path):
    x = speechlike(2.0)
    wav = tmp_path / "a.wav"
    write_wav(wav, x)
    vad = [[0.98] * math.ceil(len(x) / 512)]
    recs = [_indic_rec("pinned|n1", "nonspeech", "selection", "pinned", wav, vad, [("उत्तेज्य", 0.35), ("प्रकाश", 0.45)]),
            _indic_rec("pinned|r1", "nonspeech", "report_only", "pinned", wav, vad, [("हम्म", 0.75)])]
    for i, (lang, conf) in enumerate((("hi", 0.9), ("kn", 0.95), ("ta", 0.55))):
        recs.append(_indic_rec(f"pinned|s{i}", "speech", "speech", "pinned", wav, vad, [("नमस्ते", conf), ("दुनिया", 0.9)],
                               ref="नमस्ते दुनिया", lang=lang))
    s = indic_guard_dev.sweep(recs)
    by = {r["min_word_conf"]: r for r in s["rows"]}
    assert by[None]["selection_indic_words"] == 2 and by[0.40]["selection_indic_words"] == 2  # 0.45 >= 0.40 keeps the call
    assert by[0.50]["selection_indic_words"] == 0 and by[0.50]["report_only_indic_words"] == 1
    assert by[0.80]["report_only_indic_words"] == 0
    # every qualifying value keeps the speech (one word >= 0.9 per clip): ties go to the lower threshold
    assert s["chosen"]["min_word_conf"] == 0.50 and s["accepted"] and s["result"] == {"INDIC_MIN_WORD_CONF": 0.50}
    assert "ACCEPTED" in indic_guard_dev.render(s)
    assert "dev_nospeech.json v3" in indic_guard_dev.render(s) and " v2" not in indic_guard_dev.render(s)


def test_indic_sweep_refuses_a_value_that_deletes_speech(tmp_path):
    x = speechlike(2.0)
    wav = tmp_path / "a.wav"
    write_wav(wav, x)
    vad = [[0.98] * math.ceil(len(x) / 512)]
    recs = [_indic_rec("pinned|n1", "nonspeech", "selection", "pinned", wav, vad, [("उत्तेज्य", 0.65)]),
            _indic_rec("pinned|s0", "speech", "speech", "pinned", wav, vad, [("नमस्ते", 0.6), ("दुनिया", 0.62)],
                       ref="नमस्ते दुनिया", lang="hi")]
    s = indic_guard_dev.sweep(recs)
    assert s["chosen"]["min_word_conf"] == 0.70 and not s["accepted"]
    assert s["chosen"]["speech_clips_losing_all_words"] == ["pinned|s0"]
    assert s["result"] == {"INDIC_MIN_WORD_CONF": None}
    # and when the guard off already writes nothing on the selection set, no guard ships
    s2 = indic_guard_dev.sweep([recs[1]])
    assert s2["no_guard_needed"] and s2["result"] == {"INDIC_MIN_WORD_CONF": None}


def test_guard_strength_order():
    assert whisper_guard_dev._strength(None, None) == 0
    assert whisper_guard_dev._strength(0.9, None) == 1 and whisper_guard_dev._strength(0.5, None) == 5
    assert whisper_guard_dev.MIN_WORD_PROB == (None,)  # fixed off (RC-1 ruling Addendum 4)


# ---------------------------------------------------------------- xbench rounding
@pytest.mark.parametrize("a,b,X,N", [(0.0912, 0.0901, 0.092, 6), (0.1, 0.05, 0.1, 6), (0.004, 0.001, 0.004, 1)])
def test_xbench_rounding(a, b, X, N):
    assert xbench.round_x(a, b) == (X, N)


# ---------------------------------------------------------------- F4: one guarded process per test file
def test_guard_reports_peak_tree_memory(capsys):
    from eval import guard

    code = "import time\nb = bytearray(80 * 1024 * 1024)\nfor i in range(0, len(b), 4096): b[i] = 1\ntime.sleep(0.6)"
    assert guard.run([sys.executable, "-c", code], mem_bytes=6 * 10 ** 9, minutes=1, poll=0.05) == 0
    peak = int(capsys.readouterr().err.split("peak_tree_rss_kb=")[1].split()[0])
    assert peak > 60 * 1024


def test_model_test_runner_runs_each_file_alone_and_never_deselects(tmp_path):
    import subprocess

    root = Path(__file__).resolve().parents[1]
    good, bad = tmp_path / "test_good.py", tmp_path / "test_bad.py"
    good.write_text("def test_a():\n    assert True\n\ndef test_b():\n    assert True\n")
    bad.write_text("def test_c():\n    assert False\n")
    p = subprocess.run([sys.executable, str(root / "tools" / "run_model_tests.py"), "--log-dir", str(tmp_path / "logs"),
                        "--no-clean", str(good), str(bad)], capture_output=True, text=True, cwd=root, timeout=300)
    assert p.returncode == 1, p.stdout + p.stderr
    assert "deselections: none" in p.stdout
    rep = json.loads((tmp_path / "logs" / "report.json").read_text())
    assert [(r["file"], r["rc"]) for r in rep] == [("test_good.py", 0), ("test_bad.py", 1)]
    assert "2 passed" in rep[0]["summary"] and rep[0]["peak_tree_rss_kb"] and not rep[0]["deselected"]
    src = (root / "tools" / "run_model_tests.py").read_text()
    assert '"-k"' not in src and '"--deselect"' not in src


def test_committed_dev_set_is_v2_and_loads_with_roles(tmp_path):
    from eval._io import MANIFEST_DIR

    f = MANIFEST_DIR / "dev_nospeech.json"
    if not f.exists():
        pytest.skip("eval/data/dev_nospeech.json (v2) is not committed yet")
    its = whisper_guard_dev.nonspeech_items(tmp_path, f)
    roles = [i["role"] for i in its]
    assert len(its) == 107 and roles.count("selection") == 80 and roles.count("report_only") == 27
    doc = json.loads(f.read_text())
    assert sorted(i["id"] for i in its if i["role"] == "selection") == sorted(doc["selection_files"])
    assert all(i["path"] == str(tmp_path / i["id"]) and i["id"].startswith("prepared/") for i in its)


def test_selection_list_must_match_the_roles(tmp_path):
    p = tmp_path / "set.json"
    p.write_text(json.dumps({"files": {"a.wav": {"role": "selection"}, "b.wav": {"role": "report_only"}},
                             "selection_files": ["a.wav", "b.wav"]}))
    with pytest.raises(SystemExit, match="selection_files"):
        whisper_guard_dev.nonspeech_items(tmp_path, p)


def test_decode_covers_report_only_files_but_only_selection_words_decide(tmp_path, monkeypatch):
    """Both guards decode every entry (report-only too) in the same pass; the choice counts the selection role only."""
    p = tmp_path / "set.json"
    p.write_text(json.dumps({"files": {"s.wav": {"role": "selection"}, "r.wav": {"role": "report_only"}}}))
    monkeypatch.setattr(whisper_guard_dev, "SET_FILE", p)
    for lang, n in (("en", 50), ("hi", 10), ("kn", 10), ("ta", 10), ("te", 10), ("bn", 10), ("mr", 10)):
        d = tmp_path / "fleurs_val" / lang
        d.mkdir(parents=True)
        (d / "meta.jsonl").write_text("".join(json.dumps({"row": k, "path": f"fleurs_val/{lang}/{k}.wav", "text": "x"})
                                              + "\n" for k in range(1, n + 1)))
    w = whisper_guard_dev.items(tmp_path)
    assert {i["id"] for i in w if i["set"] == "nonspeech"} == {"s.wav", "r.wav"}
    ig = indic_guard_dev.items(tmp_path)
    assert {(i["id"], i["mode"]) for i in ig if i["set"] == "nonspeech"} == {
        ("s.wav", "pinned"), ("s.wav", "auto"), ("r.wav", "pinned"), ("r.wav", "auto")}
    assert sum(i["set"] == "speech" for i in ig) == 60
    # the indic sweep's choice ignores report-only words: here only the report-only file writes words
    x = speechlike(2.0)
    wav = tmp_path / "a.wav"
    write_wav(wav, x)
    vad = [[0.98] * math.ceil(len(x) / 512)]
    recs = [_indic_rec("pinned|r", "nonspeech", "report_only", "pinned", wav, vad, [("हम्म", 0.3)]),
            _indic_rec("pinned|s", "nonspeech", "selection", "pinned", wav, vad, [], hyp="")]
    s = indic_guard_dev.sweep(recs)
    assert s["no_guard_needed"] and s["rows"][0]["report_only_indic_words"] == 1


# ---------------------------------------------------------------- F11: segment avg_logprob guard (RC-2 ruling 3.2)
def _lseg(text, logp):
    return {"text": " " + text, "avg_logprob": logp, "no_speech_prob": 0.0,
            "words": [[f" {w}", 0.1 * i, 0.1 * i + 0.1, 0.9] for i, w in enumerate(text.split())]}


def _f11_world(tmp_path, noise_logp=-0.9, speech_logp=-0.2, noisy_logp=-0.3, noisy_text="hello there"):
    wav, vad = _world(tmp_path)
    noise = [_lseg("You", noise_logp)]
    speech = [_lseg("hello there", speech_logp)]
    clean = _wrecs(wav, vad, [("n1", "nonspeech", "selection", "", {r: noise for r in "AB"}),
                              ("r1", "nonspeech", "report_only", "", {r: [_lseg("Okay", -1.4)] for r in "AB"}),
                              ("en_validation/01", "speech", "speech", "hello there", {r: speech for r in "AB"})],
                   runs=("A", "B"))
    noisy = _wrecs(wav, vad, [("noisy/en_validation/01", "noisy", "noisy", "hello there",
                               {r: [_lseg(noisy_text, noisy_logp)] for r in "AB"})], runs=("A", "B"))
    return clean, noisy


def test_f11_grid_and_s3_are_the_registered_ones():
    assert whisper_guard_dev.MIN_AVG_LOGPROB == (-1.5, -1.2, -1.0, -0.8, -0.6, -0.4, None)
    assert whisper_guard_dev.S3_SETTINGS == (-1.0, -0.6) and whisper_guard_dev.S3_CHECKS == 80
    assert whisper_guard_dev.F11_SNR_DB == 10.0 and whisper_guard_dev.F11_ENVS == ("DKITCHEN", "DLIVING")
    assert "0.041" in whisper_guard_dev.F11_DISCLOSURE and "0.672/0.835" in whisper_guard_dev.F11_DISCLOSURE


@pytest.mark.parametrize("tied,pick", [
    ([-1.0], -1.0),
    ([-1.2, -1.0, -0.8], -1.0),            # odd run of neighbours: the middle one
    ([-1.0, -0.8], -1.0),                  # even: the less aggressive of the middle two
    ([-1.5, -1.2, -1.0, -0.8], -1.2),
    ([-0.4, -0.6, -0.8, -1.0, -1.2, -1.5], -1.0),
    ([-1.5, -0.8, -0.6], -1.5),            # not neighbours: the least aggressive run
    ([-1.2, -0.6, -0.4], -1.2),
])
def test_f11_margin_rule(tied, pick):
    assert whisper_guard_dev.f11_pick(tied) == pick


def test_f11_sweep_picks_the_middle_of_tied_neighbours_and_accepts(tmp_path):
    clean, noisy = _f11_world(tmp_path)  # noise -0.9: dropped from -0.8 up; speech -0.2 and noisy -0.3 always kept
    s = whisper_guard_dev.f11_sweep(clean, noisy)
    by = {r["min_avg_logprob"]: r for r in s["rows"]}
    assert list(by) == [None, -1.5, -1.2, -1.0, -0.8, -0.6, -0.4]
    assert set(by[None]["combos"]) == {"pinned/ts_on", "auto/ts_on", "pinned/ts_off", "auto/ts_off"}
    assert by[None]["selection_whisper_words"] == 4 and by[-1.0]["selection_whisper_words"] == 4
    assert by[-0.8]["selection_whisper_words"] == 0
    assert by[-1.0]["combos"]["pinned/ts_off"]["source_pass"] == "B" and by[-1.0]["combos"]["auto/ts_on"]["source_pass"] == "A"
    # the report-only file (-1.4) is reported, never decides
    assert by[None]["combos"]["pinned/ts_on"]["report_only_whisper_words"] == 1
    assert by[-1.2]["combos"]["pinned/ts_on"]["report_only_whisper_words"] == 0
    assert s["tied"] == [-0.8, -0.6, -0.4] and s["chosen"]["min_avg_logprob"] == -0.6 and s["accepted"]
    assert s["result"] == {"WHISPER_MIN_AVG_LOGPROB": -0.6}
    assert s["decodes"] == {"clean": {"A": 6, "B": 6}, "noisy": {"A": 2, "B": 2}}
    md = whisper_guard_dev.f11_render(s)
    assert md.splitlines()[2] == whisper_guard_dev.F11_DISCLOSURE and "ACCEPTED" in md
    json.dumps(whisper_guard_dev._jsonable(s))


def test_f11_fails_closed_when_the_chosen_value_empties_a_noisy_clip(tmp_path):
    clean, noisy = _f11_world(tmp_path, noisy_logp=-0.7)  # -0.6 (the middle) removes the only noisy segment
    s = whisper_guard_dev.f11_sweep(clean, noisy)
    assert s["chosen"]["min_avg_logprob"] == -0.6 and not s["accepted"]
    assert any(x.startswith("noisy|") for x in s["chosen"]["clips_losing_all_words"])
    assert s["result"] == {"WHISPER_MIN_AVG_LOGPROB": None}  # no fallback to another value
    assert "NOT ACCEPTED" in whisper_guard_dev.f11_render(s)


def test_f11_noisy_increase_above_one_point_is_not_accepted(tmp_path):
    from fractions import Fraction

    clean, noisy = _f11_world(tmp_path)
    # a noisy clip with a sure segment and an unsure real segment: removing it costs 2 of 3 words (+66 2/3 points)
    for r in noisy:
        r["chunks"] = [[_lseg("hello", -0.3), _lseg("there friend", -0.7)]]
        r["ref"] = "hello there friend"
        rr = whisper_guard_dev.replay_result(r, None, None)
        r.update(hyp=rr.text, words=rr.words)
    s = whisper_guard_dev.f11_sweep(clean, noisy)
    assert s["chosen"]["min_avg_logprob"] == -0.6
    assert s["chosen"]["combos"]["pinned/ts_on"]["noisy_increase"] == Fraction(200, 3) and not s["accepted"]
    assert not s["chosen"]["clips_losing_all_words"]  # refused on the noisy increase alone


def test_f11_clean_increase_decides_and_is_capped(tmp_path):
    clean, noisy = _f11_world(tmp_path, speech_logp=-0.5)  # -0.4 would delete the clean speech
    for r in clean:
        if r["id"] == "en_validation/01":
            r["chunks"] = [[_lseg("hello", -0.2), _lseg("there", -0.5)]]
            rr = whisper_guard_dev.replay_result(r, None, None)
            r.update(hyp=rr.text, words=rr.words)
    s = whisper_guard_dev.f11_sweep(clean, noisy)
    by = {r["min_avg_logprob"]: r for r in s["rows"]}
    assert by[-0.4]["max_clean_increase"] == 50  # "there" deleted: 1 of 2 words
    assert s["tied"] == [-0.8, -0.6] and s["chosen"]["min_avg_logprob"] == -0.8 and s["accepted"]


def test_f11_no_guard_when_off_gives_zero_or_nothing_qualifies(tmp_path):
    clean, noisy = _f11_world(tmp_path)
    quiet = [r for r in clean if r["id"] != "n1"]
    s = whisper_guard_dev.f11_sweep(quiet, noisy)
    assert s["no_guard_needed"] and s["chosen"] is None and s["result"] == {"WHISPER_MIN_AVG_LOGPROB": None}
    clean, noisy = _f11_world(tmp_path, noise_logp=-0.1)  # a sure noise word: no grid value reaches 0
    s = whisper_guard_dev.f11_sweep(clean, noisy)
    assert not s["no_guard_needed"] and s["chosen"] is None and s["result"] == {"WHISPER_MIN_AVG_LOGPROB": None}
    assert "Result: no guard." in whisper_guard_dev.f11_render(s)


@pytest.mark.parametrize("bad", [None, "x", float("nan"), True])
def test_f11_refuses_segments_without_a_numeric_avg_logprob(tmp_path, bad):
    clean, noisy = _f11_world(tmp_path)
    noisy[0]["chunks"][0][0]["avg_logprob"] = bad
    with pytest.raises(SystemExit, match="avg_logprob"):
        whisper_guard_dev.f11_sweep(clean, noisy)
    assert whisper_guard_dev.f11_check_avg_logprob(clean) == 12  # 3 items x 2 modes x 2 passes


def test_f11_selfcheck_s3_compares_live_and_replay(tmp_path):
    wav, vad = _world(tmp_path)
    its = [(f"n{i}", "nonspeech", "selection", "", {r: [_lseg("You", -0.9)] for r in "ABC"}) for i in range(7)]
    its += [(f"s{i}", "speech", "speech", "hello there", {r: [_lseg("hello there", -0.2)] for r in "ABC"})
            for i in range(7)]
    recs = _wrecs(wav, vad, its)

    def honest(rec, malp):
        r = whisper_guard_dev.replay_result(rec, None, None, malp)
        return r.text, r.words, whisper_guard_dev._dropped(r)
    res = whisper_guard_dev.f11_selfcheck(recs, honest)
    assert res["pass"] and res["checked"] == 80 == len(res["comparisons"])
    assert res["settings"] == [[-1.0], [-0.6]]
    assert not any(c["key"].startswith("C|") for c in res["comparisons"])
    drops = {(c["key"], tuple(c["setting"])): c["live_dropped"] for c in res["comparisons"]}
    assert drops[("B|auto|n0", (-1.0,))] == 0 and drops[("B|auto|n0", (-0.6,))] == 1
    whisper_guard_dev.f11_preconditions(dict(res, decodes_sha256="ab" * 32), "ab" * 32,
                                        whisper_guard_dev.selfcheck_items(recs))

    def drifted(rec, malp):
        t, w, d = honest(rec, malp)
        return (t + " x" if rec["id"] == "s1" else t), w, d
    bad = whisper_guard_dev.f11_selfcheck(recs, drifted)
    assert not bad["pass"] and bad["mismatches"]
    for settings in ((-0.7,), (-1.0, -1.0), (), (None,)):
        with pytest.raises(SystemExit):
            whisper_guard_dev.f11_selfcheck(recs, honest, settings)


def test_f11_preconditions_refuse_anything_but_s3_80_of_80():
    its, sha = [f"i{k}" for k in range(10)], "ab" * 32
    s3 = {"settings": [[-1.0], [-0.6]], "checked": 80, "mismatches": [], "pass": True, "items": its,
          "decodes_sha256": sha}
    whisper_guard_dev.f11_preconditions(s3, sha, its)
    for bad, match in ((None, "S3"), (dict(s3, decodes_sha256="cd" * 32), "S3"), (dict(s3, settings=[[-1.0]]), "exactly"),
                       (dict(s3, checked=79), "80/80"), (dict(s3, **{"pass": False}), "80/80"),
                       (dict(s3, mismatches=[{"key": "A|auto|x"}]), "80/80"), (dict(s3, items=its[:9]), "10 items")):
        with pytest.raises(SystemExit, match=match):
            whisper_guard_dev.f11_preconditions(bad, sha, its)


def test_f11_record_wrapper_never_passes_the_new_guard():
    calls = []

    class Inner:
        last_segments = []

        def transcribe_chunk(self, audio, language="en", timestamps=False, **kw):
            calls.append(kw)
            return "", [], 0.0, 0.0
    whisper_guard_dev.RecWhisper(Inner(), []).transcribe_chunk(np.zeros(10), "en", False, min_avg_logprob=-0.4)
    assert calls == [{"min_word_prob": None}]  # recorded guard off


def _f11_mix_world(tmp_path, monkeypatch, rows=(1, 2)):
    """Dev world for f11-mix: 2 speech rows and 4 DEMAND windows (2 DKITCHEN, 2 DLIVING), 3 s each."""
    rng = np.random.default_rng(0)
    files = {}
    (tmp_path / "prepared").mkdir()
    for env in ("DLIVING", "DKITCHEN"):
        for w in (1, 0):
            rel = f"prepared/nospeech_demand_{env}_w{w}.wav"
            sha = write_wav(tmp_path / rel, (0.05 * rng.standard_normal(48000)).astype(np.float32))
            files[rel] = {"role": "selection", "source": "demand", "env": env, "window": w, "sha256": sha}
    files["prepared/nospeech_fsd_x.wav"] = {"role": "selection", "source": "fsd50k", "sha256": "0"}
    p = tmp_path / "set.json"
    p.write_text(json.dumps({"files": files}))
    monkeypatch.setattr(whisper_guard_dev, "SET_FILE", p)
    monkeypatch.setattr(whisper_guard_dev, "SPEECH_ROWS", range(rows[0], rows[-1] + 1))
    d = tmp_path / "fleurs_val" / "en"
    d.mkdir(parents=True)
    meta = []
    for k in rows:
        sha = write_wav(d / f"{k}.wav", speechlike(2.0, seed=k))
        meta.append({"row": k, "path": f"fleurs_val/en/{k}.wav", "text": "hello there", "sha256": sha})
    (d / "meta.jsonl").write_text("".join(json.dumps(m) + "\n" for m in meta))
    return p


def test_f11_mix_follows_the_registered_rule_and_the_manifest_is_verified(tmp_path, monkeypatch):
    from eval._io import read_wav, stable_seed

    _f11_mix_world(tmp_path, monkeypatch)
    wins = whisper_guard_dev.f11_windows()
    assert [(e["env"], e["window"]) for _r, e in wins] == [("DKITCHEN", 0), ("DKITCHEN", 1), ("DLIVING", 0),
                                                           ("DLIVING", 1)]
    man = tmp_path / "out" / "f11_noisy_manifest.json"
    man.parent.mkdir()
    doc = whisper_guard_dev.f11_mix(tmp_path, man)
    for e in doc["files"]:
        want = wins[stable_seed("rc3", "f11_noisy", e["clip"]) % 4][0]
        assert e["noise"] == want and e["snr_db"] == 10.0 and abs(e["measured_snr_db"] - 10.0) < 0.05
        x, sr = read_wav(tmp_path / e["path"])
        assert sr == 16000 and len(x) == 32000  # the clip's own length
    its = whisper_guard_dev.f11_noisy_items(tmp_path, man)
    assert [i["id"] for i in its] == ["noisy/en_validation/01", "noisy/en_validation/02"]
    assert all(i["set"] == "noisy" and i["ref"] == "hello there" for i in its)
    # byte-identical rebuild
    shas = [e["sha256"] for e in doc["files"]]
    man2 = tmp_path / "out" / "again.json"
    assert [e["sha256"] for e in whisper_guard_dev.f11_mix(tmp_path, man2)["files"]] == shas
    # written once
    with pytest.raises(SystemExit, match="exists"):
        whisper_guard_dev.f11_mix(tmp_path, man)
    # a tampered file, a different window or a missing row is refused
    good = man.read_text()
    bad = json.loads(good)
    bad["files"][0]["noise"] = [r for r, _e in wins if r != bad["files"][0]["noise"]][0]
    man.write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match="rule"):
        whisper_guard_dev.f11_noisy_items(tmp_path, man)
    bad = json.loads(good)
    bad["files"] = bad["files"][:1]
    man.write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match="once each"):
        whisper_guard_dev.f11_noisy_items(tmp_path, man)
    man.write_text(good)
    (tmp_path / doc["files"][1]["path"]).write_bytes(b"RIFF")
    with pytest.raises(SystemExit, match="sha256"):
        whisper_guard_dev.f11_noisy_items(tmp_path, man)


def test_f11_cli_sweep_needs_s3_and_a_complete_noisy_decode(tmp_path, monkeypatch):
    _f11_mix_world(tmp_path, monkeypatch, rows=(1, 2))
    man = tmp_path / "man.json"
    assert whisper_guard_dev.main(["f11-mix", "--data-dir", str(tmp_path), "--out", str(man)]) == 0
    wav, vad = _world(tmp_path)
    noise = [_lseg("You", -0.9)]
    clean_its = [(it["id"], "nonspeech", it["role"], "", {r: noise for r in "AB"})
                 for it in whisper_guard_dev.nonspeech_items(tmp_path)]
    clean_its += [(f"en_validation/{k:02d}", "speech", "speech", "hello there",
                   {r: [_lseg("hello there", -0.2)] for r in "AB"}) for k in (1, 2)]
    clean = _wrecs(wav, vad, clean_its, runs=("A", "B"))
    noisy = _wrecs(wav, vad, [(i["id"], "noisy", "noisy", "hello there", {r: [_lseg("hello there", -0.3)] for r in "AB"})
                              for i in whisper_guard_dev.f11_noisy_items(tmp_path, man)], runs=("A", "B"))
    dec, ndec = tmp_path / "guard_dev.jsonl", tmp_path / "noisy.jsonl"
    dec.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in clean))
    ndec.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in noisy))
    s3 = {"settings": [[-1.0], [-0.6]], "checked": 80, "mismatches": [], "pass": True,
          "items": whisper_guard_dev.selfcheck_items(clean), "decodes_sha256": whisper_guard_dev._sha(dec)}
    (tmp_path / "s3.json").write_text(json.dumps(s3))
    args = ["f11-sweep", "--data-dir", str(tmp_path), "--decodes", str(dec), "--noisy-manifest", str(man),
            "--noisy-decodes", str(ndec), "--selfcheck-s3", str(tmp_path / "s3.json"), "--md", str(tmp_path / "o.md"),
            "--json", str(tmp_path / "o.json")]
    assert whisper_guard_dev.main(args) == 0
    out = json.loads((tmp_path / "o.json").read_text())
    assert out["result"] == {"WHISPER_MIN_AVG_LOGPROB": -0.6} and out["noisy_manifest_sha256"] == whisper_guard_dev._sha(man)
    assert (tmp_path / "o.md").read_text().splitlines()[2] == whisper_guard_dev.F11_DISCLOSURE
    with pytest.raises(SystemExit, match="S3"):
        whisper_guard_dev.main(args[:9] + args[11:])
    ndec.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in noisy[:-1]))
    with pytest.raises(SystemExit, match="noisy decode file"):
        whisper_guard_dev.main(args)
