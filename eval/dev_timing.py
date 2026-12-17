"""Development word-timing check D2 (RC-1 ruling section 3). Development data only: FLEURS validation rows 1-10
for hi kn ta te bn mr and en, in fleurs_val/<lang>/ under --data-dir (e.g. sunbol-data/dev_b2; fetch with
`python -m eval.fetch_fleurs --data-dir <dev> --split validation --rows 1-10 --langs hi,kn,ta,te,bn,mr,en`).
Never run on an evaluation clip.

(a) Pipeline, language pinned, timestamps=True, single-segment clips only (their count is reported): the
    median of (last word end - segment start) / (segment end - segment start) must lie in [0.80, 1.00] for the
    Indian clips and for en, and no word may end later than its segment end + 0.10 s.
(b) Engine level, Indian clips (RC-1 ruling Addendum 2 section 1.3): decode clip A and clip B = 2.00 s of
    digital zeros + A with engine.logits / engine.decode; match words with difflib.SequenceMatcher (equal blocks
    only, autojunk off); per matched word, shift = start_B - start_A. Per clip: m = matched words (m < 3 = not
    measurable = outside the bar), S = median shift, F = first matched word's shift. Bars: |S - 2.00| <= 0.12 s on
    60/60 clips; the median over the clips of |S - 2.00| <= 0.08 s; |F - 2.00| < 0.50 s on 60/60 clips.
    Report only: F - 2.00 (median, 90th percentile, worst and its clip), the last matched word's end shift, m per
    clip, and whether texts A and B are identical. Comparisons use exact fractions of frames.
The bars are written in the ruling and in this file before any run; this tool never changes them.

  python -m eval.dev_timing --out dev_timing.json
"""
from __future__ import annotations

import argparse
import difflib
import json
import math
import statistics
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ._io import data_dir, load_audio, read_jsonl

INDIAN = ("hi", "kn", "ta", "te", "bn", "mr")
ROWS = range(1, 11)
RATIO_LO, RATIO_HI = 0.80, 1.00
OVERRUN_S = 0.10
LEAD_S = 2.00
SHIFT_TOL_S = 0.12
MEDIAN_ERR_S = 0.08
FIRST_WORD_FLOOR_S = 0.50  # half the 1.0 s error a 2x time-scale bug makes at a 2 s lead (strict <)
MIN_MATCHED = 3
N_CLIPS = 60
PREFIX = "fleurs_val"


def clips(root: Path, langs=INDIAN + ("en",)) -> List[Dict[str, Any]]:
    out = []
    for lang in langs:
        rows = {int(r["row"]): r for r in read_jsonl(root / PREFIX / lang / "meta.jsonl")}
        missing = [k for k in ROWS if k not in rows]
        if missing:
            raise SystemExit(f"{PREFIX}/{lang}: rows {missing} missing (run eval.fetch_fleurs --split validation)")
        for k in ROWS:
            r = rows[k]
            if r.get("set", "validation") != "validation" or not str(r["path"]).startswith(PREFIX + "/"):
                raise SystemExit(f"{r['path']} is not a validation row")
            out.append({"id": f"{lang}/{k:02d}", "lang": lang, "path": root / r["path"]})
    return out


def pipeline_check(res_by_clip: Dict[str, Dict[str, Any]], langs_of: Dict[str, str]) -> Dict[str, Any]:
    """(a) from transcription results (dicts with segments and words)."""
    groups: Dict[str, List[float]] = {"indian": [], "en": []}
    overruns, single, multi, empty = [], 0, 0, 0
    for cid, r in res_by_clip.items():
        segs, ws = r.get("segments") or [], r.get("words") or []
        for w in ws:  # every word: no word past its segment's end + 0.10 s
            seg = next((s for s in segs if s["start"] - 1e-6 <= w["start"] <= s["end"] + OVERRUN_S), None)
            if seg is None or w["end"] > seg["end"] + OVERRUN_S + 1e-9:
                overruns.append({"clip": cid, "word_end": w["end"], "segment_end": seg["end"] if seg else None})
        if len(segs) != 1:
            multi += int(len(segs) > 1)
            empty += int(not segs)
            continue
        if not ws:
            empty += 1
            continue
        single += 1
        s = segs[0]
        span = s["end"] - s["start"]
        ratio = (ws[-1]["end"] - s["start"]) / span if span > 0 else float("nan")
        groups["en" if langs_of[cid] == "en" else "indian"].append(ratio)
    med = {g: (statistics.median(v) if v else None) for g, v in groups.items()}
    ok = all(m is not None and RATIO_LO <= m <= RATIO_HI for m in med.values()) and not overruns
    return {"single_segment_clips": single, "multi_segment_clips": multi, "empty_clips": empty,
            "median_ratio": {g: (round(m, 4) if m is not None else None) for g, m in med.items()},
            "n": {g: len(v) for g, v in groups.items()}, "overruns": overruns, "pass": ok}


def _q(x) -> Fraction:
    return Fraction(str(x))


def shift_stats(words_a: Sequence[Any], words_b: Sequence[Any], frame_s: float) -> Dict[str, Any]:
    """Per-clip D2(b) statistic. Words are (text, start_frame, end_frame, ...) tuples or objects with
    .text/.start_frame/.end_frame. Shifts are exact Fractions of seconds (frames x frame_s)."""
    def tup(w):
        return (w[0], int(w[1]), int(w[2])) if isinstance(w, (tuple, list)) else (w.text, int(w.start_frame),
                                                                                  int(w.end_frame))
    a, b = [tup(w) for w in words_a], [tup(w) for w in words_b]
    ta, tb = [w[0] for w in a], [w[0] for w in b]
    fs = _q(frame_s)
    starts, ends = [], []
    sm = difflib.SequenceMatcher(None, ta, tb, autojunk=False)
    for blk in sm.get_matching_blocks():  # "equal" blocks only (the last one has size 0)
        for k in range(blk.size):
            wa, wb = a[blk.a + k], b[blk.b + k]
            starts.append((wb[1] - wa[1]) * fs)
            ends.append((wb[2] - wa[2]) * fs)
    m = len(starts)
    out = {"m": m, "texts_identical": ta == tb, "measurable": m >= MIN_MATCHED,
           "S": None, "F": None, "last_end_shift": None}
    if m:
        out["F"] = starts[0]
        out["last_end_shift"] = ends[-1]
        out["S"] = Fraction(statistics.median(starts))
    return out


def clip_pass(st: Optional[Dict[str, Any]]) -> bool:
    if not st or not st["measurable"]:
        return False
    lead = _q(LEAD_S)
    return abs(st["S"] - lead) <= _q(SHIFT_TOL_S) and abs(st["F"] - lead) < _q(FIRST_WORD_FLOOR_S)


def shift_check(per_clip: Dict[str, Optional[Dict[str, Any]]], n_expected: int = N_CLIPS) -> Dict[str, Any]:
    """D2(b) over all clips (None = no decode = not measurable). Fails closed: missing clips fail."""
    lead = _q(LEAD_S)
    s_err = {k: (abs(v["S"] - lead) if v and v["measurable"] else None) for k, v in per_clip.items()}
    s_out = sorted(k for k, e in s_err.items() if e is None or e > _q(SHIFT_TOL_S))
    f_out = sorted(k for k, v in per_clip.items()
                   if not v or not v["measurable"] or abs(v["F"] - lead) >= _q(FIRST_WORD_FLOOR_S))
    med = statistics.median(s_err.values()) if s_err and None not in s_err.values() else None
    f_dev = sorted(((v["F"] - lead), k) for k, v in per_clip.items() if v and v["F"] is not None)
    absdev = sorted((abs(d), k) for d, k in f_dev)
    rep = {}
    if f_dev:
        vals = [d for d, _ in f_dev]
        rep = {"F_minus_lead_median_s": float(statistics.median(vals)),
               "F_minus_lead_p90_abs_s": float(absdev[max(0, math.ceil(0.9 * len(absdev)) - 1)][0]),
               "F_minus_lead_worst_s": float(max(f_dev, key=lambda t: abs(t[0]))[0]),
               "F_worst_clip": max(f_dev, key=lambda t: abs(t[0]))[1]}
    ok = (len(per_clip) == n_expected and not s_out and not f_out and med is not None and med <= _q(MEDIAN_ERR_S))
    return {"clips": len(per_clip), "expected": n_expected, "S_outside": s_out, "F_outside": f_out,
            "median_abs_S_error_s": None if med is None else float(med),
            "per_clip": {k: (None if v is None else {"m": v["m"], "measurable": v["measurable"],
                                                      "S_s": None if v["S"] is None else float(v["S"]),
                                                      "F_s": None if v["F"] is None else float(v["F"]),
                                                      "last_end_shift_s": None if v["last_end_shift"] is None
                                                      else float(v["last_end_shift"]),
                                                      "texts_identical": v["texts_identical"]})
                         for k, v in sorted(per_clip.items())},
            "report_only": rep, "pass": ok}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data-dir")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    import sunbol

    root = data_dir(a.data_dir)
    items = clips(root)
    tr = sunbol.Transcriber()
    results, langs_of = {}, {}
    for it in items:
        r = tr.transcribe(str(it["path"]), language=it["lang"], script="native", speed="off", timestamps=True)
        results[it["id"]] = {"segments": r.segments, "words": r.words}
        langs_of[it["id"]] = it["lang"]
    eng = tr._get_indic()
    per_clip: Dict[str, Optional[Dict[str, Any]]] = {}
    for it in items:
        if it["lang"] == "en":
            continue
        x = load_audio(it["path"])
        decs = []
        for y in (x, np.concatenate([np.zeros(int(LEAD_S * 16000), np.float32), x])):
            _t, words, _c = eng.decode(eng.logits(y), it["lang"])
            decs.append(words)
        per_clip[it["id"]] = shift_stats(decs[0], decs[1], eng.frame_s)
    out = {"frame_s": eng.frame_s, "subsampling": eng.subsampling,
           "a_pipeline": pipeline_check(results, langs_of), "b_engine_shift": shift_check(per_clip)}
    out["pass"] = out["a_pipeline"]["pass"] and out["b_engine_shift"]["pass"]
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in out.items() if k != "b_engine_shift"} |
                     {"b_engine_shift": {k: v for k, v in out["b_engine_shift"].items() if k != "per_clip"}}, indent=1))
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
