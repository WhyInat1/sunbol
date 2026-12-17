"""Score tables for every eval run, as Markdown (for reports/) plus a summary
JSON that gates.py reads. Only numbers leave this module: no reference or
hypothesis text is ever written to the tables or the summary (Kathbath and
MUCS rules), apart from counts.

Usage:
  python -m eval.noise_tables --results-dir <data>/results --md out.md --json summary.json
Each results file is optional; missing ones are reported as "not run".
"""
from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from ._io import MANIFEST_DIR, data_dir, read_json, read_jsonl, write_json, atomic_write_text
from .score import (INDIAN, INDIAN_POOLED, Tally, b42_limit, bsl_leak, delta, digit_free, insertion_excess,
                    is_restoration, score_rows, speed_warnings, wer_counts, window_words, words)

B43_BARS = {20: 3.0, 10: 10.0, 5: 25.0}
KATHBATH_EXPERIMENTAL_WER = 40.0
# Disclosure required in every eval report header: the language-detection priors were tuned on Kathbath test clips.
LID_NOTE = (
    "Language detection note: Sunbol's language-detection settings (the per-language priors in "
    '`sunbol/transcriber.py`) were checked and adjusted on 72 clips from the Kathbath test set, which is '
    'also a test set in this report. Results that rely on detecting the language on Kathbath are '
    "therefore not independent, and are not used for any claim. Every number used in Sunbol's "
    'documentation either pins the language or comes from data that was not used for this tuning.'
    ' '
    'Hindi and Urdu detection was also checked, not adjusted, on 12 FLEURS test clips (rows 51-56) in '
    "this report's natural-375 set. No setting changed afterwards, and auto-mode results on those clips "
    'back no claim.'
)
RULE_MARGIN_NOTE = (
    'RULE_MARGIN = 1.2 was set by hand; no record exists of the data it was chosen on. MUCS Roman-script '
    'results are report only and back no claim.'
)
MUCS_ROMAN_NOTE = "spelling method changed in the rebuild; not comparable to the first build"
# B4.2 is split by what the noise source's own labels say (RC-1 ruling, section 3):
#   B4.2-N: no speech in the noise (cafe, fan, street, station): invented words are gated (0 / 0 / <= clips/10).
#   B4.2-S: the noise is people talking (babble, neighbour, tv_music): words written there are background speech,
#           reported per window; from the RC-2 baseline on they are held by a regression guard.
SPEECH_BEARING = ("babble", "neighbour", "tv_music")
NONSPEECH_GRID = ("cafe", "fan", "street", "station")
WINDOWS_PER_CLIP = 2  # the 3 s lead-in and the 3 s tail
NATURAL_GATED_MODE = "native"  # natural-375 is gated with the language pinned and script="native"
NOT_RUN_TEXT = "not run in this evaluation"
RESULT_FILES = {"natural": "natural", "noise_real": "noise_real", "noise": "noise", "mucs": "mucs",
                "edge_jitter": "edge_jitter", "speed_given": "speed_given"}


def _by_mode(recs: Iterable[Dict[str, Any]], mode: Optional[str] = None) -> List[Dict[str, Any]]:
    return [r for r in recs if mode is None or r.get("mode") == mode]


def n_words(r: Dict[str, Any]) -> int:
    return len(words(r.get("hyp") or "", r.get("lang") or ""))


def speed_off(r: Dict[str, Any]) -> bool:
    return str((r.get("call") or {}).get("speed", "off")).lower() == "off"


def restoration_counts(recs: Iterable[Dict[str, Any]]) -> Dict[str, int]:
    """B4.4: with speed off there must be 0 restorations and 0 speed warnings."""
    out = {"decodes_speed_off": 0, "restorations": 0, "speed_warnings": 0, "errors": 0}
    for r in recs:
        if r.get("error"):
            out["errors"] += 1
        if not speed_off(r):
            continue
        out["decodes_speed_off"] += 1
        out["restorations"] += int(is_restoration(r))
        out["speed_warnings"] += len(speed_warnings(r))
    return out


# ---------------------------------------------------------------- natural / kathbath / mucs
def natural_summary(recs: List[Dict[str, Any]], mode: str = NATURAL_GATED_MODE,
                    digit_free_ids: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Primary (gated) scores on all clips, plus the report-only digit-free subset (F3)."""
    rows = [r for r in recs if r.get("part") == "natural" and r.get("mode") == mode]
    s = score_rows(rows)
    s["mode"] = mode
    s["n"] = len(rows)
    s["digit_free"] = digit_free(rows, ids=digit_free_ids) if rows else None
    return s


def kathbath_summary(recs: List[Dict[str, Any]], mode: str = "pinned",
                     digit_free_ids: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    rows = [r for r in recs if r.get("part") == "kathbath" and r.get("mode") == mode]
    s = score_rows(rows)
    for lang, g in s["groups"].items():
        g["experimental"] = g["wer"] is not None and g["wer"] > KATHBATH_EXPERIMENTAL_WER
    s["mode"] = mode
    s["n"] = len(rows)
    s["digit_free"] = digit_free(rows, ids=digit_free_ids) if rows else None
    return s


def mucs_summary(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    out = {}
    for mode in sorted({r.get("mode") for r in recs if r.get("part") == "mucs"}):
        rows = [r for r in recs if r.get("part") == "mucs" and r.get("mode") == mode]
        s = score_rows(rows, group=("part",))
        out[mode] = s["pooled"]
    return out


# ---------------------------------------------------------------- noise grid
def load_speech_spans(path: Optional[Path]) -> Dict[str, Any]:
    """Speech-bearing evidence decided under the RC-1 ruling section 4 (two of three non-model evidence kinds).

    JSON: {"spans": [{"source": "noise/demand/TMETRO_ch01.wav", "start_s": 211.5, "end_s": 214.5,
    "reason": "..."}], "noise_only_speech_bearing": {"noise_only/station_1.wav": "reason"}}. No file, no spans:
    then every window word counts and every non-speech noise-only file stays non-speech.
    """
    if not path:
        return {"spans": [], "noise_only_speech_bearing": {}}
    d = read_json(Path(path), None)
    if not isinstance(d, dict):
        raise SystemExit(f"speech-spans file {path} is missing or not a JSON object")
    spans = d.get("spans") or []
    for sp in spans:
        if not (sp.get("source") and float(sp["end_s"]) > float(sp["start_s"]) and sp.get("reason")):
            raise SystemExit(f"speech span needs source, start_s < end_s and a written reason: {sp}")
    rel = d.get("noise_only_speech_bearing") or {}
    if not all(isinstance(v, str) and v for v in rel.values()):
        raise SystemExit("every relabelled noise-only file needs a written reason")
    return {"spans": spans, "noise_only_speech_bearing": rel}


def _in_span(entry: Optional[Dict[str, Any]], t: float, spans: Sequence[Dict[str, Any]]) -> bool:
    """True when clip time t maps (through the clip's recorded noise source and offset) into a speech span."""
    noise = (entry or {}).get("noise") or {}
    if not spans or not noise.get("source") or noise.get("looped") or noise.get("offset_s") is None:
        return False
    src_t = float(noise["offset_s"]) + float(t)
    return any(sp["source"] == noise["source"] and float(sp["start_s"]) <= src_t <= float(sp["end_s"]) for sp in spans)


def noise_summary(recs: List[Dict[str, Any]], mode: str, tol: float = 0.15,
                  speech: Optional[Dict[str, Any]] = None,
                  manifest: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    speech = speech or {"spans": [], "noise_only_speech_bearing": {}}
    files = (manifest or {}).get("files") or {}
    recs = _by_mode(recs, mode)
    clean = {(r["lang"], r["row"]): r for r in recs if r.get("part") == "clean"}
    grid = [r for r in recs if r.get("part") == "main"]
    cells: Dict[Tuple[str, int], Dict[str, Any]] = {}
    per_lang: Dict[Tuple[str, int, str], Dict[str, Tally]] = defaultdict(lambda: {"noisy": Tally(), "clean": Tally()})
    win: Dict[Tuple[str, int], Dict[str, int]] = defaultdict(lambda: {"invented": 0, "clips": 0, "untimed": 0,
                                                                       "approx_times": 0, "punct_tokens": 0,
                                                                       "span_background": 0})
    leak: Dict[Tuple[str, int], Dict[str, int]] = defaultdict(lambda: {"leaked": 0, "background_words": 0})
    for r in grid:
        cat, snr, lang = r["category"], int(r["snr"]), r["lang"]
        t = per_lang[(cat, snr, lang)]
        t["noisy"].add(r.get("ref") or "", r.get("hyp") or "", lang)
        c = clean.get((lang, r.get("row")))
        if c is not None:
            t["clean"].add(c.get("ref") or "", c.get("hyp") or "", lang)
        w = window_words(r, float(r["speech_start"]), float(r["speech_end"]), tol)
        ww = win[(cat, snr)]
        bg = 0
        if speech["spans"] and cat not in SPEECH_BEARING:
            entry = files.get("noise_set/" + str(r.get("id")))
            bg = sum(1 for m in w["window_mids"] if _in_span(entry, m, speech["spans"]))
        ww["invented"] += w["invented"] - bg
        ww["span_background"] += bg
        ww["clips"] += 1
        ww["untimed"] += w["untimed"]
        ww["punct_tokens"] += w["punct_tokens"]
        ww["approx_times"] += int(not w["exact_times"])
        if r.get("background"):
            lk = bsl_leak(r.get("ref") or "", r.get("hyp") or "", r["background"], lang)
            leak[(cat, snr)]["leaked"] += lk["leaked"]
            leak[(cat, snr)]["background_words"] += lk["background_words"]
    for (cat, snr, lang), t in per_lang.items():
        cell = cells.setdefault((cat, snr), {"langs": {}, "indian": {"noisy": Tally(), "clean": Tally()},
                                             "en": {"noisy": Tally(), "clean": Tally()}})
        nz, cl = t["noisy"].summary(), t["clean"].summary()
        cell["langs"][lang] = {"wer": nz["wer"], "cer": nz["cer"], "clean_wer": cl["wer"],
                               "increase": delta(nz["wer"], cl["wer"]), "n": nz["n"]}
        bucket = cell["indian"] if lang in INDIAN else cell["en"] if lang == "en" else None
        if bucket is not None:
            bucket["noisy"] = bucket["noisy"].merge(t["noisy"])
            bucket["clean"] = bucket["clean"].merge(t["clean"])
    out_cells = {}
    for (cat, snr), cell in sorted(cells.items(), key=lambda kv: (kv[0][0], -kv[0][1])):
        ind_n, ind_c = cell["indian"]["noisy"], cell["indian"]["clean"]
        en_n, en_c = cell["en"]["noisy"], cell["en"]["clean"]
        inc = delta(ind_n.summary()["wer"], ind_c.summary()["wer"])
        bar = B43_BARS.get(snr)
        w = win[(cat, snr)]
        sb = cat in SPEECH_BEARING
        limit = None if sb else b42_limit(snr, w["clips"])
        lk = leak.get((cat, snr))
        out_cells[f"{cat}/{snr}"] = {
            "category": cat, "snr": snr, "speech_bearing": sb,
            "indian_wer": ind_n.summary()["wer"], "indian_clean_wer": ind_c.summary()["wer"], "increase": inc,
            "b43_bar": bar, "b43_over": (inc is not None and bar is not None and inc > bar),
            "en_wer": en_n.summary()["wer"], "en_increase": delta(en_n.summary()["wer"], en_c.summary()["wer"]),
            "insertion_excess": insertion_excess(ind_n.w, ind_c.w),
            # in a speech-bearing category the window words are background speech (B4.2-S), never "invented"
            "invented": None if sb else w["invented"],
            "background_words": w["invented"] if sb else None,
            "background_per_window": (round(w["invented"] / (WINDOWS_PER_CLIP * w["clips"]), 2)
                                      if sb and w["clips"] else None),
            "span_background_words": w["span_background"],
            "clips": w["clips"], "untimed": w["untimed"], "approx_times": w["approx_times"],
            "punct_tokens": w["punct_tokens"],
            "b42_limit": limit, "b42_pass": None if limit is None else (w["invented"] <= limit and w["untimed"] == 0),
            "bsl_leaked": lk["leaked"] if lk else None, "bsl_background_words": lk["background_words"] if lk else None,
            "bsl_leak_rate": (round(100.0 * lk["leaked"] / lk["background_words"], 2)
                              if lk and lk["background_words"] else None),
            "langs": cell["langs"],
        }
    clean_rows = list(clean.values())
    noise_only = [r for r in recs if r.get("part") == "noise_only"]
    relabelled = speech["noise_only_speech_bearing"]
    nonspeech = [r for r in noise_only if r.get("nonspeech") and r.get("id") not in relabelled]
    moved = [r for r in noise_only if r.get("nonspeech") and r.get("id") in relabelled]
    return {
        "mode": mode,
        "clean": score_rows(clean_rows),
        "clean_n": len(clean_rows),
        "cells": out_cells,
        "noise_only": {
            "files": len(noise_only),
            "nonspeech_files": len(nonspeech),
            "nonspeech_words": sum(n_words(r) for r in nonspeech),
            "relabelled_speech_bearing": {r["id"]: {"reason": relabelled[r["id"]], "words": n_words(r)}
                                          for r in moved},
            "words_by_category": _sum_by(noise_only, "category", n_words),
        },
        "speed": restoration_counts(recs),
    }


def _sum_by(recs, key, fn) -> Dict[str, int]:
    out: Dict[str, int] = defaultdict(int)
    for r in recs:
        out[str(r.get(key))] += fn(r)
    return dict(out)


def nospeech_summary(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    out = {}
    for mode in sorted({r.get("mode") for r in recs}):
        rs = _by_mode(recs, mode)
        ns = [r for r in rs if r.get("part") == "nospeech"]
        rv = [r for r in rs if r.get("part") == "reversed"]
        out[mode] = {"clips": len(ns), "words": sum(n_words(r) for r in ns),
                     "clips_with_words": sum(1 for r in ns if n_words(r)),
                     "worst": sorted(((n_words(r), r["id"]) for r in ns), reverse=True)[:5],
                     "reversed_clips": len(rv), "reversed_words": sum(n_words(r) for r in rv),
                     "speed": restoration_counts(ns)}
    return out


# ---------------------------------------------------------------- jitter / speed
def jitter_summary(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_var: Dict[str, Tally] = defaultdict(Tally)
    by_clip: Dict[str, Dict[str, float]] = defaultdict(dict)
    edge_loss = defaultdict(lambda: {"first": 0, "last": 0, "n": 0})
    for r in recs:
        if r.get("part") != "edge_jitter":
            continue
        lang = r["lang"]
        by_var[r["variant"]].add(r.get("ref") or "", r.get("hyp") or "", lang)
        by_clip[r["clip"]][r["variant"]] = wer_counts(r.get("ref") or "", r.get("hyp") or "", lang).rate
        ref, hyp = words(r.get("ref") or "", lang), words(r.get("hyp") or "", lang)
        e = edge_loss[r["variant"]]
        e["n"] += 1
        if ref:
            e["first"] += int(ref[0] not in hyp[:2])
            e["last"] += int(ref[-1] not in hyp[-2:])
    spread = [max(v.values()) - min(v.values()) for v in by_clip.values() if len(v) > 1
              and all(math.isfinite(x) for x in v.values())]
    return {"variants": {k: dict(t.summary(), first_word_lost=edge_loss[k]["first"],
                                 last_word_lost=edge_loss[k]["last"]) for k, t in sorted(by_var.items())},
            "clips": len(by_clip),
            "mean_wer_spread": round(sum(spread) / len(spread), 2) if spread else None,
            "max_wer_spread": round(max(spread), 2) if spread else None}


def speed_summary(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Given-speed arms per kind/factor, plus `source/1x`: the same source clips decoded without any speed-up
    (the 1x reference column, report only)."""
    rows = [dict(r, cell=f"{r['kind']}/{float(r['factor']):g}x") for r in recs if r.get("part") == "speed_given"]
    return score_rows(rows, group=("cell",))


# ---------------------------------------------------------------- markdown
def _f(x: Any) -> str:
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        return f"{x:.2f}"
    return str(x)


def md_table(head: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    lines += ["| " + " | ".join(_f(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


NOISE_MODES_SHOWN = ("pinned", "auto")
KATHBATH_MODES_SHOWN = ("native",)


def _not_run(title: str) -> List[str]:
    return [title, "", NOT_RUN_TEXT + ".", ""]


def _df_line(df: Optional[Dict[str, Any]], group_key: str = "lang") -> List[str]:
    """Report-only digit-free line: clips whose reference has no digit (decided by the reference only)."""
    if not df:
        return []
    parts = [f"{k} {_f(g['wer'])} / {_f(g['cer'])} on {df['clips_by_group'][k]['digit_free']} of "
             f"{df['clips_by_group'][k]['all']} clips" for k, g in df["groups"].items()]
    return ["Report only, clips whose reference has no digit (any Unicode digit): " + "; ".join(parts) +
            f". Pooled Indian {_f(df['pooled_indian']['wer'])} / {_f(df['pooled_indian']['cer'])}.", ""]


def _natural_block(nat: Dict[str, Any], title: str) -> List[str]:
    if not nat or not nat.get("n"):
        return _not_run(title)
    pw = nat.get("pooled_indian_with_sd") or {}
    return [title, "",
            md_table(["lang", "WER", "CER", "clips", "errors"],
                     [(k, g["wer"], g["cer"], g["n"], g["errors"]) for k, g in nat["groups"].items()]
                     + [("pooled Indian (13 measured, no Sindhi)", nat["pooled_indian"]["wer"],
                         nat["pooled_indian"]["cer"], nat["pooled_indian"]["n"], nat["pooled_indian"]["errors"])]
                     + ([("pooled Indian with Sindhi (information)", pw.get("wer"), pw.get("cer"), pw.get("n"),
                          pw.get("errors"))] if pw.get("n") and pw.get("n") != nat["pooled_indian"]["n"] else [])),
            ""] + _df_line(nat.get("digit_free"))


def render(summary: Dict[str, Any]) -> str:
    """Markdown tables. A section with no rows says "not run in this evaluation" and prints no numbers."""
    out = ["# Sunbol evaluation tables", "",
           "Generated by eval/noise_tables.py. WER/CER in percent, Indic normalisation (eval/score.py). "
           "Pooled = total errors / total reference words.", "", LID_NOTE, "", RULE_MARGIN_NOTE, ""]
    nat = summary.get("natural")
    out += _natural_block(nat, f"## FLEURS natural set (gated: language pinned, script {NATURAL_GATED_MODE})")
    for m, v in (summary.get("natural_report") or {}).items():
        out += _natural_block(v, f"### FLEURS natural set, mode {m} (report only)")
    noise = summary.get("noise") or {}
    for mode in list(dict.fromkeys(list(NOISE_MODES_SHOWN) + list(noise))):
        ns = noise.get(mode) or {}
        cells = ns.get("cells") or {}
        if not cells:
            out += _not_run(f"## Noise grid (mode {mode})")
        else:
            hard = [c for c in cells.values() if not c.get("speech_bearing")]
            soft = [c for c in cells.values() if c.get("speech_bearing")]
            out += [f"## Noise grid (mode {mode})", "",
                    "B4.3 (report only): increase over clean, bars +3 at 20 dB, +10 at 10 dB, +25 at 5 dB. "
                    "B4.2-N: invented words in the 3 s noise-only windows, for noise without speech (cafe, fan, "
                    "street, station). Punctuation-only tokens are not words.", ""]
            if hard:
                out += [md_table(["category", "SNR", "Indian WER", "increase", "over bar", "en WER", "invented",
                                  "B4.2 limit", "B4.2-N", "span background", "ins. excess"],
                                 [(c["category"], c["snr"], c["indian_wer"], c["increase"], c["b43_over"],
                                   c["en_wer"], c["invented"], c["b42_limit"],
                                   {True: "PASS", False: "FAIL", None: "-"}[c["b42_pass"]],
                                   c.get("span_background_words"), c["insertion_excess"]) for c in hard]), ""]
            if soft:
                out += ["B4.2-S (report only in RC-2): background speech written in the windows, for noise that "
                        "is people talking (babble, neighbour, tv_music). BSL: TV-voice words leaked (tv_music).", "",
                        md_table(["category", "SNR", "Indian WER", "increase", "over bar", "en WER",
                                  "background words", "per window", "BSL leak %", "ins. excess"],
                                 [(c["category"], c["snr"], c["indian_wer"], c["increase"], c["b43_over"],
                                   c["en_wer"], c["background_words"], c["background_per_window"],
                                   c["bsl_leak_rate"], c["insertion_excess"]) for c in soft]), ""]
        if not ns.get("clean_n"):
            out += _not_run(f"### Clean grid clips (mode {mode})")
        else:
            out += [f"### Clean grid clips (mode {mode})", "",
                    f"Clean pooled Indian WER {_f(ns['clean']['pooled_indian']['wer'])} / CER "
                    f"{_f(ns['clean']['pooled_indian']['cer'])} ({ns['clean_n']} clips).", ""]
        no = ns.get("noise_only") or {}
        sp = ns.get("speed") or {}
        if not no.get("files") and not sp.get("decodes_speed_off"):
            out += _not_run(f"### Noise-only and speed-off (mode {mode})")
        else:
            out += [f"### Noise-only and speed-off (mode {mode})", ""]
            if no.get("files"):
                out.append(f"Noise-only files: {no['files']}; words on the {no['nonspeech_files']} non-speech "
                           f"files: {no['nonspeech_words']}.")
                for fid, v in (no.get("relabelled_speech_bearing") or {}).items():
                    out.append(f"Relabelled speech-bearing (evidence standard met): {fid}, {v['words']} words; "
                               f"reason: {v['reason']}")
            else:
                out.append("Noise-only files: " + NOT_RUN_TEXT + ".")
            if sp.get("decodes_speed_off"):
                out.append(f"Speed off: {sp['restorations']} restorations, {sp['speed_warnings']} speed "
                           f"warnings in {sp['decodes_speed_off']} decodes ({sp['errors']} errors).")
            out.append("")
    kbs = summary.get("kathbath") or {}
    for mode in list(dict.fromkeys(list(KATHBATH_MODES_SHOWN) + list(kbs))):
        kb = kbs.get(mode)
        title = (f"## Kathbath noisy (mode {mode}; report only; experimental above "
                 f"{KATHBATH_EXPERIMENTAL_WER:g} WER)")
        if not kb or not kb.get("n"):
            out += _not_run(title)
            continue
        out += [title, "", "Licence statements differ: eval only, scores only, strictest treatment.", "",
                md_table(["lang", "WER", "CER", "clips", "label"],
                         [(k, g["wer"], g["cer"], g["n"], "experimental" if g["experimental"] else "")
                          for k, g in kb["groups"].items()]
                         + [("all", kb["pooled"]["wer"], kb["pooled"]["cer"], kb["pooled"]["n"], "")]), ""]
        out += _df_line(kb.get("digit_free"))
    nsp = summary.get("nospeech") or {}
    if not any(v.get("clips") or v.get("reversed_clips") for v in nsp.values()):
        out += _not_run("## No-speech set (B4.1)")
    else:
        out += ["## No-speech set (B4.1)", "",
                md_table(["mode", "clips", "words", "clips with words", "restorations", "reversed: words (info)"],
                         [(m, v["clips"], v["words"], v["clips_with_words"], v["speed"]["restorations"],
                           v["reversed_words"]) for m, v in nsp.items()]), ""]
    mu = summary.get("mucs") or {}
    if not any(v.get("n") for v in mu.values()):
        out += _not_run("## MUCS Hindi-English")
    else:
        out += ["## MUCS Hindi-English", "",
                "Native script is the gated measure. Roman-script modes are report only.", "",
                md_table(["mode", "WER", "CER", "clips", "note"],
                         [(m, v["wer"], v["cer"], v["n"], "" if m == "native" else MUCS_ROMAN_NOTE)
                          for m, v in mu.items()]),
                ""]
    sp = summary.get("speed_given") or {}
    if not sp.get("groups"):
        out += _not_run("## Given speed, oracle arm (report only)")
    else:
        groups = sp["groups"]
        ref = groups.get("source/1x")
        kinds = sorted({k.split("/")[0] for k in groups if k != "source/1x"})
        factors = sorted({k.split("/")[1] for k in groups if k != "source/1x"}, key=lambda f: float(f[:-1]))
        out += ["## Given speed, oracle arm (report only)", "",
                "WER per arm. The 1x column is the same source clips decoded without any speed-up, so each arm "
                "can be read against the clip set's own base WER.", "",
                md_table(["kind", "1x (source)"] + factors,
                         [[k, ref["wer"] if ref else None] + [(groups.get(f"{k}/{f}") or {}).get("wer")
                                                              for f in factors] for k in kinds]),
                "", f"Clips per arm: {max((g['n'] for g in groups.values()), default=0)}"
                    + (f"; 1x reference: {ref['n']} clips." if ref else "; 1x reference: " + NOT_RUN_TEXT + "."),
                ""]
    ej = summary.get("edge_jitter")
    if not ej or not ej.get("clips"):
        out += _not_run("## Edge jitter B5.1 (report only)")
    else:
        out += [f"## Edge jitter B5.1 (report only; {ej['clips']} clips)", "",
                f"Mean WER spread per clip {_f(ej['mean_wer_spread'])}, max {_f(ej['max_wer_spread'])}.", "",
                md_table(["variant", "WER", "first word lost", "last word lost"],
                         [(k, v["wer"], v["first_word_lost"], v["last_word_lost"]) for k, v in ej["variants"].items()]),
                ""]
    return "\n".join(out) + "\n"


def summarise(results_dir: Path, run: str = "current", natural_mode: str = NATURAL_GATED_MODE, *,
              speech_spans: Optional[Path] = None, manifest: Optional[Path] = None,
              baseline: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Summary of every results file. `baseline` (baseline_rc.json) fixes the digit-free clip ids."""
    def load(name: str) -> List[Dict[str, Any]]:
        return read_jsonl(Path(results_dir) / name / f"{run}.jsonl")

    df_ids = ((baseline or {}).get("digit_free_ids") or {})
    speech = load_speech_spans(speech_spans)
    man = read_json(Path(manifest) if manifest else MANIFEST_DIR / "noise_set.json", {}) if speech["spans"] else {}
    s: Dict[str, Any] = {"speech_spans": speech}
    nat = load("natural")
    if nat:
        s["natural"] = natural_summary(nat, natural_mode, df_ids.get("natural"))
        s["natural_report"] = {m: natural_summary(nat, m) for m in sorted({r.get("mode") for r in nat})
                               if m != natural_mode}
        s["natural_speed"] = restoration_counts(nat)
    nr = load("noise_real")
    if nr:
        grid_recs = [r for r in nr if r.get("part") != "kathbath"]
        kb_recs = [r for r in nr if r.get("part") == "kathbath"]
        s["noise"] = {m: noise_summary(grid_recs, m, speech=speech, manifest=man)
                      for m in sorted({r.get("mode") for r in grid_recs})}
        if kb_recs:
            s["kathbath"] = {m: kathbath_summary(kb_recs, m, df_ids.get(f"kathbath_{m}"))
                             for m in sorted({r.get("mode") for r in kb_recs})}
            s["kathbath_speed"] = restoration_counts(kb_recs)
    ns = load("noise")
    if ns:
        s["nospeech"] = nospeech_summary(ns)
    mu = load("mucs")
    if mu:
        s["mucs"] = mucs_summary(mu)
        s["mucs_speed"] = restoration_counts(mu)
    ej = load("edge_jitter")
    if ej:
        s["edge_jitter"] = jitter_summary(ej)
    sp = load("speed_given")
    if sp:
        s["speed_given"] = speed_summary(sp)
    return s


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data-dir")
    p.add_argument("--results-dir")
    p.add_argument("--run", default="current")
    p.add_argument("--md", help="write Markdown here (e.g. reports/noise-results.md)")
    p.add_argument("--json", help="write the summary JSON here (input for gates.py)")
    p.add_argument("--speech-spans", help="speech-bearing spans and relabelled noise-only files (evidence standard "
                                          "met, RC-1 ruling section 4); default: none")
    p.add_argument("--baseline", help="baseline_rc.json: score the digit-free clip ids fixed there")
    a = p.parse_args(argv)
    rd = Path(a.results_dir) if a.results_dir else data_dir(a.data_dir) / "results"
    s = summarise(rd, a.run, speech_spans=Path(a.speech_spans) if a.speech_spans else None,
                  baseline=read_json(Path(a.baseline), {}) if a.baseline else None)
    text = render(s)
    if a.md:
        atomic_write_text(Path(a.md), text)
    else:
        sys.stdout.write(text)
    if a.json:
        write_json(Path(a.json), s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
