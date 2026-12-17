"""Evaluate the v0.1 hard bars and print PASS/FAIL per bar, plus the first-build sanity table.

Input: the summary JSON written by noise_tables.py (or computed here from the
results folder). The gate baseline is the release candidate's first full run,
eval/data/baseline_rc.json (scores and counts only); write it with
--set-baseline. The first build's numbers (eval/data/baseline_first_build.json)
are a sanity comparison only: never a gate.

Hard bars
  B4.1  0 words on the 12 non-speech noise-only files (pinned hi and auto-detect),
        or 11 when a file is relabelled speech-bearing under the evidence standard
        (--speech-spans, reason printed); 0 words on the 50-clip no-speech set,
        0 restorations there
  B4.2-N invented words in the 3 s windows for noise without speech (cafe, fan,
        street, station), grid in PINNED mode only: 0 at 20 and 10 dB per
        category, <= floor(clips/10) at 5 dB (words without timestamps count as a
        failure; punctuation-only tokens are not words). The auto grid is report only.
  B4.2-S background words written in the windows for noise that is people talking
        (babble, neighbour, tv_music): report only until a baseline holds them;
        then per cell <= baseline + max(3, 10% of baseline)
  B4.4  0 restorations and 0 speed warnings in every speed-off decode
  N1    natural-375 (language pinned, script native) per language: dWER <= +0.5
        and dCER <= +0.5 vs baseline_rc
  N2    natural-375 pooled over the 13 measured Indian languages (no Sindhi)
        dWER <= +0.1 vs baseline_rc, from counts
  M1    MUCS (native script) dWER <= +0.5 vs baseline_rc
A bar whose input has 0 rows is NOT RUN (never PASS, never 0).
With --set-baseline, N1/N2/M1 are "BASELINE SET" and baseline_rc.json is written.
Report only: B4.3 noise increase, B4.5 Kathbath, B5.1 edge jitter, given speed,
digit-free scores.

Sanity comparison with the first build (report only, both directions): a
SANITY FLAG when |dWER| > 3.0 or |dCER| > 1.5 per natural-375 language (pinned;
Sindhi reported, never flagged), clean pooled Indian and Kathbath (pinned), and
when |dWER| > 3.0 for MUCS native. A flag does not fail the run, but it blocks
the release until its cause is accepted in writing (--accepted-flags).

Exit code 0 = every hard bar PASS (or BASELINE SET) and no open sanity flag;
1 = at least one FAIL; 2 = no FAIL but something NOT RUN, NO BASELINE, or an
open SANITY FLAG (none of which is a pass).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ._io import MANIFEST_DIR, data_dir, read_json, write_json
from .noise_tables import NATURAL_GATED_MODE, SPEECH_BEARING, summarise

PASS, FAIL, NOT_RUN, NO_BASE, BASELINE_SET = "PASS", "FAIL", "NOT RUN", "NO BASELINE", "BASELINE SET"
SANITY = "SANITY FLAG"
NONSPEECH_FILES = 12
NOSPEECH_CLIPS = 50
NAT_LANG_BAR = 0.5
NAT_POOLED_BAR = 0.1
MUCS_BAR = 0.5
MUCS_GATED_MODE = "native"
NOISE_MODES = ("pinned", "auto")
GRID_HARD_MODE = "pinned"  # B4.2 is a hard bar on the pinned grid only; the auto grid is report only
SANITY_WER = 3.0
SANITY_CER = 1.5
SANITY_NEVER_FLAG = ("sd",)  # Sindhi: experimental, wrong-script output; reported, never flagged
B42S_MIN_SLACK = 3        # B4.2-S regression guard: per cell <= baseline + max(3, 10% of baseline)
B42S_REL_SLACK = 0.10
FIRST_BUILD = MANIFEST_DIR / "baseline_first_build.json"
BASELINE_RC = MANIFEST_DIR / "baseline_rc.json"
# Models whose files a transcription run can load (all pinned by sha256 in sunbol/data/models.json).
STT_MODELS = ("silero-vad", "indicconformer-600m", "whisper-tiny", "whisper-large-v3-turbo", "indicxlit-source")


class Gate:
    def __init__(self) -> None:
        self.rows: List[Tuple[str, str, str]] = []
        self.info: List[Tuple[str, str]] = []
        self.sanity: List[Dict[str, Any]] = []

    def add(self, bar: str, status: str, detail: str) -> None:
        self.rows.append((bar, status, detail))

    def note(self, bar: str, detail: str) -> None:
        self.info.append((bar, detail))

    @property
    def open_flags(self) -> List[str]:
        return [r["name"] for r in self.sanity if r["flag"] and not r.get("accepted")]

    @property
    def overall(self) -> str:
        st = [s for _, s, _ in self.rows]
        if FAIL in st:
            return FAIL
        if not st or any(s in (NOT_RUN, NO_BASE) for s in st):
            return "INCOMPLETE"
        if self.open_flags:
            return "PASS WITH OPEN SANITY FLAGS"
        return PASS

    def exit_code(self) -> int:
        return {PASS: 0, FAIL: 1}.get(self.overall, 2)

    def render(self) -> str:
        w = max([len(b) for b, _, _ in self.rows] + [4])
        out = [f"{b.ljust(w)}  {s:<12}  {d}" for b, s, d in self.rows]
        if self.info:
            out.append("")
            out.append("report only:")
            out += [f"  {b}: {d}" for b, d in self.info]
        if self.sanity:
            out.append("")
            out.append(f"sanity vs first build (report only; flag at |dWER| > {SANITY_WER:g} or |dCER| > {SANITY_CER:g}):")
            for r in self.sanity:
                mark = ""
                if r["flag"]:
                    mark = f"  {SANITY}" + (f" (accepted: {r['accepted']})" if r.get("accepted") else "")
                elif r.get("never_flag"):
                    mark = "  (reported, never flagged)"
                out.append(f"  {r['name']}: now {_fmt(r['wer'])}/{_fmt(r['cer'])}, first build "
                           f"{_fmt(r['fb_wer'])}/{_fmt(r['fb_cer'])}, dWER {_fmt(r['dwer'])} dCER {_fmt(r['dcer'])}{mark}"
                           + (f" [{r['note']}]" if r.get("note") else ""))
        out.append("")
        out.append(f"OVERALL: {self.overall}")
        return "\n".join(out)


def _fmt(x: Any) -> str:
    return "-" if x is None else f"{x:g}" if isinstance(x, float) else str(x)


def _d(a: Optional[float], b: Optional[float]) -> Optional[float]:
    return None if a is None or b is None else round(a - b, 2)


def _rate(c: Optional[Dict[str, int]]) -> Optional[float]:
    """Unrounded error rate (percent) from a counts dict {sub, del, ins, ref}."""
    if not c or not c.get("ref"):
        return None
    return 100.0 * (c.get("sub", 0) + c.get("del", 0) + c.get("ins", 0)) / c["ref"]


def _pooled_dwer(now: Dict[str, Any], base: Dict[str, Any]) -> Tuple[Optional[float], str]:
    """dWER for N2: from word counts when both sides have them (the durable form), else from rounded rates."""
    a, b = _rate(now.get("words")), _rate(base.get("words"))
    if a is not None and b is not None:
        return round(a - b, 4), "from counts"
    return _d(now.get("wer"), base.get("wer")), "from rounded rates"


def evaluate(s: Dict[str, Any], base: Dict[str, Any], noise_modes=NOISE_MODES, *,
             first_build: Optional[Dict[str, Any]] = None, set_baseline: bool = False,
             accepted: Optional[Dict[str, str]] = None) -> Gate:
    g = Gate()
    noise = s.get("noise") or {}
    # ---- B4.1 noise-only non-speech files
    for mode in noise_modes:
        ns = noise.get(mode)
        if not ns or not ns["noise_only"]["files"]:
            g.add(f"B4.1 noise-only ({mode})", NOT_RUN, "run run_noise_real.py --parts noise_only")
            continue
        no = ns["noise_only"]
        moved = no.get("relabelled_speech_bearing") or {}
        want = NONSPEECH_FILES - len(moved)
        ok = no["nonspeech_files"] == want and no["nonspeech_words"] == 0
        why = "".join(f"; {k} relabelled speech-bearing ({v['reason']})" for k, v in moved.items())
        g.add(f"B4.1 noise-only ({mode})", PASS if ok else FAIL,
              f"{no['nonspeech_words']} words on {no['nonspeech_files']}/{want} non-speech files{why}")
    # ---- B4.1 no-speech set
    nsp = s.get("nospeech") or {}
    for mode in noise_modes:
        v = nsp.get(mode)
        if not v or not v.get("clips"):
            g.add(f"B4.1 no-speech ({mode})", NOT_RUN, "run run_noise.py")
            continue
        ok = v["clips"] == NOSPEECH_CLIPS and v["words"] == 0 and v["speed"]["restorations"] == 0
        g.add(f"B4.1 no-speech ({mode})", PASS if ok else FAIL,
              f"{v['words']} words on {v['clips']}/{NOSPEECH_CLIPS} clips, "
              f"{v['speed']['restorations']} restorations")
        g.note(f"reversed speech ({mode})", f"{v['reversed_words']} words on {v['reversed_clips']} clips")
    # ---- B4.2-N windows: hard on the pinned grid, noise without speech; any other grid mode is report only
    grid_modes = list(dict.fromkeys([m for m in noise_modes if m == GRID_HARD_MODE] + list(noise)))
    bsb = (base or {}).get("b42_speech_bearing") or {}
    for mode in grid_modes:
        ns = noise.get(mode)
        allc = list((ns or {}).get("cells", {}).values())
        hard = mode == GRID_HARD_MODE
        cells = [c for c in allc if not _speech_bearing(c) and c.get("b42_limit") is not None]
        if not cells:
            if hard:
                g.add(f"B4.2-N windows ({mode})", NOT_RUN, "run run_noise_real.py --parts main,clean")
        else:
            bad = [f"{c['category']}@{c['snr']}dB: {c['invented']} > {c['b42_limit']}"
                   + (f" (+{c['untimed']} untimed)" if c["untimed"] else "")
                   for c in cells if not c["b42_pass"]]
            spans = sum(c.get("span_background_words") or 0 for c in cells)
            detail = "; ".join(bad) if bad else f"{len(cells)} category/SNR cells within limits"
            if spans:
                detail += f" ({spans} words in established speech spans counted as background)"
            if hard:
                g.add(f"B4.2-N windows ({mode})", FAIL if bad else PASS, detail)
            else:
                g.note(f"B4.2-N windows ({mode}, report only)", ("would fail: " if bad else "") + detail)
        # ---- B4.2-S background speech: report only until the baseline holds the counts, then a regression guard
        sb = [c for c in allc if _speech_bearing(c) and c["snr"] in (20, 10, 5)]
        if sb:
            counts = {f"{c['category']}/{c['snr']}": _bg_words(c) for c in sb}
            if hard and bsb:
                over = []
                for k, n in counts.items():
                    b = bsb.get(k)
                    lim = None if b is None else b + max(B42S_MIN_SLACK, B42S_REL_SLACK * b)
                    if lim is None or n > lim:
                        over.append(f"{k}: {n} > {'no baseline' if lim is None else f'{lim:g}'}")
                g.add(f"B4.2-S background ({mode})", FAIL if over else PASS,
                      "; ".join(over) if over else f"{len(counts)} cells within baseline + max(3, 10%)")
            else:
                g.note(f"B4.2-S background words per window ({mode}, report only)",
                       ", ".join(f"{c['category']}@{c['snr']}dB {_bg_words(c)} "
                                 f"({_fmt(c.get('background_per_window'))}/window"
                                 + (f", TV-voice share {_fmt(c.get('bsl_leak_rate'))}%" if c.get("bsl_leak_rate")
                                    is not None else "") + ")" for c in sb))
        elif hard and bsb:
            g.add(f"B4.2-S background ({mode})", NOT_RUN, "run run_noise_real.py --parts main,clean")
        for c in allc:
            if c["b43_bar"] is not None:
                g.note(f"B4.3 {c['category']}@{c['snr']}dB ({mode})",
                       f"+{c['increase']} vs bar +{c['b43_bar']}" + (" OVER" if c["b43_over"] else ""))
    for mode, kb in (s.get("kathbath") or {}).items():
        if kb and kb.get("n"):
            g.note(f"B4.5 Kathbath ({mode})",
                   ", ".join(f"{k} {v['wer']}" + (" experimental" if v["experimental"] else "")
                             for k, v in kb["groups"].items()) + f"; all {kb['pooled']['wer']}")
            _digit_note(g, f"Kathbath ({mode}) digit-free", kb.get("digit_free"),
                        ((base or {}).get("digit_free_ids") or {}).get(f"kathbath_{mode}"))
    # ---- B4.4 speed off
    blocks = [("noise " + m, (noise.get(m) or {}).get("speed")) for m in noise] + \
             [("no-speech " + m, v["speed"]) for m, v in nsp.items()] + \
             [("natural", s.get("natural_speed")), ("mucs", s.get("mucs_speed")),
              ("kathbath", s.get("kathbath_speed"))]
    blocks = [(n, b) for n, b in blocks if b and b.get("decodes_speed_off")]
    if not blocks:
        g.add("B4.4 speed off", NOT_RUN, "no speed-off decodes found")
    else:
        rest = sum(b["restorations"] for _, b in blocks)
        warn = sum(b["speed_warnings"] for _, b in blocks)
        dec = sum(b["decodes_speed_off"] for _, b in blocks)
        g.add("B4.4 speed off", PASS if rest == 0 and warn == 0 else FAIL,
              f"{rest} restorations, {warn} speed warnings in {dec} speed-off decodes")
    # ---- N1 / N2 natural
    nat = s.get("natural")
    bnat = (base or {}).get("natural") or {}
    for m, v in (s.get("natural_report") or {}).items():
        if v and v.get("n"):
            g.note(f"natural (mode {m}, report only)",
                   ", ".join(f"{k} {x['wer']}/{x['cer']}" for k, x in v["groups"].items()))
    if not nat or not nat.get("n"):
        g.add("N1 natural per language", NOT_RUN, f"run run_natural.py --modes {NATURAL_GATED_MODE}")
        g.add("N2 natural pooled Indian", NOT_RUN, f"run run_natural.py --modes {NATURAL_GATED_MODE}")
    elif nat.get("mode") != NATURAL_GATED_MODE:
        g.add("N1 natural per language", NOT_RUN, f"gated mode is {NATURAL_GATED_MODE}, not {nat.get('mode')}")
        g.add("N2 natural pooled Indian", NOT_RUN, f"gated mode is {NATURAL_GATED_MODE}, not {nat.get('mode')}")
    elif set_baseline:
        g.add("N1 natural per language", BASELINE_SET, f"{len(nat['groups'])} languages, mode {nat.get('mode')}")
        g.add("N2 natural pooled Indian", BASELINE_SET,
              f"pooled Indian WER {nat['pooled_indian']['wer']} / CER {nat['pooled_indian']['cer']}")
    else:
        bad, missing = [], []
        for lang, v in nat["groups"].items():
            b = bnat.get(lang)
            if not b:
                missing.append(lang)
                continue
            dw, dc = _d(v["wer"], b.get("wer")), _d(v["cer"], b.get("cer"))
            if dw is None or dc is None or dw > NAT_LANG_BAR or dc > NAT_LANG_BAR:
                bad.append(f"{lang} dWER {dw} dCER {dc}")
        if bad:
            g.add("N1 natural per language", FAIL, "; ".join(bad))
        elif missing:
            g.add("N1 natural per language", NO_BASE, f"no baseline for {missing}")
        else:
            g.add("N1 natural per language", PASS, f"{len(nat['groups'])} languages within +{NAT_LANG_BAR}")
        bp = (base or {}).get("natural_pooled_indian")
        if not bp or bp.get("wer") is None:
            g.add("N2 natural pooled Indian", NO_BASE,
                  f"pooled Indian WER now {nat['pooled_indian']['wer']}; set a baseline (--set-baseline)")
        else:
            dw, how = _pooled_dwer(nat["pooled_indian"], bp)
            g.add("N2 natural pooled Indian", PASS if dw is not None and dw <= NAT_POOLED_BAR else FAIL,
                  f"dWER {dw} {how} (now {nat['pooled_indian']['wer']}, baseline {bp['wer']})")
    if nat and nat.get("n"):
        pw = nat.get("pooled_indian_with_sd") or {}
        if pw.get("n"):
            g.note("natural pooled Indian with Sindhi (information)", f"WER {pw.get('wer')} / CER {pw.get('cer')}")
        _digit_note(g, "natural digit-free", nat.get("digit_free"),
                    ((base or {}).get("digit_free_ids") or {}).get("natural"))
    # ---- M1 MUCS
    mu = (s.get("mucs") or {}).get(MUCS_GATED_MODE)
    bm = ((base or {}).get("mucs") or {}).get(MUCS_GATED_MODE)
    if not mu or not mu.get("n"):
        g.add("M1 MUCS", NOT_RUN, "run run_mucs.py")
    elif set_baseline:
        g.add("M1 MUCS", BASELINE_SET, f"native WER {mu['wer']} ({mu['n']} clips)")
    elif not bm:
        g.add("M1 MUCS", NO_BASE, f"WER now {mu['wer']}")
    else:
        dw = _d(mu["wer"], bm["wer"])
        g.add("M1 MUCS", PASS if dw is not None and dw <= MUCS_BAR else FAIL,
              f"dWER {dw} (now {mu['wer']}, baseline {bm['wer']}, {mu['n']} clips)")
    for m, v in (s.get("mucs") or {}).items():
        if m != MUCS_GATED_MODE:
            g.note(f"MUCS ({m})", f"WER {v['wer']}; spelling method changed in the rebuild; "
                                  "not comparable to the first build")
    ej = s.get("edge_jitter")
    if ej:
        g.note("B5.1 edge jitter", f"mean WER spread {ej['mean_wer_spread']}, max {ej['max_wer_spread']} "
                                   f"over {ej['clips']} clips")
    sp = s.get("speed_given")
    if sp and sp.get("groups"):
        g.note("given speed (oracle; source/1x = no speed-up)",
               ", ".join(f"{k} {v['wer']}" for k, v in sp["groups"].items()))
    if first_build:
        g.sanity = sanity_rows(s, first_build, accepted or {})
    return g


def _speech_bearing(c: Dict[str, Any]) -> bool:
    return bool(c.get("speech_bearing", c.get("category") in SPEECH_BEARING))


def _bg_words(c: Dict[str, Any]) -> int:
    v = c.get("background_words")
    return int(v if v is not None else (c.get("invented") or 0))


def _digit_note(g: "Gate", name: str, df: Optional[Dict[str, Any]], base_ids: Optional[List[str]]) -> None:
    """Report-only digit-free line; says whether the clip ids are the ones the baseline fixed."""
    if not df:
        return
    per = ", ".join(f"{k} {v['wer']}/{v['cer']} on {df['clips_by_group'][k]['digit_free']} of "
                    f"{df['clips_by_group'][k]['all']} clips" for k, v in df["groups"].items())
    same = "" if base_ids is None else ("; same clip ids as the baseline" if list(base_ids) == df["ids"]
                                        else "; CLIP IDS DIFFER FROM THE BASELINE")
    g.note(name, per + same)


def _sanity(name: str, now: Optional[Dict[str, Any]], fb: Optional[Dict[str, Any]], *, cer: bool = True,
            never: bool = False) -> Optional[Dict[str, Any]]:
    if not now or not fb or now.get("wer") is None or fb.get("wer") is None:
        return None
    dw = _d(now["wer"], fb["wer"])
    dc = _d(now.get("cer"), fb.get("cer")) if cer else None
    flag = (not never) and (abs(dw) > SANITY_WER or (dc is not None and abs(dc) > SANITY_CER))
    return {"name": name, "wer": now["wer"], "cer": now.get("cer") if cer else None, "fb_wer": fb["wer"],
            "fb_cer": fb.get("cer") if cer else None, "dwer": dw, "dcer": dc, "flag": flag, "never_flag": never}


def sanity_rows(s: Dict[str, Any], fb: Dict[str, Any], accepted: Dict[str, str]) -> List[Dict[str, Any]]:
    """First-build comparison, both directions (a large improvement usually means the scorer changed)."""
    rows: List[Optional[Dict[str, Any]]] = []
    nat = s.get("natural") or {}
    if nat.get("mode") in ("pinned", "native"):  # both pin the language; native also forces native script
        for lang, v in nat.get("groups", {}).items():
            r = _sanity(f"natural {lang}", v, (fb.get("natural") or {}).get(lang), never=lang in SANITY_NEVER_FLAG)
            if r and lang == "hi" and nat.get("mode") == "native":
                r["note"] = "first-build hi was probably scored with default script settings"
            rows.append(r)
    rows.append(_sanity("MUCS native", (s.get("mucs") or {}).get(MUCS_GATED_MODE),
                        (fb.get("mucs") or {}).get(MUCS_GATED_MODE), cer=False))
    pinned = (s.get("noise") or {}).get("pinned") or {}
    rows.append(_sanity("clean pooled Indian", (pinned.get("clean") or {}).get("pooled_indian"),
                        fb.get("clean_pooled_indian")))
    kb = s.get("kathbath") or {}
    if (kb.get("native") or {}).get("n"):
        # the first build's native-script Kathbath figure (its default-script 20.7 / 5.5 had Roman-letter rows)
        rows.append(_sanity("Kathbath all (native)", kb["native"].get("pooled"), fb.get("kathbath_all_native")))
    elif (kb.get("pinned") or {}).get("n"):
        rows.append(_sanity("Kathbath all (pinned)", kb["pinned"].get("pooled"), fb.get("kathbath_all")))
    out = [r for r in rows if r]
    for r in out:
        if r["flag"] and r["name"] in accepted:
            r["accepted"] = accepted[r["name"]]
    return out


def baseline_from_summary(bs: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    nat = bs.get("natural")
    if nat:
        out["natural"] = {k: {"wer": v["wer"], "cer": v["cer"]} for k, v in nat["groups"].items()}
        pi = nat["pooled_indian"]
        out["natural_pooled_indian"] = {"wer": pi["wer"], "cer": pi["cer"]}
        if pi.get("words"):
            out["natural_pooled_indian"]["words"] = pi["words"]
    if bs.get("mucs"):
        out["mucs"] = {m: {"wer": v["wer"]} for m, v in bs["mucs"].items()}
    pinned = (bs.get("noise") or {}).get(GRID_HARD_MODE) or {}
    sb = _speech_bearing_counts(pinned)
    if sb:
        out["b42_speech_bearing"] = sb
    return out


def _speech_bearing_counts(grid: Dict[str, Any]) -> Dict[str, int]:
    """Per-cell background word counts (babble/neighbour/tv_music at 20/10/5 dB) for the B4.2-S guard."""
    return {f"{c['category']}/{c['snr']}": _bg_words(c) for c in (grid.get("cells") or {}).values()
            if _speech_bearing(c) and c["snr"] in (20, 10, 5)}


# ---------------------------------------------------------------- --set-baseline

def _counts(t: Dict[str, Any]) -> Dict[str, Any]:
    """Scores and counts only (no transcript text): clips, reference words/characters, errors, WER, CER."""
    w, c = t.get("words") or {}, t.get("chars") or {}
    werr = w.get("sub", 0) + w.get("del", 0) + w.get("ins", 0)
    cerr = c.get("sub", 0) + c.get("del", 0) + c.get("ins", 0)
    return {"clips": t.get("n"), "reference_words": w.get("ref"), "word_errors": werr if w else None,
            "reference_characters": c.get("ref"), "character_errors": cerr if c else None,
            "wer": t.get("wer"), "cer": t.get("cer"), "words": w or None, "chars": c or None,
            "failed_decodes": t.get("errors", 0)}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _git_head() -> Optional[str]:
    try:
        return subprocess.run(["git", "-C", str(MANIFEST_DIR), "rev-parse", "HEAD"], check=True,
                              capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def engine_provenance() -> Dict[str, Any]:
    """Model file sha256s (as pinned and checked by Sunbol's model manager) and the engine settings."""
    out: Dict[str, Any] = {"models": {}, "engine": {}}
    try:
        from sunbol import models
        from sunbol import transcriber as T
        from sunbol import xlit_model as X
        from sunbol.stt import whisper as W
    except Exception as e:  # pragma: no cover - sunbol not importable here
        out["engine"]["error"] = f"sunbol not importable: {e}"
        return out
    for mid in STT_MODELS:
        spec = models.spec(mid)
        out["models"][mid] = {"version": spec.version, "files": {f.name: f.sha256 for f in spec.files}}
    src = Path(W.__file__).read_text("utf-8")
    beam = re.search(r"beam_size=(\d+)", src)
    ctype = re.search(r'compute_type: str = "(\w+)"', src)
    out["engine"] = {
        "indicconformer_encoder": "assets/encoder.onnx (fp32; the only encoder file Sunbol loads)",
        "whisper_english_model": "whisper-large-v3-turbo",
        "whisper_beam_size": int(beam.group(1)) if beam else None,
        "whisper_compute_type": ctype.group(1) if ctype else None,
        "threads": "library default: min(4, CPU count)",
        "ENGLISH_GATE": T.ENGLISH_GATE,
        "LID_PRIORS": dict(T.LID_PRIORS),
        "LID_SPEECH_S": T.LID_SPEECH_S,
        "LID_TEMPERATURE": T.LID_TEMPERATURE,
        "RULE_MARGIN": X.RULE_MARGIN,
    }
    return out


def build_baseline(s: Dict[str, Any], results_dir: Optional[Path], run: str, commands: List[str],
                   decodes_out: Optional[Path]) -> Dict[str, Any]:
    nat = s.get("natural") or {}
    pinned = (s.get("noise") or {}).get("pinned") or {}
    kb = s.get("kathbath") or {}
    df_ids: Dict[str, List[str]] = {}
    df_counts: Dict[str, Any] = {}
    if (nat.get("digit_free") or {}).get("ids") is not None:
        df_ids["natural"] = nat["digit_free"]["ids"]
        df_counts["natural"] = {k: _counts(v) for k, v in nat["digit_free"]["groups"].items()}
        df_counts["natural_pooled_indian"] = _counts(nat["digit_free"]["pooled_indian"])
    for m, v in kb.items():
        if (v.get("digit_free") or {}).get("ids") is not None:
            df_ids[f"kathbath_{m}"] = v["digit_free"]["ids"]
            df_counts[f"kathbath_{m}"] = _counts(v["digit_free"]["pooled"])
    b: Dict[str, Any] = {
        "schema": 2,
        "note": ("Release-candidate baseline: the first full run on the RC commit. Scores and counts only, no "
                 "transcript text. Later runs are gated against it (N1, N2 from counts, M1). The per-row decode "
                 "files are kept outside git; their sha256 is below."),
        "rc_commit": _git_head(),
        "created": _dt.date.today().isoformat(),
        "natural_mode": nat.get("mode"),
        "natural": {k: _counts(v) for k, v in (nat.get("groups") or {}).items()},
        "natural_pooled_indian": _counts(nat["pooled_indian"]) if nat.get("pooled_indian") else None,
        "mucs": {m: _counts(v) for m, v in (s.get("mucs") or {}).items()},
        "clean_pooled_indian": _counts((pinned.get("clean") or {}).get("pooled_indian") or {})
        if (pinned.get("clean") or {}).get("pooled_indian") else None,
        "natural_pooled_indian_with_sd": _counts(nat["pooled_indian_with_sd"])
        if nat.get("pooled_indian_with_sd") else None,
        "kathbath": {m: _counts(v["pooled"]) for m, v in kb.items() if v.get("n")},
        # B4.2-S regression guard: background words per pinned-grid cell (babble, neighbour, tv_music)
        "b42_speech_bearing": _speech_bearing_counts(pinned),
        # report-only secondary numbers (F3): clips whose reference has no digit; later runs score these ids
        "digit_free_ids": df_ids,
        "digit_free": df_counts,
        "commands": list(commands),
        "decode_files": {},
    }
    b.update(engine_provenance())
    if results_dir is not None:
        for f in sorted(Path(results_dir).glob(f"*/{run}.jsonl")):
            name = f"{f.parent.name}/{f.name}"
            b["decode_files"][name] = _sha256(f)
            if decodes_out is not None:
                dst = Path(decodes_out) / f.parent.name / f.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, dst)
                if _sha256(dst) != b["decode_files"][name]:
                    raise SystemExit(f"gates: copy of {name} does not match its sha256")
    return b


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data-dir")
    p.add_argument("--summary", help="summary JSON from noise_tables.py (default: computed from results)")
    p.add_argument("--results-dir")
    p.add_argument("--run", default="current")
    p.add_argument("--baseline", default=str(BASELINE_RC), help="gate baseline (default: eval/data/baseline_rc.json)")
    p.add_argument("--baseline-summary", help="summary JSON of a baseline run (overrides --baseline)")
    p.add_argument("--first-build", default=str(FIRST_BUILD), help="first-build numbers for the sanity table")
    p.add_argument("--accepted-flags", help="JSON {flag name: written cause accepted} for resolved sanity flags")
    p.add_argument("--set-baseline", action="store_true",
                   help="mark N1/N2/M1 BASELINE SET and write the baseline (needs every hard bar to pass)")
    p.add_argument("--baseline-out", default=str(BASELINE_RC), help="where --set-baseline writes the baseline")
    p.add_argument("--decodes-out", help="with --set-baseline: copy the per-row decode files here (outside git)")
    p.add_argument("--command", action="append", default=[], help="with --set-baseline: an exact runner command")
    p.add_argument("--json", action="store_true", help="print the gate table as JSON")
    p.add_argument("--speech-spans", help="speech-bearing spans / relabelled noise-only files (evidence standard met)")
    a = p.parse_args(argv)
    rd: Optional[Path] = None
    if a.summary:
        s = read_json(Path(a.summary), {})
        if a.results_dir:
            rd = Path(a.results_dir)
    else:
        rd = Path(a.results_dir) if a.results_dir else data_dir(a.data_dir) / "results"
    base = baseline_from_summary(read_json(Path(a.baseline_summary), {})) if a.baseline_summary \
        else read_json(Path(a.baseline), {})
    if not a.summary:
        s = summarise(rd, a.run, speech_spans=Path(a.speech_spans) if a.speech_spans else None, baseline=base)
    fb = read_json(Path(a.first_build), {}) if a.first_build else {}
    accepted = read_json(Path(a.accepted_flags), {}) if a.accepted_flags else {}
    g = evaluate(s, base, first_build=fb, set_baseline=a.set_baseline, accepted=accepted)
    if a.json:
        print(json.dumps({"bars": [{"bar": b, "status": st, "detail": d} for b, st, d in g.rows],
                          "info": [{"bar": b, "detail": d} for b, d in g.info], "sanity": g.sanity,
                          "overall": g.overall}, ensure_ascii=False, indent=1))
    else:
        print(g.render())
    if a.set_baseline:
        hard = [st for b, st, _ in g.rows if not b.startswith(("N1", "N2", "M1"))]
        if any(st != PASS for st in hard) or any(st != BASELINE_SET for b, st, _ in g.rows if b.startswith(("N1", "N2", "M1"))):
            print("gates: baseline NOT written: every hard bar must PASS and N1/N2/M1 must have run", file=sys.stderr)
            return 1 if g.overall == FAIL else 2
        write_json(Path(a.baseline_out), build_baseline(s, rd, a.run, a.command,
                                                       Path(a.decodes_out) if a.decodes_out else None))
        print(f"gates: baseline written to {a.baseline_out}")
    return g.exit_code()


if __name__ == "__main__":
    sys.exit(main())
