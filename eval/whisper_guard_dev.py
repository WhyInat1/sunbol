"""Choose the Whisper no-speech guard on development data only (RC-1 ruling F7, Addenda 1, 2 and 4). Never reads an
evaluation clip.
Grid restricted to no_speech_max after the pass-C self-check failure (RC-1 ruling Addendum 4).

Data (--data-dir = the development data folder, e.g. sunbol-data/dev_b2): the dev non-speech set listed in
eval/data/dev_nospeech.json (every entry has role "selection" or "report_only"; Addendum 1 section 4) and FLEURS
en validation rows 1-50 in fleurs_val/en/.

Whisper decodes differently with and without timestamps (Addendum 2 3.1), so two guard-off passes are recorded,
each over every dev entry (selection and report-only) and the 50 speech clips, with the language pinned to en and
with auto-detect:
  A  timestamps on                                   (the production call with timestamps)
  B  timestamps off, no word alignment               (the production call with timestamps off)
  C  timestamps off, word alignment on: recorded by the first decode only (Addendum 2). Since Addendum 4 it is not
     a production path (Whisper never aligns words with timestamps off), the decode no longer records it, and
     selfcheck and sweep read a decode file that has it but never use it.
Each record holds what the transcriber saw: VAD probabilities, the language check, and per Whisper chunk every
segment's no_speech_prob, avg_logprob, text and word probabilities.

  decode     python -m eval.whisper_guard_dev decode --data-dir <dev> --out guard_dev.jsonl        (resumable)
  selfcheck  live guarded transcriber vs replay, byte for byte, for the settings given with --settings (each
             "no_speech_max,min_word_prob", "off" for off; only settings in the grid below), on 5 selection files
             and 5 speech clips, pinned en and auto, timestamps on and off; reports per comparison how many
             segments the guard dropped (live and replay). S2 (Addendum 4 1.4):
             python -m eval.whisper_guard_dev selfcheck --data-dir <dev> --decodes guard_dev.jsonl
                 --settings 0.5,off 0.7,off --out selfcheck_s2.json
             The first self-check (Addendum 2: (0.9, off), (off, 0.20), (0.7, 0.10)) is not run again.
  sweep      offline, no model; refuses to run unless every mismatch in the first self-check file has a pass-C key
             and the S2 file passes 80/80, both made from this exact decode file:
             python -m eval.whisper_guard_dev sweep --data-dir <dev> --decodes guard_dev.jsonl
                 --selfcheck whisper_guard_selfcheck.json --selfcheck-s2 selfcheck_s2.json
                 --md whisper_guard_dev.md --json whisper_guard_dev.json
  Grid: no_speech_max in {0.5, 0.6, 0.7, 0.8, 0.9, off} x min_word_prob in {off} (registered as {0.10, 0.20, 0.30,
  off}; restricted by Addendum 4).
  Replay source per combination: timestamps on -> A; timestamps off -> B.
  Guard-off baselines: A (timestamps on) and B (timestamps off).

Rule (pre-registered; fixed in this file before any decode):
  combinations = {pinned, auto} x {timestamps on, off} (four);
  qualifying   = 0 Whisper-written words on the selection set in all four combinations (IndicConformer-written words
                 are F10's and are only reported; report-only files never decide);
  increase     = the largest of the four dev-speech WER increases over the guard-off baseline, as an exact fraction
                 from integer edit and word counts (no float rounding);
  choose       = the qualifying setting with the smallest increase; equal fractions are ties -> fewest steps from
                 off (summed over both values), then the higher no_speech_max, then the lower min_word_prob;
  accept only if every one of the four increases is <= +0.5 points and no dev speech clip that had words with the
                 guard off loses all of them in any combination. If off already gives 0, no guard ships.
The tool prints the values; a person writes them into sunbol/transcriber.py with the dev-data comment.

F11: Whisper segment log-probability guard (RC-2 ruling 3.2; registered before any avg_logprob value was read)
  A whole Whisper segment is dropped when its avg_logprob is below min_avg_logprob. It works with timestamps on and
  off without word alignment, so the clean dev data needs no new decode: passes A and B above already hold avg_logprob
  per segment. no_speech_max and min_word_prob stay off.
  Data (no evaluation clip, ever): the selection set of dev_nospeech.json (report-only files reported, never used to
  choose); FLEURS en validation rows 1-50 clean (passes A and B of the decode file above); and a new noisy copy of the
  same 50 clips, each mixed at 10 dB SNR (active speech level over the RMS of the noise under it; eval.make_noise_set
  mix, speech at the start, noise cut to the clip's length) with one 30 s DKITCHEN or DLIVING window of the dev
  non-speech set, picked by stable_seed("rc3", "f11_noisy", clip id). The noisy manifest (sha256 of every file) is
  written by f11-mix before any noisy decode; f11-decode refuses a manifest that does not verify.
  f11-mix        python -m eval.whisper_guard_dev f11-mix --data-dir <dev> --out f11_noisy_manifest.json   (no model)
  f11-decode     python -m eval.whisper_guard_dev f11-decode --data-dir <dev> --noisy-manifest f11_noisy_manifest.json
                     --out f11_noisy_decodes.jsonl        (guard off; passes A and B; pinned en and auto: 200 decodes)
  f11-selfcheck  S3: live guarded transcriber vs replay, byte for byte, at min_avg_logprob -1.0 and -0.6, on the same
                 10 items as S2 (5 dev speech clips + 5 selection files), pinned en and auto, timestamps on and off
                 (80 comparisons). Any mismatch: the sweep refuses to run.
                 python -m eval.whisper_guard_dev f11-selfcheck --data-dir <dev> --decodes guard_dev.jsonl
                     --out selfcheck_s3.json
  f11-sweep      offline, no model; refuses unless every A and B segment record (clean and noisy) has a numeric
                 avg_logprob, the noisy manifest verifies, and S3 passed 80/80 on this exact clean decode file:
                 python -m eval.whisper_guard_dev f11-sweep --data-dir <dev> --decodes guard_dev.jsonl
                     --noisy-manifest f11_noisy_manifest.json --noisy-decodes f11_noisy_decodes.jsonl
                     --selfcheck-s3 selfcheck_s3.json --md whisper_guard_f11_dev.md --json whisper_guard_f11_dev.json
  Grid: min_avg_logprob in {-1.5, -1.2, -1.0, -0.8, -0.6, -0.4, off}.
  Rule: qualifies = 0 Whisper-written words on the selection set in all four combinations (pinned/auto x timestamps
        on/off); increase = the largest clean dev-speech WER increase over the four combinations, an exact fraction;
        choice = the qualifying value with the smallest increase; if several neighbouring grid values tie, the middle
        one, and with an even number the less aggressive of the middle two (tied values that are not grid neighbours:
        the least aggressive run of neighbours is used); accept only if the clean increase is <= +0.5 and the noisy
        increase <= +1.0 in every combination and no clean or noisy clip that had words with the guard off loses all of
        them; otherwise no guard (fail closed). If off already gives 0, no guard ships.
"""
from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ._io import MANIFEST_DIR, atomic_write_text, check_disk, data_dir, load_audio, read_json, read_jsonl, \
    sha256_file, stable_seed, write_wav
from .score import Counts, wer_counts, words

NO_SPEECH_MAX = (0.5, 0.6, 0.7, 0.8, 0.9, None)
MIN_WORD_PROB = (None,)  # registered (0.10, 0.20, 0.30, None); fixed off by RC-1 ruling Addendum 4
MAX_INCREASE = 0.5
MODES = {"pinned": "en", "auto": "auto"}
SPEECH_ROWS = range(1, 51)
SET_FILE = MANIFEST_DIR / "dev_nospeech.json"


def _strength(nsm: Optional[float], mwp: Optional[float]) -> int:
    a = 0 if nsm is None else len(NO_SPEECH_MAX) - 1 - list(NO_SPEECH_MAX).index(nsm)  # 0.9 -> 1 ... 0.5 -> 5
    b = 0 if mwp is None else list(MIN_WORD_PROB).index(mwp) + 1                       # 0.10 -> 1 ... 0.30 -> 3
    return a + b


ROLES = ("selection", "report_only")


def nonspeech_items(root: Path, set_file: Optional[Path] = None) -> List[Dict[str, Any]]:
    """The dev non-speech files with their role; refuses a set without roles (v1) or with an unknown role."""
    set_file = Path(set_file) if set_file else SET_FILE
    doc = read_json(set_file, None)
    if not doc or not doc.get("files"):
        raise SystemExit(f"{set_file} is missing: commit the dev non-speech set (v3) first")
    bad = sorted(rel for rel, e in doc["files"].items() if e.get("role") not in ROLES)
    if bad:
        raise SystemExit(f"{set_file}: entries without a selection/report_only role (v1 set?): {bad[:3]}")
    for key, role in (("selection_files", "selection"), ("report_only_files", "report_only")):
        if key in doc and sorted(doc[key]) != sorted(r for r, e in doc["files"].items() if e["role"] == role):
            raise SystemExit(f"{set_file}: {key} does not match the entries' role fields")
    return [{"id": rel, "set": "nonspeech", "role": doc["files"][rel]["role"], "path": str(root / rel), "ref": ""}
            for rel in sorted(doc["files"])]


def items(root: Path) -> List[Dict[str, Any]]:
    out = nonspeech_items(root)
    rows = {int(r["row"]): r for r in read_jsonl(root / "fleurs_val" / "en" / "meta.jsonl")}
    missing = [k for k in SPEECH_ROWS if k not in rows]
    if missing:
        raise SystemExit(f"FLEURS en validation rows {missing[:5]}... missing (eval.fetch_fleurs --split validation "
                         f"--rows 1-50 --langs en)")
    for k in SPEECH_ROWS:
        r = rows[k]
        if r.get("set", "validation") != "validation" or not str(r["path"]).startswith("fleurs_val/"):
            raise SystemExit(f"{r['path']} is not a validation row")
        out.append({"id": f"en_validation/{k:02d}", "set": "speech", "role": "speech", "path": str(root / r["path"]),
                    "ref": r["text"]})
    return out


# ---------------------------------------------------------------- recording wrappers (decode pass)
PASSES = {"A": {"timestamps": True}, "B": {"timestamps": False}}
PASS_C = "C"  # timestamps off + word alignment: in the first decode file only; read, never used (Addendum 4)
COMBOS = [(m, ts) for ts in (True, False) for m in MODES]  # (mode, timestamps)
FIRST_SELFCHECK_SETTINGS = ((0.9, None), (None, 0.20), (0.7, 0.10))  # Addendum 2; that run is not repeated
S2_SETTINGS = ((0.5, None), (0.7, None))  # Addendum 4 1.4
SELFCHECK_N = 5
S2_CHECKS = len(S2_SETTINGS) * len(COMBOS) * 2 * SELFCHECK_N  # 80


class _Rec:
    def __init__(self, inner, log: List[Any]):
        self._inner, self._log = inner, log

    def __getattr__(self, name):
        return getattr(self._inner, name)


class RecVad(_Rec):
    def probabilities(self, audio):
        p = self._inner.probabilities(audio)
        self._log.append([float(v) for v in np.asarray(p, dtype=np.float64)])
        return p


class RecLid(_Rec):
    def detect(self, audio):
        lang, p, allp = self._inner.detect(audio)
        self._log.append([lang, float(p), [[k, float(v)] for k, v in allp]])
        return lang, p, allp


class RecWhisper(_Rec):
    """Guard off: the production call for the pass's timestamps setting."""

    def transcribe_chunk(self, audio, language="en", timestamps=False, **_guard):
        out = self._inner.transcribe_chunk(audio, language, timestamps, min_word_prob=None)
        self._log.append(list(self._inner.last_segments))
        return out


def source_pass(timestamps: bool, mwp: Optional[float]) -> str:
    if mwp is not None and not timestamps:
        raise ValueError("min_word_prob with timestamps off is not a production path (RC-1 ruling Addendum 4)")
    return "A" if timestamps else "B"


def decode(root: Path, out: Path, max_minutes: float = 0, its: Optional[List[Dict[str, Any]]] = None) -> int:
    import time

    import sunbol
    from sunbol.transcriber import Transcriber

    base = sunbol.Transcriber()
    vad, en, lid = base._get_vad(), base._get_english(), base._get_lid()
    its = items(root) if its is None else its
    done = {r["key"] for r in read_jsonl(out)} if out.exists() else set()
    t_end = time.time() + max_minutes * 60 if max_minutes else None
    with open(out, "a", encoding="utf-8") as fh:
        for pas, cfg in PASSES.items():
            for it in its:
                for mode, lang in MODES.items():
                    key = f"{pas}|{mode}|{it['id']}"
                    if key in done:
                        continue
                    if t_end and time.time() > t_end:
                        return 3
                    logs = {"vad": [], "lid": [], "chunks": []}
                    tr = Transcriber(vad=RecVad(vad, logs["vad"]), english=RecWhisper(en, logs["chunks"]),
                                     lid=RecLid(lid, logs["lid"]))
                    tr._indic = base._indic  # share one loaded IndicConformer (not injected: readiness is real)
                    r = tr.transcribe(it["path"], language=lang, speed="off", timestamps=cfg["timestamps"])
                    base._indic = tr._indic
                    rec = dict(it, key=key, run=pas, mode=mode, timestamps=cfg["timestamps"], language=r.language,
                               hyp=r.text, words=r.words, engine=r.engine, warnings=[w["code"] for w in r.warnings],
                               **logs)
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
    return 0


# ---------------------------------------------------------------- replay (sweep pass, no model)
class _ReplayVad:
    name = "replay"

    def __init__(self, probs):
        self.probs = list(probs)

    def probabilities(self, audio):
        return np.asarray(self.probs.pop(0), dtype=np.float32)


class _ReplayLid:
    def __init__(self, calls):
        self.calls = list(calls)

    def detect(self, audio):
        lang, p, allp = self.calls.pop(0)
        return lang, p, [tuple(x) for x in allp]


class _ReplayWhisper:
    name = "whisper"
    max_chunk_s = 30.0

    def __init__(self, chunks, nsm, mwp, malp=None):
        self.chunks, self.nsm, self.mwp, self.malp = list(chunks), nsm, mwp, malp
        self.last_dropped = 0

    def transcribe_chunk(self, audio, language="en", timestamps=False, **_):
        from sunbol.stt.whisper import assemble_segments, keep_segment

        recs = self.chunks.pop(0)
        self.last_dropped = sum(1 for r in recs if not keep_segment(r, self.nsm, self.mwp, self.malp))
        return assemble_segments(recs, timestamps=timestamps, no_speech_max=self.nsm, min_word_prob=self.mwp,
                                 min_avg_logprob=self.malp)


class _NeverIndic:
    """Stands in for IndicConformer during replay; only English-routed decodes are replayed."""
    name = "indicconformer"
    max_chunk_s = 25.0
    frame_s = 0.08

    def logits(self, audio):
        raise AssertionError("replay must not reach the Indian-language engine")


def replay_result(rec: Dict[str, Any], nsm, mwp, malp=None):
    from sunbol.transcriber import Transcriber

    tr = Transcriber(vad=_ReplayVad(rec["vad"]), english=_ReplayWhisper(rec["chunks"], nsm, mwp, malp),
                     lid=_ReplayLid(rec["lid"]), indic=_NeverIndic())
    return tr.transcribe(rec["path"], language=MODES[rec["mode"]], speed="off", timestamps=rec["timestamps"])


def replay(rec: Dict[str, Any], nsm, mwp, malp=None) -> str:
    return replay_result(rec, nsm, mwp, malp).text


def _whisper(r: Dict[str, Any]) -> bool:
    return r.get("engine") == "whisper"


def _pts(c: Counts) -> Fraction:
    """WER in points as an exact fraction."""
    return Fraction(100 * c.edits, c.ref) if c.ref else Fraction(0)


def _f(x: Fraction) -> float:
    return float(x)


def sweep(recs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    grid = sorted(((a, b) for a in NO_SPEECH_MAX for b in MIN_WORD_PROB), key=lambda g: _strength(*g))
    unused_c = sum(1 for r in recs if r.get("run") == PASS_C)
    recs = [r for r in recs if r.get("run") in PASSES]  # pass C is never used (Addendum 4)
    by_run: Dict[str, List[Dict[str, Any]]] = {p: [r for r in recs if r.get("run") == p] for p in PASSES}
    for r in recs:  # replay fidelity, every pass: with the guard off the replay must give the recorded text
        if _whisper(r) and replay(r, None, None) != r["hyp"]:
            raise SystemExit(f"replay of {r['key']} with the guard off does not reproduce the recorded text")
    base_wer: Dict[Tuple[str, bool], Counts] = {}
    base_has: Dict[Tuple[str, bool, str], bool] = {}
    for mode, ts in COMBOS:
        c = Counts()
        for r in by_run[source_pass(ts, None)]:
            if r["set"] == "speech" and r["mode"] == mode:
                c = c + wer_counts(r["ref"], r["hyp"], "en")
                base_has[(mode, ts, r["id"])] = bool(words(r["hyp"], "en"))
        base_wer[(mode, ts)] = c
    rows = []
    for nsm, mwp in grid:
        combos = {}
        lost: List[str] = []
        for mode, ts in COMBOS:
            rs = [r for r in by_run[source_pass(ts, mwp)] if r["mode"] == mode]
            hyps = {r["id"]: (replay(r, nsm, mwp) if _whisper(r) else r["hyp"]) for r in rs}
            c = Counts()
            for r in rs:
                if r["set"] != "speech":
                    continue
                c = c + wer_counts(r["ref"], hyps[r["id"]], "en")
                if base_has.get((mode, ts, r["id"])) and not words(hyps[r["id"]], "en"):
                    lost.append(f"{mode}|{'ts' if ts else 'nots'}|{r['id']}")

            def wc(role, whisper):
                return sum(len(words(hyps[r["id"]], "en" if _whisper(r) else r.get("language") or ""))
                           for r in rs if r.get("role") == role and _whisper(r) == whisper)
            combos[f"{mode}/{'ts_on' if ts else 'ts_off'}"] = {
                "selection_whisper_words": wc("selection", True), "selection_indic_words": wc("selection", False),
                "report_only_whisper_words": wc("report_only", True), "report_only_indic_words": wc("report_only", False),
                "wer": _pts(c), "increase": _pts(c) - _pts(base_wer[(mode, ts)]), "source_pass": source_pass(ts, mwp)}
        rows.append({"no_speech_max": nsm, "min_word_prob": mwp, "strength": _strength(nsm, mwp), "combos": combos,
                     "selection_whisper_words": sum(v["selection_whisper_words"] for v in combos.values()),
                     "max_increase": max(v["increase"] for v in combos.values()),
                     "speech_clips_losing_all_words": lost})
    off_row = rows[0]
    no_guard_needed = off_row["selection_whisper_words"] == 0
    qual = [r for r in rows if all(v["selection_whisper_words"] == 0 for v in r["combos"].values())]
    qual.sort(key=lambda r: (r["max_increase"], r["strength"],
                             -(r["no_speech_max"] if r["no_speech_max"] is not None else 2.0),
                             r["min_word_prob"] if r["min_word_prob"] is not None else -1.0))
    chosen = None if no_guard_needed or not qual else qual[0]
    accepted = bool(chosen and all(v["increase"] <= Fraction(MAX_INCREASE) for v in chosen["combos"].values())
                    and not chosen["speech_clips_losing_all_words"])
    return {"rows": rows, "chosen": chosen, "accepted": accepted, "no_guard_needed": no_guard_needed,
            "decodes": {p: len(v) for p, v in by_run.items()}, "pass_c_records_not_used": unused_c,
            "result": ({"WHISPER_NO_SPEECH_MAX": chosen["no_speech_max"], "WHISPER_MIN_WORD_PROB": chosen["min_word_prob"]}
                       if accepted else {"WHISPER_NO_SPEECH_MAX": None, "WHISPER_MIN_WORD_PROB": None})}


def _jsonable(x):
    if isinstance(x, Fraction):
        return {"value": float(x), "fraction": f"{x.numerator}/{x.denominator}"}
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def render(s: Dict[str, Any]) -> str:
    def f(x):
        return "off" if x is None else f"{x:g}"
    out = ["# Whisper no-speech guard: development sweep (RC-1 ruling F7, Addenda 1, 2 and 4)", "",
           f"Recorded decodes per pass: {json.dumps(s['decodes'])} (A timestamps on; B off, no alignment). Pass-C "
           f"records in the decode file, not used: {s.get('pass_c_records_not_used', 0)}. Grid restricted to "
           "no_speech_max (min_word_prob off). Guard off when recorded; every setting replayed offline through the "
           "shipped guard code from the pass production would run. Only Whisper-written words on the selection set "
           "decide; increases are exact fractions, shown rounded.", "",
           "| no_speech_max | min_word_prob | combination | source pass | selection: Whisper words | selection: "
           "IndicConformer words (F10's) | report-only: Whisper / IndicConformer | WER | increase |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in s["rows"]:
        for name, v in r["combos"].items():
            out.append(f"| {f(r['no_speech_max'])} | {f(r['min_word_prob'])} | {name} | {v['source_pass']} | "
                       f"{v['selection_whisper_words']} | {v['selection_indic_words']} | "
                       f"{v['report_only_whisper_words']} / {v['report_only_indic_words']} | {_f(v['wer']):.2f} | "
                       f"{_f(v['increase']):+.3f} |")
        if r["speech_clips_losing_all_words"]:
            out.append(f"| {f(r['no_speech_max'])} | {f(r['min_word_prob'])} | clips losing all words: "
                       f"{', '.join(r['speech_clips_losing_all_words'])} | | | | | | |")
    out.append("")
    c = s["chosen"]
    if s["no_guard_needed"]:
        out.append("The guard off already gives 0 Whisper-written words on the selection set in all four "
                   "combinations. Result: no guard.")
    elif c is None:
        out.append("No setting gives 0 Whisper-written words on the selection set in all four combinations. "
                   "Result: no guard.")
    else:
        inc = ", ".join(f"{k} {_f(v['increase']):+.3f}" for k, v in c["combos"].items())
        out.append(f"Best qualifying setting: no_speech_max {f(c['no_speech_max'])}, min_word_prob "
                   f"{f(c['min_word_prob'])}; increases {inc}; clips losing all words: "
                   f"{len(c['speech_clips_losing_all_words'])}.")
        out.append("ACCEPTED (every increase <= +0.5, no clip loses all its words)." if s["accepted"]
                   else "NOT ACCEPTED: the acceptance rule fails. Result: no guard.")
    out += ["", "Values for sunbol/transcriber.py: " + json.dumps(s["result"]), ""]
    return "\n".join(out)


# ---------------------------------------------------------------- live vs replay self-check
def _canon(text: str, words_: Any) -> str:
    return json.dumps([text, words_], ensure_ascii=False, sort_keys=True)


def selfcheck_items(recs: Sequence[Dict[str, Any]]) -> List[str]:
    """Fixed before any decode: 5 selection files and 5 speech clips, evenly spaced in sorted id order."""
    sel = sorted({r["id"] for r in recs if r["set"] == "nonspeech" and r.get("role") == "selection"})
    sp = sorted({r["id"] for r in recs if r["set"] == "speech"})
    pick = lambda xs: [xs[i * len(xs) // SELFCHECK_N] for i in range(SELFCHECK_N)] if len(xs) >= SELFCHECK_N else xs  # noqa
    return pick(sel) + pick(sp)


def _dropped(result) -> int:
    """Segments the guard dropped in one transcription (from the unsure_output_dropped warning)."""
    return sum(int(w.get("dropped", 0)) for w in result.warnings if w.get("code") == "unsure_output_dropped")


def check_settings(settings: Sequence[Tuple[Optional[float], Optional[float]]]):
    """Self-check settings must be distinct and in the (restricted) grid."""
    settings = tuple((a, b) for a, b in settings)
    if not settings or len(set(settings)) != len(settings):
        raise SystemExit("selfcheck needs one or more distinct settings")
    bad = [x for x in settings if x[0] not in NO_SPEECH_MAX or x[1] not in MIN_WORD_PROB]
    if bad:
        raise SystemExit(f"settings outside the grid (min_word_prob is fixed off, RC-1 ruling Addendum 4): {bad}")
    return settings


def parse_setting(text: str) -> Tuple[Optional[float], Optional[float]]:
    """'0.5,off' -> (0.5, None)."""
    parts = [x.strip() for x in text.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"{text!r}: expected no_speech_max,min_word_prob (e.g. 0.5,off)")
    try:
        return tuple(None if x == "off" else float(x) for x in parts)  # type: ignore[return-value]
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: each value is a number or off") from None


def selfcheck(recs: Sequence[Dict[str, Any]], live_fn, settings) -> Dict[str, Any]:
    """live_fn(rec, nsm, mwp) -> (text, words[, dropped]) from the live guarded transcriber; compared with the replay.

    Only text and words decide; the dropped-segment counts (live and replay) are reported per comparison.
    """
    settings = check_settings(settings)
    guards = [([nsm, mwp], nsm, mwp, None) for nsm, mwp in settings]
    return _selfcheck_core(recs, guards, lambda r, nsm, mwp, _malp: live_fn(r, nsm, mwp))


def _selfcheck_core(recs: Sequence[Dict[str, Any]], guards, live) -> Dict[str, Any]:
    """guards: (label, no_speech_max, min_word_prob, min_avg_logprob) per setting; live(rec, nsm, mwp, malp)."""
    recs = [r for r in recs if r.get("run") in PASSES]  # pass C is never used (Addendum 4)
    ids = set(selfcheck_items(recs))
    checked, bad, comps = 0, [], []
    for label, nsm, mwp, malp in guards:
        for mode, ts in COMBOS:
            for r in recs:
                if r["id"] not in ids or r["mode"] != mode or r.get("run") != source_pass(ts, mwp):
                    continue
                rr = replay_result(r, nsm, mwp, malp) if _whisper(r) else None
                rep = _canon(rr.text, rr.words) if rr is not None else _canon(r["hyp"], r.get("words"))
                out = live(r, nsm, mwp, malp)
                live_c = _canon(out[0], out[1])
                checked += 1
                comps.append({"key": r["key"], "setting": list(label), "match": live_c == rep,
                              "live_dropped": out[2] if len(out) > 2 else None,
                              "replay_dropped": _dropped(rr) if rr is not None else None})
                if live_c != rep:
                    bad.append({"key": r["key"], "setting": list(label), "live": live_c[:300], "replay": rep[:300]})
    return {"settings": [list(g[0]) for g in guards], "checked": checked, "mismatches": bad,
            "pass": checked > 0 and not bad, "items": sorted(ids), "comparisons": comps}


def sweep_preconditions(first: Optional[Dict[str, Any]], s2: Optional[Dict[str, Any]], decodes_sha: str) -> None:
    """Addendum 4 1.4: the sweep may run only when every mismatch of the first self-check has a pass-C key and S2
    passes 80/80 on the same 10 items, both made from this exact decode file."""
    if not first or not first.get("checked") or first.get("decodes_sha256") != decodes_sha:
        raise SystemExit("the sweep needs the first self-check file of this exact decode file (--selfcheck)")
    not_c = [m.get("key") for m in first.get("mismatches", []) if not str(m.get("key", "")).startswith(PASS_C + "|")]
    if not_c:
        raise SystemExit(f"the first self-check has mismatches outside pass C: {not_c[:5]}; the sweep is not valid")
    if not s2 or s2.get("decodes_sha256") != decodes_sha:
        raise SystemExit("the sweep needs the S2 self-check file of this exact decode file (--selfcheck-s2)")
    if [tuple(x) for x in s2.get("settings") or []] != list(S2_SETTINGS):
        raise SystemExit(f"the S2 file must check exactly {list(S2_SETTINGS)}")
    if not (s2.get("pass") is True and s2.get("checked") == S2_CHECKS and not s2.get("mismatches")):
        raise SystemExit(f"S2 did not pass {S2_CHECKS}/{S2_CHECKS}: the sweep is not valid")
    if sorted(s2.get("items") or []) != sorted(first.get("items") or []):
        raise SystemExit("S2 did not check the same items as the first self-check")


def _live(root: Path):
    import sunbol
    from sunbol import transcriber as T

    tr = sunbol.Transcriber()

    def fn(rec, nsm, mwp):
        old = (T.WHISPER_NO_SPEECH_MAX, T.WHISPER_MIN_WORD_PROB)
        T.WHISPER_NO_SPEECH_MAX, T.WHISPER_MIN_WORD_PROB = nsm, mwp
        try:
            r = tr.transcribe(rec["path"], language=MODES[rec["mode"]], speed="off", timestamps=rec["timestamps"])
        finally:
            T.WHISPER_NO_SPEECH_MAX, T.WHISPER_MIN_WORD_PROB = old
        return r.text, r.words, _dropped(r)
    return fn


# ---------------------------------------------------------------- F11: segment avg_logprob guard (RC-2 ruling 3.2)
F11_DISCLOSURE = ("Designed after the RC-2 eval showed Whisper words on noise. The designer had seen eval word "
                  "probability 0.041 ('Thank') and IndicConformer confidences 0.672/0.835, but no eval or "
                  "selection-set avg_logprob. Grid and rule fixed in the RC-2 ruling before any such value was read.")
MIN_AVG_LOGPROB = (-1.5, -1.2, -1.0, -0.8, -0.6, -0.4, None)  # least to most aggressive, then off
F11_MAX_CLEAN = Fraction(1, 2)   # +0.5 WER points, every combination
F11_MAX_NOISY = Fraction(1)      # +1.0 WER points, every combination
F11_ENVS = ("DKITCHEN", "DLIVING")
F11_SNR_DB = 10.0
F11_NOISY_DIR = "f11_noisy"
F11_NOISY_PREFIX = "noisy/"
S3_SETTINGS = (-1.0, -0.6)
S3_CHECKS = len(S3_SETTINGS) * len(COMBOS) * 2 * SELFCHECK_N  # 80


def f11_windows(set_file: Optional[Path] = None) -> List[Tuple[str, Dict[str, Any]]]:
    """The 30 s DKITCHEN and DLIVING windows of the dev non-speech set, in a fixed order (env, window)."""
    set_file = Path(set_file) if set_file else SET_FILE
    doc = read_json(set_file, None) or {}
    wins = [(rel, e) for rel, e in (doc.get("files") or {}).items()
            if e.get("source") == "demand" and e.get("env") in F11_ENVS]
    if not wins:
        raise SystemExit(f"{set_file}: no DKITCHEN or DLIVING windows")
    return sorted(wins, key=lambda x: (F11_ENVS.index(x[1]["env"]), int(x[1]["window"]), x[0]))


def f11_pick_window(clip_id: str, windows: Sequence[Tuple[str, Dict[str, Any]]]) -> Tuple[str, Dict[str, Any], int]:
    seed = stable_seed("rc3", "f11_noisy", clip_id)
    return windows[seed % len(windows)][0], windows[seed % len(windows)][1], seed


def _speech_rows(root: Path) -> Dict[int, Dict[str, Any]]:
    rows = {int(r["row"]): r for r in read_jsonl(root / "fleurs_val" / "en" / "meta.jsonl")}
    missing = [k for k in SPEECH_ROWS if k not in rows]
    if missing:
        raise SystemExit(f"FLEURS en validation rows {missing[:5]}... missing")
    return rows


def f11_mix(root: Path, manifest: Path, set_file: Optional[Path] = None) -> Dict[str, Any]:
    """Build the noisy dev speech set and its manifest (no model). Refuses to overwrite a manifest."""
    from .make_noise_set import measured_snr, mix

    if Path(manifest).exists():
        raise SystemExit(f"{manifest} exists: the noisy manifest is written once, before any decode")
    check_disk(root, 64 * 1024 ** 2)
    set_file = Path(set_file) if set_file else SET_FILE
    windows = f11_windows(set_file)
    rows = _speech_rows(root)
    files = []
    for k in SPEECH_ROWS:
        r, clip = rows[k], f"en_validation/{k:02d}"
        sp_path = root / r["path"]
        if r.get("sha256") and sha256_file(sp_path) != r["sha256"]:
            raise SystemExit(f"{r['path']}: sha256 does not match meta.jsonl")
        rel, win, seed = f11_pick_window(clip, windows)
        if sha256_file(root / rel) != win["sha256"]:
            raise SystemExit(f"{rel}: sha256 does not match {set_file.name}")
        speech, noise = load_audio(sp_path), load_audio(root / rel)
        if len(speech) > len(noise):
            raise SystemExit(f"{clip} ({len(speech)} samples) is longer than its noise window {rel}")
        mixed, info = mix(speech, noise[:len(speech)], F11_SNR_DB, 0)
        out_rel = f"{F11_NOISY_DIR}/en_validation_{k:02d}.wav"
        sha = write_wav(root / out_rel, mixed)
        files.append({"id": F11_NOISY_PREFIX + clip, "clip": clip, "path": out_rel, "sha256": sha,
                      "speech": r["path"], "speech_sha256": sha256_file(sp_path), "noise": rel,
                      "noise_sha256": win["sha256"], "env": win["env"], "window": int(win["window"]), "seed": seed,
                      "snr_db": F11_SNR_DB, "measured_snr_db": round(float(measured_snr(mixed, speech, 0,
                                                                                          info["scale"])), 3),
                      "gain": info["gain"], "scale": info["scale"], "seconds": round(len(speech) / 16000, 3)})
    doc = {"what": "F11 noisy dev speech: FLEURS en validation rows 1-50 at 10 dB SNR (RC-2 ruling 3.2)",
           "rule": 'window = f11_windows()[stable_seed("rc3", "f11_noisy", clip) % len]; speech at 0; noise cut '
                   'to the clip length; eval.make_noise_set.mix', "snr_db": F11_SNR_DB, "envs": list(F11_ENVS),
           "set_file": set_file.name, "set_file_sha256": sha256_file(set_file), "files": files}
    atomic_write_text(Path(manifest), json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    return doc


def f11_noisy_items(root: Path, manifest: Path, set_file: Optional[Path] = None) -> List[Dict[str, Any]]:
    """The noisy items, after checking the manifest against the rule and every file's sha256."""
    doc = read_json(Path(manifest), None)
    if not doc or not doc.get("files"):
        raise SystemExit(f"{manifest}: no noisy manifest (run f11-mix first)")
    windows = f11_windows(set_file)
    rows = _speech_rows(root)
    by = {e["clip"]: e for e in doc["files"]}
    want = [f"en_validation/{k:02d}" for k in SPEECH_ROWS]
    if sorted(by) != want or len(doc["files"]) != len(want):
        raise SystemExit(f"{manifest}: must list FLEURS en validation rows 1-50 once each")
    out = []
    for k, clip in zip(SPEECH_ROWS, want):
        e = by[clip]
        rel, win, _seed = f11_pick_window(clip, windows)
        if e.get("noise") != rel or e.get("noise_sha256") != win["sha256"] or e.get("snr_db") != F11_SNR_DB:
            raise SystemExit(f"{manifest}: {clip} does not follow the registered window/SNR rule")
        if e.get("speech") != rows[k]["path"] or e.get("id") != F11_NOISY_PREFIX + clip:
            raise SystemExit(f"{manifest}: {clip} names the wrong speech file or id")
        if sha256_file(root / e["path"]) != e["sha256"]:
            raise SystemExit(f"{e['path']}: sha256 does not match the noisy manifest")
        out.append({"id": e["id"], "set": "noisy", "role": "noisy", "path": str(root / e["path"]),
                    "ref": rows[k]["text"]})
    return out


def f11_check_avg_logprob(recs: Sequence[Dict[str, Any]]) -> int:
    """Every Whisper segment record of passes A and B must carry a numeric avg_logprob. Returns segments checked."""
    import math

    n, bad = 0, []
    for r in recs:
        if r.get("run") not in PASSES or not _whisper(r):
            continue
        for chunk in r.get("chunks") or []:
            for sg in chunk:
                v = sg.get("avg_logprob")
                n += 1
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                    bad.append(r["key"])
    if bad:
        raise SystemExit(f"segments without a numeric avg_logprob in {len(set(bad))} records, e.g. {bad[:3]}: "
                         f"a fresh guard-off decode is needed first")
    return n


def f11_pick(tied: Sequence[float]) -> float:
    """Margin rule: among tied grid values, the middle of a run of neighbours; even -> the less aggressive middle."""
    order = [v for v in MIN_AVG_LOGPROB if v is not None]
    idx = sorted(order.index(v) for v in tied)
    runs: List[List[int]] = []
    for i in idx:
        if runs and i == runs[-1][-1] + 1:
            runs[-1].append(i)
        else:
            runs.append([i])
    run = runs[0]  # not neighbours: the least aggressive run
    return order[run[(len(run) - 1) // 2]]


def _f11_counts(rs, hyps, set_name):
    c, has = Counts(), {}
    for r in rs:
        if r["set"] == set_name:
            c = c + wer_counts(r["ref"], hyps[r["id"]], "en")
            has[r["id"]] = bool(words(hyps[r["id"]], "en"))
    return c, has


def f11_sweep(clean: Sequence[Dict[str, Any]], noisy: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    clean = [r for r in clean if r.get("run") in PASSES]  # pass C is never used
    noisy = [r for r in noisy if r.get("run") in PASSES]
    segs = f11_check_avg_logprob(clean) + f11_check_avg_logprob(noisy)
    for r in list(clean) + list(noisy):  # replay fidelity with the guard off
        if _whisper(r) and replay(r, None, None, None) != r["hyp"]:
            raise SystemExit(f"replay of {r['key']} with the guard off does not reproduce the recorded text")
    run_of = {(m, ts): source_pass(ts, None) for m, ts in COMBOS}

    def hyps_for(rs, malp):
        return {r["id"]: (replay(r, None, None, malp) if _whisper(r) else r["hyp"]) for r in rs}

    rows = []
    base: Dict[Tuple[str, bool], Dict[str, Any]] = {}
    for malp in (None,) + tuple(v for v in MIN_AVG_LOGPROB if v is not None):
        combos, lost = {}, []
        for mode, ts in COMBOS:
            cr = [r for r in clean if r["run"] == run_of[(mode, ts)] and r["mode"] == mode]
            nr = [r for r in noisy if r["run"] == run_of[(mode, ts)] and r["mode"] == mode]
            ch, nh = hyps_for(cr, malp), hyps_for(nr, malp)
            cc, chas = _f11_counts(cr, ch, "speech")
            nc, nhas = _f11_counts(nr, nh, "noisy")
            if malp is None:
                base[(mode, ts)] = {"clean": cc, "noisy": nc, "chas": chas, "nhas": nhas}
            b = base[(mode, ts)]
            tag = f"{mode}|{'ts' if ts else 'nots'}"
            lost += [f"clean|{tag}|{i}" for i, h in chas.items() if b["chas"].get(i) and not h]
            lost += [f"noisy|{tag}|{i}" for i, h in nhas.items() if b["nhas"].get(i) and not h]

            def wc(role, whisper):
                return sum(len(words(ch[r["id"]], "en" if _whisper(r) else r.get("language") or ""))
                           for r in cr if r.get("role") == role and _whisper(r) == whisper)
            combos[f"{mode}/{'ts_on' if ts else 'ts_off'}"] = {
                "selection_whisper_words": wc("selection", True), "selection_indic_words": wc("selection", False),
                "report_only_whisper_words": wc("report_only", True), "report_only_indic_words": wc("report_only", False),
                "clean_wer": _pts(cc), "clean_increase": _pts(cc) - _pts(b["clean"]),
                "noisy_wer": _pts(nc), "noisy_increase": _pts(nc) - _pts(b["noisy"]), "source_pass": run_of[(mode, ts)]}
        rows.append({"min_avg_logprob": malp, "combos": combos,
                     "selection_whisper_words": sum(v["selection_whisper_words"] for v in combos.values()),
                     "max_clean_increase": max(v["clean_increase"] for v in combos.values()),
                     "max_noisy_increase": max(v["noisy_increase"] for v in combos.values()),
                     "clips_losing_all_words": lost})
    off_row = rows[0]
    no_guard_needed = all(v["selection_whisper_words"] == 0 for v in off_row["combos"].values())
    qual = [r for r in rows[1:] if all(v["selection_whisper_words"] == 0 for v in r["combos"].values())]
    chosen, tied = None, []
    if qual and not no_guard_needed:
        best = min(r["max_clean_increase"] for r in qual)
        tied = [r["min_avg_logprob"] for r in qual if r["max_clean_increase"] == best]
        pick = f11_pick(tied)
        chosen = [r for r in qual if r["min_avg_logprob"] == pick][0]
    accepted = bool(chosen and all(v["clean_increase"] <= F11_MAX_CLEAN and v["noisy_increase"] <= F11_MAX_NOISY
                                   for v in chosen["combos"].values()) and not chosen["clips_losing_all_words"])
    return {"rows": rows, "chosen": chosen, "tied": tied, "accepted": accepted, "no_guard_needed": no_guard_needed,
            "decodes": {"clean": {p: sum(1 for r in clean if r["run"] == p) for p in PASSES},
                        "noisy": {p: sum(1 for r in noisy if r["run"] == p) for p in PASSES}},
            "segments_with_avg_logprob": segs,
            "result": {"WHISPER_MIN_AVG_LOGPROB": chosen["min_avg_logprob"] if accepted else None}}


def f11_render(s: Dict[str, Any]) -> str:
    def f(x):
        return "off" if x is None else f"{x:g}"
    out = ["# Whisper segment log-probability guard (F11): development sweep (RC-2 ruling 3.2)", "",
           F11_DISCLOSURE, "",
           f"Recorded decodes: clean {json.dumps(s['decodes']['clean'])}, noisy {json.dumps(s['decodes']['noisy'])} "
           "(A timestamps on; B off, no word alignment). Guard off when recorded; every value replayed offline through "
           "the shipped guard code from the pass production would run. Only Whisper-written words on the selection "
           f"set decide. {s['segments_with_avg_logprob']} segment records checked for a numeric avg_logprob. "
           "Increases are exact fractions, shown rounded.", "",
           "| min_avg_logprob | combination | source pass | selection: Whisper words | selection: IndicConformer "
           "words | report-only: Whisper / IndicConformer | clean WER | clean increase | noisy WER | noisy increase |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in s["rows"]:
        for name, v in r["combos"].items():
            out.append(f"| {f(r['min_avg_logprob'])} | {name} | {v['source_pass']} | {v['selection_whisper_words']} | "
                       f"{v['selection_indic_words']} | {v['report_only_whisper_words']} / "
                       f"{v['report_only_indic_words']} | {_f(v['clean_wer']):.2f} | {_f(v['clean_increase']):+.3f} | "
                       f"{_f(v['noisy_wer']):.2f} | {_f(v['noisy_increase']):+.3f} |")
        if r["clips_losing_all_words"]:
            out.append(f"| {f(r['min_avg_logprob'])} | clips losing all words: "
                       f"{', '.join(r['clips_losing_all_words'])} | | | | | | | | |")
    out.append("")
    c = s["chosen"]
    if s["no_guard_needed"]:
        out.append("The guard off already gives 0 Whisper-written words on the selection set in all four "
                   "combinations. Result: no guard.")
    elif c is None:
        out.append("No value gives 0 Whisper-written words on the selection set in all four combinations. "
                   "Result: no guard.")
    else:
        inc = ", ".join(f"{k} clean {_f(v['clean_increase']):+.3f} / noisy {_f(v['noisy_increase']):+.3f}"
                        for k, v in c["combos"].items())
        out.append(f"Tied at the smallest clean increase: {', '.join(f(x) for x in s['tied'])}. Chosen by the margin "
                   f"rule: min_avg_logprob {f(c['min_avg_logprob'])}; {inc}; clips losing all words: "
                   f"{len(c['clips_losing_all_words'])}.")
        out.append("ACCEPTED (clean <= +0.5 and noisy <= +1.0 in every combination, no clip loses all its words)."
                   if s["accepted"] else "NOT ACCEPTED: the acceptance rule fails. Result: no guard.")
    out += ["", "Value for sunbol/transcriber.py: " + json.dumps(s["result"]), ""]
    return "\n".join(out)


def f11_check_settings(settings: Sequence[float]) -> Tuple[float, ...]:
    settings = tuple(settings)
    if not settings or len(set(settings)) != len(settings) or any(v not in MIN_AVG_LOGPROB or v is None
                                                                   for v in settings):
        raise SystemExit(f"f11 self-check settings must be distinct grid values: {settings}")
    return settings


def f11_selfcheck(recs: Sequence[Dict[str, Any]], live_fn, settings: Sequence[float] = S3_SETTINGS) -> Dict[str, Any]:
    """S3: live_fn(rec, min_avg_logprob) -> (text, words[, dropped]) compared with the replay, byte for byte."""
    settings = f11_check_settings(settings)
    guards = [([malp], None, None, malp) for malp in settings]
    return _selfcheck_core(recs, guards, lambda r, _n, _m, malp: live_fn(r, malp))


def f11_preconditions(s3: Optional[Dict[str, Any]], clean_sha: str, items_: Sequence[str]) -> None:
    if not s3 or s3.get("decodes_sha256") != clean_sha:
        raise SystemExit("the F11 sweep needs the S3 self-check file of this exact clean decode file (--selfcheck-s3)")
    if [tuple(x) for x in s3.get("settings") or []] != [(v,) for v in S3_SETTINGS]:
        raise SystemExit(f"the S3 file must check exactly {list(S3_SETTINGS)}")
    if not (s3.get("pass") is True and s3.get("checked") == S3_CHECKS and not s3.get("mismatches")):
        raise SystemExit(f"S3 did not pass {S3_CHECKS}/{S3_CHECKS}: the F11 sweep is not valid")
    if sorted(s3.get("items") or []) != sorted(items_):
        raise SystemExit("S3 did not check the registered 10 items")


def _f11_live(root: Path):
    import sunbol
    from sunbol import transcriber as T

    tr = sunbol.Transcriber()

    def fn(rec, malp):
        old = (T.WHISPER_NO_SPEECH_MAX, T.WHISPER_MIN_WORD_PROB, T.WHISPER_MIN_AVG_LOGPROB)
        T.WHISPER_NO_SPEECH_MAX, T.WHISPER_MIN_WORD_PROB, T.WHISPER_MIN_AVG_LOGPROB = None, None, malp
        try:
            r = tr.transcribe(rec["path"], language=MODES[rec["mode"]], speed="off", timestamps=rec["timestamps"])
        finally:
            T.WHISPER_NO_SPEECH_MAX, T.WHISPER_MIN_WORD_PROB, T.WHISPER_MIN_AVG_LOGPROB = old
        return r.text, r.words, _dropped(r)
    return fn


def _sha(p: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("command", choices=("decode", "selfcheck", "sweep", "f11-mix", "f11-decode", "f11-selfcheck",
                                        "f11-sweep"))
    p.add_argument("--data-dir")
    p.add_argument("--out", help="decode: JSONL of recorded decodes (resumable); selfcheck: result JSON")
    p.add_argument("--decodes", help="selfcheck / sweep: the decode JSONL")
    p.add_argument("--selfcheck", help="sweep: the first self-check JSON (Addendum 2) of the same decode file")
    p.add_argument("--selfcheck-s2", help="sweep: the S2 self-check JSON (Addendum 4 1.4) of the same decode file")
    p.add_argument("--settings", nargs="+", type=parse_setting, metavar="NSM,MWP",
                   help="selfcheck: the settings to check, e.g. --settings 0.5,off 0.7,off (S2)")
    p.add_argument("--noisy-manifest", help="f11-*: the noisy dev speech manifest written by f11-mix")
    p.add_argument("--noisy-decodes", help="f11-sweep: the noisy decode JSONL written by f11-decode")
    p.add_argument("--selfcheck-s3", help="f11-sweep: the S3 self-check JSON of the same clean decode file")
    p.add_argument("--md", help="sweep: write the table here")
    p.add_argument("--json", help="sweep: write the full sweep here")
    p.add_argument("--max-minutes", type=float, default=0)
    a = p.parse_args(argv)
    root = data_dir(a.data_dir)
    if a.command == "decode":
        if not a.out:
            p.error("decode needs --out")
        return decode(root, Path(a.out), a.max_minutes)
    if a.command == "f11-mix":
        if not a.out:
            p.error("f11-mix needs --out (the manifest)")
        doc = f11_mix(root, Path(a.out))
        print(json.dumps({"files": len(doc["files"]), "manifest_sha256": _sha(Path(a.out))}))
        return 0
    if a.command == "f11-decode":
        if not (a.out and a.noisy_manifest):
            p.error("f11-decode needs --out and --noisy-manifest")
        return decode(root, Path(a.out), a.max_minutes, its=f11_noisy_items(root, Path(a.noisy_manifest)))
    if not a.decodes:
        p.error(f"{a.command} needs --decodes")
    recs = read_jsonl(Path(a.decodes))
    its = items(root)
    want = {f"{ps}|{m}|{it['id']}" for ps in PASSES for it in its for m in MODES}
    want_c = {f"{PASS_C}|{m}|{it['id']}" for it in its for m in MODES}
    keys = {r["key"] for r in recs}
    if keys not in (want, want | want_c):
        raise SystemExit("the decode file does not cover exactly the dev sets in both modes and passes A and B "
                         "(pass C, from the first decode, may be present in full; it is never used)")
    if a.command == "f11-selfcheck":
        if not a.out:
            p.error("f11-selfcheck needs --out")
        res = dict(f11_selfcheck(recs, _f11_live(root)), decodes_sha256=_sha(Path(a.decodes)))
        atomic_write_text(Path(a.out), json.dumps(res, indent=1, ensure_ascii=False))
        drops = sum(1 for c in res["comparisons"] if c["live_dropped"])
        print(json.dumps({k: v for k, v in res.items() if k not in ("mismatches", "comparisons")}
                         | {"mismatches": len(res["mismatches"]), "comparisons_with_live_drops": drops}))
        return 0 if res["pass"] else 1
    if a.command == "f11-sweep":
        if not (a.noisy_manifest and a.noisy_decodes):
            p.error("f11-sweep needs --noisy-manifest and --noisy-decodes")
        noisy_its = f11_noisy_items(root, Path(a.noisy_manifest))
        noisy = read_jsonl(Path(a.noisy_decodes))
        want_n = {f"{ps}|{m}|{it['id']}" for ps in PASSES for it in noisy_its for m in MODES}
        if {r["key"] for r in noisy} != want_n or len(noisy) != len(want_n):
            raise SystemExit("the noisy decode file does not cover exactly the noisy set in both modes and passes A "
                             "and B")
        clean_sha = _sha(Path(a.decodes))
        s3 = read_json(Path(a.selfcheck_s3), None) if a.selfcheck_s3 else None
        f11_preconditions(s3, clean_sha, selfcheck_items([r for r in recs if r.get("run") in PASSES]))
        s = dict(f11_sweep(recs, noisy), clean_decodes_sha256=clean_sha, noisy_decodes_sha256=_sha(Path(a.noisy_decodes)),
                 noisy_manifest_sha256=_sha(Path(a.noisy_manifest)), selfcheck_s3_sha256=_sha(Path(a.selfcheck_s3)))
        text = f11_render(s)
        if a.md:
            atomic_write_text(Path(a.md), text)
        if a.json:
            atomic_write_text(Path(a.json), json.dumps(_jsonable(s), indent=1, ensure_ascii=False))
        sys.stdout.write(text)
        return 0
    if a.command == "selfcheck":
        if not a.out:
            p.error("selfcheck needs --out")
        if not a.settings:
            p.error("selfcheck needs --settings (S2: --settings 0.5,off 0.7,off)")
        settings = check_settings(a.settings)
        res = dict(selfcheck(recs, _live(root), settings), decodes_sha256=_sha(Path(a.decodes)))
        atomic_write_text(Path(a.out), json.dumps(res, indent=1, ensure_ascii=False))
        drops = sum(1 for c in res["comparisons"] if c["live_dropped"])
        print(json.dumps({k: v for k, v in res.items() if k not in ("mismatches", "comparisons")}
                         | {"mismatches": len(res["mismatches"]), "comparisons_with_live_drops": drops}))
        return 0 if res["pass"] else 1
    sha = _sha(Path(a.decodes))
    first = read_json(Path(a.selfcheck), None) if a.selfcheck else None
    s2 = read_json(Path(a.selfcheck_s2), None) if a.selfcheck_s2 else None
    sweep_preconditions(first, s2, sha)
    s = sweep(recs)
    text = render(s)
    if a.md:
        atomic_write_text(Path(a.md), text)
    if a.json:
        atomic_write_text(Path(a.json), json.dumps(_jsonable(s), indent=1, ensure_ascii=False))
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
