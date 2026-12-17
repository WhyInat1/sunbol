"""Choose the IndicConformer low-confidence guard on development data only (RC-1 ruling Addendum 1 F10).
Never reads an evaluation clip, and never looks at any evaluation decode's word confidences.

Data (--data-dir = the development data folder, e.g. sunbol-data/dev_b2):
  non-speech: eval/data/dev_nospeech.json v3, decoded with the language pinned to hi and with auto-detect;
              only the "selection" role decides, "report_only" files are reported;
  speech:     FLEURS validation rows 1-10 of hi kn ta te bn mr (fleurs_val/<lang>/), language pinned,
              script="native".

  decode  One pass with the guard off. Each decode records what the transcriber saw: the VAD probabilities, the
          language check, and every IndicConformer call (frame count, language scores, and the decode: text and
          each word's frames and confidence).
            python -m eval.indic_guard_dev decode --data-dir <dev> --out indic_guard_dev.jsonl
  sweep   Offline, no model: every grid value is replayed through the real Transcriber (the shipped guard code in
          sunbol/transcriber.py does the dropping).
            python -m eval.indic_guard_dev sweep --data-dir <dev> --decodes indic_guard_dev.jsonl --md indic_guard_dev.md
          Grid: INDIC_MIN_WORD_CONF in {0.40, 0.50, 0.60, 0.70, 0.80, off}.

Rule (Addendum 1 F10, fixed before any decode):
  qualifying = 0 IndicConformer-written words on the selection set, pinned hi and auto together;
  if off already gives 0, no guard ships;
  choose     = the qualifying value with the smallest pooled dev-speech WER increase (an exact fraction from integer
               edit and word counts; equal fractions are ties) ; ties -> the lower threshold;
  accept only if the pooled WER rise is <= +0.5, no single language rises by more than +1.0, and no dev speech
  clip that had words with the guard off loses all of them. Otherwise no guard ships.
"""
from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ._io import atomic_write_text, data_dir, read_jsonl
from .score import Counts, wer_counts, words
from .whisper_guard_dev import RecLid, RecVad, _Rec, _ReplayLid, _ReplayVad, _jsonable, _pts, nonspeech_items

GRID = (0.40, 0.50, 0.60, 0.70, 0.80, None)
MODES = {"pinned": "hi", "auto": "auto"}
SPEECH_LANGS = ("hi", "kn", "ta", "te", "bn", "mr")
SPEECH_ROWS = range(1, 11)
MAX_POOLED = 0.5
MAX_LANG = 1.0


def items(root: Path) -> List[Dict[str, Any]]:
    out = []
    for it in nonspeech_items(root):
        for mode, lang in MODES.items():
            out.append(dict(it, mode=mode, language_arg=lang, script="auto"))
    for lang in SPEECH_LANGS:
        rows = {int(r["row"]): r for r in read_jsonl(root / "fleurs_val" / lang / "meta.jsonl")}
        missing = [k for k in SPEECH_ROWS if k not in rows]
        if missing:
            raise SystemExit(f"fleurs_val/{lang}: rows {missing} missing (eval.fetch_fleurs --split validation)")
        for k in SPEECH_ROWS:
            r = rows[k]
            if r.get("set", "validation") != "validation" or not str(r["path"]).startswith("fleurs_val/"):
                raise SystemExit(f"{r['path']} is not a validation row")
            out.append({"id": f"{lang}_validation/{k:02d}", "set": "speech", "role": "speech", "lang": lang,
                        "path": str(root / r["path"]), "ref": r["text"], "mode": "pinned", "language_arg": lang,
                        "script": "native"})
    for it in out:
        it["key"] = f"{it['mode']}|{it['id']}"
    return out


class RecIndic(_Rec):
    def logits(self, audio):
        lg = self._inner.logits(audio)
        self._log.append({"call": "logits", "frames": int(lg.shape[0])})
        return lg

    def language_scores(self, logits):
        scores, n = self._inner.language_scores(logits)
        self._log.append({"call": "scores", "scores": {k: float(v) for k, v in scores.items()}, "n": int(n)})
        return scores, n

    def decode(self, logits, language):
        text, ws, conf = self._inner.decode(logits, language)
        self._log.append({"call": "decode", "text": text, "conf": float(conf),
                          "words": [[w.text, int(w.start_frame), int(w.end_frame), float(w.confidence)] for w in ws]})
        return text, ws, conf


def decode(root: Path, out: Path, max_minutes: float = 0) -> int:
    import time

    import sunbol
    from sunbol.transcriber import Transcriber

    base = sunbol.Transcriber()
    vad, indic = base._get_vad(), base._get_indic()
    lid = base._get_lid() if base._lid_ready() else None
    done = {r["key"] for r in read_jsonl(out)} if out.exists() else set()
    t_end = time.time() + max_minutes * 60 if max_minutes else None
    with open(out, "a", encoding="utf-8") as fh:
        for it in items(root):
            if it["key"] in done:
                continue
            if t_end and time.time() > t_end:
                return 3
            logs: Dict[str, list] = {"vad": [], "lid": [], "indic": []}
            tr = Transcriber(vad=RecVad(vad, logs["vad"]), indic=RecIndic(indic, logs["indic"]),
                             lid=RecLid(lid, logs["lid"]) if lid is not None else None)
            tr._english = base._english  # share one loaded Whisper (not injected: readiness is real)
            r = tr.transcribe(it["path"], language=it["language_arg"], script=it["script"], speed="off",
                              timestamps=True)
            base._english = tr._english
            rec = dict(it, language=r.language, hyp=r.text, engine=r.engine, frame_s=indic.frame_s,
                       english_ready=tr._english_ready(), lid_ready=lid is not None,
                       warnings=[w["code"] for w in r.warnings], **logs)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
    return 0


# ---------------------------------------------------------------- replay (no model)
class _ReplayIndic:
    name = "indicconformer"
    max_chunk_s = 25.0

    def __init__(self, calls, frame_s):
        self.calls, self.frame_s = list(calls), frame_s

    def _next(self, kind):
        c = self.calls.pop(0)
        if c["call"] != kind:
            raise SystemExit(f"replay order differs: expected {kind}, recorded {c['call']}")
        return c

    def logits(self, audio):
        return np.zeros((self._next("logits")["frames"], 1), np.float32)

    def language_scores(self, logits):
        c = self._next("scores")
        return dict(c["scores"]), c["n"]

    def decode(self, logits, language):
        from sunbol.stt.indicconformer import CtcWord

        c = self._next("decode")
        return c["text"], [CtcWord(w[0], w[1], w[2], w[3]) for w in c["words"]], c["conf"]


class _NeverWhisper:
    name = "whisper"
    max_chunk_s = 30.0

    def transcribe_chunk(self, *a, **k):
        raise AssertionError("replay must not reach the English engine")


def replay(rec: Dict[str, Any], thr: Optional[float]) -> str:
    from sunbol import transcriber as T

    old = T.INDIC_MIN_WORD_CONF
    T.INDIC_MIN_WORD_CONF = thr
    try:
        tr = T.Transcriber(vad=_ReplayVad(rec["vad"]), indic=_ReplayIndic(rec["indic"], rec["frame_s"]),
                           lid=_ReplayLid(rec["lid"]) if rec.get("lid_ready") else None,
                           english=_NeverWhisper() if rec.get("english_ready") else None)
        return tr.transcribe(rec["path"], language=rec["language_arg"], script=rec["script"], speed="off",
                             timestamps=True).text
    finally:
        T.INDIC_MIN_WORD_CONF = old


def _indic(r: Dict[str, Any]) -> bool:
    return r.get("engine") == "indicconformer"


def sweep(recs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    sel = [r for r in recs if r["set"] == "nonspeech" and r.get("role") == "selection"]
    rep = [r for r in recs if r["set"] == "nonspeech" and r.get("role") == "report_only"]
    sp = [r for r in recs if r["set"] == "speech"]
    rows: List[Dict[str, Any]] = []
    off_counts: Dict[str, Counts] = {}
    off_has: Dict[str, bool] = {}
    order = [None] + [g for g in GRID if g is not None]  # off first: the reference for increases
    for thr in order:
        hyps = {}
        for r in recs:
            hyp = replay(r, thr) if _indic(r) else r["hyp"]
            if thr is None and hyp != r["hyp"]:
                raise SystemExit(f"replay of {r['key']} with the guard off does not reproduce the recorded text")
            hyps[r["key"]] = hyp
        per = {l: Counts() for l in SPEECH_LANGS}
        lost = []
        for r in sp:
            per[r["lang"]] = per[r["lang"]] + wer_counts(r["ref"], hyps[r["key"]], r["lang"])
            has = bool(words(hyps[r["key"]], r["lang"]))
            if thr is None:
                off_has[r["key"]] = has
            elif off_has.get(r["key"]) and not has:
                lost.append(r["key"])
        pooled = sum(per.values(), Counts())
        if thr is None:
            off_counts = dict(per, pooled=pooled)
        inc = {l: _pts(per[l]) - _pts(off_counts[l]) for l in SPEECH_LANGS}  # exact fractions (points)
        pinc = _pts(pooled) - _pts(off_counts["pooled"])

        def wc(rs, indic):
            return sum(len(words(hyps[r["key"]], r.get("language") or "")) for r in rs if _indic(r) == indic)
        rows.append({"min_word_conf": thr, "selection_indic_words": wc(sel, True),
                     "selection_whisper_words": wc(sel, False), "report_only_indic_words": wc(rep, True),
                     "report_only_whisper_words": wc(rep, False), "pooled_wer": _pts(pooled),
                     "pooled_increase": pinc, "lang_increase": inc, "speech_clips_losing_all_words": lost})
    off_row = rows[0]
    no_guard_needed = off_row["selection_indic_words"] == 0
    qual = sorted((r for r in rows[1:] if r["selection_indic_words"] == 0),
                  key=lambda r: (r["pooled_increase"], r["min_word_conf"]))
    chosen = None if no_guard_needed or not qual else qual[0]
    accepted = bool(chosen and chosen["pooled_increase"] <= Fraction(MAX_POOLED)
                    and all(v <= Fraction(MAX_LANG) for v in chosen["lang_increase"].values())
                    and not chosen["speech_clips_losing_all_words"])
    return {"rows": rows, "chosen": chosen, "accepted": accepted, "no_guard_needed": no_guard_needed,
            "decodes": {"selection": len(sel), "report_only": len(rep), "speech": len(sp)},
            "result": {"INDIC_MIN_WORD_CONF": chosen["min_word_conf"] if accepted else None}}


def render(s: Dict[str, Any]) -> str:
    def f(x):
        return "off" if x is None else f"{x:.2f}"
    d = s["decodes"]
    out = ["# IndicConformer low-confidence guard: development sweep (RC-1 ruling Addendum 1 F10)", "",
           f"Decodes: {d['selection']} selection-set and {d['report_only']} report-only non-speech decodes "
           f"(dev_nospeech.json v3, pinned hi + auto), {d['speech']} speech decodes (FLEURS validation rows 1-10 of "
           f"{' '.join(SPEECH_LANGS)}, pinned, script native). Guard off in the decode pass; every value replayed "
           "offline through the shipped guard code. Only IndicConformer-written words on the selection set decide.",
           "", "| INDIC_MIN_WORD_CONF | selection: IndicConformer words | selection: Whisper words (F7's) | "
           "report-only: IndicConformer / Whisper words | pooled WER | pooled increase | worst language increase | "
           "speech clips losing all words |", "|---|---|---|---|---|---|---|---|"]
    for r in s["rows"]:
        worst = max(r["lang_increase"].items(), key=lambda kv: kv[1])
        out.append(f"| {f(r['min_word_conf'])} | {r['selection_indic_words']} | {r['selection_whisper_words']} | "
                   f"{r['report_only_indic_words']} / {r['report_only_whisper_words']} | {float(r['pooled_wer']):.2f} | "
                   f"{float(r['pooled_increase']):+.3f} | {worst[0]} {float(worst[1]):+.3f} | "
                   f"{len(r['speech_clips_losing_all_words'])} |")
    out.append("")
    c = s["chosen"]
    if s["no_guard_needed"]:
        out.append("The guard off already gives 0 IndicConformer-written words on the selection set. Result: no guard.")
    elif c is None:
        out.append("No value gives 0 IndicConformer-written words on the selection set. Result: no guard.")
    else:
        out.append(f"Best qualifying value: {f(c['min_word_conf'])}; pooled increase {float(c['pooled_increase']):+.3f}; "
                   f"per language {json.dumps({k: round(float(v), 3) for k, v in c['lang_increase'].items()})}; "
                   f"clips losing all words "
                   f"{len(c['speech_clips_losing_all_words'])}.")
        out.append("ACCEPTED (pooled <= +0.5, every language <= +1.0, no clip loses all its words)." if s["accepted"]
                   else "NOT ACCEPTED: the acceptance rule fails. Result: no guard.")
    out += ["", "Value for sunbol/transcriber.py: " + json.dumps(s["result"]), ""]
    return "\n".join(out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("command", choices=("decode", "sweep"))
    p.add_argument("--data-dir")
    p.add_argument("--out", help="decode: JSONL of recorded decodes (resumable)")
    p.add_argument("--decodes", help="sweep: the decode JSONL")
    p.add_argument("--md")
    p.add_argument("--json")
    p.add_argument("--max-minutes", type=float, default=0)
    a = p.parse_args(argv)
    root = data_dir(a.data_dir)
    if a.command == "decode":
        if not a.out:
            p.error("decode needs --out")
        return decode(root, Path(a.out), a.max_minutes)
    recs = read_jsonl(Path(a.decodes))
    if {r["key"] for r in recs} != {it["key"] for it in items(root)}:
        raise SystemExit("the decode file does not cover exactly the dev sets in their modes")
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
