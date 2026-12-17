"""Hinglish route checks (RC-1 ruling F2). Diagnosis and measurement only: nothing here changes a rule.

  trace  Decode clips with the language pinned and script="native" (the text that would reach the code-mix
         rule), then log, per segment, every token the rule counted as English and why (lexicon or the
         ॉ/ऑ vowel rule), the counts and which branch fired. Allowed on an evaluation clip to explain it.
           python -m eval.hinglish_check trace --clip hi/073 --out hinglish_hi073.txt
  rate   Text only: the code-mix rule on every FLEURS hi train and validation reference (never scored
         anywhere). Needs `python -m eval.fetch_fleurs --split train --text-only --langs hi` and the same with
         --split validation.
           python -m eval.hinglish_check rate --out hinglish_false_mix.txt
           python -m eval.hinglish_check rate --tsv <dir>/train.tsv --tsv <dir>/dev.tsv --out ...
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from ._io import atomic_write_text, data_dir, read_jsonl
from ._refs import fleurs_row

TEXT_SPLITS = {"fleurs_train": "train", "fleurs_val": "validation"}  # data folder -> fetch_fleurs --split
DOCUMENTED_RATE = 0.01   # "about 1 in 100 pure-Hindi sentences" (README / CHANGES)
DISCLOSE_ABOVE = 0.02    # F2.4: above 2 % the README / CHANGES line must give the measured rate


def _trace_lines(label: str, text: str, language: str) -> List[str]:
    from sunbol.codemix import code_mix_trace

    t = code_mix_trace(text, language)
    out = [f"{label}: tokens={t['tokens']} english={t['english']} share={t['share']} mixed={t['mixed']} "
           f"branch={t['branch']}", f"  hypothesis before apply_script: {text}"]
    for c in t["counted"]:
        out.append(f"  counted #{c['index']}: {c['token']!r} (clean {c['clean']!r}) reason={c['reason']}")
    return out


def trace(root: Path, clips: Iterable[str]) -> str:
    import sunbol

    tr = sunbol.Transcriber()
    lines = ["# Hinglish route trace (RC-1 ruling F2.1). Language pinned, script=native, speed off.",
             "# Each segment below is the exact text the code-mix rule sees in script=auto.", ""]
    for cid in clips:
        lang, _, row = cid.partition("/")
        meta = fleurs_row(root, lang, int(row))
        res = tr.transcribe(str(root / meta["path"]), language=lang, script="native", speed="off")
        lines.append(f"## {cid} ({meta['path']}); warnings {[w['code'] for w in res.warnings]}")
        for i, seg in enumerate(res.segments):
            lines += _trace_lines(f"segment {i} [{seg['start']}-{seg['end']} s]", seg["text"], lang)
        lines.append("")
        lines += _trace_lines("reference (for comparison only)", meta["text"], lang)
        lines.append("")
    return "\n".join(lines) + "\n"


def false_mix_rate(texts: Iterable[Tuple[str, str]], language: str = "hi", top: int = 10) -> Dict[str, Any]:
    """(id, text) pairs -> mixed / total and the `top` highest-scoring sentences (English count, then share)."""
    from sunbol.codemix import code_mix_trace

    rows = []
    for tid, text in texts:
        t = code_mix_trace(text, language)
        rows.append({"id": tid, "mixed": bool(t["mixed"]), "english": t["english"], "tokens": t["tokens"],
                     "share": t["share"], "branch": t["branch"],
                     "counted": [f"{c['clean']}:{c['reason']}" for c in t["counted"]], "text": text})
    mixed = [r for r in rows if r["mixed"]]
    best = sorted(rows, key=lambda r: (-r["english"], -r["share"], r["id"]))[:top]
    rate = len(mixed) / len(rows) if rows else None
    return {"total": len(rows), "mixed": len(mixed), "rate": rate,
            "above_disclosure_threshold": None if rate is None else rate > DISCLOSE_ABOVE, "top": best}


def _texts(root: Path, language: str) -> List[Tuple[str, str]]:
    out = []
    for split in TEXT_SPLITS:
        p = root / split / language / "text.jsonl"
        rows = read_jsonl(p)
        if not rows:
            raise SystemExit(f"{p} is missing: run python -m eval.fetch_fleurs --split "
                             f"{TEXT_SPLITS[split]} --text-only --langs {language} (or pass --tsv files)")
        out += [(f"{split}/{r['row']}", r["text"]) for r in rows]
    return out


def _tsv_texts(paths) -> List[Tuple[str, str]]:
    from .fetch_fleurs import parse_tsv

    out = []
    for p in paths:
        out += [(f"{Path(p).name}/{r['row']}", r["text"]) for r in parse_tsv(Path(p).read_text("utf-8"))]
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("command", choices=("trace", "rate"))
    p.add_argument("--data-dir")
    p.add_argument("--clip", action="append", default=[], help="trace: lang/row, e.g. hi/073 (repeatable)")
    p.add_argument("--lang", default="hi")
    p.add_argument("--tsv", action="append", default=[],
                   help="rate: FLEURS train.tsv / dev.tsv files to read instead of the data folder (repeatable)")
    p.add_argument("--out", help="write the report here (default: stdout)")
    a = p.parse_args(argv)
    root = data_dir(a.data_dir)
    if a.command == "trace":
        if not a.clip:
            p.error("give --clip lang/row")
        text = trace(root, a.clip)
    else:
        r = false_mix_rate(_tsv_texts(a.tsv) if a.tsv else _texts(root, a.lang), a.lang)
        head = (f"# Code-mix rule on FLEURS {a.lang} train + validation references (text only; never scored)\n"
                f"mixed {r['mixed']} / {r['total']} = {100 * r['rate']:.2f} % (documented: about "
                f"{100 * DOCUMENTED_RATE:.0f} in 100; disclosure needed above {100 * DISCLOSE_ABOVE:.0f} %: "
                f"{'YES' if r['above_disclosure_threshold'] else 'no'})\n\nTop {len(r['top'])} by English-token count:\n")
        text = head + "".join(json.dumps({k: v for k, v in x.items()}, ensure_ascii=False) + "\n" for x in r["top"])
    if a.out:
        atomic_write_text(Path(a.out), text)
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
