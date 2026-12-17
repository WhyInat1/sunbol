"""Shared decode loop for the run_*.py scripts.

Every decode is appended to a JSONL results file in the data folder
(<data>/results/<runner>/<run>.jsonl) as soon as it finishes, so a killed run
resumes where it stopped. Records hold the reference and hypothesis text,
which is why results never go into git; only score tables do.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from ._engine import EVAL_AUTO_SPEED_NAME, Engine, load_engine
from ._io import Results, data_dir, log

# mode -> how the engine is called. "pin" means: the language given by the item.
MODES: Dict[str, Dict[str, Any]] = {
    "pinned": {"language": "pin", "speed": "off"},
    "auto": {"language": "auto", "speed": "off"},
    # language given, output forced to native script (MUCS gated number)
    "native": {"language": "pin", "speed": "off", "script": "native"},
    # evaluation only (speed finding by itself is withdrawn in v0.1); never a default
    "speed_auto": {"language": "auto", "speed": EVAL_AUTO_SPEED_NAME},
}
DEFAULT_MODES = ("pinned", "auto")


def parse_modes(text: Optional[str], default: Sequence[str] = DEFAULT_MODES) -> List[str]:
    modes = [m.strip() for m in (text.split(",") if text else default) if m.strip()]
    bad = [m for m in modes if m not in MODES]
    if bad:
        raise SystemExit(f"unknown mode(s) {bad}; choose from {sorted(MODES)}")
    return modes


def common_args(p: argparse.ArgumentParser, default_modes: Sequence[str] = DEFAULT_MODES) -> None:
    p.add_argument("--data-dir")
    p.add_argument("--engine", help="module:function transcribe callable (default: the sunbol library)")
    p.add_argument("--run", default="current", help="results name (results/<runner>/<run>.jsonl)")
    p.add_argument("--out", help="explicit results path (overrides --run)")
    p.add_argument("--modes", default=",".join(default_modes),
                   help=f"comma list of {sorted(MODES)}; default {','.join(default_modes)}")
    p.add_argument("--limit", type=int, default=0, help="stop after N new decodes (0 = all)")
    p.add_argument("--max-minutes", type=float, default=0, help="stop cleanly after this long (0 = no limit)")


def results_path(args, runner: str) -> Path:
    if args.out:
        return Path(args.out)
    return data_dir(args.data_dir) / "results" / runner / f"{args.run}.jsonl"


def make_engine(args, modes: Sequence[str]) -> Engine:
    return load_engine(args.engine, allow_eval_speed="speed_auto" in modes)


def run_items(engine: Engine, items: Iterable[Dict[str, Any]], results: Results, modes: Sequence[str], *,
              script: str = "auto", timestamps: bool = False, limit: int = 0, max_minutes: float = 0,
              extra_opts: Optional[Dict[str, Any]] = None) -> Dict[str, int]:
    """Decode each item in each mode, skipping keys already in `results`.

    item keys: id, part, path, lang (pinned language), plus any metadata to keep
    (ref, category, snr, speech_start, speech_end ...). Optional per-item
    'opts' override engine options (speed tests).
    """
    t_end = time.time() + max_minutes * 60 if max_minutes else None
    new = skipped = errors = 0
    for it in items:
        for mode in modes:
            key = f"{it['part']}|{mode}|{it['id']}"
            if results.done(key):
                skipped += 1
                continue
            if limit and new >= limit:
                return {"new": new, "skipped": skipped, "errors": errors, "stopped": 1}
            if t_end and time.time() > t_end:
                log("time limit reached; stopping cleanly (rerun to resume)")
                return {"new": new, "skipped": skipped, "errors": errors, "stopped": 1}
            spec = MODES[mode]
            lang = it["lang"] if spec["language"] == "pin" else spec["language"]
            opts = {"language": lang, "script": spec.get("script", script), "speed": spec["speed"], "speed_kind": "auto",
                    "timestamps": timestamps}
            opts.update(extra_opts or {})
            opts.update(it.get("opts") or {})
            out = engine.transcribe(it["path"], audio_sec=it.get("audio_sec"), **opts)
            rec = {k: v for k, v in it.items() if k not in ("opts",)}
            rec.update(out)
            rec.update(key=key, mode=mode, call={k: v for k, v in opts.items()}, engine=engine.name,
                       at=time.strftime("%Y-%m-%dT%H:%M:%S"))
            results.add(rec)
            new += 1
            if out.get("error"):
                errors += 1
                log(f"{key}: error {out['error']}: {out.get('error_message')}")
            if new % 25 == 0:
                log(f"{new} new decodes ({skipped} already done, {errors} errors)")
    return {"new": new, "skipped": skipped, "errors": errors, "stopped": 0}


def finish(summary: Dict[str, int], path: Path) -> int:
    log(f"done: {summary} -> {path}")
    marker = os.environ.get("SUNBOL_EVAL_DONE")
    if marker and not summary.get("stopped"):
        Path(marker).write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")
    return 0
