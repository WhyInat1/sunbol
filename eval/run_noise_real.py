"""Decode the noise suite with Sunbol (speed off).

Parts (choose with --parts):
  main        the grid: 7 categories x 20/10/5/0 dB (eval/data/noise_set.json, part grid)
  noise_only  the 21 noise-only files (language pinned to hi in the pinned mode, as in B4.1)
  clean       the grid clips without noise (baseline for "increase over clean")
  kathbath    the Kathbath noisy test subset (180 clips; scores only ever go into git)
Modes: pinned (language given) and auto (auto-detect), both with speed off.
The evaluation-only speed_auto mode runs only when named in --modes.
Word timestamps are requested so invented words in the 3 s windows can be counted. --no-timestamps decodes with
timestamps off (the default user path), for the report-only B4.1 line of RC-1 ruling Addendum 2 3.1; the hard bars
stay on the timestamps-on run. Give such a run its own --run name.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List

from ._io import MANIFEST_DIR, Results, data_dir, read_json
from ._refs import NOISE_LANGS, fleurs_row, kathbath_rows
from ._runner import common_args, finish, make_engine, parse_modes, results_path, run_items

PARTS = ("main", "noise_only", "clean", "kathbath")
NOISE_ONLY_PIN = "hi"


def noise_set_items(root: Path, manifest: Dict[str, Any], part: str) -> List[Dict[str, Any]]:
    want = {"main": "grid", "noise_only": "noise_only", "clean": "clean"}[part]
    out = []
    for rel, e in sorted(manifest.get("files", {}).items()):
        if e.get("part") != want:
            continue
        it = {"id": rel.split("noise_set/", 1)[-1], "part": part, "path": str(root / rel),
              "category": e.get("category"), "snr": e.get("snr"), "audio_sec": e.get("duration")}
        if part == "noise_only":
            it.update(lang=NOISE_ONLY_PIN, nonspeech=bool(e.get("nonspeech")), ref="")
        else:
            meta = fleurs_row(root, e["lang"], e["row"])
            it.update(lang=e["lang"], row=e["row"], ref=meta["text"], speech_start=e["speech_start"],
                      speech_end=e["speech_end"])
            tv = (e.get("tv_voice") or {}).get("clips") or []
            if tv:
                it["background"] = " ".join(fleurs_row(root, e["lang"], c["row"])["text"] for c in tv)
        out.append(it)
    return out


def kathbath_items(root: Path) -> List[Dict[str, Any]]:
    out = []
    for lang in NOISE_LANGS:
        for r in kathbath_rows(root, lang):
            out.append({"id": f"kathbath/{lang}/{r['idx']:02d}", "part": "kathbath", "path": str(root / r["wav"]),
                        "lang": lang, "ref": r["text"]})
    return out


def items_for(root: Path, manifest: Dict[str, Any], parts: Iterable[str]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for part in parts:
        out += kathbath_items(root) if part == "kathbath" else noise_set_items(root, manifest, part)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common_args(p)
    p.add_argument("--parts", default=",".join(PARTS))
    p.add_argument("--manifest", default=str(MANIFEST_DIR / "noise_set.json"))
    p.add_argument("--no-timestamps", action="store_true",
                   help="decode with timestamps off (report-only B4.1 line); use a separate --run name")
    a = p.parse_args(argv)
    modes = parse_modes(a.modes)
    parts = [x for x in a.parts.split(",") if x]
    bad = set(parts) - set(PARTS)
    if bad:
        raise SystemExit(f"unknown parts {sorted(bad)}")
    root = data_dir(a.data_dir)
    items = items_for(root, read_json(Path(a.manifest), {}), parts)
    path = results_path(a, "noise_real")
    s = run_items(make_engine(a, modes), items, Results(path), modes, timestamps=not a.no_timestamps, limit=a.limit,
                  max_minutes=a.max_minutes)
    return finish(s, path)


if __name__ == "__main__":
    sys.exit(main())
