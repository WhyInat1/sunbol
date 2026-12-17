"""Decode the no-speech set: 50 clips with nothing said (B4.1: 0 words, 0
restorations) plus 10 reversed-speech clips (information only).
Modes: pinned (hi) and auto-detect, speed off; speed_auto only via --modes.
Timestamps are on (as the hard bar B4.1 is scored). --no-timestamps decodes with timestamps off (the default user
path), for the report-only B4.1 line of RC-1 ruling Addendum 2 3.1; give such a run its own --run name.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

from ._io import MANIFEST_DIR, Results, data_dir, read_json
from ._runner import common_args, finish, make_engine, parse_modes, results_path, run_items

PIN = "hi"


def nospeech_items(root: Path, manifest: Dict[str, Any], parts=("nospeech", "reversed")) -> List[Dict[str, Any]]:
    out = []
    for rel, e in sorted(manifest.get("files", {}).items()):
        if e.get("part") in parts:
            out.append({"id": rel.split("noise_set/", 1)[-1], "part": e["part"], "path": str(root / rel),
                        "lang": PIN, "ref": "", "category": e.get("category"), "audio_sec": e.get("duration")})
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common_args(p)
    p.add_argument("--manifest", default=str(MANIFEST_DIR / "noise_set.json"))
    p.add_argument("--no-reversed", action="store_true")
    p.add_argument("--no-timestamps", action="store_true",
                   help="decode with timestamps off (report-only B4.1 line); use a separate --run name")
    a = p.parse_args(argv)
    modes = parse_modes(a.modes)
    root = data_dir(a.data_dir)
    parts = ("nospeech",) if a.no_reversed else ("nospeech", "reversed")
    items = nospeech_items(root, read_json(Path(a.manifest), {}), parts)
    path = results_path(a, "noise")
    s = run_items(make_engine(a, modes), items, Results(path), modes, timestamps=not a.no_timestamps, limit=a.limit,
                  max_minutes=a.max_minutes)
    return finish(s, path)


if __name__ == "__main__":
    sys.exit(main())
