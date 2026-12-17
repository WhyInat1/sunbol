"""Decode MUCS-64 (Hindi-English code-mix), speed off, language pinned to hi.
Modes: native (script="native": the gated M1 number, compared with the
native-script references) and pinned (script="auto", Hinglish written in Roman
letters; report only, since the references mix Devanagari and Latin).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

from ._io import Results, data_dir, read_jsonl
from ._runner import common_args, finish, make_engine, parse_modes, results_path, run_items


def mucs_items(root: Path) -> List[Dict[str, Any]]:
    return [{"id": r["utt"], "part": "mucs", "path": str(root / r["path"]), "lang": "hi", "ref": r["text"]}
            for r in read_jsonl(root / "mucs" / "meta.jsonl")]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common_args(p, default_modes=("native", "pinned"))
    a = p.parse_args(argv)
    modes = parse_modes(a.modes, ("native", "pinned"))
    root = data_dir(a.data_dir)
    items = mucs_items(root)
    if not items:
        raise SystemExit("no MUCS clips (run python -m eval.fetch_mucs)")
    path = results_path(a, "mucs")
    s = run_items(make_engine(a, modes), items, Results(path), modes, limit=a.limit, max_minutes=a.max_minutes)
    return finish(s, path)


if __name__ == "__main__":
    sys.exit(main())
