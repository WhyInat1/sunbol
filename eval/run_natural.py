"""Decode the FLEURS natural set: 15 languages x rows 51-75 = 375 clips, speed off.
Default mode: native (language pinned, script="native"), the gated N1/N2 measure: scoring Roman-letter
output against native-script references would count every word wrong whatever was heard.
Report-only extras: --modes pinned (language pinned, default script settings), --modes auto.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

from ._io import Results, data_dir
from ._refs import FLEURS_LANGS, fleurs_rows
from ._runner import common_args, finish, make_engine, parse_modes, results_path, run_items


def natural_items(root: Path, langs: Sequence[str] = FLEURS_LANGS) -> List[Dict[str, Any]]:
    out = []
    for lang in langs:
        rows = fleurs_rows(root, lang, "natural")
        for r in rows:
            out.append({"id": f"{lang}/{int(r['row']):03d}", "part": "natural", "path": str(root / r["path"]),
                        "lang": lang, "row": int(r["row"]), "ref": r["text"]})
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common_args(p, default_modes=("native",))
    p.add_argument("--langs", default=",".join(FLEURS_LANGS))
    p.add_argument("--timestamps", action="store_true", help="request word times (determinism check: text and times)")
    a = p.parse_args(argv)
    modes = parse_modes(a.modes, ("native",))
    root = data_dir(a.data_dir)
    items = natural_items(root, [x for x in a.langs.split(",") if x])
    if not items:
        raise SystemExit("no FLEURS clips found (run python -m eval.fetch_fleurs)")
    path = results_path(a, "natural")
    s = run_items(make_engine(a, modes), items, Results(path), modes, timestamps=a.timestamps, limit=a.limit,
                  max_minutes=a.max_minutes)
    return finish(s, path)


if __name__ == "__main__":
    sys.exit(main())
