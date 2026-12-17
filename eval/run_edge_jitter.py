"""Edge jitter (B5.1, report only): does a little silence added or cut at the
start or end of a clip change the text? Each clip is decoded as-is and in 8
variants; the report shows WER per variant, how much WER moves per clip, and
how often the first or last reference word is lost.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

from ._derive import pad_trim
from ._io import MANIFEST_DIR, Manifest, Results, data_dir, load_audio, log, write_wav
from ._refs import NOISE_LANGS, fleurs_rows
from ._runner import common_args, finish, make_engine, parse_modes, results_path, run_items

VARIANTS: Dict[str, Dict[str, float]] = {
    "orig": {},
    "lead+0.1": {"lead_pad": 0.1}, "lead+0.3": {"lead_pad": 0.3}, "lead+1.0": {"lead_pad": 1.0},
    "tail+0.1": {"tail_pad": 0.1}, "tail+0.3": {"tail_pad": 0.3}, "tail+1.0": {"tail_pad": 1.0},
    "cut_lead_0.05": {"cut_lead": 0.05}, "cut_tail_0.05": {"cut_tail": 0.05},
}


def build_items(root: Path, m: Manifest, langs: Sequence[str], clips: int) -> List[Dict[str, Any]]:
    out = []
    for lang in langs:
        for r in fleurs_rows(root, lang, "natural")[:clips]:
            x = None
            for name, kw in VARIANTS.items():
                rel = f"edge_jitter/{name}/{lang}_{int(r['row']):03d}.wav"
                path = root / rel
                if not path.is_file():
                    if x is None:
                        x = load_audio(root / r["path"])
                    y = pad_trim(x, **kw)
                    sha = write_wav(path, y)
                    m.record(rel, sha, path.stat().st_size, lang=lang, row=int(r["row"]), variant=name)
                out.append({"id": f"{name}/{lang}/{int(r['row']):03d}", "part": "edge_jitter", "path": str(path),
                            "lang": lang, "row": int(r["row"]), "ref": r["text"], "variant": name,
                            "clip": f"{lang}/{int(r['row']):03d}"})
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common_args(p, default_modes=("pinned",))
    p.add_argument("--langs", default=",".join(NOISE_LANGS + ("en",)))
    p.add_argument("--clips", type=int, default=10)
    p.add_argument("--manifest", default=str(MANIFEST_DIR / "edge_jitter.json"))
    a = p.parse_args(argv)
    modes = parse_modes(a.modes, ("pinned",))
    root = data_dir(a.data_dir)
    m = Manifest(Path(a.manifest), "edge_jitter")
    items = build_items(root, m, [x for x in a.langs.split(",") if x], a.clips)
    m.save()
    log(f"{len(items)} jitter items")
    path = results_path(a, "edge_jitter")
    s = run_items(make_engine(a, modes), items, Results(path), modes, timestamps=True, limit=a.limit,
                  max_minutes=a.max_minutes)
    return finish(s, path)


if __name__ == "__main__":
    sys.exit(main())
