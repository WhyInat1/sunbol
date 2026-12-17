"""Given-speed split (report only): FLEURS clips sped up 2 / 2.5 / 3 / 4 x in two
ways - atempo (faster, same pitch: speed_kind "stretched") and resampled
(faster and higher, speed_kind "resampled") - decoded with the true speed
passed in (the oracle arm: speed=<factor>, speed_kind=<kind>, language pinned).
Each source clip is also decoded once as it is, with no speed-up and speed off (the "source/1x" reference
column), so every arm can be read against the base WER of the same clips.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

from ._derive import ffmpeg_version, resampled, stretched
from ._io import MANIFEST_DIR, Manifest, Results, data_dir, load_audio, log, sha256_file, write_wav
from ._refs import NOISE_LANGS, fleurs_rows
from ._runner import common_args, finish, make_engine, parse_modes, results_path, run_items

FACTORS = (2.0, 2.5, 3.0, 4.0)
KINDS = {"atempo": "stretched", "resampled": "resampled"}


def build_items(root: Path, m: Manifest, langs: Sequence[str], clips: int, factors=FACTORS,
                kinds=tuple(KINDS), reference: bool = True) -> List[Dict[str, Any]]:
    out = []
    for lang in langs:
        for r in fleurs_rows(root, lang, "natural")[:clips]:
            src = root / r["path"]
            if reference:
                out.append({"id": f"source/1x/{lang}/{int(r['row']):03d}", "part": "speed_given", "path": str(src),
                            "lang": lang, "row": int(r["row"]), "ref": r["text"], "kind": "source", "factor": 1.0,
                            "opts": {"speed": "off"}})
            for kind in kinds:
                for f in factors:
                    rel = f"speed_given/{kind}/{f:g}x/{lang}_{int(r['row']):03d}.wav"
                    path = root / rel
                    if not path.is_file():
                        x = stretched(src, f) if kind == "atempo" else resampled(load_audio(src), f)
                        sha = write_wav(path, x)
                        m.record(rel, sha, path.stat().st_size, lang=lang, row=int(r["row"]), kind=kind, factor=f,
                                 seconds=round(len(x) / 16000, 3))
                    elif rel not in m.files:
                        m.record(rel, sha256_file(path), path.stat().st_size, lang=lang, row=int(r["row"]),
                                 kind=kind, factor=f)
                    out.append({"id": f"{kind}/{f:g}x/{lang}/{int(r['row']):03d}", "part": "speed_given",
                                "path": str(path), "lang": lang, "row": int(r["row"]), "ref": r["text"],
                                "kind": kind, "factor": f, "opts": {"speed": f, "speed_kind": KINDS[kind]}})
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common_args(p, default_modes=("pinned",))
    p.add_argument("--langs", default=",".join(NOISE_LANGS))
    p.add_argument("--clips", type=int, default=10)
    p.add_argument("--manifest", default=str(MANIFEST_DIR / "speed_given.json"))
    a = p.parse_args(argv)
    modes = parse_modes(a.modes, ("pinned",))
    root = data_dir(a.data_dir)
    m = Manifest(Path(a.manifest), "speed_given", ffmpeg=ffmpeg_version())
    items = build_items(root, m, [x for x in a.langs.split(",") if x], a.clips)
    m.save()
    log(f"{len(items)} speed items")
    path = results_path(a, "speed_given")
    s = run_items(make_engine(a, modes), items, Results(path), modes, limit=a.limit, max_minutes=a.max_minutes)
    return finish(s, path)


if __name__ == "__main__":
    sys.exit(main())
