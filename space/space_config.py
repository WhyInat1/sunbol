#!/usr/bin/env python3
"""Read space-config.json, the one place that says what the demo offers.

  python space_config.py download-args space-config.json
prints the arguments for `sunbol download` (language codes, plus --studio
when the studio voice is offered), one per line.
"""
from __future__ import annotations

import json
import re
import sys

VOICES = {"light", "studio"}


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        c = json.load(f)
    langs = c.get("languages")
    voices = c.get("voices")
    if not isinstance(langs, list) or not langs or not all(isinstance(x, str) and re.fullmatch(r"[a-z]{2,3}", x) for x in langs):
        raise SystemExit("space-config.json: languages must be a non-empty list of language codes")
    if not isinstance(voices, list) or not voices or not set(voices) <= VOICES:
        raise SystemExit(f"space-config.json: voices must be a non-empty list from {sorted(VOICES)}")
    return {"languages": langs, "voices": voices}


def download_args(config: dict) -> list[str]:
    args = list(config["languages"])
    if "studio" in config["voices"]:
        args.append("--studio")
    return args


def main(argv: list[str]) -> int:
    if len(argv) != 3 or argv[1] != "download-args":
        print(__doc__, file=sys.stderr)
        return 2
    print("\n".join(download_args(load(argv[2]))))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
