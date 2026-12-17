#!/usr/bin/env python3
"""Write the per-clip FSD50K CC BY credits into NOTICE.

Reads eval/data/noise_sources.json (written by eval/fetch_noise.py) and
replaces the lines between the BEGIN/END markers in NOTICE with one entry per
FSD50K clip under a CC BY licence, sorted by Freesound id. Each entry is the
credit line followed by the clip's exact licence on its own line.

Every FSD50K clip in the manifest must be CC0-1.0, CC-BY-3.0 or CC-BY-4.0;
anything else (for example CC BY-NC or Sampling+) stops the tool with an error.

Run: python3 tools/fill_notice.py [--check] [--manifest PATH]
--check exits 1 if NOTICE is out of date. Without a manifest it changes nothing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTICE = ROOT / "NOTICE"
MANIFEST = ROOT / "eval" / "data" / "noise_sources.json"
BEGIN = "=== BEGIN FSD50K CC BY CLIPS (generated) ==="
END = "=== END FSD50K CC BY CLIPS (generated) ==="

ALLOWED = {
    "CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "CC-BY-3.0": "https://creativecommons.org/licenses/by/3.0/",
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
}
BY_URL = {v.split("://", 1)[1]: k for k, v in ALLOWED.items()}
BY_SHORT = {"CC0": "CC0-1.0", "CC BY 3.0": "CC-BY-3.0", "CC BY 4.0": "CC-BY-4.0"}


def clip_spdx(e: dict) -> str:
    """The clip's exact licence as an SPDX id; exits on anything not allowed."""
    url = (e.get("licence_url") or "").strip()
    if url:
        spdx = BY_URL.get(url.split("://", 1)[-1].rstrip("/") + "/")
    else:
        spdx = e.get("licence_spdx") or BY_SHORT.get((e.get("licence") or "").strip())
    if spdx not in ALLOWED:
        raise SystemExit(
            f"fill_notice: FSD50K clip {e.get('id')} has licence {e.get('licence_url') or e.get('licence')!r}; "
            f"only {', '.join(sorted(ALLOWED))} are allowed"
        )
    if e.get("licence_spdx") and e["licence_spdx"] != spdx:
        raise SystemExit(f"fill_notice: FSD50K clip {e.get('id')}: licence_spdx and licence_url disagree")
    return spdx


def clips(manifest: dict) -> list[tuple[dict, str]]:
    out = []
    for e in manifest.get("files", {}).values():
        if e.get("source") != "fsd50k" or e.get("kind") == "meta":
            continue
        spdx = clip_spdx(e)
        if spdx == "CC0-1.0":
            continue
        for k in ("id", "title", "uploader", "url"):
            if not e.get(k):
                raise SystemExit(f"fill_notice: FSD50K clip {e.get('id')} has no {k}")
        out.append((e, spdx))
    return sorted(out, key=lambda x: int(x[0]["id"]))


def entry(e: dict, spdx: str) -> list[str]:
    return [
        f'"{e["title"]}" by {e["uploader"]} ({e["url"]}), FSD50K (Fonseca et al., 2022)',
        f"  Licence: {spdx} ({ALLOWED[spdx]})",
    ]


def render(notice: str, lines: list[str]) -> str:
    head, sep, rest = notice.partition(BEGIN + "\n")
    _old, sep2, tail = rest.partition(END)
    if not sep or not sep2:
        raise SystemExit("fill_notice: NOTICE has lost its BEGIN/END markers")
    return head + BEGIN + "\n" + "".join(l + "\n" for l in lines) + END + tail


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--notice", type=Path, default=NOTICE)
    args = ap.parse_args(argv)
    if not args.manifest.exists():
        print(f"fill_notice: {args.manifest} not found; NOTICE left as it is")
        return 0
    found = clips(json.loads(args.manifest.read_text(encoding="utf-8")))
    if not found:
        print("fill_notice: the manifest lists no FSD50K CC BY clips; NOTICE left as it is")
        return 0
    lines = [l for e, spdx in found for l in entry(e, spdx)]
    old = args.notice.read_text(encoding="utf-8")
    new = render(old, lines)
    if args.check:
        if new != old:
            print("fill_notice: NOTICE is out of date; run python3 tools/fill_notice.py", file=sys.stderr)
            return 1
        print(f"fill_notice: NOTICE credits {len(found)} CC BY clips")
        return 0
    args.notice.write_text(new, encoding="utf-8")
    print(f"fill_notice: wrote {len(found)} CC BY clip credits into {args.notice.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
