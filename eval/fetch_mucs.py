"""Fetch MUCS-64: 64 Hindi-English code-mixed test utterances from MUCS 2021
(OpenSLR SLR104, CC BY-SA 4.0, evaluation only, never redistributed).

Selection: the first 64 utterance ids (sorted) in the test set's Kaldi `text`
file. Utterances are cut from the long recordings with the `segments` file.
OpenSLR publishes no checksum for this archive, so its sha256 is pinned in
eval/data/mucs.json on the first fetch and checked before reading on every
later fetch. The 443 MB archive is deleted afterwards.
Data folder: mucs/<utt>.wav and mucs/meta.jsonl (reference text stays there).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from ._fetch import base_parser, read_tar_members, report_sizes, resolve_root
from ._io import MANIFEST_DIR, Manifest, atomic_write_text, log, read_wav_bytes, resample, write_wav
from ._net import FetchError, download_mirrors, remote_size

URL = "https://www.openslr.org/resources/104/Hindi-English_test.tar.gz"
MIRRORS = ("https://openslr.elda.org/resources/104/Hindi-English_test.tar.gz", URL)
N = 64
LICENCE = "CC BY-SA 4.0"
DATASET = "MUCS 2021 (OpenSLR 104), Hindi-English test; evaluation only, not redistributed"
CREDIT = ("MUCS 2021 Multilingual and Code-Switching ASR Challenge, Hindi-English sub-task 2 (Diwan et al., 2021), "
          "OpenSLR SLR104, CC BY-SA 4.0")


def parse_kaldi(text: str) -> Dict[str, str]:
    out = {}
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        k, _, v = ln.partition(" ")
        out[k] = v.strip()
    return out


def parse_segments(text: str) -> Dict[str, Tuple[str, float, float]]:
    out = {}
    for ln in text.splitlines():
        p = ln.split()
        if len(p) >= 4:
            out[p[0]] = (p[1], float(p[2]), float(p[3]))
    return out


def select(texts: Dict[str, str], n: int = N) -> List[str]:
    return sorted(u for u, t in texts.items() if t.strip())[:n]


def find(files: Dict[str, bytes], base: str) -> bytes:
    hits = [k for k in files if k.rsplit("/", 1)[-1] == base]
    if len(hits) != 1:
        raise FetchError(f"expected one '{base}' file in the archive, found {hits}")
    return files[hits[0]]


def cut_all(archive: Path, root: Path, m: Manifest, n: int = N) -> int:
    small: Dict[str, bytes] = {}
    for name, data in read_tar_members(archive, lambda x: x.rsplit("/", 1)[-1] in ("text", "segments", "wav.scp")):
        small[name] = data
    texts = parse_kaldi(find(small, "text").decode("utf-8"))
    segs = parse_segments(find(small, "segments").decode("utf-8"))
    utts = select(texts, n)
    need_rec = {segs[u][0] for u in utts}
    recs: Dict[str, np.ndarray] = {}
    for name, data in read_tar_members(archive, lambda x: x.endswith(".wav")
                                       and x.rsplit("/", 1)[-1][:-4] in need_rec):
        x, sr = read_wav_bytes(data)
        recs[name.rsplit("/", 1)[-1][:-4]] = resample(x, sr)
    missing = need_rec - set(recs)
    if missing:
        raise FetchError(f"recordings missing from the archive: {sorted(missing)[:3]}")
    meta, total = [], 0
    for i, u in enumerate(utts, start=1):
        rec, a, b = segs[u]
        x = recs[rec][int(round(a * 16000)):int(round(b * 16000))]
        rel = f"mucs/{u}.wav"
        sha = write_wav(root / rel, x)
        m.record(rel, sha, len(x) * 2 + 44, idx=i, utt=u, recording=rec, start=a, end=b)
        total += len(x) * 2 + 44
        meta.append({"idx": i, "utt": u, "path": rel, "text": texts[u], "lang": "hi"})
    atomic_write_text(root / "mucs" / "meta.jsonl",
                      "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in meta))
    return total


def main(argv=None) -> int:
    p = base_parser(__doc__.split("\n")[0])
    p.add_argument("--archive", help="use an already downloaded archive (still hash-checked against the pin)")
    a = p.parse_args(argv)
    root = resolve_root(a)
    m = Manifest(Path(a.manifest or MANIFEST_DIR / "mucs.json"), "mucs", licence=LICENCE, dataset=DATASET,
                 credit=CREDIT, source=URL,
                 selection=f"first {N} utterance ids (sorted) of the test text file", note="no transcript text in git")
    if a.verify_only:
        res = m.verify_all(root)
        print(json.dumps({k: len(v) for k, v in res.items()}))
        return 0 if not res["bad"] and not res["missing"] else 1
    if a.dry_run:
        print(URL)
        return 0
    arch = m.doc.setdefault("archives", {})
    pin = arch.get("Hindi-English_test.tar.gz")
    if a.archive:
        dest = Path(a.archive)
        from ._io import sha256_file
        sha, size = sha256_file(dest), dest.stat().st_size
        if pin and pin["sha256"] != sha:
            raise FetchError("archive does not match the pinned sha256")
    else:
        dest = root / "_tmp" / "mucs" / "Hindi-English_test.tar.gz"
        size = remote_size(MIRRORS[0])
        log(f"downloading {MIRRORS[0]} ({size / 1e6:.0f} MB)")
        sha, size = download_mirrors(MIRRORS, dest, sha256=pin["sha256"] if pin else None, size=size)
    if not pin:
        arch["Hindi-English_test.tar.gz"] = {"sha256": sha, "bytes": size, "pinned": "first fetch (no upstream checksum)"}
    try:
        total = cut_all(dest, root, m)
    finally:
        if not a.archive:
            dest.unlink(missing_ok=True)
    m.save()
    report_sizes(root, {"mucs": total})
    return 0


if __name__ == "__main__":
    sys.exit(main())
