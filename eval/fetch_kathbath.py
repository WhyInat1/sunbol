"""Fetch the Kathbath noisy test subset (AI4Bharat IndicSUPERB): 30 clips per
language for hi kn ta te bn mr (180 clips).

Licence statements differ (IndicSUPERB README: CC0 packaging; HF card:
CC-BY-4.0), so the strictest treatment applies (legal ruling L03):
evaluation only, and only SCORES ever go into git. Reference text and
transcripts stay in the data folder (kathbath/<lang>/meta.jsonl); the
manifest in git holds file ids and hashes only.

Selection: the first 30 lines of <language>/<split>/transcription_n2w.txt
(file order). The audio archive has no published checksum, so its sha256 is
pinned in the manifest on the first fetch and checked on every later one,
before anything is read from it. The archive is deleted afterwards.
Clips are kept as the original m4a (pinned) plus a 16 kHz mono WAV made with
ffmpeg (hash recorded as derived).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Sequence

from ._fetch import base_parser, read_tar_members, report_sizes, resolve_root, safe_basename
from ._io import MANIFEST_DIR, Manifest, atomic_write_text, ffmpeg_decode_bytes, log, store_verified, write_wav
from ._net import FetchError, download, remote_size

BASE = "https://objectstore.e2enetworks.net/indic-superb/kathbath/noisy/"
SPLITS = {"test": "testunk_audio.tar", "test_known": "testkn_audio.tar"}
TRANSCRIPTS = "transcripts_n2w.tar"
LANGS = {"hi": "hindi", "kn": "kannada", "ta": "tamil", "te": "telugu", "bn": "bengali", "mr": "marathi"}
PER_LANG = 30
LICENCE = "licence statements differ: eval only, scores only, strictest treatment"
LICENCE_STATEMENTS = ["CC0 (IndicSUPERB README, packaging)", "CC-BY-4.0 (Hugging Face dataset card)"]
CREDIT = ("Kathbath (Javed et al., IndicSUPERB, AAAI 2023), AI4Bharat, "
          "https://github.com/AI4Bharat/IndicSUPERB")
ROOT_DIR = "kb_data_noisy_m4a"


def parse_transcripts(text: str) -> List[Dict[str, str]]:
    out = []
    for ln in text.splitlines():
        if not ln.strip():
            continue
        name, _, ref = ln.partition("\t")
        if not ref:
            name, _, ref = ln.partition(" ")
        out.append({"file": name.strip(), "text": ref.strip()})
    return out


def pinned_download(m: Manifest, url: str, dest: Path, key: str) -> None:
    """Download `url` and check it against the manifest's archive pin (pinned on first use)."""
    arch = m.doc.setdefault("archives", {})
    pin = arch.get(key)
    size = remote_size(url)
    if pin and pin["bytes"] != size:
        raise FetchError(f"{key}: remote size {size} differs from pinned {pin['bytes']}")
    log(f"downloading {url} ({size / 1e9:.2f} GB)")
    sha, got = download(url, dest, sha256=pin["sha256"] if pin else None, size=size)
    if not pin:
        arch[key] = {"sha256": sha, "bytes": got, "url": url, "pinned": "first fetch (no upstream checksum)"}
        m.save()


def select(transcripts: Dict[str, List[Dict[str, str]]], per_lang: int) -> Dict[str, List[Dict[str, str]]]:
    return {lang: rows[:per_lang] for lang, rows in transcripts.items()}


def fetch(root: Path, m: Manifest, *, split: str, langs: Sequence[str], per_lang: int,
          get: Callable[[str, Path, str], None]) -> Dict[str, int]:
    tmp = root / "_tmp" / "kathbath"
    tmp.mkdir(parents=True, exist_ok=True)
    ttar = tmp / TRANSCRIPTS
    get(BASE + TRANSCRIPTS, ttar, TRANSCRIPTS)
    want_t = {f"{ROOT_DIR}/{LANGS[lg]}/{split}/transcription_n2w.txt": lg for lg in langs}
    trans: Dict[str, List[Dict[str, str]]] = {}
    for name, data in read_tar_members(ttar, lambda n: n in want_t):
        trans[want_t[name]] = parse_transcripts(data.decode("utf-8"))
    missing = set(langs) - set(trans)
    if missing:
        raise FetchError(f"no transcripts for {sorted(missing)}")
    sel = select(trans, per_lang)
    need: Dict[str, Dict[str, str]] = {}
    for lg, rows in sel.items():
        for i, r in enumerate(rows, start=1):
            base = safe_basename(r["file"])
            r.update(lang=lg, idx=i, path=f"kathbath/{lg}/{base}", wav=f"kathbath/{lg}/{base.rsplit('.', 1)[0]}.wav")
            if not (m.verify_file(root, r["path"]) and (root / r["wav"]).is_file()):
                need[f"{ROOT_DIR}/{LANGS[lg]}/{split}/audio/{base}"] = r
    sizes = {lg: 0 for lg in langs}
    if need:
        atar = tmp / SPLITS[split]
        get(BASE + SPLITS[split], atar, SPLITS[split])
        try:
            for name, data in read_tar_members(atar, lambda n: n in need):
                r = need.pop(name)
                if not store_verified(m, root, r["path"], data, kind="clip", lang=r["lang"], idx=r["idx"],
                                      split=split):
                    raise FetchError(f"{name}: hash differs from the pin")
                x = ffmpeg_decode_bytes(data, suffix=".m4a")
                sha = write_wav(root / r["wav"], x)
                m.files[r["path"]]["wav"] = {"path": r["wav"], "sha256_derived": sha,
                                            "seconds": round(len(x) / 16000, 3)}
                sizes[r["lang"]] += len(data)
                if not need:
                    break
        finally:
            atar.unlink(missing_ok=True)
        if need:
            raise FetchError(f"{len(need)} selected clips not found in the archive")
    ttar.unlink(missing_ok=True)
    for lg, rows in sel.items():
        atomic_write_text(root / "kathbath" / lg / "meta.jsonl",
                          "".join(json.dumps({k: r[k] for k in ("idx", "file", "path", "wav", "text", "lang")},
                                             ensure_ascii=False) + "\n" for r in rows))
    m.doc["selection"] = f"first {per_lang} lines of <language>/{split}/transcription_n2w.txt"
    return sizes


def main(argv=None) -> int:
    p = base_parser(__doc__.split("\n")[0])
    p.add_argument("--split", choices=sorted(SPLITS), default="test",
                   help="test = test-unknown (1.42 GB archive), test_known = 3.46 GB archive")
    p.add_argument("--langs", default=",".join(LANGS))
    p.add_argument("--per-lang", type=int, default=PER_LANG)
    a = p.parse_args(argv)
    root = resolve_root(a)
    m = Manifest(Path(a.manifest or MANIFEST_DIR / "kathbath.json"), "kathbath", licence=LICENCE, credit=CREDIT,
                 source=BASE, note="no transcript text in this file or anywhere in git")
    m.doc["licence"] = LICENCE
    m.doc["licence_statements"] = LICENCE_STATEMENTS
    if a.verify_only:
        res = m.verify_all(root)
        print(json.dumps({k: len(v) for k, v in res.items()}))
        return 0 if not res["bad"] and not res["missing"] else 1
    if a.dry_run:
        print(BASE + SPLITS[a.split], BASE + TRANSCRIPTS)
        return 0
    langs = [x for x in a.langs.split(",") if x]
    sizes = fetch(root, m, split=a.split, langs=langs, per_lang=a.per_lang,
                  get=lambda url, dest, key: pinned_download(m, url, dest, key))
    m.save()
    report_sizes(root, sizes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
